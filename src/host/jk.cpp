#include "host/common.h"
#include <kint/cosx.h>
#include <kint/df.h>
#include <kint/grid.h>
#include <kint/integrals.h>
#include <map>
#include <stdexcept>

// kint::host::JK: DF-J, DF-K and COSX-K.
namespace kint::host {

using namespace detail;

struct JK::Impl {
  Options opts;
  std::vector<kint::Atom> atoms;
  kint::Basis ao;
  std::unique_ptr<kint::Basis> aux;
  std::unique_ptr<kint::DFPlan> df, df_lr;
  double lr_omega{0.0};
  std::vector<double> ridge_scale;
  struct Cosx {
    kint::MolecularGrid grid;
    std::unique_ptr<kint::COSXPlan> plan;
  };
  std::map<int, Cosx> cosx;
  std::vector<int> shell_atom; // the atom at each shell's centre
  int level{1};
  // device staging, allocated once
  mutable kint::Matrix in, out, C;

  // plans per grid level, and per precision when one is asked for other
  // than the options' (fp32: 0 or 1; -1 the options')
  // (a response's fp32 plan also forms its products in fp32)
  Cosx &cosx_plan(int l, int fp32 = -1) {
    const bool f = fp32 < 0 ? opts.cosx_fp32 : fp32 == 1;
    const bool products32 = fp32 == 1;
    const int key = l + (f ? 16 : 0) + (products32 ? 32 : 0);
    auto it = cosx.find(key);
    if (it != cosx.end())
      return it->second;
    Cosx c{kint::MolecularGrid::cosx(atoms, l), nullptr};
    kint::COSXOptions o;
    o.tolerance = opts.cosx_tolerance;
    o.overlap_fit = opts.cosx_overlap_fit;
    o.precision = f ? kint::COSXOptions::Precision::FP32 : kint::COSXOptions::Precision::FP64;
    o.fp32_products = products32;
    o.workspace_limit = opts.workspace_limit;
    c.plan = std::make_unique<kint::COSXPlan>(ao, c.grid, o);
    return cosx.emplace(key, std::move(c)).first->second;
  }
  void upload(const double *x, kint::Matrix &d, int ncol) const {
    const int n = ao.nbf();
    if (d.extent(0) != size_t(n) || d.extent(1) != size_t(ncol))
      d = kint::Matrix(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::in"), n, ncol);
    Kokkos::deep_copy(d, ConstHostMatrix(x, n, ncol));
  }
  void download(const kint::Matrix &d, double *x) const {
    const int n = ao.nbf();
    Kokkos::deep_copy(HostMatrix(x, n, n), d);
  }
  void ensure_out() const {
    const int n = ao.nbf();
    if (out.extent(0) != size_t(n))
      out = kint::Matrix("kint::host::out", n, n);
  }
};

JK::JK(const std::vector<Shell> &ao, bool pure, const std::vector<Atom> &atoms, Options opts)
    : m_impl(std::make_unique<Impl>()) {
  initialize();
  m_impl->opts = opts;
  for (const auto &a : atoms)
    m_impl->atoms.push_back({a.Z, a.r});
  m_impl->ao = to_basis(ao, pure);
  m_impl->level = opts.cosx_level;
  for (const auto &sh : ao) {
    int best = 0;
    double dmin = 1e300;
    for (size_t a = 0; a < atoms.size(); ++a) {
      double d = 0;
      for (int k = 0; k < 3; ++k)
        d += (sh.center[k] - atoms[a].r[k]) * (sh.center[k] - atoms[a].r[k]);
      if (d < dmin) {
        dmin = d;
        best = int(a);
      }
    }
    m_impl->shell_atom.push_back(best);
  }
}

JK::~JK() = default;

int JK::nbf() const { return m_impl->ao.nbf(); }

void JK::overlap(double *S) const {
  kint::IntegralPlan plan(m_impl->ao);
  m_impl->download(plan.overlap(), S);
}

void JK::set_aux(const std::vector<Shell> &aux, bool pure, const std::vector<double> &ridge_scale) {
  m_impl->ridge_scale = ridge_scale;
  m_impl->aux = std::make_unique<kint::Basis>(to_basis(aux, pure));
  kint::DFOptions o;
  o.pair_threshold = m_impl->opts.df_pair_threshold;
  o.workspace_limit = m_impl->opts.workspace_limit;
  m_impl->df = std::make_unique<kint::DFPlan>(m_impl->ao, *m_impl->aux, o);
  m_impl->df_lr.reset();
}

bool JK::has_aux() const { return bool(m_impl->df); }

double JK::aux_metric_shift() const { return m_impl->df ? m_impl->df->metric_shift() : 0.0; }

void JK::J(const double *D, double *Jout) const {
  if (!m_impl->df)
    throw std::logic_error("kint::host::JK::J: no auxiliary basis (set_aux)");
  m_impl->upload(D, m_impl->in, m_impl->ao.nbf());
  m_impl->ensure_out();
  m_impl->df->J(m_impl->in, m_impl->out);
  m_impl->download(m_impl->out, Jout);
}

void JK::K_df(const double *C, int nocc, double *Kout, double omega) const {
  auto &im = const_cast<Impl &>(*m_impl);
  if (!im.df)
    throw std::logic_error("kint::host::JK::K_df: no auxiliary basis (set_aux)");
  if (omega != 0.0 && (!im.df_lr || im.lr_omega != omega)) {
    kint::DFOptions o;
    o.pair_threshold = im.opts.df_pair_threshold;
    o.workspace_limit = im.opts.workspace_limit;
    o.omega = omega;
    o.metric_ridge = im.opts.df_lr_ridge;
    o.ridge_scale = im.ridge_scale;
    im.df_lr.reset();
    im.df_lr = std::make_unique<kint::DFPlan>(im.ao, *im.aux, o);
    im.lr_omega = omega;
  }
  m_impl->upload(C, m_impl->C, nocc);
  m_impl->ensure_out();
  (omega != 0.0 ? im.df_lr : im.df)->K(m_impl->C, m_impl->out);
  m_impl->download(m_impl->out, Kout);
}

void JK::K_cosx(const double *D, double *Kout, bool incremental, double omega) const {
  auto &c = const_cast<Impl &>(*m_impl).cosx_plan(m_impl->level);
  m_impl->upload(D, m_impl->in, m_impl->ao.nbf());
  m_impl->ensure_out();
  c.plan->K(m_impl->in, m_impl->out, incremental, omega);
  m_impl->download(m_impl->out, Kout);
}

void JK::K_cosx_sweep(const double *D, double *Kout, double omega) const {
  auto &c = const_cast<Impl &>(*m_impl).cosx_plan(m_impl->level);
  m_impl->upload(D, m_impl->in, m_impl->ao.nbf());
  m_impl->ensure_out();
  c.plan->K_sweep(m_impl->in, m_impl->out, omega);
  m_impl->download(m_impl->out, Kout);
}

void JK::K_cosx_response(const std::vector<const double *> &D, const std::vector<double *> &K,
                         bool fp32, double omega) const {
  auto &c = const_cast<Impl &>(*m_impl).cosx_plan(m_impl->level, fp32 ? 1 : 0);
  const int n = m_impl->ao.nbf();
  std::vector<kint::Matrix> Dd(D.size()), Kd;
  for (size_t k = 0; k < D.size(); ++k) {
    Dd[k] = kint::Matrix(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::D"), n, n);
    Kokkos::deep_copy(Dd[k], ConstHostMatrix(D[k], n, n));
  }
  c.plan->K(Dd, Kd, omega);
  for (size_t k = 0; k < D.size(); ++k)
    Kokkos::deep_copy(HostMatrix(K[k], n, n), Kd[k]);
}

void JK::cosx_gradient(const std::vector<const double *> &D, double threshold, double *grad,
                       double omega) const {
  auto &c = const_cast<Impl &>(*m_impl).cosx_plan(m_impl->level);
  const int n = m_impl->ao.nbf();
  std::vector<kint::Matrix> Ds;
  for (const double *d : D) {
    kint::Matrix m(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::D"), n, n);
    Kokkos::deep_copy(m, ConstHostMatrix(d, n, n));
    Ds.push_back(m);
  }
  const auto g = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                     c.plan->gradient(Ds, threshold, omega));
  const int nsh = int(m_impl->shell_atom.size()), natom = int(m_impl->atoms.size());
  std::fill_n(grad, 3 * size_t(natom), 0.0);
  for (int r = 0; r < nsh + natom; ++r) {
    const int A = r < nsh ? m_impl->shell_atom[r] : r - nsh;
    for (int d = 0; d < 3; ++d)
      grad[3 * A + d] += g(r, d);
  }
}

void JK::cosx_hessian_terms(const double *Co, int no, const double *B, const double *QxCo,
                            double threshold, double omega, bool fp32, double *H,
                            double *F, double *e) const {
  auto &c = const_cast<Impl &>(*m_impl).cosx_plan(m_impl->level);
  const int n = m_impl->ao.nbf(), n3 = 3 * int(m_impl->atoms.size());
  auto up = [](const double *p, int r, int cols) {
    kint::Matrix m(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::hess_in"), r,
                   cols);
    if (p && r > 0 && cols > 0)
      Kokkos::deep_copy(m, ConstHostMatrix(p, r, cols));
    return m;
  };
  const kint::Matrix Cd = up(Co, n, no), Bd = up(B, n, n),
                     Qd = QxCo ? up(QxCo, n, no * n3) : kint::Matrix();
  const auto t = c.plan->hessian_terms(Cd, Bd, Qd, m_impl->shell_atom, threshold, omega, fp32);
  Kokkos::deep_copy(HostMatrix(H, n3, n3), t.H);
  Kokkos::deep_copy(HostMatrix(F, n, 3 * no * n3), t.F);
  if (e)
    Kokkos::deep_copy(
        Kokkos::View<double *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
            e, t.e.extent(0)),
        t.e);
}

void JK::cosx_overlap_derivatives(const double *Y, int nc, double *dSY) const {
  auto &c = const_cast<Impl &>(*m_impl).cosx_plan(m_impl->level);
  const int n = m_impl->ao.nbf(), n3 = 3 * int(m_impl->atoms.size());
  kint::Matrix Yd(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::sx_Y"), n, nc);
  if (n > 0 && nc > 0)
    Kokkos::deep_copy(Yd, ConstHostMatrix(Y, n, nc));
  const auto F = c.plan->overlap_derivatives(Yd, m_impl->shell_atom);
  Kokkos::deep_copy(HostMatrix(dSY, n, size_t(nc) * n3), F);
}

void JK::cosx_grid(double *xyzw, int *atom) const {
  const auto &g = const_cast<Impl &>(*m_impl).cosx_plan(m_impl->level).grid;
  const auto &d = g.device();
  auto p = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, d.points);
  auto bo = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, d.batch_offset);
  auto ba = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, d.batch_atom);
  for (size_t i = 0; i < p.extent(0); ++i)
    for (int k = 0; k < 4; ++k)
      xyzw[4 * i + k] = p(i, k);
  for (int b = 0; b + 1 < int(bo.extent(0)); ++b)
    for (int i = bo(b); i < bo(b + 1); ++i)
      atom[i] = ba(b);
}

void JK::set_cosx_level(int level) {
  if (level < 1 || level > 3)
    throw std::invalid_argument("kint::host::JK: COSX grid level must be 1, 2 or 3");
  m_impl->level = level;
}

int JK::cosx_level() const { return m_impl->level; }

int JK::cosx_points() const {
  return const_cast<Impl &>(*m_impl).cosx_plan(m_impl->level).grid.npoints();
}

} // namespace kint::host

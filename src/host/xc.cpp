#include "host/common.h"
#include <algorithm>
#include <kint/grid.h>
#include <kint/xc.h>

// kint::host::XC: the XC energy and potential on a caller's grid.
namespace kint::host {

using namespace detail;

namespace {
std::vector<kint::xc::Component> components(const std::vector<std::pair<int, double>> &c) {
  std::vector<kint::xc::Component> out;
  for (const auto &[id, f] : c)
    out.push_back({id, f});
  return out;
}
} // namespace

struct XC::Impl {
  kint::Basis ao;
  kint::MolecularGrid grid;
  std::unique_ptr<kint::XCPlan> plan;
  std::vector<int> shell_atom; // the atom at each shell's centre
  mutable std::vector<kint::Matrix> D, V, L;
  mutable kint::Matrix Cx, G;
  int nocc{0};
  // Copies the host densities (n x n each) into D.
  void upload(const std::vector<const double *> &Dh) const {
    const int n = ao.nbf(), ns = int(Dh.size());
    D.resize(ns);
    for (int s = 0; s < ns; ++s) {
      if (D[s].extent(0) != size_t(n))
        D[s] = kint::Matrix(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::D"), n, n);
      Kokkos::deep_copy(D[s], ConstHostMatrix(Dh[s], n, n));
    }
  }
};

bool XC::supported(const std::vector<std::pair<int, double>> &c) {
  for (const auto &[id, f] : c)
    if (!kint::xc::supported(id))
      return false;
  return true;
}

XC::XC(const std::vector<Shell> &ao, bool pure, const std::vector<Atom> &atoms,
       const std::vector<std::array<double, 4>> &points, const std::vector<int> &point_atom,
       const std::vector<std::pair<int, double>> &comps, Settings settings)
    : m_impl(std::make_unique<Impl>()) {
  initialize();
  auto &im = *m_impl;
  im.ao = to_basis(ao, pure);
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
    im.shell_atom.push_back(best);
  }
  std::vector<kint::Atom> ka;
  for (const auto &a : atoms)
    ka.push_back({a.Z, a.r});
  im.grid = kint::MolecularGrid::from_points(ka, points, point_atom, {}, settings.partition_size);
  kint::XCOptions o;
  o.basis_threshold = settings.basis_threshold;
  if (settings.chunk_points > 0)
    o.chunk_points = settings.chunk_points;
  o.precision = settings.fp32_density ? kint::XCOptions::Precision::FP32
                : settings.mixed      ? kint::XCOptions::Precision::Mixed
                                      : kint::XCOptions::Precision::FP64;
  o.workspace_limit = settings.workspace_limit;
  kint::xc::Functional f(components(comps));
  if (settings.vv10_b > 0)
    f.set_nonlocal({settings.vv10_b, settings.vv10_C});
  im.plan = std::make_unique<kint::XCPlan>(im.ao, im.grid, f, o);
}

XC::~XC() = default;

int XC::nbf() const { return m_impl->ao.nbf(); }

double XC::vxc(const std::vector<const double *> &D, const std::vector<double *> &V) const {
  return vxc(D, V, {});
}

double XC::vxc(const std::vector<const double *> &D, const std::vector<double *> &V,
               const std::vector<std::pair<const double *, int>> &L) const {
  auto &im = *m_impl;
  const int nl = int(L.size());
  im.L.resize(nl);
  for (int s = 0; s < nl; ++s) {
    const int n = im.ao.nbf(), r = L[s].second;
    if (im.L[s].extent(0) != size_t(n) || im.L[s].extent(1) != size_t(r))
      im.L[s] =
          kint::Matrix(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::L"), n, r);
    if (r > 0)
      Kokkos::deep_copy(im.L[s], ConstHostMatrix(L[s].first, n, r));
  }
  const int n = im.ao.nbf(), ns = int(D.size());
  im.upload(D);
  const double E = im.plan->vxc(im.D, im.V, im.L);
  for (int s = 0; s < ns; ++s)
    Kokkos::deep_copy(HostMatrix(V[s], n, n), im.V[s]);
  return E;
}

double XC::energy_fp64(const std::vector<const double *> &D) const {
  auto &im = *m_impl;
  im.upload(D);
  struct Restore {
    kint::XCPlan &plan;
    kint::XCOptions::Precision p;
    ~Restore() { plan.set_precision(p); }
  } restore{*im.plan, im.plan->precision()};
  im.plan->set_precision(kint::XCOptions::Precision::FP64);
  return im.plan->energy(im.D);
}

double XC::gradient(const std::vector<const double *> &D, double *function_terms,
                    double *point_terms, double *energy_density) const {
  auto &im = *m_impl;
  im.upload(D);
  const auto g = im.plan->gradient(im.D);
  std::copy(g.function_terms.begin(), g.function_terms.end(), function_terms);
  std::copy(g.point_terms.begin(), g.point_terms.end(), point_terms);
  std::copy(g.energy_density.begin(), g.energy_density.end(), energy_density);
  return g.energy;
}

void XC::becke_weight_gradient(const double *energy_density, double *grad) const {
  auto &im = *m_impl;
  const int np = im.grid.npoints();
  const int natom = int(im.grid.device().atoms.extent(0));
  Kokkos::View<double *, kint::MemSpace> e_dev(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::becke_e"),
      std::max(np, 1));
  if (np > 0)
    Kokkos::deep_copy(Kokkos::subview(e_dev, std::make_pair(0, np)),
                      Kokkos::View<const double *, Kokkos::HostSpace,
                                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>(energy_density, np));
  const kint::Matrix g = im.grid.becke_weight_gradient(e_dev, true);
  if (natom > 0)
    Kokkos::deep_copy(HostMatrix(grad, natom, 3), g);
}

double XC::electrons() const { return m_impl->plan->last_electrons(); }

void XC::set_response_orbitals(const double *Co, int nocc, bool fp32, int n_alpha) {
  auto &im = *m_impl;
  const int n = im.ao.nbf();
  kint::Matrix C(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::Co"), n, nocc);
  if (nocc > 0)
    Kokkos::deep_copy(C, ConstHostMatrix(Co, n, nocc));
  im.nocc = nocc;
  im.plan->set_response_orbitals(
      C, fp32 ? kint::XCOptions::Precision::FP32 : kint::XCOptions::Precision::FP64, n_alpha);
}

void XC::hessian_terms(const double *Co, int nocc, double density_threshold, double *H,
                       double *F, double *e, int n_alpha) const {
  auto &im = *m_impl;
  const int n = im.ao.nbf(), n3 = 3 * int(im.grid.device().atoms.extent(0));
  kint::Matrix C(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::hess_Co"), n, nocc);
  if (nocc > 0)
    Kokkos::deep_copy(C, ConstHostMatrix(Co, n, nocc));
  const auto t = im.plan->hessian_terms(C, im.shell_atom, density_threshold, H != nullptr,
                                        F != nullptr, n_alpha);
  if (H) {
    Kokkos::deep_copy(HostMatrix(H, n3, n3), t.H);
    if (e)
      Kokkos::deep_copy(
          Kokkos::View<double *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
              e, im.grid.npoints()),
          Kokkos::subview(t.e, std::make_pair(0, im.grid.npoints())));
  }
  if (F)
    Kokkos::deep_copy(HostMatrix(F, n, size_t(nocc) * n3), t.F);
}

void XC::response(const double *Cx, int nd, double *G) const {
  auto &im = *m_impl;
  const int n = im.ao.nbf(), m = im.nocc * nd;
  if (im.Cx.extent(0) != size_t(n) || im.Cx.extent(1) != size_t(m))
    im.Cx = kint::Matrix(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::Cx"), n, m);
  if (m == 0)
    return;
  Kokkos::deep_copy(im.Cx, ConstHostMatrix(Cx, n, m));
  im.plan->response(im.Cx, im.G);
  Kokkos::deep_copy(HostMatrix(G, n, m), im.G);
}

} // namespace kint::host

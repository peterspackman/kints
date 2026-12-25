#include "df/metric_ridge.h"
#include "host/common.h"
#include "host/md_integrals.h"
#include <algorithm>
#include <kint/df.h>
#include <kint/eri.h>
#include <kint/integrals.h>
#include <kint/linalg.h>
#include <kint/ozaki.h>
#include <stdexcept>

// kint::host::TwoElectron: four-centre J/K, the gradients and the DF pieces.
namespace kint::host {

using namespace detail;

struct TwoElectron::Impl {
  kint::Basis ao;
  // built on first use: its Schwarz bounds cover every shell pair; and one
  // for the last long-range omega
  mutable std::unique_ptr<kint::ERIPlan> eri_plan, lr_plan;
  mutable double lr_omega{0.0};
  const kint::ERIPlan &eri(double omega = 0.0) const {
    auto &p = omega != 0.0 ? lr_plan : eri_plan;
    if (omega != 0.0 && lr_omega != omega)
      p.reset();
    if (!p) {
      p = std::make_unique<kint::ERIPlan>(ao, 1e-15, omega);
      p->set_gradient_fp32(fp32);
      p->set_jk_fp32(fp32_jk);
      if (omega != 0.0)
        lr_omega = omega;
    }
    return *p;
  }
  std::unique_ptr<kint::IntegralPlan> plan;
  std::vector<Shell> ao_shells;
  bool ao_pure{true};
  kint::Basis aux;
  std::vector<Shell> aux_shells;
  bool aux_pure{true};
  double fp32{0.0}, fp32_jk{0.0};
  kint::Basis aux_range(int s0, int s1) const;
};

bool TwoElectron::available() { return true; }

TwoElectron::TwoElectron(const std::vector<Shell> &ao, bool pure) {
  initialize();
  m_impl = std::make_unique<Impl>();
  m_impl->ao_shells = ao;
  m_impl->ao_pure = pure;
  m_impl->ao = to_basis(ao, pure);
  m_impl->plan = std::make_unique<kint::IntegralPlan>(m_impl->ao);
}
TwoElectron::~TwoElectron() = default;
int TwoElectron::nbf() const { return m_impl->ao.nbf(); }
void TwoElectron::overlap(double *S) const {
  const int n = nbf();
  Kokkos::deep_copy(HostMatrix(S, n, n), m_impl->plan->overlap());
}

void TwoElectron::jk(const double *D, double *J, double *K, double threshold, double omega) const {
  std::vector<double *> Jv, Kv;
  if (J)
    Jv.push_back(J);
  if (K)
    Kv.push_back(K);
  jk(std::vector<const double *>{D}, Jv, Kv, threshold, omega);
}

void TwoElectron::jk(const std::vector<const double *> &D, const std::vector<double *> &J,
                     const std::vector<double *> &K, double threshold, double omega) const {
  const int n = nbf();
  std::vector<kint::Matrix> Dm, Jm, Km;
  for (const double *p : D)
    Dm.push_back(in_matrix(p, n, n));
  // the results: the caller's arrays on host backends, device arrays copied
  // back otherwise
  auto out = [&](double *p) {
    if constexpr (std::is_same_v<MemSpace, Kokkos::HostSpace>)
      return kint::Matrix(p, n, n);
    else
      return kint::Matrix(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::out"), n, n);
  };
  for (double *p : J)
    Jm.push_back(out(p));
  for (double *p : K)
    Km.push_back(out(p));
  m_impl->eri(omega).jk(Dm, Jm, Km, threshold);
  if constexpr (!std::is_same_v<MemSpace, Kokkos::HostSpace>) {
    for (size_t s = 0; s < J.size(); ++s)
      Kokkos::deep_copy(HostMatrix(J[s], n, n), Jm[s]);
    for (size_t s = 0; s < K.size(); ++s)
      Kokkos::deep_copy(HostMatrix(K[s], n, n), Km[s]);
  }
}

void TwoElectron::set_gradient_fp32(double fp32_below) {
  m_impl->fp32 = fp32_below;
  if (m_impl->eri_plan)
    m_impl->eri_plan->set_gradient_fp32(fp32_below);
  if (m_impl->lr_plan)
    m_impl->lr_plan->set_gradient_fp32(fp32_below);
}

void TwoElectron::set_jk_fp32(double fp32_below) {
  m_impl->fp32_jk = fp32_below;
  if (m_impl->eri_plan)
    m_impl->eri_plan->set_jk_fp32(fp32_below);
  if (m_impl->lr_plan)
    m_impl->lr_plan->set_jk_fp32(fp32_below);
}

void TwoElectron::jk_gradient(const double *DJ, const std::vector<const double *> &DK, double jf,
                              double kf, double *grad, double threshold, double omega) const {
  const int n = nbf(), nsh = m_impl->ao.nshells();
  std::vector<kint::Matrix> dk;
  for (const double *p : DK)
    dk.push_back(in_matrix(p, n, n));
  const auto g = m_impl->eri(omega).jk_gradient(in_matrix(DJ, n, n), dk, jf, kf, threshold);
  Kokkos::deep_copy(HostMatrix(grad, nsh, 3), g);
}

void TwoElectron::one_electron_gradient(const double *W, const double *P,
                                        const std::vector<std::array<double, 4>> &charges,
                                        double *grad) const {
  const int n = nbf();
  std::vector<kint::PointCharge> q;
  for (const auto &c : charges)
    q.push_back({c[0], {c[1], c[2], c[3]}});
  const auto g = m_impl->plan->one_electron_gradient(in_matrix(W, n, n), in_matrix(P, n, n), q);
  Kokkos::deep_copy(HostMatrix(grad, g.extent(0), 3), g);
}

void TwoElectron::set_aux(const std::vector<Shell> &aux, bool pure) {
  m_impl->aux_shells = aux;
  m_impl->aux_pure = pure;
  m_impl->aux = to_basis(aux, pure);
}
int TwoElectron::naux() const { return m_impl->aux.nbf(); }
int TwoElectron::aux_nshells() const { return int(m_impl->aux_shells.size()); }
std::vector<int> TwoElectron::aux_offsets() const {
  std::vector<int> off{0};
  for (const auto &s : m_impl->aux_shells)
    off.push_back(off.back() + (m_impl->aux_pure ? 2 * s.l + 1 : (s.l + 1) * (s.l + 2) / 2));
  return off;
}

kint::Basis TwoElectron::Impl::aux_range(int s0, int s1) const {
  if (s0 < 0 || s1 > int(aux_shells.size()) || s0 >= s1)
    throw std::invalid_argument("kint::host::TwoElectron: aux shell range");
  return to_basis({aux_shells.begin() + s0, aux_shells.begin() + s1}, aux_pure);
}

void TwoElectron::coulomb_3c(int s0, int s1, double *out, double omega) const {
  const auto aux = m_impl->aux_range(s0, s1);
  const int n = nbf(), na = aux.nbf();
  auto run = [&](double w, double *dst) {
    if constexpr (std::is_same_v<MemSpace, Kokkos::HostSpace>) {
      m_impl->plan->coulomb_3c(aux, kint::Tensor3(dst, n, n, na), w);
    } else {
      kint::Tensor3 t(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::3c"), n, n, na);
      m_impl->plan->coulomb_3c(aux, t, w);
      Kokkos::deep_copy(Kokkos::View<double ***, Kokkos::LayoutLeft, Kokkos::HostSpace,
                                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>(dst, n, n, na),
                        t);
    }
  };
  if (omega >= 0.0) {
    run(omega, out);
  } else {
    // erfc(|omega| r)/r = 1/r - erf(|omega| r)/r
    run(0.0, out);
    std::vector<double> lr(size_t(n) * n * na);
    run(-omega, lr.data());
    for (size_t i = 0; i < lr.size(); ++i)
      out[i] -= lr[i];
  }
}

void TwoElectron::coulomb_3c_rij_deriv(const double *D, const double *d,
                                       const std::vector<int> &ao_atom,
                                       const std::vector<int> &aux_atom, int natom, double *G_out,
                                       double *F_out, double omega) const {
  md_coulomb_3c_rij_deriv(m_impl->ao_shells, m_impl->ao_pure, m_impl->aux_shells, m_impl->aux_pure,
                          D, d, ao_atom, aux_atom, natom, G_out, F_out, omega);
}

void TwoElectron::coulomb_3c_rik_half_deriv(const double *C, int nocc, int atom_A,
                                            const std::vector<int> &ao_atom,
                                            const std::vector<int> &aux_atom, double *B_out,
                                            double omega) const {
  md_coulomb_3c_rik_half_deriv(m_impl->ao_shells, m_impl->ao_pure, m_impl->aux_shells,
                               m_impl->aux_pure, C, nocc, atom_A, ao_atom, aux_atom, B_out, omega);
}

void TwoElectron::coulomb_3c_hessian(const double *G, const std::vector<int> &ao_atom,
                                     const std::vector<int> &aux_atom, int natom, double *H,
                                     double omega) const {
  md_coulomb_3c_hessian(m_impl->ao_shells, m_impl->ao_pure, m_impl->aux_shells, m_impl->aux_pure, G,
                        nullptr, nullptr, ao_atom, aux_atom, natom, H, omega);
}

void TwoElectron::coulomb_3c_hessian_separable(const double *D, const double *d,
                                               const std::vector<int> &ao_atom,
                                               const std::vector<int> &aux_atom, int natom,
                                               double *H, double omega) const {
  md_coulomb_3c_hessian(m_impl->ao_shells, m_impl->ao_pure, m_impl->aux_shells, m_impl->aux_pure,
                        nullptr, D, d, ao_atom, aux_atom, natom, H, omega);
}

void TwoElectron::schwarz(double *S, double omega) const {
  md_schwarz(m_impl->ao_shells, m_impl->ao_pure, S, omega);
}

void TwoElectron::four_center_packed(double *A, double threshold, double omega) const {
  md_four_center_packed(m_impl->ao_shells, m_impl->ao_pure, A, threshold, omega);
}

void TwoElectron::four_center_tensor(double *T, double threshold, double omega) const {
  md_four_center_tensor(m_impl->ao_shells, m_impl->ao_pure, T, threshold, omega);
}

void TwoElectron::ao_direct_half_transform(const double *C, int nblk, double *H, double threshold,
                                           double omega) const {
  md_ao_direct_half_transform(m_impl->ao_shells, m_impl->ao_pure, C, nblk, H, threshold, omega);
}

void TwoElectron::mixed_basis_jk(const std::vector<Shell> &D_shells, bool D_pure, const double *D,
                                 bool with_coulomb, double *G, double threshold,
                                 double omega) const {
  md_mixed_basis_jk(m_impl->ao_shells, m_impl->ao_pure, D_shells, D_pure, D, with_coulomb, G,
                    threshold, omega);
}

void TwoElectron::general_k(const double *D, double *K, double threshold, double omega) const {
  md_general_k(m_impl->ao_shells, m_impl->ao_pure, D, K, threshold, omega);
}

void TwoElectron::jk_grad_matrices(const double *D_j, const std::vector<const double *> &D_k,
                                   double *J_out, const std::vector<double *> &K_out,
                                   double threshold, double omega) const {
  md_jk_grad_matrices(m_impl->ao_shells, m_impl->ao_pure, D_j, D_k, J_out, K_out, threshold, omega);
}

void TwoElectron::jk_derivative_fock(const double *Pt, const double *Pa, const double *Pb,
                                     double jf, double kf, const std::vector<int> &shell_atom,
                                     int natom, double *F_a, double *F_b, double threshold,
                                     double omega) const {
  md_jk_derivative_fock(m_impl->ao_shells, m_impl->ao_pure, Pt, Pa, Pb, jf, kf, shell_atom, natom,
                        F_a, F_b, threshold, omega);
}

void TwoElectron::jk_hessian(const double *Pt, const double *Pa, const double *Pb, double jf,
                             double kf, const std::vector<int> &shell_atom, int natom, double *H,
                             double threshold, double omega) const {
  md_jk_hessian(m_impl->ao_shells, m_impl->ao_pure, Pt, Pa, Pb, jf, kf, shell_atom, natom, H,
                threshold, omega);
}

void TwoElectron::coulomb_3c_gradient(const double *G, int s0, int s1, double *grad) const {
  const auto aux = m_impl->aux_range(s0, s1);
  const int n = nbf();
  const auto g =
      m_impl->plan->coulomb_3c_gradient(aux, in_tensor(G, n, n, aux.nbf()), m_impl->fp32);
  Kokkos::deep_copy(HostMatrix(grad, g.extent(0), 3), g);
}

namespace {
// y[b][i][P] = x[i][b][P], x ni x nb x np
void permute_01(const double *x, double *y, int ni, int nb, int np) {
  const size_t nib = size_t(ni) * nb;
  Kokkos::parallel_for(
      "kint::host::permute", Range<>(0, nib * np), KOKKOS_LAMBDA(const size_t w) {
        const size_t P = w / nib, r = w % nib, b = r % nb, i = r / nb;
        y[w] = x[i + ni * b + nib * P];
      });
}
} // namespace

namespace {
// T^P = C^T (..|P) C for the aux shells of `aux` (one chunk) into T
// (o x o x their functions, backend memory)
// Backend scratch for the MO three-centre transforms of up to nf aux
// functions at once: one allocation reused over every chunk (device
// allocations synchronise, and cost more than the GEMMs at these sizes).
struct Mo3cWork {
  static constexpr size_t ozaki_bytes = size_t(512) << 20;
  Kokkos::View<double *, MemSpace> big, a, b; // n n nf, o n nf, o n nf
  mutable Workspace ws;                       // the Ozaki products' operands
  Mo3cWork(int n, int o, int nf)
      : big(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::3c"), size_t(n) * n * nf),
        a(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::3c_a"), size_t(o) * n * nf),
        b(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::3c_b"), size_t(o) * n * nf),
        ws(device_fp64_weak && !linalg::has_fp64_emulation() ? ozaki_bytes : 0) {}
};

// C = op(A) B: on devices with weak fp64, use vendor FP64 emulation when
// available (fast at all k), else the Ozaki scheme above 2e10 flops and
// k >= 256; otherwise native GEMM.
void gemm_big(linalg::Op ta, int m, int n, int k, const double *A, int lda, const double *B,
              int ldb, double *C, int ldc, Workspace &ws) {
  if (device_fp64_weak && linalg::has_fp64_emulation()) {
    linalg::gemm(ta, linalg::Op::N, m, n, k, 1.0, A, lda, B, ldb, 0.0, C, ldc,
                 linalg::Precision::FP64Emulated);
    return;
  }
  constexpr int nmod = 16;
  if (!device_fp64_weak || k < 256 || 2.0 * m * double(n) * k <= 2e10) {
    linalg::gemm(ta, linalg::Op::N, m, n, k, 1.0, A, lda, B, ldb, 0.0, C, ldc);
    return;
  }
  Workspace::Frame frame(ws);
  const int bits = ozaki::bits_for(nmod, k);
  const auto a = ozaki::prepare_left(ta, m, k, A, lda, nmod, bits, &ws);
  // workspace per 1024 columns, with room for alignment
  const size_t per = ozaki::operand_bytes(1024, k, nmod) + ozaki::gemm_bytes(m, 1024, nmod) + 1024;
  const int nc = std::max(4, int(std::min<size_t>(n, ws.available() / per * 1024)) & ~3);
  for (int j0 = 0; j0 < n; j0 += nc) {
    const int w = std::min(nc, n - j0);
    Workspace::Frame chunk(ws);
    const auto b =
        ozaki::prepare_right(linalg::Op::N, k, w, B + size_t(j0) * ldb, ldb, nmod, bits, &ws);
    ozaki::gemm(a, b, 1.0, 0.0, C + size_t(j0) * ldc, ldc, &ws);
  }
}

void mo_3c(const kint::IntegralPlan &plan, const kint::Basis &aux, const kint::Matrix &Cd, int o,
           double *T, const Mo3cWork &w, double omega = 0.0) {
  using linalg::Op;
  const int n = int(Cd.extent(0)), nf = aux.nbf();
  kint::Tensor3 t(w.big.data(), n, n, nf);
  plan.coulomb_3c(aux, t, omega);
  // Z[i][b][P] = sum_a C_ai (ab|P), into Z[b][i][P] (in t), then
  // T[j][i][P] = sum_b C_bj Z[b][i][P]: T^P is symmetric
  double *z = w.a.data();
  gemm_big(Op::T, o, n * nf, n, Cd.data(), n, t.data(), n, z, o, w.ws);
  permute_01(z, t.data(), o, n, nf);
  gemm_big(Op::T, o, o * nf, n, Cd.data(), n, t.data(), n, T, o, w.ws);
}

// sum_P G^P d(..|P) with G^P = C c^P C^T for one chunk of aux shells, c
// (o x o x their functions) in backend memory
kint::Matrix mo_3c_gradient(const kint::IntegralPlan &plan, const kint::Basis &aux,
                            const kint::Matrix &Cd, int o, const double *c, double fp32,
                            const Mo3cWork &w, double omega = 0.0) {
  using linalg::Op;
  const int n = int(Cd.extent(0)), nf = aux.nbf();
  // Y[a][j][P] = sum_i C_ai c^P_ij, into Y[j][a][P], then
  // G[b][a][P] = sum_j C_bj Y[j][a][P], the transpose of G^P (the gradient
  // takes both orders of each pair)
  double *y = w.a.data(), *yt = w.b.data();
  gemm_big(Op::N, n, o * nf, o, Cd.data(), n, c, o, y, n, w.ws);
  permute_01(y, yt, n, o, nf);
  kint::Tensor3 G(w.big.data(), n, n, nf);
  gemm_big(Op::N, n, n * nf, o, Cd.data(), n, yt, o, G.data(), n, w.ws);
  return plan.coulomb_3c_gradient(aux, G, fp32, omega);
}
} // namespace

void TwoElectron::coulomb_3c_mo(const double *C, int o, int s0, int s1, double *T) const {
  const auto aux = m_impl->aux_range(s0, s1);
  const auto Cd = in_matrix(C, nbf(), o);
  Kokkos::View<double *, MemSpace> td(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::T"), size_t(o) * o * aux.nbf());
  mo_3c(*m_impl->plan, aux, Cd, o, td.data(), Mo3cWork(nbf(), o, aux.nbf()));
  Kokkos::deep_copy(
      Kokkos::View<double *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
          T, td.extent(0)),
      td);
}

void TwoElectron::coulomb_3c_mo_gradient(const double *C, int o, const double *c, int s0, int s1,
                                         double *grad) const {
  const auto aux = m_impl->aux_range(s0, s1);
  const auto cd = in_matrix(c, o, o * aux.nbf());
  const auto g = mo_3c_gradient(*m_impl->plan, aux, in_matrix(C, nbf(), o), o, cd.data(),
                                m_impl->fp32, Mo3cWork(nbf(), o, aux.nbf()));
  Kokkos::deep_copy(HostMatrix(grad, g.extent(0), 3), g);
}

bool TwoElectron::df_exchange_gradient(const double *C, int o, double *grad, int ozaki_moduli,
                                       double omega, double metric_ridge,
                                       const double *ridge_scale) const {
  using linalg::Op;
  const auto &im = *m_impl;
  const int n = nbf(), na = naux(), nsh = im.ao.nshells();
  const int nsa = aux_nshells();
  const auto off = aux_offsets();
  // V = L L^T
  kint::Matrix L = na ? kint::IntegralPlan::coulomb_2c(im.aux, omega) : kint::Matrix();
  if (na)
    kint::detail::add_metric_ridge(L, metric_ridge,
                                   ridge_scale ? std::vector<double>(ridge_scale, ridge_scale + na)
                                               : std::vector<double>());
  if (na && linalg::potrf_lower(na, L.data(), na) != 0)
    return false;
  HostMatrix out(grad, nsh + nsa, 3);
  Kokkos::deep_copy(out, 0.0);
  if (o == 0 || na == 0)
    return true;
  const auto Cd = in_matrix(C, n, o);
  // aux shell chunks whose n x n x nf integrals and the two o x n x nf
  // transforms beside them take at most half the memory left free by X
  // and the Ozaki workspace;
  // few chunks, as each rebuilds its pair data
  const size_t oo = size_t(o) * o;
  const bool use_emul = device_fp64_weak && linalg::has_fp64_emulation();
  const size_t xbytes =
      oo * na * sizeof(double) + (device_fp64_weak && !use_emul ? Mo3cWork::ozaki_bytes : 0);
  const size_t fb = linalg::free_bytes();
  const double per = sizeof(double) * (1.0 + 2.0 * o / std::max(n, 1)); // bytes per n n nf entry
  const size_t budget =
      std::max<size_t>(size_t(1) << 24, size_t(0.5 * double(fb > xbytes ? fb - xbytes : 0) / per));
  std::vector<std::pair<int, int>> chunks;
  for (int s0 = 0; s0 < nsa;) {
    int s1 = s0 + 1;
    while (s1 < nsa && size_t(n) * n * (off[s1 + 1] - off[s0]) <= budget)
      ++s1;
    chunks.push_back({s0, s1});
    s0 = s1;
  }
  int nfmax = 0;
  for (const auto &[s0, s1] : chunks)
    nfmax = std::max(nfmax, off[s1] - off[s0]);
  const Mo3cWork work(n, o, nfmax);
  // X = T V^-1, o^2 x naux: X^P = c^P
  Kokkos::View<double *, MemSpace> X(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::X"), oo * na);
  for (const auto &[s0, s1] : chunks)
    mo_3c(*im.plan, im.aux_range(s0, s1), Cd, o, X.data() + oo * off[s0], work, omega);
  if (use_emul && oo > size_t(na) && na >= 128) {
    // Invert lower-triangular L once (small TRSM) and apply X <- X L^-T L^-1
    // via two blocked FP64Emulated GEMM sweeps (preserving Cholesky conditioning).
    kint::Matrix Linv(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::Linv"), na, na);
    Kokkos::parallel_for(
        "kint::host::eye",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>({0, 0}, {na, na}),
        KOKKOS_LAMBDA(const int i, const int j) { Linv(i, j) = i == j ? 1.0 : 0.0; });
    linalg::trsm_lower(linalg::Side::Left, Op::N, na, na, 1.0, L.data(), na, Linv.data(), na);
    const size_t free_b = linalg::free_bytes();
    const int nb = int(std::clamp<size_t>(
        free_b / std::max<size_t>(1, size_t(32) * oo), size_t(256), size_t(1024)));
    Kokkos::View<double *, MemSpace> tmp(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::solve_tmp"),
        oo * size_t(std::min(nb, na)));
    const double *U = Linv.data();
    // Pass 1: X <- X L^-T (right-to-left)
    for (int j1 = na; j1 > 0;) {
      const int j0 = std::max(0, j1 - nb), nj = j1 - j0;
      double *Xj = X.data() + oo * j0;
      const size_t elems = oo * nj;
      Kokkos::deep_copy(Kokkos::subview(tmp, std::make_pair(size_t(0), elems)),
                        Kokkos::View<const double *, MemSpace,
                                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>(Xj, elems));
      linalg::gemm(Op::N, Op::T, int(oo), nj, nj, 1.0, tmp.data(), int(oo),
                   U + j0 + size_t(na) * j0, na, 0.0, Xj, int(oo), linalg::Precision::FP64Emulated);
      if (j0 > 0)
        linalg::gemm(Op::N, Op::T, int(oo), nj, j0, 1.0, X.data(), int(oo), U + j0, na, 1.0, Xj,
                     int(oo), linalg::Precision::FP64Emulated);
      j1 = j0;
    }
    // Pass 2: X <- X L^-1 (left-to-right)
    for (int j0 = 0; j0 < na; j0 += nb) {
      const int nj = std::min(nb, na - j0), j1 = j0 + nj, rem = na - j1;
      double *Xj = X.data() + oo * j0;
      const size_t elems = oo * nj;
      Kokkos::deep_copy(Kokkos::subview(tmp, std::make_pair(size_t(0), elems)),
                        Kokkos::View<const double *, MemSpace,
                                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>(Xj, elems));
      linalg::gemm(Op::N, Op::N, int(oo), nj, nj, 1.0, tmp.data(), int(oo),
                   U + j0 + size_t(na) * j0, na, 0.0, Xj, int(oo), linalg::Precision::FP64Emulated);
      if (rem > 0)
        linalg::gemm(Op::N, Op::N, int(oo), nj, rem, 1.0, X.data() + oo * j1, int(oo),
                     U + j1 + size_t(na) * j0, na, 1.0, Xj, int(oo),
                     linalg::Precision::FP64Emulated);
    }
  } else {
    linalg::trsm_lower(linalg::Side::Right, Op::T, int(oo), na, 1.0, L.data(), na, X.data(),
                       int(oo));
    linalg::trsm_lower(linalg::Side::Right, Op::N, int(oo), na, 1.0, L.data(), na, X.data(),
                       int(oo));
  }
  L = {};
  // 2 sum_P G^P d(..|P)
  for (const auto &[s0, s1] : chunks) {
    const auto g = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, mo_3c_gradient(*im.plan, im.aux_range(s0, s1), Cd, o,
                                            X.data() + oo * off[s0], im.fp32, work, omega));
    for (int i = 0; i < nsh; ++i)
      for (int d = 0; d < 3; ++d)
        out(i, d) += 2.0 * g(i, d);
    for (int r = s0; r < s1; ++r)
      for (int d = 0; d < 3; ++d)
        out(nsh + r, d) += 2.0 * g(nsh + r - s0, d);
  }
  // - sum_PQ (c c^T)_PQ dV_PQ, c c^T = X^T X
  kint::Matrix M(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::ccT"), na, na);
  if (ozaki_moduli > 0) {
    ozaki::gemm(Op::T, Op::N, na, na, int(oo), 1.0, X.data(), int(oo), X.data(), int(oo), 0.0,
                M.data(), na, ozaki_moduli);
  } else if (use_emul) {
    linalg::gemm(Op::T, Op::N, na, na, int(oo), 1.0, X.data(), int(oo), X.data(), int(oo), 0.0,
                 M.data(), na, linalg::Precision::FP64Emulated);
  } else if constexpr (!device_build) {
    linalg::syrk_lower(Op::T, na, int(oo), 1.0, X.data(), int(oo), 0.0, M.data(), na);
    Kokkos::parallel_for("kint::host::sym_ccT", Range<>(0, na), [=](const int j) {
      for (int i = 0; i < j; ++i)
        M(i, j) = M(j, i);
    });
  } else if (device_fp64_weak && 2.0 * na * double(na) * double(oo) > 2e10) {
    ozaki::gemm(Op::T, Op::N, na, na, int(oo), 1.0, X.data(), int(oo), X.data(), int(oo), 0.0,
                M.data(), na, 16);
  } else {
    linalg::gemm(Op::T, Op::N, na, na, int(oo), 1.0, X.data(), int(oo), X.data(), int(oo), 0.0,
                 M.data(), na);
  }
  X = {};
  const auto g2 = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace{}, kint::IntegralPlan::coulomb_2c_gradient(im.aux, M, im.fp32, omega));
  for (int r = 0; r < nsa; ++r)
    for (int d = 0; d < 3; ++d)
      out(nsh + r, d) -= g2(r, d);
  return true;
}

bool TwoElectron::df_coulomb_gradient(const double *P, double *grad) const {
  using linalg::Op;
  const auto &im = *m_impl;
  const int n = nbf(), na = naux(), nsh = im.ao.nshells(), nsa = aux_nshells();
  const auto off = aux_offsets();
  kint::Matrix L = na ? kint::IntegralPlan::coulomb_2c(im.aux) : kint::Matrix();
  if (na && linalg::potrf_lower(na, L.data(), na) != 0)
    return false;
  HostMatrix out(grad, nsh + nsa, 3);
  Kokkos::deep_copy(out, 0.0);
  if (na == 0)
    return true;
  const auto Pd = in_matrix(P, n, n);
  const size_t fb = linalg::free_bytes();
  const size_t max_bytes = std::min<size_t>(size_t(2) << 30, fb / 2);
  const size_t budget =
      std::max<size_t>(size_t(1) << 24, max_bytes / sizeof(double));
  std::vector<std::pair<int, int>> chunks;
  for (int s0 = 0; s0 < nsa;) {
    int s1 = s0 + 1;
    while (s1 < nsa && size_t(n) * n * (off[s1 + 1] - off[s0]) <= budget)
      ++s1;
    chunks.push_back({s0, s1});
    s0 = s1;
  }
  int nfmax = 0;
  for (const auto &[s0, s1] : chunks)
    nfmax = std::max(nfmax, off[s1] - off[s0]);
  Kokkos::View<double *, MemSpace> buf(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::dfj_buf"),
      size_t(n) * n * nfmax);
  Kokkos::View<double *, MemSpace> c(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::dfj_c"), na);
  // Pass 1: b_R = sum_ab (ab|R) P_ab
  for (const auto &[s0, s1] : chunks) {
    const auto aux = im.aux_range(s0, s1);
    const int nf = aux.nbf();
    kint::Tensor3 t(buf.data(), n, n, nf);
    im.plan->coulomb_3c(aux, t);
    linalg::gemm(Op::T, Op::N, nf, 1, n * n, 1.0, t.data(), n * n, Pd.data(), n * n, 0.0,
                 c.data() + off[s0], nf);
  }
  // Solve V c = b via L L^T c = b
  linalg::trsm_lower(linalg::Side::Left, Op::N, na, 1, 1.0, L.data(), na, c.data(), na);
  linalg::trsm_lower(linalg::Side::Left, Op::T, na, 1, 1.0, L.data(), na, c.data(), na);
  L = {};
  // Pass 2: sum_abR P_ab c_R d(ab|R)/dR
  const size_t nn = size_t(n) * n;
  for (const auto &[s0, s1] : chunks) {
    const auto aux = im.aux_range(s0, s1);
    const int nf = aux.nbf(), o0 = off[s0];
    double *gp = buf.data();
    const double *pp = Pd.data(), *cp = c.data();
    Kokkos::parallel_for(
        "kint::host::dfj_G", Range<>(0, nn * nf), KOKKOS_LAMBDA(const size_t w) {
          gp[w] = pp[w % nn] * cp[o0 + w / nn];
        });
    const auto g = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{},
        im.plan->coulomb_3c_gradient(aux, kint::Tensor3(buf.data(), n, n, nf), im.fp32));
    for (int i = 0; i < nsh; ++i)
      for (int d = 0; d < 3; ++d)
        out(i, d) += g(i, d);
    for (int r = s0; r < s1; ++r)
      for (int d = 0; d < 3; ++d)
        out(nsh + r, d) += g(nsh + r - s0, d);
  }
  buf = {};
  // 2-centre metric term: -1/2 sum_RS c_R c_S dV_RS/dR
  kint::Matrix M(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::dfj_M"), na, na);
  const double *cp = c.data();
  Kokkos::parallel_for(
      "kint::host::dfj_cc",
      Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>({0, 0}, {na, na}),
      KOKKOS_LAMBDA(const int i, const int j) { M(i, j) = cp[i] * cp[j]; });
  c = {};
  const auto g2 = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace{}, kint::IntegralPlan::coulomb_2c_gradient(im.aux, M, im.fp32));
  for (int r = 0; r < nsa; ++r)
    for (int d = 0; d < 3; ++d)
      out(nsh + r, d) -= 0.5 * g2(r, d);
  return true;
}

void TwoElectron::coulomb_2c_gradient(const double *G, double *grad) const {
  const int na = naux();
  const auto g =
      kint::IntegralPlan::coulomb_2c_gradient(m_impl->aux, in_matrix(G, na, na), m_impl->fp32);
  Kokkos::deep_copy(HostMatrix(grad, g.extent(0), 3), g);
}

void TwoElectron::coulomb_2c(double *V) const {
  const int na = naux();
  Kokkos::deep_copy(HostMatrix(V, na, na), kint::IntegralPlan::coulomb_2c(m_impl->aux));
}

} // namespace kint::host

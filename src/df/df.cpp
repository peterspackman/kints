#include "core/dispatch.h"
#include "df/metric_ridge.h"
#include "df/srij.h"
#include "integrals/integral_plan.h"
#include <algorithm>
#include <cmath>
#include <kint/core/spherical.h>
#include <kint/core/workspace.h>
#include <kint/df.h>
#include <kint/integrals.h>
#include <kint/ozaki.h>
#include <stdexcept>

namespace kint {

using Vec = Kokkos::View<double *, MemSpace>;
using Mat = Kokkos::View<double **, Kokkos::LayoutLeft, MemSpace>;

namespace {
void add_to_diagonal(Mat A, double s) {
  Kokkos::parallel_for(
      "kint::df::shift", Range<>(0, int(A.extent(0))), KOKKOS_LAMBDA(int i) { A(i, i) += s; });
}
} // namespace

namespace detail {
// Where each element (l, m) of a dense nbf x nbf matrix is in the packed
// pair blocks: packed row index (-1 if screened out).
struct PackedIndex {
  Kokkos::View<int64_t *, MemSpace> row_map;
  PackedIndex() = default;
  PackedIndex(const PairList &pairs, const Kokkos::View<int64_t *, MemSpace> &off,
              const Basis &bs);
};
} // namespace detail

struct DFPlan::Impl {
  Basis ao, aux;
  DFOptions opts;
  double metric_shift{0.0};
  ClassPairs cp;
  PairList pairs;                            // all screened pairs, (s0, s1)
  Kokkos::View<int64_t *, MemSpace> offsets; // packed block offsets
  detail::PackedIndex pidx;                  // dense (l, m) -> packed block
  // J by split-RI-J (built lazily only if B is not stored).
  mutable std::unique_ptr<detail::SplitRIJ> srij;
  // [npf, naux]: the fitted B = A L^-T, built the first time K needs it.
  mutable Mat B;
  Mat L; // Cholesky factor of the aux metric, lower
  mutable bool fitted{false};
  mutable Workspace ws;  // J
  mutable Workspace kws; // K, on first use
  mutable Timings t;
  // K's storage, settled at the first K: -1 undecided, 0 stored B, 1 direct
  mutable int kmode{-1};
#if !KINT_DEVICE
  // Pre-flattened shell-to-pair ownership for host contract_packed
  struct OwnEntry {
    int64_t off;
    int partner_bf, n_partner, self_stride, partner_stride;
  };
  mutable std::vector<int> shell_nf;
  mutable std::vector<std::vector<OwnEntry>> shell_own;
  mutable Kokkos::View<double *, Kokkos::HostSpace> host_X;
#endif
  // direct K: aux shell blocks [first function, end) with their shells by l
  struct AuxBlock {
    int p0, p1;
    std::vector<ShellList> by_l;
  };
  mutable std::vector<AuxBlock> blocks;
  mutable Workspace dws;

  void fit() const;
  void choose_k(int nocc) const;
  size_t tensor_budget() const;
  void ensure_k_workspace() const;
  // Auto: the vendor's fp64 emulation on devices with weak fp64
  linalg::Precision fit_prec() const {
    return (opts.fit_method == DFOptions::FitMethod::VendorEmulated ||
            (opts.fit_method == DFOptions::FitMethod::Auto && device_fp64_weak))
               ? linalg::Precision::FP64Emulated
               : linalg::Precision::FP64;
  }
  void K_direct(const Matrix &C, Matrix &K) const;

  // Auto: prefer vendor fp64 emulation on weak-fp64 devices when available;
  // fall back to Ozaki-II otherwise.
  bool use_ozaki(double kflops) const {
    if (opts.k_method == DFOptions::KMethod::Ozaki)
      return true;
    return opts.k_method == DFOptions::KMethod::Auto && device_fp64_weak &&
           !linalg::has_fp64_emulation() && kflops > 2e10;
  }
  linalg::Precision k_prec() const {
    if (opts.k_method == DFOptions::KMethod::VendorEmulated ||
        (opts.k_method == DFOptions::KMethod::Auto && device_fp64_weak &&
         linalg::has_fp64_emulation()))
      return linalg::Precision::FP64Emulated;
    return linalg::Precision::FP64;
  }
  // Workspace bytes for a K batch of nb aux functions with nocc orbitals.
  size_t k_bytes(int nb, int nocc) const;
};

size_t DFPlan::Impl::k_bytes(int nb, int nocc) const {
  using W = Workspace;
  const size_t nbf = ao.nbf();
  size_t b = W::bytes_for<double>(nbf * nbf * nb) + W::bytes_for<double>(nbf * nocc * nb);
  if (opts.k_method == DFOptions::KMethod::Ozaki ||
      (opts.k_method == DFOptions::KMethod::Auto && device_fp64_weak &&
       !linalg::has_fp64_emulation())) {
    const int q = opts.k_moduli;
    b += ozaki::operand_bytes(nocc, nbf, q);      // C
    b += ozaki::operand_bytes(nb * nbf, nbf, q);  // T
    b += ozaki::gemm_bytes(nocc, nb * nbf, q);    // X = C^T T
    b += ozaki::operand_bytes(nbf, nocc * nb, q); // X (both sides)
  }
  return b + 4096;
}

namespace detail {

// sqrt((ab|ab)) estimate from s-type primitive pair charge distributions:
// (rho|rho) = 2 pi^{5/2} K^2 / (p^2 sqrt(2p)) for rho = K exp(-p r^2).
double pair_estimate(const Shell &a, const Shell &b) {
  double r2 = 0;
  for (int d = 0; d < 3; ++d)
    r2 += (a.center[d] - b.center[d]) * (a.center[d] - b.center[d]);
  double s = 0;
  for (size_t i = 0; i < a.exponents.size(); ++i)
    for (size_t j = 0; j < b.exponents.size(); ++j) {
      const double x = a.exponents[i], y = b.exponents[j], p = x + y;
      const double K = std::abs(a.coefficients[i] * b.coefficients[j]) * std::exp(-x * y / p * r2) *
                       std::pow(M_PI / p, 1.5);
      // angular factor: (|A-B| + 1/sqrt(p))^(la+lb) bounds the polynomial
      const double ang = std::pow(std::sqrt(r2) + 1.0 / std::sqrt(p), a.l + b.l);
      s += K * ang *
           std::sqrt(2.0 * std::pow(M_PI, 2.5) /
                     (std::pow(M_PI / p, 3.0) * p * p * std::sqrt(2.0 * p)));
    }
  return s;
}

void gather_density(const PairList &pairs, const Kokkos::View<int64_t *, MemSpace> &off,
                    const Basis::Device &bs, bool pure, const Matrix &D, UView<double> Dp) {
  Kokkos::parallel_for(
      "kint::df::gather_density", Range<>(0, pairs.extent(0)), KOKKOS_LAMBDA(int ip) {
        const int s0 = pairs(ip, 0), s1 = pairs(ip, 1);
        const int n0 = nbf_shell(bs.l(s0), pure), n1 = nbf_shell(bs.l(s1), pure);
        const int f0 = bs.first_bf(s0), f1 = bs.first_bf(s1);
        const double w = s0 == s1 ? 1.0 : 2.0;
        const int64_t o = off(ip);
        for (int j = 0; j < n1; ++j)
          for (int i = 0; i < n0; ++i)
            Dp(o + i + n0 * j) = w * D(f0 + i, f1 + j);
      });
}

void scatter_matrix(const PairList &pairs, const Kokkos::View<int64_t *, MemSpace> &off,
                    const Basis::Device &bs, bool pure, const UView<double> &Jp, Matrix J) {
  Kokkos::parallel_for(
      "kint::df::scatter", Range<>(0, pairs.extent(0)), KOKKOS_LAMBDA(int ip) {
        const int s0 = pairs(ip, 0), s1 = pairs(ip, 1);
        const int n0 = nbf_shell(bs.l(s0), pure), n1 = nbf_shell(bs.l(s1), pure);
        const int f0 = bs.first_bf(s0), f1 = bs.first_bf(s1);
        const int64_t o = off(ip);
        for (int j = 0; j < n1; ++j)
          for (int i = 0; i < n0; ++i) {
            const double v = Jp(o + i + n0 * j);
            J(f0 + i, f1 + j) = v;
            J(f1 + j, f0 + i) = v;
          }
      });
}

PackedIndex::PackedIndex(const PairList &pairs, const Kokkos::View<int64_t *, MemSpace> &off,
                         const Basis &bs) {
  const int nbf = bs.nbf();
  const auto &first = bs.first_bf();
  const auto &sh = bs.shells();
  const bool pure = bs.pure();
  std::vector<int64_t> rmap(size_t(nbf) * nbf, -1);
  auto hp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, pairs);
  auto ho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, off);
  for (size_t ip = 0; ip < hp.extent(0); ++ip) {
    const int s0 = hp(ip, 0), s1 = hp(ip, 1);
    const int n0 = nbf_shell(sh[s0].l, pure), n1 = nbf_shell(sh[s1].l, pure);
    const int f0 = first[s0], f1 = first[s1];
    const int64_t base = ho(ip);
    for (int j = 0; j < n1; ++j)
      for (int i = 0; i < n0; ++i) {
        const int64_t r = base + i + int64_t(n0) * j;
        rmap[(f0 + i) + size_t(nbf) * (f1 + j)] = r;
        rmap[(f1 + j) + size_t(nbf) * (f0 + i)] = r;
      }
  }
  row_map = Kokkos::View<int64_t *, MemSpace>(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::df::row_map"), rmap.size());
  Kokkos::deep_copy(
      row_map,
      Kokkos::View<const int64_t *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
          rmap.data(), rmap.size()));
}

namespace {
// T[idx] for idx over n dense symmetric nbf x nbf slices, l fastest, then q
// before m (q_inner) or m before q: get(packed row, q) where (l, m) is in a
// screened pair's block, zero elsewhere. A thread per element of T, in order.
template <typename Get>
void unpack(const PackedIndex &px, int nbf, int n, bool q_inner, const char *label, Get get,
            UView<double> T) {
  const auto rmap = px.row_map;
  Kokkos::parallel_for(
      label, Range<Kokkos::IndexType<int64_t>>(0, int64_t(nbf) * nbf * n),
      KOKKOS_LAMBDA(int64_t idx) {
        const int l = int(idx % nbf);
        const int64_t rest = idx / nbf;
        const int q = q_inner ? int(rest % n) : int(rest / nbf);
        const int m = q_inner ? int(rest / n) : int(rest % nbf);
        const int64_t r = rmap(l + int64_t(nbf) * m);
        T(idx) = r >= 0 ? get(r, q) : 0.0;
      });
}
} // namespace

// T[l + nbf (q + nb m)] = B_{lm, p0+q} for q < nb, zero elsewhere.
void unpack_batch(const PackedIndex &px, int nbf, const Mat &B, int p0, int nb, UView<double> T) {
  unpack(
      px, nbf, nb, true, "kint::df::unpack",
      KOKKOS_LAMBDA(int64_t r, int q) { return B(r, p0 + q); }, T);
}

// T[l + nbf m + nbf^2 q] = A_{lm, q} for the n columns of A (npf x n),
// zero elsewhere: one dense symmetric nbf x nbf slice per aux function.
void unpack_slices(const PackedIndex &px, int nbf, const double *A, int64_t lda, int n,
                   UView<double> T) {
  unpack(
      px, nbf, n, false, "kint::df::unpack_slices",
      KOKKOS_LAMBDA(int64_t r, int q) { return A[r + lda * q]; }, T);
}

void set_identity(Mat M);

void right_solve_lt(double *M, int64_t rows, const double *L, int n, linalg::Precision prec) {
  // On devices with fast emulated fp64 GEMM and slow native fp64 TRSM, invert
  // the n x n lower-triangular L once (O(n^3/3) small TRSM) and apply
  // M <- M L^-T right-to-left in large emulated GEMM blocks.
  if (prec == linalg::Precision::FP64Emulated && linalg::has_fp64_emulation() && rows > n &&
      n >= 256) {
    Mat Linv(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::df::Linv"), n, n);
    set_identity(Linv);
    linalg::trsm_lower(linalg::Side::Left, linalg::Op::N, n, n, 1.0, L, n, Linv.data(), n);
    const size_t free_b = linalg::free_bytes();
    const int nb = int(std::clamp<size_t>(
        free_b / std::max<size_t>(1, size_t(32) * size_t(rows)), size_t(256), size_t(1024)));
    Kokkos::View<double *, MemSpace> tmp(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::df::fit_tmp"),
        size_t(rows) * size_t(std::min(nb, n)));
    const double *U = Linv.data();
    // Right-to-left: column block J of M U^T reads only M[:, <= J].
    for (int j1 = n; j1 > 0;) {
      const int j0 = std::max(0, j1 - nb);
      const int nj = j1 - j0;
      double *Mj = M + size_t(rows) * j0;
      const size_t elems = size_t(rows) * nj;
      Kokkos::deep_copy(Kokkos::subview(tmp, std::make_pair(size_t(0), elems)),
                        Kokkos::View<const double *, MemSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                            Mj, elems));
      linalg::gemm(linalg::Op::N, linalg::Op::T, int(rows), nj, nj, 1.0, tmp.data(), int(rows),
                   U + j0 + size_t(n) * j0, n, 0.0, Mj, int(rows), prec);
      if (j0 > 0)
        linalg::gemm(linalg::Op::N, linalg::Op::T, int(rows), nj, j0, 1.0, M, int(rows), U + j0, n,
                     1.0, Mj, int(rows), prec);
      j1 = j0;
    }
    return;
  }
  constexpr int nb = 256;
  for (int j0 = 0; j0 < n; j0 += nb) {
    const int nj = std::min(nb, n - j0);
    double *Mj = M + size_t(rows) * j0;
    if (j0 > 0) // M_j -= M_{<j} L_{j,<j}^T
      linalg::gemm(linalg::Op::N, linalg::Op::T, int(rows), nj, j0, -1.0, M, int(rows), L + j0, n,
                   1.0, Mj, int(rows), prec);
    linalg::trsm_lower(linalg::Side::Right, linalg::Op::T, int(rows), nj, 1.0,
                       L + j0 + size_t(n) * j0, n, Mj, int(rows));
  }
}

void set_identity(Mat M) {
  Kokkos::parallel_for(
      "kint::identity",
      Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>(
          {0, 0}, {int64_t(M.extent(0)), int64_t(M.extent(1))}),
      KOKKOS_LAMBDA(int64_t i, int64_t j) { M(i, j) = i == j ? 1.0 : 0.0; });
}

Vec diagonal(const Mat &M) {
  Vec d("kint::diag", M.extent(0));
  Kokkos::parallel_for(
      "kint::diag", Range<>(0, M.extent(0)), KOKKOS_LAMBDA(int i) { d(i) = M(i, i); });
  return d;
}

} // namespace detail

DFPlan::DFPlan(const Basis &ao, const Basis &aux, DFOptions opts)
    : m_impl(std::make_unique<Impl>()) {
  auto &im = *m_impl;
  im.ao = ao;
  im.aux = aux;
  im.opts = opts;

  Kokkos::Timer timer;
  // Metric first: its diagonal sets the pair screening scale.
  Mat L = IntegralPlan::coulomb_2c(aux, opts.omega);
  const int naux = aux.nbf();
  double qmax = 0;
  {
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, detail::diagonal(L));
    for (int i = 0; i < naux; ++i)
      qmax = std::max(qmax, std::sqrt(std::abs(h(i))));
  }
  const double tau = opts.pair_threshold / std::max(qmax, 1e-300);
  const auto &sh = ao.shells();
  im.cp = ClassPairs::build_screened(ao, [&](int a, int b) {
    return opts.pair_threshold <= 0 || detail::pair_estimate(sh[a], sh[b]) >= tau;
  });
  // Flattened pair list for gather/scatter/unpack.
  {
    size_t n = 0;
    for (auto &p : im.cp.pairs)
      n += p.extent(0);
    im.pairs = PairList("kint::df::pairs", n);
    im.offsets = Kokkos::View<int64_t *, MemSpace>("kint::df::offsets", n);
    size_t k = 0;
    for (size_t c = 0; c < im.cp.pairs.size(); ++c) {
      const size_t m = im.cp.pairs[c].extent(0);
      Kokkos::deep_copy(Kokkos::subview(im.pairs, std::make_pair(k, k + m), Kokkos::ALL),
                        im.cp.pairs[c]);
      Kokkos::deep_copy(Kokkos::subview(im.offsets, std::make_pair(k, k + m)), im.cp.offsets[c]);
      k += m;
    }
    im.pidx = detail::PackedIndex(im.pairs, im.offsets, ao);
  }
  ExecSpace().fence();
  im.t.metric = timer.seconds();

  im.ws = Workspace(3 * Workspace::bytes_for<double>(im.cp.npf) +
                    2 * Workspace::bytes_for<double>(naux) + 4096);

  timer.reset();
  // A metric that is numerically singular (Cartesian aux bases with high l
  // carry near-duplicate lower-l components) is factorised with the smallest
  // diagonal shift, from 1e-12 of its largest diagonal, that makes it
  // positive definite: directions with eigenvalues far below the shift are
  // suppressed, the rest changed in proportion to shift / eigenvalue.
  detail::add_metric_ridge(L, opts.metric_ridge, opts.ridge_scale);
  Mat M(Kokkos::view_alloc("kint::df::metric", Kokkos::WithoutInitializing), naux, naux);
  Kokkos::deep_copy(M, L);
  for (int k = 0; linalg::potrf_lower(naux, L.data(), naux) != 0; ++k) {
    if (k > 6)
      throw std::runtime_error("kint::DFPlan: aux metric is not positive definite");
    const double shift = 1e-12 * qmax * qmax * std::pow(10.0, k);
    Kokkos::deep_copy(L, M);
    add_to_diagonal(L, shift);
    im.metric_shift = shift;
  }
  im.L = L;
  ExecSpace().fence();
  im.t.metric += timer.seconds();
}

void DFPlan::Impl::fit() const {
  Kokkos::Timer timer;
  const int naux = aux.nbf();
  // every element is written by the 3c kernels
  B = Mat(Kokkos::view_alloc("kint::df::B", Kokkos::WithoutInitializing), cp.npf, naux);
  const auto by_l = shells_by_l(aux);
  for (int lc = 0; lc <= aux.max_l(); ++lc) {
    if (by_l[lc].extent(0) == 0)
      continue;
    detail::coulomb_3c(lc, ao, aux, cp, by_l[lc], BoysTable::instance(),
                       {{}, B, 0, opts.omega * opts.omega});
  }
  ExecSpace().fence();
  t.integrals = timer.seconds();
  timer.reset();
  detail::right_solve_lt(B.data(), cp.npf, L.data(), naux, fit_prec());
  ExecSpace().fence();
  fitted = true;
  t.fit = timer.seconds();
}

size_t DFPlan::Impl::tensor_budget() const {
  return opts.tensor_limit > 0 ? opts.tensor_limit : linalg::free_bytes() / 2;
}

void DFPlan::Impl::ensure_k_workspace() const {
  if (kws.capacity() > 0)
    return;
  const int nbf = ao.nbf(), naux = aux.nbf();
  const int nocc = opts.max_occupied > 0 ? opts.max_occupied : (nbf + 1) / 2;
  kws = Workspace(std::max(k_bytes(std::min(naux, 1), nocc),
                           std::min(opts.workspace_limit, k_bytes(naux, nocc))));
}

void DFPlan::Impl::choose_k(int nocc) const {
  const int nbf = ao.nbf(), naux = aux.nbf();
  const size_t budget = tensor_budget();
  if (opts.k_storage == DFOptions::KStorage::Stored)
    kmode = 0;
  else if (opts.k_storage == DFOptions::KStorage::Direct)
    kmode = 1;
  else {
    const int mocc = opts.max_occupied > 0 ? opts.max_occupied : (nbf + 1) / 2;
    const size_t stored =
        size_t(8) * cp.npf * naux + std::min(opts.workspace_limit, k_bytes(naux, mocc));
    kmode = stored <= budget ? 0 : 1;
  }
  if (kmode == 0)
    return;
  // Aux blocks of whole shells: the integrals (npf x n) and their dense
  // slices (nbf^2 x n) take at most a quarter of the budget.
  const size_t per_fn = size_t(8) * (size_t(cp.npf) + size_t(nbf) * nbf);
  const auto &sh = aux.shells();
  const auto &first = aux.first_bf();
  int maxn = 1;
  for (int s = 0; s < aux.nshells(); ++s)
    maxn = std::max(maxn, nbf_shell(sh[s].l, aux.pure()));
  const int target = int(std::clamp<size_t>(budget / 4 / per_fn, size_t(maxn), size_t(naux)));
  for (int s0 = 0; s0 < aux.nshells();) {
    int s1 = s0 + 1;
    while (s1 < aux.nshells() && first[s1] + nbf_shell(sh[s1].l, aux.pure()) - first[s0] <= target)
      ++s1;
    AuxBlock blk{first[s0], s1 < aux.nshells() ? first[s1] : naux, {}};
    std::vector<std::vector<int>> by(aux.max_l() + 1);
    for (int s = s0; s < s1; ++s)
      by[sh[s].l].push_back(s);
    for (const auto &v : by) {
      ShellList d("kint::df::block_shells", v.size());
      auto h = Kokkos::create_mirror_view(d);
      for (size_t k = 0; k < v.size(); ++k)
        h(k) = v[k];
      Kokkos::deep_copy(d, h);
      blk.by_l.push_back(d);
    }
    blocks.push_back(std::move(blk));
    s0 = s1;
  }
  int nmax = 0;
  for (const auto &b : blocks)
    nmax = std::max(nmax, b.p1 - b.p0);
  // W for every occupied orbital at once if the budget allows, else as
  // many as it does
  const size_t blk_bytes = per_fn * nmax + 4096;
  const size_t w_one = size_t(8) * nbf * naux;
  const size_t nw = std::clamp<size_t>(budget > blk_bytes ? (budget - blk_bytes) / w_one : 1, 1,
                                       size_t(std::max(nocc, 1)));
  dws = Workspace(blk_bytes + nw * w_one + 4096);
}

void DFPlan::Impl::K_direct(const Matrix &C, Matrix &K) const {
  const int nbf = ao.nbf(), naux = aux.nbf(), nocc = int(C.extent(1));
  const int64_t npf = cp.npf;
  const auto prec = fit_prec();
  int nmax = 0;
  for (const auto &b : blocks)
    nmax = std::max(nmax, b.p1 - b.p0);
  const size_t blk_elems = size_t(npf + int64_t(nbf) * nbf) * nmax;
  const size_t w_one = size_t(nbf) * naux;
  const int nw =
      int(std::min<size_t>((dws.capacity() - 8 * blk_elems - 8192) / (8 * w_one), size_t(nocc)));
  if (nw < 1)
    throw std::runtime_error("kint::DFPlan::K: direct workspace too small");
  if (K.extent(0) != size_t(nbf))
    K = Matrix("kint::K", nbf, nbf);
  Workspace::Frame frame(dws);
  auto A = dws.take<double>(size_t(npf) * nmax);
  auto T = dws.take<double>(size_t(nbf) * nbf * nmax);
  auto W = dws.take<double>(w_one * nw);
  const auto &boys = BoysTable::instance();
  for (int i0 = 0; i0 < nocc; i0 += nw) {
    const int ni = std::min(nw, nocc - i0);
    const int64_t R = int64_t(nbf) * ni;
    // W[i + ni m + R P] = sum_l C[l, i0+i] (lm|P)
    for (const auto &blk : blocks) {
      const int n = blk.p1 - blk.p0;
      Mat Ab(A.data(), npf, n);
      for (int lc = 0; lc < int(blk.by_l.size()); ++lc) {
        if (blk.by_l[lc].extent(0) == 0)
          continue;
        detail::coulomb_3c(lc, ao, aux, cp, blk.by_l[lc], boys,
                           {{}, Ab, blk.p0, opts.omega * opts.omega});
      }
      detail::unpack_slices(pidx, nbf, A.data(), npf, n, T);
      // T[l + nbf (m + nbf q)] is symmetric in (l, m): one GEMM for the whole block.
      linalg::gemm(linalg::Op::T, linalg::Op::N, ni, n * nbf, nbf, 1.0,
                   C.data() + size_t(C.stride(1)) * i0, int(C.stride(1)), T.data(), nbf, 0.0,
                   W.data() + size_t(R) * blk.p0, ni, prec);
    }
    detail::right_solve_lt(W.data(), R, L.data(), naux, prec);
    // K += sum_{i, P} W[i, m, P] W[i, n, P]: transpose chunks of W into T
    // as Xt[i + ni q + (ni np) m] and accumulate Xt^T Xt.
    const int pchunk = std::max(1, int((size_t(nbf) * nbf * nmax) / (size_t(nbf) * ni)));
    for (int p0 = 0; p0 < naux; p0 += pchunk) {
      const int np = std::min(pchunk, naux - p0);
      const int64_t kn = int64_t(ni) * np;
      const double *Wp = W.data() + size_t(R) * p0;
      double *Tp = T.data();
      Kokkos::parallel_for(
          "kint::df::transpose_W", Range<>(0, int64_t(nbf) * kn), KOKKOS_LAMBDA(int64_t idx) {
            const int64_t k = idx % kn, m = idx / kn;
            const int i = int(k % ni), q = int(k / ni);
            Tp[idx] = Wp[i + int64_t(ni) * m + R * q];
          });
      const double beta = (i0 == 0 && p0 == 0) ? 0.0 : 1.0;
      linalg::gemm(linalg::Op::T, linalg::Op::N, nbf, nbf, int(kn), 1.0, Tp, int(kn), Tp, int(kn),
                   beta, K.data(), nbf, prec);
    }
  }
}

DFPlan::~DFPlan() = default;
DFPlan::DFPlan(DFPlan &&) noexcept = default;
DFPlan &DFPlan::operator=(DFPlan &&) noexcept = default;
int64_t DFPlan::npair_functions() const { return m_impl->cp.npf; }
int DFPlan::nshell_pairs() const { return int(m_impl->pairs.extent(0)); }
double DFPlan::metric_shift() const { return m_impl->metric_shift; }

const DFPlan::Timings &DFPlan::setup_timings() const { return m_impl->t; }

void DFPlan::J(const Matrix &D, Matrix &J) const {
  const auto &im = *m_impl;
  if (im.opts.omega != 0.0)
    throw std::logic_error("kint::DFPlan::J: a long-range plan fits exchange only");
  const int64_t npf = im.cp.npf;
  const int naux = im.aux.nbf();
  Workspace::Frame frame(im.ws);
  auto Dp = im.ws.take<double>(npf), Jp = im.ws.take<double>(npf);
  auto g = im.ws.take<double>(naux);
  detail::gather_density(im.pairs, im.offsets, im.ao.device(), im.ao.pure(), D, Dp);
  // Fitting B once costs about two direct J builds, and every later J is
  // then two passes over B instead of the integrals: store it whenever it
  // fits, unless K has already chosen to run direct.
  if (!im.fitted && im.kmode != 1 && im.opts.k_storage != DFOptions::KStorage::Direct &&
      size_t(8) * npf * naux <= im.tensor_budget())
    im.fit();
  if (im.fitted) {
    // g_P depends only on column P of B, so J runs over column blocks small
    // enough to stay in cache between the two products: B is read from
    // memory once rather than twice.
    const int blk = int(std::clamp<int64_t>(
        int64_t(linalg::cache_bytes() / 2) / std::max<int64_t>(1, 8 * npf), 1, naux));
    for (int p0 = 0; p0 < naux; p0 += blk) {
      const int nb = std::min(blk, naux - p0);
      const double *Bb = im.B.data() + size_t(p0) * npf;
      linalg::gemv(linalg::Op::T, int(npf), nb, 1.0, Bb, int(npf), Dp.data(), 0.0, g.data() + p0);
      linalg::gemv(linalg::Op::N, int(npf), nb, 1.0, Bb, int(npf), g.data() + p0,
                   p0 == 0 ? 0.0 : 1.0, Jp.data());
    }
  } else {
    // J = A V^-1 A^T D with V = L L^T, both contractions with A by split-RI-J
    if (!im.srij)
      im.srij = std::make_unique<detail::SplitRIJ>(im.ao, im.aux, im.cp);
    im.srij->forward(Dp, g);
    linalg::trsm_lower(linalg::Side::Left, linalg::Op::N, naux, 1, 1.0, im.L.data(), naux, g.data(),
                       naux);
    linalg::trsm_lower(linalg::Side::Left, linalg::Op::T, naux, 1, 1.0, im.L.data(), naux, g.data(),
                       naux);
    im.srij->backward(g, Jp);
  }
  if (J.extent(0) != size_t(im.ao.nbf()))
    J = Matrix("kint::J", im.ao.nbf(), im.ao.nbf());
  Kokkos::deep_copy(J, 0.0);
  detail::scatter_matrix(im.pairs, im.offsets, im.ao.device(), im.ao.pure(), Jp, J);
}

size_t DFPlan::workspace_bytes() const { return m_impl->ws.capacity(); }
bool DFPlan::k_direct() const { return m_impl->kmode == 1; }

#if !KINT_DEVICE
namespace {

// Register-blocked accumulation for NF owner functions across a strip of 32
// orbitals (4 AVX-512 ZMM registers per owner function): Ct_strip is
// [nbf][32], loaded once per partner function and reused across all NF owner
// functions; X is written exactly once at the end.
template <int NF, typename Entry>
inline void contract_shell_strip(const Entry *entries, int nent, const double *Bp_q,
                                 const double *Cts, double *X_base, size_t x_m_stride, int i0,
                                 int len) {
  alignas(64) double acc[NF][32] = {};
  for (int e = 0; e < nent; ++e) {
    const auto &en = entries[e];
    const double *b0 = Bp_q + en.off;
    const double *cp = Cts + size_t(en.partner_bf) * 32;
    const int np = en.n_partner, ss = en.self_stride, ps = en.partner_stride;
    for (int k = 0; k < np; ++k) {
      const double *ck = cp + size_t(k) * 32;
      const double *bk = b0 + k * ps;
#pragma GCC unroll 6
      for (int m = 0; m < NF; ++m) {
        const double v = bk[m * ss];
#pragma GCC unroll 32
        for (int t = 0; t < 32; ++t)
          acc[m][t] += v * ck[t];
      }
    }
  }
  for (int m = 0; m < NF; ++m) {
    double *xm = X_base + size_t(m) * x_m_stride + i0;
    for (int t = 0; t < len; ++t)
      xm[t] = acc[m][t];
  }
}

template <typename Entry>
inline void contract_shell_strip_dyn(int nf_s, const Entry *entries, int nent, const double *Bp_q,
                                     const double *Cts, double *X_base, size_t x_m_stride, int i0,
                                     int len) {
  int m0 = 0;
  for (; m0 + 4 <= nf_s; m0 += 4) {
    alignas(64) double acc[4][32] = {};
    for (int e = 0; e < nent; ++e) {
      const auto &en = entries[e];
      const double *b0 = Bp_q + en.off + m0 * en.self_stride;
      const double *cp = Cts + size_t(en.partner_bf) * 32;
      const int np = en.n_partner, ss = en.self_stride, ps = en.partner_stride;
      for (int k = 0; k < np; ++k) {
        const double *ck = cp + size_t(k) * 32;
        const double *bk = b0 + k * ps;
#pragma GCC unroll 4
        for (int m = 0; m < 4; ++m) {
          const double v = bk[m * ss];
#pragma GCC unroll 32
          for (int t = 0; t < 32; ++t)
            acc[m][t] += v * ck[t];
        }
      }
    }
    for (int m = 0; m < 4; ++m) {
      double *xm = X_base + size_t(m0 + m) * x_m_stride + i0;
      for (int t = 0; t < len; ++t)
        xm[t] = acc[m][t];
    }
  }
  for (; m0 < nf_s; ++m0) {
    alignas(64) double acc[32] = {};
    for (int e = 0; e < nent; ++e) {
      const auto &en = entries[e];
      const double *b0 = Bp_q + en.off + m0 * en.self_stride;
      const double *cp = Cts + size_t(en.partner_bf) * 32;
      const int np = en.n_partner, ps = en.partner_stride;
      for (int k = 0; k < np; ++k) {
        const double *ck = cp + size_t(k) * 32;
        const double v = b0[k * ps];
#pragma GCC unroll 32
        for (int t = 0; t < 32; ++t)
          acc[t] += v * ck[t];
      }
    }
    double *xm = X_base + size_t(m0) * x_m_stride + i0;
    for (int t = 0; t < len; ++t)
      xm[t] = acc[t];
  }
}

} // namespace

// X[i + op (q + n m)] = sum_l C[l, i] B[(l, m), p0 + q] over the packed pair
// blocks, i padded to op (a multiple of 8, the padding zero). One task per
// AO shell owns that shell's rows m, so no two tasks write the same X.
template <typename Entry>
static void contract_packed(const Basis &ao, const std::vector<int> &nf,
                            const std::vector<std::vector<Entry>> &own, const Mat &B,
                            const double *C, int ldc, int nocc, int op, int p0, int n, double *X) {
  const int nbf = ao.nbf(), ns = int(ao.nshells());
  const auto &first = ao.first_bf();
  const int nstrips = (op + 31) / 32;
  // Strip-major C^T: [nstrips][nbf][32], so each 32-orbital strip is dense
  // (nbf * 256 B) and stays hot in each core's L2 cache.
  std::vector<double> Ct(size_t(nstrips) * nbf * 32, 0.0);
  for (int st = 0; st < nstrips; ++st) {
    const int i0 = st * 32, i1 = std::min(i0 + 32, nocc);
    double *dst = Ct.data() + size_t(st) * nbf * 32;
    for (int l = 0; l < nbf; ++l)
      for (int i = i0; i < i1; ++i)
        dst[size_t(l) * 32 + (i - i0)] = C[l + size_t(ldc) * i];
  }
  const int64_t ldb = B.stride(1);
  const double *Bp = B.data();
  const size_t x_m_stride = size_t(op) * n;
  Kokkos::parallel_for(
      "kint::df::contract_packed",
      Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace, Kokkos::Schedule<Kokkos::Dynamic>>(0,
                                                                                                ns),
      [&](int s) {
        const int fs = first[s], nfs = nf[s];
        const auto &entries = own[s];
        const int nent = int(entries.size());
        for (int q = 0; q < n; ++q) {
          const double *Bp_q = Bp + ldb * (p0 + q);
          double *X_base = X + size_t(op) * q + size_t(fs) * x_m_stride;
          for (int st = 0; st < nstrips; ++st) {
            const int i0 = st * 32, len = std::min(32, op - i0);
            const double *Cts = Ct.data() + size_t(st) * nbf * 32;
            switch (nfs) {
            case 1:
              contract_shell_strip<1>(entries.data(), nent, Bp_q, Cts, X_base, x_m_stride, i0, len);
              break;
            case 3:
              contract_shell_strip<3>(entries.data(), nent, Bp_q, Cts, X_base, x_m_stride, i0, len);
              break;
            case 5:
              contract_shell_strip<5>(entries.data(), nent, Bp_q, Cts, X_base, x_m_stride, i0, len);
              break;
            case 6:
              contract_shell_strip<6>(entries.data(), nent, Bp_q, Cts, X_base, x_m_stride, i0, len);
              break;
            default:
              contract_shell_strip_dyn(nfs, entries.data(), nent, Bp_q, Cts, X_base, x_m_stride, i0,
                                       len);
              break;
            }
          }
        }
      });
}
#endif

void DFPlan::K(const Matrix &C, Matrix &K) const {
  const auto &im = *m_impl;
  // B stored by an earlier J is used whatever the budget would have chosen
  if (im.kmode < 0 && im.fitted)
    im.kmode = 0;
  if (im.kmode < 0)
    im.choose_k(int(C.extent(1)));
  if (im.kmode == 1) {
    im.K_direct(C, K);
    return;
  }
  if (!im.fitted)
    im.fit();
  im.ensure_k_workspace();
  const int nbf = im.ao.nbf(), naux = im.aux.nbf(), nocc = int(C.extent(1));
  const double kflops = 4.0 * nbf * double(nbf) * naux * nocc;
  const bool ozk = im.use_ozaki(kflops);
  const auto prec = im.k_prec();
  const int q = im.opts.k_moduli;
  int nb = im.opts.k_batch > 0 ? std::min(im.opts.k_batch, naux) : naux;
  while (nb > 1 && im.k_bytes(nb, nocc) > im.kws.available())
    nb = nb * 3 / 4;
  if (im.k_bytes(nb, nocc) > im.kws.available())
    throw std::runtime_error("kint::DFPlan::K: workspace too small for one aux "
                             "function; raise workspace_limit");
  if (K.extent(0) != size_t(nbf))
    K = Matrix("kint::K", nbf, nbf);

#if !KINT_DEVICE
  if (!ozk) {
    // When B is moderately dense (>25% of the AO triangle), L3-tiled dense
    // unpack + BLAS dgemm(C^T T) + symmetric dsyrk(X^T X) runs at full BLAS
    // AVX-512 throughput (~2-3x faster than scalar-scattered contract_packed).
    const size_t tri = size_t(nbf) * (nbf + 1) / 2;
    if (size_t(im.cp.npf) * 4 >= tri) {
      const size_t per_aux = size_t(8) * (size_t(nbf) * nbf + size_t(nbf) * nocc);
      const int nt = std::max(1, Kokkos::DefaultHostExecutionSpace::impl_max_hardware_threads());
      const size_t budget = std::max(size_t(16) << 20, linalg::cache_bytes() / 2);
      int hnb = int(std::clamp<size_t>(budget / std::max<size_t>(1, per_aux), 1, size_t(nb)));
      if (hnb >= nt)
        hnb = (hnb / nt) * nt;
      else if (nt <= nb && size_t(nt) * per_aux <= linalg::cache_bytes() * 2 / 3)
        hnb = nt;
      const size_t tneed = size_t(nbf) * nbf * hnb, xneed = size_t(nocc) * nbf * hnb;
      if (im.host_X.extent(0) < tneed + xneed)
        im.host_X = Kokkos::View<double *, Kokkos::HostSpace>(
            Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::df::host_TX"), tneed + xneed);
      double *Tp = im.host_X.data();
      double *Xp = Tp + tneed;
      const int64_t ldb = im.B.stride(1), np = im.pairs.extent(0);
      const double *Bp = im.B.data();
      const auto &first = im.ao.first_bf();
      if (im.shell_nf.empty()) {
        const int ns = int(im.ao.nshells());
        const bool pure = im.ao.pure();
        im.shell_nf.resize(ns);
        for (int s = 0; s < ns; ++s)
          im.shell_nf[s] = nbf_shell(im.ao.shells()[s].l, pure);
      }
      for (int p0 = 0; p0 < naux; p0 += hnb) {
        const int n = std::min(hnb, naux - p0);
        // Sequential streaming read of each aux column of B -> T[l + nbf (q + n m)]
        Kokkos::parallel_for(
            "kint::df::host_unpack", Range<>(0, n), [&](int q) {
              const double *bq = Bp + ldb * (p0 + q);
              for (int m = 0; m < nbf; ++m)
                std::fill_n(Tp + size_t(nbf) * (q + size_t(n) * m), nbf, 0.0);
              for (int64_t ip = 0; ip < np; ++ip) {
                const int s0 = im.pairs(ip, 0), s1 = im.pairs(ip, 1);
                const int n0 = im.shell_nf[s0], n1 = im.shell_nf[s1];
                const int f0 = first[s0], f1 = first[s1];
                const double *b = bq + im.offsets(ip);
                for (int j = 0; j < n1; ++j) {
                  double *dst = Tp + size_t(nbf) * (q + size_t(n) * (f1 + j)) + f0;
                  for (int i = 0; i < n0; ++i)
                    dst[i] = b[i + n0 * j];
                }
                if (s0 != s1) {
                  for (int i = 0; i < n0; ++i) {
                    double *dst = Tp + size_t(nbf) * (q + size_t(n) * (f0 + i)) + f1;
                    for (int j = 0; j < n1; ++j)
                      dst[j] = b[i + n0 * j];
                  }
                }
              }
            });
        linalg::gemm(linalg::Op::T, linalg::Op::N, nocc, n * nbf, nbf, 1.0, C.data(),
                     int(C.stride(1)), Tp, nbf, 0.0, Xp, nocc, prec);
        linalg::syrk_lower(linalg::Op::T, nbf, nocc * n, 1.0, Xp, nocc * n, p0 == 0 ? 0.0 : 1.0,
                           K.data(), nbf);
      }
      for (int j = 0; j < nbf; ++j)
        for (int i = j + 1; i < nbf; ++i)
          K(j, i) = K(i, j);
      return;
    }
    // Sparse regime: X straight from the packed blocks, then K = X^T X via DSYRK
    if (im.shell_own.empty()) {
      const int ns = int(im.ao.nshells());
      const bool pure = im.ao.pure();
      const auto &first = im.ao.first_bf();
      im.shell_nf.resize(ns);
      for (int s = 0; s < ns; ++s)
        im.shell_nf[s] = nbf_shell(im.ao.shells()[s].l, pure);
      im.shell_own.resize(ns);
      const int64_t np = im.pairs.extent(0);
      for (int64_t ip = 0; ip < np; ++ip) {
        const int s0 = im.pairs(ip, 0), s1 = im.pairs(ip, 1);
        const int n0 = im.shell_nf[s0], n1 = im.shell_nf[s1];
        const int64_t off = im.offsets(ip);
        // side 0: owner s1 (stride n0), partner s0 (stride 1)
        im.shell_own[s1].push_back({off, first[s0], n0, n0, 1});
        // side 1: owner s0 (stride 1), partner s1 (stride n0)
        if (s0 != s1)
          im.shell_own[s0].push_back({off, first[s1], n1, 1, n0});
      }
    }
    const int op = (nocc + 7) / 8 * 8;
    const size_t xneed = size_t(op) * nb * nbf;
    if (im.host_X.extent(0) < xneed)
      im.host_X = Kokkos::View<double *, Kokkos::HostSpace>(
          Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::df::host_X"), xneed);
    for (int p0 = 0; p0 < naux; p0 += nb) {
      const int n = std::min(nb, naux - p0);
      contract_packed(im.ao, im.shell_nf, im.shell_own, im.B, C.data(), int(C.stride(1)), nocc, op,
                      p0, n, im.host_X.data());
      linalg::syrk_lower(linalg::Op::T, nbf, op * n, 1.0, im.host_X.data(), op * n,
                         p0 == 0 ? 0.0 : 1.0, K.data(), nbf);
    }
    // Mirror lower triangle into upper triangle.
    for (int j = 0; j < nbf; ++j)
      for (int i = j + 1; i < nbf; ++i)
        K(j, i) = K(i, j);
    return;
  }
#endif
  Workspace &ws = im.kws;
  Workspace::Frame frame(ws);
  auto T = ws.take<double>(size_t(nbf) * nbf * nb);
  auto X = ws.take<double>(size_t(nocc) * nb * nbf);
  ozaki::Operand Cop;
  const int bits1 = ozaki::bits_for(q, nbf);
  if (ozk) // rows of C^T, reused by every batch
    Cop = ozaki::prepare_left(linalg::Op::T, nocc, nbf, C.data(), int(C.stride(1)), q, bits1, &ws);
  for (int p0 = 0; p0 < naux; p0 += nb) {
    const int n = std::min(nb, naux - p0);
    Workspace::Frame batch(ws);
    const double beta = p0 == 0 ? 0.0 : 1.0;
    if (ozk) {
      // T[l + nbf (q + n m)], X[i, q, m] = sum_l C[l, i] T[l, q, m], K += X^T X
      // with the operand prepared once for both sides
      detail::unpack_batch(im.pidx, nbf, im.B, p0, n, T);
      auto Top = ozaki::prepare_right(linalg::Op::N, nbf, n * nbf, T.data(), nbf, q, bits1, &ws);
      ozaki::gemm(Cop, Top, 1.0, 0.0, X.data(), nocc, &ws);
      const int bits2 = ozaki::bits_for(q, nocc * n);
      auto Xop =
          ozaki::prepare_left(linalg::Op::T, nbf, nocc * n, X.data(), nocc * n, q, bits2, &ws);
      ozaki::gemm(Xop, Xop, 1.0, beta, K.data(), nbf, &ws);
    } else if (prec == linalg::Precision::FP64Emulated && linalg::has_fp64_emulation()) {
      // On cuBLAS fixed-point emulation, C^T T (TN, small M) and X^T X (TN)
      // match the high-throughput GEMM shapes benchmarked in gemm_bench.
      detail::unpack_batch(im.pidx, nbf, im.B, p0, n, T);
      linalg::gemm(linalg::Op::T, linalg::Op::N, nocc, n * nbf, nbf, 1.0, C.data(),
                   int(C.stride(1)), T.data(), nbf, 0.0, X.data(), nocc, prec);
      linalg::gemm(linalg::Op::T, linalg::Op::N, nbf, nbf, nocc * n, 1.0, X.data(), nocc * n,
                   X.data(), nocc * n, beta, K.data(), nbf, prec);
    } else {
      // T[l + nbf (m + nbf q)], a slice per aux function; then
      // X'[m + nbf (q + n i)] = sum_l T[l, m, q] C[l, i] and K += X' X'^T, the
      // second product NT (as TN, X^T X runs at half the rate on rocBLAS)
      detail::unpack_slices(im.pidx, nbf, im.B.data() + size_t(im.B.stride(1)) * p0,
                            int64_t(im.B.stride(1)), n, T);
      linalg::gemm(linalg::Op::T, linalg::Op::N, n * nbf, nocc, nbf, 1.0, T.data(), nbf, C.data(),
                   int(C.stride(1)), 0.0, X.data(), n * nbf, prec);
      linalg::gemm(linalg::Op::N, linalg::Op::T, nbf, nbf, n * nocc, 1.0, X.data(), nbf, X.data(),
                   nbf, beta, K.data(), nbf, prec);
    }
  }
}

} // namespace kint

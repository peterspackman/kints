#pragma once
// IntegralPlan's state and the per-class launchers of its one-, two- and
// three-centre integrals.
#include <algorithm>
#include <array>
#include <cmath>
#include <kint/core/boys.h>
#include <kint/eri.h>
#include <kint/integrals.h>
#include <memory>
#include <utility>
#include <vector>

namespace kint {

using PairList = Kokkos::View<int *[2], MemSpace>;
using ShellList = Kokkos::View<int *, MemSpace>;

// Shell pairs (a >= b by index) grouped by class (la, lb), la >= lb; the pair
// is stored larger-l first.
struct ClassPairs {
  std::vector<std::array<int, 2>> classes; // (la, lb)
  std::vector<PairList> pairs;
  // Packed storage: offsets of each pair's [na x nb] block, per class.
  std::vector<Kokkos::View<int64_t *, MemSpace>> offsets;
  // Device-only pre-flattened surviving bra primitive pairs per class
  // (p, 0.5/p, base_pref, P[3], PA[3], PB[3]), sorted by surviving count.
  std::vector<Kokkos::View<int *, MemSpace>> prim_off;
  std::vector<Kokkos::View<double *[12], MemSpace>> prim_data;
  int64_t npf{0};
  static ClassPairs build(const Basis &b, bool with_bra_prims = false);
  // Only pairs passing keep(a, b), with packed offsets laid out class by class.
  template <typename Keep> static ClassPairs build_screened(const Basis &b, Keep &&keep);
};

// Shells grouped by l.
std::vector<ShellList> shells_by_l(const Basis &b);

namespace detail {
inline int count_surviving_prims(const Shell &sa, const Shell &sb) {
  const double dx = sa.center[0] - sb.center[0], dy = sa.center[1] - sb.center[1],
               dz = sa.center[2] - sb.center[2];
  const double ab2 = dx * dx + dy * dy + dz * dz;
  int n = 0;
  for (double a : sa.exponents)
    for (double b : sb.exponents)
      if (a * b / (a + b) * ab2 <= 42.0)
        ++n;
  return n;
}

inline void build_bra_prims_class(const Basis &bs, const std::vector<std::array<int, 3>> &bk,
                                  Kokkos::View<int *, MemSpace> &off_out,
                                  Kokkos::View<double *[12], MemSpace> &data_out) {
  constexpr double two_pi_5_2 = 34.986836655249725693;
  const auto &sh = bs.shells();
  const size_t n = bk.size();
  size_t ntot = 0;
  for (const auto &e : bk)
    ntot += size_t(e[0]);
  off_out = Kokkos::View<int *, MemSpace>(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::bra_prim_off"), n + 1);
  data_out = Kokkos::View<double *[12], MemSpace>(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::bra_prim_data"),
      std::max<size_t>(ntot, 1));
  auto ho = Kokkos::create_mirror_view(off_out);
  auto hd = Kokkos::create_mirror_view(data_out);
  size_t q = 0;
  ho(0) = 0;
  for (size_t k = 0; k < n; ++k) {
    const auto &sa = sh[bk[k][1]], &sb = sh[bk[k][2]];
    const auto &A = sa.center, &B = sb.center;
    const double ab2 = (A[0] - B[0]) * (A[0] - B[0]) + (A[1] - B[1]) * (A[1] - B[1]) +
                       (A[2] - B[2]) * (A[2] - B[2]);
    for (size_t ia = 0; ia < sa.exponents.size(); ++ia)
      for (size_t ib = 0; ib < sb.exponents.size(); ++ib) {
        const double a = sa.exponents[ia], b = sb.exponents[ib];
        const double p = a + b, ip = 1.0 / p;
        const double mu = a * b * ip * ab2;
        if (mu > 42.0)
          continue;
        const double pref = two_pi_5_2 * ip * sa.coefficients[ia] * sb.coefficients[ib] *
                            std::exp(-mu);
        hd(q, 0) = p;
        hd(q, 1) = 0.5 * ip;
        hd(q, 2) = pref;
        for (int d = 0; d < 3; ++d) {
          const double P = (a * A[d] + b * B[d]) * ip;
          hd(q, 3 + d) = P;
          hd(q, 6 + d) = P - A[d];
          hd(q, 9 + d) = P - B[d];
        }
        ++q;
      }
    ho(k + 1) = int(q);
  }
  Kokkos::deep_copy(off_out, ho);
  Kokkos::deep_copy(data_out, hd);
}
} // namespace detail

template <typename Keep> ClassPairs ClassPairs::build_screened(const Basis &b, Keep &&keep) {
  const auto &sh = b.shells();
  const int nl = b.max_l() + 1;
  // [nsurv, s0, s1] per bucket so pairs are sorted by surviving primitive-pair count.
  std::vector<std::vector<std::array<int, 3>>> buckets(nl * nl);
  for (int i = 0; i < b.nshells(); ++i)
    for (int j = 0; j <= i; ++j) {
      if (!keep(i, j))
        continue;
      int s0 = i, s1 = j;
      if (sh[s0].l < sh[s1].l)
        std::swap(s0, s1);
      const int nsurv = detail::count_surviving_prims(sh[s0], sh[s1]);
      buckets[sh[s0].l * nl + sh[s1].l].push_back({nsurv, s0, s1});
    }
  ClassPairs cp;
  const auto nf = [&](int s) {
    const int l = sh[s].l;
    return b.pure() ? 2 * l + 1 : (l + 1) * (l + 2) / 2;
  };
  for (int la = 0; la < nl; ++la)
    for (int lb = 0; lb <= la; ++lb) {
      auto &bk = buckets[la * nl + lb];
      if (bk.empty())
        continue;
      std::sort(bk.begin(), bk.end());
      const size_t n = bk.size();
      PairList d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::pairs"), n);
      Kokkos::View<int64_t *, MemSpace> o(
          Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::pair_offsets"), n);
      auto h = Kokkos::create_mirror_view(d);
      auto ho = Kokkos::create_mirror_view(o);
      for (size_t k = 0; k < n; ++k) {
        h(k, 0) = bk[k][1];
        h(k, 1) = bk[k][2];
        ho(k) = cp.npf;
        cp.npf += nf(bk[k][1]) * nf(bk[k][2]);
      }
      Kokkos::deep_copy(d, h);
      Kokkos::deep_copy(o, ho);
      cp.classes.push_back({la, lb});
      cp.pairs.push_back(d);
      cp.offsets.push_back(o);
      if constexpr (device_build) {
        Kokkos::View<int *, MemSpace> poff;
        Kokkos::View<double *[12], MemSpace> pdata;
        detail::build_bra_prims_class(b, bk, poff, pdata);
        cp.prim_off.push_back(poff);
        cp.prim_data.push_back(pdata);
      }
    }
  return cp;
}

struct IntegralPlan::Impl {
  Basis ao;
  BoysTable boys;
  ClassPairs pairs;
  // device builds: the shell pairs of the 3c gradient, on first use, and
  // those of the last aux basis
  mutable std::shared_ptr<const ERIPlan::Impl> grad_pairs, grad_aux;
};

namespace detail {
struct Grad3cLaunch {
  const double *G; // [n][n][naux] column-major
  int n, naux;
  double *grad; // [nthreads][nshell_ao + nshell_aux][3]
  int nshell_ao, nshell_tot;
  double omega2{0.0}; // erf(omega r) / r for omega2 = omega^2 > 0, else 1/r
};
// Aux shells in lanes of W, ordered by primitive count; -1 pads.
using AuxChunks = Kokkos::View<int **, Kokkos::LayoutRight, MemSpace>;
AuxChunks aux_chunks(const Basis &aux, const ShellList &shells);
// A gradient class (pairs against aux chunks) as n tasks, run on the calling
// thread; every job of a gradient goes into one host launch.
struct Grad3cJob {
  virtual ~Grad3cJob() = default;
  virtual void run(int64_t task) const = 0;
  int64_t n{0};
  int cost{0}; // total angular momentum, to start the heaviest first
};
void run_grad_jobs(std::vector<std::unique_ptr<Grad3cJob>> &jobs);
template <int LC, int LA, int LB>
std::unique_ptr<Grad3cJob> coulomb_3c_grad_job(const Basis &ao, const Basis &aux, PairList pairs,
                                               const AuxChunks &chunks, const BoysTable &boys,
                                               const Grad3cLaunch &g);
template <int LQ, int LP>
std::unique_ptr<Grad3cJob> coulomb_2c_grad_job(const Basis &aux, PairList pairs,
                                               const AuxChunks &chunks, const BoysTable &boys,
                                               const Grad3cLaunch &g);
struct Out3c {
  Tensor3 full;
  Kokkos::View<double **, Kokkos::LayoutLeft, MemSpace> packed;
  int col0{0};        // packed column of aux function col0 is 0
  double omega2{0.0}; // erf(omega r) / r for omega2 = omega^2 > 0, else 1/r
  Kokkos::View<const int *, MemSpace> prim_off;
  Kokkos::View<const double *[12], MemSpace> prim_data;
  ExecSpace space{};
};
// Per-class launchers, explicitly instantiated in generated TUs (the
// *_impl.h headers hold the bodies; see src/CMakeLists.txt for the packing).

// One-electron block of class (LA, LB): OP 0 overlap, 1 kinetic, 2 nuclear.
template <int LA, int LB>
void launch_multipole(const Basis &ao, PairList pairs, const double origin[3], int ncomp,
                      Tensor3 out, const ExecSpace &space = ExecSpace());
template <int LA, int LB, int OP>
void launch_one_electron(const Basis &ao, PairList pairs,
                         Kokkos::View<const double *[4], MemSpace> charges, const BoysTable &boys,
                         Matrix out, const ExecSpace &space = ExecSpace());
// (P|Q) of class (LP, LQ).
template <int LP, int LQ>
void launch_coulomb_2c(const Basis &aux, PairList pairs, const BoysTable &boys, Matrix out,
                       double omega2 = 0.0, const ExecSpace &space = ExecSpace());
// (ab|c) of AO class (LA, LB), aux shells of l == LC.
template <int LC, int LA, int LB>
void launch_coulomb_3c(const Basis &ao, const Basis &aux, PairList pairs,
                       Kokkos::View<const int64_t *, MemSpace> offsets, const ShellList &aux_shells,
                       const BoysTable &boys, Out3c out);

// (ab|c) for every AO class, aux shells of l == lc.
void coulomb_3c(int lc, const Basis &ao, const Basis &aux, const ClassPairs &cp,
                const ShellList &aux_shells, const BoysTable &boys, Out3c out);
// (ab|c) for all aux angular momenta and AO classes together (LPT multi-stream on device).
void coulomb_3c_all(const Basis &ao, const Basis &aux, const ClassPairs &cp,
                    const std::vector<ShellList> &by_l, const BoysTable &boys, Out3c out);
} // namespace detail

} // namespace kint

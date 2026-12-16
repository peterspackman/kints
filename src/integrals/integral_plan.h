#pragma once
// IntegralPlan's state and the per-class launchers of its one-, two- and
// three-centre integrals.
#include <array>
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
  int64_t npf{0};
  static ClassPairs build(const Basis &b);
  // Only pairs passing keep(a, b), with packed offsets laid out class by class.
  template <typename Keep> static ClassPairs build_screened(const Basis &b, Keep &&keep);
};

// Shells grouped by l.
std::vector<ShellList> shells_by_l(const Basis &b);

template <typename Keep> ClassPairs ClassPairs::build_screened(const Basis &b, Keep &&keep) {
  const auto &sh = b.shells();
  const int nl = b.max_l() + 1;
  std::vector<std::vector<int>> buckets(nl * nl);
  for (int i = 0; i < b.nshells(); ++i)
    for (int j = 0; j <= i; ++j) {
      if (!keep(i, j))
        continue;
      int s0 = i, s1 = j;
      if (sh[s0].l < sh[s1].l)
        std::swap(s0, s1);
      auto &bk = buckets[sh[s0].l * nl + sh[s1].l];
      bk.push_back(s0);
      bk.push_back(s1);
    }
  ClassPairs cp;
  const auto nf = [&](int s) {
    const int l = sh[s].l;
    return b.pure() ? 2 * l + 1 : (l + 1) * (l + 2) / 2;
  };
  for (int la = 0; la < nl; ++la)
    for (int lb = 0; lb <= la; ++lb) {
      const auto &bk = buckets[la * nl + lb];
      if (bk.empty())
        continue;
      const size_t n = bk.size() / 2;
      PairList d("kint::pairs", n);
      Kokkos::View<int64_t *, MemSpace> o("kint::pair_offsets", n);
      auto h = Kokkos::create_mirror_view(d);
      auto ho = Kokkos::create_mirror_view(o);
      for (size_t k = 0; k < n; ++k) {
        h(k, 0) = bk[2 * k];
        h(k, 1) = bk[2 * k + 1];
        ho(k) = cp.npf;
        cp.npf += nf(bk[2 * k]) * nf(bk[2 * k + 1]);
      }
      Kokkos::deep_copy(d, h);
      Kokkos::deep_copy(o, ho);
      cp.classes.push_back({la, lb});
      cp.pairs.push_back(d);
      cp.offsets.push_back(o);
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
};
// Per-class launchers, explicitly instantiated in generated TUs (the
// *_impl.h headers hold the bodies; see src/CMakeLists.txt for the packing).

// One-electron block of class (LA, LB): OP 0 overlap, 1 kinetic, 2 nuclear.
template <int LA, int LB>
void launch_multipole(const Basis &ao, PairList pairs, const double origin[3], int ncomp,
                      Tensor3 out);
template <int LA, int LB, int OP>
void launch_one_electron(const Basis &ao, PairList pairs,
                         Kokkos::View<const double *[4], MemSpace> charges, const BoysTable &boys,
                         Matrix out);
// (P|Q) of class (LP, LQ).
template <int LP, int LQ>
void launch_coulomb_2c(const Basis &aux, PairList pairs, const BoysTable &boys, Matrix out,
                       double omega2 = 0.0);
// (ab|c) of AO class (LA, LB), aux shells of l == LC.
template <int LC, int LA, int LB>
void launch_coulomb_3c(const Basis &ao, const Basis &aux, PairList pairs,
                       Kokkos::View<const int64_t *, MemSpace> offsets, const ShellList &aux_shells,
                       const BoysTable &boys, Out3c out);

// (ab|c) for every AO class, aux shells of l == lc.
void coulomb_3c(int lc, const Basis &ao, const Basis &aux, const ClassPairs &cp,
                const ShellList &aux_shells, const BoysTable &boys, Out3c out);
} // namespace detail

} // namespace kint

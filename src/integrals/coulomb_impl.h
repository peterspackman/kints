#pragma once
#include "core/env.h"
#include "integrals/kernels_coulomb.h"
#if !KINT_DEVICE
#include "integrals/kernels_coulomb_simd.h"
#include <algorithm>
#include <numeric>
#endif
#include "integrals/integral_plan.h"
#include <cstdio>
#include <cstdlib>
#include <string>

namespace kint::detail {

template <int LP, int LQ>
void launch_coulomb_2c(const Basis &aux, PairList pairs, const BoysTable &boys, Matrix out,
                       double omega2, const ExecSpace &space) {
  Coulomb2cKernel<LP, LQ> k{aux.device(), pairs, boys.data.data(), out, aux.pure()};
  k.omega2 = omega2;
  Kokkos::parallel_for("kint::coulomb_2c", Range<>(space, 0, pairs.extent(0)), k);
}

enum class ThreeCAlgo : int { Thread = 0, Team = 1 };

// Per class: a thread per item (or per item and ket function) while its
// state fits in registers, else a team per item with the shared parts in
// team scratch. Chosen on benzene and paxlovid def2-QZVP / universal-jkfit
// (bench/df_bench in a KINT_ALGORITHM_SWEEP build).
// On the host the per-thread state lives on the stack, so the thread kernel
// is used throughout.
constexpr ThreeCAlgo coulomb_3c_algo(int lc, int la, int lb) {
  if (!device_build)
    return ThreeCAlgo::Thread;
  return la + lb >= 8 ? ThreeCAlgo::Team : ThreeCAlgo::Thread;
}

constexpr bool coulomb_3c_compiled(ThreeCAlgo a, int lc, int la, int lb) {
#ifdef KINT_ALGORITHM_SWEEP
  return true;
#else
  return a == coulomb_3c_algo(lc, la, lb);
#endif
}

inline ThreeCAlgo coulomb_3c_algo_runtime(int lc, int la, int lb) {
#ifdef KINT_ALGORITHM_SWEEP
  if (const char *e = std::getenv("KINT_3C_ALGO")) {
    const ThreeCAlgo a = std::string(e) == "team" ? ThreeCAlgo::Team : ThreeCAlgo::Thread;
    if (coulomb_3c_compiled(a, lc, la, lb))
      return a;
  }
#endif
  return coulomb_3c_algo(lc, la, lb);
}

template <int LC, int LA, int LB>
void launch_coulomb_3c(const Basis &ao, const Basis &aux, PairList pairs,
                       Kokkos::View<const int64_t *, MemSpace> offsets, const ShellList &aux_shells,
                       const BoysTable &boys, Out3c out) {
  const bool profile = profiling();
  if (profile)
    out.space.fence();
  Kokkos::Timer t;
  const int64_t nitem = int64_t(pairs.extent(0)) * aux_shells.extent(0);
  const ThreeCAlgo algo = coulomb_3c_algo_runtime(LC, LA, LB);
#if !KINT_DEVICE
  if (host_simd()) {
    // lanes of aux shells with equal primitive counts where possible
    const int ns = int(aux_shells.extent(0));
    auto ah = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, aux_shells);
    const auto np = aux.device().nprim;
    std::vector<int> order(ns);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int x, int y) { return np(ah(x)) < np(ah(y)); });
    constexpr int W = simd::W;
    const int nchunk = (ns + W - 1) / W;
    Kokkos::View<int **, Kokkos::LayoutRight, MemSpace> chunks("kint::3c::chunks", nchunk, W);
    for (int k = 0; k < nchunk * W; ++k)
      chunks(k / W, k % W) = k < ns ? ah(order[k]) : -1;
    Coulomb3cSimdKernel<LA, LB, LC> k{ao.device(),      aux.device(), pairs,      chunks,
                                      boys.data.data(), out.full,     out.packed, offsets,
                                      ao.pure(),        aux.pure(),   out.col0};
    k.omega2 = out.omega2;
    Kokkos::parallel_for("kint::coulomb_3c_simd",
                         Range<Kokkos::Schedule<Kokkos::Dynamic>, Kokkos::IndexType<int64_t>>(
                             0, int64_t(pairs.extent(0)) * nchunk),
                         k);
  } else
#endif
  {
    if constexpr (coulomb_3c_compiled(ThreeCAlgo::Thread, LC, LA, LB)) {
      if (algo == ThreeCAlgo::Thread) {
        using Kern = Coulomb3cKernel<LA, LB, LC>;
        Kern k{ao.device(), aux.device(), pairs,        aux_shells, boys.data.data(),
               out.full,    out.packed,   offsets,      ao.pure(),  aux.pure(),
               out.col0,    out.omega2,   out.prim_off, out.prim_data};
        const int64_t n = nitem * (Kern::SPLIT ? nbf_shell(LC, aux.pure()) : 1);
        Kokkos::parallel_for("kint::coulomb_3c", Range<Kokkos::IndexType<int64_t>>(out.space, 0, n),
                             k);
      }
    }
    if constexpr (coulomb_3c_compiled(ThreeCAlgo::Team, LC, LA, LB)) {
      if (algo == ThreeCAlgo::Team && nitem > 0) {
        using Kern = Coulomb3cTeamKernel<LA, LB, LC>;
        Kern k{ao.device(), aux.device(), pairs,        aux_shells, boys.data.data(),
               out.full,    out.packed,   offsets,      ao.pure(),  aux.pure(),
               out.col0,    out.omega2,   out.prim_off, out.prim_data};
        const int team = !device_build ? 1 : Kern::TEAM;
        Kokkos::parallel_for("kint::coulomb_3c_team",
                             Teams<Kern::TEAM>(out.space, int(nitem), team)
                                 .set_scratch_size(0, Kokkos::PerTeam(Kern::scratch_bytes())),
                             k);
      }
    }
  }
  if (profile) {
    out.space.fence();
    const double s = t.seconds();
    const double nint = double(nitem) * nbf_shell(LA, ao.pure()) * nbf_shell(LB, ao.pure()) *
                        nbf_shell(LC, aux.pure());
    std::printf("3c (%d%d|%d) items %9lld  %8.3f ms  %7.2f Gint/s\n", LA, LB, LC, (long long)nitem,
                s * 1e3, nint / s * 1e-9);
  }
}

} // namespace kint::detail

#define KINT_INSTANTIATE_COULOMB_2C(LP, LQ)                                                        \
  template void launch_coulomb_2c<LP, LQ>(const Basis &, PairList, const BoysTable &, Matrix,      \
                                          double, const ExecSpace &);
#define KINT_INSTANTIATE_COULOMB_3C(LC, LA, LB)                                                    \
  template void launch_coulomb_3c<LC, LA, LB>(const Basis &, const Basis &, PairList,              \
                                              Kokkos::View<const int64_t *, MemSpace>,             \
                                              const ShellList &, const BoysTable &, Out3c);

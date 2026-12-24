#pragma once
// The device four-centre launch, included only by the generated per-class TUs.
#include "eri/kernels_4c_dev.h"
#include <algorithm>

namespace kint::detail {

template <int LA, int LB, int LC, int LD, typename Real> int eri_grad_dev(EriDevArgs &a) {
  using K = EriGradDevKernel<LA, LB, LC, LD, Real>;
  if (a.nbra == 0 || a.nket == 0)
    return 1;
  if (a.mode == EriDevMode::Gradient) {
    // a thread per quartet: see below; a team per quartet: ~4096 teams, each
    // with at least two kets
    if constexpr (K::THREAD)
      // a team of kets each, or for small launches more segments (to ~2048
      // teams) with the threads splitting their kets' primitives
      a.nseg = std::max(
          1, std::min({eri_dev_max_seg, a.nket,
                       std::max((a.nket + K::TEAM - 1) / K::TEAM, (2048 + a.nbra - 1) / a.nbra)}));
    else
      a.nseg =
          std::max(1, std::min({(4096 + a.nbra - 1) / a.nbra, eri_dev_max_seg, (a.nket + 1) / 2}));
  } else {
    a.nseg = 1;
  }
  Kokkos::parallel_for(
      "kint::eri::dev",
      Teams<K::TEAM>(a.space, a.nbra * a.nseg, K::TEAM)
          .set_scratch_size(K::LEVEL1 ? 1 : 0, Kokkos::PerTeam(K::scratch_bytes())),
      K{a});
  return a.nseg;
}

template <int LA, int LB> void eri_tables_dev(const EriDevClass &c, bool pure, bool pure_b) {
  using K = EriTablesKernel<LA, LB>;
  if (c.nprim > 0)
    Kokkos::parallel_for("kint::eri::tables",
                         Range<Kokkos::IndexType<int64_t>>(0, int64_t(c.nprim) * K::NCOL),
                         K{c.prim.data(), c.etab.data(), pure, pure_b});
}

} // namespace kint::detail

#define KINT_INSTANTIATE_ERI_TABLES_DEV(LA, LB)                                                    \
  template void eri_tables_dev<LA, LB>(const EriDevClass &, bool, bool);
#define KINT_INSTANTIATE_ERI_GRAD_DEV(LA, LB, LC, LD, REAL)                                        \
  template int eri_grad_dev<LA, LB, LC, LD, REAL>(EriDevArgs &);

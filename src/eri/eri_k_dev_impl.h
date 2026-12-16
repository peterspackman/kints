#pragma once
// The device exchange launch, included only by the generated per-class TUs.
#include "eri/kernels_4c_k_dev.h"

namespace kint::detail {

template <int LP, int LQ, typename Real> void eri_k_dev(const EriKArgs &a) {
  if (a.nshb == 0 || a.nshk == 0)
    return;
  auto run = [&](auto kern) {
    using K = decltype(kern);
    Kokkos::parallel_for("kint::eri::k",
                         Teams<K::TEAM>(a.space, a.nshb * a.nshk, K::TEAM)
                             .set_scratch_size(0, Kokkos::PerTeam(K::scratch_bytes(a))),
                         kern);
  };
  // the smallest classes' pairs of pairs are too small to share among a
  // team's threads
  if constexpr (LP + LQ <= 2)
    run(EriKThreadKernel<LP, LQ, Real>{a});
  else
    run(EriKDevKernel<LP, LQ, Real>{a});
}

} // namespace kint::detail

#define KINT_INSTANTIATE_ERI_K_DEV(LP, LQ, REAL)                                                   \
  template void eri_k_dev<LP, LQ, REAL>(const EriKArgs &);

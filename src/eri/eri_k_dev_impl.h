#pragma once
// The device exchange launch, included only by the generated per-class TUs.
#include "eri/kernels_4c_k_dev.h"
#include <algorithm>

namespace kint::detail {

template <int LP, int LQ, typename Real> void eri_k_dev(const EriKArgs &a) {
  if (a.nshb == 0 || a.nshk == 0)
    return;
  const bool same = (a.bsh == a.ksh);
  const int nblk = same ? a.nshb * (a.nshb + 1) / 2 : a.nshb * a.nshk;
  int nseg = 1;
  if constexpr (device_build) {
    // Small class pairs (e.g. (22|22), (21|22), (11|11)) have far fewer owner
    // blocks than SMs: split each owner block across nseg teams and reduce
    // with one atomic_add per output element at the end.
    if (nblk < 1024)
      nseg = std::clamp(1024 / std::max(1, nblk), 1, 16);
  }
  auto run = [&](auto kern) {
    using K = decltype(kern);
    Kokkos::parallel_for("kint::eri::k",
                         Teams<K::TEAM>(a.space, nblk * nseg, K::TEAM)
                             .set_scratch_size(0, Kokkos::PerTeam(K::scratch_bytes(a))),
                         kern);
  };
  // Thread-per-primitive-quartet kernel with streaming h (zero W[NHB*NYD]
  // storage, zero stack spills) for LP + LQ <= 3 (LP >= LQ guaranteed);
  // team-shared batched kernel for LP + LQ >= 4 (also zero stack spills).
  if constexpr (LP + LQ <= 3 && LP >= LQ)
    run(EriKThreadKernel<LP, LQ, Real>{a, nseg, same});
  else
    run(EriKDevKernel<LP, LQ, Real>{a, nseg, same});
}

} // namespace kint::detail

#define KINT_INSTANTIATE_ERI_K_DEV(LP, LQ, REAL)                                                   \
  template void eri_k_dev<LP, LQ, REAL>(const EriKArgs &);

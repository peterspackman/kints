#pragma once
// The device J-engine launch, included only by the generated per-class TUs.
#include "eri/kernels_4c_j_dev.h"

namespace kint::detail {

template <int LAB, int LCD, typename Real> void eri_j_dev(const EriJArgs &a, int nbra_prim) {
  if (nbra_prim == 0 || a.nket == 0)
    return;
  using K = EriJDevKernel<LAB, LCD, Real>;
  const int nblk = (nbra_prim + K::TEAM - 1) / K::TEAM;
  Kokkos::parallel_for("kint::eri::j", Teams<K::TEAM>(a.space, nblk * a.nseg, K::TEAM),
                       K{a, nbra_prim});
}

} // namespace kint::detail

#define KINT_INSTANTIATE_ERI_J_DEV(LAB, LCD, REAL)                                                 \
  template void eri_j_dev<LAB, LCD, REAL>(const EriJArgs &, int);

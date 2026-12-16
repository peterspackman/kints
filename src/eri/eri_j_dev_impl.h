#pragma once
// The device J-engine launch, included only by the generated per-class TUs.
#include "eri/kernels_4c_j_dev.h"

namespace kint::detail {

template <int LAB, int LCD, typename Real> void eri_j_dev(const EriJArgs &a, int nbra_prim) {
  if (nbra_prim == 0 || a.nket == 0)
    return;
  Kokkos::parallel_for("kint::eri::j",
                       Range<Kokkos::IndexType<int64_t>>(a.space, 0, int64_t(nbra_prim) * a.nseg),
                       EriJDevKernel<LAB, LCD, Real>{a});
}

} // namespace kint::detail

#define KINT_INSTANTIATE_ERI_J_DEV(LAB, LCD, REAL)                                                 \
  template void eri_j_dev<LAB, LCD, REAL>(const EriJArgs &, int);

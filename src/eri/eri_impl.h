#pragma once
// The four-centre launch body, included only by the generated per-class TUs.
#include "eri/kernels_4c.h"

namespace kint::detail {

template <int LA, int LB, int LC, int LD> void eri_run(const EriLaunch &a, int i) {
  Eri4cKernel<LA, LB, LC, LD>{a}(i);
}

} // namespace kint::detail

#define KINT_INSTANTIATE_ERI(LA, LB, LC, LD)                                                       \
  template void eri_run<LA, LB, LC, LD>(const EriLaunch &, int);

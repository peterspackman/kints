#pragma once
// The four-centre gradient launch body, included only by the generated TUs.
#include "eri/kernels_4c_grad.h"

namespace kint::detail {

template <int LA, int LB, int LC, int LD> void eri_grad_run(const EriLaunch &a, int i) {
  Eri4cGradKernel<LA, LB, LC, LD>{a}(i);
}

} // namespace kint::detail

#define KINT_INSTANTIATE_ERI_GRAD(LA, LB, LC, LD)                                                  \
  template void eri_grad_run<LA, LB, LC, LD>(const EriLaunch &, int);

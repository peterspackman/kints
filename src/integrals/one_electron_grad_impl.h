#pragma once
// The one-electron gradient launch, included only by the generated
// per-class TUs; each compiles only its backend's kernel.
#include "integrals/kernels_1e_grad.h"

namespace kint::detail {

template <int LA, int LB>
void launch_one_electron_grad(const OneElectronGradLaunch &g, const OneElectronGradClass &c) {
  const int np = int(c.pairs.extent(0));
  if constexpr (device_build) {
    const int nb = (np + one_electron_grad_team - 1) / one_electron_grad_team;
    Kokkos::parallel_for("kint::one_electron_gradient",
                         Teams<one_electron_grad_team>(nb * c.nchunk, one_electron_grad_team),
                         OneElectronGradTeamKernel<LA, LB>{
                             {g, c.pairs}, c.part, c.pair_row0, c.block_row0, c.nchunk});
  } else {
    const OneElectronGradKernel<LA, LB> k{g, c.pairs};
    Kokkos::parallel_for(
        "kint::one_electron_gradient",
        Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace, Kokkos::Schedule<Kokkos::Dynamic>>(
            0, np),
        [=](const int ip) { k(ip); });
  }
}

} // namespace kint::detail

#define KINT_INSTANTIATE_ONE_ELECTRON_GRAD(LA, LB)                                                 \
  template void launch_one_electron_grad<LA, LB>(const OneElectronGradLaunch &,                    \
                                                 const OneElectronGradClass &);

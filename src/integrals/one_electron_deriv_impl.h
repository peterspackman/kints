#pragma once
// Explicit instantiation wrappers for 1e derivative, Hessian, and point-charge
// kernels, included only by the generated per-class TUs.
#include "integrals/kernels_1e_deriv.h"
#include <algorithm>

namespace kint::detail {

template <int LA, int LB>
void launch_one_electron_nabla(const OneElectronNablaLaunch &g, PairList pairs,
                               const ExecSpace &space) {
  const int np = int(pairs.extent(0));
  if (np == 0)
    return;
  Kokkos::parallel_for("kint::1e::nabla", Range<>(space, 0, np),
                       OneElectronNablaKernel<LA, LB>{g, pairs});
}

template <int LA, int LB>
void launch_multipole_nabla(const MultipoleNablaLaunch &g, PairList pairs,
                            const ExecSpace &space) {
  const int np = int(pairs.extent(0));
  if (np == 0)
    return;
  Kokkos::parallel_for("kint::1e::multipole_nabla", Range<>(space, 0, np),
                       MultipoleNablaKernel<LA, LB>{g, pairs});
}

template <int LA, int LB>
void launch_one_electron_hess(const OneElectronHessLaunch &g, PairList pairs) {
  const int np = int(pairs.extent(0));
  if (np == 0)
    return;
  if (g.include_st)
    Kokkos::parallel_for("kint::1e::hess_st", Range<>(0, np),
                         OneElectronHessSTKernel<LA, LB>{g, pairs});
  const int nq = int(g.charges.extent(0));
  if (nq > 0) {
    const int nchunk = device_build ? std::max(1, std::min(nq, (32768 + np - 1) / np)) : 1;
    Kokkos::parallel_for("kint::1e::hess_v",
                         Range<Kokkos::IndexType<int64_t>>(0, int64_t(np) * nchunk),
                         OneElectronHessVKernel<LA, LB>{g, pairs, nchunk});
  }
}

template <int LA, int LB>
void launch_point_charge_pot(const PointChargePotLaunch &g, PairList pairs) {
  const int np = int(pairs.extent(0)), npts = int(g.points.extent(0));
  if (np == 0 || npts == 0)
    return;
  const int nchunk = device_build ? std::max(1, std::min(npts, (32768 + np - 1) / np)) : 1;
  Kokkos::parallel_for("kint::1e::pc_pot",
                       Range<Kokkos::IndexType<int64_t>>(0, int64_t(np) * nchunk),
                       PointChargePotKernel<LA, LB>{g, pairs, nchunk});
}

template <int LA, int LB>
void launch_point_charge_mats(const PointChargeMatsLaunch &g, PairList pairs) {
  const int np = int(pairs.extent(0)), npts = int(g.points.extent(0));
  if (np == 0 || npts == 0 || g.nv == 0)
    return;
  Kokkos::parallel_for("kint::1e::pc_mats", Range<>(0, np),
                       PointChargeMatsKernel<LA, LB>{g, pairs});
}

template <int LA, int LB>
void launch_point_charge_pot_deriv(const PointChargePotDerivLaunch &g, PairList pairs) {
  const int np = int(pairs.extent(0)), npts = int(g.points.extent(0));
  if (np == 0 || npts == 0)
    return;
  const int nchunk = device_build ? std::max(1, std::min(npts, (32768 + np - 1) / np)) : 1;
  Kokkos::parallel_for("kint::1e::pc_pot_deriv",
                       Range<Kokkos::IndexType<int64_t>>(0, int64_t(np) * nchunk),
                       PointChargePotDerivKernel<LA, LB>{g, pairs, nchunk});
}

template <int LA, int LB>
void launch_point_charge_deriv_mats(const PointChargeDerivMatsLaunch &g, PairList pairs) {
  const int np = int(pairs.extent(0)), nq = int(g.charges.extent(0));
  if (np == 0 || nq == 0)
    return;
  Kokkos::parallel_for("kint::1e::pc_deriv_mats", Range<>(0, np),
                       PointChargeDerivMatsKernel<LA, LB>{g, pairs});
}

} // namespace kint::detail

#define KINT_INSTANTIATE_ONE_ELECTRON_DERIV(LA, LB)                                                \
  template void launch_one_electron_nabla<LA, LB>(const OneElectronNablaLaunch &, PairList,        \
                                                  const ExecSpace &);                              \
  template void launch_multipole_nabla<LA, LB>(const MultipoleNablaLaunch &, PairList,             \
                                               const ExecSpace &);                                 \
  template void launch_one_electron_hess<LA, LB>(const OneElectronHessLaunch &, PairList);         \
  template void launch_point_charge_pot<LA, LB>(const PointChargePotLaunch &, PairList);           \
  template void launch_point_charge_mats<LA, LB>(const PointChargeMatsLaunch &, PairList);         \
  template void launch_point_charge_pot_deriv<LA, LB>(const PointChargePotDerivLaunch &,           \
                                                      PairList);                                   \
  template void launch_point_charge_deriv_mats<LA, LB>(const PointChargeDerivMatsLaunch &,         \
                                                       PairList);

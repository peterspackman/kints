#pragma once
// The ECP launchers, included only by the generated per-class TUs.
#include "ecp/kernels_ecp.h"

namespace kint::detail {

template <int LA, int LB> void launch_ecp_semilocal(const EcpData &d, int i0, int ni) {
  Kokkos::parallel_for("kint::ecp_semilocal", Range<>(0, d.nsl * ni),
                       EcpSemilocalKernel<LA, LB>{d, i0, ni});
}

template <int LA, int LB>
void launch_ecp_local(const EcpData &d, const double *boys, Matrix out, bool pure, bool semilocal,
                      int p0, int np, int i0, int ni) {
  Kokkos::parallel_for("kint::ecp_local", Range<>(0, np),
                       EcpLocalKernel<LA, LB>{d, boys, out, pure, semilocal, p0, i0, ni});
}

} // namespace kint::detail

#define KINT_INSTANTIATE_ECP(LA, LB)                                                               \
  template void launch_ecp_semilocal<LA, LB>(const EcpData &, int, int);                           \
  template void launch_ecp_local<LA, LB>(const EcpData &, const double *, Matrix, bool, bool, int, \
                                         int, int, int);

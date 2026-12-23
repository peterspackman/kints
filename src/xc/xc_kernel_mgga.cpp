// XC kernels (second derivatives) of the unpolarized meta-GGA functionals.
// Polarized meta-GGA kernels compile in xc_kernel_mgga_pol.cpp so they build
// in parallel.
//
// No fused multiply-add contraction here: near full spin polarisation the
// functionals form 1 - z by cancellation, and their derivatives with respect
// to the empty spin take libxc's values only with its uncontracted rounding.
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
#include "xc/xc_point.h"

namespace kint::detail::xc {

extern template void evaluate_kernel<false, Family::GGA>(const Terms &, int, const double *,
                                                         const double *, const double *, double *);

template void evaluate_kernel<false, Family::MGGA>(const Terms &, int, const double *,
                                                 const double *, const double *, double *);

} // namespace kint::detail::xc

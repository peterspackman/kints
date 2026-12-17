// XC kernels (second derivatives) of the meta-GGA functionals (unpolarized and polarized).
//
// No fused multiply-add contraction here: near full spin polarisation the
// functionals form 1 - z by cancellation, and their derivatives with respect
// to the empty spin take libxc's values only with its uncontracted rounding.
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
#include "xc/xc_point.h"

namespace kint::detail::xc {

template void evaluate_kernel<false, Family::MGGA>(const Terms &, int, const double *,
                                                 const double *, const double *, double *);
template void evaluate_kernel<true, Family::MGGA>(const Terms &, int, const double *,
                                                const double *, const double *, double *);

} // namespace kint::detail::xc

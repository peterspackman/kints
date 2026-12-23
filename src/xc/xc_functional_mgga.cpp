// Evaluation kernels of the meta-GGA functionals (unpolarized and polarized).
//
// No fused multiply-add contraction here: near full spin polarisation the
// functionals form 1 - z by cancellation, and their derivatives with respect
// to the empty spin take libxc's values only with its uncontracted rounding.
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
#include "xc/xc_point.h"

namespace kint::detail::xc {

extern template void evaluate<false, Family::GGA>(const Terms &, int, const double *,
                                                  const double *, const double *, double *,
                                                  double *, double *, double *);
extern template void evaluate<true, Family::GGA>(const Terms &, int, const double *, const double *,
                                                 const double *, double *, double *, double *,
                                                 double *);

template void evaluate<false, Family::MGGA>(const Terms &, int, const double *, const double *,
                                            const double *, double *, double *, double *, double *);
template void evaluate<true, Family::MGGA>(const Terms &, int, const double *, const double *,
                                           const double *, double *, double *, double *, double *);

} // namespace kint::detail::xc

// Unpolarized GGA XC Hessian instantiation.
#include "xc/xc_hessian_impl.h"

namespace kint {

template void XCPlan::Impl::hessian_impl<1, false>(const Matrix &, int, const std::vector<int> &,
                                                   double, bool, bool, XCHessianTerms &) const;

} // namespace kint

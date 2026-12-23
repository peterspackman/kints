// XCPlan::hessian_terms dispatcher and LDA instantiations; shared collocation
// and Becke helpers compile in xc_hessian_common.cpp, and GGA / meta-GGA in
// separate unpolarized/polarized TUs.
#include "xc/xc_hessian_impl.h"

namespace kint {

extern template void XCPlan::Impl::hessian_impl<1, false>(const Matrix &, int,
                                                          const std::vector<int> &, double, bool,
                                                          bool, XCHessianTerms &) const;
extern template void XCPlan::Impl::hessian_impl<1, true>(const Matrix &, int,
                                                         const std::vector<int> &, double, bool,
                                                         bool, XCHessianTerms &) const;
extern template void XCPlan::Impl::hessian_impl<2, false>(const Matrix &, int,
                                                          const std::vector<int> &, double, bool,
                                                          bool, XCHessianTerms &) const;
extern template void XCPlan::Impl::hessian_impl<2, true>(const Matrix &, int,
                                                         const std::vector<int> &, double, bool,
                                                         bool, XCHessianTerms &) const;

XCHessianTerms XCPlan::hessian_terms(const Matrix &Co, const std::vector<int> &shell_atom,
                                     double density_threshold, bool hessian, bool fock,
                                     int n_alpha) const {
  const auto &im = *m_impl;
  if (im.nl)
    throw std::invalid_argument("kint::XCPlan::hessian_terms: VV10 is not supported");
  if (int(shell_atom.size()) != im.ao.nshells())
    throw std::invalid_argument("kint::XCPlan::hessian_terms: one atom per shell");
  if (int(Co.extent(0)) != im.ao.nbf())
    throw std::invalid_argument("kint::XCPlan::hessian_terms: C_o is not nbf rows");
  const bool pol = n_alpha >= 0;
  if (pol && n_alpha > int(Co.extent(1)))
    throw std::invalid_argument("kint::XCPlan::hessian_terms: n_alpha exceeds C_o's columns");
  XCHessianTerms out;
  const auto &C = Co;
  const double thr = density_threshold;
  if (im.mgga && pol)
    im.hessian_impl<2, true>(C, n_alpha, shell_atom, thr, hessian, fock, out);
  else if (im.mgga)
    im.hessian_impl<2, false>(C, 0, shell_atom, thr, hessian, fock, out);
  else if (im.gga && pol)
    im.hessian_impl<1, true>(C, n_alpha, shell_atom, thr, hessian, fock, out);
  else if (im.gga)
    im.hessian_impl<1, false>(C, 0, shell_atom, thr, hessian, fock, out);
  else if (pol)
    im.hessian_impl<0, true>(C, n_alpha, shell_atom, thr, hessian, fock, out);
  else
    im.hessian_impl<0, false>(C, 0, shell_atom, thr, hessian, fock, out);
  return out;
}

} // namespace kint

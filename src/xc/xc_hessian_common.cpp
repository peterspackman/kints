// Shared non-templated collocation and Becke helpers for XCPlan::hessian_terms,
// compiled once in their own TU so xc_hessian.cpp (LDA) builds in parallel.
#include "xc/xc_hessian_impl.h"

namespace kint::detail::xc_hess {

void launch_hess_collocation(int deriv, const Basis::Device &bs, bool pure, const double *cp,
                             const int *sh, const int *first, int n, int nsh, int ldx, double *X) {
  auto run = [&](auto d) {
    Kokkos::parallel_for("kint::xc::hess_collocation", rect(n, nsh),
                         detail::xc::Collocation<decltype(d)::value, double>{
                             bs, pure, cp, sh, first, ldx, size_t(n), X});
  };
  if (deriv == 1)
    run(std::integral_constant<int, 1>{});
  else if (deriv == 2)
    run(std::integral_constant<int, 2>{});
  else
    run(std::integral_constant<int, 3>{});
}

void launch_hess_becke_pairs(const MolecularGrid::Device &gd, double *becke_tab, int natom) {
  Kokkos::parallel_for("kint::xc::hess_becke_pairs", Range<>(0, natom * natom),
                       detail::BeckePairTable<double>{gd.atoms, becke_tab, natom});
}

void launch_hess_becke_deriv(const MolecularGrid::Device &gd, const double *becke_tab, int natom,
                             const double *pts, const int *patom, int np, double *dW,
                             double *bscr) {
  detail::BeckeGradKernel<double> bk{gd.atoms, gd.points, gd.batch_offset, gd.batch_atom,
                                     {},       {},        becke_tab,       natom, 0};
  Kokkos::parallel_for("kint::xc::hess_becke", Range<>(0, np),
                       detail::BeckeDerivPointKernel{bk, pts, patom, np, dW, bscr});
}

} // namespace kint::detail::xc_hess

// Shared non-templated collocation and Becke helpers for XCPlan::hessian_terms,
// compiled once in their own TU so xc_hessian.cpp (LDA) builds in parallel.
#include "xc/xc_hessian_impl.h"
#if !KINT_DEVICE && defined(_OPENMP)
#include <omp.h>
#endif

namespace kint::detail::xc_hess {

void launch_hess_collocation(int deriv, const Basis::Device &bs, bool pure, const double *cp,
                             const int *sh, const int *first, int n, int nsh, int ldx, double *X) {
#if !KINT_DEVICE
  auto run = [&](auto d) {
    using K = detail::xc::CollocationSimd<decltype(d)::value, double>;
    const int ntiles = (n + K::TILE - 1) / K::TILE;
    K k{bs, pure, cp, sh, first, n, ntiles, ldx, size_t(n), X};
#ifdef _OPENMP
    if (omp_in_parallel()) {
      for (int idx = 0; idx < nsh * ntiles; ++idx)
        k(idx);
      return;
    }
#endif
    Kokkos::parallel_for("kint::xc::hess_collocation", Range<>(0, nsh * ntiles), k);
  };
#else
  auto run = [&](auto d) {
    Kokkos::parallel_for("kint::xc::hess_collocation", rect(n, nsh),
                         detail::xc::Collocation<decltype(d)::value, double>{
                             bs, pure, cp, sh, first, ldx, size_t(n), X});
  };
#endif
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
  detail::BeckeDerivPointKernel k{bk, pts, patom, np, dW, bscr};
#if !KINT_DEVICE && defined(_OPENMP)
  if (omp_in_parallel()) {
    for (int g = 0; g < np; ++g)
      k(g);
    return;
  }
#endif
  Kokkos::parallel_for("kint::xc::hess_becke", Range<>(0, np), k);
}

} // namespace kint::detail::xc_hess

#pragma once
// Launch interface of the functional evaluation kernels
// (xc_functional_{lda,gga,mgga}.cpp).
#include <kint/core/config.h>
#include <kint/xc.h>

namespace kint::detail::xc {

inline constexpr int max_terms = 8;

// Primitive terms of a functional: libxc ids, weights and range-separation
// parameters (of the terms that take one).
struct Terms {
  int n{0};
  int id[max_terms]{};
  double f[max_terms]{};
  double omega[max_terms]{};
};

inline Terms terms_of(const std::vector<kint::xc::Component> &c) {
  Terms t;
  t.n = int(c.size());
  for (int k = 0; k < t.n; ++k) {
    t.id[k] = c[k].id;
    t.f[k] = c[k].factor;
    t.omega[k] = c[k].omega;
  }
  return t;
}

// exc, vrho, vsigma, vtau at n points (libxc layouts, see
// xc::Functional::evaluate) for a functional whose terms are all of family
// FAM or below. sigma, vsigma are not accessed for LDA, nor tau, vtau below
// MGGA.
template <bool POL, kint::xc::Family FAM>
void evaluate(const Terms &t, int n, const double *rho, const double *sigma, const double *tau,
              double *exc, double *vrho, double *vsigma, double *vtau);

// The second derivatives of n eps (the XC kernel) at n points: per point
// the packed upper triangle, row by row, over the inputs of family FAM in
// make_vars' order (unpolarized rho, sigma, tau; polarized rho_a, rho_b,
// sigma_aa, sigma_ab, sigma_bb, tau_a, tau_b), kernel_size of them.
template <bool POL, kint::xc::Family FAM>
void evaluate_kernel(const Terms &t, int n, const double *rho, const double *sigma,
                     const double *tau, double *v2);

KINT_FN constexpr int kernel_inputs(bool pol, kint::xc::Family fam) {
  const int ns = pol ? 2 : 1, ng = pol ? 3 : 1;
  return fam == kint::xc::Family::MGGA ? ns + ng + ns
         : fam == kint::xc::Family::GGA ? ns + ng
                                        : ns;
}
KINT_FN constexpr int kernel_size(bool pol, kint::xc::Family fam) {
  const int m = kernel_inputs(pol, fam);
  return m * (m + 1) / 2;
}

// LDA or GGA
template <bool POL, bool GGA>
void evaluate(const Terms &t, int n, const double *rho, const double *sigma, double *exc,
              double *vrho, double *vsigma) {
  evaluate<POL, GGA ? kint::xc::Family::GGA : kint::xc::Family::LDA>(t, n, rho, sigma, nullptr, exc,
                                                                     vrho, vsigma, nullptr);
}

} // namespace kint::detail::xc

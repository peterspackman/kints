// Functional definitions: libxc ids, composites and exact-exchange
// fractions. The evaluation kernels are in xc_functional_{lda,gga,mgga}.cpp.
#include "xc/xc_eval.h"
#include "xc/xc_functionals.h"
#include <algorithm>
#include <kint/xc.h>
#include <stdexcept>
#include <string>

namespace kint::xc {

namespace {

namespace F = kint::detail::xc;

bool primitive(int id) {
  switch (id) {
  case F::lda_x:
  case F::lda_c_vwn:
  case F::lda_c_vwn_rpa:
  case F::lda_c_vwn_3:
  case F::lda_c_pw:
  case F::gga_x_pbe:
  case F::gga_x_b88:
  case F::gga_x_pw91:
  case F::gga_c_pbe:
  case F::gga_c_lyp:
  case F::gga_c_p86:
  case F::gga_c_pw91:
  case F::hyb_gga_xc_b97:
  case F::gga_x_ityh:
  case F::hyb_gga_xc_wb97:
  case F::hyb_gga_xc_wb97x:
  case F::hyb_gga_xc_wb97x_v:
  case F::hyb_gga_xc_wb97x_d:
  case F::hyb_gga_xc_wb97x_d3:
  case F::mgga_x_tpss:
  case F::mgga_c_tpss:
  case F::mgga_c_m06_2x:
  case F::hyb_mgga_x_m06_2x:
  case F::mgga_x_r2scan:
  case F::mgga_c_r2scan:
  case F::hyb_mgga_xc_wb97m_v:
    return true;
  default:
    return false;
  }
}

// libxc's composites (mix_init coefficients, computed as libxc does).
enum Composite : int {
  hyb_gga_xc_b3pw91 = 401,
  hyb_gga_xc_b3lyp = 402,
  hyb_gga_xc_pbeh = 406,
  hyb_gga_xc_b3lyp5 = 475,
  hyb_gga_xc_cam_b3lyp = 433
};

// omega of a primitive term, libxc's default
double default_omega(int id) {
  switch (id) {
  case F::gga_x_ityh:
    return 0.2;
  case F::hyb_gga_xc_wb97:
  case F::hyb_gga_xc_wb97x:
  case F::hyb_gga_xc_wb97x_v:
  case F::hyb_gga_xc_wb97x_d:
  case F::hyb_gga_xc_wb97x_d3:
    return F::wb97_params(id).omega;
  case F::hyb_mgga_xc_wb97m_v:
    return 0.3;
  default:
    return 0.0;
  }
}

bool expand(int id, double f, double omega, std::vector<Component> &out) {
  if (primitive(id)) {
    out.push_back({id, f, omega != 0.0 ? omega : default_omega(id)});
    return true;
  }
  switch (id) {
  case hyb_gga_xc_b3lyp:
  case hyb_gga_xc_b3lyp5: {
    const double a0 = 0.20, ax = 0.72, ac = 0.81;
    out.push_back({F::lda_x, f * (1.0 - a0 - ax)});
    out.push_back({F::gga_x_b88, f * ax});
    out.push_back({id == hyb_gga_xc_b3lyp ? F::lda_c_vwn_rpa : F::lda_c_vwn, f * (1.0 - ac)});
    out.push_back({F::gga_c_lyp, f * ac});
    return true;
  }
  case hyb_gga_xc_b3pw91: {
    const double a0 = 0.20, ax = 0.72, ac = 0.81;
    out.push_back({F::lda_x, f * (1.0 - a0 - ax)});
    out.push_back({F::gga_x_b88, f * ax});
    out.push_back({F::lda_c_pw, f * (1.0 - ac)});
    out.push_back({F::gga_c_pw91, f * ac});
    return true;
  }
  case hyb_gga_xc_pbeh: {
    const double beta = 0.25;
    out.push_back({F::gga_x_pbe, f * (1.0 - beta)});
    out.push_back({F::gga_c_pbe, f * 1.0});
    return true;
  }
  case hyb_gga_xc_cam_b3lyp: {
    // B88, ITYH, VWN5 and LYP as libxc mixes them (hyb_gga_xc_cam_b3lyp.c)
    const RangeSeparation rs = range_separation(id);
    const double ac = 0.81;
    out.push_back({F::gga_x_b88, f * (1.0 - rs.alpha)});
    out.push_back({F::gga_x_ityh, f * -rs.beta, omega != 0.0 ? omega : rs.omega});
    out.push_back({F::lda_c_vwn, f * (1.0 - ac)});
    out.push_back({F::gga_c_lyp, f * ac});
    return true;
  }
  default:
    return false;
  }
}

} // namespace

bool supported(int id) {
  std::vector<Component> t;
  return expand(id, 1.0, 0.0, t);
}

RangeSeparation range_separation(int id) {
  switch (id) {
  case hyb_gga_xc_cam_b3lyp:
    return {0.65, -0.46, 0.33};
  case F::hyb_gga_xc_wb97:
    return {1.0, -1.0, 0.4};
  case F::hyb_gga_xc_wb97x:
    return {1.0, -(1.0 - 1.57706e-01), 0.3};
  case F::hyb_gga_xc_wb97x_v:
    return {1.0, -(1.0 - 0.167), 0.3};
  case F::hyb_gga_xc_wb97x_d:
    return {1.0, -(1.0 - 2.22036e-01), 0.2};
  case F::hyb_gga_xc_wb97x_d3:
    return {1.0, -(1.0 - 0.195728), 0.25};
  case F::hyb_mgga_xc_wb97m_v:
    return {1.0, -(1.0 - 0.15), 0.3};
  default:
    return {};
  }
}

double exact_exchange(int id) {
  switch (id) {
  case hyb_gga_xc_b3pw91:
  case hyb_gga_xc_b3lyp:
  case hyb_gga_xc_b3lyp5:
    return 0.20;
  case hyb_gga_xc_pbeh:
    return 0.25;
  case F::hyb_gga_xc_b97:
    return 0.1943;
  case F::hyb_mgga_x_m06_2x:
    return 0.54;
  default: {
    const RangeSeparation rs = range_separation(id);
    return rs.alpha + rs.beta;
  }
  }
}

Functional::Functional(const std::vector<Component> &components) {
  for (const auto &c : components)
    if (!expand(c.id, c.factor, c.omega, m_terms))
      throw std::invalid_argument("kint::xc: functional " + std::to_string(c.id) +
                                  " is not implemented");
  for (const auto &t : m_terms)
    m_family = std::max(m_family, F::family(t.id));
  if (m_terms.size() > size_t(detail::xc::max_terms))
    throw std::invalid_argument("kint::xc: too many functional terms");
}

void Functional::set_nonlocal(NonLocal nl) {
  m_nonlocal = nl;
  if (nl.b > 0)
    m_family = std::max(m_family, Family::GGA);
}

NonLocal nonlocal_of(int id) {
  switch (id) {
  case 466: // HYB_GGA_XC_WB97X_V
  case 531: // HYB_MGGA_XC_WB97M_V
  case 254: // MGGA_XC_B97M_V
    return {6.0, 0.01};
  case 469: // HYB_GGA_XC_LC_VV10
    return {6.3, 0.0089};
  case 255: // GGA_XC_VV10
    return {5.9, 0.0093};
  default:
    return {};
  }
}

void Functional::evaluate(int n, bool polarized, const double *rho, const double *sigma,
                          const double *tau, double *exc, double *vrho, double *vsigma,
                          double *vtau) const {
  const detail::xc::Terms t = detail::xc::terms_of(m_terms);
  namespace D = detail::xc;
  switch (m_family) {
  case Family::LDA:
    polarized ? D::evaluate<true, Family::LDA>(t, n, rho, sigma, tau, exc, vrho, vsigma, vtau)
              : D::evaluate<false, Family::LDA>(t, n, rho, sigma, tau, exc, vrho, vsigma, vtau);
    break;
  case Family::GGA:
    polarized ? D::evaluate<true, Family::GGA>(t, n, rho, sigma, tau, exc, vrho, vsigma, vtau)
              : D::evaluate<false, Family::GGA>(t, n, rho, sigma, tau, exc, vrho, vsigma, vtau);
    break;
  case Family::MGGA:
    polarized ? D::evaluate<true, Family::MGGA>(t, n, rho, sigma, tau, exc, vrho, vsigma, vtau)
              : D::evaluate<false, Family::MGGA>(t, n, rho, sigma, tau, exc, vrho, vsigma, vtau);
    break;
  }
}

void Functional::kernel(int n, bool polarized, const double *rho, const double *sigma,
                        const double *tau, double *v2) const {
  const detail::xc::Terms t = detail::xc::terms_of(m_terms);
  namespace D = detail::xc;
  switch (m_family) {
  case Family::LDA:
    polarized ? D::evaluate_kernel<true, Family::LDA>(t, n, rho, sigma, tau, v2)
              : D::evaluate_kernel<false, Family::LDA>(t, n, rho, sigma, tau, v2);
    break;
  case Family::GGA:
    polarized ? D::evaluate_kernel<true, Family::GGA>(t, n, rho, sigma, tau, v2)
              : D::evaluate_kernel<false, Family::GGA>(t, n, rho, sigma, tau, v2);
    break;
  case Family::MGGA:
    polarized ? D::evaluate_kernel<true, Family::MGGA>(t, n, rho, sigma, tau, v2)
              : D::evaluate_kernel<false, Family::MGGA>(t, n, rho, sigma, tau, v2);
    break;
  }
}

int Functional::kernel_size(bool polarized) const {
  return detail::xc::kernel_size(polarized, m_family);
}

void Functional::evaluate(int n, bool polarized, const double *rho, const double *sigma,
                          double *exc, double *vrho, double *vsigma) const {
  if (m_family == Family::MGGA)
    throw std::logic_error("kint::xc: a meta-GGA functional needs tau");
  evaluate(n, polarized, rho, sigma, nullptr, exc, vrho, vsigma, nullptr);
}

} // namespace kint::xc

#pragma once
// A functional's primitive terms at one point, accumulated as libxc's
// mixing does, and the kernel evaluating them over n points. Included by the
// per-family evaluation TUs (xc_functional_*.cpp).
#include "xc/xc_eval.h"
#include "xc/xc_functionals.h"
#include "xc/xc_functionals_mgga.h"
#include <vector>
#if !KINT_DEVICE && defined(_OPENMP)
#include <omp.h>
#endif

namespace kint::detail::xc {

// Energy per particle of one primitive functional (0 if unknown, or of a
// family above FAM).
template <bool POL, Family FAM, class T>
KINT_FN T eps(int id, const Vars<T> &V, double thr, double omega) {
  switch (id) {
  case lda_x:
    return eps_lda_x(V, thr);
  case lda_c_vwn:
    return eps_vwn5<POL>(V);
  case lda_c_vwn_rpa:
    return eps_vwn_rpa<POL>(V);
  case lda_c_vwn_3:
    return eps_vwn3<POL>(V);
  case lda_c_pw:
    return eps_lda_c_pw<POL>(V);
  default:
    break;
  }
  if constexpr (FAM != Family::LDA) {
    switch (id) {
    case gga_x_pbe:
      return eps_gga_x_pbe(V, thr);
    case gga_x_b88:
      return eps_gga_x_b88(V, thr);
    case gga_x_pw91:
      return eps_gga_x_pw91(V, thr);
    case gga_c_pbe:
      return eps_gga_c_pbe<POL>(V);
    case gga_c_lyp:
      return eps_gga_c_lyp<POL>(V);
    case gga_c_p86:
      return eps_gga_c_p86<POL>(V);
    case gga_c_pw91:
      return eps_gga_c_pw91<POL>(V);
    case hyb_gga_xc_b97:
      return eps_hyb_gga_xc_b97<POL>(V, thr);
    case gga_x_ityh:
      return eps_gga_x_ityh(V, thr, omega);
    case hyb_gga_xc_wb97:
    case hyb_gga_xc_wb97x:
    case hyb_gga_xc_wb97x_v:
    case hyb_gga_xc_wb97x_d:
    case hyb_gga_xc_wb97x_d3: {
      Wb97Params p = wb97_params(id);
      p.omega = omega;
      return eps_hyb_gga_xc_wb97<POL>(V, thr, p);
    }
    default:
      break;
    }
  }
  if constexpr (FAM == Family::MGGA) {
    switch (id) {
    case mgga_x_tpss:
      return eps_mgga_x_tpss(V, thr);
    case mgga_c_tpss:
      return eps_mgga_c_tpss<POL>(V, thr);
    case mgga_x_r2scan:
      return eps_mgga_x_r2scan(V, thr);
    case mgga_c_r2scan:
      return eps_mgga_c_r2scan<POL>(V);
    case hyb_mgga_x_m06_2x:
      return eps_hyb_mgga_x_m06_2x(V, thr);
    case mgga_c_m06_2x:
      return eps_mgga_c_m06_2x<POL>(V, thr);
    case hyb_mgga_xc_wb97m_v:
      return eps_hyb_mgga_xc_wb97m_v<POL>(V, thr, omega);
    default:
      break;
    }
  }
  return T(0.0);
}

// Only the primitive meta-GGA functionals: used by the MGGA kernels so
// LDA/GGA functionals are never instantiated with Dual<7> / Dual2<7> (any
// LDA/GGA terms inside a meta-GGA composite are dispatched to the GGA kernel).
template <bool POL, class T>
KINT_FN T eps_mgga_only(int id, const Vars<T> &V, double thr, double omega) {
  switch (id) {
  case mgga_x_tpss:
    return eps_mgga_x_tpss(V, thr);
  case mgga_c_tpss:
    return eps_mgga_c_tpss<POL>(V, thr);
  case mgga_x_r2scan:
    return eps_mgga_x_r2scan(V, thr);
  case mgga_c_r2scan:
    return eps_mgga_c_r2scan<POL>(V);
  case hyb_mgga_x_m06_2x:
    return eps_hyb_mgga_x_m06_2x(V, thr);
  case mgga_c_m06_2x:
    return eps_mgga_c_m06_2x<POL>(V, thr);
  case hyb_mgga_xc_wb97m_v:
    return eps_hyb_mgga_xc_wb97m_v<POL>(V, thr, omega);
  default:
    return T(0.0);
  }
}

// One primitive term at a point, accumulated as libxc's mixing does:
// exc += f eps, vrho += f d(n eps)/drho, vsigma += f d(n eps)/dsigma,
// vtau += f d(n eps)/dtau. Each term reads its inputs as its own family
// does in libxc (a GGA term of a meta-GGA functional sees no tau clipping).
template <bool POL, Family FAM>
KINT_FN void accumulate(int id, double f, double omega, const double *rho, const double *sigma,
                        const double *tau, double &exc, double *vrho, double *vsigma,
                        double *vtau) {
  constexpr int NS = POL ? 2 : 1, NG = POL ? 3 : 1;
  constexpr int N = FAM == Family::MGGA ? NS + NG + NS : FAM == Family::GGA ? NS + NG : NS;
  constexpr Family INPUTS = FAM == Family::LDA ? Family::LDA : Family::GGA;
  const double thr = dens_threshold(id);
  const double dens = POL ? rho[0] + rho[1] : rho[0];
  if (dens < thr)
    return;
  Dual<N> e;
  Vars<Dual<N>> V;
  if constexpr (FAM == Family::MGGA) {
    V = make_vars<POL, Family::MGGA, Dual<N>>(rho, sigma, tau, thr);
    e = eps_mgga_only<POL>(id, V, thr, omega);
  } else {
    V = make_vars<POL, INPUTS, Dual<N>>(rho, sigma, tau, thr);
    e = eps<POL, FAM>(id, V, thr, omega);
  }
  const Dual<N> ne = V.n * e;
  exc += f * e.v;
  for (int s = 0; s < NS; ++s)
    vrho[s] += f * ne.d[s];
  if constexpr (FAM != Family::LDA)
    for (int k = 0; k < NG; ++k)
      vsigma[k] += f * ne.d[NS + k];
  if constexpr (FAM == Family::MGGA)
    for (int s = 0; s < NS; ++s)
      vtau[s] += f * ne.d[NS + NG + s];
}

template <bool POL, Family FAM> struct EvaluateKernel {
  static constexpr int NS = POL ? 2 : 1, NG = POL ? 3 : 1;
  static constexpr bool GGA = FAM != Family::LDA, MGGA = FAM == Family::MGGA;
  Terms t;
  const double *rho, *sigma, *tau;
  double *exc, *vrho, *vsigma, *vtau;
  KINT_FN void operator()(const int i) const {
    const double *r = rho + size_t(NS) * i;
    const double *s = GGA ? sigma + size_t(NG) * i : nullptr;
    const double *ta = MGGA ? tau + size_t(NS) * i : nullptr;
    double e = 0, vr[NS] = {}, vs[NG] = {}, vt[NS] = {};
    for (int k = 0; k < t.n; ++k)
      accumulate<POL, FAM>(t.id[k], t.f[k], t.omega[k], r, s, ta, e, vr, vs, vt);
    exc[i] = e;
    for (int q = 0; q < NS; ++q)
      vrho[size_t(NS) * i + q] = vr[q];
    if constexpr (GGA)
      for (int q = 0; q < NG; ++q)
        vsigma[size_t(NG) * i + q] = vs[q];
    if constexpr (MGGA)
      for (int q = 0; q < NS; ++q)
        vtau[size_t(NS) * i + q] = vt[q];
  }
};

template <bool POL, Family FAM>
void evaluate(const Terms &t, int n, const double *rho, const double *sigma, const double *tau,
              double *exc, double *vrho, double *vsigma, double *vtau) {
#if !KINT_DEVICE && defined(_OPENMP)
  if (omp_in_parallel()) {
    if constexpr (FAM == Family::MGGA) {
      Terms tm{}, tg{};
      for (int k = 0; k < t.n; ++k) {
        Terms &dst = family(t.id[k]) == Family::MGGA ? tm : tg;
        dst.id[dst.n] = t.id[k];
        dst.f[dst.n] = t.f[k];
        dst.omega[dst.n] = t.omega[k];
        ++dst.n;
      }
      EvaluateKernel<POL, FAM> km{tm, rho, sigma, tau, exc, vrho, vsigma, vtau};
      for (int i = 0; i < n; ++i)
        km(i);
      if (tg.n > 0) {
        constexpr int NS = POL ? 2 : 1, NG = POL ? 3 : 1;
        std::vector<double> eg(n), vrg(size_t(NS) * n), vsg(size_t(NG) * n);
        evaluate<POL, Family::GGA>(tg, n, rho, sigma, nullptr, eg.data(), vrg.data(), vsg.data(),
                                   nullptr);
        for (int i = 0; i < n; ++i) {
          exc[i] += eg[i];
          for (int q = 0; q < NS; ++q)
            vrho[size_t(NS) * i + q] += vrg[size_t(NS) * i + q];
          for (int q = 0; q < NG; ++q)
            vsigma[size_t(NG) * i + q] += vsg[size_t(NG) * i + q];
        }
      }
    } else {
      EvaluateKernel<POL, FAM> ek{t, rho, sigma, tau, exc, vrho, vsigma, vtau};
      for (int i = 0; i < n; ++i)
        ek(i);
    }
    return;
  }
#endif
  if constexpr (FAM == Family::MGGA) {
    Terms tm{}, tg{};
    for (int k = 0; k < t.n; ++k) {
      Terms &dst = family(t.id[k]) == Family::MGGA ? tm : tg;
      dst.id[dst.n] = t.id[k];
      dst.f[dst.n] = t.f[k];
      dst.omega[dst.n] = t.omega[k];
      ++dst.n;
    }
    Kokkos::parallel_for("kint::xc::functional", Range<>(0, n),
                         EvaluateKernel<POL, FAM>{tm, rho, sigma, tau, exc, vrho, vsigma, vtau});
    if (tg.n > 0) {
      constexpr int NS = POL ? 2 : 1, NG = POL ? 3 : 1;
      Kokkos::View<double *, MemSpace> eg("kint::xc::eg", std::max(n, 1));
      Kokkos::View<double *, MemSpace> vrg("kint::xc::vrg", std::max(NS * n, 1));
      Kokkos::View<double *, MemSpace> vsg("kint::xc::vsg", std::max(NG * n, 1));
      evaluate<POL, Family::GGA>(tg, n, rho, sigma, nullptr, eg.data(), vrg.data(), vsg.data(),
                                 nullptr);
      const double *ep = eg.data(), *vrp = vrg.data(), *vsp = vsg.data();
      Kokkos::parallel_for(
          "kint::xc::add_gga", Range<>(0, n), KOKKOS_LAMBDA(const int i) {
            exc[i] += ep[i];
            for (int q = 0; q < NS; ++q)
              vrho[size_t(NS) * i + q] += vrp[size_t(NS) * i + q];
            for (int q = 0; q < NG; ++q)
              vsigma[size_t(NG) * i + q] += vsp[size_t(NG) * i + q];
          });
    }
  } else {
    Kokkos::parallel_for("kint::xc::functional", Range<>(0, n),
                         EvaluateKernel<POL, FAM>{t, rho, sigma, tau, exc, vrho, vsigma, vtau});
  }
}

// The kernel of one primitive term at a point: v2 += f d2(n eps).
template <bool POL, Family FAM>
KINT_FN void accumulate_kernel(int id, double f, double omega, const double *rho,
                               const double *sigma, const double *tau, double *v2) {
  constexpr int N = kernel_inputs(POL, FAM);
  constexpr Family INPUTS = FAM == Family::LDA ? Family::LDA : Family::GGA;
  const double thr = dens_threshold(id);
  const double dens = POL ? rho[0] + rho[1] : rho[0];
  if (dens < thr)
    return;
  Dual2<N> ne;
  if constexpr (FAM == Family::MGGA) {
    const Vars<Dual2<N>> V = make_vars<POL, Family::MGGA, Dual2<N>>(rho, sigma, tau, thr);
    ne = V.n * eps_mgga_only<POL>(id, V, thr, omega);
  } else {
    const Vars<Dual2<N>> V = make_vars<POL, INPUTS, Dual2<N>>(rho, sigma, tau, thr);
    ne = V.n * eps<POL, FAM>(id, V, thr, omega);
  }
  for (int k = 0; k < Dual2<N>::NH; ++k)
    v2[k] += f * ne.h[k];
}

template <bool POL, Family FAM> struct KernelKernel {
  static constexpr int NS = POL ? 2 : 1, NG = POL ? 3 : 1, NH = kernel_size(POL, FAM);
  static constexpr bool GGA = FAM != Family::LDA, MGGA = FAM == Family::MGGA;
  Terms t;
  const double *rho, *sigma, *tau;
  double *v2;
  KINT_FN void operator()(const int i) const {
    const double *r = rho + size_t(NS) * i;
    const double *s = GGA ? sigma + size_t(NG) * i : nullptr;
    const double *ta = MGGA ? tau + size_t(NS) * i : nullptr;
    double h[NH] = {};
    for (int k = 0; k < t.n; ++k)
      accumulate_kernel<POL, FAM>(t.id[k], t.f[k], t.omega[k], r, s, ta, h);
    for (int k = 0; k < NH; ++k)
      v2[size_t(NH) * i + k] = h[k];
  }
};

template <bool POL, Family FAM>
void evaluate_kernel(const Terms &t, int n, const double *rho, const double *sigma,
                     const double *tau, double *v2) {
#if !KINT_DEVICE && defined(_OPENMP)
  if (omp_in_parallel()) {
    if constexpr (FAM == Family::MGGA) {
      Terms tm{}, tg{};
      for (int k = 0; k < t.n; ++k) {
        Terms &dst = family(t.id[k]) == Family::MGGA ? tm : tg;
        dst.id[dst.n] = t.id[k];
        dst.f[dst.n] = t.f[k];
        dst.omega[dst.n] = t.omega[k];
        ++dst.n;
      }
      KernelKernel<POL, FAM> km{tm, rho, sigma, tau, v2};
      for (int i = 0; i < n; ++i)
        km(i);
      if (tg.n > 0) {
        constexpr int MG = kernel_inputs(POL, Family::GGA);
        constexpr int MM = kernel_inputs(POL, Family::MGGA);
        constexpr int NHG = kernel_size(POL, Family::GGA);
        constexpr int NHM = kernel_size(POL, Family::MGGA);
        std::vector<double> v2g(size_t(NHG) * n);
        evaluate_kernel<POL, Family::GGA>(tg, n, rho, sigma, nullptr, v2g.data());
        for (int i = 0; i < n; ++i) {
          const double *src = v2g.data() + size_t(NHG) * i;
          double *dst = v2 + size_t(NHM) * i;
          for (int a = 0, q = 0; a < MG; ++a)
            for (int b = a; b < MG; ++b, ++q)
              dst[a * MM - a * (a - 1) / 2 + (b - a)] += src[q];
        }
      }
    } else {
      KernelKernel<POL, FAM> kk{t, rho, sigma, tau, v2};
      for (int i = 0; i < n; ++i)
        kk(i);
    }
    return;
  }
#endif
  if constexpr (FAM == Family::MGGA) {
    Terms tm{}, tg{};
    for (int k = 0; k < t.n; ++k) {
      Terms &dst = family(t.id[k]) == Family::MGGA ? tm : tg;
      dst.id[dst.n] = t.id[k];
      dst.f[dst.n] = t.f[k];
      dst.omega[dst.n] = t.omega[k];
      ++dst.n;
    }
    Kokkos::parallel_for("kint::xc::kernel", Range<>(0, n),
                         KernelKernel<POL, FAM>{tm, rho, sigma, tau, v2});
    if (tg.n > 0) {
      constexpr int MG = kernel_inputs(POL, Family::GGA);
      constexpr int MM = kernel_inputs(POL, Family::MGGA);
      constexpr int NHG = kernel_size(POL, Family::GGA);
      constexpr int NHM = kernel_size(POL, Family::MGGA);
      Kokkos::View<double *, MemSpace> v2g("kint::xc::v2_gga",
                                           std::max<size_t>(size_t(NHG) * n, 1));
      evaluate_kernel<POL, Family::GGA>(tg, n, rho, sigma, nullptr, v2g.data());
      const double *gp = v2g.data();
      Kokkos::parallel_for(
          "kint::xc::add_kernel_gga", Range<>(0, n), KOKKOS_LAMBDA(const int i) {
            const double *src = gp + size_t(NHG) * i;
            double *dst = v2 + size_t(NHM) * i;
            for (int a = 0, q = 0; a < MG; ++a)
              for (int b = a; b < MG; ++b, ++q)
                dst[a * MM - a * (a - 1) / 2 + (b - a)] += src[q];
          });
    }
  } else {
    Kokkos::parallel_for("kint::xc::kernel", Range<>(0, n),
                         KernelKernel<POL, FAM>{t, rho, sigma, tau, v2});
  }
}

} // namespace kint::detail::xc

#pragma once
// Meta-GGA exchange-correlation functionals at a point, in libxc's
// formulation (see xc_functionals.h): functions of rs, z, the reduced
// gradients xt, xs_s and t_s = tau_s / n_s^(5/3).
#include "xc/xc_functionals.h"

namespace kint::detail::xc {

// mgga_exchange(func, rs, z, xs0, xs1, t0, t1) with enhancement F(xs^2, t)
template <class T, class F> KINT_FN T eps_mgga_x(const Vars<T> &V, double thr, F &&enh) {
  constexpr double c = -x_factor_c / (2.0 * cbrt2);
  T e(0.0);
  for (int s = 0; s < 2; ++s)
    if (!(V.ns[s] <= thr))
      e += c * opz_pow_clamped(V, s, 4.0 / 3.0) * V.n13 * enh(V.xs2[s], V.ts[s]);
  return e;
}

// t_total(z, a, b) = a ((1 + z)/2)^(5/3) + b ((1 - z)/2)^(5/3)
template <bool POL, class T> KINT_FN T t_total(const Vars<T> &V, const T &a, const T &b) {
  if constexpr (POL)
    return a * pow53(V.opz[0] / 2.0) + b * pow53(V.opz[1] / 2.0);
  else
    return (a + b) / (2.0 * cbrt2 * cbrt2); // (1/2)^(5/3)
}

// ------------------------------------------------------------------- TPSS

template <class T> KINT_FN T eps_mgga_x_tpss(const Vars<T> &V, double thr) {
  constexpr double b = 0.40, c = 1.59096, e = 1.537, kappa = 0.8040, mu = 0.21951;
  const double se = Kokkos::sqrt(e);
  return eps_mgga_x(V, thr, [&](const T &x2, const T &t) {
    const T p = (x2s * x2s) * x2;
    const T z = x2 / (8.0 * t);
    const T z2 = z * z;
    const T alpha = (t - x2 / 8.0) / k_factor_c;
    const T qb = 9.0 / 20.0 * (alpha - 1.0) / sqrt(1.0 + b * alpha * (alpha - 1.0)) + 2.0 * p / 3.0;
    const T opz2 = 1.0 + z2;
    const T num = (mu_ge + c * z2 / (opz2 * opz2)) * p + 146.0 / 2025.0 * qb * qb -
                  73.0 / 405.0 * qb * sqrt(0.5 * (9.0 / 25.0 * z2 + p * p)) +
                  mu_ge * mu_ge / kappa * p * p + 2.0 * se * mu_ge * 9.0 / 25.0 * z2 +
                  e * mu * p * p * p;
    const T den = (1.0 + se * p) * (1.0 + se * p);
    const T fx = num / den;
    return 1.0 + kappa * (1.0 - kappa / (kappa + fx));
  });
}

// TPSS correlation: revPKZB built on PBE correlation (maple/tpss_c.mpl)
template <bool POL, class T> KINT_FN T eps_mgga_c_tpss(const Vars<T> &V, double thr) {
  constexpr double d = 2.8, c0[4] = {0.53, 0.87, 0.50, 2.26};
  constexpr double xi2_den = 38.283120002509214; // (2 (3 pi^2)^(1/3))^2
  const T zt = z_thr(V);
  const T f = pbe_c_at(V.rs, V.z, V.xt2);
  const bool thresholded = POL && zt.v != V.z.v;
  const T ft = thresholded ? pbe_c_at(V.rs, zt, V.xt2) : f;

  // C(zeta, xi)
  T C0;
  if (POL && 1.0 - Kokkos::fabs(V.z.v) <= 1e-12) {
    C0 = T(c0[0] + c0[1] + c0[2] + c0[3]);
  } else {
    const T z2 = V.z * V.z;
    const T c00 = c0[0] + z2 * (c0[1] + z2 * (c0[2] + z2 * c0[3]));
    T den(1.0);
    if constexpr (POL) {
      // xi^2 at z_thr(z); 0 for an unpolarized density
      const T opz = 1.0 + zt, omz = 1.0 - zt;
      const T ttot = V.xs2[0] * pow53(opz / 2.0) + V.xs2[1] * pow53(omz / 2.0);
      const T xi2 = (1.0 - zt * zt) * (ttot - V.xt2) / xi2_den;
      den = 1.0 + xi2 * (pow(opz, -4.0 / 3.0) + pow(omz, -4.0 / 3.0)) / 2.0;
    }
    const T den2 = den * den;
    C0 = c00 / (den2 * den2);
  }

  // tau_W / tau, formed as libxc's expressions do: the comparison with 1
  // decides the derivatives at tau = tau_W
  T aux;
  if constexpr (POL) {
    const T sig = V.sigma[0] + 2.0 * V.sigma[1] + V.sigma[2];
    const T xt2 = sig * (1.0 / (V.n13 * V.n13) / (V.n * V.n));
    T ts[2];
    for (int s = 0; s < 2; ++s) {
      const T c = cbrt(V.rho[s]);
      ts[s] = V.tau[s] * (1.0 / (c * c) / V.rho[s]);
    }
    aux = xt2 * (1.0 / t_total<POL>(V, ts[0], ts[1])) / 8.0;
  } else
    aux = V.sigma[0] * (1.0 / V.n) * (1.0 / V.tau[0]) / 8.0;
  aux = m_min(aux, T(1.0));
  const T aux2 = aux * aux;

  T par(0.0);
  for (int s = 0; s < 2; ++s) {
    if (V.ns[s] <= thr || V.opz[s].v <= dbl_epsilon) {
      par += ft * V.opz[s] / 2.0;
    } else {
      const T opzt = s == 0 ? 1.0 + zt : 1.0 - zt;
      const T fs = pbe_c_at(V.rs * cbrt2 * cbrt(1.0 / opzt), T(1.0), V.xs2[s]);
      par += m_max(fs, ft) * opzt / 2.0;
    }
  }
  const T f0 = -(1.0 + C0) * aux2 * par + (1.0 + C0 * aux2) * f;
  return f0 * (1.0 + d * f0 * aux2 * aux);
}

// ----------------------------------------------------------------- r2SCAN

// r2SCAN's interpolation f(alpha): exp(-c1 a/(1 - a)) below 0, the rSCAN
// polynomial on [0, 2.5], -d exp(c2/(1 - a)) above
template <class T>
KINT_FN T r2scan_f_alpha(const T &a, double c1, double c2, double d, const double (&ff)[8]) {
  if (a.v <= 0.0)
    return exp(-c1 * a / (1.0 - a));
  if (a.v <= 2.5) {
    const T a2 = a * a, a3 = a2 * a, a4 = a2 * a2;
    return ff[0] + ff[1] * a + ff[2] * a2 + ff[3] * a3 + ff[4] * a4 + ff[5] * (a4 * a) +
           ff[6] * (a4 * a2) + ff[7] * (a4 * a3);
  }
  return -d * exp(c2 / (1.0 - a));
}

template <class T> KINT_FN T eps_mgga_x_r2scan(const Vars<T> &V, double thr) {
  constexpr double c1 = 0.667, c2 = 0.8, d = 1.24, k1 = 0.065, eta = 0.001, dp2 = 0.361;
  constexpr double h0x = 1.174, a1 = 4.9479;
  constexpr double ff[8] = {1.0,
                            -0.667,
                            -0.4445555,
                            -0.663086601049,
                            1.451297044490,
                            -0.887998041597,
                            0.234528941479,
                            -0.023185843322};
  constexpr double C2 = -0.162742215233874; // -sum_i i ff_i (1 - h0x)
  constexpr double Cn = 20.0 / 27.0 + eta * 5.0 / 3.0;
  constexpr double dp4 = dp2 * dp2 * dp2 * dp2;
  return eps_mgga_x(V, thr, [&](const T &x2, const T &t) {
    const T p = (x2s * x2s) * x2;
    const T xr = (Cn * C2 * exp(-p * p / dp4) + mu_ge) * p;
    const T h1 = 1.0 + k1 * (1.0 - k1 / (k1 + xr));
    const T alpha = (t - x2 / 8.0) / (k_factor_c + eta * x2 / 8.0);
    const T fa = r2scan_f_alpha(alpha, c1, c2, d, ff);
    const T gx = 1.0 - exp(-a1 / sqrt(x2s * sqrt(x2)));
    return (h1 + fa * (h0x - h1)) * gx;
  });
}

template <bool POL, class T> KINT_FN T eps_mgga_c_r2scan(const Vars<T> &V) {
  constexpr double eta = 0.001, dp2 = 0.361, dp4 = dp2 * dp2 * dp2 * dp2;
  constexpr double gamma = 0.0310906908696549; // (1 - ln 2) / pi^2
  constexpr double b1c = 0.0285764, b2c = 0.0889, b3c = 0.125541;
  constexpr double chi_inf = 0.12802585262625815;
  constexpr double ff[8] = {1.0,
                            -0.64,
                            -0.4352,
                            -1.535685604549,
                            3.061560252175,
                            -1.915710236206,
                            0.516884468372,
                            -0.051848879792};
  constexpr double dfc2 = 1.0 * ff[1] + 2.0 * ff[2] + 3.0 * ff[3] + 4.0 * ff[4] + 5.0 * ff[5] +
                          6.0 * ff[6] + 7.0 * ff[7];
  const T rs = V.rs, x = sqrt(rs);

  // LSDA1 (PW_MOD) and its rs derivative at fixed z
  const T g1 = pw_g(0, rs, x), dg1 = pw_dg(0, rs, x);
  T epw = g1, depw = dg1, phi(1.0), dz(1.0), gc(1.0);
  if constexpr (POL) {
    const T g2 = pw_g(1, rs, x), g3 = pw_g(2, rs, x);
    const T dg2 = pw_dg(1, rs, x), dg3 = pw_dg(2, rs, x);
    const T fz = f_zeta(V), z2 = V.z * V.z, z4 = z2 * z2;
    epw = pw_mix(g1, g2, g3, fz, z4);
    depw = pw_mix(dg1, dg2, dg3, fz, z4);
    phi = 0.5 * (opz_pow(V.opz[0], 2.0 / 3.0) + opz_pow(V.opz[1], 2.0 / 3.0));
    dz = 0.5 * (opz_pow(V.opz[0], 5.0 / 3.0) + opz_pow(V.opz[1], 5.0 / 3.0));
    const T z8 = z4 * z4;
    gc = (1.0 - 2.363 * (cbrt2 - 1.0) * fz) * (1.0 - z8 * z4);
  }
  const T phi3 = phi * phi * phi;

  // LSDA0 and its rs derivative
  const T den0 = 1.0 + b2c * x + b3c * rs;
  const T eclda0 = -b1c / den0;
  const T declda0 = b1c * (b2c / (2.0 * x) + b3c) / (den0 * den0);
  const T elsda0 = eclda0 * gc, delsda0 = declda0 * gc;

  // ec1
  const T t2 = V.xt2 / (16.0 * cbrt2 * cbrt2 * phi * phi * rs);
  const T s2 = (x2s * x2s * cbrt2 * cbrt2) * V.xt2;
  const T w1 = exp(-epw / (gamma * phi3)) - 1.0;
  const T beta = 0.066724550603149220 * (1.0 + 0.1 * rs) / (1.0 + 0.1778 * rs);
  const T y = beta * t2 / (gamma * w1);
  const T dy = dfc2 / (27.0 * gamma * dz * phi3 * w1) *
               (20.0 * rs * (delsda0 - depw) - 45.0 * eta * (elsda0 - epw)) * s2 *
               exp(-s2 * s2 / dp4);
  const T g = 1.0 / sqrt(sqrt(1.0 + 4.0 * (y - dy)));
  const T ec1 = epw + gamma * phi3 * log(1.0 + w1 * (1.0 - g));

  // ec0
  const T ginf = 1.0 / sqrt(sqrt(1.0 + 4.0 * chi_inf * s2));
  const T h0 = b1c * log(1.0 + (exp(-eclda0 / b1c) - 1.0) * (1.0 - ginf));
  const T ec0 = (eclda0 + h0) * gc;

  // alpha
  const T ttot = t_total<POL>(V, V.ts[0], V.ts[1]);
  const T tunif = POL ? t_total<POL>(V, T(1.0), T(1.0)) : T(1.0 / (cbrt2 * cbrt2));
  const T alpha = (ttot - V.xt2 / 8.0) / (k_factor_c * tunif + eta * V.xt2 / 8.0);
  const T fa = r2scan_f_alpha(alpha, 0.64, 1.5, 0.7, ff);
  return ec1 + fa * (ec0 - ec1);
}

// ---------------------------------------------------------------- M06-2X

template <class T> KINT_FN T eps_hyb_mgga_x_m06_2x(const Vars<T> &V, double thr) {
  constexpr double a[12] = {4.600000e-01,  -2.206052e-01, -9.431788e-02, 2.164494e+00,
                            -2.556466e+00, -1.422133e+01, 1.555044e+01,  3.598078e+01,
                            -2.722754e+01, -3.924093e+01, 1.522808e+01,  1.522227e+01};
  constexpr double kappa = 0.8040, mu = 0.2195149727645171;
  return eps_mgga_x(V, thr, [&](const T &x2, const T &t) {
    const T fpbe = 1.0 + kappa * (1.0 - kappa / (kappa + mu * (x2s * x2s) * x2));
    const T w = (k_factor_c - t) / (k_factor_c + t);
    T sw(a[11]);
    for (int i = 10; i >= 0; --i)
      sw = sw * w + a[i];
    return fpbe * sw;
  });
}

// gvt4(alpha, d, x, z) of VSXC, as a function of x^2
template <class T> KINT_FN T gvt4(double alpha, const double (&d)[6], const T &x2, const T &z) {
  const T g = 1.0 + alpha * (x2 + z);
  const T g2 = g * g;
  return d[0] / g + (d[1] * x2 + d[2] * z) / g2 +
         (d[3] * x2 * x2 + d[4] * x2 * z + d[5] * z * z) / (g2 * g);
}

// M06-2X correlation: M05's B97-like terms plus VSXC's, on Stoll-partitioned
// PW_MOD
template <bool POL, class T> KINT_FN T eps_mgga_c_m06_2x(const Vars<T> &V, double thr) {
  constexpr double gamma_ss = 0.06, gamma_ab = 0.0031, alpha_ss = 0.00515088, alpha_ab = 0.00304966,
                   fermi_d_cnst = 1e-10;
  constexpr double css[5] = {3.097855e-01, -5.528642e+00, 1.347420e+01, -3.213623e+01,
                             2.846742e+01};
  constexpr double cab[5] = {8.833596e-01, 3.357972e+01, -7.043548e+01, 4.978271e+01,
                             -1.852891e+01};
  constexpr double dss[6] = {6.902145e-01,  9.847204e-02,  2.214797e-01,
                             -1.968264e-03, -6.775479e-03, 0.000000e+00};
  constexpr double dab[6] = {1.166404e-01, -9.120847e-02, -6.726189e-02,
                             6.720580e-05, 8.448011e-04,  0.000000e+00};
  T e(0.0), par(0.0);
  for (int s = 0; s < 2; ++s) {
    const T p = stoll_par<false>(V, s, thr, [](const T &r) { return pw_ferro<true>(r); });
    const T &x2 = V.xs2[s], &t = V.ts[s];
    // 1 - tau_W / tau as sigma_ss / rho_s / tau_s (the ratio is the same for
    // the total density)
    const int q = POL ? s : 0;
    const T fermi_d = 1.0 - V.sigma[2 * q] * (1.0 / V.rho[q]) * (1.0 / V.tau[q]) / 8.0;
    const T corr = 1.0 - exp(-4.0 * t * t / (fermi_d_cnst * fermi_d_cnst));
    e += p * b97_g(gamma_ss, css, x2) * fermi_d * corr +
         p * gvt4(alpha_ss, dss, x2, 2.0 * (t - k_factor_c)) * fermi_d;
    par += p;
  }
  const T perp = eps_pw<POL, true>(V, sqrt(V.rs)) - par;
  const T x2ab = V.xs2[0] + V.xs2[1];
  const T zab = 2.0 * (V.ts[0] + V.ts[1] - 2.0 * k_factor_c);
  return e + perp * b97_g(gamma_ab, cab, x2ab) + perp * gvt4(alpha_ab, dab, x2ab, zab);
}

// ---------------------------------------------------------------- wB97M-V

// B97M-V's power series sum_k c_k w^a_k u^b_k
struct B97mvTerm {
  double c;
  int a, b;
};
template <int M, class T> KINT_FN T b97mv_g(const B97mvTerm (&t)[M], const T &w, const T &u) {
  T g(0.0);
  for (int k = 0; k < M; ++k) {
    T x(t[k].c);
    for (int i = 0; i < t[k].a; ++i)
      x = x * w;
    for (int i = 0; i < t[k].b; ++i)
      x = x * u;
    g += x;
  }
  return g;
}

// wB97M-V (hyb_mgga_xc_wb97mv): short-range LDA exchange and Stoll-partitioned
// PW_MOD correlation, each with a power series in u = gamma x^2 / (1 +
// gamma x^2) and w = (K - t) / (K + t) (opposite spin: from both t_s).
template <bool POL, class T>
KINT_FN T eps_hyb_mgga_xc_wb97m_v(const Vars<T> &V, double thr, double omega) {
  constexpr B97mvTerm cx[3] = {{0.85, 0, 0}, {1.007, 0, 1}, {0.259, 1, 0}};
  constexpr B97mvTerm css[5] = {
      {0.443, 0, 0}, {-1.437, 0, 4}, {-4.535, 1, 0}, {-3.39, 2, 0}, {4.278, 4, 3}};
  constexpr B97mvTerm cab[6] = {{1.0, 0, 0},    {1.358, 1, 0}, {2.924, 2, 0},
                                {-8.812, 2, 1}, {-1.39, 6, 0}, {9.142, 6, 1}};
  auto u = [](double gamma, const T &x2) { return gamma * x2 / (1.0 + gamma * x2); };
  T e(0.0), par(0.0);
  for (int s = 0; s < 2; ++s) {
    const T px = stoll_par<true>(V, s, thr, [&](const T &r) { return lda_x_erf_ferro(r, omega); });
    const T pc = stoll_par<true>(V, s, thr, [](const T &r) { return pw_ferro<true>(r); });
    const T w = (k_factor_c - V.ts[s]) / (k_factor_c + V.ts[s]);
    e += px * b97mv_g(cx, w, u(0.004, V.xs2[s])) + pc * b97mv_g(css, w, u(0.2, V.xs2[s]));
    par += pc;
  }
  const T perp = eps_pw<POL, true>(V, sqrt(V.rs)) - par;
  const T st = V.ts[0] + V.ts[1], pt = 2.0 * V.ts[0] * V.ts[1];
  const T wos = (k_factor_c * st - pt) / (k_factor_c * st + pt);
  return e + perp * b97mv_g(cab, wos, u(0.006, (V.xs2[0] + V.xs2[1]) / 2.0));
}

} // namespace kint::detail::xc

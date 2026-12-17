#pragma once
// Exchange-correlation functionals at a point, in libxc's formulation: the
// same variables (rs, zeta, reduced gradients), parameters, density, sigma
// and zeta thresholds, and piecewise screens, so results agree with libxc to
// rounding. First derivatives come from forward-mode dual numbers carrying
// d/d(rho, sigma, tau) through every expression.
#include <kint/core/config.h>
#include <kint/xc.h>

namespace kint::detail::xc {

// Value and N directional derivatives.
template <int N> struct Dual {
  double v{0};
  double d[N]{};
  KINT_FN Dual() = default;
  KINT_FN Dual(double x) : v(x) {}
};

template <int N> KINT_FN Dual<N> lift(const Dual<N> &a, double f, double df) {
  Dual<N> r(f);
#pragma unroll
  for (int i = 0; i < N; ++i)
    r.d[i] = df * a.d[i];
  return r;
}

template <int N> KINT_FN Dual<N> operator+(const Dual<N> &a, const Dual<N> &b) {
  Dual<N> r(a.v + b.v);
#pragma unroll
  for (int i = 0; i < N; ++i)
    r.d[i] = a.d[i] + b.d[i];
  return r;
}
template <int N> KINT_FN Dual<N> operator-(const Dual<N> &a, const Dual<N> &b) {
  Dual<N> r(a.v - b.v);
#pragma unroll
  for (int i = 0; i < N; ++i)
    r.d[i] = a.d[i] - b.d[i];
  return r;
}
template <int N> KINT_FN Dual<N> operator-(const Dual<N> &a) {
  Dual<N> r(-a.v);
#pragma unroll
  for (int i = 0; i < N; ++i)
    r.d[i] = -a.d[i];
  return r;
}
template <int N> KINT_FN Dual<N> operator*(const Dual<N> &a, const Dual<N> &b) {
  Dual<N> r(a.v * b.v);
#pragma unroll
  for (int i = 0; i < N; ++i)
    r.d[i] = a.d[i] * b.v + a.v * b.d[i];
  return r;
}
template <int N> KINT_FN Dual<N> operator/(const Dual<N> &a, const Dual<N> &b) {
  const double q = a.v / b.v, ib = 1.0 / b.v;
  Dual<N> r(q);
#pragma unroll
  for (int i = 0; i < N; ++i)
    r.d[i] = (a.d[i] - q * b.d[i]) * ib;
  return r;
}
template <int N> KINT_FN Dual<N> operator+(const Dual<N> &a, double b) {
  Dual<N> r = a;
  r.v += b;
  return r;
}
template <int N> KINT_FN Dual<N> operator+(double b, const Dual<N> &a) { return a + b; }
template <int N> KINT_FN Dual<N> operator-(const Dual<N> &a, double b) { return a + (-b); }
template <int N> KINT_FN Dual<N> operator-(double b, const Dual<N> &a) { return (-a) + b; }
template <int N> KINT_FN Dual<N> operator*(const Dual<N> &a, double b) {
  Dual<N> r(a.v * b);
#pragma unroll
  for (int i = 0; i < N; ++i)
    r.d[i] = a.d[i] * b;
  return r;
}
template <int N> KINT_FN Dual<N> operator*(double b, const Dual<N> &a) { return a * b; }
template <int N> KINT_FN Dual<N> operator/(const Dual<N> &a, double b) { return a * (1.0 / b); }
template <int N> KINT_FN Dual<N> operator/(double a, const Dual<N> &b) {
  const double q = a / b.v;
  return lift(b, q, -q / b.v);
}
template <int N> KINT_FN Dual<N> &operator+=(Dual<N> &a, const Dual<N> &b) { return a = a + b; }

template <int N> KINT_FN Dual<N> log(const Dual<N> &a) {
  return lift(a, Kokkos::log(a.v), 1.0 / a.v);
}
template <int N> KINT_FN Dual<N> exp(const Dual<N> &a) {
  const double e = Kokkos::exp(a.v);
  return lift(a, e, e);
}
template <int N> KINT_FN Dual<N> sqrt(const Dual<N> &a) {
  const double s = Kokkos::sqrt(a.v);
  return lift(a, s, 0.5 / s);
}
template <int N> KINT_FN Dual<N> cbrt(const Dual<N> &a) {
  const double c = Kokkos::cbrt(a.v);
  return lift(a, c, c / (3.0 * a.v));
}
// a^p for a > 0
template <int N> KINT_FN Dual<N> pow(const Dual<N> &a, double p) {
  const double y = Kokkos::pow(a.v, p);
  return lift(a, y, p * y / a.v);
}
template <int N> KINT_FN Dual<N> atan(const Dual<N> &a) {
  return lift(a, Kokkos::atan(a.v), 1.0 / (1.0 + a.v * a.v));
}
template <int N> KINT_FN Dual<N> erf(const Dual<N> &a) {
  constexpr double c = 1.1283791670955126; // 2 / sqrt(pi)
  return lift(a, Kokkos::erf(a.v), c * Kokkos::exp(-a.v * a.v));
}
template <int N> KINT_FN Dual<N> asinh(const Dual<N> &a) {
  return lift(a, Kokkos::asinh(a.v), 1.0 / Kokkos::sqrt(1.0 + a.v * a.v));
}
// a^(5/3) for a >= 0, with its derivative at a = 0
template <int N> KINT_FN Dual<N> pow53(const Dual<N> &a) {
  const double c = Kokkos::cbrt(a.v);
  return lift(a, c * c * a.v, 5.0 / 3.0 * c * c);
}
// libxc's m_max and m_min: one of the arguments, derivatives included
template <class T> KINT_FN T m_max(const T &a, const T &b) { return a.v > b.v ? a : b; }
template <class T> KINT_FN T m_min(const T &a, const T &b) { return a.v > b.v ? b : a; }

template <int N> KINT_FN void seed(Dual<N> &a, int i) { a.d[i] = 1.0; }

// Value, N first and the N(N+1)/2 second derivatives (packed upper triangle,
// row by row): the second-order counterpart of Dual, for the functional's
// Hessian in its inputs (the XC kernel).
template <int N> struct Dual2 {
  static constexpr int NH = N * (N + 1) / 2;
  double v{0};
  double d[N]{};
  double h[NH]{};
  KINT_FN Dual2() = default;
  KINT_FN Dual2(double x) : v(x) {}
};

template <int N> KINT_FN void seed(Dual2<N> &a, int i) { a.d[i] = 1.0; }

// f(a) given f, f' and f'' at a.v
template <int N> KINT_FN Dual2<N> lift(const Dual2<N> &a, double f, double df, double d2f) {
  Dual2<N> r(f);
#pragma unroll
  for (int i = 0; i < N; ++i)
    r.d[i] = df * a.d[i];
  int k = 0;
#pragma unroll
  for (int i = 0; i < N; ++i)
#pragma unroll
    for (int j = i; j < N; ++j, ++k)
      r.h[k] = df * a.h[k] + d2f * a.d[i] * a.d[j];
  return r;
}

template <int N> KINT_FN Dual2<N> operator+(const Dual2<N> &a, const Dual2<N> &b) {
  Dual2<N> r(a.v + b.v);
#pragma unroll
  for (int i = 0; i < N; ++i)
    r.d[i] = a.d[i] + b.d[i];
#pragma unroll
  for (int k = 0; k < Dual2<N>::NH; ++k)
    r.h[k] = a.h[k] + b.h[k];
  return r;
}
template <int N> KINT_FN Dual2<N> operator-(const Dual2<N> &a) {
  Dual2<N> r(-a.v);
#pragma unroll
  for (int i = 0; i < N; ++i)
    r.d[i] = -a.d[i];
#pragma unroll
  for (int k = 0; k < Dual2<N>::NH; ++k)
    r.h[k] = -a.h[k];
  return r;
}
template <int N> KINT_FN Dual2<N> operator-(const Dual2<N> &a, const Dual2<N> &b) {
  return a + (-b);
}
template <int N> KINT_FN Dual2<N> operator*(const Dual2<N> &a, const Dual2<N> &b) {
  Dual2<N> r(a.v * b.v);
#pragma unroll
  for (int i = 0; i < N; ++i)
    r.d[i] = a.d[i] * b.v + a.v * b.d[i];
  int k = 0;
#pragma unroll
  for (int i = 0; i < N; ++i)
#pragma unroll
    for (int j = i; j < N; ++j, ++k)
      r.h[k] = a.h[k] * b.v + a.v * b.h[k] + a.d[i] * b.d[j] + a.d[j] * b.d[i];
  return r;
}
template <int N> KINT_FN Dual2<N> operator*(const Dual2<N> &a, double b) {
  Dual2<N> r(a.v * b);
#pragma unroll
  for (int i = 0; i < N; ++i)
    r.d[i] = a.d[i] * b;
#pragma unroll
  for (int k = 0; k < Dual2<N>::NH; ++k)
    r.h[k] = a.h[k] * b;
  return r;
}
template <int N> KINT_FN Dual2<N> operator*(double b, const Dual2<N> &a) { return a * b; }
template <int N> KINT_FN Dual2<N> operator+(const Dual2<N> &a, double b) {
  Dual2<N> r = a;
  r.v += b;
  return r;
}
template <int N> KINT_FN Dual2<N> operator+(double b, const Dual2<N> &a) { return a + b; }
template <int N> KINT_FN Dual2<N> operator-(const Dual2<N> &a, double b) { return a + (-b); }
template <int N> KINT_FN Dual2<N> operator-(double b, const Dual2<N> &a) { return (-a) + b; }
template <int N> KINT_FN Dual2<N> operator/(double a, const Dual2<N> &b) {
  const double q = a / b.v, ib = 1.0 / b.v;
  return lift(b, q, -q * ib, 2.0 * q * ib * ib);
}
template <int N> KINT_FN Dual2<N> operator/(const Dual2<N> &a, const Dual2<N> &b) {
  return a * (1.0 / b);
}
template <int N> KINT_FN Dual2<N> operator/(const Dual2<N> &a, double b) { return a * (1.0 / b); }
template <int N> KINT_FN Dual2<N> &operator+=(Dual2<N> &a, const Dual2<N> &b) {
  return a = a + b;
}

template <int N> KINT_FN Dual2<N> log(const Dual2<N> &a) {
  const double i = 1.0 / a.v;
  return lift(a, Kokkos::log(a.v), i, -i * i);
}
template <int N> KINT_FN Dual2<N> exp(const Dual2<N> &a) {
  const double e = Kokkos::exp(a.v);
  return lift(a, e, e, e);
}
template <int N> KINT_FN Dual2<N> sqrt(const Dual2<N> &a) {
  const double s = Kokkos::sqrt(a.v);
  return lift(a, s, 0.5 / s, -0.25 / (s * a.v));
}
template <int N> KINT_FN Dual2<N> cbrt(const Dual2<N> &a) {
  const double c = Kokkos::cbrt(a.v), d = c / (3.0 * a.v);
  return lift(a, c, d, -2.0 * d / (3.0 * a.v));
}
template <int N> KINT_FN Dual2<N> pow(const Dual2<N> &a, double p) {
  const double y = Kokkos::pow(a.v, p), d = p * y / a.v;
  return lift(a, y, d, (p - 1.0) * d / a.v);
}
template <int N> KINT_FN Dual2<N> atan(const Dual2<N> &a) {
  const double q = 1.0 / (1.0 + a.v * a.v);
  return lift(a, Kokkos::atan(a.v), q, -2.0 * a.v * q * q);
}
template <int N> KINT_FN Dual2<N> erf(const Dual2<N> &a) {
  constexpr double c = 1.1283791670955126; // 2 / sqrt(pi)
  const double g = c * Kokkos::exp(-a.v * a.v);
  return lift(a, Kokkos::erf(a.v), g, -2.0 * a.v * g);
}
template <int N> KINT_FN Dual2<N> asinh(const Dual2<N> &a) {
  const double q = 1.0 / Kokkos::sqrt(1.0 + a.v * a.v);
  return lift(a, Kokkos::asinh(a.v), q, -a.v * q * q * q);
}
// a^(5/3) for a >= 0, with its derivatives at a = 0 (the second infinite
// there, left 0)
template <int N> KINT_FN Dual2<N> pow53(const Dual2<N> &a) {
  const double c = Kokkos::cbrt(a.v);
  return lift(a, c * c * a.v, 5.0 / 3.0 * c * c, c > 0 ? 10.0 / (9.0 * c) : 0.0);
}

// Constants of libxc's maple/util.mpl.
inline constexpr double rs_factor = 0.6203504908994001; // (3/(4 pi))^(1/3)
inline constexpr double x_factor_c = 0.9305257363491;   // 3/8 (3/pi)^(1/3) 4^(2/3)
inline constexpr double x2s = 0.1282782438530422;       // 1/(2 (6 pi^2)^(1/3))
inline constexpr double cbrt2 = 1.2599210498948732;
inline constexpr double fzeta_den = 0.5198420997897464; // 2^(4/3) - 2
inline constexpr double dbl_epsilon = 2.220446049250313e-16;
inline constexpr double k_factor_c = 4.557799872345596; // 3/10 (6 pi^2)^(2/3)
inline constexpr double mu_ge = 10.0 / 81.0;
inline constexpr double tau_threshold = 1e-20; // libxc's default

using kint::xc::Family;

// libxc ids of the primitive functionals implemented here.
enum Id : int {
  lda_x = 1,
  lda_c_vwn = 7,
  lda_c_vwn_rpa = 8,
  lda_c_pw = 12,
  lda_c_vwn_3 = 30,
  gga_x_pbe = 101,
  gga_x_b88 = 106,
  gga_x_pw91 = 109,
  gga_c_pbe = 130,
  gga_c_lyp = 131,
  gga_c_p86 = 132,
  gga_c_pw91 = 134,
  hyb_gga_xc_b97 = 407,
  gga_x_ityh = 529,
  hyb_gga_xc_wb97 = 463,
  hyb_gga_xc_wb97x = 464,
  hyb_gga_xc_wb97x_v = 466,
  hyb_gga_xc_wb97x_d = 471,
  hyb_gga_xc_wb97x_d3 = 399,
  mgga_x_tpss = 202,
  mgga_c_tpss = 231,
  mgga_c_m06_2x = 236,
  hyb_mgga_x_m06_2x = 450,
  mgga_x_r2scan = 497,
  mgga_c_r2scan = 498,
  hyb_mgga_xc_wb97m_v = 531,
};

KINT_FN constexpr Family family(int id) {
  switch (id) {
  case lda_x:
  case lda_c_vwn:
  case lda_c_vwn_rpa:
  case lda_c_pw:
  case lda_c_vwn_3:
    return Family::LDA;
  case mgga_x_tpss:
  case mgga_c_tpss:
  case mgga_c_m06_2x:
  case hyb_mgga_x_m06_2x:
  case mgga_x_r2scan:
  case mgga_c_r2scan:
  case hyb_mgga_xc_wb97m_v:
    return Family::MGGA;
  default:
    return Family::GGA;
  }
}

// libxc's per-functional density threshold (xc_func_info_type), from which
// sigma_threshold = dens_threshold^(4/3); zeta_threshold is DBL_EPSILON and
// tau_threshold 1e-20.
KINT_FN constexpr double dens_threshold(int id) {
  switch (id) {
  case gga_c_pbe:
  case gga_c_pw91:
  case mgga_c_m06_2x:
    return 1e-12;
  case gga_c_lyp:
  case hyb_gga_xc_b97:
  case gga_x_ityh:
  case hyb_gga_xc_wb97:
  case hyb_gga_xc_wb97x:
  case hyb_gga_xc_wb97x_v:
  case hyb_gga_xc_wb97x_d:
  case hyb_gga_xc_wb97x_d3:
    return 1e-14;
  case mgga_x_r2scan:
    return 1e-11;
  case hyb_mgga_xc_wb97m_v:
    return 1e-13;
  default:
    return 1e-15;
  }
}

// The variables of libxc's functional expressions at one point.
template <class T> struct Vars {
  T n, n13, rs, z; // total density, n^(1/3), Wigner-Seitz radius, polarisation
  T opz[2];        // 1 + z and 1 - z as libxc's correlation forms them
  T fs[2];         // 2 n_s / n, as its exchange forms 1 +- z
  T xt2;           // |grad n|^2 / n^(8/3)
  T xs2[2];        // |grad n_s|^2 / n_s^(8/3)
  T ts[2];         // tau_s / n_s^(5/3)
  T tau[2];        // clipped tau inputs (unpolarized: the total in tau[0])
  T sigma[3];      // clipped sigma inputs (unpolarized: sigma[0])
  T rho[2];        // clipped rho inputs (unpolarized: the total in rho[0])
  double ns[2];    // spin densities, for the density screens
};

// (1 + z)^p with libxc's zeta threshold (opz_pow_n)
template <class T> KINT_FN T opz_pow(const T &opz, double p) {
  if (opz.v <= dbl_epsilon)
    return T(Kokkos::pow(dbl_epsilon, p));
  return pow(opz, p);
}

// (1 + z_thr(+-z))^p of libxc's GGA exchange: z_thr clamps z to
// [zeta_thr - 1, 1 - zeta_thr], judged on 2 n_s / n, and the result goes
// through opz_pow_n's own threshold.
template <class T> KINT_FN T opz_pow_clamped(const Vars<T> &V, int s, double p) {
  T zs;
  if (V.fs[s].v <= dbl_epsilon)
    zs = T(dbl_epsilon - 1.0);
  else if (V.fs[1 - s].v <= dbl_epsilon)
    zs = T(1.0 - dbl_epsilon);
  else
    zs = s == 0 ? V.z : -V.z;
  return opz_pow(1.0 + zs, p);
}

template <class T> KINT_FN T f_zeta(const Vars<T> &V) {
  return (opz_pow(V.opz[0], 4.0 / 3.0) + opz_pow(V.opz[1], 4.0 / 3.0) - 2.0) / fzeta_den;
}
// f_zeta and phi = ((1 + z)^(2/3) + (1 - z)^(2/3)) / 2 of a given z
template <class T> KINT_FN T f_zeta_of(const T &z) {
  return (opz_pow(1.0 + z, 4.0 / 3.0) + opz_pow(1.0 - z, 4.0 / 3.0) - 2.0) / fzeta_den;
}
template <class T> KINT_FN T phi_of(const T &z) {
  return 0.5 * (opz_pow(1.0 + z, 2.0 / 3.0) + opz_pow(1.0 - z, 2.0 / 3.0));
}
// z_thr(z) of libxc's correlation: z clamped to [zeta_thr - 1, 1 - zeta_thr],
// judged on 1 + z and 1 - z
template <class T> KINT_FN T z_thr(const Vars<T> &V) {
  if (V.opz[0].v <= dbl_epsilon)
    return T(dbl_epsilon - 1.0);
  if (V.opz[1].v <= dbl_epsilon)
    return T(1.0 - dbl_epsilon);
  return V.z;
}

// ---------------------------------------------------------------- exchange

template <class T> KINT_FN T eps_lda_x(const Vars<T> &V, double thr) {
  // lda_x_spin = -X_FACTOR_C (1 + z)^(4/3) 2^(-4/3) (RS_FACTOR / rs)
  constexpr double c = -x_factor_c / (2.0 * cbrt2); // 2^(-4/3) = 1 / (2 2^(1/3))
  T e(0.0);
  for (int s = 0; s < 2; ++s)
    if (!(V.ns[s] <= thr))
      e += c * opz_pow(V.fs[s], 4.0 / 3.0) * V.n13;
  return e;
}

// gga_exchange(func, rs, z, xs0, xs1) with enhancement factor F(xs^2)
template <class T, class F> KINT_FN T eps_gga_x(const Vars<T> &V, double thr, F &&enh) {
  constexpr double c = -x_factor_c / (2.0 * cbrt2);
  T e(0.0);
  for (int s = 0; s < 2; ++s)
    if (!(V.ns[s] <= thr))
      e += c * opz_pow_clamped(V, s, 4.0 / 3.0) * V.n13 * enh(V.xs2[s]);
  return e;
}

template <class T> KINT_FN T eps_gga_x_pbe(const Vars<T> &V, double thr) {
  constexpr double kappa = 0.8040, mu = 0.2195149727645171;
  return eps_gga_x(V, thr, [&](const T &x2) {
    return 1.0 + kappa * (1.0 - kappa / (kappa + mu * (x2s * x2s) * x2));
  });
}

template <class T> KINT_FN T eps_gga_x_b88(const Vars<T> &V, double thr) {
  constexpr double beta = 0.0042, gamma = 6.0;
  return eps_gga_x(V, thr, [&](const T &x2) {
    const T x = sqrt(x2);
    return 1.0 + beta / x_factor_c * x2 / (1.0 + gamma * beta * x * asinh(x));
  });
}

template <class T> KINT_FN T eps_gga_x_pw91(const Vars<T> &V, double thr) {
  constexpr double a = 0.19645, b = 7.7956, c = 0.2743, d = -0.1508, f = 0.004, alpha = 100.0;
  return eps_gga_x(V, thr, [&](const T &x2) {
    const T s2 = (x2s * x2s) * x2, s = sqrt(s2), s4 = s2 * s2;
    const T num = (c + d * exp(-alpha * s2)) * s2 - f * s4;
    const T den = 1.0 + s * a * asinh(b * s) + f * s4;
    return 1.0 + num / den;
  });
}

// ------------------------------------------------- short-range exchange

// libxc's attenuation_erf(a) (maple/attenuation.mpl): the erfc-screened
// fraction of LDA exchange, by its large-a series (to a^-16) from a = 1.35.
template <class T> KINT_FN T attenuation_erf(const T &a) {
  constexpr double cut = 1.35;
  if (a.v >= cut) {
    const T b = m_max(a, T(cut));
    const T u = 1.0 / (b * b);
    // 1/36 u - 1/960 u^2 + ... - 1/2021444812800 u^8
    constexpr double c[8] = {1.0 / 36.0,          -1.0 / 960.0,          1.0 / 26880.0,
                             -1.0 / 829440.0,     1.0 / 28385280.0,      -1.0 / 1073479680.0,
                             1.0 / 44590694400.0, -1.0 / 2021444812800.0};
    T s(c[7]);
    for (int k = 6; k >= 0; --k)
      s = s * u + c[k];
    return s * u;
  }
  const T b = m_min(a, T(cut));
  constexpr double sqrt_pi = 1.7724538509055159;
  const T b2 = b * b;
  const T e = exp(-1.0 / (4.0 * b2));
  // 1 - 8/3 b (sqrt(pi) erf(1/(2b)) + 2b (e - 3/2 - 2 b^2 (e - 1)))
  return 1.0 - 8.0 / 3.0 * b *
                   (sqrt_pi * erf(1.0 / (2.0 * b)) + 2.0 * b * (e - 1.5 - 2.0 * b2 * (e - 1.0)));
}

// B88's enhancement factor of x^2
template <class T> KINT_FN T b88_f(const T &x2) {
  constexpr double beta = 0.0042, gamma = 6.0;
  const T x = sqrt(x2);
  return 1.0 + beta / x_factor_c * x2 / (1.0 + gamma * beta * x * asinh(x));
}

// ITYH short-range B88 (gga_x_ityh): B88 per spin times attenuation_erf of
// omega / (2 k_GGA), k_GGA = sqrt(9 pi / (2 X_FACTOR_C F_B88)) n_s^(1/3).
template <class T> KINT_FN T eps_gga_x_ityh(const Vars<T> &V, double thr, double omega) {
  constexpr double c = -x_factor_c / (2.0 * cbrt2), pi = 3.141592653589793;
  T e(0.0);
  for (int s = 0; s < 2; ++s)
    if (!(V.ns[s] <= thr)) {
      const T f = b88_f(V.xs2[s]);
      // n_s^(1/3) with n_s = (1 + z_thr) n / 2
      const T ns13 = opz_pow_clamped(V, s, 1.0 / 3.0) * V.n13 / cbrt2;
      const T k = sqrt(9.0 * pi / (2.0 * x_factor_c * f)) * ns13;
      e += c * opz_pow_clamped(V, s, 4.0 / 3.0) * V.n13 * attenuation_erf(omega / (2.0 * k)) * f;
    }
  return e;
}

// lda_x_erf_spin(r, 1) (lda_x_erf.mpl): fully polarized short-range LDA
// exchange at Wigner-Seitz radius r
template <class T> KINT_FN T lda_x_erf_ferro(const T &r, double omega) {
  constexpr double pi = 3.141592653589793;
  const double a_cnst = Kokkos::cbrt(4.0 / (9.0 * pi)) * omega / 2.0;
  return -rs_factor * x_factor_c / r * attenuation_erf(a_cnst * r / cbrt2);
}

// ------------------------------------------------------------- correlation

// VWN's interpolation f_aux(A, b, c, x0, rs) (maple/vwn.mpl)
template <class T>
KINT_FN T vwn_aux(double A, double b, double c, double x0, const T &rs, const T &x) {
  const double Q = Kokkos::sqrt(4.0 * c - b * b);
  const double f1 = 2.0 * b / Q, f2 = b * x0 / (x0 * x0 + b * x0 + c),
               f3 = 2.0 * (2.0 * x0 + b) / Q;
  const T fx = rs + b * x + c;
  const T xm = x - x0;
  return A * (log(rs / fx) + (f1 - f2 * f3) * atan(Q / (2.0 * x + b)) - f2 * log(xm * xm / fx));
}

struct VwnSet {
  double A, b, c, x0;
};
// VWN fits (paramagnetic, ferromagnetic, spin stiffness), and their RPA
// counterparts
KINT_FN constexpr VwnSet vwn5(int k) {
  return k == 0   ? VwnSet{0.0310907, 3.72744, 12.9352, -0.10498}
         : k == 1 ? VwnSet{0.01554535, 7.06042, 18.0578, -0.32500}
                  : VwnSet{-0.01688686394038963, 1.13107, 13.0045, -0.0047584};
}
KINT_FN constexpr VwnSet vwn_rpa(int k) {
  return k == 0   ? VwnSet{0.0310907, 13.0720, 42.7198, -0.409286}
         : k == 1 ? VwnSet{0.01554535, 20.1231, 101.578, -0.743294}
                  : VwnSet{-0.01688686394038963, 1.06835, 11.4813, -0.228344};
}

template <class T> KINT_FN T vwn(const VwnSet &p, const T &rs, const T &x) {
  return vwn_aux(p.A, p.b, p.c, p.x0, rs, x);
}

inline constexpr double fpp_vwn = 1.7099209341613653; // 4 / (9 (2^(1/3) - 1))

template <bool POL, class T> KINT_FN T eps_vwn5(const Vars<T> &V) {
  const T x = sqrt(V.rs);
  T e = vwn(vwn5(0), V.rs, x);
  if constexpr (POL) {
    const T fz = f_zeta(V), z2 = V.z * V.z, z4 = z2 * z2;
    const T dmc = vwn(vwn5(1), V.rs, x) - vwn(vwn5(0), V.rs, x);
    e = e + vwn(vwn5(2), V.rs, x) * fz * (1.0 - z4) / fpp_vwn + dmc * fz * z4;
  }
  return e;
}

template <bool POL, class T> KINT_FN T eps_vwn_rpa(const Vars<T> &V) {
  const T x = sqrt(V.rs);
  if constexpr (POL) {
    const T fz = f_zeta(V);
    return vwn(vwn_rpa(0), V.rs, x) * (1.0 - fz) + vwn(vwn_rpa(1), V.rs, x) * fz;
  } else {
    return vwn(vwn_rpa(0), V.rs, x);
  }
}

template <bool POL, class T> KINT_FN T eps_vwn3(const Vars<T> &V) {
  const T x = sqrt(V.rs);
  T e = vwn(vwn5(0), V.rs, x);
  if constexpr (POL) {
    const T fz = f_zeta(V), z2 = V.z * V.z, z4 = z2 * z2;
    const T dmc = vwn(vwn5(1), V.rs, x) - vwn(vwn5(0), V.rs, x);
    const T drpa = vwn(vwn_rpa(1), V.rs, x) - vwn(vwn_rpa(0), V.rs, x);
    e = e + dmc / drpa * vwn(vwn_rpa(2), V.rs, x) * fz * (1.0 - z4) / fpp_vwn + dmc * fz * z4;
  }
  return e;
}

// Perdew-Wang 92: g(k, rs) of libxc's lda_c_pw with its original (PW) or
// modified (PW_MOD, more digits, as PBE uses) parameters, and dg/drs.
struct PwG {
  double a, alpha1, beta1, beta2, beta3, beta4;
};
template <bool MOD> KINT_FN constexpr PwG pw_params(int k) {
  constexpr double am[3] = {0.0310907, 0.01554535, 0.0168869};
  constexpr double ao[3] = {0.031091, 0.015545, 0.016887};
  constexpr double alpha1[3] = {0.21370, 0.20548, 0.11125};
  constexpr double beta1[3] = {7.5957, 14.1189, 10.357};
  constexpr double beta2[3] = {3.5876, 6.1977, 3.6231};
  constexpr double beta3[3] = {1.6382, 3.3662, 0.88026};
  constexpr double beta4[3] = {0.49294, 0.62517, 0.49671};
  return {MOD ? am[k] : ao[k], alpha1[k], beta1[k], beta2[k], beta3[k], beta4[k]};
}
template <bool MOD> KINT_FN constexpr double pw_fz20() {
  return MOD ? 1.709920934161365617563962776245 : 1.709921;
}

template <bool MOD = true, class T> KINT_FN T pw_g(int k, const T &rs, const T &x) {
  const PwG p = pw_params<MOD>(k);
  const T aux = p.beta1 * x + p.beta2 * rs + p.beta3 * rs * x + p.beta4 * rs * rs;
  return -2.0 * p.a * (1.0 + p.alpha1 * rs) * log(1.0 + 1.0 / (2.0 * p.a * aux));
}
template <bool MOD = true, class T> KINT_FN T pw_dg(int k, const T &rs, const T &x) {
  const PwG p = pw_params<MOD>(k);
  const T aux = p.beta1 * x + p.beta2 * rs + p.beta3 * rs * x + p.beta4 * rs * rs;
  const T daux = p.beta1 / (2.0 * x) + p.beta2 + 1.5 * p.beta3 * x + 2.0 * p.beta4 * rs;
  const T L = 1.0 + 1.0 / (2.0 * p.a * aux);
  return -2.0 * p.a * p.alpha1 * log(L) + (1.0 + p.alpha1 * rs) * daux / (aux * aux * L);
}
// f_pw(rs, z) from g(1..3), f_zeta(z) and z^4
template <bool MOD = true, class T>
KINT_FN T pw_mix(const T &g1, const T &g2, const T &g3, const T &fz, const T &z4) {
  constexpr double fz20 = pw_fz20<MOD>();
  return g1 + z4 * fz * (g2 - g1 + g3 / fz20) - fz * g3 / fz20;
}
// f_pw at a given rs and z
template <bool MOD = true, class T> KINT_FN T pw_at(const T &rs, const T &z) {
  const T x = sqrt(rs), z2 = z * z;
  return pw_mix<MOD>(pw_g<MOD>(0, rs, x), pw_g<MOD>(1, rs, x), pw_g<MOD>(2, rs, x), f_zeta_of(z),
                     z2 * z2);
}

template <bool POL, bool MOD = true, class T> KINT_FN T eps_pw(const Vars<T> &V, const T &x) {
  const T g1 = pw_g<MOD>(0, V.rs, x);
  if constexpr (POL) {
    const T g2 = pw_g<MOD>(1, V.rs, x), g3 = pw_g<MOD>(2, V.rs, x);
    const T z2 = V.z * V.z;
    return pw_mix<MOD>(g1, g2, g3, f_zeta(V), z2 * z2);
  } else {
    return g1;
  }
}
template <bool POL, class T> KINT_FN T eps_pw_mod(const Vars<T> &V, const T &x) {
  return eps_pw<POL, true>(V, x);
}

// PBE's gradient correction H(rs, phi, t^2) added to eps_pw
template <class T>
KINT_FN T pbe_h(const T &epw, const T &rs, const T &phi, const T &xt2, double beta) {
  constexpr double gamma = 0.0310906908696549; // (1 - ln 2) / pi^2
  const T phi3 = phi * phi * phi;
  // t^2 = xt^2 / (16 2^(2/3) phi^2 rs)
  const T t2 = xt2 / (16.0 * cbrt2 * cbrt2 * phi * phi * rs);
  const T A = beta / (gamma * (exp(-epw / (gamma * phi3)) - 1.0));
  const T f1 = t2 + A * t2 * t2;
  const T f2 = beta * f1 / (gamma * (1.0 + A * f1));
  return gamma * phi3 * log(1.0 + f2);
}
// PBE correlation at a given rs, z and xt^2
template <class T> KINT_FN T pbe_c_at(const T &rs, const T &z, const T &xt2) {
  const T epw = pw_at(rs, z);
  return epw + pbe_h(epw, rs, phi_of(z), xt2, 0.06672455060314922);
}

template <bool POL, class T> KINT_FN T eps_gga_c_pbe(const Vars<T> &V) {
  const T x = sqrt(V.rs);
  const T epw = eps_pw_mod<POL>(V, x);
  T phi(1.0);
  if constexpr (POL)
    phi = 0.5 * (opz_pow(V.opz[0], 2.0 / 3.0) + opz_pow(V.opz[1], 2.0 / 3.0));
  return epw + pbe_h(epw, V.rs, phi, V.xt2, 0.06672455060314922);
}

template <bool POL, class T> KINT_FN T eps_gga_c_lyp(const Vars<T> &V) {
  constexpr double a = 0.04918, b = 0.132, c = 0.2533, d = 0.349;
  constexpr double Cf = 2.871234000188191; // 3/10 (3 pi^2)^(2/3)
  constexpr double aux6 = 1.0 / (4.0 * cbrt2 * cbrt2), aux4 = aux6 / 4.0, aux5 = aux4 / 18.0;
  const T rr = 1.0 / V.n13;
  const T den = 1.0 + d * rr;
  const T omega = b * exp(-c * rr) / den;
  const T delta = (c + d / den) * rr;
  const T omz2 = 1.0 - V.z * V.z;
  T p83[2], p113[2], p2[2];
  for (int s = 0; s < 2; ++s) {
    if constexpr (POL) {
      p83[s] = opz_pow(V.opz[s], 8.0 / 3.0);
      p113[s] = opz_pow(V.opz[s], 11.0 / 3.0);
      p2[s] = opz_pow(V.opz[s], 2.0);
    } else {
      p83[s] = T(1.0);
      p113[s] = T(1.0);
      p2[s] = T(1.0);
    }
  }
  const T t1 = -omz2 / den;
  const T t2 = -V.xt2 * (omz2 * (47.0 - 7.0 * delta) / 72.0 - 2.0 / 3.0);
  const T t3 = -Cf / 2.0 * omz2 * (p83[0] + p83[1]);
  const T s83 = V.xs2[0] * p83[0] + V.xs2[1] * p83[1];
  const T t4 = aux4 * omz2 * (2.5 - delta / 18.0) * s83;
  const T t5 = aux5 * omz2 * (delta - 11.0) * (V.xs2[0] * p113[0] + V.xs2[1] * p113[1]);
  const T t6 =
      -aux6 * (2.0 / 3.0 * s83 - p2[0] * V.xs2[1] * p83[1] / 4.0 - p2[1] * V.xs2[0] * p83[0] / 4.0);
  return a * (t1 + omega * (t2 + t3 + t4 + t5 + t6));
}

template <bool POL, class T> KINT_FN T eps_lda_c_pw(const Vars<T> &V) {
  return eps_pw<POL, false>(V, sqrt(V.rs));
}

template <bool POL, class T> KINT_FN T eps_gga_c_pw91(const Vars<T> &V) {
  constexpr double alpha = 0.09;
  constexpr double nu = 15.755920349483144; // 16/pi (3 pi^2)^(1/3)
  constexpr double beta = nu * 4.235e-3;
  constexpr double c1 = beta * beta / (2.0 * alpha), c2 = 2.0 * alpha / beta;
  constexpr double cxc0 = 2.568e-3, cx = -0.001667;
  constexpr double h_a1 = -66.34364396064501; // -400/pi (4/(9 pi))^(1/3)
  const T x = sqrt(V.rs);
  const T epw = eps_pw<POL, false>(V, x);
  T phi(1.0);
  if constexpr (POL)
    phi = 0.5 * (opz_pow(V.opz[0], 2.0 / 3.0) + opz_pow(V.opz[1], 2.0 / 3.0));
  const T phi3 = phi * phi * phi;
  const T t2 = V.xt2 / (16.0 * cbrt2 * cbrt2 * phi * phi * V.rs);
  const T A = c2 / (exp(-2.0 * alpha * epw / (phi3 * (beta * beta))) - 1.0);
  const T t4 = t2 * t2;
  const T H0 = c1 * phi3 * log(1.0 + c2 * (t2 + A * t4) / (1.0 + A * t2 + A * A * t4));
  const T rg = (2.568 + 23.266 * V.rs + 0.007389 * V.rs * V.rs) /
               (1000.0 * (1.0 + 8.723 * V.rs + 0.472 * V.rs * V.rs));
  const T H1 = nu * (rg - cxc0 - 3.0 * cx / 7.0) * phi3 * t2 * exp(h_a1 * V.rs * (phi3 * phi) * t2);
  return epw + H0 + H1;
}

// Perdew-Zunger 81 (lda_c_pz), paramagnetic (k = 0) and ferromagnetic (1)
template <class T> KINT_FN T pz_ec(int k, const T &rs) {
  constexpr double gamma[2] = {-0.1423, -0.0843}, beta1[2] = {1.0529, 1.3981},
                   beta2[2] = {0.3334, 0.2611}, a[2] = {0.0311, 0.01555}, b[2] = {-0.048, -0.0269},
                   c[2] = {0.0020, 0.0007}, d[2] = {-0.0116, -0.0048};
  if (rs.v >= 1.0)
    return gamma[k] / (1.0 + beta1[k] * sqrt(rs) + beta2[k] * rs);
  const T l = log(rs);
  return a[k] * l + b[k] + c[k] * rs * l + d[k] * rs;
}

template <bool POL, class T> KINT_FN T eps_gga_c_p86(const Vars<T> &V) {
  constexpr double malpha = 0.023266, mbeta = 7.389e-6, mgamma = 8.723, mdelta = 0.472,
                   aa = 0.001667, bb = 0.002568, ftilde = 1.745 * 0.11;
  const T e1 = pz_ec(0, V.rs);
  T epz = e1;
  T dd(1.0);
  if constexpr (POL) {
    epz = e1 + (pz_ec(1, V.rs) - e1) * f_zeta(V);
    dd = sqrt(opz_pow(V.opz[0], 5.0 / 3.0) + opz_pow(V.opz[1], 5.0 / 3.0)) / Kokkos::sqrt(2.0);
  }
  const T rs = V.rs;
  const T cc = aa + (bb + malpha * rs + mbeta * rs * rs) /
                        (1.0 + mgamma * rs + mdelta * rs * rs + 1.0e4 * mbeta * rs * rs * rs);
  const T x1 = sqrt(V.xt2) / sqrt(rs / rs_factor);
  const T mphi = ftilde * ((aa + bb) / cc) * x1;
  return epz + x1 * x1 * exp(-mphi) * cc / dd;
}

// Stoll's same-spin part of an LDA correlation f(rs, z) (lda_stoll_par):
// (1 +- z)/2 f(rs 2^(1/3) (1 +- z)^(-1/3), 1), 0 where that spin is screened.
// The prefactor takes 1 +- z as formed from z; the scaled rs takes it as
// 2 n_s / n (FS) or also from z, as libxc's generated code of the functional
// at hand does.
template <bool FS, class T, class F>
KINT_FN T stoll_par(const Vars<T> &V, int s, double thr, F &&f) {
  if (V.ns[s] <= thr || V.opz[s].v <= dbl_epsilon)
    return T(0.0);
  return V.opz[s] / 2.0 * f(V.rs * cbrt2 * opz_pow(FS ? V.fs[s] : V.opz[s], -1.0 / 3.0));
}

// f_pw(rs, 1) and f_lda_x(rs, 1)
template <bool MOD, class T> KINT_FN T pw_ferro(const T &rs) { return pw_at<MOD>(rs, T(1.0)); }
template <class T> KINT_FN T lda_x_ferro(const T &rs) {
  return -x_factor_c * opz_pow(T(2.0), 4.0 / 3.0) / (2.0 * cbrt2) * (rs_factor / rs);
}

// B97's g(gamma, c, x) as a function of x^2
template <int M, class T> KINT_FN T b97_g(double gamma, const double (&c)[M], const T &x2) {
  const T u = gamma * x2 / (1.0 + gamma * x2);
  T g(c[M - 1]);
  for (int i = M - 2; i >= 0; --i)
    g = g * u + c[i];
  return g;
}

// wB97-type range-separated B97 (hyb_gga_xc_wb97*): short-range LDA exchange
// and PW correlation, each with a B97 power series in u.
struct Wb97Params {
  double cx[5], css[5], cab[5], omega;
};
KINT_FN constexpr Wb97Params wb97_params(int id) {
  switch (id) {
  case hyb_gga_xc_wb97:
    return {{1.00000e+00, 1.13116e+00, -2.74915e+00, 1.20900e+01, -5.71642e+00},
            {1.00000e+00, -2.55352e+00, 1.18926e+01, -2.69452e+01, 1.70927e+01},
            {1.00000e+00, 3.99051e+00, -1.70066e+01, 1.07292e+00, 8.88211e+00},
            0.4};
  case hyb_gga_xc_wb97x:
    return {{8.42294e-01, 7.26479e-01, 1.04760e+00, -5.70635e+00, 1.32794e+01},
            {1.00000e+00, -4.33879e+00, 1.82308e+01, -3.17430e+01, 1.72901e+01},
            {1.00000e+00, 2.37031e+00, -1.13995e+01, 6.58405e+00, -3.78132e+00},
            0.3};
  case hyb_gga_xc_wb97x_v:
    return {{0.833, 0.603, 1.194, 0.0, 0.0},
            {0.556, -0.257, 0.0, 0.0, 0.0},
            {1.219, -1.850, 0.0, 0.0, 0.0},
            0.3};
  case hyb_gga_xc_wb97x_d:
    return {{7.77964e-01, 6.61160e-01, 5.74541e-01, -5.25671e+00, 1.16386e+01},
            {1.00000e+00, -6.90539e+00, 3.13343e+01, -5.10533e+01, 2.64423e+01},
            {1.00000e+00, 1.79413e+00, -1.20477e+01, 1.40847e+01, -8.50809e+00},
            0.2};
  default: // hyb_gga_xc_wb97x_d3
    return {{0.804272, 0.698900, 0.508940, -3.744903, 10.060790},
            {1.000000, -4.868902, 21.295726, -36.020866, 19.177018},
            {1.000000, 2.433266, -15.446008, 17.644390, -8.879494},
            0.25};
  }
}

template <bool POL, class T>
KINT_FN T eps_hyb_gga_xc_wb97(const Vars<T> &V, double thr, const Wb97Params &p) {
  T e(0.0), par(0.0);
  for (int s = 0; s < 2; ++s) {
    const T px =
        stoll_par<true>(V, s, thr, [&](const T &r) { return lda_x_erf_ferro(r, p.omega); });
    const T pc = stoll_par<true>(V, s, thr, [](const T &r) { return pw_ferro<false>(r); });
    e += px * b97_g(0.004, p.cx, V.xs2[s]) + pc * b97_g(0.2, p.css, V.xs2[s]);
    par += pc;
  }
  const T perp = eps_pw<POL, false>(V, sqrt(V.rs)) - par;
  return e + perp * b97_g(0.006, p.cab, (V.xs2[0] + V.xs2[1]) / 2.0);
}

template <bool POL, class T> KINT_FN T eps_hyb_gga_xc_b97(const Vars<T> &V, double thr) {
  constexpr double cx[3] = {0.8094, 0.5073, 0.7481};
  constexpr double css[3] = {0.1737, 2.3487, -2.4868};
  constexpr double cab[3] = {0.9454, 0.7471, -4.5961};
  T e(0.0), par(0.0);
  for (int s = 0; s < 2; ++s) {
    const T px = stoll_par<true>(V, s, thr, [](const T &r) { return lda_x_ferro(r); });
    const T pc = stoll_par<true>(V, s, thr, [](const T &r) { return pw_ferro<false>(r); });
    e += px * b97_g(0.004, cx, V.xs2[s]) + pc * b97_g(0.2, css, V.xs2[s]);
    par += pc;
  }
  const T perp = eps_pw<POL, false>(V, sqrt(V.rs)) - par;
  return e + perp * b97_g(0.006, cab, (V.xs2[0] + V.xs2[1]) / 2.0);
}

// ------------------------------------------------------------------ inputs

// Variables from libxc's clipped inputs. Unpolarized: rho, sigma and tau of
// the total density, directions (rho, sigma, tau). Polarized: rho_a, rho_b,
// sigma_aa, sigma_ab, sigma_bb, tau_a, tau_b, directions in that order. LDA
// reads rho only, GGA rho and sigma. MGGA clips tau to tau_threshold and
// sigma_ss to 8 rho_s tau_s (libxc's Fermi hole curvature condition).
template <bool POL, Family FAM, class T>
KINT_FN Vars<T> make_vars(const double *rho, const double *sigma, const double *tau, double thr) {
  constexpr bool GGA = FAM != Family::LDA, MGGA = FAM == Family::MGGA;
  const double sthr = Kokkos::pow(thr, 4.0 / 3.0), sthr2 = sthr * sthr;
  Vars<T> V;
  if constexpr (!POL) {
    T r(Kokkos::fmax(thr, rho[0]));
    seed(r, 0);
    V.n = r;
    V.rho[0] = r;
    V.n13 = cbrt(r);
    V.rs = rs_factor / V.n13;
    V.z = T(0.0);
    V.opz[0] = V.opz[1] = V.fs[0] = V.fs[1] = T(1.0);
    V.ns[0] = V.ns[1] = r.v / 2.0;
    if constexpr (GGA) {
      double sv = Kokkos::fmax(sthr2, sigma[0]);
      if constexpr (MGGA) {
        T t(Kokkos::fmax(tau_threshold, tau[0]));
        seed(t, 2);
        sv = Kokkos::fmin(sv, 8.0 * r.v * t.v);
        // tau_s / n_s^(5/3) = 2^(2/3) tau / n^(5/3)
        V.ts[0] = V.ts[1] = t * (cbrt2 * cbrt2) / (V.n13 * V.n13 * V.n);
        V.tau[0] = t;
      }
      T s(sv);
      seed(s, 1);
      V.sigma[0] = s;
      const T n83 = V.n13 * V.n13 * V.n * V.n;
      V.xt2 = s / n83;
      V.xs2[0] = V.xs2[1] = V.xt2 * (cbrt2 * cbrt2);
    }
  } else {
    T ra(Kokkos::fmax(thr, rho[0])), rb(Kokkos::fmax(thr, rho[1]));
    seed(ra, 0);
    seed(rb, 1);
    V.rho[0] = ra;
    V.rho[1] = rb;
    V.n = ra + rb;
    V.n13 = cbrt(V.n);
    V.rs = rs_factor / V.n13;
    const T inv_n = 1.0 / V.n;
    V.z = (ra - rb) * inv_n;
    V.opz[0] = 1.0 + V.z;
    V.opz[1] = 1.0 - V.z;
    V.fs[0] = 2.0 * ra * inv_n;
    V.fs[1] = 2.0 * rb * inv_n;
    V.ns[0] = ra.v;
    V.ns[1] = rb.v;
    if constexpr (GGA) {
      double sa = Kokkos::fmax(sthr2, sigma[0]), sb = Kokkos::fmax(sthr2, sigma[2]);
      const T a13 = cbrt(ra), b13 = cbrt(rb);
      if constexpr (MGGA) {
        T ta(Kokkos::fmax(tau_threshold, tau[0])), tb(Kokkos::fmax(tau_threshold, tau[1]));
        seed(ta, 5);
        seed(tb, 6);
        sa = Kokkos::fmin(sa, 8.0 * ra.v * ta.v);
        sb = Kokkos::fmin(sb, 8.0 * rb.v * tb.v);
        V.ts[0] = ta / (a13 * a13 * ra);
        V.ts[1] = tb / (b13 * b13 * rb);
        V.tau[0] = ta;
        V.tau[1] = tb;
      }
      T saa(sa), sbb(sb);
      const double save = 0.5 * (saa.v + sbb.v);
      T sab(Kokkos::fmin(save, Kokkos::fmax(-save, sigma[1])));
      seed(saa, 2);
      seed(sab, 3);
      seed(sbb, 4);
      V.sigma[0] = saa;
      V.sigma[1] = sab;
      V.sigma[2] = sbb;
      const T n83 = V.n13 * V.n13 * V.n * V.n;
      V.xt2 = (saa + 2.0 * sab + sbb) / n83;
      V.xs2[0] = saa / (a13 * a13 * ra * ra);
      V.xs2[1] = sbb / (b13 * b13 * rb * rb);
    }
  }
  return V;
}

} // namespace kint::detail::xc

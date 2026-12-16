// ECP integrals. The local (type 1) term is analytic: a three-centre
// overlap (r^0), Boys functions (r^-1) or G_m(T) = int_0^1 (1-v^2)^m
// exp(-T(1-v^2)) dv (r^-2), through Hermite expansions. The semilocal (type 2)
// term is half-numerical (Flores-Moreno et al., J. Comput. Chem. 27, 1009
// (2006)): angular parts exact from tables built on the host, radial
// integrals
//   int r^(N+n) exp(-zeta r^2 - a(r-|A|)^2 - b(r-|B|)^2) i~_la(2a|A|r) i~_lb(2b|B|r) dr
// by fixed-order Gauss-Legendre on a window around the integrand's peak,
// per primitive triple. One team per shell pair; angular momenta are run-time
// values throughout.
#pragma once
#include "core/hermite_coulomb.h"
#include "ecp/ecp_data.h"
#include "integrals/kernels_potential.h"

namespace kint::detail {

// e^{-z} i_l(z) for l = 0..lmax (i_l the modified spherical Bessel function),
// out[l * stride].
KINT_FN void scaled_bessel_i(const BesselTab &tab, int lmax, double z, double *out, int stride) {
  if (z <= 0.0) {
    out[0] = 1.0;
    for (int l = 1; l <= lmax; ++l)
      out[l * stride] = 0.0;
    return;
  }
  // Upward recurrence from the closed forms is stable for z well above
  // lmax^2/2.
  const double up = 0.5 * lmax * lmax > 2.0 ? 0.5 * lmax * lmax : 2.0;
  if (z > up) {
    const double iz = 1.0 / z;
    const double e = Kokkos::exp(-2.0 * z);
    out[0] = -Kokkos::expm1(-2.0 * z) * 0.5 * iz;
    if (lmax >= 1)
      out[stride] = (1.0 + e) * 0.5 * iz - out[0] * iz;
    for (int l = 1; l < lmax; ++l)
      out[(l + 1) * stride] = out[(l - 1) * stride] - (2 * l + 1) * iz * out[l * stride];
    return;
  }
  // e^{-z} z^l sum_k (z^2/2)^k / (k! (2l+2k+1)!!), every order at once; all
  // terms positive, and l = 0 converges slowest.
  for (int l = 0; l <= lmax; ++l)
    out[l * stride] = tab.inv_df[l];
  const double h = 0.5 * z * z;
  double u = 1.0;
  for (int k = 1; k <= bessel_terms; ++k) {
    u *= h * tab.inv_k[k];
    if (u * tab.inv_df[k] <= 1e-17 * out[0])
      break;
    for (int l = 0; l <= lmax; ++l)
      out[l * stride] += u * tab.inv_df[l + k];
  }
  double zl = Kokkos::exp(-z);
  for (int l = 0; l <= lmax; ++l, zl *= z)
    out[l * stride] *= zl;
}

// G_m(T) = int_0^1 (1-v^2)^m exp(-T(1-v^2)) dv
KINT_FN double gfunc(int m, double T) {
  if (T <= (3.0 * m + 30.0 > 60.0 ? 3.0 * m + 30.0 : 60.0)) {
    // e^{-T} sum_k T^k/k! B(k+1/2, m+1)/2
    double beta = 2.0; // B(1/2, m+1)
    for (int i = 1; i <= m; ++i)
      beta *= i / (i + 0.5);
    double t = Kokkos::exp(-T) * beta * 0.5, s = t;
    for (int k = 0; k < 100000; ++k) {
      t *= T / (k + 1) * (k + 0.5) / (k + m + 1.5);
      const double next = s + t;
      if (next == s && k > T)
        break;
      s = next;
    }
    return s;
  }
  // (1/2) sum_k (2k-1)!!/(2k)!! (m+k)! / T^(m+k+1), asymptotic
  double term = 0.5 / T;
  for (int i = 1; i <= m; ++i)
    term *= i / T;
  double s = 0.0, prev = 1e300;
  for (int k = 0; k < 1000; ++k) {
    if (term > prev || s + term == s)
      break;
    s += term;
    prev = term;
    term *= (2.0 * k + 1.0) / (2.0 * k + 2.0) * (m + k + 1) / T;
  }
  return s;
}

// Hermite R_tuv (t+u+v <= L) for the local term of r-power n (0: G, 1: Boys)
// about the ECP centre at the origin, P the product centre.
template <int L>
KINT_FN void local_r(const double *boys_tab, int n, double p, const double *P, double *R) {
  double Fs[L + 1];
  const double T = p * (P[0] * P[0] + P[1] * P[1] + P[2] * P[2]);
  if (n == 1)
    boys<L, double>(boys_tab, T, Fs);
  else
    for (int m = 0; m <= L; ++m)
      Fs[m] = gfunc(m, T);
  double f = 1.0;
  for (int m = 0; m <= L; ++m, f *= -2.0 * p)
    Fs[m] *= f;
  generated::RInts<L, double>::compute(Fs, P[0], P[1], P[2], R);
}

// Semilocal channel l of the (pair, centre) items [i0, i0 + ni), all of
// class (LA, LB): one thread per (l, item), Cartesian block into buf.
template <int LA, int LB> struct EcpSemilocalKernel {
  static constexpr int NCA = ncart(LA), NCB = ncart(LB);
  static constexpr int SA = LA + max_sl, SB = LB + max_sl; // max La, Lb
  static constexpr int Nmax = LA + LB;
  EcpData d;
  int i0, ni;

  KINT_FN void operator()(const int u) const {
    const int l = u / ni, it = i0 + u % ni;
    double *blk = &d.buf((int64_t(l) * ni + u % ni) * NCA * NCB);
    for (int k = 0; k < NCA * NCB; ++k)
      blk[k] = 0.0;
    const int c = d.item_centre(it), ip = d.item_pair(it);
    if (l + 1 >= d.nchan(c))
      return;
    const int k0 = d.chan_off(c * d.nslot + l + 1), k1 = d.chan_off(c * d.nslot + l + 2);
    if (k0 == k1)
      return;
    const int sa = d.pairs(ip, 0), sb = d.pairs(ip, 1);
    const auto &bs = d.bs;
    const int pa0 = bs.first_prim(sa), pa1 = pa0 + bs.nprim(sa);
    const int pb0 = bs.first_prim(sb), pb1 = pb0 + bs.nprim(sb);
    const int La = LA + l, Lb = LB + l;
    double ra2 = 0.0, rb2 = 0.0;
    for (int x = 0; x < 3; ++x) {
      const double a = bs.center(sa, x) - d.origin(c, x), b = bs.center(sb, x) - d.origin(c, x);
      ra2 += a * a;
      rb2 += b * b;
    }
    const double ra = Kokkos::sqrt(ra2), rb = Kokkos::sqrt(rb2);
    double rad[(Nmax + 1) * (SA + 1) * (SB + 1)];
    for (int N = 0; N <= Nmax; ++N)
      for (int x = 0; x <= La; ++x)
        for (int y = 0; y <= Lb; ++y)
          rad[(N * (SA + 1) + x) * (SB + 1) + y] = 0.0;
    bool any = false;
    for (int pa = pa0; pa < pa1; ++pa)
      for (int pb = pb0; pb < pb1; ++pb) {
        const double al = bs.exponent(pa), be = bs.exponent(pb);
        const double cab = bs.coefficient(pa) * bs.coefficient(pb);
        const double ka = 2.0 * al * ra, kb = 2.0 * be * rb;
        for (int k = k0; k < k1; ++k) {
          const double zeta = d.term_zeta(k), dk = d.term_coeff(k);
          const int n = d.term_n(k);
          const double p = al + be + zeta;
          const double r0 = (al * ra + be * rb) / p;
          const double Eexp =
              -(al * (ra - r0) * (ra - r0) + be * (rb - r0) * (rb - r0) + zeta * r0 * r0);
          auto peak = [&](double M) {
            const double disc = r0 * r0 + 2.0 * M / p;
            return disc <= 0.0 ? 0.0 : 0.5 * (r0 + Kokkos::sqrt(disc));
          };
          const double delta = Kokkos::sqrt(window_drop / p);
          const double hi = peak(Nmax + n + La + Lb) + delta;
          const double lo0 = peak(n - 2) - delta, lo = lo0 > 0.0 ? lo0 : 0.0;
          const double bound = Kokkos::log(Kokkos::abs(cab * dk) + 1e-300) + Eexp +
                               LA * Kokkos::log(ra + hi) + LB * Kokkos::log(rb + hi) +
                               n * Kokkos::log(hi > 1.0 ? hi : 1.0) + Kokkos::log(hi - lo) +
                               Kokkos::log(four_pi_sq * (2 * l + 1)) + 3.0;
          if (bound < screen_log)
            continue;
          any = true;
          const double half = 0.5 * (hi - lo), mid = 0.5 * (hi + lo);
          for (int q = 0; q < nradial; ++q) {
            const double r = mid + half * d.leg_x(q), dr = r - r0;
            double g = cab * half * d.leg_w(q) * dk * Kokkos::exp(-p * dr * dr + Eexp);
            for (int e = 0; e < n; ++e)
              g *= r;
            double A[SA + 1], B[SB + 1];
            scaled_bessel_i(d.bessel, La, ka * r, A, 1);
            scaled_bessel_i(d.bessel, Lb, kb * r, B, 1);
            for (int y = 0; y <= Lb; ++y)
              B[y] *= g;
            double rn = 1.0;
            for (int N = 0; N <= Nmax; ++N, rn *= r)
              for (int x = 0; x <= La; ++x) {
                const double ax = rn * A[x];
                for (int y = 0; y <= Lb; ++y)
                  rad[(N * (SA + 1) + x) * (SB + 1) + y] += ax * B[y];
              }
          }
        }
      }
    if (!any)
      return;
    // blk(ia, ib) = 16 pi^2 sum_{m, na, x} Ga(ia; m, na, x)
    //               sum_{nb, y} rad(na + nb, x, y) Gb(ib; m, nb, y)
    const int64_t oa = d.ang_off((int64_t(c) * d.nshell + sa) * d.nsl + l);
    const int64_t ob = d.ang_off((int64_t(c) * d.nshell + sb) * d.nsl + l);
    const int nLa = La + 1, nLb = Lb + 1;
    const int colA = (2 * l + 1) * (LA + 1) * nLa, colB = (2 * l + 1) * (LB + 1) * nLb;
    for (int ib = 0; ib < NCB; ++ib) {
      const double *Gb = &d.ang(ob + int64_t(ib) * colB);
      for (int m = 0; m < 2 * l + 1; ++m) {
        double T[(LA + 1) * (SA + 1)];
        for (int na = 0; na <= LA; ++na)
          for (int x = 0; x < nLa; ++x) {
            double t = 0.0;
            for (int nb = 0; nb <= LB; ++nb)
              for (int y = 0; y < nLb; ++y)
                t += rad[((na + nb) * (SA + 1) + x) * (SB + 1) + y] *
                     Gb[(m * (LB + 1) + nb) * nLb + y];
            T[na * (SA + 1) + x] = t;
          }
        for (int ia = 0; ia < NCA; ++ia) {
          const double *Ga = &d.ang(oa + int64_t(ia) * colA + m * (LA + 1) * nLa);
          double s = 0.0;
          for (int na = 0; na <= LA; ++na)
            for (int x = 0; x < nLa; ++x)
              s += Ga[na * nLa + x] * T[na * (SA + 1) + x];
          blk[ia * NCB + ib] += four_pi_sq * s;
        }
      }
    }
  }
};

// Local channel of the pairs [p0, p0 + np) of class (LA, LB), plus their
// semilocal blocks; one thread per pair, written to both triangles.
template <int LA, int LB> struct EcpLocalKernel {
  static constexpr int NCA = ncart(LA), NCB = ncart(LB);
  EcpData d;
  const double *boys_table;
  Matrix out;
  bool pure, semilocal;
  int p0, i0, ni; // pairs from p0; their items [i0, i0 + ni) in buf

  KINT_FN void operator()(const int u) const {
    const int ip = p0 + u;
    const int sa = d.pairs(ip, 0), sb = d.pairs(ip, 1);
    const auto &bs = d.bs;
    double acc[NCA * NCB] = {};
    if (semilocal)
      for (int l = 0; l < d.nsl; ++l)
        for (int it = d.item_off(ip); it < d.item_off(ip + 1); ++it) {
          const double *blk = &d.buf((int64_t(l) * ni + it - i0) * NCA * NCB);
          for (int k = 0; k < NCA * NCB; ++k)
            acc[k] += blk[k];
        }
    const int pa0 = bs.first_prim(sa), pa1 = pa0 + bs.nprim(sa);
    const int pb0 = bs.first_prim(sb), pb1 = pb0 + bs.nprim(sb);
    for (int it = d.item_off(ip); it < d.item_off(ip + 1); ++it) {
      const int c = d.item_centre(it);
      const int k0 = d.chan_off(c * d.nslot), k1 = d.chan_off(c * d.nslot + 1);
      if (k0 == k1)
        continue;
      double a[3], b[3];
      for (int x = 0; x < 3; ++x) {
        a[x] = bs.center(sa, x) - d.origin(c, x);
        b[x] = bs.center(sb, x) - d.origin(c, x);
      }
      const double a2 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
      const double b2 = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
      const double ab2 = (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
                         (a[2] - b[2]) * (a[2] - b[2]);
      const double ra = Kokkos::sqrt(a2), rb = Kokkos::sqrt(b2);
      for (int pa = pa0; pa < pa1; ++pa)
        for (int pb = pb0; pb < pb1; ++pb) {
          const double al = bs.exponent(pa), be = bs.exponent(pb);
          const double cab = bs.coefficient(pa) * bs.coefficient(pb);
          for (int k = k0; k < k1; ++k) {
            const double zeta = d.term_zeta(k);
            const int n = d.term_n(k);
            const double p = al + be + zeta, ip_ = 1.0 / p;
            const double kexp = (al * be * ab2 + al * zeta * a2 + be * zeta * b2) * ip_;
            const double base = cab * d.term_coeff(k);
            const double bound = Kokkos::log(Kokkos::abs(base) + 1e-300) - kexp +
                                 LA * Kokkos::log(1.0 + ra) + LB * Kokkos::log(1.0 + rb) +
                                 1.5 * Kokkos::log(pi * ip_ + 1.0) + 3.0;
            if (bound < screen_log)
              continue;
            double P[3];
            for (int x = 0; x < 3; ++x)
              P[x] = (al * a[x] + be * b[x]) * ip_;
            HermiteE1D<LA, LB, double> E[3];
            for (int x = 0; x < 3; ++x)
              E[x].compute(0.5 * ip_, P[x] - a[x], P[x] - b[x]);
            const double K = base * Kokkos::exp(-kexp);
            if (n == 2) {
              const double pref = K * ip_ * Kokkos::sqrt(pi * pi * pi * ip_);
              static_for<NCA>([&](auto ia) {
                constexpr auto i = cart_powers(LA, ia());
                static_for<NCB>([&](auto ib) {
                  constexpr auto j = cart_powers(LB, ib());
                  acc[ia() * NCB + ib()] +=
                      pref * E[0](i.x, j.x, 0) * E[1](i.y, j.y, 0) * E[2](i.z, j.z, 0);
                });
              });
            } else {
              double R[nherm(LA + LB)];
              local_r<LA + LB>(boys_table, n, p, P, R);
              const double pref =
                  n == 1 ? K * 2.0 * pi * ip_ : K * 2.0 * pi * Kokkos::sqrt(pi * ip_);
              static_for<NCA>([&](auto ia) {
                constexpr auto i = cart_powers(LA, ia());
                static_for<NCB>([&](auto ib) {
                  constexpr auto j = cart_powers(LB, ib());
                  double s = 0.0;
                  for (int t = 0; t <= i.x + j.x; ++t)
                    for (int uu = 0; uu <= i.y + j.y; ++uu) {
                      const double exy = E[0](i.x, j.x, t) * E[1](i.y, j.y, uu);
                      for (int v = 0; v <= i.z + j.z; ++v)
                        s += exy * E[2](i.z, j.z, v) * R[hermite_index(t, uu, v)];
                    }
                  acc[ia() * NCB + ib()] += pref * s;
                });
              });
            }
          }
        }
    }
    const int fa = bs.first_bf(sa), fb = bs.first_bf(sb);
    transform_pair<LA, LB>(pure, acc, [&](int i, int j, double v) {
      out(fa + i, fb + j) = v;
      out(fb + j, fa + i) = v;
    });
  }
};

} // namespace kint::detail

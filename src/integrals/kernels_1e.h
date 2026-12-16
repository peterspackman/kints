#pragma once
#include "integrals/kernels_potential.h"

namespace kint::detail {

enum class OneE { Overlap, Kinetic, Nuclear };

// One thread per shell pair (sa, sb) of class (LA, LB), LA >= LB. Writes both
// triangles of the symmetric result. Nuclear attraction uses the potential
// integrals of algorithm A.
template <int LA, int LB, OneE OP, PotAlgo A = PotAlgo::MD> struct OneElectronKernel {
  static constexpr int NCA = ncart(LA), NCB = ncart(LB);
  static constexpr int LBE = OP == OneE::Kinetic ? LB + 2 : LB;

  Basis::Device bs;
  Kokkos::View<const int *[2], MemSpace> pairs;
  Kokkos::View<const double *[4], MemSpace> charges; // q, x, y, z
  const double *boys_table;
  const double *rys_table;
  Matrix out;
  bool pure;

  KINT_FN void operator()(const int ip) const {
    const int sa = pairs(ip, 0), sb = pairs(ip, 1);
    const double Ac[3] = {bs.center(sa, 0), bs.center(sa, 1), bs.center(sa, 2)};
    const double Bc[3] = {bs.center(sb, 0), bs.center(sb, 1), bs.center(sb, 2)};
    const double AB2 = (Ac[0] - Bc[0]) * (Ac[0] - Bc[0]) + (Ac[1] - Bc[1]) * (Ac[1] - Bc[1]) +
                       (Ac[2] - Bc[2]) * (Ac[2] - Bc[2]);
    double acc[NCA * NCB] = {};

    const int pa0 = bs.first_prim(sa), pb0 = bs.first_prim(sb);
    for (int pa = pa0; pa < pa0 + bs.nprim(sa); ++pa)
      for (int pb = pb0; pb < pb0 + bs.nprim(sb); ++pb) {
        const double a = bs.exponent(pa), b = bs.exponent(pb);
        const double p = a + b, ip_ = 1.0 / p;
        const double K = bs.coefficient(pa) * bs.coefficient(pb) * Kokkos::exp(-a * b * ip_ * AB2);
        double P[3];
        for (int d = 0; d < 3; ++d)
          P[d] = (a * Ac[d] + b * Bc[d]) * ip_;
        if constexpr (OP == OneE::Overlap || OP == OneE::Kinetic) {
          HermiteE1D<LA, LBE, double> E[3];
          for (int d = 0; d < 3; ++d)
            E[d].compute(0.5 * ip_, P[d] - Ac[d], P[d] - Bc[d]);
          const double s = K * ip_ * Kokkos::sqrt(pi * pi * pi * ip_);
#pragma unroll
          for (int ia = 0; ia < NCA; ++ia) {
            const auto i = cart_powers(LA, ia);
#pragma unroll
            for (int ib = 0; ib < NCB; ++ib) {
              const auto j = cart_powers(LB, ib);
              const int ii[3] = {i.x, i.y, i.z}, jj[3] = {j.x, j.y, j.z};
              if constexpr (OP == OneE::Overlap) {
                acc[ia * NCB + ib] +=
                    s * E[0](ii[0], jj[0], 0) * E[1](ii[1], jj[1], 0) * E[2](ii[2], jj[2], 0);
              } else {
                double S[3], Tk[3];
                for (int d = 0; d < 3; ++d) {
                  const int jd = jj[d];
                  S[d] = E[d](ii[d], jd, 0);
                  double t = -2.0 * b * (2 * jd + 1) * S[d] + 4.0 * b * b * E[d](ii[d], jd + 2, 0);
                  if (jd >= 2)
                    t += jd * (jd - 1) * E[d](ii[d], jd - 2, 0);
                  Tk[d] = -0.5 * t;
                }
                acc[ia * NCB + ib] +=
                    s * (Tk[0] * S[1] * S[2] + S[0] * Tk[1] * S[2] + S[0] * S[1] * Tk[2]);
              }
            }
          }
        } else {
          PrimPair<double> q;
          q.p = p;
          q.a = p;
          q.s = 1.0;
          q.h = 0.5 * ip_;
          for (int d = 0; d < 3; ++d) {
            q.PA[d] = P[d] - Ac[d];
            q.PB[d] = P[d] - Bc[d];
          }
          for (int c = 0; c < int(charges.extent(0)); ++c) {
            q.pref = -charges(c, 0) * 2.0 * pi * ip_ * K;
            const double PC[3] = {P[0] - charges(c, 1), P[1] - charges(c, 2), P[2] - charges(c, 3)};
            potential_block<A, LA, LB, double>(boys_table, rys_table, q, PC, acc);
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

namespace kint::detail {

// Cartesian multipole integrals <a| (x-Ox)^i (y-Oy)^j (z-Oz)^k |b> for every
// i+j+k <= order, component c in out(:, :, c) ordered by degree and then
// Cartesian order. One thread per (shell pair of class (LA, LB), component).
template <int LA, int LB> struct MultipoleKernel {
  static constexpr int NCA = ncart(LA), NCB = ncart(LB);
  static constexpr int max_order = 4;

  Basis::Device bs;
  Kokkos::View<const int *[2], MemSpace> pairs;
  Tensor3 out;
  double O[3];
  int ncomp;
  bool pure;

  KINT_FN void operator()(const int64_t item) const {
    const int ip = int(item / ncomp), comp = int(item % ncomp);
    int deg = 0;
    while (nherm(deg) <= comp)
      ++deg;
    const auto e = cart_powers(deg, comp - (deg == 0 ? 0 : nherm(deg - 1)));
    const int ex[3] = {e.x, e.y, e.z};
    const int sa = pairs(ip, 0), sb = pairs(ip, 1);
    const double Ac[3] = {bs.center(sa, 0), bs.center(sa, 1), bs.center(sa, 2)};
    const double Bc[3] = {bs.center(sb, 0), bs.center(sb, 1), bs.center(sb, 2)};
    const double AB2 = (Ac[0] - Bc[0]) * (Ac[0] - Bc[0]) + (Ac[1] - Bc[1]) * (Ac[1] - Bc[1]) +
                       (Ac[2] - Bc[2]) * (Ac[2] - Bc[2]);
    double acc[NCA * NCB] = {};
    const int pa0 = bs.first_prim(sa), pb0 = bs.first_prim(sb);
    for (int pa = pa0; pa < pa0 + bs.nprim(sa); ++pa)
      for (int pb = pb0; pb < pb0 + bs.nprim(sb); ++pb) {
        const double a = bs.exponent(pa), b = bs.exponent(pb);
        const double p = a + b, ip_ = 1.0 / p;
        const double K = bs.coefficient(pa) * bs.coefficient(pb) * Kokkos::exp(-a * b * ip_ * AB2);
        HermiteE1D<LA, LB, double> E[3];
        // M[d][t] = int Lambda_t (x - O)^e dx / sqrt(pi/p), t <= e:
        // M^{e+1}_t = t M^e_{t-1} + X_PO M^e_t + M^e_{t+1} / (2p)
        double M[3][max_order + 1];
        for (int d = 0; d < 3; ++d) {
          const double P = (a * Ac[d] + b * Bc[d]) * ip_;
          E[d].compute(0.5 * ip_, P - Ac[d], P - Bc[d]);
          for (int t = 0; t <= max_order; ++t)
            M[d][t] = t == 0 ? 1.0 : 0.0;
          for (int k = 0; k < ex[d]; ++k) {
            double nxt[max_order + 1];
            for (int t = 0; t <= k + 1; ++t)
              nxt[t] = (t > 0 ? t * M[d][t - 1] : 0.0) + (P - O[d]) * M[d][t] +
                       (t + 1 <= k ? 0.5 * ip_ * M[d][t + 1] : 0.0);
            for (int t = 0; t <= k + 1; ++t)
              M[d][t] = nxt[t];
          }
        }
        const double s = K * ip_ * Kokkos::sqrt(pi * pi * pi * ip_);
        static_for<NCA>([&](auto ia) {
          constexpr auto i = cart_powers(LA, ia());
          static_for<NCB>([&](auto ib) {
            constexpr auto j = cart_powers(LB, ib());
            constexpr int ii[3] = {i.x, i.y, i.z}, jj[3] = {j.x, j.y, j.z};
            double v = s;
            for (int d = 0; d < 3; ++d) {
              double w = 0.0;
              const int tmax = ii[d] + jj[d] < ex[d] ? ii[d] + jj[d] : ex[d];
              for (int t = 0; t <= tmax; ++t)
                w += E[d](ii[d], jj[d], t) * M[d][t];
              v *= w;
            }
            acc[ia() * NCB + ib()] += v;
          });
        });
      }
    const int fa = bs.first_bf(sa), fb = bs.first_bf(sb);
    transform_pair<LA, LB>(pure, acc, [&](int i, int j, double v) {
      out(fa + i, fb + j, comp) = v;
      out(fb + j, fa + i, comp) = v;
    });
  }
};

} // namespace kint::detail

namespace kint::detail {

// Every multipole component of a shell pair at once: per primitive pair the
// 1D moments S_d(i, j, e) = int (x-A)^i (x-B)^j (x-O)^e exp(-p x_P^2) dx for
// e <= order, each component then a product of three. One thread per pair.
template <int LA, int LB> struct MultipolePairKernel {
  static constexpr int NCA = ncart(LA), NCB = ncart(LB);
  static constexpr int MO = 4; // highest order

  Basis::Device bs;
  Kokkos::View<const int *[2], MemSpace> pairs;
  Tensor3 out;
  double O[3];
  int order;
  bool pure;

  KINT_FN void operator()(const int ip) const {
    const int ncomp = nherm(order);
    const int sa = pairs(ip, 0), sb = pairs(ip, 1);
    const double Ac[3] = {bs.center(sa, 0), bs.center(sa, 1), bs.center(sa, 2)};
    const double Bc[3] = {bs.center(sb, 0), bs.center(sb, 1), bs.center(sb, 2)};
    const double AB2 = (Ac[0] - Bc[0]) * (Ac[0] - Bc[0]) + (Ac[1] - Bc[1]) * (Ac[1] - Bc[1]) +
                       (Ac[2] - Bc[2]) * (Ac[2] - Bc[2]);
    double acc[nherm(MO)][NCA * NCB];
    for (int c = 0; c < ncomp; ++c)
      for (int k = 0; k < NCA * NCB; ++k)
        acc[c][k] = 0.0;
    const int pa0 = bs.first_prim(sa), pb0 = bs.first_prim(sb);
    for (int pa = pa0; pa < pa0 + bs.nprim(sa); ++pa)
      for (int pb = pb0; pb < pb0 + bs.nprim(sb); ++pb) {
        const double a = bs.exponent(pa), b = bs.exponent(pb);
        const double p = a + b, ip_ = 1.0 / p;
        const double s0 = bs.coefficient(pa) * bs.coefficient(pb) *
                          Kokkos::exp(-a * b * ip_ * AB2) * ip_ * Kokkos::sqrt(pi * pi * pi * ip_);
        // S[d][i][j][e]
        double S[3][LA + 1][LB + 1][MO + 1];
        for (int d = 0; d < 3; ++d) {
          const double P = (a * Ac[d] + b * Bc[d]) * ip_;
          HermiteE1D<LA, LB, double> E;
          E.compute(0.5 * ip_, P - Ac[d], P - Bc[d]);
          // M[e][t] = int Lambda_t (x - O)^e / sqrt(pi/p)
          double M[MO + 1][MO + 1] = {};
          M[0][0] = 1.0;
          for (int e = 0; e < order; ++e)
            for (int t = 0; t <= e + 1; ++t)
              M[e + 1][t] = (t > 0 ? t * M[e][t - 1] : 0.0) + (P - O[d]) * M[e][t] +
                            (t + 1 <= e ? 0.5 * ip_ * M[e][t + 1] : 0.0);
          for (int i = 0; i <= LA; ++i)
            for (int j = 0; j <= LB; ++j)
              for (int e = 0; e <= order; ++e) {
                double w = 0.0;
                const int tmax = i + j < e ? i + j : e;
                for (int t = 0; t <= tmax; ++t)
                  w += E(i, j, t) * M[e][t];
                S[d][i][j][e] = w;
              }
        }
        for (int ia = 0; ia < NCA; ++ia) {
          const auto i = cart_powers(LA, ia);
          for (int ib = 0; ib < NCB; ++ib) {
            const auto j = cart_powers(LB, ib);
            const double *Sx = S[0][i.x][j.x], *Sy = S[1][i.y][j.y], *Sz = S[2][i.z][j.z];
            int c = 0;
            for (int deg = 0; deg <= order; ++deg)
              for (int ex = deg; ex >= 0; --ex)
                for (int ey = deg - ex; ey >= 0; --ey, ++c)
                  acc[c][ia * NCB + ib] += s0 * Sx[ex] * Sy[ey] * Sz[deg - ex - ey];
          }
        }
      }
    const int fa = bs.first_bf(sa), fb = bs.first_bf(sb);
    for (int c = 0; c < ncomp; ++c)
      transform_pair<LA, LB>(pure, acc[c], [&](int i, int j, double v) {
        out(fa + i, fb + j, c) = v;
        out(fb + j, fa + i, c) = v;
      });
  }
};

} // namespace kint::detail

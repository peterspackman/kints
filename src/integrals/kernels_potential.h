#pragma once
// Potential integrals of a primitive shell pair at a point C,
//   (a| 1/|r - C| |b) = pref * V_ab,  pref = 2 pi / p * c_a c_b exp(-mu AB^2),
// or of the long-range operator erf(omega |r - C|) / |r - C| (attenuate), by
// three algorithms. Callers pick one per (la, lb) class with
// potential_algo; only that one is compiled unless KINT_ALGORITHM_SWEEP is
// defined, which compiles all of them for benchmarking and testing.
#include "core/hermite_coulomb.h"
#include "core/kernels_common.h"
#include "integrals/potential_algo.h"
#include <kint/core/rys.h>
#include <utility>

namespace kint::detail {

// One primitive pair: exponent sum p, prefactor, 1/(2p), P - A, P - B, and
// the operator's Boys exponent a and scale s (Coulomb: a = p, s = 1).
template <typename T> struct PrimPair {
  T p, pref, h;
  T PA[3], PB[3];
  T a, s;
};

// The operator of q: erf(omega r) / r for omega2 = omega^2 > 0, else 1/r.
// The long-range integrals are the Coulomb ones with the Boys functions
// F_m(p R^2) replaced by s^(m + 1/2) F_m(s p R^2), s = omega^2 / (omega^2 + p):
// the Boys argument's exponent a = s p, sqrt(s) in pref, and s^m (the Rys
// roots u scaled by s, or the Hermite R_tuv taken at exponent a).
template <typename T> KINT_FN void attenuate(PrimPair<T> &q, T omega2) {
  if (omega2 > T(0)) {
    q.s = omega2 / (omega2 + q.p);
    q.a = q.s * q.p;
    q.pref *= Kokkos::sqrt(q.s);
  } else {
    q.s = T(1);
    q.a = q.p;
  }
}

// acc[ia * NCB + ib] += pref V_ab over Cartesian components, from Hermite
// expansion coefficients and the Hermite Coulomb integrals R_tuv(P - C).
template <int LA, int LB, typename T, typename TT>
KINT_FN void potential_md(const TT *boys_tab, const PrimPair<T> &q, const T *PC, T *acc) {
  constexpr int NCA = ncart(LA), NCB = ncart(LB), L = LA + LB;
  T R[nherm(L)];
  hermite_coulomb<L, T>(boys_tab, q.a, PC[0], PC[1], PC[2], R);
  if constexpr (L == 0) {
    acc[0] += q.pref * R[0];
  } else {
    HermiteE1D<LA, LB, T> E[3];
#pragma unroll
    for (int d = 0; d < 3; ++d)
      E[d].compute(q.h, q.PA[d], q.PB[d]);
#pragma unroll
    for (int ia = 0; ia < NCA; ++ia) {
      const auto i = cart_powers(LA, ia);
#pragma unroll
      for (int ib = 0; ib < NCB; ++ib) {
        const auto j = cart_powers(LB, ib);
        acc[ia * NCB + ib] +=
            q.pref * hermite_contract<LA, LB>(E, i, j, [&](int t) { return R[t]; });
      }
    }
  }
}

// I(a, b) for a <= LA, b <= LB in one direction at one Rys root u:
// I(a+1, b) = CA I(a, b) + a B I(a-1, b) + b B I(a, b-1), likewise for b,
// with CA = PA - u PC, CB = PB - u PC, B = (1 - u) / (2p), I(0, 0) = s.
template <int LA, int LB, typename T>
KINT_FN void rys_1d(T CA, T CB, T B, T s, T (&I)[LA + 1][LB + 1]) {
  I[0][0] = s;
#pragma unroll
  for (int a = 0; a < LA; ++a)
    I[a + 1][0] = CA * I[a][0] + (a > 0 ? T(a) * B * I[a > 0 ? a - 1 : 0][0] : T(0));
#pragma unroll
  for (int b = 0; b < LB; ++b)
#pragma unroll
    for (int a = 0; a <= LA; ++a) {
      T v = CB * I[a][b];
      if (a > 0)
        v += T(a) * B * I[a > 0 ? a - 1 : 0][b];
      if (b > 0)
        v += T(b) * B * I[a][b > 0 ? b - 1 : 0];
      I[a][b + 1] = v;
    }
}

// Rys quadrature: visit(Ix, Iy, Iz) once per root, with
// pref V_ab = sum over roots of Ix[ax][bx] Iy[ay][by] Iz[az][bz].
// NR roots integrate polynomials to degree 2 NR - 1 exactly: a caller that
// reads only entries of total degree below LA + LB may pass fewer.
template <int LA, int LB, typename T, int NR = (LA + LB) / 2 + 1, typename TT, typename Visit>
KINT_FN void potential_rys(const TT *rys, const PrimPair<T> &q, const T *PC, Visit &&visit) {
  T u[NR], w[NR];
  rys_roots<NR, T>(rys, q.a * (PC[0] * PC[0] + PC[1] * PC[1] + PC[2] * PC[2]), u, w);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    u[r] *= q.s;
  auto root = [&](int r) {
    const T B = (T(1) - u[r]) * q.h;
    T Ix[LA + 1][LB + 1], Iy[LA + 1][LB + 1], Iz[LA + 1][LB + 1];
    rys_1d<LA, LB, T>(q.PA[0] - u[r] * PC[0], q.PB[0] - u[r] * PC[0], B, q.pref * w[r], Ix);
    rys_1d<LA, LB, T>(q.PA[1] - u[r] * PC[1], q.PB[1] - u[r] * PC[1], B, T(1), Iy);
    rys_1d<LA, LB, T>(q.PA[2] - u[r] * PC[2], q.PB[2] - u[r] * PC[2], B, T(1), Iz);
    visit(Ix, Iy, Iz);
  };
  // Unrolled only while the caller's contraction, repeated NR times, stays
  // small: past that it costs compile time and registers for nothing.
  if constexpr (NR * ncart(LA) * ncart(LB) <= 160) {
    static_for<NR>([&](auto r) { root(r); });
  } else {
#pragma unroll 1
    for (int r = 0; r < NR; ++r)
      root(r);
  }
}

template <int LA, int LB, typename T, typename TT>
KINT_FN void potential_rys_block(const TT *rys, const PrimPair<T> &q, const T *PC, T *acc) {
  constexpr int NCA = ncart(LA), NCB = ncart(LB);
  potential_rys<LA, LB, T>(rys, q, PC, [&](const auto &Ix, const auto &Iy, const auto &Iz) {
#pragma unroll
    for (int ia = 0; ia < NCA; ++ia) {
      const auto i = cart_powers(LA, ia);
#pragma unroll
      for (int ib = 0; ib < NCB; ++ib) {
        const auto j = cart_powers(LB, ib);
        acc[ia * NCB + ib] += Ix[i.x][j.x] * Iy[i.y][j.y] * Iz[i.z][j.z];
      }
    }
  });
}

// Obara-Saika: the vertical recursion
//   [e + 1_i]^(m) = PA_i [e]^(m) - PC_i [e]^(m+1) + e_i/(2p) ([e - 1_i]^(m) - [e - 1_i]^(m+1))
// from [0]^(m) = pref F_m, for |e| <= LA + LB, then the horizontal
// recursion (a, b + 1_i) = (a + 1_i, b) + AB_i (a, b), AB = A - B.
template <int LA, int LB, typename T, typename TT>
KINT_FN void potential_os(const TT *boys_tab, const PrimPair<T> &q, const T *PC, T *acc) {
  constexpr int L = LA + LB, NE = nherm(L);
  // V[m][hermite_index(e)] for |e| <= L - m
  T V[L + 1][NE];
  {
    T Fm[L + 1];
    boys<L, T>(boys_tab, q.a * (PC[0] * PC[0] + PC[1] * PC[1] + PC[2] * PC[2]), Fm);
    T sm = q.pref;
    static_for<L + 1>([&](auto m) {
      V[m][0] = sm * Fm[m];
      sm *= q.s;
    });
  }
  static_for<L>([&](auto lm1) {
    constexpr int l = lm1 + 1;
    static_for<ncart(l)>([&](auto k) {
      constexpr auto e = cart_powers(l, k);
      constexpr int d = e.x > 0 ? 0 : (e.y > 0 ? 1 : 2);
      constexpr int ex = e.x - (d == 0), ey = e.y - (d == 1), ez = e.z - (d == 2);
      constexpr int ed = d == 0 ? ex : (d == 1 ? ey : ez);
      constexpr int i0 = hermite_index(e.x, e.y, e.z), i1 = hermite_index(ex, ey, ez);
      constexpr int i2 = ed > 0 ? hermite_index(ex - (d == 0), ey - (d == 1), ez - (d == 2)) : 0;
      static_for<L - l + 1>([&](auto m) {
        T v = q.PA[d] * V[m][i1] - PC[d] * V[m + 1][i1];
        if constexpr (ed > 0)
          v += T(ed) * q.h * (V[m][i2] - V[m + 1][i2]);
        V[m][i0] = v;
      });
    });
  });
  constexpr int NCB = ncart(LB);
  if constexpr (LB == 0) {
    static_for<ncart(LA)>([&](auto ia) {
      constexpr auto a = cart_powers(LA, ia);
      acc[ia] += V[0][hermite_index(a.x, a.y, a.z)];
    });
  } else {
    // H[hermite_index(a)][hermite_index(b)] for |a| >= LA, |a| + |b| <= L
    const T AB[3] = {q.PB[0] - q.PA[0], q.PB[1] - q.PA[1], q.PB[2] - q.PA[2]};
    T H[NE][nherm(LB)];
    static_for<NE>([&](auto i) { H[i][0] = V[0][i]; });
    static_for<LB>([&](auto lbm1) {
      constexpr int lb = lbm1 + 1;
      static_for<ncart(lb)>([&](auto kb) {
        constexpr auto b = cart_powers(lb, kb);
        constexpr int d = b.x > 0 ? 0 : (b.y > 0 ? 1 : 2);
        constexpr int jb = hermite_index(b.x, b.y, b.z);
        constexpr int jm = hermite_index(b.x - (d == 0), b.y - (d == 1), b.z - (d == 2));
        static_for<L - lb - LA + 1>([&](auto dla) {
          constexpr int la = LA + dla;
          static_for<ncart(la)>([&](auto ka) {
            constexpr auto a = cart_powers(la, ka);
            constexpr int ia = hermite_index(a.x, a.y, a.z);
            constexpr int ip = hermite_index(a.x + (d == 0), a.y + (d == 1), a.z + (d == 2));
            H[ia][jb] = H[ip][jm] + AB[d] * H[ia][jm];
          });
        });
      });
    });
    static_for<ncart(LA)>([&](auto ia) {
      constexpr auto a = cart_powers(LA, ia);
      static_for<NCB>([&](auto ib) {
        constexpr auto b = cart_powers(LB, ib);
        acc[ia * NCB + ib] += H[hermite_index(a.x, a.y, a.z)][hermite_index(b.x, b.y, b.z)];
      });
    });
  }
}

// pref V_ab added into the Cartesian block acc by algorithm A.
template <PotAlgo A, int LA, int LB, typename T, typename TB, typename TR>
KINT_FN void potential_block(const TB *boys_tab, const TR *rys, const PrimPair<T> &q, const T *PC,
                             T *acc) {
  if constexpr (A == PotAlgo::MD)
    potential_md<LA, LB, T>(boys_tab, q, PC, acc);
  else if constexpr (A == PotAlgo::Rys)
    potential_rys_block<LA, LB, T>(rys, q, PC, acc);
  else
    potential_os<LA, LB, T>(boys_tab, q, PC, acc);
}

// f(std::integral_constant<PotAlgo, a>) for the runtime a, among the
// algorithms compiled for (LA, LB).
template <int LA, int LB, typename F> void dispatch_potential(PotAlgo a, F &&f) {
  auto one = [&](auto A) {
    if constexpr (potential_compiled(decltype(A)::value, LA, LB)) {
      if (a == decltype(A)::value) {
        f(A);
        return true;
      }
    }
    return false;
  };
  if (!(one(std::integral_constant<PotAlgo, PotAlgo::MD>{}) ||
        one(std::integral_constant<PotAlgo, PotAlgo::Rys>{}) ||
        one(std::integral_constant<PotAlgo, PotAlgo::OS>{})))
    f(std::integral_constant<PotAlgo, potential_algo(LA, LB)>{});
}

} // namespace kint::detail

#pragma once
#include <kint/basis.h>
#include <kint/core/boys.h>
#include <kint/core/hermite.h>
#include <kint/core/indexing.h>
#include <kint/core/spherical.h>
#include <utility>

namespace kint::detail {

// f(Int<i>{}) for i = 0 .. N-1, each i a constant expression.
template <int N, typename F> KINT_FN void static_for(F &&f) {
  if constexpr (N > 0)
    [&]<int... I>(std::integer_sequence<int, I...>) {
      (f(std::integral_constant<int, I>{}), ...);
    }(std::make_integer_sequence<int, N>{});
}

inline constexpr double pi = 3.141592653589793238462643383279502884;

// Single-centre shell (exponent g, angular momentum L) expanded in Hermite
// Gaussians and contracted against r(t,u,v):
//   out[f] = sum_{tuv} c^f_{tuv} sgn^{t+u+v} r(t,u,v)
// Pure shells use Hobson's theorem, S_lm(r) e^{-g r^2} = (2g)^{-l} S_lm(dP)
// e^{-g r_P^2}, so only t+u+v = L appears. sgn = -1 on the ket side.
template <int L, typename T, typename RFn>
KINT_FN void single_centre_contract(bool pure, T g, bool ket, RFn &&r, T *out) {
  if (pure) {
    T scale = T(1);
    if constexpr (L > 0) {
      const T inv2g = T(0.5) / g;
#pragma unroll
      for (int i = 0; i < L; ++i)
        scale *= inv2g;
    }
    if (ket && (L & 1))
      scale = -scale;
    generated::SphTransform<L>::apply(
        [&](int k) {
          const auto p = cart_powers(L, k);
          return r(p.x, p.y, p.z);
        },
        [&](int m, T v) { out[m] = scale * v; });
  } else {
    HermiteE1C<L, T> e;
    e.compute(T(0.5) / g);
#pragma unroll
    for (int k = 0; k < ncart(L); ++k) {
      const auto p = cart_powers(L, k);
      T s = T(0);
      for (int t = 0; t <= p.x; ++t)
        for (int u = 0; u <= p.y; ++u)
          for (int v = 0; v <= p.z; ++v) {
            const T c = e.e[p.x][t] * e.e[p.y][u] * e.e[p.z][v];
            s += (ket && ((t + u + v) & 1) ? -c : c) * r(t, u, v);
          }
      out[k] = s;
    }
  }
}

// sum_tuv E^x_t E^y_u E^z_v r(hermite_index(t, u, v)) for Cartesian powers i
// (on A) and j (on B). Up to L = 6, fixed trip counts with guards, so after
// unrolling the E and R arrays are only ever indexed by constants.
template <int LA, int LB, typename T, typename RF>
KINT_FN T hermite_contract(const HermiteE1D<LA, LB, T> *E, CartPowers i, CartPowers j, RF &&r) {
  constexpr int L = LA + LB;
  T s = T(0);
  if constexpr (L <= 6) {
#pragma unroll
    for (int t = 0; t <= L; ++t)
#pragma unroll
      for (int u = 0; u <= L - t; ++u) {
        if (t > i.x + j.x || u > i.y + j.y)
          continue;
        const T etu = E[0](i.x, j.x, t) * E[1](i.y, j.y, u);
#pragma unroll
        for (int v = 0; v <= L - t - u; ++v)
          if (v <= i.z + j.z)
            s += etu * E[2](i.z, j.z, v) * r(hermite_index(t, u, v));
      }
  } else {
    // past L = 6 the arrays spill regardless; unrolling only costs compile time
    for (int t = 0; t <= i.x + j.x; ++t)
      for (int u = 0; u <= i.y + j.y; ++u) {
        const T etu = E[0](i.x, j.x, t) * E[1](i.y, j.y, u);
        for (int v = 0; v <= i.z + j.z; ++v)
          s += etu * E[2](i.z, j.z, v) * r(hermite_index(t, u, v));
      }
  }
  return s;
}

// Two-sided transform of a Cartesian block acc[NCA][NCB] (row stride NCB)
// into shell functions, out(i, j, value).
template <int LA, int LB, typename T, typename Out>
KINT_FN void transform_pair(bool pure, const T *acc, Out &&out) {
  constexpr int NCB = ncart(LB);
  constexpr int NFB = LB == 0 ? 1 : ncart(LB); // >= nsph(LB)
  T tmp[ncart(LA)][NFB];
#pragma unroll
  for (int ia = 0; ia < ncart(LA); ++ia)
    to_shell_functions<LB>(
        pure, [&](int k) { return acc[ia * NCB + k]; }, [&](int j, T v) { tmp[ia][j] = v; });
  const int nfb = nbf_shell(LB, pure);
  for (int j = 0; j < nfb; ++j)
    to_shell_functions<LA>(
        pure, [&](int k) { return tmp[k][j]; }, [&](int i, T v) { out(i, j, v); });
}

} // namespace kint::detail

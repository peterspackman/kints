#pragma once
// McMurchie-Davidson Hermite expansion coefficients, one Cartesian direction.
//   E[i][j][t], 0 <= i <= LA, 0 <= j <= LB, 0 <= t <= i+j
//   E^{00}_0 = 1 (the Gaussian product prefactor K_ab is applied by callers)
//   E^{i+1,j}_t = E^{ij}_{t-1}/(2p) + X_PA E^{ij}_t + (t+1) E^{ij}_{t+1}
//   E^{i,j+1}_t = E^{ij}_{t-1}/(2p) + X_PB E^{ij}_t + (t+1) E^{ij}_{t+1}
#include <kint/core/config.h>

namespace kint {

template <int LA, int LB, typename T> struct HermiteE1D {
  static constexpr int NT = LA + LB + 1;
  T e[LA + 1][LB + 1][NT];

  KINT_FN T operator()(int i, int j, int t) const { return e[i][j][t]; }

  KINT_FN void compute(T inv2p, T xpa, T xpb) {
#pragma unroll
    for (int i = 0; i <= LA; ++i)
#pragma unroll
      for (int j = 0; j <= LB; ++j)
#pragma unroll
        for (int t = 0; t < NT; ++t)
          e[i][j][t] = T(0);
    e[0][0][0] = T(1);
#pragma unroll
    for (int i = 0; i < LA; ++i)
#pragma unroll
      for (int t = 0; t <= i + 1; ++t) {
        T v = xpa * e[i][0][t];
        if (t > 0)
          v += inv2p * e[i][0][t - 1];
        if (t + 1 <= i)
          v += T(t + 1) * e[i][0][t + 1];
        e[i + 1][0][t] = v;
      }
#pragma unroll
    for (int j = 0; j < LB; ++j)
#pragma unroll
      for (int i = 0; i <= LA; ++i)
#pragma unroll
        for (int t = 0; t <= i + j + 1; ++t) {
          T v = xpb * e[i][j][t];
          if (t > 0)
            v += inv2p * e[i][j][t - 1];
          if (t + 1 <= i + j)
            v += T(t + 1) * e[i][j][t + 1];
          e[i][j + 1][t] = v;
        }
  }
};

// Single-centre expansion of x^i exp(-g x^2) in Hermite Gaussians
// (the A = B = P special case): E^{i+1}_t = E^i_{t-1}/(2g) + (t+1) E^i_{t+1}.
template <int L, typename T> struct HermiteE1C {
  T e[L + 1][L + 1];
  KINT_FN void compute(T inv2g) {
#pragma unroll
    for (int i = 0; i <= L; ++i)
#pragma unroll
      for (int t = 0; t <= L; ++t)
        e[i][t] = T(0);
    e[0][0] = T(1);
#pragma unroll
    for (int i = 0; i < L; ++i)
#pragma unroll
      for (int t = 0; t <= i + 1; ++t) {
        T v = T(0);
        if (t > 0)
          v += inv2g * e[i][t - 1];
        if (t + 1 <= i)
          v += T(t + 1) * e[i][t + 1];
        e[i + 1][t] = v;
      }
  }
};

} // namespace kint

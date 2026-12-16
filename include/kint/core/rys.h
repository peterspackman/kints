#pragma once
// Rys quadrature roots and weights on device.
//
// For x = p |PC|^2 the N roots u_i in (0, 1) and weights w_i satisfy
//   sum_i w_i u_i^k = F_k(x),  k = 0 .. 2N - 1,
// so a Coulomb-type integral whose integrand is a polynomial of degree
// <= 2N - 1 in u = t^2 is sum_i w_i P(u_i), and P factorises over x, y, z.
//
// x < xmax: piecewise polynomials on unit intervals, degree 10 (fp64,
// relative error ~1e-14) or 6 (fp32, ~1e-8), fitted at Chebyshev nodes to
// roots from a discretised Stieltjes procedure in long double.
// x >= xmax: the Gauss-Hermite limit u_i = s_i^2 / x, w_i = W_i / sqrt(x),
// whose error is ~exp(-x) times the integrand at the point.
#include <kint/core/config.h>
#include <type_traits>

namespace kint {

struct RysTable {
  static constexpr int max_roots = 6;
  static constexpr int nint = 64; // unit intervals on [0, xmax)
  static constexpr double xmax = nint;
  static constexpr int deg_f64 = 10, deg_f32 = 6;

  // For N = 1 .. max_roots in turn: [nint][deg + 1][2N] polynomial
  // coefficients in s = 2 (x - i) - 1, highest power first, values
  // (u_0 .. u_N-1, w_0 .. w_N-1); then (s_i^2, W_i) of the large-x limit.
  Kokkos::View<const double *, MemSpace> data;

  KINT_FN static constexpr size_t offset(int n, int deg) {
    size_t o = 0;
    for (int m = 1; m < n; ++m)
      o += size_t(nint) * (deg + 1) * 2 * m + 2 * m;
    return o;
  }

  static RysTable create();
  // Process-wide table, built on first use, released at Kokkos::finalize.
  static const RysTable &instance();
  // The same in single precision, to degree deg_f32: built on first use.
  static const Kokkos::View<const float *, MemSpace> &f32();
};

template <int N, typename T, typename TT>
KINT_FN void rys_roots(const TT *KINT_RESTRICT table, T x, T *KINT_RESTRICT u, T *KINT_RESTRICT w) {
  static_assert(N >= 1 && N <= RysTable::max_roots);
  if constexpr (is_lanes_v<T>) {
    rys_roots_lanes<N>(table, x, u, w); // kint/core/simd_special.h
  } else {
    constexpr bool lo = std::is_same_v<TT, float>;
    constexpr int D = lo ? RysTable::deg_f32 : RysTable::deg_f64;
    constexpr int M = 2 * N;
    const TT *blk = table + RysTable::offset(N, D);
    if (x < T(RysTable::xmax)) {
      const int i = int(x);
      const T s = T(2) * (x - T(i)) - T(1);
      const TT *c = blk + size_t(i) * (D + 1) * M;
      T v[M];
#pragma unroll
      for (int j = 0; j < M; ++j)
        v[j] = T(c[j]);
#pragma unroll
      for (int k = 1; k <= D; ++k)
#pragma unroll
        for (int j = 0; j < M; ++j)
          v[j] = v[j] * s + T(c[k * M + j]);
#pragma unroll
      for (int j = 0; j < N; ++j) {
        u[j] = v[j];
        w[j] = v[N + j];
      }
    } else {
      const TT *c = blk + size_t(RysTable::nint) * (D + 1) * M;
      const T rx = T(1) / x, rs = Kokkos::sqrt(rx);
#pragma unroll
      for (int j = 0; j < N; ++j) {
        u[j] = T(c[j]) * rx;
        w[j] = T(c[N + j]) * rs;
      }
    }
  }
}

} // namespace kint

#pragma once
// Boys function F_m(x), m = 0..M, on device.
//
// x < tmax: 7-term Taylor expansion of F_M about the nearest grid point
// (spacing 1/32, so |dx| <= 1/64 and the truncation error is ~5e-17
// relative), then downward recursion, which is stable.
// x >= tmax: F_0 = sqrt(pi/x)/2 (erfc(sqrt 45) ~ 1e-21) and upward
// recursion, which is stable for 2x > 2M+1. In float, the switch is at
// x = 20 and the Taylor series has 4 terms.
#include <kint/core/config.h>
#include <type_traits>

namespace kint {

struct BoysTable {
  static constexpr int max_m = 36;
  static constexpr int taylor = 7;
  static constexpr int ncol = max_m + taylor;
  static constexpr double tmax = 45.0;
  static constexpr double inv_dx = 32.0;
  static constexpr int nrow = int(tmax * inv_dx) + 2;

  Kokkos::View<const double *, MemSpace> data; // [nrow][ncol], row-major
  // fp32 form: for each m and row, (F_m, F_m+1, F_m+2, F_m+3) at that row,
  // [max_m + 1][nrow][4], so one 16-byte load fetches a Taylor expansion
  Kokkos::View<const float *, MemSpace> data_f32;

  static BoysTable create();
  // Process-wide table, built on first use, released at Kokkos::finalize.
  static const BoysTable &instance();
};

template <int M, typename T, typename TT>
KINT_FN void boys(const TT *KINT_RESTRICT table, T x, T *KINT_RESTRICT F) {
  static_assert(M <= BoysTable::max_m);
  if constexpr (is_lanes_v<T>) {
    boys_lanes<M>(table, x, F); // kint/core/simd_special.h
  } else {
    // fp32: erfc(sqrt 20) ~ 3e-10 and 4 Taylor terms (error ~2.5e-9) suffice
    constexpr bool lo = std::is_same_v<T, float> && std::is_same_v<TT, float>;
    constexpr T tswitch = lo ? T(20) : T(BoysTable::tmax);
    static_assert(!lo || 2 * M + 1 < 40, "fp32 upward recursion needs 2x > 2M + 1 at the switch");
    if (x < tswitch) {
      const int i = int(x * T(BoysTable::inv_dx) + T(0.5));
      const T d = T(i) / T(BoysTable::inv_dx) - x; // F_m(x0 - d), x0 - d = x
      // Horner over the Taylor series sum_k F_{M+k}(x0) d^k / k!
      T f;
      if constexpr (lo) {
        struct alignas(16) F4 {
          float a, b, c, e;
        };
        const F4 r = *reinterpret_cast<const F4 *>(table + (size_t(M) * BoysTable::nrow + i) * 4);
        f = r.e;
        f = r.c + f * d * T(1.0 / 3.0);
        f = r.b + f * d * T(1.0 / 2.0);
        f = r.a + f * d;
      } else {
        const TT *row = table + i * BoysTable::ncol + M;
        f = T(row[6]);
        f = T(row[5]) + f * d * T(1.0 / 6.0);
        f = T(row[4]) + f * d * T(1.0 / 5.0);
        f = T(row[3]) + f * d * T(1.0 / 4.0);
        f = T(row[2]) + f * d * T(1.0 / 3.0);
        f = T(row[1]) + f * d * T(1.0 / 2.0);
        f = T(row[0]) + f * d;
      }
      F[M] = f;
      if constexpr (M > 0) {
        const T e = Kokkos::exp(-x);
        const T x2 = x + x;
#pragma unroll
        for (int m = M - 1; m >= 0; --m)
          F[m] = (x2 * F[m + 1] + e) / T(2 * m + 1);
      }
    } else {
      T rx, rs;
      if constexpr (lo) {
        rs = fast_rsqrt(x);
        rx = rs * rs;
      } else {
        rx = T(1) / x;
        rs = Kokkos::sqrt(rx);
      }
      F[0] = T(0.886226925452758014) * rs; // sqrt(pi)/2
      if constexpr (M > 0) {
        const T e = Kokkos::exp(-x);
        const T h = T(0.5) * rx;
#pragma unroll
        for (int m = 0; m < M; ++m)
          F[m + 1] = (T(2 * m + 1) * F[m] - e) * h;
      }
    }
  }
}

} // namespace kint

#pragma once
// Boys functions and Rys roots for the host SIMD type, reached from boys<>
// and rys_roots<> (by argument-dependent lookup) when T is simd::vd.
#include <cstring>
#include <kint/core/boys.h>
#include <kint/core/rys.h>
#include <kint/core/simd.h>

namespace kint::simd {

// 1/sqrt(x) to about an ulp: AVX-512's 14-bit estimate and two Newton
// steps, which avoids the divider and the square root unit.
inline vd rsqrt(vd x) {
#if defined(__AVX512F__)
  if constexpr (W == 8) {
    vd y(vraw(_mm512_rsqrt14_pd(__m512d(x.v))));
    const vd hx = 0.5 * x;
    y = y + y * (0.5 - hx * y * y);
    y = y + y * (0.5 - hx * y * y);
    return y;
  }
#endif
  return 1.0 / simd::sqrt(x);
}

// out[k][l] = in[l][k] for eight vectors of eight doubles.
// (A template, so the eight-lane shuffles are only formed where it is used.)
template <typename V8> inline void transpose8(const V8 *in, V8 *out) {
  V8 a[8], b[8];
  for (int i = 0; i < 8; i += 2) {
    a[i] = __builtin_shufflevector(in[i], in[i + 1], 0, 8, 2, 10, 4, 12, 6, 14);
    a[i + 1] = __builtin_shufflevector(in[i], in[i + 1], 1, 9, 3, 11, 5, 13, 7, 15);
  }
  for (int i = 0; i < 8; i += 4)
    for (int j = 0; j < 2; ++j) {
      b[i + j] = __builtin_shufflevector(a[i + j], a[i + j + 2], 0, 1, 8, 9, 4, 5, 12, 13);
      b[i + j + 2] = __builtin_shufflevector(a[i + j], a[i + j + 2], 2, 3, 10, 11, 6, 7, 14, 15);
    }
  for (int j = 0; j < 4; ++j) {
    out[j] = __builtin_shufflevector(b[j], b[j + 4], 0, 1, 2, 3, 8, 9, 10, 11);
    out[j + 4] = __builtin_shufflevector(b[j], b[j + 4], 4, 5, 6, 7, 12, 13, 14, 15);
  }
}

// F_m(x), m = 0..M, lane by lane as boys<M>: the table's Taylor expansion
// below tmax, the asymptotic form and upward recursion above.
template <int M> inline void boys_lanes(const double *table, vd x, vd *F) {
  const auto small = x < vd(kint::BoysTable::tmax);
  vd Ft[M + 1], Fa[M + 1];
  const bool any_small = !simd::none(small), all_small = simd::all(small);
  if (any_small) {
    const vd xs = simd::select(small, x, vd(0.0));
    const simd::vidx i = simd::to_index(xs * kint::BoysTable::inv_dx + 0.5);
    const vd d = simd::to_double(i) * (1.0 / kint::BoysTable::inv_dx) - xs;
    vd r[8];
    if constexpr (W == 8 && M + 8 <= kint::BoysTable::ncol) {
      // each lane's coefficients are contiguous in its row: eight loads and
      // a transpose in registers cost about two thirds of seven gathers
      vraw rows[8], c[8];
      for (int l = 0; l < 8; ++l)
        std::memcpy(&rows[l], table + size_t(i[l]) * kint::BoysTable::ncol + M, sizeof(vraw));
      transpose8(rows, c);
      for (int k = 0; k < 7; ++k)
        r[k] = vd(c[k]);
    } else {
      const simd::vidx row = i * kint::BoysTable::ncol;
      for (int k = 0; k < 7; ++k)
        r[k] = simd::gather(table + M + k, row);
    }
    vd f = r[6];
    f = r[5] + f * d * (1.0 / 6.0);
    f = r[4] + f * d * (1.0 / 5.0);
    f = r[3] + f * d * (1.0 / 4.0);
    f = r[2] + f * d * (1.0 / 3.0);
    f = r[1] + f * d * (1.0 / 2.0);
    f = r[0] + f * d;
    Ft[M] = f;
    if constexpr (M > 0) {
      const vd e = simd::exp(-xs), x2 = xs + xs;
      for (int m = M - 1; m >= 0; --m)
        Ft[m] = (x2 * Ft[m + 1] + e) * (1.0 / (2 * m + 1));
    }
  }
  if (!all_small) {
    const vd xa = simd::select(small, vd(1.0), x);
    const vd rs = simd::rsqrt(xa), h = 0.5 * rs * rs;
    Fa[0] = 0.886226925452758014 * rs;
    if constexpr (M > 2) {
      const vd e = simd::exp(-xa);
      for (int m = 0; m < M; ++m)
        Fa[m + 1] = (double(2 * m + 1) * Fa[m] - e) * h;
    } else {
      // e^-x / F_m(x) < 3e-16 for m <= 2 at x >= tmax
      for (int m = 0; m < M; ++m)
        Fa[m + 1] = (double(2 * m + 1) * h) * Fa[m];
    }
  }
  for (int m = 0; m <= M; ++m)
    F[m] = all_small ? Ft[m] : (any_small ? simd::select(small, Ft[m], Fa[m]) : Fa[m]);
}

// Rys roots u and weights w, lane by lane as rys_roots<N> in fp64.
template <int N> inline void rys_roots_lanes(const double *table, vd x, vd *u, vd *w) {
  constexpr int D = RysTable::deg_f64, M = 2 * N;
  const double *blk = table + RysTable::offset(N, D);
  const auto in = x < vd(RysTable::xmax);
  const bool all_in = simd::all(in), any_in = !simd::none(in);
  vd ut[N], wt[N], ua[N], wa[N];
  if (any_in) {
    const vd xs = select(in, x, vd(0.0));
    const vidx idx = to_index(xs);
    const vd s = 2.0 * (xs - to_double(idx)) - 1.0;
    const vidx row = idx * ((D + 1) * M);
    vd v[M];
    for (int j = 0; j < M; ++j)
      v[j] = gather(blk + j, row);
    for (int k = 1; k <= D; ++k)
      for (int j = 0; j < M; ++j)
        v[j] = v[j] * s + gather(blk + k * M + j, row);
    for (int j = 0; j < N; ++j) {
      ut[j] = v[j];
      wt[j] = v[N + j];
    }
  }
  if (!all_in) {
    const vd xa = select(in, vd(1.0), x);
    const double *c = blk + size_t(RysTable::nint) * (D + 1) * M;
    const vd rx = 1.0 / xa, rs = simd::sqrt(rx);
    for (int j = 0; j < N; ++j) {
      ua[j] = c[j] * rx;
      wa[j] = c[N + j] * rs;
    }
  }
  for (int j = 0; j < N; ++j) {
    u[j] = all_in ? ut[j] : (any_in ? select(in, ut[j], ua[j]) : ua[j]);
    w[j] = all_in ? wt[j] : (any_in ? select(in, wt[j], wa[j]) : wa[j]);
  }
}

} // namespace kint::simd

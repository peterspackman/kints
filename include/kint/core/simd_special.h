#pragma once
// Boys functions and Rys roots for the host SIMD types (vd and vf), reached
// from boys<> and rys_roots<> by argument-dependent lookup.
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

// 1/sqrt(x) in fp32 to ~1 ulp: 14-bit estimate + one Newton step (~28 bits).
inline vf rsqrt(vf x) {
#if defined(__AVX512F__)
  if constexpr (WF == 16) {
    vf y(vrawf(_mm512_rsqrt14_ps(__m512(x.v))));
    const vf hx = 0.5f * x;
    y = y + y * (0.5f - hx * y * y);
    return y;
  }
#elif defined(__AVX__)
  if constexpr (WF == 8) {
    vf y(vrawf(_mm256_rsqrt_ps(__m256(x.v))));
    const vf hx = 0.5f * x;
    y = y + y * (0.5f - hx * y * y);
    return y;
  }
#endif
  return 1.0f / simd::sqrt(x);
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

// F_m(x), m = 0..M, lane by lane as boys<M> in fp64: pre-divided Taylor
// table [max_m+1][nrow][8] below tmax, asymptotic upward recursion above.
template <int M> inline void boys_lanes(const double *table, vd x, vd *F) {
  const auto small = x < vd(kint::BoysTable::tmax);
  vd Ft[M + 1], Fa[M + 1];
  const bool any_small = !simd::none(small), all_small = simd::all(small);
  if (any_small) {
    const vd xs = simd::select(small, x, vd(0.0));
    const simd::vidx i = simd::to_index(xs * kint::BoysTable::inv_dx + 0.5);
    const vd d = simd::to_double(i) * (1.0 / kint::BoysTable::inv_dx) - xs;
    const double *base = table + size_t(M) * kint::BoysTable::nrow * kint::BoysTable::stride_f64;
    vd r[7];
    if constexpr (W == 8) {
      // each lane's row is 64-byte aligned (8 doubles): eight aligned loads
      // and a register transpose avoid gathers for every M
      vraw rows[8], c[8];
      for (int l = 0; l < 8; ++l)
        std::memcpy(&rows[l], base + size_t(i[l]) * kint::BoysTable::stride_f64, sizeof(vraw));
      transpose8(rows, c);
      for (int k = 0; k < 7; ++k)
        r[k] = vd(c[k]);
    } else {
      for (int k = 0; k < 7; ++k)
        for (int l = 0; l < W; ++l)
          r[k].set(l, base[size_t(i[l]) * kint::BoysTable::stride_f64 + k]);
    }
    vd f = r[6];
    f = r[5] + f * d;
    f = r[4] + f * d;
    f = r[3] + f * d;
    f = r[2] + f * d;
    f = r[1] + f * d;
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

// F_m(x), m = 0..M, lane by lane as boys<M> in fp32 (WF float lanes).
template <int M> inline void boys_lanes(const float *table, vf x, vf *F) {
  static_assert(2 * M + 1 < 40, "fp32 upward recursion needs 2x > 2M + 1 at the switch");
  const auto small = x < vf(20.0f);
  vf Ft[M + 1], Fa[M + 1];
  const bool any_small = !simd::none(small), all_small = simd::all(small);
  if (any_small) {
    const vf xs = simd::select(small, x, vf(0.0f));
    const vintf i = simd::to_index(xs * float(kint::BoysTable::inv_dx) + 0.5f);
    const vf d = simd::to_float(i) * float(1.0 / kint::BoysTable::inv_dx) - xs;
    const float *base = table + size_t(M) * kint::BoysTable::nrow * 4;
    vf r0, r1, r2, r3;
#if defined(__AVX512F__)
    if constexpr (WF == 16) {
      // 4 groups of 4 lanes: load four 16-byte rows, 4x4 transpose in XMM,
      // insert into four ZMM registers (zero gathers)
      __m512 z0 = _mm512_setzero_ps(), z1 = z0, z2 = z0, z3 = z0;
      auto pack = [&](auto g) {
        constexpr int G = g();
        __m128 a = _mm_loadu_ps(base + size_t(i[4 * G + 0]) * 4);
        __m128 b = _mm_loadu_ps(base + size_t(i[4 * G + 1]) * 4);
        __m128 c = _mm_loadu_ps(base + size_t(i[4 * G + 2]) * 4);
        __m128 e = _mm_loadu_ps(base + size_t(i[4 * G + 3]) * 4);
        _MM_TRANSPOSE4_PS(a, b, c, e);
        z0 = _mm512_insertf32x4(z0, a, G);
        z1 = _mm512_insertf32x4(z1, b, G);
        z2 = _mm512_insertf32x4(z2, c, G);
        z3 = _mm512_insertf32x4(z3, e, G);
      };
      pack(std::integral_constant<int, 0>{});
      pack(std::integral_constant<int, 1>{});
      pack(std::integral_constant<int, 2>{});
      pack(std::integral_constant<int, 3>{});
      r0 = vf(vrawf(z0));
      r1 = vf(vrawf(z1));
      r2 = vf(vrawf(z2));
      r3 = vf(vrawf(z3));
    } else
#endif
    {
      for (int l = 0; l < WF; ++l) {
        const float *row = base + size_t(i[l]) * 4;
        r0.set(l, row[0]);
        r1.set(l, row[1]);
        r2.set(l, row[2]);
        r3.set(l, row[3]);
      }
    }
    vf f = r3;
    f = r2 + f * d;
    f = r1 + f * d;
    f = r0 + f * d;
    Ft[M] = f;
    if constexpr (M > 0) {
      const vf e = simd::exp(-xs), x2 = xs + xs;
      for (int m = M - 1; m >= 0; --m)
        Ft[m] = (x2 * Ft[m + 1] + e) * float(1.0 / double(2 * m + 1));
    }
  }
  if (!all_small) {
    const vf xa = simd::select(small, vf(1.0f), x);
    const vf rs = simd::rsqrt(xa), h = 0.5f * rs * rs;
    Fa[0] = 0.886226925452758014f * rs;
    if constexpr (M > 1) {
      const vf e = simd::exp(-xa);
      for (int m = 0; m < M; ++m)
        Fa[m + 1] = (float(2 * m + 1) * Fa[m] - e) * h;
    } else if constexpr (M == 1) {
      Fa[1] = h * Fa[0];
    }
  }
  for (int m = 0; m <= M; ++m)
    F[m] = all_small ? Ft[m] : (any_small ? simd::select(small, Ft[m], Fa[m]) : Fa[m]);
}

// Rys roots u and weights w, lane by lane as rys_roots<N> in fp64.
// Avoids microcoded AVX-512 gathers by loading contiguous 8-double blocks
// per lane and transposing in registers.
template <int N> inline void rys_roots_lanes(const double *table, vd x, vd *u, vd *w) {
  constexpr int D = RysTable::deg_f64, M = 2 * N, LEN = (D + 1) * M;
  const double *blk = table + RysTable::offset(N, D);
  const auto in = x < vd(RysTable::xmax);
  const bool all_in = simd::all(in), any_in = !simd::none(in);
  vd ut[N], wt[N], ua[N], wa[N];
  if (any_in) {
    const vd xs = select(in, x, vd(0.0));
    const vidx idx = to_index(xs);
    const vd s = 2.0 * (xs - to_double(idx)) - 1.0;
    const double *ptrs[W];
    for (int l = 0; l < W; ++l)
      ptrs[l] = blk + size_t(idx[l]) * LEN;
    vd coef[LEN];
    int o = 0;
    if constexpr (W == 8) {
      for (; o + 8 <= LEN; o += 8) {
        vraw rows[8], c[8];
        for (int l = 0; l < 8; ++l)
          std::memcpy(&rows[l], ptrs[l] + o, sizeof(vraw));
        transpose8(rows, c);
        for (int q = 0; q < 8; ++q)
          coef[o + q] = vd(c[q]);
      }
    }
    for (; o < LEN; ++o)
      for (int l = 0; l < W; ++l)
        coef[o].set(l, ptrs[l][o]);
    vd v[M];
    for (int j = 0; j < M; ++j)
      v[j] = coef[j];
    for (int k = 1; k <= D; ++k)
      for (int j = 0; j < M; ++j)
        v[j] = v[j] * s + coef[k * M + j];
    for (int j = 0; j < N; ++j) {
      ut[j] = v[j];
      wt[j] = v[N + j];
    }
  }
  if (!all_in) {
    const vd xa = select(in, vd(1.0), x);
    const double *c = blk + size_t(RysTable::nint) * LEN;
    const vd rs = simd::rsqrt(xa), rx = rs * rs;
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

// Rys roots u and weights w, lane by lane as rys_roots<N> in fp32 (WF lanes).
template <int N> inline void rys_roots_lanes(const float *table, vf x, vf *u, vf *w) {
  constexpr int D = RysTable::deg_f32, M = 2 * N, LEN = (D + 1) * M;
  const float *blk = table + RysTable::offset(N, D);
  const auto in = x < vf(float(RysTable::xmax));
  const bool all_in = simd::all(in), any_in = !simd::none(in);
  vf ut[N], wt[N], ua[N], wa[N];
  if (any_in) {
    const vf xs = select(in, x, vf(0.0f));
    const vintf idx = to_index(xs);
    const vf s = 2.0f * (xs - to_float(idx)) - 1.0f;
    const float *ptrs[WF];
    for (int l = 0; l < WF; ++l)
      ptrs[l] = blk + size_t(idx[l]) * LEN;
    vf coef[LEN];
    int o = 0;
#if defined(__AVX512F__)
    if constexpr (WF == 16) {
      for (; o + 4 <= LEN; o += 4) {
        __m512 z0 = _mm512_setzero_ps(), z1 = z0, z2 = z0, z3 = z0;
        auto pack = [&](auto g) {
          constexpr int G = g();
          __m128 a = _mm_loadu_ps(ptrs[4 * G + 0] + o);
          __m128 b = _mm_loadu_ps(ptrs[4 * G + 1] + o);
          __m128 c = _mm_loadu_ps(ptrs[4 * G + 2] + o);
          __m128 e = _mm_loadu_ps(ptrs[4 * G + 3] + o);
          _MM_TRANSPOSE4_PS(a, b, c, e);
          z0 = _mm512_insertf32x4(z0, a, G);
          z1 = _mm512_insertf32x4(z1, b, G);
          z2 = _mm512_insertf32x4(z2, c, G);
          z3 = _mm512_insertf32x4(z3, e, G);
        };
        pack(std::integral_constant<int, 0>{});
        pack(std::integral_constant<int, 1>{});
        pack(std::integral_constant<int, 2>{});
        pack(std::integral_constant<int, 3>{});
        coef[o + 0] = vf(vrawf(z0));
        coef[o + 1] = vf(vrawf(z1));
        coef[o + 2] = vf(vrawf(z2));
        coef[o + 3] = vf(vrawf(z3));
      }
    }
#endif
    for (; o < LEN; ++o)
      for (int l = 0; l < WF; ++l)
        coef[o].set(l, ptrs[l][o]);
    vf v[M];
    for (int j = 0; j < M; ++j)
      v[j] = coef[j];
    for (int k = 1; k <= D; ++k)
      for (int j = 0; j < M; ++j)
        v[j] = v[j] * s + coef[k * M + j];
    for (int j = 0; j < N; ++j) {
      ut[j] = v[j];
      wt[j] = v[N + j];
    }
  }
  if (!all_in) {
    const vf xa = select(in, vf(1.0f), x);
    const float *c = blk + size_t(RysTable::nint) * LEN;
    const vf rs = simd::rsqrt(xa), rx = rs * rs;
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

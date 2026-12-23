#pragma once
// Host SIMD: vd (W doubles) and vf (WF floats) in one register
// (AVX-512: 8/16, AVX2: 4/8, else 2/4), with the arithmetic the integral
// kernels use, so templated kernel code runs lane-wise unchanged.
// GCC/Clang vector extensions; host builds only.
#include <cstdint>
#include <cstring>
#include <kint/core/config.h>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace kint::simd {

#if defined(__AVX512F__)
inline constexpr int W = 8;
inline constexpr int WF = 16;
#elif defined(__AVX2__) || defined(__AVX__)
inline constexpr int W = 4;
inline constexpr int WF = 8;
#else
inline constexpr int W = 2;
inline constexpr int WF = 4;
#endif

typedef double vraw __attribute__((vector_size(8 * W)));
typedef int64_t vint __attribute__((vector_size(8 * W)));
typedef int32_t vidx __attribute__((vector_size(4 * W)));

struct vd {
  vraw v;
  vd() = default;
  vd(double x) : v(vraw{} + x) {}
  explicit vd(vraw x) : v(x) {}
  double operator[](int i) const { return v[i]; }
  void set(int i, double x) { v[i] = x; }
  vd &operator+=(vd o) {
    v += o.v;
    return *this;
  }
  vd &operator-=(vd o) {
    v -= o.v;
    return *this;
  }
  vd &operator*=(vd o) {
    v *= o.v;
    return *this;
  }
  vd &operator/=(vd o) {
    v /= o.v;
    return *this;
  }
};
inline vd operator+(vd a, vd b) { return vd(a.v + b.v); }
inline vd operator-(vd a, vd b) { return vd(a.v - b.v); }
inline vd operator*(vd a, vd b) { return vd(a.v * b.v); }
inline vd operator/(vd a, vd b) { return vd(a.v / b.v); }
inline vd operator-(vd a) { return vd(-a.v); }
inline vd operator+(vd a, double b) { return vd(a.v + b); }
inline vd operator+(double a, vd b) { return vd(a + b.v); }
inline vd operator-(vd a, double b) { return vd(a.v - b); }
inline vd operator-(double a, vd b) { return vd(a - b.v); }
inline vd operator*(vd a, double b) { return vd(a.v * b); }
inline vd operator*(double a, vd b) { return vd(a * b.v); }
inline vd operator/(vd a, double b) { return vd(a.v / b); }
inline vd operator/(double a, vd b) { return vd(a / b.v); }

// lane masks: all bits set where true
inline vint operator<(vd a, vd b) { return a.v < b.v; }
inline vd select(vint m, vd a, vd b) { return vd(m ? a.v : b.v); }
inline bool all(vint m) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
  return _mm512_movepi64_mask(__m512i(m)) == 0xFFu;
#elif defined(__AVX512F__)
  return _mm512_test_epi64_mask(__m512i(m), __m512i(m)) == 0xFFu;
#elif defined(__AVX__)
  return _mm256_movemask_pd(_mm256_castsi256_pd(__m256i(m))) == 0xF;
#else
  for (int i = 0; i < W; ++i)
    if (!m[i])
      return false;
  return true;
#endif
}
inline bool none(vint m) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
  return _mm512_movepi64_mask(__m512i(m)) == 0u;
#elif defined(__AVX512F__)
  return _mm512_test_epi64_mask(__m512i(m), __m512i(m)) == 0u;
#elif defined(__AVX__)
  return _mm256_movemask_pd(_mm256_castsi256_pd(__m256i(m))) == 0;
#else
  for (int i = 0; i < W; ++i)
    if (m[i])
      return false;
  return true;
#endif
}

inline vd sqrt(vd a) {
#if defined(__AVX512F__)
  return vd(vraw(_mm512_sqrt_pd(__m512d(a.v))));
#elif defined(__AVX__)
  return vd(vraw(_mm256_sqrt_pd(__m256d(a.v))));
#else
  vraw r;
  for (int i = 0; i < W; ++i)
    r[i] = __builtin_sqrt(a.v[i]);
  return vd(r);
#endif
}

// int(a) lane by lane (truncation; a is in int range)
inline vidx to_index(vd a) { return __builtin_convertvector(a.v, vidx); }
inline vd to_double(vidx i) { return vd(__builtin_convertvector(i, vraw)); }

// base[i[l]] in lane l
inline vd gather(const double *base, vidx i) {
#if defined(__AVX512F__)
  return vd(vraw(_mm512_i32gather_pd(__m256i(i), base, 8)));
#elif defined(__AVX2__)
  return vd(vraw(_mm256_i32gather_pd(base, __m128i(i), 8)));
#else
  vraw r;
  for (int l = 0; l < W; ++l)
    r[l] = base[i[l]];
  return vd(r);
#endif
}

// e^x to ~1 ulp for x >= -745 (0 below): x = k ln2 + r, |r| <= ln2/2,
// e^r by Estrin's scheme on its degree-13 Taylor polynomial (truncation < 5e-18).
inline vd exp(vd x) {
  const vint lo = x.v < -745.0;
  vraw xc = lo ? (vraw{} - 745.0) : x.v;
  xc = xc > 709.78 ? (vraw{} + 709.78) : xc;
  constexpr double shifter = 0x1.8p52;
  const vraw t = xc * 1.4426950408889634 + shifter;
  const vraw k = t - shifter;
  vraw r = xc - k * 6.93147180369123816490e-01; // ln2 hi
  r = r - k * 1.90821492927058770002e-10;       // ln2 lo
  const vraw r2 = r * r, r4 = r2 * r2, r8 = r4 * r4;
  const vraw p01 = (vraw{} + 1.0) + r;
  const vraw p23 = (vraw{} + 0.5) + r * (1.0 / 6.0);
  const vraw p45 = (vraw{} + 1.0 / 24.0) + r * (1.0 / 120.0);
  const vraw p67 = (vraw{} + 1.0 / 720.0) + r * (1.0 / 5040.0);
  const vraw p89 = (vraw{} + 1.0 / 40320.0) + r * (1.0 / 362880.0);
  const vraw p1011 = (vraw{} + 1.0 / 3628800.0) + r * (1.0 / 39916800.0);
  const vraw p1213 = (vraw{} + 1.0 / 479001600.0) + r * (1.0 / 6227020800.0);
  const vraw q0 = p01 + r2 * p23;
  const vraw q1 = p45 + r2 * p67;
  const vraw q2 = p89 + r2 * p1011;
  const vraw p = (q0 + r4 * q1) + r8 * (q2 + r4 * p1213);
#if defined(__AVX512F__)
  vraw res = vraw(_mm512_scalef_pd(__m512d(p), __m512d(k)));
#else
  // 2^k in two halves so that k down to -1075 stays representable
  const vint ki = __builtin_convertvector(k, vint);
  const vint k1 = ki >> 1, k2 = ki - k1;
  vint b1 = (k1 + 1023) << 52, b2 = (k2 + 1023) << 52;
  vraw s1, s2;
  std::memcpy(&s1, &b1, sizeof s1);
  std::memcpy(&s2, &b2, sizeof s2);
  vraw res = p * s1 * s2;
#endif
  return vd(lo ? vraw{} : res);
}

// ---------------------------------------------------------------------------
// Single-precision SIMD vector vf (WF floats)
// ---------------------------------------------------------------------------
typedef float vrawf __attribute__((vector_size(4 * WF)));
typedef int32_t vintf __attribute__((vector_size(4 * WF)));

struct vf {
  vrawf v;
  vf() = default;
  vf(float x) : v(vrawf{} + x) {}
  explicit vf(vrawf x) : v(x) {}
  float operator[](int i) const { return v[i]; }
  void set(int i, float x) { v[i] = x; }
  vf &operator+=(vf o) {
    v += o.v;
    return *this;
  }
  vf &operator-=(vf o) {
    v -= o.v;
    return *this;
  }
  vf &operator*=(vf o) {
    v *= o.v;
    return *this;
  }
  vf &operator/=(vf o) {
    v /= o.v;
    return *this;
  }
};
inline vf operator+(vf a, vf b) { return vf(a.v + b.v); }
inline vf operator-(vf a, vf b) { return vf(a.v - b.v); }
inline vf operator*(vf a, vf b) { return vf(a.v * b.v); }
inline vf operator/(vf a, vf b) { return vf(a.v / b.v); }
inline vf operator-(vf a) { return vf(-a.v); }
inline vf operator+(vf a, float b) { return vf(a.v + b); }
inline vf operator+(float a, vf b) { return vf(a + b.v); }
inline vf operator-(vf a, float b) { return vf(a.v - b); }
inline vf operator-(float a, vf b) { return vf(a - b.v); }
inline vf operator*(vf a, float b) { return vf(a.v * b); }
inline vf operator*(float a, vf b) { return vf(a * b.v); }
inline vf operator/(vf a, float b) { return vf(a.v / b); }
inline vf operator/(float a, vf b) { return vf(a / b.v); }

inline vintf operator<(vf a, vf b) { return a.v < b.v; }
inline vf select(vintf m, vf a, vf b) { return vf(m ? a.v : b.v); }
inline bool all(vintf m) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
  return _mm512_movepi32_mask(__m512i(m)) == 0xFFFFu;
#elif defined(__AVX512F__)
  return _mm512_test_epi32_mask(__m512i(m), __m512i(m)) == 0xFFFFu;
#elif defined(__AVX__)
  return _mm256_movemask_ps(_mm256_castsi256_ps(__m256i(m))) == 0xFF;
#else
  for (int i = 0; i < WF; ++i)
    if (!m[i])
      return false;
  return true;
#endif
}
inline bool none(vintf m) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
  return _mm512_movepi32_mask(__m512i(m)) == 0u;
#elif defined(__AVX512F__)
  return _mm512_test_epi32_mask(__m512i(m), __m512i(m)) == 0u;
#elif defined(__AVX__)
  return _mm256_movemask_ps(_mm256_castsi256_ps(__m256i(m))) == 0;
#else
  for (int i = 0; i < WF; ++i)
    if (m[i])
      return false;
  return true;
#endif
}

inline vf sqrt(vf a) {
#if defined(__AVX512F__)
  return vf(vrawf(_mm512_sqrt_ps(__m512(a.v))));
#elif defined(__AVX__)
  return vf(vrawf(_mm256_sqrt_ps(__m256(a.v))));
#else
  vrawf r;
  for (int i = 0; i < WF; ++i)
    r[i] = __builtin_sqrtf(a.v[i]);
  return vf(r);
#endif
}

inline vf fma(vf a, vf b, vf c) {
#if defined(__AVX512F__)
  return vf(vrawf(_mm512_fmadd_ps(__m512(a.v), __m512(b.v), __m512(c.v))));
#elif defined(__FMA__) && defined(__AVX__)
  return vf(vrawf(_mm256_fmadd_ps(__m256(a.v), __m256(b.v), __m256(c.v))));
#else
  vrawf r;
  for (int i = 0; i < WF; ++i)
    r[i] = __builtin_fmaf(a.v[i], b.v[i], c.v[i]);
  return vf(r);
#endif
}

inline vintf to_index(vf a) { return __builtin_convertvector(a.v, vintf); }
inline vf to_float(vintf i) { return vf(__builtin_convertvector(i, vrawf)); }

// e^x in fp32 to ~1 ulp for x >= -88 (0 below): x = k ln2 + r, |r| <= ln2/2,
// degree-6 polynomial for e^r.
inline vf exp(vf x) {
  const vintf lo = x.v < -88.0f;
  vrawf xc = lo ? (vrawf{} - 88.0f) : x.v;
  xc = xc > 88.7f ? (vrawf{} + 88.7f) : xc;
  constexpr float shifter = 0x1.8p23f;
  const vrawf t = xc * 1.4426950408889634f + shifter;
  const vrawf k = t - shifter;
  vrawf r = xc - k * 0.693145751953125f;      // ln2 hi (exact in 16 bits)
  r = r - k * 1.428606765330187045e-6f;       // ln2 lo
  const vrawf r2 = r * r;
  const vrawf p01 = (vrawf{} + 1.0f) + r;
  const vrawf p23 = (vrawf{} + 0.5f) + r * (1.0f / 6.0f);
  const vrawf p45 = (vrawf{} + 1.0f / 24.0f) + r * (1.0f / 120.0f);
  const vrawf p = p01 + r2 * (p23 + r2 * (p45 + r2 * (1.0f / 720.0f)));
#if defined(__AVX512F__)
  vrawf res = vrawf(_mm512_scalef_ps(__m512(p), __m512(k)));
#else
  const vintf ki = __builtin_convertvector(k, vintf);
  vintf b = (ki + 127) << 23;
  vrawf s;
  std::memcpy(&s, &b, sizeof s);
  vrawf res = p * s;
#endif
  return vf(lo ? vrawf{} : res);
}

} // namespace kint::simd

namespace kint {
template <> inline constexpr bool is_lanes_v<simd::vd> = true;
template <> struct scalar_type<simd::vd> {
  using type = double;
};
template <> struct scalar_type<simd::vraw> {
  using type = double;
};
template <> inline constexpr bool is_lanes_v<simd::vf> = true;
template <> struct scalar_type<simd::vf> {
  using type = float;
};
template <> struct scalar_type<simd::vrawf> {
  using type = float;
};
} // namespace kint

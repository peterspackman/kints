#pragma once
// Host SIMD: vd, W doubles in one register (AVX-512: 8, AVX2: 4, else 2),
// with the arithmetic the integral kernels use, so templated kernel code
// runs lane-wise unchanged. GCC/Clang vector extensions; host builds only.
#include <cstdint>
#include <cstring>
#include <kint/core/config.h>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace kint::simd {

#if defined(__AVX512F__)
inline constexpr int W = 8;
#elif defined(__AVX2__) || defined(__AVX__)
inline constexpr int W = 4;
#else
inline constexpr int W = 2;
#endif

typedef double vraw __attribute__((vector_size(8 * W)));
typedef int64_t vint __attribute__((vector_size(8 * W)));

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
  for (int i = 0; i < W; ++i)
    if (!m[i])
      return false;
  return true;
}
inline bool none(vint m) {
  for (int i = 0; i < W; ++i)
    if (m[i])
      return false;
  return true;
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

typedef int32_t vidx __attribute__((vector_size(4 * W)));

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
// e^r by its Taylor series to r^13 (truncation < 5e-18 relative).
inline vd exp(vd x) {
  const vraw lo = x.v < -745.0 ? vraw{} + 1.0 : vraw{};
  vraw xc = x.v < -745.0 ? vraw{} - 745.0 : x.v;
  xc = xc > 709.78 ? vraw{} + 709.78 : xc;
  constexpr double shifter = 0x1.8p52;
  const vraw t = xc * 1.4426950408889634 + shifter;
  const vraw k = t - shifter;
  vraw r = xc - k * 6.93147180369123816490e-01; // ln2 hi
  r = r - k * 1.90821492927058770002e-10;       // ln2 lo
  vraw p = vraw{} + 1.0 / 6227020800.0;
  p = p * r + 1.0 / 479001600.0;
  p = p * r + 1.0 / 39916800.0;
  p = p * r + 1.0 / 3628800.0;
  p = p * r + 1.0 / 362880.0;
  p = p * r + 1.0 / 40320.0;
  p = p * r + 1.0 / 5040.0;
  p = p * r + 1.0 / 720.0;
  p = p * r + 1.0 / 120.0;
  p = p * r + 1.0 / 24.0;
  p = p * r + 1.0 / 6.0;
  p = p * r + 0.5;
  p = p * r + 1.0;
  p = p * r + 1.0;
  // 2^k in two halves so that k down to -1075 stays representable
  const vint ki = __builtin_convertvector(k, vint);
  const vint k1 = ki >> 1, k2 = ki - k1;
  vint b1 = (k1 + 1023) << 52, b2 = (k2 + 1023) << 52;
  vraw s1, s2;
  std::memcpy(&s1, &b1, sizeof s1);
  std::memcpy(&s2, &b2, sizeof s2);
  vraw res = p * s1 * s2;
  return vd(lo != 0.0 ? vraw{} : res);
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
} // namespace kint

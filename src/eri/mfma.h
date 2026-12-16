#pragma once
// Small matrix products on the matrix cores of AMD CDNA GPUs (gfx90a,
// gfx942), for the team kernels: D = A B over the team's wavefronts, one
// 16x16 tile of D per wavefront at a time, K in steps of 4.
//
// Operand layout of the 16x16x4 instructions (measured on gfx90a): A[i][k]
// in lane i + 16 k, B[k][j] in lane j + 16 k; D[i][j] in lane j + 16 (i % 4),
// element i / 4 for fp64, and in lane j + 16 (i / 4), element i % 4 for fp32.
#include <kint/core/config.h>
#include <type_traits>

namespace kint::detail {

#if defined(KOKKOS_ARCH_AMD_GFX90A) || defined(KOKKOS_ARCH_AMD_GFX942)
inline constexpr bool has_mfma = true;
#else
inline constexpr bool has_mfma = false;
#endif

// D[M x N] = A[M x K] B[K x N]: a(i) gives row i of A, an accessor of k (so
// a row's set-up is done once), b(k, n) the elements of B (called in range
// only), d(i, n, v) takes each result. Every thread of the team
// calls it, the team a whole number of wavefronts, ranks consecutive within
// each.
template <typename Real, typename FA, typename FB, typename FD>
KINT_FN void team_mma(int rank, int size, int M, int N, int K, FA &&a, FB &&b, FD &&d) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx90a__) || defined(__gfx942__))
  using V4 = Real __attribute__((ext_vector_type(4)));
  const int lane = rank & 63, wave = rank >> 6, nwave = size >> 6;
  const int li = lane & 15, lk = lane >> 4;
  const int mt = (M + 15) / 16, nt = (N + 15) / 16;
  for (int t = wave; t < mt * nt; t += nwave) {
    const int m0 = (t % mt) * 16, n0 = (t / mt) * 16;
    const int i = m0 + li, n = n0 + li;
    const auto ar = a(i < M ? i : M - 1);
    V4 acc = {0, 0, 0, 0};
    // the operands of G steps loaded together, so their latencies overlap
    constexpr int G = 4;
    for (int k0 = 0; k0 < K; k0 += 4 * G) {
      Real av[G], bv[G];
#pragma unroll
      for (int g = 0; g < G; ++g) {
        const int kk = k0 + 4 * g + lk;
        av[g] = i < M && kk < K ? ar(kk) : Real(0);
        bv[g] = n < N && kk < K ? b(kk, n) : Real(0);
      }
#pragma unroll
      for (int g = 0; g < G; ++g)
        if (k0 + 4 * g >= K)
          break;
        else if constexpr (std::is_same_v<Real, double>)
          acc = __builtin_amdgcn_mfma_f64_16x16x4f64(av[g], bv[g], acc, 0, 0, 0);
        else
          acc = __builtin_amdgcn_mfma_f32_16x16x4f32(av[g], bv[g], acc, 0, 0, 0);
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int ii = m0 + (std::is_same_v<Real, double> ? 4 * r + lk : 4 * lk + r);
      if (ii < M && n < N)
        d(ii, n, acc[r]);
    }
  }
#else
  // other targets: a thread per element of D
  for (int w = rank; w < M * N; w += size) {
    const int i = w % M, n = w / M;
    const auto ar = a(i);
    Real s = 0;
    for (int k = 0; k < K; ++k)
      s += ar(k) * b(k, n);
    d(i, n, s);
  }
#endif
}

} // namespace kint::detail

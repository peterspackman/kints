#pragma once
#include <Kokkos_Core.hpp>
#include <cmath>

#define KINT_FN KOKKOS_INLINE_FUNCTION
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__GNUC__)
#define KINT_RESTRICT __restrict__
#else
#define KINT_RESTRICT
#endif

// 1 when Kokkos' default execution space is a GPU: kint then runs its device
// kernels, otherwise the host SIMD ones. Sources that exist for one side only
// are chosen by CMake; this is for the few places that differ in-line.
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
#define KINT_DEVICE 1
#else
#define KINT_DEVICE 0
#endif

namespace kint {

using ExecSpace = Kokkos::DefaultExecutionSpace;
using MemSpace = ExecSpace::memory_space;
inline constexpr bool device_build = KINT_DEVICE;

// Launch bounds for kernels of at most N threads per block. HIP otherwise
// compiles every kernel for 1024-thread blocks, which on gfx90a caps a
// thread at 128 VGPRs and spills the integral kernels; CUDA sizes registers
// without them, so they apply to HIP only.
#if defined(KOKKOS_ENABLE_HIP)
template <int N> using Bounds = Kokkos::LaunchBounds<N, 1>;
#else
template <int N> using Bounds = Kokkos::LaunchBounds<>;
#endif
// Device policies with those bounds: a range in blocks of 256, teams of N.
template <typename... P> using Range = Kokkos::RangePolicy<ExecSpace, Bounds<256>, P...>;
template <int N, typename... P> using Teams = Kokkos::TeamPolicy<ExecSpace, Bounds<N>, P...>;
// Team scratch memory per compute unit (AMD CDNA LDS; an NVIDIA SM's shared
// memory), for sizing teams by how many fit at once.
#if defined(KOKKOS_ENABLE_HIP)
inline constexpr size_t team_scratch_per_cu = 65536;
#else
inline constexpr size_t team_scratch_per_cu = 102400;
#endif

// Matrices are column-major (LayoutLeft), matching Eigen and occ.
using Matrix = Kokkos::View<double **, Kokkos::LayoutLeft, MemSpace>;
using Tensor3 = Kokkos::View<double ***, Kokkos::LayoutLeft, MemSpace>;

// Devices whose fp64 rate is a small fraction of fp32 (consumer parts), where
// integer-emulated fp64 GEMMs pay off.
#if defined(KOKKOS_ARCH_ADA89) || defined(KOKKOS_ARCH_AMPERE86) ||                                 \
    defined(KOKKOS_ARCH_AMPERE87) || defined(KOKKOS_ARCH_TURING75) ||                              \
    defined(KOKKOS_ARCH_BLACKWELL120)
inline constexpr bool device_fp64_weak = true;
#else
inline constexpr bool device_fp64_weak = false;
#endif

inline constexpr int max_l_ao = 4;  // g; raise with the generated tables
inline constexpr int max_l_aux = 6; // i
inline constexpr double two_pi_5_2 = 34.98683665524972497; // 2 pi^(5/2)

// 1/sqrt(x) in float to a few ulp, without the IEEE divide's slow path.
KOKKOS_FORCEINLINE_FUNCTION float fast_rsqrt(float x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return rsqrtf(x);
#else
  return 1.0f / std::sqrt(x);
#endif
}

} // namespace kint

namespace kint {
// True for the host SIMD vector type (kint/core/simd.h): kernels templated
// on the number type then evaluate special functions lane by lane.
template <typename T> inline constexpr bool is_lanes_v = false;
// The scalar of a number type: T itself, or a SIMD type's element.
template <typename T> struct scalar_type {
  using type = T;
};
template <typename T> using scalar_type_t = typename scalar_type<T>::type;
} // namespace kint

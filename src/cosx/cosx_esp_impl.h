#pragma once
// The ESP launch body, included only by the generated per-class TUs.
#include "core/env.h"
#include "cosx/kernels_cosx.h"
#if !KINT_DEVICE
#include "cosx/kernels_cosx_simd.h"
#include <cstdlib>
#endif

namespace kint::detail {

template <int LA, int LB, typename T, bool PURE, PotAlgo ALGO, int ND>
void run_cosx_esp_nd(const CosxEspLaunch &a, int ngroup) {
  using K = CosxEspKernel<LA, LB, T, PURE, ALGO, ND>;
  K k;
  k.cd = a.cd;
  k.gd = a.gd;
  k.first_bf = a.first_bf;
  k.centers = a.centers;
  if constexpr (std::is_same_v<T, float>) {
    k.boys_table = a.boys_f32;
    k.rys_table = a.rys_f32;
  } else {
    k.boys_table = a.boys_f64;
    k.rys_table = a.rys_f64;
  }
  k.maxF = a.maxF;
  k.nF = a.nF;
  k.sel = a.sel;
  k.F = static_cast<const T *>(a.F);
  k.G = static_cast<T *>(a.G);
  k.nbf = a.nbf;
  k.nshell = a.nshell;
  k.b0 = a.b0;
  k.g0 = a.g0;
  k.ld = a.ld;
  k.ldf = a.ldf < 0 ? a.ld : a.ldf;
  k.fp = a.fp;
  k.product = a.product;
  k.fstride = a.fstride;
  k.gstride = a.gstride;
  k.ngroup = ngroup;
  k.thr = a.thr;
  k.omega2 = a.omega2;
  k.order = a.order;
  k.work = a.work;
  k.nslab = a.nslab;
  const int ntiles = (a.cd.npairs + K::TILE - 1) / K::TILE;
  k.nseg = Kokkos::min(a.nslab, ntiles);
  k.slab = a.slab;
#if !KINT_DEVICE
  if constexpr (ND == 1)
    if (host_simd() && ngroup == 1) {
      CosxEspSimdKernel<LA, LB, T, PURE, ALGO> ks{k};
      Kokkos::parallel_for("kint::cosx::esp_simd",
                           Range<Kokkos::Schedule<Kokkos::Dynamic>>(0, a.nb * k.nseg), ks);
      return;
    }
#endif
  // Cap registers on low-L fp32 CUDA kernels to double SM occupancy (from 33%
  // to 67% on Ada/Ampere) while keeping shared memory (TILE=512 -> 8 KB) well
  // under 48 KB/SM.
#if defined(KOKKOS_ENABLE_CUDA)
  if constexpr (LB == 0 && LA <= 2 && ND == 1 && std::is_same_v<T, float>) {
    const int team = Kokkos::min(128, (a.max_batch + 31) / 32 * 32);
    Kokkos::parallel_for("kint::cosx::esp",
                         Kokkos::TeamPolicy<ExecSpace, Kokkos::LaunchBounds<256, 4>>(
                             a.nb * k.nseg * ngroup, team)
                             .set_scratch_size(0, Kokkos::PerTeam(K::scratch_bytes())),
                         k);
  } else if constexpr (LA == 0 && LB == 0 && ND == 2 && std::is_same_v<T, float>) {
    const int team = Kokkos::min(128, (a.max_batch + 31) / 32 * 32);
    Kokkos::parallel_for("kint::cosx::esp",
                         Kokkos::TeamPolicy<ExecSpace, Kokkos::LaunchBounds<256, 4>>(
                             a.nb * k.nseg * ngroup, team)
                             .set_scratch_size(0, Kokkos::PerTeam(K::scratch_bytes())),
                         k);
  } else if constexpr (((LA == 1 && LB <= 1) || (LA == 2 && LB == 0)) &&
                       (ND == 1 || ND == 2) && std::is_same_v<T, float>) {
    const int team = Kokkos::min(128, (a.max_batch + 31) / 32 * 32);
    Kokkos::parallel_for("kint::cosx::esp",
                         Kokkos::TeamPolicy<ExecSpace, Kokkos::LaunchBounds<256, 3>>(
                             a.nb * k.nseg * ngroup, team)
                             .set_scratch_size(0, Kokkos::PerTeam(K::scratch_bytes())),
                         k);
  } else {
    constexpr int TMAX = 256;
    const int team = Kokkos::min(TMAX, (a.max_batch + 31) / 32 * 32);
    Kokkos::parallel_for("kint::cosx::esp",
                         Teams<TMAX>(a.nb * k.nseg * ngroup, team)
                             .set_scratch_size(0, Kokkos::PerTeam(K::scratch_bytes())),
                         k);
  }
#else
  // the team strides over a batch's points: at most 256 threads, so the
  // launch bounds give each up to 512 registers on HIP
  constexpr int TMAX = 256;
  const int team = !device_build ? 1 : Kokkos::min(TMAX, (a.max_batch + 31) / 32 * 32);
  Kokkos::parallel_for(
      "kint::cosx::esp",
      Teams<TMAX>(a.nb * k.nseg * ngroup, team)
          .set_scratch_size(0, Kokkos::PerTeam(K::scratch_bytes())),
      k);
#endif
}

// Several F columns (non-Rys classes): groups of COSX_ND per integral, then
// the rest one per group, each launch's groups side by side in its league.
template <int LA, int LB, typename T, bool PURE, PotAlgo ALGO>
void run_cosx_esp_algo(const CosxEspLaunch &a) {
  if constexpr (ALGO != PotAlgo::Rys && COSX_ND > 1) {
    if (a.nd == 2) {
      run_cosx_esp_nd<LA, LB, T, PURE, ALGO, 2>(a, 1);
      return;
    }
    const int ng = a.nd / COSX_ND, rest = a.nd - ng * COSX_ND;
    if (ng > 0)
      run_cosx_esp_nd<LA, LB, T, PURE, ALGO, COSX_ND>(a, ng);
    if (rest > 0) {
      CosxEspLaunch b = a;
      b.F = static_cast<const T *>(a.F) + size_t(ng) * COSX_ND * a.fstride;
      b.G = static_cast<T *>(a.G) + size_t(ng) * COSX_ND * a.gstride;
      if (rest == 2)
        run_cosx_esp_nd<LA, LB, T, PURE, ALGO, 2>(b, 1);
      else
        run_cosx_esp_nd<LA, LB, T, PURE, ALGO, 1>(b, rest);
    }
  } else {
    run_cosx_esp_nd<LA, LB, T, PURE, ALGO, 1>(a, a.nd);
  }
}

template <int LA, int LB, typename T, bool PURE> void run_cosx_esp(const CosxEspLaunch &a) {
  dispatch_potential<LA, LB>(
      a.algo, [&](auto A) { run_cosx_esp_algo<LA, LB, T, PURE, decltype(A)::value>(a); });
}

} // namespace kint::detail

#define KINT_INSTANTIATE_COSX_ESP(LA, LB, T, PURE)                                                 \
  template void run_cosx_esp<LA, LB, T, PURE>(const CosxEspLaunch &);

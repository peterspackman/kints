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
void run_cosx_esp_nd(const CosxEspLaunch &a) {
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
  k.nshell = a.nshell;
  k.b0 = a.b0;
  k.g0 = a.g0;
  k.ld = a.ld;
  k.ldf = a.ldf < 0 ? a.ld : a.ldf;
  k.fstride = a.fstride;
  k.gstride = a.gstride;
  k.thr = a.thr;
  k.omega2 = a.omega2;
  k.order = a.order;
  k.work = a.work;
  k.nslab = a.nslab;
  const int ntiles = (a.cd.npairs + K::TILE - 1) / K::TILE;
  k.nseg = Kokkos::min(a.nslab, ntiles);
  k.slab = a.slab;
#if !KINT_DEVICE
  if (host_simd()) {
    CosxEspSimdKernel<LA, LB, T, PURE, ALGO> ks{k, a.boys_f64, a.rys_f64};
    Kokkos::parallel_for("kint::cosx::esp_simd",
                         Range<Kokkos::Schedule<Kokkos::Dynamic>>(0, a.nb * k.nseg), ks);
    return;
  }
#endif
  // the team strides over a batch's points: at most 256 threads, so the
  // launch bounds give each up to 512 registers on HIP
  constexpr int TMAX = 256;
  const int team = !device_build ? 1 : Kokkos::min(TMAX, (a.max_batch + 31) / 32 * 32);
  Kokkos::parallel_for(
      "kint::cosx::esp",
      Teams<TMAX>(a.nb * k.nseg, team).set_scratch_size(0, Kokkos::PerTeam(K::scratch_bytes())), k);
}

// Several F columns (fp32, non-Rys): groups of COSX_ND per integral, then
// one at a time.
template <int LA, int LB, typename T, bool PURE, PotAlgo ALGO>
void run_cosx_esp_algo(const CosxEspLaunch &a) {
  if constexpr (std::is_same_v<T, float> && ALGO != PotAlgo::Rys) {
    int d = 0;
    for (; d + COSX_ND <= a.nd; d += COSX_ND) {
      CosxEspLaunch b = a;
      b.F = static_cast<const T *>(a.F) + d * a.fstride;
      b.G = static_cast<T *>(a.G) + d * a.gstride;
      run_cosx_esp_nd<LA, LB, T, PURE, ALGO, COSX_ND>(b);
    }
    for (; d < a.nd; ++d) {
      CosxEspLaunch b = a;
      b.F = static_cast<const T *>(a.F) + d * a.fstride;
      b.G = static_cast<T *>(a.G) + d * a.gstride;
      run_cosx_esp_nd<LA, LB, T, PURE, ALGO, 1>(b);
    }
  } else {
    run_cosx_esp_nd<LA, LB, T, PURE, ALGO, 1>(a);
  }
}

template <int LA, int LB, typename T, bool PURE> void run_cosx_esp(const CosxEspLaunch &a) {
  dispatch_potential<LA, LB>(
      a.algo, [&](auto A) { run_cosx_esp_algo<LA, LB, T, PURE, decltype(A)::value>(a); });
}

} // namespace kint::detail

#define KINT_INSTANTIATE_COSX_ESP(LA, LB, T, PURE)                                                 \
  template void run_cosx_esp<LA, LB, T, PURE>(const CosxEspLaunch &);

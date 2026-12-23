#pragma once
// Basis functions on grid points (COSX).
#include <kint/basis.h>
#include <kint/core/spherical.h>
#if !KINT_DEVICE
#include <kint/core/simd.h>
#endif

namespace kint::detail {

// Values of every shell's functions at the chunk's points, times sqrt(w):
// X[g + ld f] for points g in [g0, g0 + np).
struct CollocationKernel {
  Basis::Device bs;
  bool pure;
  Kokkos::View<const double *[4], Kokkos::LayoutRight, MemSpace> pts;
  int g0, np, ld;
  double *X;

  template <int L>
  KINT_FN void shell(int g, int s, double dx, double dy, double dz, double rad) const {
    double cart[ncart(L)];
#pragma unroll
    for (int k = 0; k < ncart(L); ++k) {
      const auto p = cart_powers(L, k);
      double v = rad;
      for (int i = 0; i < p.x; ++i)
        v *= dx;
      for (int i = 0; i < p.y; ++i)
        v *= dy;
      for (int i = 0; i < p.z; ++i)
        v *= dz;
      cart[k] = v;
    }
    double *out = X + g + size_t(ld) * bs.first_bf(s);
    to_shell_functions<L>(
        pure, [&](int k) { return cart[k]; }, [&](int m, double v) { out[size_t(ld) * m] = v; });
  }

  KINT_FN void operator()(const int g, const int s) const {
    const int gp = g0 + g;
    const double dx = pts(gp, 0) - bs.center(s, 0), dy = pts(gp, 1) - bs.center(s, 1),
                 dz = pts(gp, 2) - bs.center(s, 2);
    const double r2 = dx * dx + dy * dy + dz * dz;
    double rad = 0;
    const int p0 = bs.first_prim(s);
    for (int p = p0; p < p0 + bs.nprim(s); ++p) {
      const double e = bs.exponent(p) * r2;
      if (e < 46.0)
        rad += bs.coefficient(p) * Kokkos::exp(-e);
    }
    const int l = bs.l(s);
    if (rad == 0.0) {
      const int nf = nbf_shell(l, pure);
      double *out = X + g + size_t(ld) * bs.first_bf(s);
      for (int m = 0; m < nf; ++m)
        out[size_t(ld) * m] = 0.0;
      return;
    }
    rad *= Kokkos::sqrt(Kokkos::fabs(pts(gp, 3)));
    switch (l) {
    case 0:
      shell<0>(g, s, dx, dy, dz, rad);
      break;
    case 1:
      shell<1>(g, s, dx, dy, dz, rad);
      break;
    case 2:
      shell<2>(g, s, dx, dy, dz, rad);
      break;
    case 3:
      shell<3>(g, s, dx, dy, dz, rad);
      break;
    case 4:
      shell<4>(g, s, dx, dy, dz, rad);
      break;
    default:
      break;
    }
  }
};

#if !KINT_DEVICE
// Host SIMD collocation (COSX): evaluates simd::W consecutive grid points per
// shell in tiles of TILE points, skipping all-zero blocks before exp/sqrt.
struct CollocationSimdKernel {
  static constexpr int W = simd::W;
  static constexpr int TILE = 64;
  Basis::Device bs;
  bool pure;
  Kokkos::View<const double *[4], Kokkos::LayoutRight, MemSpace> pts;
  int g0, np, ntiles, ld;
  double *X;

  static void store_lanes(double *dst, simd::vd v, int len) {
    if (len == W) {
      std::memcpy(dst, &v.v, sizeof(v.v));
      return;
    }
    for (int j = 0; j < len; ++j)
      dst[j] = v[j];
  }

  template <int L, bool PURE>
  void shell(int off, int len, int s, simd::vd dx, simd::vd dy, simd::vd dz, simd::vd rad) const {
    using vd = simd::vd;
    constexpr int NC = ncart(L);
    vd cart[NC];
    for (int k = 0; k < NC; ++k) {
      const auto p = cart_powers(L, k);
      vd v = rad;
      for (int i = 0; i < p.x; ++i)
        v *= dx;
      for (int i = 0; i < p.y; ++i)
        v *= dy;
      for (int i = 0; i < p.z; ++i)
        v *= dz;
      cart[k] = v;
    }
    double *out = X + off + size_t(ld) * bs.first_bf(s);
    if constexpr (PURE) {
      generated::SphTransform<L>::apply(
          [&](int k) { return cart[k]; },
          [&](int m, vd v) { store_lanes(out + size_t(ld) * m, v, len); });
    } else {
      for (int k = 0; k < NC; ++k)
        store_lanes(out + size_t(ld) * k, cart[k], len);
    }
  }

  template <int L>
  void dispatch_pure(int off, int len, int s, simd::vd dx, simd::vd dy, simd::vd dz,
                     simd::vd rad) const {
    if (pure)
      shell<L, true>(off, len, s, dx, dy, dz, rad);
    else
      shell<L, false>(off, len, s, dx, dy, dz, rad);
  }

  void operator()(const int idx) const {
    using vd = simd::vd;
    const int s = idx / ntiles, tile = idx % ntiles;
    const int l = bs.l(s), nf = nbf_shell(l, pure), f0 = bs.first_bf(s);
    const int p0 = bs.first_prim(s), np_s = bs.nprim(s);
    const double cx = bs.center(s, 0), cy = bs.center(s, 1), cz = bs.center(s, 2);
    const int tg0 = tile * TILE, tg1 = tg0 + TILE < np ? tg0 + TILE : np;
    for (int off = tg0; off < tg1; off += W) {
      const int len = off + W <= tg1 ? W : tg1 - off;
      vd dx, dy, dz, w;
      for (int j = 0; j < W; ++j) {
        const int gp = g0 + off + (j < len ? j : 0);
        dx.set(j, pts(gp, 0) - cx);
        dy.set(j, pts(gp, 1) - cy);
        dz.set(j, pts(gp, 2) - cz);
        w.set(j, std::fabs(pts(gp, 3)));
      }
      const vd r2 = dx * dx + dy * dy + dz * dz;
      vd rad(0.0);
      bool any = false;
      for (int p = p0; p < p0 + np_s; ++p) {
        const vd e = bs.exponent(p) * r2;
        const auto m = e < vd(46.0);
        if (simd::none(m))
          continue;
        any = true;
        rad += simd::select(m, bs.coefficient(p) * simd::exp(-e), vd(0.0));
      }
      if (!any) {
        double *out = X + off + size_t(ld) * f0;
        for (int m = 0; m < nf; ++m)
          for (int j = 0; j < len; ++j)
            out[size_t(ld) * m + j] = 0.0;
        continue;
      }
      rad *= simd::sqrt(w);
      switch (l) {
      case 0:
        dispatch_pure<0>(off, len, s, dx, dy, dz, rad);
        break;
      case 1:
        dispatch_pure<1>(off, len, s, dx, dy, dz, rad);
        break;
      case 2:
        dispatch_pure<2>(off, len, s, dx, dy, dz, rad);
        break;
      case 3:
        dispatch_pure<3>(off, len, s, dx, dy, dz, rad);
        break;
      case 4:
        dispatch_pure<4>(off, len, s, dx, dy, dz, rad);
        break;
      default:
        break;
      }
    }
  }
};
#endif

// Largest |F| over each batch of the chunk for each shell.
template <typename T> struct BatchShellMaxKernel {
  Basis::Device bs;
  bool pure;
  Kokkos::View<const int *, MemSpace> bo; // grid batch offsets
  int b0, g0, ld, nshell;
  const T *F;
  float *out; // [nbatch_chunk][nshell]
  KINT_FN void operator()(const int b, const int s) const {
    const int f0 = bs.first_bf(s), nf = nbf_shell(bs.l(s), pure);
    const int s0 = bo(b0 + b) - g0, e0 = bo(b0 + b + 1) - g0;
    T m = 0;
    for (int f = f0; f < f0 + nf; ++f)
      for (int g = s0; g < e0; ++g)
        m = Kokkos::fmax(m, Kokkos::fabs(F[g + size_t(ld) * f]));
    out[size_t(b) * nshell + s] = float(m);
  }
};

// The 2-norm of F over each (batch, shell): its points and functions.
template <typename T> struct BatchShellNormKernel {
  Basis::Device bs;
  bool pure;
  Kokkos::View<const int *, MemSpace> bo; // grid batch offsets
  int b0, g0, ld, nshell;
  const T *F;
  float *out; // [nbatch_chunk][nshell]
  KINT_FN void operator()(const int b, const int s) const {
    const int f0 = bs.first_bf(s), nf = nbf_shell(bs.l(s), pure);
    const int s0 = bo(b0 + b) - g0, e0 = bo(b0 + b + 1) - g0;
    double m = 0;
    for (int f = f0; f < f0 + nf; ++f)
      for (int g = s0; g < e0; ++g) {
        const double v = F[g + size_t(ld) * f];
        m += v * v;
      }
    // rounded up, as a bound
    out[size_t(b) * nshell + s] = float(Kokkos::sqrt(m) * (1.0 + 1e-6));
  }
};

} // namespace kint::detail

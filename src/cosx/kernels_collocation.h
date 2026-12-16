#pragma once
// Basis functions on grid points (COSX).
#include <kint/basis.h>
#include <kint/core/spherical.h>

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
    const double sw = Kokkos::sqrt(Kokkos::fabs(pts(gp, 3)));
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
    rad *= sw;
    switch (bs.l(s)) {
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

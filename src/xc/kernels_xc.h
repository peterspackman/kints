#pragma once
// Kernels of the XC potential build (xc.cpp): basis values on a chunk of grid
// points for the chunk's own list of shells, densities from F = X D, and the
// weighted potential factors W with V = X^T W.
#include <kint/basis.h>
#include <kint/core/spherical.h>
#if !KINT_DEVICE
#include <kint/core/simd.h>
#endif
#include <type_traits>

namespace kint::detail::xc {

// phi and its derivatives to order DERIV of the chunk's shells at its
// points: X[q blk + g + ld f] for q = value, d/dx, d/dy, d/dz, then the six
// second derivatives xx, xy, xz, yy, yz, zz, and f the chunk-local function
// index. The XC build stacks them (blk = np,
// ld = nq np), so [X; dX] is one nq np x nf matrix. T: X's type and the
// arithmetic's, but for the displacements and exponents' arguments.
template <int DERIV, typename T = double> struct Collocation {
  static constexpr int NQ = DERIV == 0 ? 1 : DERIV == 1 ? 4 : DERIV == 2 ? 10 : 20;
  Basis::Device bs;
  bool pure;
  const double *pts; // x, y, z, w per point, from the chunk's first
  const int *shell;  // the chunk's shells
  const int *first;  // their first chunk-local function
  int ld;
  size_t blk;
  T *X;

  // q = 0: phi; 1-3: d/dx, d/dy, d/dz; 4-9: xx, xy, xz, yy, yz, zz; 10-19:
  // xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz
  template <int L>
  KINT_FN void shell_values(int g, int col, const T *dd, T R, T dR, T ddR, T dddR) const {
    constexpr int NC = ncart(L);
    T c[NQ][NC];
#pragma unroll
    for (int k = 0; k < NC; ++k) {
      const auto pw = cart_powers(L, k);
      const int e[3] = {pw.x, pw.y, pw.z};
      T m[3][4]; // per axis: x^n, n x^(n-1), n (n-1) x^(n-2), n (n-1) (n-2) x^(n-3)
      for (int d = 0; d < 3; ++d) {
        T xn = 1, xn1 = 0, xn2 = 0, xn3 = 0;
        for (int i = 0; i < e[d]; ++i) {
          xn3 = xn2;
          xn2 = xn1;
          xn1 = xn;
          xn *= dd[d];
        }
        m[d][0] = xn;
        m[d][1] = e[d] * xn1;
        m[d][2] = e[d] * (e[d] - 1) * xn2;
        m[d][3] = e[d] * (e[d] - 1) * (e[d] - 2) * xn3;
      }
      const T P = m[0][0] * m[1][0] * m[2][0];
      c[0][k] = P * R;
      if constexpr (DERIV >= 1) {
        T Pd[3];
        for (int d = 0; d < 3; ++d) {
          const int e1 = (d + 1) % 3, e2 = (d + 2) % 3;
          Pd[d] = m[d][1] * m[e1][0] * m[e2][0];
          c[1 + d][k] = Pd[d] * R + P * dd[d] * dR;
        }
        if constexpr (DERIV >= 2) {
          // phi_ij = P_ij R + (P_i x_j + P_j x_i) dR + P (x_i x_j ddR + delta_ij dR)
          constexpr int I[6] = {0, 0, 0, 1, 1, 2}, J[6] = {0, 1, 2, 1, 2, 2};
          for (int h = 0; h < 6; ++h) {
            const int i = I[h], j = J[h];
            T Pij;
            if (i == j) {
              const int e1 = (i + 1) % 3, e2 = (i + 2) % 3;
              Pij = m[i][2] * m[e1][0] * m[e2][0];
            } else {
              const int o = 3 - i - j;
              Pij = m[i][1] * m[j][1] * m[o][0];
            }
            c[4 + h][k] = Pij * R + (Pd[i] * dd[j] + Pd[j] * dd[i]) * dR +
                          P * (dd[i] * dd[j] * ddR + (i == j ? dR : T(0)));
          }
          if constexpr (DERIV >= 3) {
            // Leibniz over the monomial P and the radial factor: per
            // multi-index alpha, sum_beta C(alpha, beta) P_beta R_(alpha - beta),
            // R_i = x_i dR, R_ij = x_i x_j ddR + delta_ij dR,
            // R_ijk = x_i x_j x_k dddR + (delta_ij x_k + delta_ik x_j + delta_jk x_i) ddR
            constexpr int A3[10][3] = {{3, 0, 0}, {2, 1, 0}, {2, 0, 1}, {1, 2, 0}, {1, 1, 1},
                                       {1, 0, 2}, {0, 3, 0}, {0, 2, 1}, {0, 1, 2}, {0, 0, 3}};
            constexpr int binom[4][4] = {{1, 0, 0, 0}, {1, 1, 0, 0}, {1, 2, 1, 0}, {1, 3, 3, 1}};
            auto radial = [&](int gx, int gy, int gz) -> T {
              int idx[3], n = 0;
              for (int r = 0; r < gx; ++r)
                idx[n++] = 0;
              for (int r = 0; r < gy; ++r)
                idx[n++] = 1;
              for (int r = 0; r < gz; ++r)
                idx[n++] = 2;
              if (n == 0)
                return R;
              if (n == 1)
                return dd[idx[0]] * dR;
              if (n == 2)
                return dd[idx[0]] * dd[idx[1]] * ddR + (idx[0] == idx[1] ? dR : T(0));
              return dd[idx[0]] * dd[idx[1]] * dd[idx[2]] * dddR +
                     ((idx[0] == idx[1] ? dd[idx[2]] : T(0)) +
                      (idx[0] == idx[2] ? dd[idx[1]] : T(0)) +
                      (idx[1] == idx[2] ? dd[idx[0]] : T(0))) *
                         ddR;
            };
            for (int h = 0; h < 10; ++h) {
              T v = 0;
              for (int bx = 0; bx <= A3[h][0]; ++bx)
                for (int by = 0; by <= A3[h][1]; ++by)
                  for (int bz = 0; bz <= A3[h][2]; ++bz) {
                    const T cb = T(binom[A3[h][0]][bx] * binom[A3[h][1]][by] *
                                   binom[A3[h][2]][bz]);
                    v += cb * m[0][bx] * m[1][by] * m[2][bz] *
                         radial(A3[h][0] - bx, A3[h][1] - by, A3[h][2] - bz);
                  }
              c[10 + h][k] = v;
            }
          }
        }
      }
    }
    const size_t base = g + size_t(ld) * col;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
      T *o = X + q * blk + base;
      to_shell_functions<L>(
          pure, [&](int k) { return c[q][k]; }, [&](int f, T v) { o[size_t(ld) * f] = v; });
    }
  }

  KINT_FN void operator()(const int g, const int k) const {
    const int s = shell[k];
    const double dd[3] = {pts[4 * g] - bs.center(s, 0), pts[4 * g + 1] - bs.center(s, 1),
                          pts[4 * g + 2] - bs.center(s, 2)};
    const double r2 = dd[0] * dd[0] + dd[1] * dd[1] + dd[2] * dd[2];
    // radial part R, and its first and second r-derivatives over r
    // (d/dx R = x dR, d2/dx dy R = x y ddR + delta dR). In float, exp runs
    // in float with its argument's rounding corrected to first order, and
    // the products with the coefficient and exponent stay double: rounding
    // either to float would bias every point alike.
    T R = 0, dR = 0, ddR = 0, dddR = 0;
    bool any = false;
    const int p0 = bs.first_prim(s);
    for (int p = p0; p < p0 + bs.nprim(s); ++p) {
      const double a = bs.exponent(p), e = a * r2;
      if (e < 46.0) {
        any = true;
        double t;
        if constexpr (std::is_same_v<T, float>) {
          const float ef = float(e), de = float(e - double(ef));
#if defined(__CUDA_ARCH__)
          t = bs.coefficient(p) * double(__expf(-ef) * (1.0f - de));
#else
          t = bs.coefficient(p) * double(Kokkos::exp(-ef) * (1.0f - de));
#endif
        } else {
          t = bs.coefficient(p) * Kokkos::exp(-e);
        }
        R += T(t);
        dR -= T(2.0 * a * t);
        ddR += T(4.0 * a * a * t);
        if constexpr (DERIV >= 3)
          dddR -= T(8.0 * a * a * a * t);
      }
    }
    const int col = first[k];
    const int l = bs.l(s);
    if (!any) {
      const int nf = nbf_shell(l, pure);
      const size_t base = g + size_t(ld) * col;
#pragma unroll
      for (int q = 0; q < NQ; ++q) {
        T *o = X + q * blk + base;
        for (int f = 0; f < nf; ++f)
          o[size_t(ld) * f] = T(0);
      }
      return;
    }
    const T ddt[3] = {T(dd[0]), T(dd[1]), T(dd[2])};
    switch (l) {
    case 0:
      shell_values<0>(g, col, ddt, R, dR, ddR, dddR);
      break;
    case 1:
      shell_values<1>(g, col, ddt, R, dR, ddR, dddR);
      break;
    case 2:
      shell_values<2>(g, col, ddt, R, dR, ddR, dddR);
      break;
    case 3:
      shell_values<3>(g, col, ddt, R, dR, ddR, dddR);
      break;
    case 4:
      shell_values<4>(g, col, ddt, R, dR, ddR, dddR);
      break;
    default:
      break;
    }
  }
};

#if !KINT_DEVICE
// Host SIMD collocation (DERIV = 0, 1, 2, 3): processes simd::W consecutive
// grid points per shell in tiles of TILE points so shell metadata is loaded
// once and stores are contiguous unit-stride vectors with zero false sharing.
template <int DERIV, typename T = double> struct CollocationSimd {
  static constexpr int NQ = DERIV == 0 ? 1 : DERIV == 1 ? 4 : DERIV == 2 ? 10 : 20;
  static constexpr int W = simd::W;
  static constexpr int TILE = 64;
  Basis::Device bs;
  bool pure;
  const double *pts;
  const int *shell;
  const int *first;
  int np, ntiles, ld;
  size_t blk;
  T *X;

  static void store_lanes(T *dst, simd::vd v, int len) {
    if constexpr (std::is_same_v<T, double>) {
      if (len == W) {
        std::memcpy(dst, &v.v, sizeof(v.v));
        return;
      }
    }
    for (int j = 0; j < len; ++j)
      dst[j] = T(v[j]);
  }

  template <int L, bool PURE>
  void shell_values(int g0, int len, int col, const simd::vd *dd, simd::vd R, simd::vd dR,
                    simd::vd ddR, simd::vd dddR) const {
    using vd = simd::vd;
    constexpr int NC = ncart(L);
    vd c[NQ][NC];
    for (int k = 0; k < NC; ++k) {
      const auto pw = cart_powers(L, k);
      const int e[3] = {pw.x, pw.y, pw.z};
      vd m[3][4];
      for (int d = 0; d < 3; ++d) {
        vd xn(1.0), xn1(0.0), xn2(0.0), xn3(0.0);
        for (int i = 0; i < e[d]; ++i) {
          xn3 = xn2;
          xn2 = xn1;
          xn1 = xn;
          xn *= dd[d];
        }
        m[d][0] = xn;
        m[d][1] = double(e[d]) * xn1;
        m[d][2] = double(e[d] * (e[d] - 1)) * xn2;
        m[d][3] = double(e[d] * (e[d] - 1) * (e[d] - 2)) * xn3;
      }
      const vd P = m[0][0] * m[1][0] * m[2][0];
      c[0][k] = P * R;
      if constexpr (DERIV >= 1) {
        vd Pd[3];
        for (int d = 0; d < 3; ++d) {
          const int e1 = (d + 1) % 3, e2 = (d + 2) % 3;
          Pd[d] = m[d][1] * m[e1][0] * m[e2][0];
          c[1 + d][k] = Pd[d] * R + P * dd[d] * dR;
        }
        if constexpr (DERIV >= 2) {
          constexpr int I[6] = {0, 0, 0, 1, 1, 2}, J[6] = {0, 1, 2, 1, 2, 2};
          for (int h = 0; h < 6; ++h) {
            const int i = I[h], j = J[h];
            vd Pij;
            if (i == j) {
              const int e1 = (i + 1) % 3, e2 = (i + 2) % 3;
              Pij = m[i][2] * m[e1][0] * m[e2][0];
            } else {
              const int o = 3 - i - j;
              Pij = m[i][1] * m[j][1] * m[o][0];
            }
            c[4 + h][k] = Pij * R + (Pd[i] * dd[j] + Pd[j] * dd[i]) * dR +
                          P * (dd[i] * dd[j] * ddR + (i == j ? dR : vd(0.0)));
          }
          if constexpr (DERIV >= 3) {
            constexpr int A3[10][3] = {{3, 0, 0}, {2, 1, 0}, {2, 0, 1}, {1, 2, 0}, {1, 1, 1},
                                       {1, 0, 2}, {0, 3, 0}, {0, 2, 1}, {0, 1, 2}, {0, 0, 3}};
            constexpr int binom[4][4] = {{1, 0, 0, 0}, {1, 1, 0, 0}, {1, 2, 1, 0}, {1, 3, 3, 1}};
            auto radial = [&](int gx, int gy, int gz) -> vd {
              int idx[3], n = 0;
              for (int r = 0; r < gx; ++r)
                idx[n++] = 0;
              for (int r = 0; r < gy; ++r)
                idx[n++] = 1;
              for (int r = 0; r < gz; ++r)
                idx[n++] = 2;
              if (n == 0)
                return R;
              if (n == 1)
                return dd[idx[0]] * dR;
              if (n == 2)
                return dd[idx[0]] * dd[idx[1]] * ddR + (idx[0] == idx[1] ? dR : vd(0.0));
              return dd[idx[0]] * dd[idx[1]] * dd[idx[2]] * dddR +
                     ((idx[0] == idx[1] ? dd[idx[2]] : vd(0.0)) +
                      (idx[0] == idx[2] ? dd[idx[1]] : vd(0.0)) +
                      (idx[1] == idx[2] ? dd[idx[0]] : vd(0.0))) *
                         ddR;
            };
            for (int h = 0; h < 10; ++h) {
              vd v(0.0);
              for (int bx = 0; bx <= A3[h][0]; ++bx)
                for (int by = 0; by <= A3[h][1]; ++by)
                  for (int bz = 0; bz <= A3[h][2]; ++bz) {
                    const double cb =
                        double(binom[A3[h][0]][bx] * binom[A3[h][1]][by] * binom[A3[h][2]][bz]);
                    v += (cb * m[0][bx] * m[1][by] * m[2][bz]) *
                         radial(A3[h][0] - bx, A3[h][1] - by, A3[h][2] - bz);
                  }
              c[10 + h][k] = v;
            }
          }
        }
      }
    }
    const size_t base = g0 + size_t(ld) * col;
    for (int q = 0; q < NQ; ++q) {
      T *o = X + q * blk + base;
      if constexpr (PURE) {
        generated::SphTransform<L>::apply(
            [&](int k) { return c[q][k]; },
            [&](int f, vd v) { store_lanes(o + size_t(ld) * f, v, len); });
      } else {
        for (int k = 0; k < NC; ++k)
          store_lanes(o + size_t(ld) * k, c[q][k], len);
      }
    }
  }

  template <int L>
  void dispatch_pure(int g0, int len, int col, const simd::vd *dd, simd::vd R, simd::vd dR,
                     simd::vd ddR, simd::vd dddR) const {
    if (pure)
      shell_values<L, true>(g0, len, col, dd, R, dR, ddR, dddR);
    else
      shell_values<L, false>(g0, len, col, dd, R, dR, ddR, dddR);
  }

  void operator()(const int idx) const {
    using vd = simd::vd;
    const int k = idx / ntiles, tile = idx % ntiles;
    const int s = shell[k], col = first[k], l = bs.l(s);
    const int nf = nbf_shell(l, pure);
    const int p0 = bs.first_prim(s), np_s = bs.nprim(s);
    const double cx = bs.center(s, 0), cy = bs.center(s, 1), cz = bs.center(s, 2);
    const int tg0 = tile * TILE, tg1 = tg0 + TILE < np ? tg0 + TILE : np;
    for (int g0 = tg0; g0 < tg1; g0 += W) {
      const int len = g0 + W <= tg1 ? W : tg1 - g0;
      vd dd[3];
      for (int j = 0; j < W; ++j) {
        const int g = g0 + (j < len ? j : 0);
        dd[0].set(j, pts[4 * size_t(g)] - cx);
        dd[1].set(j, pts[4 * size_t(g) + 1] - cy);
        dd[2].set(j, pts[4 * size_t(g) + 2] - cz);
      }
      const vd r2 = dd[0] * dd[0] + dd[1] * dd[1] + dd[2] * dd[2];
      vd R(0.0), dR(0.0), ddR(0.0), dddR(0.0);
      bool any = false;
      for (int p = p0; p < p0 + np_s; ++p) {
        const double a = bs.exponent(p);
        const vd e = a * r2;
        const auto m = e < vd(46.0);
        if (simd::none(m))
          continue;
        any = true;
        const vd t = simd::select(m, bs.coefficient(p) * simd::exp(-e), vd(0.0));
        R += t;
        if constexpr (DERIV >= 1)
          dR -= (2.0 * a) * t;
        if constexpr (DERIV >= 2)
          ddR += (4.0 * a * a) * t;
        if constexpr (DERIV >= 3)
          dddR -= (8.0 * a * a * a) * t;
      }
      if (!any) {
        const size_t base = g0 + size_t(ld) * col;
        for (int q = 0; q < NQ; ++q) {
          T *o = X + q * blk + base;
          for (int f = 0; f < nf; ++f)
            for (int j = 0; j < len; ++j)
              o[size_t(ld) * f + j] = T(0);
        }
        continue;
      }
      switch (l) {
      case 0:
        dispatch_pure<0>(g0, len, col, dd, R, dR, ddR, dddR);
        break;
      case 1:
        dispatch_pure<1>(g0, len, col, dd, R, dR, ddR, dddR);
        break;
      case 2:
        dispatch_pure<2>(g0, len, col, dd, R, dR, ddR, dddR);
        break;
      case 3:
        dispatch_pure<3>(g0, len, col, dd, R, dR, ddR, dddR);
        break;
      case 4:
        dispatch_pure<4>(g0, len, col, dd, R, dR, ddR, dddR);
        break;
      default:
        break;
      }
    }
  }
};
#endif

// Kernel families: K = 0 LDA, 1 GGA, 2 meta-GGA.

// Writes rho_s, sigma, grad rho_s and tau_s of point g from its sums acc[s] =
// (rho_s, grad rho_s / 2, 2 tau_s), in libxc's layout (rho[ns g + s],
// sigma[3 g + (aa, ab, bb)] or sigma[g], tau[ns g + s]) and
// grad[(3 s + d) np + g].
struct DensityOut {
  int np, ns;
  double *rho, *sigma, *grad, *tau;

  template <int NV> KINT_FN void finish(int g, const double (&acc)[2][NV]) const {
    double gr[2][3] = {{0, 0, 0}, {0, 0, 0}};
    for (int s = 0; s < ns; ++s) {
      rho[size_t(ns) * g + s] = acc[s][0];
      if constexpr (NV >= 4)
        for (int d = 0; d < 3; ++d) {
          gr[s][d] = 2.0 * acc[s][1 + d];
          grad[size_t(3 * s + d) * np + g] = gr[s][d];
        }
      if constexpr (NV == 5)
        tau[size_t(ns) * g + s] = 0.5 * acc[s][4];
    }
    if constexpr (NV >= 4) {
      auto dot = [&](int a, int b) {
        return gr[a][0] * gr[b][0] + gr[a][1] * gr[b][1] + gr[a][2] * gr[b][2];
      };
      if (ns == 1) {
        sigma[g] = dot(0, 0);
      } else {
        sigma[3 * size_t(g)] = dot(0, 0);
        sigma[3 * size_t(g) + 1] = dot(0, 1);
        sigma[3 * size_t(g) + 2] = dot(1, 1);
      }
    }
  }
};

// From F = X D_s, or for a meta-GGA F = [X; dX] D_s (F_s at column block s,
// F[q np + g + ldf f]):
//   rho_s = sum_f X_f F_f,  grad rho_s = 2 sum_f dX_f F_f,
//   tau_s = 1/2 sum_f dX_f . (dX D_s)_f
// with X stacked as in Collocation: X[q np + g + ldx f]. T: X's and F's
// type (sums in double).
template <int K, typename T = double> struct Density {
  static constexpr int NV = K == 0 ? 1 : K == 1 ? 4 : 5; // rho, grad / 2, 2 tau
  const T *X, *F;
  int ldx, ldf, nf;
  DensityOut out;

  // sums over the functions f0, f0 + step, ... of point g into acc[s][v]
  KINT_FN void partial(int g, int f0, int step, double (&acc)[2][NV]) const {
    const int np = out.np;
    for (int s = 0; s < out.ns; ++s) {
      const T *Fs = F + size_t(ldf) * nf * s;
      double a[NV] = {};
      for (int f = f0; f < nf; f += step) {
        const T *x = X + g + size_t(ldx) * f;
        const T *fv = Fs + g + size_t(ldf) * f;
        const double v = fv[0];
        a[0] += double(x[0]) * v;
        if constexpr (K >= 1)
          for (int d = 0; d < 3; ++d)
            a[1 + d] += double(x[(1 + d) * np]) * v;
        if constexpr (K == 2)
          for (int d = 0; d < 3; ++d)
            a[4] += double(x[(1 + d) * np]) * double(fv[(1 + d) * np]);
      }
      for (int v = 0; v < NV; ++v)
        acc[s][v] = a[v];
    }
  }

  KINT_FN void operator()(const int g) const {
    double acc[2][NV] = {};
    partial(g, 0, 1, acc);
    out.finish(g, acc);
  }
};

// From a factored density D_s = L_s L_s^T and Y = [X; dX] L (Y[q np + g +
// ldy k], spin s owning the columns [k0_s, k1_s)):
//   rho_s = sum_k Y_k^2,  grad rho_s = 2 sum_k Y_k dY_k,
//   tau_s = 1/2 sum_k |dY_k|^2
template <int K, typename T = double> struct DensityFactored {
  static constexpr int NV = K == 0 ? 1 : K == 1 ? 4 : 5;
  const T *Y;
  int ldy, k1a, R; // spin a: [0, k1a), spin b: [k1a, R)
  DensityOut out;

  KINT_FN void partial(int g, int j0, int step, double (&acc)[2][NV]) const {
    const int np = out.np;
    for (int s = 0; s < out.ns; ++s) {
      const int kb = s == 0 ? 0 : k1a, ke = s == 0 ? (out.ns == 1 ? R : k1a) : R;
      double a[NV] = {};
      for (int k = kb + j0; k < ke; k += step) {
        const T *y = Y + g + size_t(ldy) * k;
        const double v = y[0];
        a[0] += v * v;
        if constexpr (K >= 1)
          for (int d = 0; d < 3; ++d)
            a[1 + d] += double(y[(1 + d) * np]) * v;
        if constexpr (K == 2)
          for (int d = 0; d < 3; ++d) {
            const double t = y[(1 + d) * np];
            a[4] += t * t;
          }
      }
      for (int v = 0; v < NV; ++v)
        acc[s][v] = a[v];
    }
  }

  KINT_FN void operator()(const int g) const {
    double acc[2][NV] = {};
    partial(g, 0, 1, acc);
    out.finish(g, acc);
  }
};

// Either density with a team per P points: S groups of P threads split the
// sum, and their partial sums are added in group order. NS specializes the
// spin count (1 or 2) so unpolarized halves shared-memory usage and doubles
// occupancy on GPUs.
template <typename Dk, int NS = 2> struct DensityTeams {
  static constexpr int P = 32, S = 8;
  static constexpr int NV = Dk::NV;
  using Policy = Teams<P * S>;
  using Member = typename Policy::member_type;
  Dk d;
  KINT_FN static constexpr size_t scratch() { return size_t(S) * P * NS * NV * sizeof(double); }

  KINT_FN void operator()(const Member &m) const {
    const int lane = m.team_rank() % P, sub = m.team_rank() / P;
    const int g = m.league_rank() * P + lane;
    double *sc = static_cast<double *>(m.team_scratch(0).get_shmem(scratch()));
    double acc[2][NV] = {};
    if (g < d.out.np)
      d.partial(g, sub, S, acc);
#pragma unroll
    for (int s = 0; s < NS; ++s)
#pragma unroll
      for (int v = 0; v < NV; ++v)
        sc[((sub * NS + s) * NV + v) * P + lane] = acc[s][v];
    m.team_barrier();
    if (sub == 0 && g < d.out.np) {
      for (int q = 1; q < S; ++q)
#pragma unroll
        for (int s = 0; s < NS; ++s)
#pragma unroll
          for (int v = 0; v < NV; ++v)
            acc[s][v] += sc[((q * NS + s) * NV + v) * P + lane];
      d.out.finish(g, acc);
    }
  }
};

#if !KINT_DEVICE
// Cache-blocked host density kernels: process B consecutive points per task
// with f outer and j inner so every read from X and F is unit-stride and
// auto-vectorizes across AVX-512 lanes.
template <int K, typename T = double> struct DensityBlocked {
  static constexpr int NV = K == 0 ? 1 : K == 1 ? 4 : 5;
  static constexpr int B = 64;
  const T *X, *F;
  int ldx, ldf, nf;
  DensityOut out;

  void operator()(const int blk) const {
    const int np = out.np, ns = out.ns;
    const int g0 = blk * B, len = g0 + B <= np ? B : np - g0;
    double acc[2][NV][B];
    for (int s = 0; s < ns; ++s)
      for (int v = 0; v < NV; ++v)
        for (int j = 0; j < len; ++j)
          acc[s][v][j] = 0.0;
    for (int s = 0; s < ns; ++s) {
      const T *Fs = F + size_t(ldf) * nf * s;
      for (int f = 0; f < nf; ++f) {
        const T *x0 = X + g0 + size_t(ldx) * f;
        const T *f0 = Fs + g0 + size_t(ldf) * f;
        for (int j = 0; j < len; ++j)
          acc[s][0][j] += double(x0[j]) * double(f0[j]);
        if constexpr (K >= 1) {
          const T *x1 = x0 + np, *x2 = x0 + 2 * size_t(np), *x3 = x0 + 3 * size_t(np);
          for (int j = 0; j < len; ++j) {
            const double fv = double(f0[j]);
            acc[s][1][j] += double(x1[j]) * fv;
            acc[s][2][j] += double(x2[j]) * fv;
            acc[s][3][j] += double(x3[j]) * fv;
          }
        }
        if constexpr (K == 2) {
          const T *x1 = x0 + np, *x2 = x0 + 2 * size_t(np), *x3 = x0 + 3 * size_t(np);
          const T *f1 = f0 + np, *f2 = f0 + 2 * size_t(np), *f3 = f0 + 3 * size_t(np);
          for (int j = 0; j < len; ++j)
            acc[s][4][j] +=
                double(x1[j]) * double(f1[j]) + double(x2[j]) * double(f2[j]) +
                double(x3[j]) * double(f3[j]);
        }
      }
    }
    for (int j = 0; j < len; ++j) {
      double a[2][NV] = {};
      for (int s = 0; s < ns; ++s)
        for (int v = 0; v < NV; ++v)
          a[s][v] = acc[s][v][j];
      out.finish(g0 + j, a);
    }
  }
};

template <int K, typename T = double> struct DensityFactoredBlocked {
  static constexpr int NV = K == 0 ? 1 : K == 1 ? 4 : 5;
  static constexpr int B = 64;
  const T *Y;
  int ldy, k1a, R;
  DensityOut out;

  void operator()(const int blk) const {
    const int np = out.np, ns = out.ns;
    const int g0 = blk * B, len = g0 + B <= np ? B : np - g0;
    double acc[2][NV][B];
    for (int s = 0; s < ns; ++s)
      for (int v = 0; v < NV; ++v)
        for (int j = 0; j < len; ++j)
          acc[s][v][j] = 0.0;
    for (int s = 0; s < ns; ++s) {
      const int kb = s == 0 ? 0 : k1a, ke = s == 0 ? (ns == 1 ? R : k1a) : R;
      for (int k = kb; k < ke; ++k) {
        const T *y0 = Y + g0 + size_t(ldy) * k;
        for (int j = 0; j < len; ++j) {
          const double v = double(y0[j]);
          acc[s][0][j] += v * v;
        }
        if constexpr (K >= 1) {
          const T *y1 = y0 + np, *y2 = y0 + 2 * size_t(np), *y3 = y0 + 3 * size_t(np);
          for (int j = 0; j < len; ++j) {
            const double v = double(y0[j]);
            const double d1 = double(y1[j]), d2 = double(y2[j]), d3 = double(y3[j]);
            acc[s][1][j] += d1 * v;
            acc[s][2][j] += d2 * v;
            acc[s][3][j] += d3 * v;
            if constexpr (K == 2)
              acc[s][4][j] += d1 * d1 + d2 * d2 + d3 * d3;
          }
        }
      }
    }
    for (int j = 0; j < len; ++j) {
      double a[2][NV] = {};
      for (int s = 0; s < ns; ++s)
        for (int v = 0; v < NV; ++v)
          a[s][v] = acc[s][v][j];
      out.finish(g0 + j, a);
    }
  }
};
#endif

// W_s[g + ldw f] = w_g (vrho_s / 2 X_f + v_s . dX_f), with
// v_s = 2 vsigma_ss grad rho_s + vsigma_ab grad rho_s' (unpolarized:
// 2 vsigma grad rho), so V_s = X^T W_s + (X^T W_s)^T. For a meta-GGA, W_s is
// stacked like X with W_s[d np + g + ldw f] = w_g vtau_s / 4 d_d X_f (d = 1,
// 2, 3), so that V_s = [X; dX]^T W_s + transpose carries
// w vtau_s / 2 dX_m . dX_n. PotentialCoefficients forms each point's
// factors once, coef[(NC s + j) np + g] = (w vrho_s / 2, w v_s, w vtau_s / 4)
// as the family has them, and Potential W from them and X (stacked as in
// Collocation). T: W's type and arithmetic, TX: X's.
template <int K> struct PotentialShape {
  static constexpr int NC = K == 0 ? 1 : K == 1 ? 4 : 5;
};

template <int K, typename T> struct PotentialCoefficients {
  static constexpr int NC = PotentialShape<K>::NC;
  const double *pts, *vrho, *vsigma, *grad, *vtau;
  int np, ns;
  T *coef;

  KINT_FN void operator()(const int g) const {
    const double w = pts[4 * g + 3];
    for (int s = 0; s < ns; ++s) {
      T *c = coef + size_t(NC) * s * np + g;
      c[0] = T(0.5 * w * vrho[size_t(ns) * g + s]);
      if constexpr (K >= 1)
        for (int d = 0; d < 3; ++d) {
          double v;
          if (ns == 1) {
            v = 2.0 * vsigma[g] * grad[size_t(d) * np + g];
          } else {
            const double vss = vsigma[3 * size_t(g) + 2 * s], vab = vsigma[3 * size_t(g) + 1];
            v = 2.0 * vss * grad[size_t(3 * s + d) * np + g] +
                vab * grad[size_t(3 * (1 - s) + d) * np + g];
          }
          c[size_t(1 + d) * np] = T(w * v);
        }
      if constexpr (K == 2)
        c[size_t(4) * np] = T(0.25 * w * vtau[size_t(ns) * g + s]);
    }
  }
};

template <int K, typename T, typename TX = double> struct Potential {
  static constexpr int NC = PotentialShape<K>::NC;
  const TX *X;
  const T *coef;
  int ldx, np, nf, ns, ldw;
  T *W;

  KINT_FN void operator()(const int g, const int f) const {
    const TX *xp = X + g + size_t(ldx) * f;
    const T x = T(xp[0]);
    T dx[3] = {0, 0, 0};
    if constexpr (K >= 1)
      for (int d = 0; d < 3; ++d)
        dx[d] = T(xp[(1 + d) * np]);
    for (int s = 0; s < ns; ++s) {
      const T *c = coef + size_t(NC) * s * np + g;
      T v = c[0] * x;
      if constexpr (K >= 1)
        v += c[np] * dx[0] + c[2 * size_t(np)] * dx[1] + c[3 * size_t(np)] * dx[2];
      T *ws = W + size_t(ldw) * nf * s + g + size_t(ldw) * f;
      ws[0] = v;
      if constexpr (K == 2) {
        const T vt = c[4 * size_t(np)];
        for (int d = 0; d < 3; ++d)
          ws[(1 + d) * np] = vt * dx[d];
      }
    }
  }
};

#if !KINT_DEVICE
// Host column-wise Potential: one task per basis function f, unit-stride inner
// loop over g = 0..np-1 for clean SIMD vectorization and minimal OpenMP overhead.
template <int K, typename T, typename TX = double> struct PotentialCols {
  static constexpr int NC = PotentialShape<K>::NC;
  const TX *X;
  const T *coef;
  int ldx, np, nf, ns, ldw;
  T *W;

  void operator()(const int f) const {
    const TX *x0 = X + size_t(ldx) * f;
    const TX *x1 = K >= 1 ? x0 + np : nullptr;
    const TX *x2 = K >= 1 ? x0 + 2 * size_t(np) : nullptr;
    const TX *x3 = K >= 1 ? x0 + 3 * size_t(np) : nullptr;
    for (int s = 0; s < ns; ++s) {
      const T *c0 = coef + size_t(NC) * s * np;
      T *w0 = W + size_t(ldw) * nf * s + size_t(ldw) * f;
      if constexpr (K == 0) {
        for (int g = 0; g < np; ++g)
          w0[g] = c0[g] * T(x0[g]);
      } else {
        const T *c1 = c0 + np, *c2 = c0 + 2 * size_t(np), *c3 = c0 + 3 * size_t(np);
        for (int g = 0; g < np; ++g)
          w0[g] = c0[g] * T(x0[g]) + c1[g] * T(x1[g]) + c2[g] * T(x2[g]) + c3[g] * T(x3[g]);
        if constexpr (K == 2) {
          const T *c4 = c0 + 4 * size_t(np);
          T *w1 = w0 + np, *w2 = w0 + 2 * size_t(np), *w3 = w0 + 3 * size_t(np);
          for (int g = 0; g < np; ++g) {
            const T vt = c4[g];
            w1[g] = vt * T(x1[g]);
            w2[g] = vt * T(x2[g]);
            w3[g] = vt * T(x3[g]);
          }
        }
      }
    }
  }
};
#endif

// The closed-shell response's potential coefficients, in
// PotentialCoefficients' layout with the perturbations k in place of spins.
// From Yo = [X; dX] C_o and Yx = [X; dX] Cx (Y[q np + g + ldy i], the
// perturbation k at columns [no k, no (k + 1))), D1 = Cx C_o^T + C_o Cx^T:
//   rho1 = 2 sum_i Yo_i Yx_i,  grad rho1 = 2 sum_i (dYo_i Yx_i + Yo_i dYx_i),
//   tau1 = sum_i dYo_i . dYx_i;
// the kernel H at the point (packed, over rho, sigma, tau) turns
// x1 = (rho1, 2 grad rho0 . grad rho1, tau1) into v1 = H x1, and
//   coef = (w v1_rho / 2, w (2 v1_sigma grad rho0 + 2 vsigma grad rho1),
//           w v1_tau / 4)
// so that Potential gives W with V1 = X^T W + (X^T W)^T. Ground state per
// point of the chunk: grad0[3 g + d], vsigma[g], v2[NH g + j].
template <int K, typename T> struct ResponseCoefficients {
  static constexpr int NC = PotentialShape<K>::NC, M = K + 1, NH = M * (M + 1) / 2;
  const double *pts;
  const T *Yo, *Yx;
  int ldy, np, no;
  const double *grad0, *vsigma, *v2;
  T *coef;

  KINT_FN void operator()(const int g, const int k) const {
    const T *yo = Yo + g, *yx = Yx + g + size_t(ldy) * no * k;
    double r = 0, gr[3] = {0, 0, 0}, t = 0;
    for (int i = 0; i < no; ++i) {
      const size_t o = size_t(ldy) * i;
      const double a = yo[o], b = yx[o];
      r += a * b;
      if constexpr (K >= 1)
        for (int d = 0; d < 3; ++d) {
          const double da = yo[o + size_t(1 + d) * np], db = yx[o + size_t(1 + d) * np];
          gr[d] += da * b + a * db;
          if constexpr (K == 2)
            t += da * db;
        }
    }
    double x[3] = {2.0 * r, 0.0, t};
    const double *g0 = grad0 + 3 * size_t(g);
    if constexpr (K >= 1)
      x[1] = 4.0 * (g0[0] * gr[0] + g0[1] * gr[1] + g0[2] * gr[2]);
    if constexpr (K == 1)
      x[2] = 0.0;
    const double *h = v2 + size_t(NH) * g;
    double v1[3] = {0, 0, 0};
    for (int a = 0, q = 0; a < M; ++a)
      for (int b = a; b < M; ++b, ++q) {
        v1[a] += h[q] * x[b];
        if (b != a)
          v1[b] += h[q] * x[a];
      }
    const double w = pts[4 * g + 3];
    T *c = coef + size_t(NC) * k * np + g;
    c[0] = T(0.5 * w * v1[0]);
    if constexpr (K >= 1) {
      const double vs = vsigma[g];
      for (int d = 0; d < 3; ++d)
        c[size_t(1 + d) * np] = T(w * (2.0 * v1[1] * g0[d] + 4.0 * vs * gr[d]));
    }
    if constexpr (K == 2)
      c[size_t(4) * np] = T(0.25 * w * v1[2]);
  }
};

// The unrestricted response's coefficients, as ResponseCoefficients per
// spin: with Yo's and each perturbation's columns alpha [0, na) and beta
// [na, no), rho1^s = 2 sum_(i in s) Yo_i Yx_i, grad rho1^s = 2 sum (dYo_i
// Yx_i + Yo_i dYx_i) and tau1^s = sum dYo_i . dYx_i; the polarized kernel H
// over (rho_a, rho_b, sigma_aa, sigma_ab, sigma_bb, tau_a, tau_b) gives
// v1 = H u from their first-order changes u, and
//   coef^s = (w v1_rho^s / 2, w dV^s, w v1_tau^s / 4),
//   dV^s = 2 (v1_sigma_ss grad rho^s + vsigma_ss grad rho1^s)
//          + v1_sigma_ab grad rho^s' + vsigma_ab grad rho1^s',
// block s nk + k of PotentialCoefficients' layout. Ground state per point:
// grad0[3 (2 g + s) + d], vsigma[3 g + c], v2[NH g + j].
template <int K, typename T> struct ResponseCoefficientsPol {
  static constexpr int NC = PotentialShape<K>::NC, MU = K == 0 ? 2 : K == 1 ? 5 : 7,
                       NH = MU * (MU + 1) / 2;
  const double *pts;
  const T *Yo, *Yx;
  int ldy, np, no, na, nk;
  const double *grad0, *vsigma, *v2;
  T *coef;

  KINT_FN void operator()(const int g, const int k) const {
    const T *yo = Yo + g, *yx = Yx + g + size_t(ldy) * no * k;
    double r[2] = {0, 0}, gr[2][3] = {{0, 0, 0}, {0, 0, 0}}, t[2] = {0, 0};
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int i0 = s == 0 ? 0 : na, i1 = s == 0 ? na : no;
      for (int i = i0; i < i1; ++i) {
        const size_t o = size_t(ldy) * i;
        const double a = yo[o], b = yx[o];
        r[s] += a * b;
        if constexpr (K >= 1)
#pragma unroll
          for (int d = 0; d < 3; ++d) {
            const double da = yo[o + size_t(1 + d) * np], db = yx[o + size_t(1 + d) * np];
            gr[s][d] += da * b + a * db;
            if constexpr (K == 2)
              t[s] += da * db;
          }
      }
    }
    const double *g0 = grad0 + 6 * size_t(g);
    double u[MU], v1[MU];
    u[0] = 2.0 * r[0];
    u[1] = 2.0 * r[1];
    if constexpr (K >= 1) {
      double aa = 0, ab = 0, bb = 0;
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        const double g1a = 2.0 * gr[0][d], g1b = 2.0 * gr[1][d];
        aa += 2.0 * g0[d] * g1a;
        ab += g0[d] * g1b + g0[3 + d] * g1a;
        bb += 2.0 * g0[3 + d] * g1b;
      }
      u[2] = aa;
      u[3] = ab;
      u[4] = bb;
    }
    if constexpr (K == 2) {
      u[5] = t[0];
      u[6] = t[1];
    }
    const double *h = v2 + size_t(NH) * g;
#pragma unroll
    for (int a = 0; a < MU; ++a)
      v1[a] = 0.0;
    for (int a = 0, q = 0; a < MU; ++a)
      for (int b = a; b < MU; ++b, ++q) {
        v1[a] += h[q] * u[b];
        if (b != a)
          v1[b] += h[q] * u[a];
      }
    const double w = pts[4 * g + 3];
    const double *vs = vsigma + 3 * size_t(g);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      T *c = coef + size_t(NC) * (size_t(s) * nk + k) * np + g;
      c[0] = T(0.5 * w * v1[s]);
      if constexpr (K >= 1)
#pragma unroll
        for (int d = 0; d < 3; ++d) {
          const int o = 1 - s;
          c[size_t(1 + d) * np] =
              T(w * (2.0 * (v1[2 + 2 * s] * g0[3 * s + d] + vs[2 * s] * 2.0 * gr[s][d]) +
                     v1[3] * g0[3 * o + d] + vs[1] * 2.0 * gr[o][d]));
        }
      if constexpr (K == 2)
        c[size_t(4) * np] = T(0.25 * w * v1[5 + s]);
    }
  }
};

// The XC gradient's per point and function terms (summed over spins),
//   c_k(g, mu) = d_k phi_mu B_mu + (d_k phi_mu vr + sum_j d_kj phi_mu f_j) F_mu
//                + vt sum_j d_kj phi_mu G_j,mu
// for a GGA, with vr = w vrho_s / 2, f = w (2 vsigma_ss grad rho_s +
// vsigma_ab grad rho_s'), F = phi D_s and B = W_s D_s (W_s from Potential's
// value block); a meta-GGA adds vt = w vtau_s / 2 and G_j = d_j phi D_s; for
// an LDA c_k = d_k phi_mu w vrho_s F_mu. Summed over points they give the
// orbital gradient of mu's atom, -2 sum_g c(g, mu); summed over functions,
// what moving point g with its parent atom costs, +2 sum_mu c(g, mu).
// F_s[q np + g + ldf f] (q = 0, and 1-3 for a meta-GGA), B_s[g + np f],
// C[k np + g + 3 np f].
template <int K> struct GradientTerms {
  const double *X, *F, *B, *pts, *vrho, *vsigma, *grad, *vtau;
  int ldx, np, nf, ns, ldf;
  double *C;

  KINT_FN void operator()(const int g, const int f) const {
    const double w = pts[4 * g + 3];
    const double *xp = X + g + size_t(ldx) * f;
    const double dx[3] = {xp[np], xp[2 * np], xp[3 * np]};
    double c[3] = {0, 0, 0};
    for (int s = 0; s < ns; ++s) {
      const double *fs = F + size_t(ldf) * nf * s + g + size_t(ldf) * f;
      const double Fs = fs[0];
      if constexpr (K == 0) {
        const double vr = w * vrho[size_t(ns) * g + s];
        for (int k = 0; k < 3; ++k)
          c[k] += dx[k] * vr * Fs;
      } else {
        const double vr = 0.5 * w * vrho[size_t(ns) * g + s];
        double fj[3];
        if (ns == 1) {
          for (int d = 0; d < 3; ++d)
            fj[d] = 2.0 * w * vsigma[g] * grad[size_t(d) * np + g];
        } else {
          const double vss = vsigma[3 * size_t(g) + 2 * s], vab = vsigma[3 * size_t(g) + 1];
          for (int d = 0; d < 3; ++d)
            fj[d] = w * (2.0 * vss * grad[size_t(3 * s + d) * np + g] +
                         vab * grad[size_t(3 * (1 - s) + d) * np + g]);
        }
        // Hessian xx, xy, xz, yy, yz, zz at q = 4..9
        const double h[6] = {xp[4 * np], xp[5 * np], xp[6 * np],
                             xp[7 * np], xp[8 * np], xp[9 * np]};
        const double hx = h[0] * fj[0] + h[1] * fj[1] + h[2] * fj[2];
        const double hy = h[1] * fj[0] + h[3] * fj[1] + h[4] * fj[2];
        const double hz = h[2] * fj[0] + h[4] * fj[1] + h[5] * fj[2];
        const double Bs = B[size_t(np) * nf * s + g + size_t(np) * f];
        c[0] += dx[0] * Bs + (dx[0] * vr + hx) * Fs;
        c[1] += dx[1] * Bs + (dx[1] * vr + hy) * Fs;
        c[2] += dx[2] * Bs + (dx[2] * vr + hz) * Fs;
        if constexpr (K == 2) {
          const double vt = 0.5 * w * vtau[size_t(ns) * g + s];
          const double G[3] = {fs[np], fs[2 * np], fs[3 * np]};
          c[0] += vt * (h[0] * G[0] + h[1] * G[1] + h[2] * G[2]);
          c[1] += vt * (h[1] * G[0] + h[3] * G[1] + h[4] * G[2]);
          c[2] += vt * (h[2] * G[0] + h[4] * G[1] + h[5] * G[2]);
        }
      }
    }
    for (int k = 0; k < 3; ++k)
      C[size_t(k) * np + g + size_t(3) * np * f] = c[k];
  }
};

// sum_g C(:, g, f) into Gf[3 fglob + k], a team per function, the sum in the
// team's fixed order.
struct FunctionSums {
  using Policy = Teams<256>;
  using Member = typename Policy::member_type;
  const double *C;
  const int *fmap;
  int np;
  double *Gf;
  KINT_FN void operator()(const Member &t) const {
    const int f = t.league_rank();
    const double *Cf = C + size_t(3) * np * f;
    for (int k = 0; k < 3; ++k) {
      double s = 0;
      Kokkos::parallel_reduce(
          Kokkos::TeamThreadRange(t, np),
          [&](const int g, double &a) { a += Cf[size_t(k) * np + g]; }, s);
      Kokkos::single(Kokkos::PerTeam(t), [&]() { Gf[3 * size_t(fmap[f]) + k] += s; });
    }
  }
  // host build: one function per iteration
  KINT_FN void operator()(const int f) const {
    const double *Cf = C + size_t(3) * np * f;
    for (int k = 0; k < 3; ++k) {
      double s = 0;
      for (int g = 0; g < np; ++g)
        s += Cf[size_t(k) * np + g];
      Gf[3 * size_t(fmap[f]) + k] += s;
    }
  }
};

// sum_f C(:, g, f) into Gp[3 g + k]
struct PointSums {
  const double *C;
  int np, nf;
  double *Gp;
  KINT_FN void operator()(const int g) const {
    double s[3] = {0, 0, 0};
    for (int f = 0; f < nf; ++f)
      for (int k = 0; k < 3; ++k)
        s[k] += C[size_t(k) * np + g + size_t(3) * np * f];
    for (int k = 0; k < 3; ++k)
      Gp[3 * size_t(g) + k] = s[k];
  }
};

// B = A^T for A m x n (lda), B n x m (ldb), through 32 x 32 tiles in team
// scratch so both the reads and the writes are coalesced.
struct Transpose {
  static constexpr int T = 32, R = 8;
  using Policy = Teams<T * R>;
  using Member = typename Policy::member_type;
  const double *A;
  int lda, m, n;
  double *B;
  int ldb;
  KINT_FN static constexpr size_t scratch() { return size_t(T) * (T + 1) * sizeof(double); }
  static int tiles(int m, int n) { return ((m + T - 1) / T) * ((n + T - 1) / T); }

  KINT_FN void operator()(const Member &t) const {
    const int ntm = (m + T - 1) / T;
    const int i0 = (t.league_rank() % ntm) * T, j0 = (t.league_rank() / ntm) * T;
    const int lane = t.team_rank() % T, row = t.team_rank() / T;
    double *tile = static_cast<double *>(t.team_scratch(0).get_shmem(scratch()));
    for (int r = row; r < T; r += R) {
      const int i = i0 + lane, j = j0 + r;
      if (i < m && j < n)
        tile[r * (T + 1) + lane] = A[i + size_t(lda) * j];
    }
    t.team_barrier();
    for (int r = row; r < T; r += R) {
      const int j = j0 + lane, i = i0 + r;
      if (i < m && j < n)
        B[j + size_t(ldb) * i] = tile[lane * (T + 1) + r];
    }
  }
};

} // namespace kint::detail::xc

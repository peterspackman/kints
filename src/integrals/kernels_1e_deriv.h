#pragma once
// Kernels for uncontracted 1e derivative matrices, multipole ket derivatives,
// 1e/point-charge skeleton Hessians, and batched point-charge operations.
// Included only by generated per-class TUs via one_electron_deriv_impl.h.
#include "integrals/kernels_potential.h"
#include "integrals/one_electron_deriv.h"
#include <kint/core/spherical.h>
#include <type_traits>

namespace kint::detail {

// Transform symmetric/general density block M(sa, sb) into Cartesian basis
// (multiplied by `mult`, e.g. 2 for off-diagonal symmetric pairs).
template <int LA, int LB>
KINT_FN void cart_density_block(const Basis::Device &bs, bool pure, const double *M, int n, int sa,
                                int sb, double mult, double *out) {
  constexpr int NCA = ncart(LA), NCB = ncart(LB);
  const int nfa = nbf_shell(LA, pure), nfb = nbf_shell(LB, pure);
  const int fa = bs.first_bf(sa), fb = bs.first_bf(sb);
  double tb[NCA * NCB];
  for (int x = 0; x < nfa; ++x)
    for (int y = 0; y < nfb; ++y)
      out[x * nfb + y] = mult * M[(fa + x) + size_t(n) * (fb + y)];
  for (int x = 0; x < nfa; ++x)
    from_shell_functions<LB>(
        pure, [&](int y) { return out[x * nfb + y]; },
        [&](int cb, double v) { tb[x * NCB + cb] = v; });
  for (int cb = 0; cb < NCB; ++cb)
    from_shell_functions<LA>(
        pure, [&](int x) { return tb[x * NCB + cb]; },
        [&](int ca, double v) { out[ca * NCB + cb] = v; });
}

// Compute 1D overlap E[0..LA_MAX][0..LB_MAX] (unscaled by sqrt(pi/p)).
template <int LA_MAX, int LB_MAX>
KINT_FN void overlap_1d(double xa, double xb, double h, double (&E)[LA_MAX + 1][LB_MAX + 1]) {
  E[0][0] = 1.0;
  for (int i = 0; i < LA_MAX; ++i)
    E[i + 1][0] = xa * E[i][0] + (i > 0 ? i * h * E[i - 1][0] : 0.0);
  for (int j = 0; j < LB_MAX; ++j)
    for (int i = 0; i <= LA_MAX; ++i)
      E[i][j + 1] = xb * E[i][j] +
                    h * ((i > 0 ? i * E[i - 1][j] : 0.0) + (j > 0 ? j * E[i][j - 1] : 0.0));
}

// ---------------------------------------------------------------------------
// 1. Uncontracted 1e nabla matrices: <nabla_d a | O | b> (op = 0:S, 1:T, 2:V)
// ---------------------------------------------------------------------------
template <int LA, int LB> struct OneElectronNablaKernel {
  static constexpr int NCA = ncart(LA), NCB = ncart(LB);
  OneElectronNablaLaunch g;
  PairList pairs;

  KINT_FN void operator()(const int ip) const {
    const int sa = pairs(ip, 0), sb = pairs(ip, 1);
    const bool off = sa != sb;
    double Ac[3], Bc[3], AB2 = 0.0;
    for (int d = 0; d < 3; ++d) {
      Ac[d] = g.bs.center(sa, d);
      Bc[d] = g.bs.center(sb, d);
      AB2 += (Ac[d] - Bc[d]) * (Ac[d] - Bc[d]);
    }
    double accA[3][NCA * NCB] = {};
    double accB[3][NCA * NCB] = {};
    const int pa0 = g.bs.first_prim(sa), pb0 = g.bs.first_prim(sb);
    for (int pa = pa0; pa < pa0 + g.bs.nprim(sa); ++pa)
      for (int pb = pb0; pb < pb0 + g.bs.nprim(sb); ++pb) {
        const double a = g.bs.exponent(pa), b = g.bs.exponent(pb);
        const double p = a + b, ip_ = 1.0 / p;
        const double K =
            g.bs.coefficient(pa) * g.bs.coefficient(pb) * Kokkos::exp(-a * b * ip_ * AB2);
        if (g.op == 0 || g.op == 1) {
          double S[3][LA + 2][LB + 1], T[3][LA + 2][LB + 1];
          for (int d = 0; d < 3; ++d) {
            const double P = (a * Ac[d] + b * Bc[d]) * ip_;
            double E[LA + 2][LB + 3];
            overlap_1d<LA + 1, LB + 2>(P - Ac[d], P - Bc[d], 0.5 * ip_, E);
            for (int i = 0; i <= LA + 1; ++i)
              for (int j = 0; j <= LB; ++j) {
                S[d][i][j] = E[i][j];
                if (g.op == 1) {
                  double t = -2.0 * b * (2 * j + 1) * E[i][j] + 4.0 * b * b * E[i][j + 2];
                  if (j >= 2)
                    t += j * (j - 1) * E[i][j - 2];
                  T[d][i][j] = -0.5 * t;
                }
              }
          }
          const double s = K * ip_ * Kokkos::sqrt(pi * pi * pi * ip_);
          for (int ia = 0; ia < NCA; ++ia) {
            const auto ci = cart_powers(LA, ia);
            const int i[3] = {ci.x, ci.y, ci.z};
            for (int ib = 0; ib < NCB; ++ib) {
              const auto cj = cart_powers(LB, ib);
              const int j[3] = {cj.x, cj.y, cj.z};
              double s1[3], ns[3], t1[3] = {}, nt[3] = {};
              for (int d = 0; d < 3; ++d) {
                s1[d] = S[d][i[d]][j[d]];
                // nabla_d a = i * phi(i-1) - 2a * phi(i+1)
                ns[d] = (i[d] > 0 ? i[d] * S[d][i[d] - 1][j[d]] : 0.0) -
                        2.0 * a * S[d][i[d] + 1][j[d]];
                if (g.op == 1) {
                  t1[d] = T[d][i[d]][j[d]];
                  nt[d] = (i[d] > 0 ? i[d] * T[d][i[d] - 1][j[d]] : 0.0) -
                          2.0 * a * T[d][i[d] + 1][j[d]];
                }
              }
              for (int d = 0; d < 3; ++d) {
                const int e = (d + 1) % 3, f = (d + 2) % 3;
                const double val =
                    g.op == 0 ? s * ns[d] * s1[e] * s1[f]
                              : s * (nt[d] * s1[e] * s1[f] + ns[d] * (t1[e] * s1[f] + s1[e] * t1[f]));
                accA[d][ia * NCB + ib] += val;
              }
            }
          }
        } else {
          // Nuclear attraction nabla
          PrimPair<double> pp;
          pp.p = p;
          pp.a = p;
          pp.s = 1.0;
          pp.h = 0.5 * ip_;
          double P[3];
          for (int d = 0; d < 3; ++d) {
            P[d] = (a * Ac[d] + b * Bc[d]) * ip_;
            pp.PA[d] = P[d] - Ac[d];
            pp.PB[d] = P[d] - Bc[d];
          }
          const int nq = int(g.charges.extent(0));
          for (int c = 0; c < nq; ++c) {
            pp.pref = -g.charges(c, 0) * 2.0 * pi * ip_ * K;
            const double PC[3] = {P[0] - g.charges(c, 1), P[1] - g.charges(c, 2),
                                  P[2] - g.charges(c, 3)};
            potential_rys<LA + 1, LB + 1, double, (LA + LB + 1) / 2 + 1>(
                g.rys_table, pp, PC, [&](const auto &Ix, const auto &Iy, const auto &Iz) {
                  using Arr = std::remove_cvref_t<decltype(Ix)>;
                  const Arr *I[3] = {&Ix, &Iy, &Iz};
                  for (int ia = 0; ia < NCA; ++ia) {
                    const auto ci = cart_powers(LA, ia);
                    const int i[3] = {ci.x, ci.y, ci.z};
                    for (int ib = 0; ib < NCB; ++ib) {
                      const auto cj = cart_powers(LB, ib);
                      const int j[3] = {cj.x, cj.y, cj.z};
                      double v[3], na[3], nb[3];
                      for (int d = 0; d < 3; ++d) {
                        const auto &Id = *I[d];
                        v[d] = Id[i[d]][j[d]];
                        na[d] = (i[d] > 0 ? i[d] * Id[i[d] - 1][j[d]] : 0.0) -
                                2.0 * a * Id[i[d] + 1][j[d]];
                        if (off)
                          nb[d] = (j[d] > 0 ? j[d] * Id[i[d]][j[d] - 1] : 0.0) -
                                  2.0 * b * Id[i[d]][j[d] + 1];
                      }
                      for (int d = 0; d < 3; ++d) {
                        const int e = (d + 1) % 3, f = (d + 2) % 3;
                        accA[d][ia * NCB + ib] += na[d] * v[e] * v[f];
                        if (off)
                          accB[d][ia * NCB + ib] += nb[d] * v[e] * v[f];
                      }
                    }
                  }
                });
          }
        }
      }
    const int fa = g.bs.first_bf(sa), fb = g.bs.first_bf(sb);
    for (int d = 0; d < 3; ++d) {
      transform_pair<LA, LB>(g.pure, accA[d], [&](int i, int j, double v) {
        g.out(fa + i, fb + j, d) = v;
        if (off && g.op != 2)
          g.out(fb + j, fa + i, d) = -v;
      });
      if (off && g.op == 2) {
        transform_pair<LA, LB>(g.pure, accB[d], [&](int i, int j, double v) {
          g.out(fb + j, fa + i, d) = v;
        });
      }
    }
  }
};

// ---------------------------------------------------------------------------
// 2. Multipole ket derivatives: <a | (r - O)^c | nabla_d b>
//    order = 1 -> 3*3 = 9 slices (c in {x, y, z}, d in {x, y, z})
//    order = 2 -> 6*3 = 18 slices (c in {xx, xy, xz, yy, yz, zz})
// ---------------------------------------------------------------------------
template <int LA, int LB> struct MultipoleNablaKernel {
  static constexpr int NCA = ncart(LA), NCB = ncart(LB);
  static constexpr int MAX_C = 6; // quadrupole has 6 unique components
  MultipoleNablaLaunch g;
  PairList pairs;

  KINT_FN void operator()(const int ip) const {
    const int sa = pairs(ip, 0), sb = pairs(ip, 1);
    const bool off = sa != sb;
    const int ncomp = g.order == 1 ? 3 : 6;
    double Ac[3], Bc[3], AB2 = 0.0;
    for (int d = 0; d < 3; ++d) {
      Ac[d] = g.bs.center(sa, d);
      Bc[d] = g.bs.center(sb, d);
      AB2 += (Ac[d] - Bc[d]) * (Ac[d] - Bc[d]);
    }
    double accK[MAX_C * 3][NCA * NCB] = {};
    double accB[MAX_C * 3][NCA * NCB] = {};
    const int pa0 = g.bs.first_prim(sa), pb0 = g.bs.first_prim(sb);
    for (int pa = pa0; pa < pa0 + g.bs.nprim(sa); ++pa)
      for (int pb = pb0; pb < pb0 + g.bs.nprim(sb); ++pb) {
        const double a = g.bs.exponent(pa), b = g.bs.exponent(pb);
        const double p = a + b, ip_ = 1.0 / p;
        const double s0 = g.bs.coefficient(pa) * g.bs.coefficient(pb) *
                          Kokkos::exp(-a * b * ip_ * AB2) * ip_ * Kokkos::sqrt(pi * pi * pi * ip_);
        double S[3][LA + 2][LB + 2][3];
        for (int d = 0; d < 3; ++d) {
          const double P = (a * Ac[d] + b * Bc[d]) * ip_;
          HermiteE1D<LA + 1, LB + 1, double> E;
          E.compute(0.5 * ip_, P - Ac[d], P - Bc[d]);
          double M[3][3] = {};
          M[0][0] = 1.0;
          for (int e = 0; e < g.order; ++e)
            for (int t = 0; t <= e + 1; ++t)
              M[e + 1][t] = (t > 0 ? t * M[e][t - 1] : 0.0) + (P - g.origin[d]) * M[e][t] +
                            (t + 1 <= e ? 0.5 * ip_ * M[e][t + 1] : 0.0);
          for (int i = 0; i <= LA + 1; ++i)
            for (int j = 0; j <= LB + 1; ++j)
              for (int e = 0; e <= g.order; ++e) {
                double w = 0.0;
                const int tmax = i + j < e ? i + j : e;
                for (int t = 0; t <= tmax; ++t)
                  w += E(i, j, t) * M[e][t];
                S[d][i][j][e] = w;
              }
        }
        // Exponents (ex, ey, ez) for degree = g.order
        int exs[MAX_C][3];
        if (g.order == 1) {
          exs[0][0] = 1; exs[0][1] = 0; exs[0][2] = 0;
          exs[1][0] = 0; exs[1][1] = 1; exs[1][2] = 0;
          exs[2][0] = 0; exs[2][1] = 0; exs[2][2] = 1;
        } else {
          // {xx, xy, xz, yy, yz, zz}
          exs[0][0] = 2; exs[0][1] = 0; exs[0][2] = 0;
          exs[1][0] = 1; exs[1][1] = 1; exs[1][2] = 0;
          exs[2][0] = 1; exs[2][1] = 0; exs[2][2] = 1;
          exs[3][0] = 0; exs[3][1] = 2; exs[3][2] = 0;
          exs[4][0] = 0; exs[4][1] = 1; exs[4][2] = 1;
          exs[5][0] = 0; exs[5][1] = 0; exs[5][2] = 2;
        }
        for (int ia = 0; ia < NCA; ++ia) {
          const auto ci = cart_powers(LA, ia);
          const int i[3] = {ci.x, ci.y, ci.z};
          for (int ib = 0; ib < NCB; ++ib) {
            const auto cj = cart_powers(LB, ib);
            const int j[3] = {cj.x, cj.y, cj.z};
            double v[3][3], dk[3][3], db[3][3];
            for (int d = 0; d < 3; ++d) {
              for (int e = 0; e <= g.order; ++e) {
                v[d][e] = S[d][i[d]][j[d]][e];
                dk[d][e] = (j[d] > 0 ? j[d] * S[d][i[d]][j[d] - 1][e] : 0.0) -
                           2.0 * b * S[d][i[d]][j[d] + 1][e];
                if (off)
                  db[d][e] = (i[d] > 0 ? i[d] * S[d][i[d] - 1][j[d]][e] : 0.0) -
                             2.0 * a * S[d][i[d] + 1][j[d]][e];
              }
            }
            for (int c = 0; c < ncomp; ++c) {
              const int ex = exs[c][0], ey = exs[c][1], ez = exs[c][2];
              accK[3 * c + 0][ia * NCB + ib] += s0 * dk[0][ex] * v[1][ey] * v[2][ez];
              accK[3 * c + 1][ia * NCB + ib] += s0 * v[0][ex] * dk[1][ey] * v[2][ez];
              accK[3 * c + 2][ia * NCB + ib] += s0 * v[0][ex] * v[1][ey] * dk[2][ez];
              if (off) {
                accB[3 * c + 0][ia * NCB + ib] += s0 * db[0][ex] * v[1][ey] * v[2][ez];
                accB[3 * c + 1][ia * NCB + ib] += s0 * v[0][ex] * db[1][ey] * v[2][ez];
                accB[3 * c + 2][ia * NCB + ib] += s0 * v[0][ex] * v[1][ey] * db[2][ez];
              }
            }
          }
        }
      }
    const int fa = g.bs.first_bf(sa), fb = g.bs.first_bf(sb);
    for (int s = 0; s < ncomp * 3; ++s) {
      transform_pair<LA, LB>(g.pure, accK[s], [&](int i, int j, double v) {
        g.out(fa + i, fb + j, s) = v;
      });
      if (off) {
        transform_pair<LA, LB>(g.pure, accB[s], [&](int i, int j, double v) {
          g.out(fb + j, fa + i, s) = v;
        });
      }
    }
  }
};

// ---------------------------------------------------------------------------
// 3. One-electron / point-charge skeleton Hessian (3*natom x 3*natom)
// ---------------------------------------------------------------------------
KINT_FN void add_hess_block(const Matrix &H, int A, int B, const double blk[3][3], bool transp) {
  for (int x = 0; x < 3; ++x)
    for (int y = 0; y < 3; ++y) {
      const double v = transp ? blk[y][x] : blk[x][y];
      if (v != 0.0)
        Kokkos::atomic_add(&H(3 * A + x, 3 * B + y), v);
    }
}

KINT_FN void add_op_centre_hess(const Matrix &H, int M, int N, int C, const double MM[3][3],
                                const double NN[3][3], const double MN[3][3]) {
  add_hess_block(H, M, M, MM, false);
  add_hess_block(H, N, N, NN, false);
  add_hess_block(H, M, N, MN, false);
  add_hess_block(H, N, M, MN, true);
  if (C < 0)
    return;
  double MC[3][3], NC[3][3], CC[3][3];
  for (int x = 0; x < 3; ++x)
    for (int y = 0; y < 3; ++y) {
      MC[x][y] = -(MM[x][y] + MN[x][y]);
      NC[x][y] = -(MN[y][x] + NN[x][y]);
      CC[x][y] = -(MC[x][y] + NC[x][y]);
    }
  add_hess_block(H, M, C, MC, false);
  add_hess_block(H, C, M, MC, true);
  add_hess_block(H, N, C, NC, false);
  add_hess_block(H, C, N, NC, true);
  add_hess_block(H, C, C, CC, false);
}

// Overlap + kinetic part of 1e Hessian: one thread per shell pair.
template <int LA, int LB> struct OneElectronHessSTKernel {
  static constexpr int NCA = ncart(LA), NCB = ncart(LB);
  OneElectronHessLaunch g;
  PairList pairs;

  KINT_FN void operator()(const int ip) const {
    const int sa = pairs(ip, 0), sb = pairs(ip, 1);
    const int M = g.shell_atom(sa), N = g.shell_atom(sb);
    if (M == N)
      return;
    double Ac[3], Bc[3], AB2 = 0.0;
    for (int d = 0; d < 3; ++d) {
      Ac[d] = g.bs.center(sa, d);
      Bc[d] = g.bs.center(sb, d);
      AB2 += (Ac[d] - Bc[d]) * (Ac[d] - Bc[d]);
    }
    const double mult = sa == sb ? 1.0 : 2.0;
    double Pc[NCA * NCB], Qc[NCA * NCB];
    cart_density_block<LA, LB>(g.bs, g.pure, g.P, g.n, sa, sb, mult, Pc);
    cart_density_block<LA, LB>(g.bs, g.pure, g.Q, g.n, sa, sb, mult, Qc);

    double B[3][3] = {};
    const int pa0 = g.bs.first_prim(sa), pb0 = g.bs.first_prim(sb);
    for (int pa = pa0; pa < pa0 + g.bs.nprim(sa); ++pa)
      for (int pb = pb0; pb < pb0 + g.bs.nprim(sb); ++pb) {
        const double a = g.bs.exponent(pa), b = g.bs.exponent(pb);
        const double p = a + b, ip_ = 1.0 / p;
        const double K =
            g.bs.coefficient(pa) * g.bs.coefficient(pb) * Kokkos::exp(-a * b * ip_ * AB2);
        double S[3][LA + 3][LB + 1], T[3][LA + 3][LB + 1];
        for (int d = 0; d < 3; ++d) {
          const double P = (a * Ac[d] + b * Bc[d]) * ip_;
          double E[LA + 3][LB + 3];
          overlap_1d<LA + 2, LB + 2>(P - Ac[d], P - Bc[d], 0.5 * ip_, E);
          for (int i = 0; i <= LA + 2; ++i)
            for (int j = 0; j <= LB; ++j) {
              S[d][i][j] = E[i][j];
              double t = -2.0 * b * (2 * j + 1) * E[i][j] + 4.0 * b * b * E[i][j + 2];
              if (j >= 2)
                t += j * (j - 1) * E[i][j - 2];
              T[d][i][j] = -0.5 * t;
            }
        }
        const double s = K * ip_ * Kokkos::sqrt(pi * pi * pi * ip_);
        for (int ia = 0; ia < NCA; ++ia) {
          const auto ci = cart_powers(LA, ia);
          const int i[3] = {ci.x, ci.y, ci.z};
          for (int ib = 0; ib < NCB; ++ib) {
            const auto cj = cart_powers(LB, ib);
            const int j[3] = {cj.x, cj.y, cj.z};
            const double pp = s * Pc[ia * NCB + ib], qq = s * Qc[ia * NCB + ib];
            double s0[3], s1[3], s2[3], t0[3], t1[3], t2[3];
            for (int d = 0; d < 3; ++d) {
              const int id = i[d], jd = j[d];
              s0[d] = S[d][id][jd];
              t0[d] = T[d][id][jd];
              s1[d] = 2.0 * a * S[d][id + 1][jd] - (id > 0 ? id * S[d][id - 1][jd] : 0.0);
              t1[d] = 2.0 * a * T[d][id + 1][jd] - (id > 0 ? id * T[d][id - 1][jd] : 0.0);
              s2[d] = 4.0 * a * a * S[d][id + 2][jd] - 2.0 * a * (2 * id + 1) * s0[d] +
                      (id >= 2 ? id * (id - 1) * S[d][id - 2][jd] : 0.0);
              t2[d] = 4.0 * a * a * T[d][id + 2][jd] - 2.0 * a * (2 * id + 1) * t0[d] +
                      (id >= 2 ? id * (id - 1) * T[d][id - 2][jd] : 0.0);
            }
            for (int x = 0; x < 3; ++x) {
              const int e = (x + 1) % 3, f = (x + 2) % 3;
              const double d2S = s2[x] * s0[e] * s0[f];
              const double d2T = t2[x] * s0[e] * s0[f] + s2[x] * (t0[e] * s0[f] + s0[e] * t0[f]);
              B[x][x] += pp * d2T - qq * d2S;
            }
            for (int x = 0; x < 3; ++x)
              for (int y = x + 1; y < 3; ++y) {
                const int z = 3 - x - y;
                const double d2S = s1[x] * s1[y] * s0[z];
                const double d2T =
                    t1[x] * s1[y] * s0[z] + s1[x] * t1[y] * s0[z] + s1[x] * s1[y] * t0[z];
                const double v = pp * d2T - qq * d2S;
                B[x][y] += v;
                B[y][x] += v;
              }
          }
        }
      }
    double mB[3][3];
    for (int x = 0; x < 3; ++x)
      for (int y = 0; y < 3; ++y)
        mB[x][y] = -B[x][y];
    add_hess_block(g.H, M, M, B, false);
    add_hess_block(g.H, N, N, B, false);
    add_hess_block(g.H, M, N, mB, false);
    add_hess_block(g.H, N, M, mB, true);
  }
};

// Nuclear / point-charge part of 1e Hessian: one thread per (pair, charge chunk).
template <int LA, int LB> struct OneElectronHessVKernel {
  static constexpr int NCA = ncart(LA), NCB = ncart(LB);
  OneElectronHessLaunch g;
  PairList pairs;
  int nchunk;

  KINT_FN void operator()(const int64_t item) const {
    const int ip = int(item / nchunk), ch = int(item % nchunk);
    const int nq = int(g.charges.extent(0));
    const int per = (nq + nchunk - 1) / nchunk;
    const int c0 = ch * per, c1 = Kokkos::min(nq, c0 + per);
    if (c0 >= c1)
      return;
    const int sa = pairs(ip, 0), sb = pairs(ip, 1);
    const int M = g.shell_atom(sa), N = g.shell_atom(sb);
    double Ac[3], Bc[3], AB2 = 0.0;
    for (int d = 0; d < 3; ++d) {
      Ac[d] = g.bs.center(sa, d);
      Bc[d] = g.bs.center(sb, d);
      AB2 += (Ac[d] - Bc[d]) * (Ac[d] - Bc[d]);
    }
    const double mult = sa == sb ? 1.0 : 2.0;
    double Pc[NCA * NCB];
    cart_density_block<LA, LB>(g.bs, g.pure, g.P, g.n, sa, sb, mult, Pc);

    const int pa0 = g.bs.first_prim(sa), pb0 = g.bs.first_prim(sb);
    for (int c = c0; c < c1; ++c) {
      const int C = g.charge_atom(c);
      if (M == C && N == C)
        continue;
      const double qc = g.charges(c, 0);
      if (qc == 0.0)
        continue;
      const double Cx[3] = {g.charges(c, 1), g.charges(c, 2), g.charges(c, 3)};
      double MM[3][3] = {}, NN[3][3] = {}, MN[3][3] = {};
      for (int pa = pa0; pa < pa0 + g.bs.nprim(sa); ++pa)
        for (int pb = pb0; pb < pb0 + g.bs.nprim(sb); ++pb) {
          const double a = g.bs.exponent(pa), b = g.bs.exponent(pb);
          const double p = a + b, ip_ = 1.0 / p;
          const double K =
              g.bs.coefficient(pa) * g.bs.coefficient(pb) * Kokkos::exp(-a * b * ip_ * AB2);
          PrimPair<double> pp;
          pp.p = p;
          pp.a = p;
          pp.s = 1.0;
          pp.h = 0.5 * ip_;
          double PC[3];
          for (int d = 0; d < 3; ++d) {
            const double P = (a * Ac[d] + b * Bc[d]) * ip_;
            pp.PA[d] = P - Ac[d];
            pp.PB[d] = P - Bc[d];
            PC[d] = P - Cx[d];
          }
          pp.pref = -qc * 2.0 * pi * ip_ * K;
          potential_rys<LA + 2, LB + 2, double, (LA + LB + 2) / 2 + 1>(
              g.rys_table, pp, PC, [&](const auto &Ix, const auto &Iy, const auto &Iz) {
                using Arr = std::remove_cvref_t<decltype(Ix)>;
                const Arr *I[3] = {&Ix, &Iy, &Iz};
                for (int ia = 0; ia < NCA; ++ia) {
                  const auto ci = cart_powers(LA, ia);
                  const int i[3] = {ci.x, ci.y, ci.z};
                  for (int ib = 0; ib < NCB; ++ib) {
                    const double w = Pc[ia * NCB + ib];
                    const auto cj = cart_powers(LB, ib);
                    const int j[3] = {cj.x, cj.y, cj.z};
                    double v[3], dA[3], dB[3], dAA[3], dBB[3], dAB[3];
                    for (int d = 0; d < 3; ++d) {
                      const auto &Id = *I[d];
                      const int id = i[d], jd = j[d];
                      v[d] = Id[id][jd];
                      dA[d] = 2.0 * a * Id[id + 1][jd] - (id > 0 ? id * Id[id - 1][jd] : 0.0);
                      dB[d] = 2.0 * b * Id[id][jd + 1] - (jd > 0 ? jd * Id[id][jd - 1] : 0.0);
                      dAA[d] = 4.0 * a * a * Id[id + 2][jd] - 2.0 * a * (2 * id + 1) * v[d] +
                               (id >= 2 ? id * (id - 1) * Id[id - 2][jd] : 0.0);
                      dBB[d] = 4.0 * b * b * Id[id][jd + 2] - 2.0 * b * (2 * jd + 1) * v[d] +
                               (jd >= 2 ? jd * (jd - 1) * Id[id][jd - 2] : 0.0);
                      dAB[d] = 4.0 * a * b * Id[id + 1][jd + 1] -
                               (jd > 0 ? 2.0 * a * jd * Id[id + 1][jd - 1] : 0.0) -
                               (id > 0 ? 2.0 * b * id * Id[id - 1][jd + 1] : 0.0) +
                               (id > 0 && jd > 0 ? id * jd * Id[id - 1][jd - 1] : 0.0);
                    }
                    for (int x = 0; x < 3; ++x) {
                      const int e = (x + 1) % 3, f = (x + 2) % 3;
                      const double vef = w * v[e] * v[f];
                      MM[x][x] += vef * dAA[x];
                      NN[x][x] += vef * dBB[x];
                      MN[x][x] += vef * dAB[x];
                    }
                    for (int x = 0; x < 3; ++x)
                      for (int y = 0; y < 3; ++y) {
                        if (x == y)
                          continue;
                        const int z = 3 - x - y;
                        const double wz = w * v[z];
                        MM[x][y] += wz * dA[x] * dA[y];
                        NN[x][y] += wz * dB[x] * dB[y];
                        MN[x][y] += wz * dA[x] * dB[y];
                      }
                  }
                }
              });
        }
      add_op_centre_hess(g.H, M, N, C, MM, NN, MN);
    }
  }
};

// ---------------------------------------------------------------------------
// 4. Batched point-charge potentials: V(k, d) = sum_ab D_d(a, b) <a|1/r_k|b>
// ---------------------------------------------------------------------------
template <int LA, int LB> struct PointChargePotKernel {
  static constexpr int NCA = ncart(LA), NCB = ncart(LB);
  PointChargePotLaunch g;
  PairList pairs;
  int nchunk;

  KINT_FN void operator()(const int64_t item) const {
    const int ip = int(item / nchunk), ch = int(item % nchunk);
    const int npts = int(g.points.extent(0));
    const int per = (npts + nchunk - 1) / nchunk;
    const int k0 = ch * per, k1 = Kokkos::min(npts, k0 + per);
    if (k0 >= k1)
      return;
    const int sa = pairs(ip, 0), sb = pairs(ip, 1);
    double Ac[3], Bc[3], AB2 = 0.0;
    for (int d = 0; d < 3; ++d) {
      Ac[d] = g.bs.center(sa, d);
      Bc[d] = g.bs.center(sb, d);
      AB2 += (Ac[d] - Bc[d]) * (Ac[d] - Bc[d]);
    }
    const double mult = sa == sb ? 1.0 : 2.0;
    const int pa0 = g.bs.first_prim(sa), pb0 = g.bs.first_prim(sb);
    const size_t nn = size_t(g.n) * g.n;
    for (int k = k0; k < k1; ++k) {
      const double Cx[3] = {g.points(k, 0), g.points(k, 1), g.points(k, 2)};
      double acc[NCA * NCB] = {};
      for (int pa = pa0; pa < pa0 + g.bs.nprim(sa); ++pa)
        for (int pb = pb0; pb < pb0 + g.bs.nprim(sb); ++pb) {
          const double a = g.bs.exponent(pa), b = g.bs.exponent(pb);
          const double p = a + b, ip_ = 1.0 / p;
          const double K =
              g.bs.coefficient(pa) * g.bs.coefficient(pb) * Kokkos::exp(-a * b * ip_ * AB2);
          PrimPair<double> pp;
          pp.p = p;
          pp.a = p;
          pp.s = 1.0;
          pp.h = 0.5 * ip_;
          double PC[3];
          for (int d = 0; d < 3; ++d) {
            const double P = (a * Ac[d] + b * Bc[d]) * ip_;
            pp.PA[d] = P - Ac[d];
            pp.PB[d] = P - Bc[d];
            PC[d] = P - Cx[d];
          }
          pp.pref = 2.0 * pi * ip_ * K;
          potential_rys<LA, LB, double, (LA + LB) / 2 + 1>(
              g.rys_table, pp, PC, [&](const auto &Ix, const auto &Iy, const auto &Iz) {
                for (int ia = 0; ia < NCA; ++ia) {
                  const auto ci = cart_powers(LA, ia);
                  for (int ib = 0; ib < NCB; ++ib) {
                    const auto cj = cart_powers(LB, ib);
                    acc[ia * NCB + ib] += Ix[ci.x][cj.x] * Iy[ci.y][cj.y] * Iz[ci.z][cj.z];
                  }
                }
              });
        }
      const int fa = g.bs.first_bf(sa), fb = g.bs.first_bf(sb);
      const int nfa = nbf_shell(LA, g.pure), nfb = nbf_shell(LB, g.pure);
      double blk[NCA * NCB];
      transform_pair<LA, LB>(g.pure, acc, [&](int i, int j, double v) { blk[i * nfb + j] = v; });
      for (int id = 0; id < g.nd; ++id) {
        const double *Dp = g.D_all.data() + size_t(id) * nn;
        double sum = 0.0;
        for (int i = 0; i < nfa; ++i)
          for (int j = 0; j < nfb; ++j)
            sum += blk[i * nfb + j] * Dp[(fa + i) + size_t(g.n) * (fb + j)];
        if (sum != 0.0)
          Kokkos::atomic_add(&g.V(k, id), mult * sum);
      }
    }
  }
};

// ---------------------------------------------------------------------------
// 5. Point-charge potential nuclear derivatives:
//    G(3*A + x, k) = d/dR_{A,x} sum_ab D(a, b) <a| 1/|r - s_k| |b>
// ---------------------------------------------------------------------------
template <int LA, int LB> struct PointChargePotDerivKernel {
  static constexpr int NCA = ncart(LA), NCB = ncart(LB);
  PointChargePotDerivLaunch g;
  PairList pairs;
  int nchunk;

  KINT_FN void operator()(const int64_t item) const {
    const int ip = int(item / nchunk), ch = int(item % nchunk);
    const int npts = int(g.points.extent(0));
    const int per = (npts + nchunk - 1) / nchunk;
    const int k0 = ch * per, k1 = Kokkos::min(npts, k0 + per);
    if (k0 >= k1)
      return;
    const int sa = pairs(ip, 0), sb = pairs(ip, 1);
    const int M = g.shell_atom(sa), N = g.shell_atom(sb);
    double Ac[3], Bc[3], AB2 = 0.0;
    for (int d = 0; d < 3; ++d) {
      Ac[d] = g.bs.center(sa, d);
      Bc[d] = g.bs.center(sb, d);
      AB2 += (Ac[d] - Bc[d]) * (Ac[d] - Bc[d]);
    }
    const double mult = sa == sb ? 1.0 : 2.0;
    double Dc[NCA * NCB];
    cart_density_block<LA, LB>(g.bs, g.pure, g.D, g.n, sa, sb, mult, Dc);
    const int pa0 = g.bs.first_prim(sa), pb0 = g.bs.first_prim(sb);
    for (int k = k0; k < k1; ++k) {
      const int C = g.owner(k);
      if (M == N && M == C)
        continue;
      const double Cx[3] = {g.points(k, 0), g.points(k, 1), g.points(k, 2)};
      double gA[3] = {}, gB[3] = {};
      for (int pa = pa0; pa < pa0 + g.bs.nprim(sa); ++pa)
        for (int pb = pb0; pb < pb0 + g.bs.nprim(sb); ++pb) {
          const double a = g.bs.exponent(pa), b = g.bs.exponent(pb);
          const double p = a + b, ip_ = 1.0 / p;
          const double K =
              g.bs.coefficient(pa) * g.bs.coefficient(pb) * Kokkos::exp(-a * b * ip_ * AB2);
          PrimPair<double> pp;
          pp.p = p;
          pp.a = p;
          pp.s = 1.0;
          pp.h = 0.5 * ip_;
          double PC[3];
          for (int d = 0; d < 3; ++d) {
            const double P = (a * Ac[d] + b * Bc[d]) * ip_;
            pp.PA[d] = P - Ac[d];
            pp.PB[d] = P - Bc[d];
            PC[d] = P - Cx[d];
          }
          pp.pref = 2.0 * pi * ip_ * K;
          potential_rys<LA + 1, LB + 1, double, (LA + LB + 1) / 2 + 1>(
              g.rys_table, pp, PC, [&](const auto &Ix, const auto &Iy, const auto &Iz) {
                using Arr = std::remove_cvref_t<decltype(Ix)>;
                const Arr *I[3] = {&Ix, &Iy, &Iz};
                for (int ia = 0; ia < NCA; ++ia) {
                  const auto ci = cart_powers(LA, ia);
                  const int i[3] = {ci.x, ci.y, ci.z};
                  for (int ib = 0; ib < NCB; ++ib) {
                    const double w = Dc[ia * NCB + ib];
                    const auto cj = cart_powers(LB, ib);
                    const int j[3] = {cj.x, cj.y, cj.z};
                    double v[3], dA[3], dB[3];
                    for (int d = 0; d < 3; ++d) {
                      const auto &Id = *I[d];
                      v[d] = Id[i[d]][j[d]];
                      dA[d] = 2.0 * a * Id[i[d] + 1][j[d]] - (i[d] > 0 ? i[d] * Id[i[d] - 1][j[d]] : 0.0);
                      dB[d] = 2.0 * b * Id[i[d]][j[d] + 1] - (j[d] > 0 ? j[d] * Id[i[d]][j[d] - 1] : 0.0);
                    }
                    for (int d = 0; d < 3; ++d) {
                      const int e = (d + 1) % 3, f = (d + 2) % 3;
                      gA[d] += w * dA[d] * v[e] * v[f];
                      gB[d] += w * dB[d] * v[e] * v[f];
                    }
                  }
                }
              });
        }
      for (int d = 0; d < 3; ++d) {
        if (gA[d] != 0.0)
          Kokkos::atomic_add(&g.G(3 * M + d, k), gA[d]);
        if (gB[d] != 0.0)
          Kokkos::atomic_add(&g.G(3 * N + d, k), gB[d]);
        if (C >= 0 && (gA[d] + gB[d]) != 0.0)
          Kokkos::atomic_add(&g.G(3 * C + d, k), -(gA[d] + gB[d]));
      }
    }
  }
};

// ---------------------------------------------------------------------------
// 6. Point-charge derivative matrices:
//    out(a, b, 3*A + x) = d/dR_{A,x} sum_k w_k <a| 1/|r - s_k| |b>
// ---------------------------------------------------------------------------
template <int LA, int LB> struct PointChargeDerivMatsKernel {
  static constexpr int NCA = ncart(LA), NCB = ncart(LB);
  PointChargeDerivMatsLaunch g;
  PairList pairs;

  KINT_FN void operator()(const int ip) const {
    const int sa = pairs(ip, 0), sb = pairs(ip, 1);
    const int M = g.shell_atom(sa), N = g.shell_atom(sb);
    const int fa = g.bs.first_bf(sa), fb = g.bs.first_bf(sb);
    double Ac[3], Bc[3], AB2 = 0.0;
    for (int d = 0; d < 3; ++d) {
      Ac[d] = g.bs.center(sa, d);
      Bc[d] = g.bs.center(sb, d);
      AB2 += (Ac[d] - Bc[d]) * (Ac[d] - Bc[d]);
    }
    const int pa0 = g.bs.first_prim(sa), pb0 = g.bs.first_prim(sb);
    const int nq = int(g.charges.extent(0));
    double totA[3][NCA * NCB] = {}, totB[3][NCA * NCB] = {};
    for (int k = 0; k < nq; ++k) {
      const int C = g.owner(k);
      if (M == N && M == C)
        continue;
      const double w = g.charges(k, 0);
      if (w == 0.0)
        continue;
      const double Cx[3] = {g.charges(k, 1), g.charges(k, 2), g.charges(k, 3)};
      double cA[3][NCA * NCB] = {}, cB[3][NCA * NCB] = {};
      for (int pa = pa0; pa < pa0 + g.bs.nprim(sa); ++pa)
        for (int pb = pb0; pb < pb0 + g.bs.nprim(sb); ++pb) {
          const double a = g.bs.exponent(pa), b = g.bs.exponent(pb);
          const double p = a + b, ip_ = 1.0 / p;
          const double K =
              g.bs.coefficient(pa) * g.bs.coefficient(pb) * Kokkos::exp(-a * b * ip_ * AB2);
          PrimPair<double> pp;
          pp.p = p;
          pp.a = p;
          pp.s = 1.0;
          pp.h = 0.5 * ip_;
          double PC[3];
          for (int d = 0; d < 3; ++d) {
            const double P = (a * Ac[d] + b * Bc[d]) * ip_;
            pp.PA[d] = P - Ac[d];
            pp.PB[d] = P - Bc[d];
            PC[d] = P - Cx[d];
          }
          pp.pref = w * 2.0 * pi * ip_ * K;
          potential_rys<LA + 1, LB + 1, double, (LA + LB + 1) / 2 + 1>(
              g.rys_table, pp, PC, [&](const auto &Ix, const auto &Iy, const auto &Iz) {
                using Arr = std::remove_cvref_t<decltype(Ix)>;
                const Arr *I[3] = {&Ix, &Iy, &Iz};
                for (int ia = 0; ia < NCA; ++ia) {
                  const auto ci = cart_powers(LA, ia);
                  const int i[3] = {ci.x, ci.y, ci.z};
                  for (int ib = 0; ib < NCB; ++ib) {
                    const auto cj = cart_powers(LB, ib);
                    const int j[3] = {cj.x, cj.y, cj.z};
                    double v[3], dA[3], dB[3];
                    for (int d = 0; d < 3; ++d) {
                      const auto &Id = *I[d];
                      v[d] = Id[i[d]][j[d]];
                      dA[d] = 2.0 * a * Id[i[d] + 1][j[d]] - (i[d] > 0 ? i[d] * Id[i[d] - 1][j[d]] : 0.0);
                      dB[d] = 2.0 * b * Id[i[d]][j[d] + 1] - (j[d] > 0 ? j[d] * Id[i[d]][j[d] - 1] : 0.0);
                    }
                    for (int d = 0; d < 3; ++d) {
                      const int e = (d + 1) % 3, f = (d + 2) % 3;
                      cA[d][ia * NCB + ib] += dA[d] * v[e] * v[f];
                      cB[d][ia * NCB + ib] += dB[d] * v[e] * v[f];
                    }
                  }
                }
              });
        }
      for (int d = 0; d < 3; ++d) {
        for (int m = 0; m < NCA * NCB; ++m) {
          totA[d][m] += cA[d][m];
          totB[d][m] += cB[d][m];
        }
        if (C >= 0) {
          double cC[NCA * NCB];
          for (int m = 0; m < NCA * NCB; ++m)
            cC[m] = -(cA[d][m] + cB[d][m]);
          transform_pair<LA, LB>(g.pure, cC, [&](int i, int j, double v) {
            g.out(fa + i, fb + j, 3 * C + d) += v;
            if (sa != sb)
              g.out(fb + j, fa + i, 3 * C + d) += v;
          });
        }
      }
    }
    for (int d = 0; d < 3; ++d) {
      transform_pair<LA, LB>(g.pure, totA[d], [&](int i, int j, double v) {
        g.out(fa + i, fb + j, 3 * M + d) += v;
        if (sa != sb)
          g.out(fb + j, fa + i, 3 * M + d) += v;
      });
      transform_pair<LA, LB>(g.pure, totB[d], [&](int i, int j, double v) {
        g.out(fa + i, fb + j, 3 * N + d) += v;
        if (sa != sb)
          g.out(fb + j, fa + i, 3 * N + d) += v;
      });
    }
  }
};

// ---------------------------------------------------------------------------
// 7. Batched point-charge matrices: out(a, b, v) = sum_k Q(k, v) <a|1/|r-s_k||b>
// ---------------------------------------------------------------------------
template <int LA, int LB> struct PointChargeMatsKernel {
  static constexpr int NCA = ncart(LA), NCB = ncart(LB);
  PointChargeMatsLaunch g;
  PairList pairs;

  KINT_FN void operator()(const int ip) const {
    const int sa = pairs(ip, 0), sb = pairs(ip, 1);
    const int fa = g.bs.first_bf(sa), fb = g.bs.first_bf(sb);
    const int nfa = nbf_shell(LA, g.pure), nfb = nbf_shell(LB, g.pure);
    double Ac[3], Bc[3], AB2 = 0.0;
    for (int d = 0; d < 3; ++d) {
      Ac[d] = g.bs.center(sa, d);
      Bc[d] = g.bs.center(sb, d);
      const double t = Ac[d] - Bc[d];
      AB2 += t * t;
    }
    const int pa0 = g.bs.first_prim(sa), npa = g.bs.nprim(sa);
    const int pb0 = g.bs.first_prim(sb), npb = g.bs.nprim(sb);
    const int npts = int(g.points.extent(0));
    constexpr double pi = 3.1415926535897932384626433832795;

    for (int k = 0; k < npts; ++k) {
      const double Cx[3] = {g.points(k, 0), g.points(k, 1), g.points(k, 2)};
      double cart[NCA * NCB] = {};
      for (int pa = 0; pa < npa; ++pa)
        for (int pb = 0; pb < npb; ++pb) {
          const double a = g.bs.exponent(pa0 + pa), b = g.bs.exponent(pb0 + pb);
          const double p = a + b, ip_ = 1.0 / p;
          const double K = g.bs.coefficient(pa0 + pa) * g.bs.coefficient(pb0 + pb) *
                           Kokkos::exp(-a * b * ip_ * AB2);
          if (Kokkos::fabs(K) < 1e-18)
            continue;
          PrimPair<double> pp;
          pp.p = p;
          pp.a = p;
          pp.s = 1.0;
          pp.h = 0.5 * ip_;
          double PC[3];
          for (int d = 0; d < 3; ++d) {
            const double P = (a * Ac[d] + b * Bc[d]) * ip_;
            pp.PA[d] = P - Ac[d];
            pp.PB[d] = P - Bc[d];
            PC[d] = P - Cx[d];
          }
          pp.pref = 2.0 * pi * ip_ * K;
          potential_rys<LA, LB, double, (LA + LB) / 2 + 1>(
              g.rys_table, pp, PC, [&](const auto &Ix, const auto &Iy, const auto &Iz) {
                for (int ia = 0; ia < NCA; ++ia) {
                  const auto ci = cart_powers(LA, ia);
                  for (int ib = 0; ib < NCB; ++ib) {
                    const auto cj = cart_powers(LB, ib);
                    cart[ia * NCB + ib] += Ix[ci.x][cj.x] * Iy[ci.y][cj.y] * Iz[ci.z][cj.z];
                  }
                }
              });
        }
      double blk[NCA * NCB];
      transform_pair<LA, LB>(g.pure, cart, [&](int i, int j, double v) { blk[i * nfb + j] = v; });
      for (int iv = 0; iv < g.nv; ++iv) {
        const double w = g.Q(k, iv);
        if (w == 0.0)
          continue;
        for (int i = 0; i < nfa; ++i)
          for (int j = 0; j < nfb; ++j) {
            const double val = w * blk[i * nfb + j];
            g.out(fa + i, fb + j, iv) += val;
            if (sa != sb)
              g.out(fb + j, fa + i, iv) += val;
          }
      }
    }
  }
};

} // namespace kint::detail

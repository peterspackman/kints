#pragma once
// The COSX exchange Hessian's derivative integrals, included only by the
// generated instance files, one class each. Both kernels differentiate the
// potential integrals A_ab(C) = (a| 1/|r - C| |b) through the second shell
// (B, the one of lower l, exponent b) and the point C:
//   d/dB_d (a|b) = 2b (a|b + 1_d) - b_d (a|b - 1_d),
//   d/dC_d sum_t E_t R_t = -sum_t E_t R_(t + e_d),
// the first shell's from translational invariance, d/dA = -d/dB - d/dC.
#include "core/hermite_coulomb.h"
#include "core/kernels_common.h"
#include "cosx/cosx_data.h"
#include <kint/core/hermite.h>
#include <kint/core/indexing.h>
#include <kint/core/spherical.h>

namespace kint::detail {

// Per axis, for powers i (on A) and j (on B): e0 = E^(ij), e1 its first B
// derivative 2b E^(i,j+1) - j E^(i,j-1), and e2 its second.
template <int LA, int LBX, typename T>
KINT_FN void cosx_axis_vectors(const HermiteE1D<LA, LBX, T> &E, int i, int j, T b2, T *e0, T *e1,
                               T *e2) {
  constexpr int NT = LA + LBX + 1;
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    const T ej = E(i, j, t);
    const T ejp = j + 1 <= LBX ? E(i, j + 1, t) : T(0);
    const T ejm = j >= 1 ? E(i, j - 1, t) : T(0);
    e0[t] = ej;
    e1[t] = b2 * ejp - T(j) * ejm;
    if (e2) {
      const T ejp2 = j + 2 <= LBX ? E(i, j + 2, t) : T(0);
      const T ejm2 = j >= 2 ? E(i, j - 2, t) : T(0);
      e2[t] = b2 * (b2 * ejp2 - T(j + 1) * ej) - T(j) * (b2 * ej - T(j - 1) * ejm2);
    }
  }
}

// Dynamic-bounds Hermite sum for higher angular momentum (NT > 6) where
// triple-nested #pragma unroll would generate thousands of instructions per call.
template <typename T>
KINT_FN T cosx_hsum_dyn(const T *ex, int nx, const T *ey, int ny, const T *ez, int nz, int sx,
                        int sy, int sz, int lr, const T *R) {
  const int sxy = sx + sy + sz;
  T s = 0;
  for (int t = 0; t < nx && t + sxy <= lr; ++t) {
    T su = 0;
    for (int u = 0; u < ny && t + u + sxy <= lr; ++u) {
      T sv = 0;
      const int vmax = lr - t - u - sxy + 1;
      const int nzv = nz < vmax ? nz : vmax;
      for (int v = 0; v < nzv; ++v)
        sv += ez[v] * R[hermite_index(t + sx, u + sy, v + sz)];
      su += ey[u] * sv;
    }
    s += ex[t] * su;
  }
  return s;
}

// sum_tuv ex_t ey_u ez_v R(t + SX, u + SY, v + SZ) over t < nx, u < ny,
// v < nz: the loops unrolled to NT per axis with the extents as guards, and
// terms past R's degree LR dropped, so every index is known at compile time.
template <int NT, int LR, int SX, int SY, int SZ, typename T>
KINT_FN T cosx_hsum_fixed(const T *ex, int nx, const T *ey, int ny, const T *ez, int nz,
                          const T *R) {
  if constexpr (NT > 6)
    return cosx_hsum_dyn(ex, nx, ey, ny, ez, nz, SX, SY, SZ, LR, R);
  T s = 0;
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    if (t + SX + SY + SZ > LR || t >= nx)
      continue;
    T su = 0;
#pragma unroll
    for (int u = 0; u < NT; ++u) {
      if (t + u + SX + SY + SZ > LR || u >= ny)
        continue;
      T sv = 0;
#pragma unroll
      for (int v = 0; v < NT; ++v)
        if (t + u + v + SX + SY + SZ <= LR && v < nz)
          sv += ez[v] * R[hermite_index(t + SX, u + SY, v + SZ)];
      su += ey[u] * sv;
    }
    s += ex[t] * su;
  }
  return s;
}

// The second derivatives' 21 sums: c < 6 B B (d <= f), 6 + 3 d + f B C,
// 15 + c' C C: per axis the B-derivative order o and the point's shift s.
struct CosxCombo {
  int o[3], s[3];
  bool neg;
};
KINT_FN constexpr CosxCombo cosx_combo(int c) {
  constexpr int D[6] = {0, 0, 0, 1, 1, 2}, F[6] = {0, 1, 2, 1, 2, 2};
  CosxCombo r{{0, 0, 0}, {0, 0, 0}, false};
  if (c < 6) {
    ++r.o[D[c]];
    ++r.o[F[c]];
  } else if (c < 15) {
    ++r.o[(c - 6) / 3];
    ++r.s[(c - 6) % 3];
    r.neg = true;
  } else {
    ++r.s[D[c - 15]];
    ++r.s[F[c - 15]];
  }
  return r;
}

// The primitive's exponent for the operator, its prefactor scaled to it
// (erf(omega r) / r when omega2 > 0).
KINT_FN double cosx_attenuated(double p, double omega2, double &pref) {
  if (omega2 > 0) {
    const double s = omega2 / (omega2 + p);
    pref *= Kokkos::sqrt(s);
    return s * p;
  }
  return p;
}

// one primitive pair at a point in the working precision: the operator's
// exponent and prefactor, the Hermite integrals R to LR and the E tables
// (b to LBX) per axis, from the fp64 primitive row and the point
template <int LR, int LA, int LBX, typename T> struct CosxPrim {
  T pref, b2;
  T R[nherm(LR)];
  HermiteE1D<LA, LBX, T> E[3];
  template <typename Boys>
  KINT_FN void compute(const double *pr, double beta, const double *C, double omega2,
                       const Boys *boys) {
    double pf = pr[1];
    const double alpha = cosx_attenuated(pr[0], omega2, pf);
    pref = T(pf);
    b2 = T(2.0 * beta);
    hermite_coulomb<LR, T>(boys, T(alpha), T(pr[2] - C[0]), T(pr[3] - C[1]), T(pr[4] - C[2]), R);
    const T inv2p = T(0.5 / pr[0]);
    for (int d = 0; d < 3; ++d)
      E[d].compute(inv2p, T(pr[5 + d]), T(pr[8 + d]));
  }
};

// 21 sums reduced at once
struct CosxS21 {
  double v[21];
  KINT_FN CosxS21 &operator+=(const CosxS21 &o) {
    for (int i = 0; i < 21; ++i)
      v[i] += o.v[i];
    return *this;
  }
};

} // namespace kint::detail

template <> struct Kokkos::reduction_identity<kint::detail::CosxS21> {
  KOKKOS_FORCEINLINE_FUNCTION static kint::detail::CosxS21 sum() { return {}; }
};

namespace kint::detail {

// TV_c += (dA/dX_c) V and TU_c += (dA/dX_c) U for the coordinates c of one
// atom: a team per (chunk batch, atom), over the class's pairs with a shell
// on the atom; each thread owns its points' columns. Real: the integrals'
// arithmetic (each pair's derivative block applied in fp64).
template <int LA, int LB, bool PURE, typename Real> struct CosxHessDerivKernel {
  static constexpr int NCA = ncart(LA), NCB = ncart(LB), NAB = NCA * NCB;
  static constexpr int NFA = PURE ? 2 * LA + 1 : NCA, NFB = PURE ? 2 * LB + 1 : NCB;
  static constexpr int L = LA + LB, NT = L + 3;
  CosxHessIntArgs k;
  using Team = Kokkos::TeamPolicy<ExecSpace>::member_type;

  KINT_FN bool keep(int ip, const float *mF) const {
    return k.cd.screen[COSX_SCREEN * size_t(ip)] * mF[k.cd.pa[ip]] * mF[k.cd.pb[ip]] >=
           float(k.thr);
  }

  KINT_FN void operator()(const Team &team) const {
    const int bl = team.league_rank() / k.natom, A = team.league_rank() % k.natom;
    const int b = k.b0 + bl;
    const int s0 = k.bo[b], np = k.bo[b + 1] - s0;
    const float *mF = k.maxF + size_t(bl) * k.nshell;
    const int q0 = k.atom_off[A], q1 = k.atom_off[A + 1];
    for (int t = team.team_rank(); t < np; t += team.team_size()) {
      const int gp = s0 + t;
      const double C[3] = {k.pts[4 * size_t(gp)], k.pts[4 * size_t(gp) + 1],
                           k.pts[4 * size_t(gp) + 2]};
      for (int q = q0; q < q1; ++q) {
        const int ip = k.atom_pairs[q];
        if (keep(ip, mF))
          pair(ip, A, gp - k.g0, C);
      }
    }
  }

  KINT_FN void pair(int ip, int A, int g, const double *C) const {
    const int sa = k.cd.pa[ip], sb = k.cd.pb[ip];
    const bool onA = k.shell_atom[sa] == A, onB = k.shell_atom[sb] == A;
    Real dB[3][NAB], dC[3][NAB];
    for (int d = 0; d < 3; ++d)
      for (int i = 0; i < NAB; ++i)
        dB[d][i] = dC[d][i] = Real(0);
    for (int q = k.cd.prim_off[ip]; q < k.cd.prim_off[ip + 1]; ++q) {
      CosxPrim<L + 1, LA, LB + 1, Real> pq;
      if constexpr (std::is_same_v<Real, float>)
        pq.compute(k.cd.prim + 11 * size_t(q), k.ab[2 * size_t(q) + 1], C, k.omega2, k.boys_f32);
      else
        pq.compute(k.cd.prim + 11 * size_t(q), k.ab[2 * size_t(q) + 1], C, k.omega2, k.boys);
      constexpr int NE = LA + LB + 2; // the e vectors' length
#pragma unroll 1
      for (int ia = 0; ia < NCA; ++ia) {
        const auto ci = cart_powers(LA, ia);
#pragma unroll 1
        for (int ib = 0; ib < NCB; ++ib) {
          const auto cj = cart_powers(LB, ib);
          const int I[3] = {ci.x, ci.y, ci.z}, J[3] = {cj.x, cj.y, cj.z};
          Real e[2][3][NE]; // [order][axis]
          int n0[3];
#pragma unroll
          for (int d = 0; d < 3; ++d) {
            cosx_axis_vectors<LA, LB + 1, Real>(pq.E[d], I[d], J[d], pq.b2, e[0][d], e[1][d],
                                                nullptr);
            n0[d] = I[d] + J[d] + 1;
          }
          const int iab = ia * NCB + ib;
          const Real *R = pq.R;
          // d < 3: B along d; d >= 3: the point along d - 3
          if constexpr (NE <= 6) {
            static_for<6>([&](auto c) {
              constexpr int d = decltype(c)::value;
              constexpr int o[3] = {d == 0, d == 1, d == 2}, sh[3] = {d == 3, d == 4, d == 5};
              const Real v = cosx_hsum_fixed<NE, L + 1, sh[0], sh[1], sh[2], Real>(
                  e[o[0]][0], n0[0] + o[0], e[o[1]][1], n0[1] + o[1], e[o[2]][2], n0[2] + o[2], R);
              if constexpr (d < 3)
                dB[d][iab] += pq.pref * v;
              else
                dC[d - 3][iab] -= pq.pref * v;
            });
          } else {
            for (int d = 0; d < 6; ++d) {
              const int o0 = d == 0, o1 = d == 1, o2 = d == 2;
              const int s0 = d == 3, s1 = d == 4, s2 = d == 5;
              const Real v = cosx_hsum_dyn(e[o0][0], n0[0] + o0, e[o1][1], n0[1] + o1, e[o2][2],
                                           n0[2] + o2, s0, s1, s2, L + 1, R);
              if (d < 3)
                dB[d][iab] += pq.pref * v;
              else
                dC[d - 3][iab] -= pq.pref * v;
            }
          }
        }
      }
    }
    const int fa = k.first_bf[sa], fb = k.first_bf[sb];
    const bool off = sa != sb;
    const size_t ld = size_t(k.np), cs = size_t(k.nbf) * ld;
    for (int d = 0; d < 3; ++d) {
      double X[NAB];
      for (int i = 0; i < NAB; ++i)
        X[i] = onA ? (onB ? 0.0 : -double(dB[d][i])) - double(dC[d][i]) : double(dB[d][i]);
      double tmp[NCA][NFB], blk[NFA][NFB];
      for (int ia = 0; ia < NCA; ++ia)
        to_shell_functions<LB>(
            PURE, [&](int c) { return X[ia * NCB + c]; }, [&](int j, double v) { tmp[ia][j] = v; });
      for (int j = 0; j < NFB; ++j)
        to_shell_functions<LA>(
            PURE, [&](int c) { return tmp[c][j]; }, [&](int i, double v) { blk[i][j] = v; });
      double *tv = k.TV + (3 * A + d) * cs, *tu = k.TU + (3 * A + d) * cs;
      for (int i = 0; i < NFA; ++i) {
        double sv = 0, su = 0;
        for (int j = 0; j < NFB; ++j) {
          sv += blk[i][j] * k.V[g + ld * (fb + j)];
          su += blk[i][j] * k.U[g + ld * (fb + j)];
        }
        tv[g + ld * (fa + i)] += sv;
        tu[g + ld * (fa + i)] += su;
      }
      if (off)
        for (int j = 0; j < NFB; ++j) {
          double sv = 0, su = 0;
          for (int i = 0; i < NFA; ++i) {
            sv += blk[i][j] * k.V[g + ld * (fa + i)];
            su += blk[i][j] * k.U[g + ld * (fa + i)];
          }
          tv[g + ld * (fb + j)] += sv;
          tu[g + ld * (fb + j)] += su;
        }
    }
  }
};

// sum_g sum_ab W_ab d2 A_ab / dX dY, W = w (u_a v_b + v_a u_b) (halved for
// one shell twice), for X, Y among the pair's centres and the point, which
// moves with its atom. A team of NW warps per (chunk batch, segment of the
// class's pairs), a warp per pair with its lanes over the batch's points;
// the pair's 21 sums (B B, B C, C C) reduced over the lanes, their 3x3
// blocks added to the warp's own [3 natom]^2 row by the lanes together.
template <int LA, int LB, bool PURE, typename Real> struct CosxHessSecondKernel {
  static constexpr int NCA = ncart(LA), NCB = ncart(LB), NAB = NCA * NCB;
  static constexpr int NFA = PURE ? 2 * LA + 1 : NCA, NFB = PURE ? 2 * LB + 1 : NCB;
  static constexpr int L = LA + LB, NT = L + 3;
  static constexpr int NW = 4, LANES = 32;
  CosxHessIntArgs k;
  using Team = Kokkos::TeamPolicy<ExecSpace>::member_type;

  KINT_FN bool keep(int ip, const float *mF) const {
    return k.cd.screen[COSX_SCREEN * size_t(ip)] * mF[k.cd.pa[ip]] * mF[k.cd.pb[ip]] >=
           float(k.thr);
  }

  KINT_FN void operator()(const Team &team) const {
    const int row = team.league_rank(), bl = row / k.nseg, seg = row % k.nseg;
    const int b = k.b0 + bl, P = k.batch_atom[b];
    const int s0 = k.bo[b], np = k.bo[b + 1] - s0;
    const int per = (k.cd.npairs + k.nseg - 1) / k.nseg;
    const int q0 = seg * per, q1 = Kokkos::min(k.cd.npairs, q0 + per);
    const float *mF = k.maxF + size_t(bl) * k.nshell;
    const int w = team.team_rank();
    const int n3 = 3 * k.natom;
    double *H = k.rows + (size_t(row) * NW + w) * n3 * n3;
    for (int ip = q0 + w; ip < q1; ip += NW) {
      if (!keep(ip, mF))
        continue;
      CosxS21 res;
      Kokkos::parallel_reduce(
          Kokkos::ThreadVectorRange(team, np),
          [&](const int t, CosxS21 &a) { point(ip, s0 + t, a.v); }, Kokkos::Sum<CosxS21>(res));
      add(team, H, n3, ip, P, res.v);
    }
  }

  // the pair's 3x3 blocks over (A, B, point) to the atoms, the point's to P:
  // merged over coinciding atoms, then a lane per entry
  KINT_FN void add(const Team &team, double *H, int n3, int ip, int P, const double *s) const {
    constexpr int sym3[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
    double blk[3][3][3][3]; // [i][j][d][f], i, j: A, B, C
    for (int d = 0; d < 3; ++d)
      for (int f = 0; f < 3; ++f) {
        blk[1][1][d][f] = s[sym3[d][f]];
        blk[1][2][d][f] = s[6 + 3 * d + f];
        blk[2][1][d][f] = s[6 + 3 * f + d];
        blk[2][2][d][f] = s[15 + sym3[d][f]];
      }
    for (int d = 0; d < 3; ++d)
      for (int f = 0; f < 3; ++f) {
        // d/dA = -d/dB - d/dC on either side
        blk[0][1][d][f] = -blk[1][1][d][f] - blk[2][1][d][f];
        blk[0][2][d][f] = -blk[1][2][d][f] - blk[2][2][d][f];
      }
    for (int d = 0; d < 3; ++d)
      for (int f = 0; f < 3; ++f) {
        blk[1][0][d][f] = blk[0][1][f][d];
        blk[2][0][d][f] = blk[0][2][f][d];
        blk[0][0][d][f] = -blk[0][1][d][f] - blk[0][2][d][f];
      }
    const int at[3] = {k.shell_atom[k.cd.pa[ip]], k.shell_atom[k.cd.pb[ip]], P};
    int u[3], nu = 0, map[3];
    for (int i = 0; i < 3; ++i) {
      int m = -1;
      for (int j = 0; j < nu; ++j)
        if (u[j] == at[i])
          m = j;
      if (m < 0) {
        m = nu;
        u[nu++] = at[i];
      }
      map[i] = m;
    }
    double M[3][3][3][3] = {};
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        for (int d = 0; d < 3; ++d)
          for (int f = 0; f < 3; ++f)
            M[map[i]][map[j]][d][f] += blk[i][j][d][f];
    Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, nu * nu * 9), [&](const int e) {
      const int f = e % 3, d = (e / 3) % 3, j = (e / 9) % nu, i = e / (9 * nu);
      H[(3 * u[i] + d) + size_t(n3) * (3 * u[j] + f)] += M[i][j][d][f];
    });
  }

  KINT_FN void point(int ip, int gp, double *acc) const {
    const int sa = k.cd.pa[ip], sb = k.cd.pb[ip];
    const int fa = k.first_bf[sa], fb = k.first_bf[sb];
    const int g = gp - k.g0;
    const size_t ld = size_t(k.np);
    const double w = k.pts[4 * size_t(gp) + 3] * (sa == sb ? 0.5 : 1.0);
    Real Wc[NAB];
    {
      double ws[NFA * NFB], tb[NFA * NCB];
      for (int i = 0; i < NFA; ++i) {
        const double ua = k.U[g + ld * (fa + i)], va = k.V[g + ld * (fa + i)];
        for (int j = 0; j < NFB; ++j)
          ws[i * NFB + j] = w * (ua * k.V[g + ld * (fb + j)] + va * k.U[g + ld * (fb + j)]);
      }
      for (int i = 0; i < NFA; ++i)
        from_shell_functions<LB>(
            PURE, [&](int j) { return ws[i * NFB + j]; },
            [&](int cb, double v) { tb[i * NCB + cb] = v; });
      for (int cb = 0; cb < NCB; ++cb)
        from_shell_functions<LA>(
            PURE, [&](int i) { return tb[i * NCB + cb]; },
            [&](int ca, double v) { Wc[ca * NCB + cb] = Real(v); });
    }
    const double C[3] = {k.pts[4 * size_t(gp)], k.pts[4 * size_t(gp) + 1],
                         k.pts[4 * size_t(gp) + 2]};
    Real sum[21] = {};
    for (int q = k.cd.prim_off[ip]; q < k.cd.prim_off[ip + 1]; ++q) {
      CosxPrim<L + 2, LA, LB + 2, Real> pq;
      if constexpr (std::is_same_v<Real, float>)
        pq.compute(k.cd.prim + 11 * size_t(q), k.ab[2 * size_t(q) + 1], C, k.omega2, k.boys_f32);
      else
        pq.compute(k.cd.prim + 11 * size_t(q), k.ab[2 * size_t(q) + 1], C, k.omega2, k.boys);
      const Real *R = pq.R;
#pragma unroll 1
      for (int ia = 0; ia < NCA; ++ia) {
        const auto ci = cart_powers(LA, ia);
#pragma unroll 1
        for (int ib = 0; ib < NCB; ++ib) {
          const Real wab = pq.pref * Wc[ia * NCB + ib];
          if (wab == Real(0))
            continue;
          const auto cj = cart_powers(LB, ib);
          const int I[3] = {ci.x, ci.y, ci.z}, J[3] = {cj.x, cj.y, cj.z};
          Real e[3][3][NT]; // [order][axis]
          int n[3];
#pragma unroll
          for (int d = 0; d < 3; ++d) {
            cosx_axis_vectors<LA, LB + 2, Real>(pq.E[d], I[d], J[d], pq.b2, e[0][d], e[1][d],
                                                e[2][d]);
            n[d] = I[d] + J[d] + 1;
          }
          if constexpr (NT <= 6) {
            static_for<21>([&](auto c) {
              constexpr CosxCombo q = cosx_combo(decltype(c)::value);
              const Real v = cosx_hsum_fixed<NT, L + 2, q.s[0], q.s[1], q.s[2], Real>(
                  e[q.o[0]][0], n[0] + q.o[0], e[q.o[1]][1], n[1] + q.o[1], e[q.o[2]][2],
                  n[2] + q.o[2], R);
              if constexpr (q.neg)
                sum[decltype(c)::value] -= wab * v;
              else
                sum[decltype(c)::value] += wab * v;
            });
          } else {
            for (int c = 0; c < 21; ++c) {
              const CosxCombo q = cosx_combo(c);
              const Real v = cosx_hsum_dyn(e[q.o[0]][0], n[0] + q.o[0], e[q.o[1]][1],
                                           n[1] + q.o[1], e[q.o[2]][2], n[2] + q.o[2], q.s[0],
                                           q.s[1], q.s[2], L + 2, R);
              sum[c] += q.neg ? -(wab * v) : (wab * v);
            }
          }
        }
      }
    }
    for (int i = 0; i < 21; ++i)
      acc[i] += double(sum[i]);
  }
};

template <int LA, int LB, bool PURE> void launch_cosx_hess_deriv(const CosxHessIntArgs &a) {
  if (a.nb <= 0 || a.cd.npairs <= 0)
    return;
  auto run = [&](auto real) {
    using K = CosxHessDerivKernel<LA, LB, PURE, decltype(real)>;
    Kokkos::parallel_for("kint::cosx::hess_deriv",
                         Kokkos::TeamPolicy<ExecSpace>(a.nb * a.natom, a.team), K{a});
  };
  if (a.f32)
    run(0.0f);
  else
    run(0.0);
}

template <int LA, int LB, bool PURE> void launch_cosx_hess_second(const CosxHessIntArgs &a) {
  if (a.nb <= 0 || a.cd.npairs <= 0)
    return;
  auto run = [&](auto real) {
    using K = CosxHessSecondKernel<LA, LB, PURE, decltype(real)>;
    Kokkos::parallel_for(
        "kint::cosx::hess_second",
        Kokkos::TeamPolicy<ExecSpace>(a.nb * a.nseg, K::NW, K::LANES), K{a});
  };
  if (a.f32)
    run(0.0f);
  else
    run(0.0);
}

} // namespace kint::detail

#define KINT_INSTANTIATE_COSX_HESS_DEV(LA, LB, PURE)                                               \
  template void launch_cosx_hess_deriv<LA, LB, PURE>(const CosxHessIntArgs &a);                    \
  template void launch_cosx_hess_second<LA, LB, PURE>(const CosxHessIntArgs &a);

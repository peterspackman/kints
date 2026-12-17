#pragma once
// The COSX exchange Hessian's derivative integrals, included only by the
// generated instance files, one class each. Both kernels differentiate the
// potential integrals A_ab(C) = (a| 1/|r - C| |b) through the second shell
// (B, the one of lower l, exponent b) and the point C:
//   d/dB_d (a|b) = 2b (a|b + 1_d) - b_d (a|b - 1_d),
//   d/dC_d sum_t E_t R_t = -sum_t E_t R_(t + e_d),
// the first shell's from translational invariance, d/dA = -d/dB - d/dC.
#include "core/hermite_coulomb.h"
#include "cosx/cosx_data.h"
#include <kint/core/hermite.h>
#include <kint/core/indexing.h>
#include <kint/core/spherical.h>

namespace kint::detail {

// Per axis, for powers i (on A) and j (on B): e0 = E^(ij), e1 its first B
// derivative 2b E^(i,j+1) - j E^(i,j-1), and e2 its second.
template <int LA, int LBX>
KINT_FN void cosx_axis_vectors(const HermiteE1D<LA, LBX, double> &E, int i, int j, double b2,
                               double *e0, double *e1, double *e2) {
  constexpr int NT = LA + LBX + 1;
  for (int t = 0; t < NT; ++t) {
    const double ej = E(i, j, t);
    const double ejp = j + 1 <= LBX ? E(i, j + 1, t) : 0.0;
    const double ejm = j >= 1 ? E(i, j - 1, t) : 0.0;
    e0[t] = ej;
    e1[t] = b2 * ejp - j * ejm;
    if (e2) {
      const double ejp2 = j + 2 <= LBX ? E(i, j + 2, t) : 0.0;
      const double ejm2 = j >= 2 ? E(i, j - 2, t) : 0.0;
      e2[t] = b2 * (b2 * ejp2 - (j + 1) * ej) - j * (b2 * ej - (j - 1) * ejm2);
    }
  }
}

// sum_tuv ex_t ey_u ez_v R(t + sx, u + sy, v + sz)
KINT_FN double cosx_hsum(const double *ex, int nx, const double *ey, int ny, const double *ez,
                         int nz, const double *R, int sx, int sy, int sz) {
  double s = 0;
  for (int t = 0; t < nx; ++t) {
    const double a = ex[t];
    if (a == 0.0)
      continue;
    double su = 0;
    for (int u = 0; u < ny; ++u) {
      const double b = ey[u];
      if (b == 0.0)
        continue;
      double sv = 0;
      for (int v = 0; v < nz; ++v)
        sv += ez[v] * R[hermite_index(t + sx, u + sy, v + sz)];
      su += b * sv;
    }
    s += a * su;
  }
  return s;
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

// TV_c += (dA/dX_c) V and TU_c += (dA/dX_c) U for the coordinates c of one
// atom: a team per (chunk batch, atom), over the class's pairs with a shell
// on the atom; each thread owns its points' columns.
template <int LA, int LB, bool PURE> struct CosxHessDerivKernel {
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
    double dB[3][NAB], dC[3][NAB];
    for (int d = 0; d < 3; ++d)
      for (int i = 0; i < NAB; ++i)
        dB[d][i] = dC[d][i] = 0.0;
    for (int q = k.cd.prim_off[ip]; q < k.cd.prim_off[ip + 1]; ++q) {
      const double *pr = k.cd.prim + 11 * size_t(q);
      const double p = pr[0], b2 = 2.0 * k.ab[2 * size_t(q) + 1];
      double pref = pr[1];
      const double alpha = cosx_attenuated(p, k.omega2, pref);
      double R[nherm(L + 1)];
      hermite_coulomb<L + 1, double>(k.boys, alpha, pr[2] - C[0], pr[3] - C[1], pr[4] - C[2], R);
      HermiteE1D<LA, LB + 1, double> E[3];
      for (int d = 0; d < 3; ++d)
        E[d].compute(0.5 / p, pr[5 + d], pr[8 + d]);
      for (int ia = 0; ia < NCA; ++ia) {
        const auto ci = cart_powers(LA, ia);
        for (int ib = 0; ib < NCB; ++ib) {
          const auto cj = cart_powers(LB, ib);
          const int I[3] = {ci.x, ci.y, ci.z}, J[3] = {cj.x, cj.y, cj.z};
          double e0[3][NT], e1[3][NT];
          int n0[3];
          for (int d = 0; d < 3; ++d) {
            cosx_axis_vectors<LA, LB + 1>(E[d], I[d], J[d], b2, e0[d], e1[d], nullptr);
            n0[d] = I[d] + J[d] + 1;
          }
          const int iab = ia * NCB + ib;
          dB[0][iab] += pref * cosx_hsum(e1[0], n0[0] + 1, e0[1], n0[1], e0[2], n0[2], R, 0, 0, 0);
          dB[1][iab] += pref * cosx_hsum(e0[0], n0[0], e1[1], n0[1] + 1, e0[2], n0[2], R, 0, 0, 0);
          dB[2][iab] += pref * cosx_hsum(e0[0], n0[0], e0[1], n0[1], e1[2], n0[2] + 1, R, 0, 0, 0);
          for (int d = 0; d < 3; ++d)
            dC[d][iab] -=
                pref * cosx_hsum(e0[0], n0[0], e0[1], n0[1], e0[2], n0[2], R, d == 0, d == 1, d == 2);
        }
      }
    }
    const int fa = k.first_bf[sa], fb = k.first_bf[sb];
    const bool off = sa != sb;
    const size_t ld = size_t(k.np), cs = size_t(k.nbf) * ld;
    for (int d = 0; d < 3; ++d) {
      double X[NAB];
      for (int i = 0; i < NAB; ++i)
        X[i] = onA ? (onB ? 0.0 : -dB[d][i]) - dC[d][i] : dB[d][i];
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
// moves with its atom: a team per (chunk batch, segment of the class's
// pairs), each owning a [3 natom]^2 row; the 21 sums of each pair (B B, B C,
// C C) reduced over the team through scratch.
template <int LA, int LB, bool PURE> struct CosxHessSecondKernel {
  static constexpr int NCA = ncart(LA), NCB = ncart(LB), NAB = NCA * NCB;
  static constexpr int NFA = PURE ? 2 * LA + 1 : NCA, NFB = PURE ? 2 * LB + 1 : NCB;
  static constexpr int L = LA + LB, NT = L + 3;
  CosxHessIntArgs k;
  using Team = Kokkos::TeamPolicy<ExecSpace>::member_type;
  using Scratch = Kokkos::View<double *, typename ExecSpace::scratch_memory_space,
                               Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  static size_t scratch_bytes(int team) { return Scratch::shmem_size(21 * size_t(team + 1)); }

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
    const int tid = team.team_rank(), nt = team.team_size();
    Scratch red(team.team_scratch(0), 21 * size_t(nt + 1));
    const int n3 = 3 * k.natom;
    double *H = k.rows + size_t(row) * n3 * n3;
    for (int ip = q0; ip < q1; ++ip) {
      if (!keep(ip, mF))
        continue;
      double acc[21] = {};
      for (int t = tid; t < np; t += nt)
        point(ip, s0 + t, acc);
      for (int i = 0; i < 21; ++i)
        red(21 * tid + i) = acc[i];
      team.team_barrier();
      if (tid < 21) {
        double s = 0;
        for (int r = 0; r < nt; ++r)
          s += red(21 * r + tid);
        red(21 * nt + tid) = s;
      }
      team.team_barrier();
      if (tid == 0)
        add(H, n3, ip, P, &red(21 * nt));
      team.team_barrier();
    }
  }

  // the pair's 3x3 blocks over (A, B, point) to the atoms, the point's to P
  KINT_FN void add(double *H, int n3, int ip, int P, const double *s) const {
    constexpr int sym3[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
    double blk[3][3][3][3]; // [i][j][d][f], i, j: A, B, C
    for (int d = 0; d < 3; ++d)
      for (int f = 0; f < 3; ++f) {
        const double bb = s[sym3[d][f]], bc = s[6 + 3 * d + f], cb = s[6 + 3 * f + d],
                     cc = s[15 + sym3[d][f]];
        blk[1][1][d][f] = bb;
        blk[1][2][d][f] = bc;
        blk[2][1][d][f] = cb;
        blk[2][2][d][f] = cc;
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
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        for (int d = 0; d < 3; ++d)
          for (int f = 0; f < 3; ++f)
            H[(3 * at[i] + d) + size_t(n3) * (3 * at[j] + f)] += blk[i][j][d][f];
  }

  KINT_FN void point(int ip, int gp, double *acc) const {
    const int sa = k.cd.pa[ip], sb = k.cd.pb[ip];
    const int fa = k.first_bf[sa], fb = k.first_bf[sb];
    const int g = gp - k.g0;
    const size_t ld = size_t(k.np);
    const double w = k.pts[4 * size_t(gp) + 3] * (sa == sb ? 0.5 : 1.0);
    double Wc[NAB];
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
            [&](int ca, double v) { Wc[ca * NCB + cb] = v; });
    }
    const double C[3] = {k.pts[4 * size_t(gp)], k.pts[4 * size_t(gp) + 1],
                         k.pts[4 * size_t(gp) + 2]};
    for (int q = k.cd.prim_off[ip]; q < k.cd.prim_off[ip + 1]; ++q) {
      const double *pr = k.cd.prim + 11 * size_t(q);
      const double p = pr[0], b2 = 2.0 * k.ab[2 * size_t(q) + 1];
      double pref = pr[1];
      const double alpha = cosx_attenuated(p, k.omega2, pref);
      double R[nherm(L + 2)];
      hermite_coulomb<L + 2, double>(k.boys, alpha, pr[2] - C[0], pr[3] - C[1], pr[4] - C[2], R);
      HermiteE1D<LA, LB + 2, double> E[3];
      for (int d = 0; d < 3; ++d)
        E[d].compute(0.5 / p, pr[5 + d], pr[8 + d]);
      for (int ia = 0; ia < NCA; ++ia) {
        const auto ci = cart_powers(LA, ia);
        for (int ib = 0; ib < NCB; ++ib) {
          const double wab = pref * Wc[ia * NCB + ib];
          if (wab == 0.0)
            continue;
          const auto cj = cart_powers(LB, ib);
          const int I[3] = {ci.x, ci.y, ci.z}, J[3] = {cj.x, cj.y, cj.z};
          double e[3][3][NT]; // [order][axis]
          int n[3];
          for (int d = 0; d < 3; ++d) {
            cosx_axis_vectors<LA, LB + 2>(E[d], I[d], J[d], b2, e[0][d], e[1][d], e[2][d]);
            n[d] = I[d] + J[d] + 1;
          }
          // B B: the orders of each axis, d and f
          constexpr int sym3[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
          for (int d = 0; d < 3; ++d)
            for (int f = d; f < 3; ++f) {
              int o[3] = {0, 0, 0};
              ++o[d];
              ++o[f];
              acc[sym3[d][f]] +=
                  wab * cosx_hsum(e[o[0]][0], n[0] + o[0], e[o[1]][1], n[1] + o[1], e[o[2]][2],
                                  n[2] + o[2], R, 0, 0, 0);
            }
          // B C: B's derivative along d, the point's along f
          for (int d = 0; d < 3; ++d) {
            int o[3] = {0, 0, 0};
            ++o[d];
            for (int f = 0; f < 3; ++f)
              acc[6 + 3 * d + f] -=
                  wab * cosx_hsum(e[o[0]][0], n[0] + o[0], e[o[1]][1], n[1] + o[1], e[o[2]][2],
                                  n[2] + o[2], R, f == 0, f == 1, f == 2);
          }
          // C C
          for (int d = 0; d < 3; ++d)
            for (int f = d; f < 3; ++f)
              acc[15 + sym3[d][f]] +=
                  wab * cosx_hsum(e[0][0], n[0], e[0][1], n[1], e[0][2], n[2], R,
                                  (d == 0) + (f == 0), (d == 1) + (f == 1), (d == 2) + (f == 2));
        }
      }
    }
  }
};

template <int LA, int LB, bool PURE> void launch_cosx_hess_deriv(const CosxHessIntArgs &a) {
  using K = CosxHessDerivKernel<LA, LB, PURE>;
  if (a.nb > 0 && a.cd.npairs > 0)
    Kokkos::parallel_for("kint::cosx::hess_deriv",
                         Kokkos::TeamPolicy<ExecSpace>(a.nb * a.natom, a.team), K{a});
}

template <int LA, int LB, bool PURE> void launch_cosx_hess_second(const CosxHessIntArgs &a) {
  using K = CosxHessSecondKernel<LA, LB, PURE>;
  if (a.nb > 0 && a.cd.npairs > 0)
    Kokkos::parallel_for("kint::cosx::hess_second",
                         Kokkos::TeamPolicy<ExecSpace>(a.nb * a.nseg, a.team)
                             .set_scratch_size(0, Kokkos::PerTeam(K::scratch_bytes(a.team))),
                         K{a});
}

} // namespace kint::detail

#define KINT_INSTANTIATE_COSX_HESS_DEV(LA, LB, PURE)                                               \
  template void launch_cosx_hess_deriv<LA, LB, PURE>(const CosxHessIntArgs &a);                    \
  template void launch_cosx_hess_second<LA, LB, PURE>(const CosxHessIntArgs &a);

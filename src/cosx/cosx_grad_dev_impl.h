#pragma once
// The COSX derivative-integral kernel itself: included only by the
// generated instance files, one class each.
#include "core/hermite_coulomb.h"
#include "cosx/kernels_cosx_grad_dev.h"

namespace kint::detail {

// The derivatives of sum_g sum_ab A_ab(g) W_ab(g), W = Fu_a F_b + F_a Fu_b
// (halved for sa = sb), with respect to the pair's centres, by the Hermite
// density g_t = sum_ab W_ab E_ab,t as in kernels_cosx_grad.h: with X the
// centre of lower l (exponent x),
//   d/dX_d = 2x X_PX,d g.R + 2x sum_t t_d g_t R_(t-e_d) + (x/p) g.R_(+e_d)
//            - sum_ab W_ab a_d E^(a-e_d, b).R      (a the power on X)
//   d/dA_d + d/dB_d = g.R_(+e_d).
// A team per (grid batch, segment of the class's pairs), a thread per
// point: the segment's pairs that pass the screen on the batch, compacted
// a tile at a time, each pair's E in team scratch per primitive, its six
// sums reduced over the team and added to the rows of its shells.
// Real: the arithmetic per point and primitive (float: F, Fu, primitive rows
// and Boys table in float, each pair's sums added to double).
template <int LA, int LB, bool PURE, typename Real = double> struct CosxGradDevKernel {
  static constexpr bool F32 = std::is_same_v<Real, float>;
  static constexpr int NCA = ncart(LA), NCB = ncart(LB), NAB = NCA * NCB;
  static constexpr int NFA = PURE ? 2 * LA + 1 : NCA, NFB = PURE ? 2 * LB + 1 : NCB;
  static constexpr int L = LA + LB, NH = nherm(L), NH1 = nherm(L + 1);
  static constexpr bool XB = LB < LA;
  static constexpr int TILE = 128;
  static constexpr int UNROLL = 60; // Cartesian pairs unrolled at compile time
  static constexpr int NE = 3 * (LA + 1) * (LB + 1) * (L + 1);
  // primitives whose E share one pass through team scratch (~16 KB)
  static constexpr int NQ = 2048 / NE > 0 ? (2048 / NE < 64 ? 2048 / NE : 64) : 1;
  CosxGradDevArgs k;
  using Team = Kokkos::TeamPolicy<ExecSpace>::member_type;
  using Scratch = Kokkos::View<Real *, typename ExecSpace::scratch_memory_space,
                               Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using IScratch = Kokkos::View<int *, typename ExecSpace::scratch_memory_space,
                                Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  static size_t scratch_bytes() {
    return Scratch::shmem_size(NE * NQ) + IScratch::shmem_size(TILE + 1);
  }

  KINT_FN bool keep(int ip, const float *mF, float cutoff) const {
    const float ch = k.cd.screen[COSX_SCREEN * size_t(ip)];
    return ch * mF[k.cd.pa[ip]] * mF[k.cd.pb[ip]] >= cutoff;
  }

  KINT_FN void operator()(const Team &team) const {
    const int row = team.league_rank(), bl = row / k.nseg, seg = row % k.nseg;
    const int b = k.b0 + bl, tid = team.team_rank();
    const int s0 = k.bo(b), np = k.bo(b + 1) - s0;
    const int per = (k.cd.npairs + k.nseg - 1) / k.nseg;
    const int q0 = seg * per, q1 = Kokkos::min(k.cd.npairs, q0 + per);
    const float cutoff = float(k.thr);
    const float *mF = k.maxF + size_t(bl) * k.nshell;
    Scratch E(team.team_scratch(0), NE * NQ);
    IScratch idx(team.team_scratch(0), TILE + 1);
    const bool on = tid < np;
    const int gp = s0 + (on ? tid : 0), gl = gp - k.g0;
    const double C[3] = {k.pts(gp, 0), k.pts(gp, 1), k.pts(gp, 2)};
    float Cf[6];
    for (int d = 0; d < 3; ++d) {
      Cf[d] = float(C[d]);
      Cf[3 + d] = float(C[d] - double(Cf[d]));
    }
    for (int t0 = q0; t0 < q1; t0 += TILE) {
      const int nt = Kokkos::min(int(TILE), q1 - t0);
      team.team_barrier();
      Kokkos::parallel_scan(Kokkos::TeamThreadRange(team, nt),
                            [&](const int i, int &off, const bool final) {
                              const int pass = keep(t0 + i, mF, cutoff) ? 1 : 0;
                              if (final && pass)
                                idx(off) = t0 + i;
                              off += pass;
                              if (final && i == nt - 1)
                                idx(int(TILE)) = off;
                            });
      team.team_barrier();
      const int ns = idx(int(TILE));
      for (int e = 0; e < ns; ++e) {
        const int ip = idx(e);
        Real gp[6] = {};
        pair(team, ip, on, gl, C, Cf, E, gp);
        Six g6;
        if constexpr (F32) {
          SixF s6{};
          for (int i = 0; i < 6; ++i)
            s6.hi[i] = gp[i];
          team.team_reduce(Kokkos::Sum<SixF>(s6));
          if (tid == 0)
            for (int i = 0; i < 6; ++i)
              g6.v[i] = double(s6.hi[i]) + double(s6.lo[i]);
        } else {
          for (int i = 0; i < 6; ++i)
            g6.v[i] = gp[i];
          team.team_reduce(Kokkos::Sum<Six>(g6));
        }
        if (tid == 0) {
          const int sa = k.cd.pa[ip], sb = k.cd.pb[ip];
          for (int d = 0; d < 3; ++d) {
            k.rows(row, sa, d) += g6.v[d];
            k.rows(row, sb, d) += g6.v[3 + d] - g6.v[d];
            k.rows(row, k.nshell, d) -= g6.v[3 + d];
          }
        }
      }
    }
  }

  KINT_FN static Real ent(const Real *E, int d, int i, int j, int t) {
    return E[((d * (LA + 1) + i) * (LB + 1) + j) * (L + 1) + t];
  }

  // pair ip at this thread's point: d/dA into g[0..2], d/dA + d/dB into g[3..5]
  KINT_FN void pair(const Team &team, int ip, bool on, int gl, const double *C, const float *Cf,
                    const Scratch &E, Real *g) const {
    const int sa = k.cd.pa[ip], sb = k.cd.pb[ip];
    const int fa = k.first_bf[sa], fb = k.first_bf[sb];
    const Real half = sa == sb ? Real(0.5) : Real(1);
    const size_t ld = size_t(k.ld);
    const Real *F, *Fu;
    if constexpr (F32) {
      F = k.Ff;
      Fu = k.Fuf;
    } else {
      F = k.F;
      Fu = k.Fu;
    }
    // the weights in the Cartesian components of both shells
    Real Wc[NAB];
    if (on) {
      Real Fa[NFA], Fua[NFA], ws[NFA * NFB], tb[NFA * NCB];
      for (int i = 0; i < NFA; ++i) {
        Fa[i] = F[gl + ld * (fa + i)];
        Fua[i] = Fu[gl + ld * (fa + i)];
      }
      for (int j = 0; j < NFB; ++j) {
        const Real f = F[gl + ld * (fb + j)], fu = Fu[gl + ld * (fb + j)];
        for (int i = 0; i < NFA; ++i)
          ws[i * NFB + j] = half * (Fua[i] * f + Fa[i] * fu);
      }
      for (int i = 0; i < NFA; ++i)
        from_shell_functions<LB>(
            PURE, [&](int j) { return ws[i * NFB + j]; },
            [&](int cb, Real v) { tb[i * NCB + cb] = v; });
      for (int cb = 0; cb < NCB; ++cb)
        from_shell_functions<LA>(
            PURE, [&](int i) { return tb[i * NCB + cb]; },
            [&](int ca, Real v) { Wc[ca * NCB + cb] = v; });
    }
    const int qa = k.cd.prim_off[ip], qb = k.cd.prim_off[ip + 1];
    for (int q0 = qa; q0 < qb; q0 += NQ) {
      const int nq = Kokkos::min(int(NQ), qb - q0);
      team.team_barrier(); // the previous primitives are done with E
      for (int w = team.team_rank(); w < 3 * nq; w += team.team_size()) {
        const int d = w % 3, qq = w / 3;
        HermiteE1D<LA, LB, Real> Ed;
        if constexpr (F32) {
          const float *pr = k.cd.primf + 16 * size_t(q0 + qq);
          Ed.compute(pr[14], pr[8 + d], pr[11 + d]);
        } else {
          const double *pr = k.cd.prim + 11 * size_t(q0 + qq);
          Ed.compute(0.5 / pr[0], pr[5 + d], pr[8 + d]);
        }
        Real *Eq = E.data() + size_t(qq) * NE;
        for (int i = 0; i <= LA; ++i)
          for (int j = 0; j <= LB; ++j)
            for (int t = 0; t <= L; ++t)
              Eq[((d * (LA + 1) + i) * (LB + 1) + j) * (L + 1) + t] =
                  t <= i + j ? Ed(i, j, t) : Real(0);
      }
      team.team_barrier();
      if (on) {
        Real gq[6] = {};
        for (int q = q0; q < q0 + nq; ++q)
          prim(q, E.data() + size_t(q - q0) * NE, Wc, C, Cf, gq);
        for (int i = 0; i < 6; ++i)
          g[i] += gq[i];
      }
    }
  }

  // The operator's Boys exponent for the pair exponent p, pref scaled to it
  // (erf(omega r) / r when omega2 > 0; see attenuate)
  KINT_FN Real attenuated(Real p, Real &pref) const {
    if (k.omega2 > 0) {
      const Real s = Real(k.omega2) / (Real(k.omega2) + p);
      pref *= Kokkos::sqrt(s);
      return s * p;
    }
    return p;
  }

  // C: the point, as double; Cf its hi and lo float parts (fp32)
  KINT_FN void prim(int q, const Real *E, const Real *Wc, const double *C, const float *Cf,
                    Real *g) const {
    {
      Real p, pref, x, PC[3], xpx[3];
      Real R[NH1];
      if constexpr (F32) {
        // P - C from the hi and lo parts of both
        const float *pr = k.cd.primf + 16 * size_t(q);
        p = pr[0];
        pref = pr[1];
        x = pr[15];
        for (int d = 0; d < 3; ++d) {
          PC[d] = (pr[2 + d] - Cf[d]) + (pr[5 + d] - Cf[3 + d]);
          xpx[d] = pr[(XB ? 11 : 8) + d];
        }
        hermite_coulomb<L + 1, float>(k.boys_f32, attenuated(p, pref), PC[0], PC[1], PC[2], R);
      } else {
        const double *pr = k.cd.prim + 11 * size_t(q);
        p = pr[0];
        pref = pr[1];
        x = k.ab[2 * size_t(q) + (XB ? 1 : 0)];
        for (int d = 0; d < 3; ++d) {
          PC[d] = pr[2 + d] - C[d];
          xpx[d] = pr[(XB ? 8 : 5) + d];
        }
        hermite_coulomb<L + 1, double>(k.boys, attenuated(p, pref), PC[0], PC[1], PC[2], R);
      }
      // the Hermite density, and the lowered-shell term on the way, per
      // Cartesian pair (i, j). Up to UNROLL pairs every loop is unrolled
      // from compile-time powers, so the Hermite indices and E offsets are
      // constants; larger classes loop (compile time).
      Real gt[NH] = {}, kd[3] = {};
      auto cart_pair = [&](int iab, CartPowers ci, CartPowers cj) {
        const int i[3] = {ci.x, ci.y, ci.z}, j[3] = {cj.x, cj.y, cj.z};
        const Real w = Wc[iab];
#pragma unroll
        for (int t = 0; t <= i[0] + j[0]; ++t) {
          const Real ex = w * ent(E, 0, i[0], j[0], t);
#pragma unroll
          for (int u = 0; u <= i[1] + j[1]; ++u) {
            const Real exy = ex * ent(E, 1, i[1], j[1], u);
#pragma unroll
            for (int v = 0; v <= i[2] + j[2]; ++v)
              gt[hermite_index(t, u, v)] += exy * ent(E, 2, i[2], j[2], v);
          }
        }
        // - sum a_d E^(a - e_d, b).R, a the power on X
#pragma unroll
        for (int d = 0; d < 3; ++d) {
          int ii[3] = {i[0], i[1], i[2]}, jj[3] = {j[0], j[1], j[2]};
          int &lo = XB ? jj[d] : ii[d];
          if (lo == 0)
            continue;
          const Real ad = Real(lo);
          --lo;
          Real s = 0;
#pragma unroll
          for (int t = 0; t <= ii[0] + jj[0]; ++t) {
            const Real ex = ent(E, 0, ii[0], jj[0], t);
#pragma unroll
            for (int u = 0; u <= ii[1] + jj[1]; ++u) {
              const Real exy = ex * ent(E, 1, ii[1], jj[1], u);
#pragma unroll
              for (int v = 0; v <= ii[2] + jj[2]; ++v)
                s += exy * ent(E, 2, ii[2], jj[2], v) * R[hermite_index(t, u, v)];
            }
          }
          kd[d] += ad * w * s;
        }
      };
      if constexpr (NAB <= UNROLL) {
        static_for<NCA>([&](auto IA) {
          constexpr auto ci = cart_powers(LA, IA());
          static_for<NCB>([&](auto IB) {
            constexpr auto cj = cart_powers(LB, IB());
            constexpr int i0 = ci.x, i1 = ci.y, i2 = ci.z, j0 = cj.x, j1 = cj.y, j2 = cj.z;
            const Real w = Wc[IA() * NCB + IB()];
#pragma unroll
            for (int t = 0; t <= i0 + j0; ++t) {
              const Real ex = w * ent(E, 0, i0, j0, t);
#pragma unroll
              for (int u = 0; u <= i1 + j1; ++u) {
                const Real exy = ex * ent(E, 1, i1, j1, u);
#pragma unroll
                for (int v = 0; v <= i2 + j2; ++v)
                  gt[hermite_index(t, u, v)] += exy * ent(E, 2, i2, j2, v);
              }
            }
            static_for<3>([&](auto D) {
              constexpr int d = D();
              constexpr int ii0 = i0 - (!XB && d == 0), ii1 = i1 - (!XB && d == 1),
                            ii2 = i2 - (!XB && d == 2), jj0 = j0 - (XB && d == 0),
                            jj1 = j1 - (XB && d == 1), jj2 = j2 - (XB && d == 2);
              constexpr int lo = XB ? (d == 0   ? j0
                                       : d == 1 ? j1
                                                : j2)
                                    : (d == 0   ? i0
                                       : d == 1 ? i1
                                                : i2);
              if constexpr (lo > 0) {
                Real s = 0;
#pragma unroll
                for (int t = 0; t <= ii0 + jj0; ++t) {
                  const Real ex = ent(E, 0, ii0, jj0, t);
#pragma unroll
                  for (int u = 0; u <= ii1 + jj1; ++u) {
                    const Real exy = ex * ent(E, 1, ii1, jj1, u);
#pragma unroll
                    for (int v = 0; v <= ii2 + jj2; ++v)
                      s += exy * ent(E, 2, ii2, jj2, v) * R[hermite_index(t, u, v)];
                  }
                }
                kd[d] += Real(lo) * w * s;
              }
            });
          });
        });
      } else {
        for (int ia = 0; ia < NCA; ++ia)
          for (int ib = 0; ib < NCB; ++ib)
            cart_pair(ia * NCB + ib, cart_powers(LA, ia), cart_powers(LB, ib));
      }
      Real P0 = 0, P2[3] = {}, M[3] = {};
#pragma unroll
      for (int deg = 0; deg <= L; ++deg)
#pragma unroll
        for (int tx = deg; tx >= 0; --tx)
#pragma unroll
          for (int ty = deg - tx; ty >= 0; --ty) {
            const int tz = deg - tx - ty, h = hermite_index(tx, ty, tz);
            const Real gh = gt[h];
            P0 += gh * R[h];
            P2[0] += gh * R[hermite_index(tx + 1, ty, tz)];
            P2[1] += gh * R[hermite_index(tx, ty + 1, tz)];
            P2[2] += gh * R[hermite_index(tx, ty, tz + 1)];
            if (tx > 0)
              M[0] += Real(tx) * gh * R[hermite_index(tx - 1, ty, tz)];
            if (ty > 0)
              M[1] += Real(ty) * gh * R[hermite_index(tx, ty - 1, tz)];
            if (tz > 0)
              M[2] += Real(tz) * gh * R[hermite_index(tx, ty, tz - 1)];
          }
      for (int d = 0; d < 3; ++d) {
        const Real sx = pref * (Real(2) * x * (xpx[d] * P0 + M[d]) + x / p * P2[d] - kd[d]);
        const Real tot = pref * P2[d];
        g[d] += XB ? tot - sx : sx;
        g[3 + d] += tot;
      }
    }
  }
};

template <int LA, int LB, bool PURE, typename Real>
void launch_cosx_grad_dev_real(const CosxGradDevArgs &a) {
  using K = CosxGradDevKernel<LA, LB, PURE, Real>;
  if (a.nb > 0 && a.cd.npairs > 0)
    Kokkos::parallel_for("kint::cosx::grad_dev",
                         Kokkos::TeamPolicy<ExecSpace>(a.nb * a.nseg, a.team)
                             .set_scratch_size(0, Kokkos::PerTeam(K::scratch_bytes())),
                         K{a});
}
template <int LA, int LB, bool PURE> void launch_cosx_grad_dev(const CosxGradDevArgs &a) {
  if (a.f32)
    launch_cosx_grad_dev_real<LA, LB, PURE, float>(a);
  else
    launch_cosx_grad_dev_real<LA, LB, PURE, double>(a);
}

// Becke partition weights: the gradient of ln w at each point, w = P_A /
// sum_C P_C for the point's atom A, times e(g), into rows[b][atom] for the
// launch's batches b0 + b. A team per batch walks its points in turn; the
// atoms are split over the threads in tiles, each thread adding only to the
// atoms it owns.

} // namespace kint::detail

#define KINT_INSTANTIATE_COSX_GRAD_DEV(LA, LB, PURE)                                               \
  template void launch_cosx_grad_dev<LA, LB, PURE>(const CosxGradDevArgs &a);

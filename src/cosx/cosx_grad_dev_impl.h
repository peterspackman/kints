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
  static constexpr bool REG_E = (L <= 2);
  static constexpr int TILE = 256;
  static constexpr int UNROLL = 60; // Cartesian pairs unrolled at compile time
  static constexpr int NE = REG_E ? 1 : 3 * (LA + 1) * (LB + 1) * (L + 1);
  // primitives whose E share one pass through team scratch (~16 KB)
  static constexpr int NQ = REG_E ? 1 : (2048 / NE > 0 ? (2048 / NE < 64 ? 2048 / NE : 64) : 1);
  static constexpr int SMEM_MAX_NSH = 512;
  struct GradPairEntry {
    int sa, sb, fa, fb, qa, qb;
  };
  CosxGradDevArgs k;
  using Team = Kokkos::TeamPolicy<ExecSpace>::member_type;
  using Scratch = Kokkos::View<Real *, typename ExecSpace::scratch_memory_space,
                               Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using DScratch = Kokkos::View<double *, typename ExecSpace::scratch_memory_space,
                                Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using IScratch = Kokkos::View<int *, typename ExecSpace::scratch_memory_space,
                                Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using PScratch = Kokkos::View<GradPairEntry *, typename ExecSpace::scratch_memory_space,
                                Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  static size_t scratch_bytes(int nshell = 0) {
#if defined(KOKKOS_ENABLE_CUDA)
    const size_t srows =
        (nshell > 0 && nshell <= SMEM_MAX_NSH) ? DScratch::shmem_size(3 * size_t(nshell)) : 0;
    return (REG_E ? size_t(0) : Scratch::shmem_size(NE * NQ)) + PScratch::shmem_size(TILE) + srows;
#else
    (void)nshell;
    return (REG_E ? size_t(0) : Scratch::shmem_size(NE * NQ)) + IScratch::shmem_size(TILE + 1);
#endif
  }

  KINT_FN bool keep(int ip, const float *mF, float cutoff) const {
    const float ch = k.cd.screen[COSX_SCREEN * size_t(ip)];
    return ch * mF[k.cd.pa[ip]] * mF[k.cd.pb[ip]] >= cutoff;
  }

#if defined(KOKKOS_ENABLE_CUDA)
  KINT_FN static void warp_sum3(Real &v0, Real &v1, Real &v2) {
#ifdef __CUDA_ARCH__
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      v0 += __shfl_down_sync(0xffffffffu, v0, off);
      v1 += __shfl_down_sync(0xffffffffu, v1, off);
      v2 += __shfl_down_sync(0xffffffffu, v2, off);
    }
#endif
  }
#endif

  KINT_FN void operator()(const Team &team) const {
    const int row = team.league_rank(), bl = row / k.nseg, seg = row % k.nseg;
    const int b = k.b0 + bl, tid = team.team_rank();
    const int s0 = k.bo(b), np = k.bo(b + 1) - s0;
    const int per = (k.cd.npairs + k.nseg - 1) / k.nseg;
    const int q0 = seg * per, q1 = Kokkos::min(k.cd.npairs, q0 + per);
    const float cutoff = float(k.thr);
    const float *mF = k.maxF + size_t(bl) * k.nshell;
    Scratch E = REG_E ? Scratch() : Scratch(team.team_scratch(0), NE * NQ);
    const bool on = tid < np;
    const int gp = s0 + (on ? tid : 0), gl = gp - k.g0;
    double C[3];
    float Cf[6];
    if constexpr (F32) {
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        const double cdv = k.pts(gp, d);
        Cf[d] = float(cdv);
        Cf[3 + d] = float(cdv - double(Cf[d]));
        C[d] = 0.0;
      }
    } else {
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        C[d] = k.pts(gp, d);
        Cf[d] = 0.0f;
        Cf[3 + d] = 0.0f;
      }
    }
#if defined(KOKKOS_ENABLE_CUDA)
#ifdef __CUDA_ARCH__
    PScratch plist(team.team_scratch(0), TILE);
    const bool use_smem = k.nshell <= SMEM_MAX_NSH;
    DScratch srows = use_smem ? DScratch(team.team_scratch(0), 3 * size_t(k.nshell)) : DScratch();
    if (use_smem) {
      for (int i = tid; i < 3 * k.nshell; i += team.team_size())
        srows(i) = 0.0;
    }
    const int lane = tid & 31;
    const bool warp_active = (tid & ~31) < np;
    Real g_atom[3] = {Real(0), Real(0), Real(0)};
    auto add_shell = [&](int sh, double v0, double v1, double v2) {
      if (use_smem) {
        atomicAdd(&srows(3 * sh), v0);
        atomicAdd(&srows(3 * sh + 1), v1);
        atomicAdd(&srows(3 * sh + 2), v2);
      } else {
        atomicAdd(&k.rows(row, sh, 0), v0);
        atomicAdd(&k.rows(row, sh, 1), v1);
        atomicAdd(&k.rows(row, sh, 2), v2);
      }
    };
    const Real *Fp = nullptr, *Fup = nullptr;
    if constexpr (F32) {
      Fp = k.Ff;
      Fup = k.Fuf;
    } else {
      Fp = k.F;
      Fup = k.Fu;
    }
    const size_t ld = size_t(k.ld);
    for (int t0 = q0; t0 < q1; t0 += TILE) {
      const int nt = Kokkos::min(int(TILE), q1 - t0);
      int ns = 0;
      team.team_barrier();
      Kokkos::parallel_scan(
          Kokkos::TeamThreadRange(team, nt),
          [&](const int i, int &off, const bool final) {
            const int ip = t0 + i;
            const int pass = keep(ip, mF, cutoff) ? 1 : 0;
            if (final && pass) {
              const int sa = k.cd.pa[ip], sb = k.cd.pb[ip];
              plist(off) = GradPairEntry{sa, sb, k.first_bf[sa], k.first_bf[sb], k.cd.prim_off[ip],
                                         k.cd.prim_off[ip + 1]};
            }
            off += pass;
          },
          ns);
      team.team_barrier();
      if constexpr (REG_E) {
        if (!warp_active)
          continue;
      }
      int cur_sa = -1;
      Real Fa[NFA], Fua[NFA];
      Real g_sa[3] = {Real(0), Real(0), Real(0)};
      auto flush_sa = [&]() {
        if (cur_sa >= 0 && warp_active) {
          warp_sum3(g_sa[0], g_sa[1], g_sa[2]);
          if (lane == 0)
            add_shell(cur_sa, double(g_sa[0]), double(g_sa[1]), double(g_sa[2]));
          g_sa[0] = g_sa[1] = g_sa[2] = Real(0);
        }
      };
      for (int e = 0; e < ns; ++e) {
        const GradPairEntry pe = plist(e);
        if (pe.sa != cur_sa) {
          flush_sa();
          cur_sa = pe.sa;
          if (on) {
#pragma unroll
            for (int i = 0; i < NFA; ++i) {
              Fa[i] = Fp[gl + ld * (pe.fa + i)];
              Fua[i] = Fup[gl + ld * (pe.fa + i)];
            }
          }
        }
        Real gp_r[6] = {};
        if constexpr (REG_E) {
          if (on) {
            Real Wc[NAB];
            build_wc(pe.sa, pe.sb, pe.fb, gl, Fa, Fua, Wc);
            for (int q = pe.qa; q < pe.qb; ++q)
              prim_reg(q, Wc, C, Cf, gp_r);
          }
        } else {
          pair_cached(team, pe, on, gl, Fa, Fua, C, Cf, E, gp_r);
        }
        if (warp_active) {
          g_sa[0] += gp_r[0];
          g_sa[1] += gp_r[1];
          g_sa[2] += gp_r[2];
          g_atom[0] -= gp_r[3];
          g_atom[1] -= gp_r[4];
          g_atom[2] -= gp_r[5];
          Real sb0 = gp_r[3] - gp_r[0], sb1 = gp_r[4] - gp_r[1], sb2 = gp_r[5] - gp_r[2];
          warp_sum3(sb0, sb1, sb2);
          if (lane == 0)
            add_shell(pe.sb, double(sb0), double(sb1), double(sb2));
        }
      }
      flush_sa();
    }
    if (warp_active) {
      warp_sum3(g_atom[0], g_atom[1], g_atom[2]);
      if (lane == 0) {
        atomicAdd(&k.rows(row, k.nshell, 0), double(g_atom[0]));
        atomicAdd(&k.rows(row, k.nshell, 1), double(g_atom[1]));
        atomicAdd(&k.rows(row, k.nshell, 2), double(g_atom[2]));
      }
    }
    if (use_smem) {
      team.team_barrier();
      for (int i = tid; i < 3 * k.nshell; i += team.team_size()) {
        const double v = srows(i);
        if (v != 0.0)
          k.rows(row, i / 3, i % 3) += v;
      }
    }
#endif
#else
    IScratch idx(team.team_scratch(0), TILE + 1);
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
        Real gp_r[6] = {};
        pair(team, ip, on, gl, C, Cf, E, gp_r);
        Six g6;
        if constexpr (F32) {
          SixF s6{};
          for (int i = 0; i < 6; ++i)
            s6.hi[i] = gp_r[i];
          team.team_reduce(Kokkos::Sum<SixF>(s6));
          if (tid == 0)
            for (int i = 0; i < 6; ++i)
              g6.v[i] = double(s6.hi[i]) + double(s6.lo[i]);
        } else {
          for (int i = 0; i < 6; ++i)
            g6.v[i] = gp_r[i];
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
#endif
  }

  KINT_FN static Real ent(const Real *E, int d, int i, int j, int t) {
    return E[((d * (LA + 1) + i) * (LB + 1) + j) * (L + 1) + t];
  }

  KINT_FN void build_wc(int sa, int sb, int fb, int gl, const Real *Fa, const Real *Fua,
                        Real *Wc) const {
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
    Real ws[NFA * NFB], tb[NFA * NCB];
#pragma unroll
    for (int j = 0; j < NFB; ++j) {
      const Real f = F[gl + ld * (fb + j)], fu = Fu[gl + ld * (fb + j)];
#pragma unroll
      for (int i = 0; i < NFA; ++i)
        ws[i * NFB + j] = half * (Fua[i] * f + Fa[i] * fu);
    }
#pragma unroll
    for (int i = 0; i < NFA; ++i)
      from_shell_functions<LB>(
          PURE, [&](int j) { return ws[i * NFB + j]; },
          [&](int cb, Real v) { tb[i * NCB + cb] = v; });
#pragma unroll
    for (int cb = 0; cb < NCB; ++cb)
      from_shell_functions<LA>(
          PURE, [&](int i) { return tb[i * NCB + cb]; },
          [&](int ca, Real v) { Wc[ca * NCB + cb] = v; });
  }

  KINT_FN void load_wc(int fa, int fb, Real half, int gl, Real *Wc) const {
    const size_t ld = size_t(k.ld);
    const Real *F, *Fu;
    if constexpr (F32) {
      F = k.Ff;
      Fu = k.Fuf;
    } else {
      F = k.F;
      Fu = k.Fu;
    }
    Real Fa[NFA], Fua[NFA];
#pragma unroll
    for (int i = 0; i < NFA; ++i) {
      Fa[i] = F[gl + ld * (fa + i)];
      Fua[i] = Fu[gl + ld * (fa + i)];
    }
    Real ws[NFA * NFB], tb[NFA * NCB];
#pragma unroll
    for (int j = 0; j < NFB; ++j) {
      const Real f = F[gl + ld * (fb + j)], fu = Fu[gl + ld * (fb + j)];
#pragma unroll
      for (int i = 0; i < NFA; ++i)
        ws[i * NFB + j] = half * (Fua[i] * f + Fa[i] * fu);
    }
#pragma unroll
    for (int i = 0; i < NFA; ++i)
      from_shell_functions<LB>(
          PURE, [&](int j) { return ws[i * NFB + j]; },
          [&](int cb, Real v) { tb[i * NCB + cb] = v; });
#pragma unroll
    for (int cb = 0; cb < NCB; ++cb)
      from_shell_functions<LA>(
          PURE, [&](int i) { return tb[i * NCB + cb]; },
          [&](int ca, Real v) { Wc[ca * NCB + cb] = v; });
  }

#if defined(KOKKOS_ENABLE_CUDA)
  // Register-only E path for L <= 2: (0,0), (1,0), (2,0), (1,1).
  KINT_FN void prim_reg(int q, const Real *Wc, const double *C, const float *Cf, Real *g) const {
    Real p, pref, x, PC[3], pa[3], pb[3], xpx[3], h;
    Real R[NH1];
    if constexpr (F32) {
      const Float4 *r = reinterpret_cast<const Float4 *>(k.cd.primf + 16 * size_t(q));
      const Float4 r0 = r[0], r1 = r[1], r2 = r[2], r3 = r[3];
      p = r0.x;
      pref = r0.y;
      PC[0] = (r0.z - Cf[0]) + (r1.y - Cf[3]);
      PC[1] = (r0.w - Cf[1]) + (r1.z - Cf[4]);
      PC[2] = (r1.x - Cf[2]) + (r1.w - Cf[5]);
      pa[0] = r2.x;
      pa[1] = r2.y;
      pa[2] = r2.z;
      pb[0] = r2.w;
      pb[1] = r3.x;
      pb[2] = r3.y;
      h = r3.z;
      x = r3.w;
#pragma unroll
      for (int d = 0; d < 3; ++d)
        xpx[d] = XB ? pb[d] : pa[d];
      hermite_coulomb<L + 1, float>(k.boys_f32, attenuated(p, pref), PC[0], PC[1], PC[2], R);
    } else {
      const double *pr = k.cd.prim + 11 * size_t(q);
      p = pr[0];
      pref = pr[1];
      x = k.ab[2 * size_t(q) + (XB ? 1 : 0)];
      h = 0.5 / p;
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        PC[d] = pr[2 + d] - C[d];
        pa[d] = pr[5 + d];
        pb[d] = pr[8 + d];
        xpx[d] = XB ? pb[d] : pa[d];
      }
      hermite_coulomb<L + 1, double>(k.boys, attenuated(p, pref), PC[0], PC[1], PC[2], R);
    }
    if constexpr (LA == 0 && LB == 0) {
      const Real w0 = Wc[0];
      const Real P0 = w0 * R[hermite_index(0, 0, 0)];
      const Real P2[3] = {w0 * R[hermite_index(1, 0, 0)], w0 * R[hermite_index(0, 1, 0)],
                          w0 * R[hermite_index(0, 0, 1)]};
      const Real xp = x / p;
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        const Real sx = pref * (Real(2) * x * xpx[d] * P0 + xp * P2[d]);
        const Real tot = pref * P2[d];
        g[d] += sx;
        g[3 + d] += tot;
      }
    } else if constexpr (LA == 1 && LB == 0) {
      Real gt0 = Real(0), gx = Real(0), gy = Real(0), gz = Real(0);
      static_for<3>([&](auto IA) {
        constexpr auto ci = cart_powers(1, IA());
        const Real w = Wc[IA()];
        if constexpr (ci.x == 1) {
          gt0 += w * pa[0];
          gx += w * h;
        } else if constexpr (ci.y == 1) {
          gt0 += w * pa[1];
          gy += w * h;
        } else {
          gt0 += w * pa[2];
          gz += w * h;
        }
      });
      const Real R0 = R[hermite_index(0, 0, 0)];
      const Real Rx = R[hermite_index(1, 0, 0)], Ry = R[hermite_index(0, 1, 0)],
                 Rz = R[hermite_index(0, 0, 1)];
      const Real P0 = gt0 * R0 + gx * Rx + gy * Ry + gz * Rz;
      const Real P2[3] = {
          gt0 * Rx + gx * R[hermite_index(2, 0, 0)] + gy * R[hermite_index(1, 1, 0)] +
              gz * R[hermite_index(1, 0, 1)],
          gt0 * Ry + gx * R[hermite_index(1, 1, 0)] + gy * R[hermite_index(0, 2, 0)] +
              gz * R[hermite_index(0, 1, 1)],
          gt0 * Rz + gx * R[hermite_index(1, 0, 1)] + gy * R[hermite_index(0, 1, 1)] +
              gz * R[hermite_index(0, 0, 2)]};
      const Real M[3] = {gx * R0, gy * R0, gz * R0};
      const Real xp = x / p;
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        const Real sx = pref * (Real(2) * x * (xpx[d] * P0 + M[d]) + xp * P2[d]);
        const Real tot = pref * P2[d];
        g[d] += tot - sx;
        g[3 + d] += tot;
      }
    } else if constexpr (L == 2) {
      HermiteE1D<LA, LB, Real> Ed[3];
#pragma unroll
      for (int d = 0; d < 3; ++d)
        Ed[d].compute(h, pa[d], pb[d]);
      Real gt[NH] = {}, kd[3] = {};
      static_for<NCA>([&](auto IA) {
        constexpr auto ci = cart_powers(LA, IA());
        static_for<NCB>([&](auto IB) {
          constexpr auto cj = cart_powers(LB, IB());
          constexpr int i0 = ci.x, i1 = ci.y, i2 = ci.z, j0 = cj.x, j1 = cj.y, j2 = cj.z;
          const Real w = Wc[IA() * NCB + IB()];
#pragma unroll
          for (int t = 0; t <= i0 + j0; ++t) {
            const Real ex = w * Ed[0](i0, j0, t);
#pragma unroll
            for (int u = 0; u <= i1 + j1; ++u) {
              const Real exy = ex * Ed[1](i1, j1, u);
#pragma unroll
              for (int v = 0; v <= i2 + j2; ++v)
                gt[hermite_index(t, u, v)] += exy * Ed[2](i2, j2, v);
            }
          }
          if constexpr (!XB) {
            static_for<3>([&](auto D) {
              constexpr int d = D();
              constexpr int ii0 = i0 - (d == 0), ii1 = i1 - (d == 1), ii2 = i2 - (d == 2);
              constexpr int lo = d == 0 ? i0 : d == 1 ? i1 : i2;
              if constexpr (lo > 0) {
                Real s = 0;
#pragma unroll
                for (int t = 0; t <= ii0 + j0; ++t) {
                  const Real ex = Ed[0](ii0, j0, t);
#pragma unroll
                  for (int u = 0; u <= ii1 + j1; ++u) {
                    const Real exy = ex * Ed[1](ii1, j1, u);
#pragma unroll
                    for (int v = 0; v <= ii2 + j2; ++v)
                      s += exy * Ed[2](ii2, j2, v) * R[hermite_index(t, u, v)];
                  }
                }
                kd[d] += Real(lo) * w * s;
              }
            });
          }
        });
      });
      Real P0 = 0, P2[3] = {}, M[3] = {};
#pragma unroll
      for (int deg = 0; deg <= L; ++deg)
#pragma unroll
        for (int tx = deg; tx >= 0; --tx)
#pragma unroll
          for (int ty = deg - tx; ty >= 0; --ty) {
            const int tz = deg - tx - ty, hi = hermite_index(tx, ty, tz);
            const Real gh = gt[hi];
            P0 += gh * R[hi];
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
      const Real xp = x / p;
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        const Real sx = pref * (Real(2) * x * (xpx[d] * P0 + M[d]) + xp * P2[d] - kd[d]);
        const Real tot = pref * P2[d];
        g[d] += XB ? tot - sx : sx;
        g[3 + d] += tot;
      }
    }
  }

  KINT_FN void pair_cached(const Team &team, const GradPairEntry &pe, bool on, int gl,
                           const Real *Fa, const Real *Fua, const double *C, const float *Cf,
                           const Scratch &E, Real *g) const {
    Real Wc[NAB];
    if (on)
      build_wc(pe.sa, pe.sb, pe.fb, gl, Fa, Fua, Wc);
    const int qa = pe.qa, qb = pe.qb;
    for (int q0 = qa; q0 < qb; q0 += NQ) {
      const int nq = Kokkos::min(int(NQ), qb - q0);
      team.team_barrier();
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
#endif

  // pair ip at this thread's point: d/dA into g[0..2], d/dA + d/dB into g[3..5]
  KINT_FN void pair(const Team &team, int ip, bool on, int gl, const double *C, const float *Cf,
                    const Scratch &E, Real *g) const {
    const int sa = k.cd.pa[ip], sb = k.cd.pb[ip];
    const int fa = k.first_bf[sa], fb = k.first_bf[sb];
    const Real half = sa == sb ? Real(0.5) : Real(1);
    Real Wc[NAB];
    if (on)
      load_wc(fa, fb, half, gl, Wc);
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
  if (a.nb <= 0 || a.cd.npairs <= 0)
    return;
  const size_t shmem = K::scratch_bytes(a.nshell);
#if defined(KOKKOS_ENABLE_CUDA)
  if constexpr (LB == 0 && LA <= 1 && std::is_same_v<Real, float>) {
    Kokkos::parallel_for("kint::cosx::grad_dev",
                         Kokkos::TeamPolicy<ExecSpace, Kokkos::LaunchBounds<256, 4>>(
                             a.nb * a.nseg, a.team)
                             .set_scratch_size(0, Kokkos::PerTeam(shmem)),
                         K{a});
  } else if constexpr (((LA == 2 && LB == 0) || (LA == 1 && LB == 1)) &&
                       std::is_same_v<Real, float>) {
    Kokkos::parallel_for("kint::cosx::grad_dev",
                         Kokkos::TeamPolicy<ExecSpace, Kokkos::LaunchBounds<256, 3>>(
                             a.nb * a.nseg, a.team)
                             .set_scratch_size(0, Kokkos::PerTeam(shmem)),
                         K{a});
  } else {
    Kokkos::parallel_for("kint::cosx::grad_dev",
                         Kokkos::TeamPolicy<ExecSpace>(a.nb * a.nseg, a.team)
                             .set_scratch_size(0, Kokkos::PerTeam(shmem)),
                         K{a});
  }
#else
  Kokkos::parallel_for("kint::cosx::grad_dev",
                       Kokkos::TeamPolicy<ExecSpace>(a.nb * a.nseg, a.team)
                           .set_scratch_size(0, Kokkos::PerTeam(shmem)),
                       K{a});
#endif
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

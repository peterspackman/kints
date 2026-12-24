#pragma once
// Device exchange (method in eri_dev.h, EriKArgs): included only by the
// per-class instance TUs, through eri_k_dev_impl.h.
#include "core/hermite_coulomb.h"
#include "core/kernels_common.h"
#include "eri/eri_dev.h"
#include <type_traits>

namespace kint::detail {

KINT_FN constexpr CartPowers hermite_powers(int h) {
  int i = 0;
  for (int deg = 0; deg <= 16; ++deg)
    for (int t = deg; t >= 0; --t)
      for (int u = deg - t; u >= 0; --u, ++i)
        if (i == h)
          return {t, u, deg - t - u};
  return {0, 0, 0};
}

KINT_FN void decode_owner(const EriKArgs &k, bool same, int blk, int &ix, int &iy) {
  if (same) {
    // blk in [0, nshb*(nshb+1)/2): ix >= iy
    int r = int((Kokkos::sqrt(double(8 * int64_t(blk) + 1)) - 1.0) * 0.5);
    while ((r + 1) * (r + 2) / 2 <= blk)
      ++r;
    while (r * (r + 1) / 2 > blk)
      --r;
    ix = r;
    iy = blk - r * (r + 1) / 2;
  } else {
    ix = blk / k.nshk;
    iy = blk % k.nshk;
  }
}

// Fast block-wide compaction of surviving (e, f) pairs into ce/cf.
// On CUDA with TEAM=64 (2 warps), uses __syncthreads_or (single hardware op
// skipping empty chunks with zero shared-memory traffic) + __ballot_sync.
template <int TEAM, typename Team>
KINT_FN int compact_ef_chunk(const Team &team, int r, int nch, bool on, int e, int f, int *ce,
                             int *cf, int *wcnt, int nfill) {
#if defined(__CUDA_ARCH__)
  if constexpr (TEAM == 64) {
    (void)nch;
    if (!__syncthreads_or(on ? 1 : 0))
      return 0;
    const unsigned mask = __ballot_sync(0xffffffffu, on);
    const int warp = r >> 5, lane = r & 31;
    if (lane == 0)
      wcnt[warp] = __popc(mask);
    team.team_barrier();
    const int c0 = wcnt[0], tot = c0 + wcnt[1];
    if (on) {
      const int pos = nfill + (warp ? c0 : 0) + __popc(mask & ((1u << lane) - 1u));
      ce[pos] = e;
      cf[pos] = f;
    }
    return tot;
  }
#endif
  (void)r;
  (void)wcnt;
  int nadd = 0;
  Kokkos::parallel_scan(
      Kokkos::TeamThreadRange(team, nch),
      [&](const int idx, int &acc, const bool final) {
        (void)idx;
        if (final && on) {
          ce[nfill + acc] = e;
          cf[nfill + acc] = f;
        }
        acc += on;
      },
      nadd);
  return nadd;
}

// Small and medium classes (LP + LQ <= 3, LP >= LQ): a team per owner block.
// Streams over h = 0..NHB-1 so Wh holds only NYD (1..3) scalars instead of
// NHB*NYD, keeping R, Wh, and Kacc 100% in registers with zero local stack.
// Uses hardware ballot screening, persistent survivor buffering across rows,
// and flattened primitive-quartet dispatch across all TEAM threads.
template <int LP, int LQ, typename Real> struct EriKThreadKernel {
  static constexpr bool F32 = std::is_same_v<Real, float>;
  using Acc = std::conditional_t<F32, float, double>;
  static constexpr int PS = F32 ? 18 : 14;
  static constexpr int L = LP + LQ, NHB = nherm(LP), NHC = nherm(LQ), NHR = nherm(L);
  static constexpr int NFX = ncart(LP < 4 ? LP : 4), NFY = ncart(LQ < 4 ? LQ : 4);
  static constexpr int NACC = NFX * NFY;
  static constexpr int TEAM = device_build ? 64 : 1, BUF = 256, FLUSH_AT = 128;
  static constexpr int CHUNK = NACC > 32 ? NACC : 32;
  EriKArgs k;
  int nseg{1};
  bool same{false};

  using Team = Kokkos::TeamPolicy<ExecSpace>::member_type;
  static size_t scratch_bytes(const EriKArgs &) {
    const size_t kblk_b = F32 ? ((size_t(NACC) * sizeof(double) + 15) & ~size_t(15)) : 0;
    const size_t red_b = size_t(TEAM) * CHUNK * sizeof(Acc);
    const size_t lst_b = size_t(3 * BUF + 2) * sizeof(int);
    const size_t body_b = F32 ? (red_b + lst_b + 32) : ((red_b > lst_b ? red_b : lst_b) + 32);
    return kblk_b + body_b + 64;
  }

  KINT_FN const Real *bp() const {
    if constexpr (F32)
      return k.bprim_f;
    else
      return k.bprim;
  }
  KINT_FN const Real *kp() const {
    if constexpr (F32)
      return k.kprim_f;
    else
      return k.kprim;
  }
  KINT_FN const Real *bt() const {
    if constexpr (F32)
      return k.btab_f;
    else
      return k.btab;
  }
  KINT_FN const Real *ktb() const {
    if constexpr (F32)
      return k.ktab_f;
    else
      return k.ktab;
  }
  KINT_FN Real dval(int row, int col) const {
    if constexpr (F32)
      return k.Df[row + size_t(k.nbf) * col];
    else
      return k.D[row + size_t(k.nbf) * col];
  }

  // Evaluate one primitive quartet (qa, qc) of shell-pair entry (ep, eq) into Kacc.
  KOKKOS_FORCEINLINE_FUNCTION void eval_prim_quartet(const int *ep, const int *eq, int qa, int qc,
                                                     int nfx, int nfy, Acc *Kacc) const {
    (void)nfy;
    const int b = ep[1], d = eq[1];
    const bool xfirst = ep[2], yfirst = eq[2];
    const int nfb = nbf_shell(k.lsh[b], k.pure), nfd = nbf_shell(k.lsh[d], k.pure);
    (void)nfd;
    const int fb = k.first_bf[b], fd = k.first_bf[d];
    const int sx = xfirst ? nfb : 1, sbs = xfirst ? 1 : nfx;
    (void)sx;
    (void)sbs;
    const Real *pa = bp() + PS * size_t(qa);
    const Real *pc = kp() + PS * size_t(qc);
    const Real *Eb = bt() + size_t(qa) * k.tsb;
    const Real *Ec = ktb() + size_t(qc) * k.tsk;
    const Real pe = pa[0], qe = pc[0];
    Real pq[3];
    for (int dd = 0; dd < 3; ++dd)
      pq[dd] = pc[1 + dd] - pa[1 + dd];
    if constexpr (F32)
      for (int dd = 0; dd < 3; ++dd)
        pq[dd] += pc[14 + dd] - pa[14 + dd];
    Real R[NHR];
    Real inv_pq, rs;
    if constexpr (F32) {
      rs = fast_rsqrt(pe + qe);
      inv_pq = rs * rs;
      hermite_coulomb<L, Real>(k.boys_f32, pe * qe * inv_pq, pq[0], pq[1], pq[2], R, k.omega2);
    } else {
      inv_pq = Real(1) / (pe + qe);
      rs = Kokkos::sqrt(inv_pq);
      hermite_coulomb<L, Real>(k.boys, pe * qe * inv_pq, pq[0], pq[1], pq[2], R, k.omega2);
    }
    const Real pref = Real(two_pi_5_2) * pa[4] * pc[4] * rs;

    // Stream over bra Hermite index h = 0..NHB-1: Wh holds only 1..3 scalars!
    // Uses pure Acc (float on F32, double on FP64) to avoid 1:64 FP64 DADD in F32 pass.
    if constexpr (LQ == 0) {
      const Real ec0 = Ec[0];
      static_for<NHB>([&](auto H) {
        constexpr int h = H();
        constexpr auto pt = hermite_powers(h);
        const Real ph = ((pt.x + pt.y + pt.z) & 1) ? -pref : pref;
        const Real wh = ph * R[h] * ec0;
        if constexpr (LP == 0) {
          Kacc[0] += Acc(Eb[0] * dval(fb, fd) * wh);
        } else if constexpr (LP == 1) {
          if (xfirst) {
            const Real dv = dval(fb, fd) * wh;
            static_for<3>([&](auto II) {
              constexpr int i = II();
              Kacc[i] += Acc(Eb[i * NHB + h] * dv);
            });
          } else {
            Real a = Real(0);
            static_for<3>([&](auto JJ) {
              constexpr int j = JJ();
              a += Eb[j * NHB + h] * dval(fb + j, fd);
            });
            Kacc[0] += Acc(a * wh);
          }
        } else {
          // LP = 2, 3; LQ = 0
          static_for<NFX>([&](auto II) {
            constexpr int i = II();
            if (i < nfx) {
              Real a = Real(0);
              for (int j = 0; j < nfb; ++j)
                a += Eb[(i * sx + j * sbs) * NHB + h] * dval(fb + j, fd);
              Kacc[i] += Acc(a * wh);
            }
          });
        }
      });
    } else {
      // LQ == 1 (LP in {1, 2}): NHC = 4, NYD = 3; either (nfy=3, nfd=1) or (nfy=1, nfd=3)
      if (yfirst) {
        static_for<NHB>([&](auto H) {
          constexpr int h = H();
          constexpr auto pt = hermite_powers(h);
          const Real ph = ((pt.x + pt.y + pt.z) & 1) ? -pref : pref;
          Real w0 = Real(0), w1 = Real(0), w2 = Real(0);
          static_for<NHC>([&](auto HC) {
            constexpr int hc = HC();
            constexpr auto pw = hermite_powers(hc);
            constexpr int ridx = hermite_index(pt.x + pw.x, pt.y + pw.y, pt.z + pw.z);
            const Real r = ph * R[ridx];
            w0 += r * Ec[0 * NHC + hc];
            w1 += r * Ec[1 * NHC + hc];
            w2 += r * Ec[2 * NHC + hc];
          });
          if constexpr (LP == 1) {
            if (xfirst) {
              const Real dv = dval(fb, fd);
              static_for<3>([&](auto II) {
                constexpr int i = II();
                const Real a = Eb[i * NHB + h] * dv;
                Kacc[i * NFY + 0] += Acc(a * w0);
                Kacc[i * NFY + 1] += Acc(a * w1);
                Kacc[i * NFY + 2] += Acc(a * w2);
              });
            } else {
              Real a = Real(0);
              static_for<3>([&](auto JJ) {
                constexpr int j = JJ();
                a += Eb[j * NHB + h] * dval(fb + j, fd);
              });
              Kacc[0] += Acc(a * w0);
              Kacc[1] += Acc(a * w1);
              Kacc[2] += Acc(a * w2);
            }
          } else {
            // LP = 2, LQ = 1, yfirst (nfy=3, nfd=1)
            static_for<NFX>([&](auto II) {
              constexpr int i = II();
              if (i < nfx) {
                Real a = Real(0);
                for (int j = 0; j < nfb; ++j)
                  a += Eb[(i * sx + j * sbs) * NHB + h] * dval(fb + j, fd);
                Kacc[i * NFY + 0] += Acc(a * w0);
                Kacc[i * NFY + 1] += Acc(a * w1);
                Kacc[i * NFY + 2] += Acc(a * w2);
              }
            });
          }
        });
      } else {
        // !yfirst: nfy = 1, nfd = 3. Factor dw[j] = sum_l D(fb+j, fd+l) * Wh[l]!
        static_for<NHB>([&](auto H) {
          constexpr int h = H();
          constexpr auto pt = hermite_powers(h);
          const Real ph = ((pt.x + pt.y + pt.z) & 1) ? -pref : pref;
          Real w0 = Real(0), w1 = Real(0), w2 = Real(0);
          static_for<NHC>([&](auto HC) {
            constexpr int hc = HC();
            constexpr auto pw = hermite_powers(hc);
            constexpr int ridx = hermite_index(pt.x + pw.x, pt.y + pw.y, pt.z + pw.z);
            const Real r = ph * R[ridx];
            w0 += r * Ec[0 * NHC + hc];
            w1 += r * Ec[1 * NHC + hc];
            w2 += r * Ec[2 * NHC + hc];
          });
          if constexpr (LP == 1) {
            if (xfirst) {
              const Real dw = dval(fb, fd + 0) * w0 + dval(fb, fd + 1) * w1 + dval(fb, fd + 2) * w2;
              static_for<3>([&](auto II) {
                constexpr int i = II();
                Kacc[i * NFY] += Acc(Eb[i * NHB + h] * dw);
              });
            } else {
              Real acc0 = Real(0);
              static_for<3>([&](auto JJ) {
                constexpr int j = JJ();
                const Real dw = dval(fb + j, fd + 0) * w0 + dval(fb + j, fd + 1) * w1 +
                                dval(fb + j, fd + 2) * w2;
                acc0 += Eb[j * NHB + h] * dw;
              });
              Kacc[0] += Acc(acc0);
            }
          } else {
            // LP = 2, LQ = 1, !yfirst (nfy=1, nfd=3)
            for (int j = 0; j < nfb; ++j) {
              const Real dw = dval(fb + j, fd + 0) * w0 + dval(fb + j, fd + 1) * w1 +
                              dval(fb + j, fd + 2) * w2;
              static_for<NFX>([&](auto II) {
                constexpr int i = II();
                if (i < nfx)
                  Kacc[i * NFY] += Acc(Eb[(i * sx + j * sbs) * NHB + h] * dw);
              });
            }
          }
        });
      }
    }
  }

  KINT_FN void operator()(const Team &team) const {
    const int blk = team.league_rank() / nseg, seg = team.league_rank() % nseg;
    int ix, iy;
    decode_owner(k, same, blk, ix, iy);
    const int e0 = k.boff[ix], ne_all = k.boff[ix + 1] - e0;
    const int f0 = k.koff[iy], nf_all = k.koff[iy + 1] - f0;
    if (ne_all == 0 || nf_all == 0)
      return;
    const double bq0 = k.bQ[k.bent[3 * size_t(e0)]];
    const double kq0 = k.kQ[k.kent[3 * size_t(f0)]];
    if (k.cut > 0.0 && bq0 * kq0 * k.dsh_all < k.cut)
      return;
    int ne = ne_all, nf = nf_all;
    if (k.cut > 0.0 && k.dsh_all > 0.0) {
      const double bneed = k.cut / (kq0 * k.dsh_all);
      if (k.bQ[k.bent[3 * size_t(e0 + ne_all - 1)]] < bneed) {
        int lo = 0, hi = ne_all;
        while (lo < hi) {
          const int m = (lo + hi) >> 1;
          if (k.bQ[k.bent[3 * size_t(e0 + m)]] >= bneed)
            lo = m + 1;
          else
            hi = m;
        }
        ne = lo;
      }
      const double kneed = k.cut / (bq0 * k.dsh_all);
      if (k.kQ[k.kent[3 * size_t(f0 + nf_all - 1)]] < kneed) {
        int lo = 0, hi = nf_all;
        while (lo < hi) {
          const int m = (lo + hi) >> 1;
          if (k.kQ[k.kent[3 * size_t(f0 + m)]] >= kneed)
            lo = m + 1;
          else
            hi = m;
        }
        nf = lo;
      }
    }
    if (ne == 0 || nf == 0)
      return;
    const int x = k.bsh[ix], y = k.ksh[iy];
    const int nfx = nbf_shell(k.lsh[x], k.pure), nfy = nbf_shell(k.lsh[y], k.pure);
    const size_t n = size_t(k.nbf);
    const int r = team.team_rank(), nt = team.team_size();

    double *Kblk = nullptr;
    if constexpr (F32) {
      Kblk = static_cast<double *>(team.team_scratch(0).get_shmem(sizeof(double) * NACC));
      for (int c = r; c < nfx * nfy; c += nt)
        Kblk[c] = 0.0;
    }
    Acc *sm_red = nullptr;
    int *ce = nullptr, *cf = nullptr, *cslot = nullptr;
    if constexpr (F32) {
      sm_red = static_cast<Acc *>(team.team_scratch(0).get_shmem(sizeof(Acc) * TEAM * CHUNK));
      ce = static_cast<int *>(team.team_scratch(0).get_shmem(sizeof(int) * BUF));
      cf = static_cast<int *>(team.team_scratch(0).get_shmem(sizeof(int) * BUF));
      cslot = static_cast<int *>(team.team_scratch(0).get_shmem(sizeof(int) * (BUF + 1)));
    } else {
      const size_t red_b = size_t(TEAM) * CHUNK * sizeof(Acc);
      const size_t lst_b = size_t(3 * BUF + 2) * sizeof(int);
      void *raw = team.team_scratch(0).get_shmem(red_b > lst_b ? red_b : lst_b);
      sm_red = static_cast<Acc *>(raw);
      ce = static_cast<int *>(raw);
      cf = ce + BUF;
      cslot = cf + BUF;
    }
    int *wcnt = static_cast<int *>(team.team_scratch(0).get_shmem(sizeof(int) * 2));
    if constexpr (F32)
      team.team_barrier();

    Acc Kacc[NACC] = {};

    const double kq_last = k.kQ[k.kent[3 * size_t(f0 + nf - 1)]];
    int nfill = 0;
    int e = seg, fbase = 0, nf_e = 0;
    bool row_open = false;
    double bqp = 0.0;
    const double *drow = nullptr;
    while (true) {
      // Fill survivor buffer until full (>= FLUSH_AT or cannot fit next chunk) or done.
      while (e < ne) {
        if (!row_open) {
          const int *ep = k.bent + 3 * size_t(e0 + e);
          const int p = ep[0], b = ep[1];
          bqp = k.bQ[p];
          const double dmb = k.dsh_max[b];
          if (bqp * kq0 * dmb < k.cut) {
            e += nseg;
            continue;
          }
          nf_e = nf;
          if (nf > TEAM && k.cut > 0.0 && bqp * kq_last * dmb < k.cut) {
            const double need = k.cut / (bqp * dmb);
            int lo = 0, hi = nf;
            while (lo < hi) {
              const int m = (lo + hi) >> 1;
              if (k.kQ[k.kent[3 * size_t(f0 + m)]] >= need)
                lo = m + 1;
              else
                hi = m;
            }
            nf_e = lo;
          }
          drow = k.dsh + size_t(b) * k.nsh;
          fbase = 0;
          row_open = true;
        }
        const int nch = Kokkos::min(int(TEAM), nf_e - fbase);
        if (nch <= 0) {
          row_open = false;
          e += nseg;
          continue;
        }
        if (nfill + nch > BUF)
          break;
        const int f = fbase + r;
        bool on = false;
        if (r < nch) {
          const int *eq = k.kent + 3 * size_t(f0 + f);
          const double bnd = bqp * k.kQ[eq[0]] * drow[eq[1]];
          on = bnd >= k.cut && (k.cut_hi <= 0.0 || bnd < k.cut_hi);
        }
        const int nadd = compact_ef_chunk<TEAM>(team, r, nch, on, e, f, ce, cf, wcnt, nfill);
        nfill += nadd;
        fbase += TEAM;
        if (fbase >= nf_e) {
          row_open = false;
          e += nseg;
        }
        if (nfill >= FLUSH_AT)
          break;
      }
      if (nfill == 0)
        break;
      // Single flush callsite so NVCC inlines eval_prim_quartet with Kacc in registers!
      team.team_barrier();
      if (r == 0)
        cslot[0] = 0;
      int total_prims = 0;
      Kokkos::parallel_scan(
          Kokkos::TeamThreadRange(team, nfill),
          [&](const int m, int &acc, const bool final) {
            const int p = k.bent[3 * size_t(e0 + ce[m])];
            const int q = k.kent[3 * size_t(f0 + cf[m])];
            acc += (k.bpo[p + 1] - k.bpo[p]) * (k.kpo[q + 1] - k.kpo[q]);
            if (final)
              cslot[m + 1] = acc;
          },
          total_prims);
      team.team_barrier();
      if constexpr (F32) {
        static_for<NACC>([&](auto C) { Kacc[C()] = Acc(0); });
      }
      const bool unit_prim = (total_prims == nfill);
      for (int w = r; w < total_prims; w += nt) {
        int lo = w, rem = 0;
        if (!unit_prim) {
          lo = 0;
          int hi = nfill;
          while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (cslot[mid] <= w)
              lo = mid;
            else
              hi = mid;
          }
          rem = w - cslot[lo];
        }
        const int *ep = k.bent + 3 * size_t(e0 + ce[lo]);
        const int *eq = k.kent + 3 * size_t(f0 + cf[lo]);
        const int p = ep[0], q = eq[0];
        const int npc = unit_prim ? 1 : (k.kpo[q + 1] - k.kpo[q]);
        const int qa = unit_prim ? k.bpo[p] : (k.bpo[p] + rem / npc);
        const int qc = unit_prim ? k.kpo[q] : (k.kpo[q] + rem % npc);
        eval_prim_quartet(ep, eq, qa, qc, nfx, nfy, Kacc);
      }
      if constexpr (F32) {
        static_for<NFX>([&](auto II) {
          constexpr int i = II();
          static_for<NFY>([&](auto KK) {
            constexpr int kk = KK();
            if (i < nfx && kk < nfy)
              sm_red[r * CHUNK + i * nfy + kk] = Kacc[i * NFY + kk];
          });
        });
        team.team_barrier();
        for (int c = r; c < nfx * nfy; c += nt) {
          double s = 0.0;
          for (int m = 0; m < nt; ++m)
            s += double(sm_red[m * CHUNK + c]);
          Kblk[c] += s;
        }
      }
      team.team_barrier();
      nfill = 0;
    }

    const int fx = k.first_bf[x], fy = k.first_bf[y];
    if constexpr (F32) {
      for (int c = r; c < nfx * nfy; c += nt) {
        const double s = Kblk[c];
        if (s == 0.0)
          continue;
        const int i = c / nfy, kk = c % nfy;
        Kokkos::atomic_add(&k.K[(fx + i) + n * (fy + kk)], s);
        if (!same || x != y)
          Kokkos::atomic_add(&k.K[(fy + kk) + n * (fx + i)], s);
      }
    } else {
      static_for<NFX>([&](auto II) {
        constexpr int i = II();
        static_for<NFY>([&](auto KK) {
          constexpr int kk = KK();
          if (i < nfx && kk < nfy)
            sm_red[r * CHUNK + i * nfy + kk] = Kacc[i * NFY + kk];
        });
      });
      team.team_barrier();
      for (int c = r; c < nfx * nfy; c += nt) {
        double s = 0.0;
        for (int m = 0; m < nt; ++m)
          s += double(sm_red[m * CHUNK + c]);
        if (s == 0.0)
          continue;
        const int i = c / nfy, kk = c % nfy;
        Kokkos::atomic_add(&k.K[(fx + i) + n * (fy + kk)], s);
        if (!same || x != y)
          Kokkos::atomic_add(&k.K[(fy + kk) + n * (fx + i)], s);
      }
    }
    team.team_barrier();
  }
};

// High-L classes (LP + LQ >= 5): a team per owner block (x, y).
// Uses early block skip, hardware ballot screening, persistent survivor
// buffering across rows, and batched parallel make_r across all TEAM threads
// before contracting W and A in team scratch.
template <int LP, int LQ, typename Real> struct EriKDevKernel {
  static constexpr bool F32 = std::is_same_v<Real, float>;
  static constexpr int PS = F32 ? 18 : 14;
  static constexpr int L = LP + LQ, NHB = nherm(LP), NHC = nherm(LQ), NHR = nherm(L);
  static constexpr int NFX = ncart(LP < 4 ? LP : 4), NFY = ncart(LQ < 4 ? LQ : 4);
#if defined(KOKKOS_ENABLE_HIP)
  static constexpr int TEAM = 128, RBASE = 1024, WMAX = 1024;
#else
  // On CUDA, slightly tighter FP64 scratch budgets raise SM occupancy from 2 -> 3 blocks/SM.
  static constexpr int TEAM = device_build ? 64 : 1;
  static constexpr int RBASE = F32 ? 3072 : 2048;
  static constexpr int WMAX = F32 ? 2560 : 1280;
#endif
  static constexpr int BUF = 128, BTILE = 64, SMAX = 64;
  static constexpr int NOWN = (NFX * NFY + TEAM - 1) / TEAM;
  static constexpr int RMAX = RBASE > NHR ? RBASE : NHR;
  EriKArgs k;
  int nseg{1};
  bool same{false};

  using Team = Kokkos::TeamPolicy<ExecSpace>::member_type;
  static constexpr bool ITAB = NHB * NHC <= 2048;
  static constexpr int NIDX = ITAB ? NHB * NHC : 1;
  static constexpr int EXTRA_BYTES = int((2 * BUF + BTILE + 2 * SMAX + 8) * sizeof(int)) + 192;

  KINT_FN static int rbud(const EriKArgs &a) {
    const long batch_min = long(NHR) * 32L < RMAX ? long(NHR) * 32L : RMAX;
    const long pair_need = long(NHR) * a.kmaxprim * (a.bmaxprim < 4 ? a.bmaxprim : 4);
    const long need = pair_need > batch_min ? pair_need : batch_min;
    const long fit =
        (long(a.smax) - EXTRA_BYTES - long(NIDX) * long(sizeof(short))) / long(sizeof(Real)) -
        wbud(a) - TEAM;
    const long top = fit < RMAX ? fit : RMAX;
    return int(need < NHR ? NHR : need > top ? (top > NHR ? top : NHR) : need);
  }
  KINT_FN static int wbud(const EriKArgs &a) {
    // Batch up to 4 bra-prim slices in Ws while keeping scratch small for high SM occupancy.
    const long mult = a.bmaxprim > 4 ? (a.bmaxprim < 8 ? a.bmaxprim : 8) : 4;
    const long need = long(NHB) * (a.nfx_max + a.nfy_max) * a.nfd_max * mult;
    const long least = long(NHB) * (a.nfx_max + a.nfy_max);
    return int(need > WMAX ? (least > WMAX ? least : WMAX) : need);
  }
  static size_t scratch_bytes(const EriKArgs &a) {
    return size_t(rbud(a) + wbud(a) + TEAM) * sizeof(Real) + NIDX * sizeof(short) + EXTRA_BYTES;
  }

  KINT_FN const Real *bp() const {
    if constexpr (F32)
      return k.bprim_f;
    else
      return k.bprim;
  }
  KINT_FN const Real *kp() const {
    if constexpr (F32)
      return k.kprim_f;
    else
      return k.kprim;
  }
  KINT_FN const Real *bt() const {
    if constexpr (F32)
      return k.btab_f;
    else
      return k.btab;
  }
  KINT_FN const Real *ktb() const {
    if constexpr (F32)
      return k.ktab_f;
    else
      return k.ktab;
  }
  KINT_FN Real dval(int row, int col) const {
    if constexpr (F32)
      return k.Df[row + size_t(k.nbf) * col];
    else
      return k.D[row + size_t(k.nbf) * col];
  }

  KINT_FN void make_r(int qa, int qc, Real *R) const {
    const Real *pa = bp() + PS * size_t(qa), *pc = kp() + PS * size_t(qc);
    const Real pe = pa[0], qe = pc[0];
    Real pq[3];
    for (int dd = 0; dd < 3; ++dd)
      pq[dd] = pc[1 + dd] - pa[1 + dd];
    Real inv_pq, rs;
    if constexpr (F32) {
      rs = fast_rsqrt(pe + qe);
      inv_pq = rs * rs;
      for (int dd = 0; dd < 3; ++dd)
        pq[dd] += pc[14 + dd] - pa[14 + dd];
      hermite_coulomb<L, Real>(k.boys_f32, pe * qe * inv_pq, pq[0], pq[1], pq[2], R, k.omega2);
    } else {
      inv_pq = Real(1) / (pe + qe);
      rs = Kokkos::sqrt(inv_pq);
      hermite_coulomb<L, Real>(k.boys, pe * qe * inv_pq, pq[0], pq[1], pq[2], R, k.omega2);
    }
    const Real pref = Real(two_pi_5_2) * pa[4] * pc[4] * rs;
    for (int h = 0; h < NHR; ++h)
      R[h] *= pref;
  }

  KINT_FN void operator()(const Team &team) const {
    const int blk = team.league_rank() / nseg, seg = team.league_rank() % nseg;
    int ix, iy;
    decode_owner(k, same, blk, ix, iy);
    const int e0 = k.boff[ix], ne_all = k.boff[ix + 1] - e0;
    const int f0 = k.koff[iy], nf_all = k.koff[iy + 1] - f0;
    if (ne_all == 0 || nf_all == 0)
      return;
    const double bq0 = k.bQ[k.bent[3 * size_t(e0)]];
    const double kq0 = k.kQ[k.kent[3 * size_t(f0)]];
    if (k.cut > 0.0 && bq0 * kq0 * k.dsh_all < k.cut)
      return;
    int ne = ne_all, nf = nf_all;
    if (k.cut > 0.0 && k.dsh_all > 0.0) {
      const double bneed = k.cut / (kq0 * k.dsh_all);
      if (k.bQ[k.bent[3 * size_t(e0 + ne_all - 1)]] < bneed) {
        int lo = 0, hi = ne_all;
        while (lo < hi) {
          const int m = (lo + hi) >> 1;
          if (k.bQ[k.bent[3 * size_t(e0 + m)]] >= bneed)
            lo = m + 1;
          else
            hi = m;
        }
        ne = lo;
      }
      const double kneed = k.cut / (bq0 * k.dsh_all);
      if (k.kQ[k.kent[3 * size_t(f0 + nf_all - 1)]] < kneed) {
        int lo = 0, hi = nf_all;
        while (lo < hi) {
          const int m = (lo + hi) >> 1;
          if (k.kQ[k.kent[3 * size_t(f0 + m)]] >= kneed)
            lo = m + 1;
          else
            hi = m;
        }
        nf = lo;
      }
    }
    if (ne == 0 || nf == 0)
      return;

    const int x = k.bsh[ix], y = k.ksh[iy];
    const int nt = team.team_size(), r = team.team_rank();
    const int RBUD = rbud(k), WBUD = wbud(k), rslots = RBUD / NHR;
    Real *Rs = static_cast<Real *>(team.team_scratch(0).get_shmem(sizeof(Real) * RBUD));
    Real *Ws = static_cast<Real *>(team.team_scratch(0).get_shmem(sizeof(Real) * WBUD));
    Real *Ps = static_cast<Real *>(team.team_scratch(0).get_shmem(sizeof(Real) * TEAM));
    int *ce = static_cast<int *>(team.team_scratch(0).get_shmem(sizeof(int) * BUF));
    int *cf = static_cast<int *>(team.team_scratch(0).get_shmem(sizeof(int) * BUF));
    int *cslot = static_cast<int *>(team.team_scratch(0).get_shmem(sizeof(int) * (BTILE + 3)));
    int *s_mb = static_cast<int *>(team.team_scratch(0).get_shmem(sizeof(int) * SMAX));
    int *s_a = static_cast<int *>(team.team_scratch(0).get_shmem(sizeof(int) * SMAX));
    int *wcnt = static_cast<int *>(team.team_scratch(0).get_shmem(sizeof(int) * 2));
    short *Is = static_cast<short *>(team.team_scratch(0).get_shmem(sizeof(short) * NIDX));
    if constexpr (ITAB) {
      for (int w = r; w < NHB * NHC; w += nt) {
        const int tv = k.tuv[w / NHC], wv = k.tuv[w % NHC];
        Is[w] = short(hermite_index((tv & 63) + (wv & 63), ((tv >> 6) & 63) + ((wv >> 6) & 63),
                                    (tv >> 12) + (wv >> 12)));
      }
      team.team_barrier();
    }
    const int nfx = nbf_shell(k.lsh[x], k.pure), nfy = nbf_shell(k.lsh[y], k.pure);
    // Every pair in this owner block has identical nfb and nfd (owner shells x, y are fixed).
    const int nfb_blk = nbf_shell(k.lsh[k.bent[3 * size_t(e0) + 1]], k.pure);
    const int nfd_blk = nbf_shell(k.lsh[k.kent[3 * size_t(f0) + 1]], k.pure);
    const int lt_blk = Kokkos::max(1, Kokkos::min(nfd_blk, WBUD / (NHB * (nfx + nfy))));
    const int per_a_blk = NHB * (nfx + nfy) * lt_blk;
    const int max_qa_blk = Kokkos::max(1, WBUD / per_a_blk);
    const int nik = nfx * nfy, np = nik < nt ? nt / nik : 1;
    const size_t n = size_t(k.nbf);
    double Kacc[NOWN] = {};

    auto flush = [&](int nfill) {
      int m0 = 0;
      while (m0 < nfill) {
        const int p0 = k.bent[3 * size_t(e0 + ce[m0])];
        const int q0 = k.kent[3 * size_t(f0 + cf[m0])];
        const int npa0 = k.bpo[p0 + 1] - k.bpo[p0];
        const int np0 = npa0 * (k.kpo[q0 + 1] - k.kpo[q0]);
        if (np0 <= rslots && npa0 <= SMAX) {
          if (r == 0) {
            int tot = 0, mb = 0, nsl = 0;
            cslot[0] = 0;
            while (mb < BTILE && m0 + mb < nfill) {
              const int pi = k.bent[3 * size_t(e0 + ce[m0 + mb])];
              const int qi = k.kent[3 * size_t(f0 + cf[m0 + mb])];
              const int npa = k.bpo[pi + 1] - k.bpo[pi];
              const int npi = npa * (k.kpo[qi + 1] - k.kpo[qi]);
              if (tot + npi > rslots || nsl + npa > SMAX)
                break;
              for (int a = 0; a < npa; ++a) {
                s_mb[nsl] = mb;
                s_a[nsl] = a;
                ++nsl;
              }
              tot += npi;
              cslot[mb + 1] = tot;
              ++mb;
            }
            cslot[BTILE + 1] = mb;
            cslot[BTILE + 2] = nsl;
          }
          team.team_barrier();
          const int nbatch = cslot[BTILE + 1], nsl = cslot[BTILE + 2], total_prims = cslot[nbatch];
          if (total_prims == nbatch) {
            for (int w = r; w < nbatch; w += nt) {
              const int pi = k.bent[3 * size_t(e0 + ce[m0 + w])];
              const int qi = k.kent[3 * size_t(f0 + cf[m0 + w])];
              make_r(k.bpo[pi], k.kpo[qi], Rs + size_t(w) * NHR);
            }
          } else {
            for (int w = r; w < total_prims; w += nt) {
              int lo = 0, hi = nbatch;
              while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                if (cslot[mid] <= w)
                  lo = mid;
                else
                  hi = mid;
              }
              const int pi = k.bent[3 * size_t(e0 + ce[m0 + lo])];
              const int qi = k.kent[3 * size_t(f0 + cf[m0 + lo])];
              const int npc = k.kpo[qi + 1] - k.kpo[qi];
              const int rem = w - cslot[lo];
              make_r(k.bpo[pi] + rem / npc, k.kpo[qi] + rem % npc, Rs + size_t(w) * NHR);
            }
          }
          team.team_barrier();
          // Batched W/A contraction across up to max_qa_blk bra-prim slices simultaneously!
          for (int s0 = 0; s0 < nsl; s0 += max_qa_blk) {
            const int nqa = Kokkos::min(max_qa_blk, nsl - s0);
            for (int l0 = 0; l0 < nfd_blk; l0 += lt_blk) {
              const int nl = Kokkos::min(lt_blk, nfd_blk - l0);
              const int nw = NHB * nfy * nl, na = NHB * nfx * nl, nwa = nw + na;
              for (int w = r; w < nqa * nwa; w += nt) {
                const int ja = w / nwa, m = w % nwa;
                const int sl = s0 + ja;
                const int mb = s_mb[sl], a_idx = s_a[sl];
                const int *ep = k.bent + 3 * size_t(e0 + ce[m0 + mb]);
                const int *eq = k.kent + 3 * size_t(f0 + cf[m0 + mb]);
                const int p = ep[0], b = ep[1], q = eq[0], d = eq[1];
                const bool xfirst = ep[2], yfirst = eq[2];
                Real *out = Ws + size_t(ja) * nwa;
                if (m < nw) {
                  const int pc0 = k.kpo[q], npc = k.kpo[q + 1] - pc0;
                  const int sy = yfirst ? nfd_blk : 1, sds = yfirst ? 1 : nfy;
                  const int h = m / (nfy * nl), kk = (m / nl) % nfy, l = l0 + m % nl;
                  const int tv = k.tuv[h], t = tv & 63, u = (tv >> 6) & 63, v = tv >> 12;
                  const int rbase = cslot[mb] + a_idx * npc;
                  Real sum = Real(0);
                  for (int c = 0; c < npc; ++c) {
                    const Real *Rc = Rs + size_t(rbase + c) * NHR;
                    const Real *Ec =
                        ktb() + size_t(pc0 + c) * k.tsk + size_t(kk * sy + l * sds) * NHC;
                    if constexpr (ITAB) {
                      const short *ih = Is + h * NHC;
                      if constexpr (NHC <= 10) {
#pragma unroll
                        for (int hc = 0; hc < NHC; ++hc)
                          sum += Rc[ih[hc]] * Ec[hc];
                      } else {
                        for (int hc = 0; hc < NHC; ++hc)
                          sum += Rc[ih[hc]] * Ec[hc];
                      }
                    } else {
                      for (int hc = 0; hc < NHC; ++hc) {
                        const int wv = k.tuv[hc];
                        sum += Rc[hermite_index(t + (wv & 63), u + ((wv >> 6) & 63),
                                                v + (wv >> 12))] *
                               Ec[hc];
                      }
                    }
                  }
                  if ((t + u + v) & 1)
                    sum = -sum;
                  out[m] = sum;
                } else {
                  const int fb = k.first_bf[b], fd = k.first_bf[d];
                  const int sx = xfirst ? nfb_blk : 1, sbs = xfirst ? 1 : nfx;
                  const int mm = m - nw;
                  const int h = mm / (nfx * nl), i = (mm / nl) % nfx, l = l0 + mm % nl;
                  const Real *Eb = bt() + size_t(k.bpo[p] + a_idx) * k.tsb;
                  Real a = Real(0);
                  for (int j = 0; j < nfb_blk; ++j)
                    a += Eb[(i * sx + j * sbs) * NHB + h] * dval(fb + j, fd + l);
                  out[m] = a;
                }
              }
              team.team_barrier();
              const int nh = nqa * NHB;
              auto part = [&](int i, int kk, int g) {
                Real sum = Real(0);
                for (int jh = g; jh < nh; jh += np) {
                  const int ja = jh / NHB, h = jh % NHB;
                  const Real *wj = Ws + size_t(ja) * nwa;
                  const Real *ah = wj + nw + (h * nfx + i) * nl, *wh = wj + (h * nfy + kk) * nl;
                  for (int l = 0; l < nl; ++l)
                    sum += ah[l] * wh[l];
                }
                return sum;
              };
              if (np > 1) {
                if (r < np * nik)
                  Ps[r] = part((r % nik) / nfy, r % nfy, r / nik);
                team.team_barrier();
                if (r < nik) {
                  Real sum = Real(0);
                  for (int g = 0; g < np; ++g)
                    sum += Ps[g * nik + r];
                  Kacc[0] += double(sum);
                }
              } else {
                for (int o = 0; o < NOWN; ++o) {
                  const int c = r + o * nt;
                  if (c >= nik)
                    break;
                  Kacc[o] += double(part(c / nfy, c % nfy, 0));
                }
              }
              team.team_barrier();
            }
          }
          m0 += nbatch;
        } else {
          const int *ep = k.bent + 3 * size_t(e0 + ce[m0]);
          const int *eq = k.kent + 3 * size_t(f0 + cf[m0]);
          const int p = ep[0], b = ep[1], q = eq[0], d = eq[1];
          const bool xfirst = ep[2], yfirst = eq[2];
          const int nfb = nbf_shell(k.lsh[b], k.pure), fb = k.first_bf[b];
          const int nfd = nbf_shell(k.lsh[d], k.pure), fd = k.first_bf[d];
          const int sx = xfirst ? nfb : 1, sbs = xfirst ? 1 : nfx;
          const int sy = yfirst ? nfd : 1, sds = yfirst ? 1 : nfy;
          const int pa0 = k.bpo[p], npa = k.bpo[p + 1] - pa0;
          const int pc0 = k.kpo[q], npc = k.kpo[q + 1] - pc0;
          const int lt = Kokkos::max(1, Kokkos::min(nfd, WBUD / (NHB * (nfx + nfy))));
          const int CC = rslots;
          const int nik = nfx * nfy, np = nik < nt ? nt / nik : 1;
          for (int a0 = 0; a0 < npa; ++a0) {
            for (int l0 = 0; l0 < nfd; l0 += lt) {
              const int nl = Kokkos::min(lt, nfd - l0);
              const int nw = NHB * nfy * nl, na = NHB * nfx * nl, nwa = nw + na;
              for (int c0 = 0; c0 < npc; c0 += CC) {
                const int c1 = Kokkos::min(npc, c0 + CC);
                if (c0 > 0)
                  team.team_barrier();
                for (int w = r; w < c1 - c0; w += nt)
                  make_r(pa0 + a0, pc0 + c0 + w, Rs + size_t(w) * NHR);
                team.team_barrier();
                const int span = c0 == 0 ? nwa : nw;
                for (int m = r; m < span; m += nt) {
                  if (m < nw) {
                    const int h = m / (nfy * nl), kk = (m / nl) % nfy, l = l0 + m % nl;
                    const int tv = k.tuv[h], t = tv & 63, u = (tv >> 6) & 63, v = tv >> 12;
                    Real sum = Real(0);
                    for (int c = c0; c < c1; ++c) {
                      const Real *Rc = Rs + size_t(c - c0) * NHR;
                      const Real *Ec =
                          ktb() + size_t(pc0 + c) * k.tsk + size_t(kk * sy + l * sds) * NHC;
                      if constexpr (ITAB) {
                        const short *ih = Is + h * NHC;
                        for (int hc = 0; hc < NHC; ++hc)
                          sum += Rc[ih[hc]] * Ec[hc];
                      } else {
                        for (int hc = 0; hc < NHC; ++hc) {
                          const int wv = k.tuv[hc];
                          sum += Rc[hermite_index(t + (wv & 63), u + ((wv >> 6) & 63),
                                                  v + (wv >> 12))] *
                                 Ec[hc];
                        }
                      }
                    }
                    if ((t + u + v) & 1)
                      sum = -sum;
                    Ws[m] = c0 == 0 ? sum : Ws[m] + sum;
                  } else {
                    const int mm = m - nw;
                    const int h = mm / (nfx * nl), i = (mm / nl) % nfx, l = l0 + mm % nl;
                    const Real *Eb = bt() + size_t(pa0 + a0) * k.tsb;
                    Real a = Real(0);
                    for (int j = 0; j < nfb; ++j)
                      a += Eb[(i * sx + j * sbs) * NHB + h] * dval(fb + j, fd + l);
                    Ws[m] = a;
                  }
                }
              }
              team.team_barrier();
              auto part = [&](int i, int kk, int g) {
                Real sum = Real(0);
                for (int h = g; h < NHB; h += np) {
                  const Real *ah = Ws + nw + (h * nfx + i) * nl, *wh = Ws + (h * nfy + kk) * nl;
                  for (int l = 0; l < nl; ++l)
                    sum += ah[l] * wh[l];
                }
                return sum;
              };
              if (np > 1) {
                if (r < np * nik)
                  Ps[r] = part((r % nik) / nfy, r % nfy, r / nik);
                team.team_barrier();
                if (r < nik) {
                  Real sum = Real(0);
                  for (int g = 0; g < np; ++g)
                    sum += Ps[g * nik + r];
                  Kacc[0] += double(sum);
                }
              } else {
                for (int o = 0; o < NOWN; ++o) {
                  const int c = r + o * nt;
                  if (c >= nik)
                    break;
                  Kacc[o] += double(part(c / nfy, c % nfy, 0));
                }
              }
              team.team_barrier();
            }
          }
          ++m0;
        }
      }
      team.team_barrier();
    };

    const double kq_last = k.kQ[k.kent[3 * size_t(f0 + nf - 1)]];
    int nfill = 0;
    for (int e = seg; e < ne; e += nseg) {
      const int *ep = k.bent + 3 * size_t(e0 + e);
      const int p = ep[0], b = ep[1];
      const double bqp = k.bQ[p], dmb = k.dsh_max[b];
      if (bqp * kq0 * dmb < k.cut)
        continue;
      int nf_e = nf;
      if (nf > TEAM && k.cut > 0.0 && bqp * kq_last * dmb < k.cut) {
        const double need = k.cut / (bqp * dmb);
        int lo = 0, hi = nf;
        while (lo < hi) {
          const int m = (lo + hi) >> 1;
          if (k.kQ[k.kent[3 * size_t(f0 + m)]] >= need)
            lo = m + 1;
          else
            hi = m;
        }
        nf_e = lo;
      }
      const double *drow = k.dsh + size_t(b) * k.nsh;
      for (int fbase = 0; fbase < nf_e; fbase += TEAM) {
        const int nch = Kokkos::min(int(TEAM), nf_e - fbase);
        if (nfill + nch > BUF) {
          team.team_barrier();
          flush(nfill);
          nfill = 0;
        }
        const int f = fbase + r;
        bool on = false;
        if (r < nch) {
          const int *eq = k.kent + 3 * size_t(f0 + f);
          const double bnd = bqp * k.kQ[eq[0]] * drow[eq[1]];
          on = bnd >= k.cut && (k.cut_hi <= 0.0 || bnd < k.cut_hi);
        }
        const int nadd = compact_ef_chunk<TEAM>(team, r, nch, on, e, f, ce, cf, wcnt, nfill);
        nfill += nadd;
        if (nfill >= BTILE) {
          team.team_barrier();
          flush(nfill);
          nfill = 0;
        }
      }
    }
    if (nfill > 0) {
      team.team_barrier();
      flush(nfill);
    }

    const int fx = k.first_bf[x], fy = k.first_bf[y];
    for (int o = 0; o < NOWN; ++o) {
      const int c = r + o * nt;
      if (c >= nfx * nfy)
        break;
      const double v = Kacc[o];
      if (v == 0.0)
        continue;
      const int i = c / nfy, kk = c % nfy;
      Kokkos::atomic_add(&k.K[(fx + i) + n * (fy + kk)], v);
      if (!same || x != y)
        Kokkos::atomic_add(&k.K[(fy + kk) + n * (fx + i)], v);
    }
  }
};

} // namespace kint::detail

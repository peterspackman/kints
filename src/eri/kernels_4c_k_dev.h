#pragma once
// Device exchange (method in eri_dev.h, EriKArgs): included only by the
// per-class instance TUs, through eri_k_dev_impl.h.
#include "core/hermite_coulomb.h"
#include "core/kernels_common.h"
#include "eri/eri_dev.h"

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

// Small classes (LP + LQ <= 2): a team per owner block, its threads
// splitting the pairs of pairs, each with its own W (the same sums as
// EriKDevKernel's), the team's sum in a fixed order at the end.
template <int LP, int LQ, typename Real> struct EriKThreadKernel {
  static constexpr bool F32 = std::is_same_v<Real, float>;
  static constexpr int PS = F32 ? 18 : 14;
  static constexpr int L = LP + LQ, NHB = nherm(LP), NHC = nherm(LQ), NHR = nherm(L);
  static constexpr int NFX = ncart(LP < 4 ? LP : 4), NFY = ncart(LQ < 4 ? LQ : 4);
  static constexpr int TEAM = device_build ? 64 : 1, CHUNK = 32, PTILE = 256;
  // Exact ket-side function-pair count when LQ <= 1 (1 for (0,0), 3 for (1,0)),
  // else upper bound 9 for (1,1)/(2,0) so W stays small and register-resident.
  static constexpr int NYD = LQ == 0 ? 1 : LQ == 1 ? 3 : 9;
  static constexpr int NW = NHB * NYD;
  EriKArgs k;
  int nseg{1};
  bool same{false};

  using Team = Kokkos::TeamPolicy<ExecSpace>::member_type;
  using Scratch = Kokkos::View<double *, typename ExecSpace::scratch_memory_space,
                               Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  static size_t scratch_bytes(const EriKArgs &) {
    const size_t red = Scratch::shmem_size(size_t(TEAM) * CHUNK);
    const size_t lst = size_t(PTILE) * sizeof(int) + 64;
    return red > lst ? red : lst;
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

  KINT_FN void operator()(const Team &team) const {
    const int blk = team.league_rank() / nseg, seg = team.league_rank() % nseg;
    int ix, iy;
    decode_owner(k, same, blk, ix, iy);
    const int x = k.bsh[ix], y = k.ksh[iy];
    if (x < y)
      return;
    const int nfx = nbf_shell(k.lsh[x], k.pure), nfy = nbf_shell(k.lsh[y], k.pure);
    const int e0 = k.boff[ix], ne_all = k.boff[ix + 1] - e0;
    const int f0 = k.koff[iy], nf_all = k.koff[iy + 1] - f0;
    // Entries are sorted by Q descending: trim tails that can never pass cut.
    const double bq0 = ne_all > 0 ? k.bQ[k.bent[3 * size_t(e0)]] : 0.0;
    const double kq0 = nf_all > 0 ? k.kQ[k.kent[3 * size_t(f0)]] : 0.0;
    int ne = ne_all, nf = nf_all;
    if (k.cut > 0.0 && k.dsh_all > 0.0) {
      const double bneed = k.cut / (kq0 * k.dsh_all);
      int lo = 0, hi = ne_all;
      while (lo < hi) {
        const int m = (lo + hi) / 2;
        if (k.bQ[k.bent[3 * size_t(e0 + m)]] >= bneed)
          lo = m + 1;
        else
          hi = m;
      }
      ne = lo;
      const double kneed = k.cut / (bq0 * k.dsh_all);
      lo = 0, hi = nf_all;
      while (lo < hi) {
        const int m = (lo + hi) / 2;
        if (k.kQ[k.kent[3 * size_t(f0 + m)]] >= kneed)
          lo = m + 1;
        else
          hi = m;
      }
      nf = lo;
    }
    const size_t n = size_t(k.nbf);
    double Kacc[NFX * NFY] = {};
    // Overlay the compaction list onto the reduction scratch buffer.
    Scratch sm(team.team_scratch(0), size_t(TEAM) * CHUNK);
    int *clist = reinterpret_cast<int *>(sm.data());
    const int ntot = ne * nf;
    for (int t0 = seg * int(PTILE); t0 < ntot; t0 += nseg * int(PTILE)) {
      const int nt_tile = Kokkos::min(int(PTILE), ntot - t0);
      int nkeep = 0;
      Kokkos::parallel_scan(
          Kokkos::TeamThreadRange(team, nt_tile),
          [&](const int idx, int &acc, const bool final) {
            const int c = t0 + idx;
            const int *ep = k.bent + 3 * size_t(e0 + c / nf);
            const int *eq = k.kent + 3 * size_t(f0 + c % nf);
            const double bnd = k.bQ[ep[0]] * k.kQ[eq[0]] * k.dsh[size_t(ep[1]) * k.nsh + eq[1]];
            const bool on = bnd >= k.cut && (k.cut_hi <= 0.0 || bnd < k.cut_hi);
            if (final && on)
              clist[acc] = c;
            acc += on;
          },
          nkeep);
      team.team_barrier();
      for (int idx = team.team_rank(); idx < nkeep; idx += team.team_size()) {
        const int c = clist[idx];
        const int *ep = k.bent + 3 * size_t(e0 + c / nf), *eq = k.kent + 3 * size_t(f0 + c % nf);
        const int p = ep[0], b = ep[1], q = eq[0], d = eq[1];
        const bool xfirst = ep[2], yfirst = eq[2];
        const int nfb = nbf_shell(k.lsh[b], k.pure), nfd = nbf_shell(k.lsh[d], k.pure);
        const int fb = k.first_bf[b], fd = k.first_bf[d];
        // E^xb_t(i, j) at bt()[qa TSB + (i sx + j sb) NHB + t]
        const int sx = xfirst ? nfb : 1, sbs = xfirst ? 1 : nfx;
        (void)sx;
        (void)sbs;
        for (int qa = k.bpo[p]; qa < k.bpo[p + 1]; ++qa) {
          const Real *pa = bp() + PS * size_t(qa);
          const Real *Eb = bt() + size_t(qa) * k.tsb;
          Real W[NW] = {};
          for (int qc = k.kpo[q]; qc < k.kpo[q + 1]; ++qc) {
            const Real *pc = kp() + PS * size_t(qc);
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
              hermite_coulomb<L, Real>(k.boys_f32, pe * qe * inv_pq, pq[0], pq[1], pq[2], R,
                                       k.omega2);
            } else {
              inv_pq = Real(1) / (pe + qe);
              rs = Kokkos::sqrt(inv_pq);
              hermite_coulomb<L, Real>(k.boys, pe * qe * inv_pq, pq[0], pq[1], pq[2], R, k.omega2);
            }
            const Real pref = Real(two_pi_5_2) * pa[4] * pc[4] * rs;
            static_for<NHB>([&](auto H) {
              constexpr int h = H();
              constexpr auto pt = hermite_powers(h);
              const Real ph = ((pt.x + pt.y + pt.z) & 1) ? -pref : pref;
              static_for<NHC>([&](auto HC) {
                constexpr int hc = HC();
                constexpr auto pw = hermite_powers(hc);
                constexpr int ridx = hermite_index(pt.x + pw.x, pt.y + pw.y, pt.z + pw.z);
                const Real r = ph * R[ridx];
                if constexpr (LQ <= 1) {
                  // m = kk * sy + l * sds covers [0, NYD) in Ec memory order;
                  // compile-time indexing keeps W 100% in registers (0 spills).
                  static_for<NYD>([&](auto M) {
                    constexpr int m = M();
                    W[h * NYD + m] += r * Ec[m * NHC + hc];
                  });
                } else {
                  const int nyd = nfy * nfd;
                  static_for<NYD>([&](auto M) {
                    constexpr int m = M();
                    if (m < nyd)
                      W[h * NYD + m] += r * Ec[m * NHC + hc];
                  });
                }
              });
            });
          }
          if constexpr (LP <= 1 && LQ <= 1) {
            // For LP <= 1, LQ <= 1 the shell sizes are fixed by (xfirst, yfirst):
            // static_for over all loops keeps both W and Kacc in registers.
            auto contract_fixed = [&](auto NX, auto NB, auto NY, auto ND, auto XF, auto YF) {
              constexpr int nx = NX(), nb = NB(), ny = NY(), nd = ND();
              constexpr int sx_c = XF() ? nb : 1, sb_c = XF() ? 1 : nx;
              constexpr int sy_c = YF() ? nd : 1, sd_c = YF() ? 1 : ny;
              static_for<NHB>([&](auto H) {
                constexpr int h = H();
                static_for<nd>([&](auto LL) {
                  constexpr int l = LL();
                  static_for<nx>([&](auto II) {
                    constexpr int i = II();
                    Real a = Real(0);
                    static_for<nb>([&](auto JJ) {
                      constexpr int j = JJ();
                      a += Eb[(i * sx_c + j * sb_c) * NHB + h] *
                           Real(k.D[(fb + j) + n * (fd + l)]);
                    });
                    static_for<ny>([&](auto KK) {
                      constexpr int kk = KK();
                      Kacc[i * NFY + kk] += double(a * W[h * NYD + kk * sy_c + l * sd_c]);
                    });
                  });
                });
              });
            };
            if constexpr (LP == 0 && LQ == 0) {
              contract_fixed(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{},
                             std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{},
                             std::true_type{}, std::true_type{});
            } else if constexpr (LP == 1 && LQ == 0) {
              if (xfirst)
                contract_fixed(std::integral_constant<int, 3>{}, std::integral_constant<int, 1>{},
                               std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{},
                               std::true_type{}, std::true_type{});
              else
                contract_fixed(std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{},
                               std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{},
                               std::false_type{}, std::true_type{});
            } else if constexpr (LP == 0 && LQ == 1) {
              if (yfirst)
                contract_fixed(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{},
                               std::integral_constant<int, 3>{}, std::integral_constant<int, 1>{},
                               std::true_type{}, std::true_type{});
              else
                contract_fixed(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{},
                               std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{},
                               std::true_type{}, std::false_type{});
            } else {
              // LP == 1 && LQ == 1
              if (xfirst && yfirst)
                contract_fixed(std::integral_constant<int, 3>{}, std::integral_constant<int, 1>{},
                               std::integral_constant<int, 3>{}, std::integral_constant<int, 1>{},
                               std::true_type{}, std::true_type{});
              else if (xfirst)
                contract_fixed(std::integral_constant<int, 3>{}, std::integral_constant<int, 1>{},
                               std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{},
                               std::true_type{}, std::false_type{});
              else if (yfirst)
                contract_fixed(std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{},
                               std::integral_constant<int, 3>{}, std::integral_constant<int, 1>{},
                               std::false_type{}, std::true_type{});
              else
                contract_fixed(std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{},
                               std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{},
                               std::false_type{}, std::false_type{});
            }
          } else if constexpr (LQ == 0) {
            // LP == 2, LQ == 0: nfy = nfd = 1; static_for keeps W[10] and Kacc[6] in registers.
            static_for<NHB>([&](auto H) {
              constexpr int h = H();
              const Real wh = W[h];
              static_for<NFX>([&](auto II) {
                constexpr int i = II();
                if (i < nfx) {
                  Real a = Real(0);
                  for (int j = 0; j < nfb; ++j)
                    a += Eb[(i * sx + j * sbs) * NHB + h] * Real(k.D[(fb + j) + n * fd]);
                  Kacc[i] += double(a * wh);
                }
              });
            });
          } else {
            // LP == 0, LQ == 2: NHB = nfx = nfb = 1; ket is (1,1) (3x3) or (2,0) (nfy x 1 / 1 x nfd).
            // Static indexing of W[9] and Kacc[6] eliminates all local-memory spills.
            const Real eb0 = Eb[0];
            if (nfd == 1) {
              const Real a = eb0 * Real(k.D[fb + n * fd]);
              static_for<NFY>([&](auto KK) {
                constexpr int kk = KK();
                if (kk < nfy)
                  Kacc[kk] += double(a * W[kk]);
              });
            } else if (nfy == 1) {
              Real acc0 = Real(0);
              static_for<NFY>([&](auto LL) {
                constexpr int l = LL();
                if (l < nfd)
                  acc0 += eb0 * Real(k.D[fb + n * (fd + l)]) * W[l];
              });
              Kacc[0] += double(acc0);
            } else if (yfirst) {
              // (1,1) ket with yfirst: nfy = 3, nfd = 3, sy = 3, sds = 1
              static_for<3>([&](auto LL) {
                constexpr int l = LL();
                const Real a = eb0 * Real(k.D[fb + n * (fd + l)]);
                static_for<3>([&](auto KK) {
                  constexpr int kk = KK();
                  Kacc[kk] += double(a * W[kk * 3 + l]);
                });
              });
            } else {
              // (1,1) ket with !yfirst: nfy = 3, nfd = 3, sy = 1, sds = 3
              static_for<3>([&](auto LL) {
                constexpr int l = LL();
                const Real a = eb0 * Real(k.D[fb + n * (fd + l)]);
                static_for<3>([&](auto KK) {
                  constexpr int kk = KK();
                  Kacc[kk] += double(a * W[l * 3 + kk]);
                });
              });
            }
          }
        }
      }
      team.team_barrier();
    }
    // the team's sum, in a fixed order: NFX * NFY <= 9 <= CHUNK for LP + LQ <= 2,
    // so static_for keeps Kacc 100% statically indexed (zero local-memory spills).
    const int fx = k.first_bf[x], fy = k.first_bf[y], r = team.team_rank();
    static_assert(NFX * NFY <= CHUNK, "EriKThreadKernel block must fit in one CHUNK");
    static_for<NFX>([&](auto II) {
      constexpr int i = II();
      static_for<NFY>([&](auto KK) {
        constexpr int kk = KK();
        if (i < nfx && kk < nfy)
          sm(r * CHUNK + i * nfy + kk) = Kacc[i * NFY + kk];
      });
    });
    team.team_barrier();
    for (int c = r; c < nfx * nfy; c += team.team_size()) {
      double s = 0.0;
      for (int m = 0; m < team.team_size(); ++m)
        s += sm(m * CHUNK + c);
      const int i = c / nfy, kk = c % nfy;
      if (nseg > 1) {
        Kokkos::atomic_add(&k.K[(fx + i) + n * (fy + kk)], s);
        if (x != y)
          Kokkos::atomic_add(&k.K[(fy + kk) + n * (fx + i)], s);
      } else {
        k.K[(fx + i) + n * (fy + kk)] += s;
        if (x != y)
          k.K[(fy + kk) + n * (fx + i)] += s;
      }
    }
    team.team_barrier();
  }
};

// A team per owner block (x, y), x >= y, x a shell of the bra class's pairs
// and y of the ket class's: K_xy += sum over the pairs (x, b) and (y, d) of
// the classes of (xb|yd) D_bd. The team takes the pairs of pairs one at a
// time, all its threads on each: per bra primitive pair, with
//   W_t(k, l) = sum_ket prims pref (-1)^|t| sum_tau R_(t+tau)(Q - P) E^yd_tau(k, l),
//   A_t(i, l) = sum_j E^xb_t(i, j) D(b_j, d_l),
//   K[i][k] += sum_t sum_l A_t(i, l) W_t(k, l),
// R of a block of bra primitives' quartets made at once into team scratch,
// those primitives' W and A there too (d's functions in tiles that fit),
// and each thread owning fixed entries of the block (their sums split among
// the team's other threads in fixed parts when the block is small), so that
// every sum is in a fixed order.
// Kets with Q_xb Q_yd max|D_bd| in [cut, cut_hi) (cut_hi 0: no top).
template <int LP, int LQ, typename Real> struct EriKDevKernel {
  static constexpr bool F32 = std::is_same_v<Real, float>;
  static constexpr int PS = F32 ? 18 : 14;
  static constexpr int L = LP + LQ, NHB = nherm(LP), NHC = nherm(LQ), NHR = nherm(L);
  static constexpr int NFX = ncart(LP < 4 ? LP : 4), NFY = ncart(LQ < 4 ? LQ : 4);
  // Team size and scratch budgets per backend: on MI250X (64 KB of LDS per
  // CU) smaller budgets and two-wave teams keep more teams resident.
#if defined(KOKKOS_ENABLE_HIP)
  static constexpr int TEAM = 128, RBASE = 1024, WMAX = 1024;
#else
  static constexpr int TEAM = device_build ? 64 : 1, RBASE = 3072, WMAX = 2560;
#endif
  // K entries a thread owns
  static constexpr int NOWN = (NFX * NFY + TEAM - 1) / TEAM;
  // team scratch, in Reals: R of a block of primitive quartets (at most
  // RMAX), then W and A (at most WMAX unless one primitive's W and A for
  // one function needs more), each sized for the class
  static constexpr int RMAX = RBASE > NHR ? RBASE : NHR;
  EriKArgs k;
  int nseg{1};
  bool same{false};

  using Team = Kokkos::TeamPolicy<ExecSpace>::member_type;
  // R's index of (t + tau) per (h, hc), in scratch while small
  static constexpr bool ITAB = NHB * NHC <= 2048;
  static constexpr int NIDX = ITAB ? NHB * NHC : 1;
  // R's budget also leaves W, A and the rest within the device's scratch
  KINT_FN static int rbud(const EriKArgs &a) {
    const long need = long(NHR) * a.kmaxprim * (a.bmaxprim < 4 ? a.bmaxprim : 4);
    const long fit = (long(a.smax) - 128 - long(NIDX) * long(sizeof(short))) / long(sizeof(Real)) -
                     wbud(a) - TEAM;
    const long top = fit < RMAX ? fit : RMAX;
    return int(need < NHR ? NHR : need > top ? (top > NHR ? top : NHR) : need);
  }
  KINT_FN static int wbud(const EriKArgs &a) {
    const long need =
        long(NHB) * (a.nfx_max + a.nfy_max) * a.nfd_max * (a.bmaxprim < 16 ? a.bmaxprim : 16);
    // at least one primitive's W and A for one of d's functions
    const long least = long(NHB) * (a.nfx_max + a.nfy_max);
    return int(need > WMAX ? (least > WMAX ? least : WMAX) : need);
  }
  static size_t scratch_bytes(const EriKArgs &a) {
    return size_t(rbud(a) + wbud(a) + TEAM) * sizeof(Real) + NIDX * sizeof(short) + 128;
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

  // pref R_t(Q - P) of bra primitive qa and ket primitive qc into R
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
    const int x = k.bsh[ix], y = k.ksh[iy];
    if (x < y)
      return;
    const int nt = team.team_size(), r = team.team_rank();
    const int RBUD = rbud(k), WBUD = wbud(k);
    Real *Rs = static_cast<Real *>(team.team_scratch(0).get_shmem(sizeof(Real) * RBUD));
    Real *Ws = static_cast<Real *>(team.team_scratch(0).get_shmem(sizeof(Real) * WBUD));
    Real *Ps = static_cast<Real *>(team.team_scratch(0).get_shmem(sizeof(Real) * TEAM));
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
    const int e0 = k.boff[ix], ne = k.boff[ix + 1] - e0;
    const int f0 = k.koff[iy], nf = k.koff[iy + 1] - f0;
    const double kq0 = nf > 0 ? k.kQ[k.kent[3 * size_t(f0)]] : 0.0;
    const size_t n = size_t(k.nbf);
    double Kacc[NOWN] = {};
    for (int e = seg; e < ne; e += nseg) {
      const int *ep = k.bent + 3 * size_t(e0 + e);
      const int p = ep[0], b = ep[1];
      const double bqp = k.bQ[p];
      if (bqp * kq0 * k.dsh_all < k.cut)
        break;
      const double dmb = k.dsh_max[b];
      if (bqp * kq0 * dmb < k.cut)
        continue;
      const bool xfirst = ep[2];
      const int nfb = nbf_shell(k.lsh[b], k.pure), fb = k.first_bf[b];
      const int sx = xfirst ? nfb : 1, sbs = xfirst ? 1 : nfx;
      const int pa0 = k.bpo[p], npa = k.bpo[p + 1] - pa0;
      for (int f = 0; f < nf; ++f) {
        const int *eq = k.kent + 3 * size_t(f0 + f);
        const int q = eq[0], d = eq[1];
        const double kqq = k.kQ[q];
        if (bqp * kqq * dmb < k.cut)
          break;
        const double bnd = bqp * kqq * k.dsh[size_t(b) * k.nsh + d];
        if (bnd < k.cut || (k.cut_hi > 0.0 && bnd >= k.cut_hi))
          continue;
        const bool yfirst = eq[2];
        const int nfd = nbf_shell(k.lsh[d], k.pure), fd = k.first_bf[d];
        const int sy = yfirst ? nfd : 1, sds = yfirst ? 1 : nfy;
        const int pc0 = k.kpo[q], npc = k.kpo[q + 1] - pc0;
        // d's functions per tile of W and A, and the Reals of one bra
        // primitive's W and A in a tile
        const int lt = Kokkos::max(1, Kokkos::min(nfd, WBUD / (NHB * (nfx + nfy))));
        const int per = NHB * (nfx + nfy) * lt;
        // R blocks: all ket primitives of QA bra primitives (their W and A
        // made together), or (when one bra primitive's do not fit) CC ket
        // primitives of one
        const bool full = npc * NHR <= RBUD;
        const int QA =
            full ? Kokkos::max(1, Kokkos::min(npa, Kokkos::min(RBUD / (npc * NHR), WBUD / per)))
                 : 1;
        const int CC = full ? npc : RBUD / NHR;
        for (int a0 = 0; a0 < npa; a0 += QA) {
          const int nqa = Kokkos::min(QA, npa - a0);
          if (full) {
            for (int w = r; w < nqa * npc; w += nt)
              make_r(pa0 + a0 + w / npc, pc0 + w % npc, Rs + size_t(w) * NHR);
          }
          for (int l0 = 0; l0 < nfd; l0 += lt) {
            const int nl = Kokkos::min(lt, nfd - l0);
            const int nw = NHB * nfy * nl, na = NHB * nfx * nl, nwa = nw + na;
            for (int c0 = 0; c0 < npc; c0 += CC) {
              const int c1 = Kokkos::min(npc, c0 + CC);
              if (!full) {
                if (c0 > 0)
                  team.team_barrier();
                for (int w = r; w < c1 - c0; w += nt)
                  make_r(pa0 + a0, pc0 + c0 + w, Rs + size_t(w) * NHR);
              }
              team.team_barrier();
              // per bra primitive ja of the block, at Ws + ja nwa: W entries
              // (h, kk, l), then (on the first ket block) A's (h, i, l)
              const int span = c0 == 0 ? nwa : nw;
              for (int w = r; w < nqa * span; w += nt) {
                const int ja = w / span, m = w % span;
                Real *out = Ws + size_t(ja) * nwa;
                if (m < nw) {
                  const int h = m / (nfy * nl), kk = (m / nl) % nfy, l = l0 + m % nl;
                  const int tv = k.tuv[h], t = tv & 63, u = (tv >> 6) & 63, v = tv >> 12;
                  Real sum = Real(0);
                  for (int c = c0; c < c1; ++c) {
                    const int slot = full ? ja * npc + c : c - c0;
                    const Real *Rc = Rs + size_t(slot) * NHR;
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
                        sum +=
                            Rc[hermite_index(t + (wv & 63), u + ((wv >> 6) & 63), v + (wv >> 12))] *
                            Ec[hc];
                      }
                    }
                  }
                  if ((t + u + v) & 1)
                    sum = -sum;
                  out[m] = c0 == 0 ? sum : out[m] + sum;
                } else {
                  const int mm = m - nw;
                  const int h = mm / (nfx * nl), i = (mm / nl) % nfx, l = l0 + mm % nl;
                  const Real *Eb = bt() + size_t(pa0 + a0 + ja) * k.tsb;
                  Real a = Real(0);
                  for (int j = 0; j < nfb; ++j)
                    a += Eb[(i * sx + j * sbs) * NHB + h] * Real(k.D[(fb + j) + n * (fd + l)]);
                  out[m] = a;
                }
              }
            }
            team.team_barrier();
            // K[i][kk] += sum_ja sum_h sum_l A[ja][h][i][l] W[ja][h][kk][l]:
            // when the block has fewer entries than the team, its threads
            // split each entry's sum over (ja, h) into np parts, summed in
            // order by the entry's owner
            const int nik = nfx * nfy, np = nik < nt ? nt / nik : 1;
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
      }
    }
    const int fx = k.first_bf[x], fy = k.first_bf[y];
    for (int o = 0; o < NOWN; ++o) {
      const int c = r + o * nt;
      if (c >= nfx * nfy)
        break;
      const int i = c / nfy, kk = c % nfy;
      if (nseg > 1) {
        Kokkos::atomic_add(&k.K[(fx + i) + n * (fy + kk)], Kacc[o]);
        if (x != y)
          Kokkos::atomic_add(&k.K[(fy + kk) + n * (fx + i)], Kacc[o]);
      } else {
        k.K[(fx + i) + n * (fy + kk)] += Kacc[o];
        if (x != y)
          k.K[(fy + kk) + n * (fx + i)] += Kacc[o];
      }
    }
  }
};

} // namespace kint::detail

#pragma once
// Device exchange (method in eri_dev.h, EriKArgs): included only by the
// per-class instance TUs, through eri_k_dev_impl.h.
#include "core/hermite_coulomb.h"
#include "core/kernels_common.h"
#include "eri/eri_dev.h"

namespace kint::detail {

// Small classes (LP + LQ <= 2): a team per owner block, its threads
// splitting the pairs of pairs, each with its own W (the same sums as
// EriKDevKernel's), the team's sum in a fixed order at the end.
template <int LP, int LQ, typename Real> struct EriKThreadKernel {
  static constexpr bool F32 = std::is_same_v<Real, float>;
  static constexpr int PS = F32 ? 18 : 14;
  static constexpr int L = LP + LQ, NHB = nherm(LP), NHC = nherm(LQ), NHR = nherm(L);
  static constexpr int NFX = ncart(LP < 4 ? LP : 4), NFY = ncart(LQ < 4 ? LQ : 4);
  static constexpr int TEAM = device_build ? 64 : 1, CHUNK = 32;
  // W_t(k, l) per thread (nfd <= NFY bounds the ket side)
  static constexpr int NW = NHB * NFY * NFY;
  EriKArgs k;

  using Team = Kokkos::TeamPolicy<ExecSpace>::member_type;
  using Scratch = Kokkos::View<double *, typename ExecSpace::scratch_memory_space,
                               Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  static size_t scratch_bytes(const EriKArgs &) {
    return Scratch::shmem_size(size_t(TEAM) * CHUNK);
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
    const int ix = team.league_rank() / k.nshk, iy = team.league_rank() % k.nshk;
    const int x = k.bsh[ix], y = k.ksh[iy];
    if (x < y)
      return;
    const int nfx = nbf_shell(k.lsh[x], k.pure), nfy = nbf_shell(k.lsh[y], k.pure);
    const int e0 = k.boff[ix], ne = k.boff[ix + 1] - e0;
    const int f0 = k.koff[iy], nf = k.koff[iy + 1] - f0;
    const size_t n = size_t(k.nbf);
    double Kacc[NFX * NFY] = {};
    for (int c = team.team_rank(); c < ne * nf; c += team.team_size()) {
      const int *ep = k.bent + 3 * size_t(e0 + c / nf), *eq = k.kent + 3 * size_t(f0 + c % nf);
      const int p = ep[0], b = ep[1], q = eq[0], d = eq[1];
      const bool xfirst = ep[2], yfirst = eq[2];
      const int nfb = nbf_shell(k.lsh[b], k.pure), nfd = nbf_shell(k.lsh[d], k.pure);
      const int fb = k.first_bf[b], fd = k.first_bf[d];
      const double bnd = k.bQ[p] * k.kQ[q] * k.dsh[size_t(b) * k.nsh + d];
      if (bnd < k.cut || (k.cut_hi > 0.0 && bnd >= k.cut_hi))
        continue;
      // E^xb_t(i, j) at bt()[qa TSB + (i sx + j sb) NHB + t]
      const int sx = xfirst ? nfb : 1, sbs = xfirst ? 1 : nfx;
      const int sy = yfirst ? nfd : 1, sds = yfirst ? 1 : nfy;
      Real Kq[NFX * NFY] = {};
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
          if constexpr (F32)
            hermite_coulomb<L, Real>(k.boys_f32, pe * qe / (pe + qe), pq[0], pq[1], pq[2], R,
                                     k.omega2);
          else
            hermite_coulomb<L, Real>(k.boys, pe * qe / (pe + qe), pq[0], pq[1], pq[2], R, k.omega2);
          const Real pref =
              Real(2.0 * pi * pi * Kokkos::sqrt(pi)) * pa[4] * pc[4] / Kokkos::sqrt(pe + qe);
          for (int h = 0; h < NHB; ++h) {
            const int tv = k.tuv[h], t = tv & 63, u = (tv >> 6) & 63, v = tv >> 12;
            const Real ph = (t + u + v) & 1 ? -pref : pref;
            for (int hc = 0; hc < NHC; ++hc) {
              const int w = k.tuv[hc];
              const Real r =
                  ph * R[hermite_index(t + (w & 63), u + ((w >> 6) & 63), v + (w >> 12))];
              for (int kk = 0; kk < nfy; ++kk)
                for (int l = 0; l < nfd; ++l)
                  W[(h * NFY + kk) * NFY + l] += r * Ec[(kk * sy + l * sds) * NHC + hc];
            }
          }
        }
        for (int h = 0; h < NHB; ++h)
          for (int l = 0; l < nfd; ++l)
            for (int i = 0; i < nfx; ++i) {
              Real a = Real(0);
              for (int j = 0; j < nfb; ++j)
                a += Eb[(i * sx + j * sbs) * NHB + h] * Real(k.D[(fb + j) + n * (fd + l)]);
              for (int kk = 0; kk < nfy; ++kk)
                Kq[i * NFY + kk] += a * W[(h * NFY + kk) * NFY + l];
            }
      }
      for (int i = 0; i < nfx; ++i)
        for (int kk = 0; kk < nfy; ++kk)
          Kacc[i * NFY + kk] += double(Kq[i * NFY + kk]);
    }
    // the team's sum, in a fixed order, a chunk of the block at a time
    Scratch sm(team.team_scratch(0), size_t(TEAM) * CHUNK);
    const int fx = k.first_bf[x], fy = k.first_bf[y], r = team.team_rank();
    for (int c0 = 0; c0 < nfx * nfy; c0 += CHUNK) {
      const int c1 = Kokkos::min(nfx * nfy, c0 + CHUNK);
      for (int c = c0; c < c1; ++c)
        sm(r * CHUNK + (c - c0)) = Kacc[(c / nfy) * NFY + c % nfy];
      team.team_barrier();
      for (int c = c0 + r; c < c1; c += team.team_size()) {
        double s = 0.0;
        for (int m = 0; m < team.team_size(); ++m)
          s += sm(m * CHUNK + (c - c0));
        const int i = c / nfy, kk = c % nfy;
        k.K[(fx + i) + n * (fy + kk)] += s;
        if (x != y)
          k.K[(fy + kk) + n * (fx + i)] += s;
      }
      team.team_barrier();
    }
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
    if constexpr (F32) {
      for (int dd = 0; dd < 3; ++dd)
        pq[dd] += pc[14 + dd] - pa[14 + dd];
      hermite_coulomb<L, Real>(k.boys_f32, pe * qe / (pe + qe), pq[0], pq[1], pq[2], R, k.omega2);
    } else {
      hermite_coulomb<L, Real>(k.boys, pe * qe / (pe + qe), pq[0], pq[1], pq[2], R, k.omega2);
    }
    const Real pref =
        Real(2.0 * pi * pi * Kokkos::sqrt(pi)) * pa[4] * pc[4] / Kokkos::sqrt(pe + qe);
    for (int h = 0; h < NHR; ++h)
      R[h] *= pref;
  }

  KINT_FN void operator()(const Team &team) const {
    const int ix = team.league_rank() / k.nshk, iy = team.league_rank() % k.nshk;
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
    const size_t n = size_t(k.nbf);
    double Kacc[NOWN] = {};
    for (int e = 0; e < ne; ++e) {
      const int *ep = k.bent + 3 * size_t(e0 + e);
      const int p = ep[0], b = ep[1];
      const bool xfirst = ep[2];
      const int nfb = nbf_shell(k.lsh[b], k.pure), fb = k.first_bf[b];
      const int sx = xfirst ? nfb : 1, sbs = xfirst ? 1 : nfx;
      const int pa0 = k.bpo[p], npa = k.bpo[p + 1] - pa0;
      for (int f = 0; f < nf; ++f) {
        const int *eq = k.kent + 3 * size_t(f0 + f);
        const int q = eq[0], d = eq[1];
        const double bnd = k.bQ[p] * k.kQ[q] * k.dsh[size_t(b) * k.nsh + d];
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
            team.team_barrier();
            for (int w = r; w < nqa * npc; w += nt)
              make_r(pa0 + a0 + w / npc, pc0 + w % npc, Rs + size_t(w) * NHR);
          }
          for (int l0 = 0; l0 < nfd; l0 += lt) {
            const int nl = Kokkos::min(lt, nfd - l0);
            const int nw = NHB * nfy * nl, na = NHB * nfx * nl, nwa = nw + na;
            for (int c0 = 0; c0 < npc; c0 += CC) {
              const int c1 = Kokkos::min(npc, c0 + CC);
              if (!full) {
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
                      for (int hc = 0; hc < NHC; ++hc)
                        sum += Rc[ih[hc]] * Ec[hc];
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
      k.K[(fx + i) + n * (fy + kk)] += Kacc[o];
      if (x != y)
        k.K[(fy + kk) + n * (fx + i)] += Kacc[o];
    }
  }
};

} // namespace kint::detail

#pragma once
// (ab|cd) on the host by McMurchie-Davidson: one bra shell pair per task, its
// ket pairs W at a time in SIMD lanes (one ket subclass, so every lane has
// the same primitive count). Per bra primitive pair
//   W_tuv,cd = sum_kl pref sum_tau E^cd_tau (-1)^|tau| R_{tuv+tau}
// over the ket primitives, then (ab|cd) += sum_tuv E^ab_tuv W_tuv,cd.
#include "core/hermite_coulomb.h"
#include "core/kernels_hrr_simd.h"
#include "eri/eri_data.h"
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <kint/core/simd_special.h>
#include <memory>
#include <vector>

namespace kint::detail {

using simd::vd;

template <int LA, int LB, int LC, int LD> struct Eri4cKernel {
  static constexpr int W = simd::W;
  static constexpr int LAB = LA + LB, LCD = LC + LD, L = LAB + LCD;
  static constexpr int NCA = ncart(LA), NCB = ncart(LB), NCC = ncart(LC), NCD = ncart(LD);
  static constexpr int NAB = NCA * NCB, NKET = NCC * NCD, NHAB = nherm(LAB);
  // (e0| and |f0) functions: Cartesians of every l in LA..LAB and LC..LCD
  static constexpr int NE = nherm(LAB) - nherm(LA - 1), NF = nherm(LCD) - nherm(LC - 1);
  // scratch: Wk [NHAB][NF], acc [NE][NF], (e0|cd) and its shell functions,
  // (ab|cd) and its shell functions, two transfer levels, R packed and
  // dense
  static constexpr size_t NW = size_t(NHAB) * NF, NACC = size_t(NE) * NF;
  // (e0|cd) and its shell functions [NE][NKET], (ab|cd) [NAB][NKET]
  static constexpr size_t NH1 = size_t(NE) * NKET, NH2 = size_t(NAB) * NKET;
  static constexpr size_t NT =
      std::max(hrr_level_max(LA, LB), hrr_level_max(LC, LD)) * size_t(hrr_cols);
  static constexpr HermiteDense<L> dense{};
  static constexpr size_t NSCRATCH =
      NW + NACC + 2 * NH1 + 2 * NH2 + 2 * NT + nherm(L) + size_t(dense.N);
  static constexpr bool ON_STACK = NSCRATCH * sizeof(vd) <= 48 * 1024;
  static constexpr HermiteShift<LAB, LCD> shift{};
  // register block: accumulators per pass over the terms
  static constexpr int RB = 16;

  EriLaunch a;

  void operator()(const int i) const {
    if constexpr (ON_STACK) {
      vd buf[NSCRATCH];
      run(i, buf);
    } else {
      run(i, eri_arena(NSCRATCH));
    }
  }

  void run(const int i, vd *buf) const {
    const auto &bra = a.bra;
    const auto &ket = a.ket;
    // Precompute the bra Hermite expansion once per bra pair (reused across
    // every ket chunk).
    const double *bp0 = bra.prim + size_t(bra.prim_off[i]) * eri_fields;
    const int nbp = bra.prim_off[i + 1] - bra.prim_off[i];
    thread_local std::vector<std::array<HermiteE1D<LAB, 0, double>, 3>> Eab_vec;
    if (int(Eab_vec.size()) < nbp)
      Eab_vec.resize(nbp);
    for (int ip = 0; ip < nbp; ++ip) {
      const double *bp = bp0 + size_t(ip) * eri_fields;
      for (int d = 0; d < 3; ++d)
        Eab_vec[ip][d].compute(bp[11], bp[5 + d], 0.0);
    }
    const auto *Eab_all = Eab_vec.data();
    if (a.mode == EriMode::Schwarz) {
      // (ab|ab): the chunk holding position i, read off lane i - chunk start
      const int s = bra.sub_of[i];
      const auto &sub = ket.subs[s];
      const int k = i - sub.off, c = k / W;
      const vd *blk = block(i, ket.chunk + sub.chunk_off + size_t(c) * sub.np * eri_fields * W,
                            sub.np, Eab_all, buf);
      const int nfa = nbf_shell(LA, a.pure), nfb = nbf_shell(LB, a.pure);
      double q = 0.0;
      for (int x = 0; x < nfa; ++x)
        for (int y = 0; y < nfb; ++y) {
          const int ab = x * nfb + y;
          q = std::max(q, std::abs(blk[size_t(ab) * nfa * nfb + ab][k % W]));
        }
      a.Q[i] = std::sqrt(q);
      return;
    }
    const double qab = bra.Q[i];
    const double cut = a.threshold / qab;
    const int bsub = bra.sub_of[i];
    const bool dscreen = a.mode == EriMode::JK && a.dsh && a.thr_raw > 0.0;
    const int sa_i = dscreen ? bra.sa[i] : 0, sb_i = dscreen ? bra.sb[i] : 0;
    const double dab_sh = dscreen ? a.dsh[size_t(sa_i) * a.nshell + sb_i] : 0.0;
    for (int y = 0; y < ket.nsub; ++y) {
      if (a.same_class && y > bsub)
        break;
      const auto &sub = ket.subs[y];
      int n = sub.n;
      if (a.same_class && y == bsub)
        n = i - sub.off + 1;
      // kets with Q_cd >= cut form a prefix of the subclass
      int lo = 0, hi = n;
      const double *Q = ket.Q + sub.off;
      while (lo < hi) {
        const int m = (lo + hi) / 2;
        if (Q[m] >= cut)
          lo = m + 1;
        else
          hi = m;
      }
      n = lo;
      for (int c0 = 0; c0 < n; c0 += W) {
        const int nl = std::min(W, n - c0);
        if (dscreen) {
          // Exact shell-quartet density screening: skip the whole W-lane
          // chunk when every active lane's density-weighted Schwarz bound
          // falls below thr_raw.
          const int nsh = a.nshell;
          const double *dsh = a.dsh;
          bool any = false;
          for (int l = 0; l < nl; ++l) {
            const int pos = sub.off + c0 + l;
            const int sc = ket.sa[pos], sd = ket.sb[pos];
            double dm = 0.0;
            if (a.J)
              dm = std::max(dab_sh, dsh[size_t(sc) * nsh + sd]);
            if (a.K)
              dm = std::max({dm, dsh[size_t(sa_i) * nsh + sc], dsh[size_t(sa_i) * nsh + sd],
                             dsh[size_t(sb_i) * nsh + sc], dsh[size_t(sb_i) * nsh + sd]});
            if (qab * ket.Q[pos] * dm >= a.thr_raw) {
              any = true;
              break;
            }
          }
          if (!any)
            continue;
        }
        const vd *blk = block(
            i, ket.chunk + sub.chunk_off + size_t(c0 / W) * sub.np * eri_fields * W, sub.np,
            Eab_all, buf);
        {
          emit(i, sub.off + c0, nl, blk);
        }
      }
    }
  }

  // The shell-function block of bra position i with W ket pairs (chunk
  // data kc, np primitive pairs each), as [fa][fb][fc][fd] with the ket
  // functions fastest; returns where it is in buf.
  vd *block(const int i, const double *kc, const int np,
            const std::array<HermiteE1D<LAB, 0, double>, 3> *Eab_all, vd *buf) const {
    vd *Wk = buf, *acc = Wk + NW, *h1 = acc + NACC, *tmp = h1 + NH1, *h2 = tmp + NH1,
       *blk = h2 + NH2, *t0 = blk + NH2, *t1 = t0 + NT, *rbuf = t1 + NT, *Rd = rbuf + nherm(L);
    const double *bp0 = a.bra.prim + size_t(a.bra.prim_off[i]) * eri_fields;
    const int nbp = a.bra.prim_off[i + 1] - a.bra.prim_off[i];
    for (int ip = 0; ip < nbp; ++ip) {
      const double *bp = bp0 + size_t(ip) * eri_fields;
      const double p = bp[0], Kp = bp[4];
      const auto &Eab = Eab_all[ip];
      for (int kp = 0; kp < np; ++kp) {
        const bool wfirst = kp == 0;
        const double *f = kc + size_t(kp) * eri_fields * W;
        const vd q = load_lanes(f);
        const vd sr = simd::rsqrt(p + q);
        const vd r = sr * sr;
        const vd alpha = p * q * r;
        const vd pref = (two_pi_5_2 * Kp) * load_lanes(f + 4 * W) * sr;
        // past L = 7 R lives in the scratch: as a local aggregate its
        // scalar replacement costs the compiler minutes
        vd Rloc[L <= 7 ? nherm(L) : 1];
        vd *R = L <= 7 ? Rloc : rbuf;
        hermite_coulomb<L, vd>(a.boys, alpha, bp[1] - load_lanes(f + W),
                               bp[2] - load_lanes(f + 2 * W), bp[3] - load_lanes(f + 3 * W), R,
                               a.omega2);
        for (int h = 0; h < nherm(L); ++h)
          Rd[dense.d[h]] = R[h];
        HermiteE1D<LCD, 0, vd> E[3];
        const vd h2q = load_lanes(f + 11 * W);
        for (int d = 0; d < 3; ++d)
          E[d].compute(h2q, load_lanes(f + (5 + d) * W), vd(0.0));
        // (-1)^tau into the ket coefficients, pref into z
        for (int d = 0; d < 3; ++d)
          for (int x = 0; x <= LCD; ++x)
            for (int t = 0; t <= x; ++t) {
              vd &e = E[d].e[x][0][t];
              if (t & 1)
                e = -e;
              if (d == 2)
                e = e * pref;
            }
        // Wk[h][f], HB accumulators in registers across the f's terms
        for (int lf = LC; lf <= LCD; ++lf)
          for (int kf = 0; kf < ncart(lf); ++kf) {
            const auto c = cart_powers(lf, kf);
            const int k = nherm(lf - 1) - nherm(LC - 1) + kf;
            reg_blocks_ct<NHAB, RB>([&](auto h0c, auto bs) {
              constexpr int HB = decltype(bs)::value;
              const int h0 = int(h0c);
              vd rr[HB];
#pragma GCC unroll 20
              for (int j = 0; j < HB; ++j)
                rr[j] = wfirst ? vd(0.0) : Wk[size_t(h0 + j) * NF + k];
              constexpr int S = dense.S;
              for (int t = 0; t <= c.x; ++t)
                for (int u = 0; u <= c.y; ++u) {
                  const vd etu = E[0](c.x, 0, t) * E[1](c.y, 0, u);
                  const vd *Rtu = Rd + (t * S + u) * S;
                  for (int v = 0; v <= c.z; ++v) {
                    const vd e = etu * E[2](c.z, 0, v);
#pragma GCC unroll 20
                    for (int j = 0; j < HB; ++j)
                      rr[j] += e * Rtu[v + dense.d[h0 + j]];
                  }
                }
#pragma GCC unroll 20
              for (int j = 0; j < HB; ++j)
                Wk[size_t(h0 + j) * NF + k] = rr[j];
            });
          }
      }
      // acc[e][f] += sum_h E^e0_h Wk[h][f], a block of RB columns of Wk at a
      // time across every e
      reg_blocks<NF, RB>([&](const int k0, auto bs) {
        constexpr int KB = decltype(bs)::value;
        for (int le = LA; le <= LAB; ++le)
          for (int ke = 0; ke < ncart(le); ++ke) {
            const auto x = cart_powers(le, ke);
            vd *o = acc + size_t(nherm(le - 1) - nherm(LA - 1) + ke) * NF + k0;
            vd rr[KB];
#pragma GCC unroll 20
            for (int j = 0; j < KB; ++j)
              rr[j] = ip == 0 ? vd(0.0) : o[j];
            for (int t = 0; t <= x.x; ++t)
              for (int u = 0; u <= x.y; ++u) {
                const double etu = Eab[0](x.x, 0, t) * Eab[1](x.y, 0, u);
                for (int v = 0; v <= x.z; ++v) {
                  const double e = etu * Eab[2](x.z, 0, v);
                  const vd *w = Wk + size_t(hermite_index(t, u, v)) * NF + k0;
#pragma GCC unroll 20
                  for (int j = 0; j < KB; ++j)
                    rr[j] += e * w[j];
                }
              }
#pragma GCC unroll 20
            for (int j = 0; j < KB; ++j)
              o[j] = rr[j];
          }
      });
    }
    // ket transfer (e0|f0) -> (e0|cd), its shell functions, then the bra
    // transfer on those: the bra relation runs over the (fewer) spherical
    // columns
    const int nfc = nbf_shell(LC, a.pure), nfd = nbf_shell(LD, a.pure);
    const int nket = nfc * nfd;
    {
      // CD per lane, from the chunk's first primitive: (Q - D) - (Q - C)
      vd CD[3];
      for (int d = 0; d < 3; ++d)
        CD[d] = load_lanes(kc + (8 + d) * W) - load_lanes(kc + (5 + d) * W);
      hrr_ct<LC, LD, NE, 1, NF, 1, NKET, vd>(CD, acc, h1, t0, t1);
    }
    for (int e = 0; e < NE; ++e)
      transform_pair<LC, LD, vd>(a.pure, h1 + size_t(e) * NKET, [&](int x, int y, vd v) {
        tmp[size_t(e) * nket + x * nfd + y] = v;
      });
    {
      const double *A = &a.centers[3 * a.bra.sa[i]], *B = &a.centers[3 * a.bra.sb[i]];
      const double AB[3] = {A[0] - B[0], A[1] - B[1], A[2] - B[2]};
      constexpr int NSPH = (2 * LC + 1) * (2 * LD + 1);
      if (a.pure)
        hrr_ct<LA, LB, NSPH, NSPH, 1, NSPH, 1, double>(AB, tmp, h2, t0, t1);
      else
        hrr_ct<LA, LB, NKET, NKET, 1, NKET, 1, double>(AB, tmp, h2, t0, t1);
    }
    const int nfb = nbf_shell(LB, a.pure);
    for (int k = 0; k < nket; ++k) {
      vd col[NAB];
      for (int ab = 0; ab < NAB; ++ab)
        col[ab] = h2[size_t(ab) * nket + k];
      transform_pair<LA, LB, vd>(
          a.pure, col, [&](int x, int y, vd v) { blk[size_t(x * nfb + y) * nket + k] = v; });
    }
    return blk;
  }

  // Lanes 0..nl-1 of a block: ket positions pos0.. of the ket class.
  void emit(const int i, const int pos0, const int nl, const vd *blk) const {
    const int sa = a.bra.sa[i], sb = a.bra.sb[i];
    const int nfa = nbf_shell(LA, a.pure), nfb = nbf_shell(LB, a.pure);
    const int nfc = nbf_shell(LC, a.pure), nfd = nbf_shell(LD, a.pure);
    const int nket = nfc * nfd;
    const int n = a.nbf;
    const int fa = a.first_bf[sa], fb = a.first_bf[sb];
    if (a.mode == EriMode::Tensor) {
      for (int l = 0; l < nl; ++l) {
        const int sc = a.ket.sa[pos0 + l], sd = a.ket.sb[pos0 + l];
        const int fc = a.first_bf[sc], fd = a.first_bf[sd];
        for (int x = 0; x < nfa; ++x)
          for (int y = 0; y < nfb; ++y)
            for (int z = 0; z < nfc; ++z)
              for (int w = 0; w < nfd; ++w) {
                const double v = blk[size_t(x * nfb + y) * nket + z * nfd + w][l];
                const size_t I = fa + x, J = fb + y, K = fc + z, L_ = fd + w;
                auto put = [&](size_t p, size_t q, size_t r, size_t s) {
                  a.out[p + n * (q + n * (r + n * s))] = v;
                };
                put(I, J, K, L_), put(J, I, K, L_), put(I, J, L_, K), put(J, I, L_, K);
                put(K, L_, I, J), put(L_, K, I, J), put(K, L_, J, I), put(L_, K, J, I);
              }
      }
      return;
    }
    // JK, per density: unique quartets with degeneracy; the caller
    // symmetrises, J = (J + J^T) / 4 and K = (K + K^T) / 8. Every lane's D
    // blocks are gathered once, the six contributions accumulated lane-wise,
    // then scattered.
    const int tid = thread_id();
    const double dab = sa == sb ? 1.0 : 2.0;
    int fc[W], fd[W];
    vd deg(0.0);
    for (int l = 0; l < W; ++l) {
      const int pos = pos0 + std::min(l, nl - 1);
      const int sc = a.ket.sa[pos], sd = a.ket.sb[pos];
      fc[l] = a.first_bf[sc];
      fd[l] = a.first_bf[sd];
      if (l < nl)
        deg.set(l, dab * (sc == sd ? 1.0 : 2.0) * (a.same_class && pos == i ? 1.0 : 2.0));
    }
    for (int s = 0; s < a.nd; ++s) {
      const size_t nn = size_t(n) * n, off = (size_t(tid) * a.nd + s) * nn;
      double *J = a.J ? a.J + off : nullptr;
      double *K = a.K ? a.K + off : nullptr;
      const double *D = a.Ds[s];
      if (J && K) {
        vd Dcd[NCC][NCD], Dbd[NCB][NCD], Dbc[NCB][NCC], Dad[NCA][NCD], Dac[NCA][NCC];
        for (int z = 0; z < nfc; ++z)
          for (int w = 0; w < nfd; ++w)
            for (int l = 0; l < W; ++l)
              Dcd[z][w].set(l, D[(fc[l] + z) + size_t(n) * (fd[l] + w)]);
        for (int y = 0; y < nfb; ++y) {
          for (int w = 0; w < nfd; ++w)
            for (int l = 0; l < W; ++l)
              Dbd[y][w].set(l, D[(fb + y) + size_t(n) * (fd[l] + w)]);
          for (int z = 0; z < nfc; ++z)
            for (int l = 0; l < W; ++l)
              Dbc[y][z].set(l, D[(fb + y) + size_t(n) * (fc[l] + z)]);
        }
        for (int x = 0; x < nfa; ++x) {
          for (int w = 0; w < nfd; ++w)
            for (int l = 0; l < W; ++l)
              Dad[x][w].set(l, D[(fa + x) + size_t(n) * (fd[l] + w)]);
          for (int z = 0; z < nfc; ++z)
            for (int l = 0; l < W; ++l)
              Dac[x][z].set(l, D[(fa + x) + size_t(n) * (fc[l] + z)]);
        }
        vd jcd[NCC][NCD]{}, Kac[NCA][NCC]{}, Kbd[NCB][NCD]{}, Kad[NCA][NCD]{}, Kbc[NCB][NCC]{};
        for (int x = 0; x < nfa; ++x)
          for (int y = 0; y < nfb; ++y) {
            const vd *row = blk + size_t(x * nfb + y) * nket;
            const double dxy = D[(fa + x) + size_t(n) * (fb + y)];
            vd jxy(0.0);
            for (int z = 0; z < nfc; ++z) {
              vd kac(0.0), kbc(0.0);
              for (int w = 0; w < nfd; ++w) {
                const vd v = deg * row[z * nfd + w];
                jxy += Dcd[z][w] * v;
                jcd[z][w] += dxy * v;
                kac += Dbd[y][w] * v;
                Kbd[y][w] += Dac[x][z] * v;
                Kad[x][w] += Dbc[y][z] * v;
                kbc += Dad[x][w] * v;
              }
              Kac[x][z] += kac;
              Kbc[y][z] += kbc;
            }
            double sm = 0.0;
            for (int l = 0; l < W; ++l)
              sm += jxy[l];
            J[(fa + x) + size_t(n) * (fb + y)] += sm;
          }
        for (int l = 0; l < nl; ++l) {
          for (int w = 0; w < nfd; ++w)
            for (int z = 0; z < nfc; ++z)
              J[(fc[l] + z) + size_t(n) * (fd[l] + w)] += jcd[z][w][l];
          for (int z = 0; z < nfc; ++z) {
            for (int x = 0; x < nfa; ++x)
              K[(fa + x) + size_t(n) * (fc[l] + z)] += Kac[x][z][l];
            for (int y = 0; y < nfb; ++y)
              K[(fb + y) + size_t(n) * (fc[l] + z)] += Kbc[y][z][l];
          }
          for (int w = 0; w < nfd; ++w) {
            for (int y = 0; y < nfb; ++y)
              K[(fb + y) + size_t(n) * (fd[l] + w)] += Kbd[y][w][l];
            for (int x = 0; x < nfa; ++x)
              K[(fa + x) + size_t(n) * (fd[l] + w)] += Kad[x][w][l];
          }
        }
      } else if (J) {
        vd Dcd[NCC][NCD], jcd[NCC][NCD]{};
        for (int z = 0; z < nfc; ++z)
          for (int w = 0; w < nfd; ++w)
            for (int l = 0; l < W; ++l)
              Dcd[z][w].set(l, D[(fc[l] + z) + size_t(n) * (fd[l] + w)]);
        for (int x = 0; x < nfa; ++x)
          for (int y = 0; y < nfb; ++y) {
            const vd *row = blk + size_t(x * nfb + y) * nket;
            const double dxy = D[(fa + x) + size_t(n) * (fb + y)];
            vd jxy(0.0);
            for (int z = 0; z < nfc; ++z)
              for (int w = 0; w < nfd; ++w) {
                const vd v = deg * row[z * nfd + w];
                jxy += Dcd[z][w] * v;
                jcd[z][w] += dxy * v;
              }
            double sm = 0.0;
            for (int l = 0; l < W; ++l)
              sm += jxy[l];
            J[(fa + x) + size_t(n) * (fb + y)] += sm;
          }
        for (int l = 0; l < nl; ++l)
          for (int w = 0; w < nfd; ++w)
            for (int z = 0; z < nfc; ++z)
              J[(fc[l] + z) + size_t(n) * (fd[l] + w)] += jcd[z][w][l];
      } else if (K) {
        vd Dbd[NCB][NCD], Dbc[NCB][NCC], Dad[NCA][NCD], Dac[NCA][NCC];
        for (int y = 0; y < nfb; ++y) {
          for (int w = 0; w < nfd; ++w)
            for (int l = 0; l < W; ++l)
              Dbd[y][w].set(l, D[(fb + y) + size_t(n) * (fd[l] + w)]);
          for (int z = 0; z < nfc; ++z)
            for (int l = 0; l < W; ++l)
              Dbc[y][z].set(l, D[(fb + y) + size_t(n) * (fc[l] + z)]);
        }
        for (int x = 0; x < nfa; ++x) {
          for (int w = 0; w < nfd; ++w)
            for (int l = 0; l < W; ++l)
              Dad[x][w].set(l, D[(fa + x) + size_t(n) * (fd[l] + w)]);
          for (int z = 0; z < nfc; ++z)
            for (int l = 0; l < W; ++l)
              Dac[x][z].set(l, D[(fa + x) + size_t(n) * (fc[l] + z)]);
        }
        vd Kac[NCA][NCC]{}, Kbd[NCB][NCD]{}, Kad[NCA][NCD]{}, Kbc[NCB][NCC]{};
        for (int x = 0; x < nfa; ++x)
          for (int y = 0; y < nfb; ++y) {
            const vd *row = blk + size_t(x * nfb + y) * nket;
            for (int z = 0; z < nfc; ++z) {
              vd kac(0.0), kbc(0.0);
              for (int w = 0; w < nfd; ++w) {
                const vd v = deg * row[z * nfd + w];
                kac += Dbd[y][w] * v;
                Kbd[y][w] += Dac[x][z] * v;
                Kad[x][w] += Dbc[y][z] * v;
                kbc += Dad[x][w] * v;
              }
              Kac[x][z] += kac;
              Kbc[y][z] += kbc;
            }
          }
        for (int l = 0; l < nl; ++l) {
          for (int z = 0; z < nfc; ++z) {
            for (int x = 0; x < nfa; ++x)
              K[(fa + x) + size_t(n) * (fc[l] + z)] += Kac[x][z][l];
            for (int y = 0; y < nfb; ++y)
              K[(fb + y) + size_t(n) * (fc[l] + z)] += Kbc[y][z][l];
          }
          for (int w = 0; w < nfd; ++w) {
            for (int y = 0; y < nfb; ++y)
              K[(fb + y) + size_t(n) * (fd[l] + w)] += Kbd[y][w][l];
            for (int x = 0; x < nfa; ++x)
              K[(fa + x) + size_t(n) * (fd[l] + w)] += Kad[x][w][l];
          }
        }
      }
    }
  }

  static int thread_id() { return Kokkos::DefaultHostExecutionSpace::impl_hardware_thread_id(); }
};

} // namespace kint::detail

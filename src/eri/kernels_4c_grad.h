#pragma once
// Gradient of E = jf/2 sum (ab|cd) DJ_ab DJ_cd - kf/2 sum_s sum (ab|cd)
// DK_ac DK_bd over the shell centres, on the host: tasks and lanes as the
// energy kernel (kernels_4c.h). Per centre
//   d/dA_x (ab|cd) = 2 alpha (a + 1_x, b|cd) - a_x (a - 1_x, b|cd)
// and likewise for B and C, the weighted primitive sums accumulated as
// (e0|f0) alongside the plain ones; D by translational invariance.
// The quartet's two-particle density Gamma (Cartesian) is taken back
// through the ket transfer relation once (for the A and B classes, which
// share the ket) and through the bra one once (for the C classes), so each
// shifted class needs only its own side's transfer before the contraction.
#include "core/hermite_coulomb.h"
#include "eri/kernels_4c.h"

namespace kint::detail {

template <int LA, int LB, int LC, int LD> struct Eri4cGradKernel {
  static constexpr int W = simd::W;
  static constexpr int LAB = LA + LB, LCD = LC + LD, L = LAB + LCD + 1;
  static constexpr int NCA = ncart(LA), NCB = ncart(LB), NCC = ncart(LC), NCD = ncart(LD);
  static constexpr int NAB = NCA * NCB, NKET = NCC * NCD;
  static constexpr int LA0 = LA > 0 ? LA - 1 : 0, LC0 = LC > 0 ? LC - 1 : 0;
  // Cartesians over l = lo..hi
  static constexpr int span(int lo, int hi) { return hi < lo ? 0 : nherm(hi) - nherm(lo - 1); }
  // rows (e0|: plain over LA0..LAB, 2 alpha over LA+1..LAB+1, 2 beta over
  // LA..LAB+1, and LA..LAB for the C terms
  static constexpr int NE0 = span(LA0, LAB), NEA = span(LA + 1, LAB + 1), NEB = span(LA, LAB + 1),
                       NEP = span(LA, LAB);
  // columns |f0): plain over LC0..LCD, 2 gamma over LC+1..LCD+1
  static constexpr int NF0 = span(LC0, LCD), NFG = span(LC + 1, LCD + 1), NFP = span(LC, LCD);
  // bra Hermite rows: to LAB + 1 against the plain ket, to LAB against the
  // 2 gamma one
  static constexpr int NH = nherm(LAB + 1), NHG = nherm(LAB);
  static constexpr int RB = 16;
  static constexpr HermiteDense<L> dense{};
  // the shifted classes' Cartesian sizes
  static constexpr int NA1 = ncart(LA + 1) * NCB, NB1 = NCA * ncart(LB + 1),
                       NC1 = ncart(LC + 1) * NCD;
  static constexpr int
      NAM = LA > 0 ? ncart(LA - 1) * NCB : 0,
      NBM = LB > 0 ? NCA *ncart(LB - 1) : 0, NCM = LC > 0 ? ncart(LC - 1) * NCD : 0;
  static constexpr size_t NX =
      std::max({size_t(NA1) * NFP, size_t(NB1) * NFP, size_t(NEP) * NC1, size_t(1)});
  static constexpr size_t NT = std::max(
      {hrr_level_max(LA + 1, LB), hrr_level_max(LA, LB + 1), hrr_level_max(LC + 1, LD), size_t(1)});
  // gathered density blocks: DJ_cd, and per DK ac, bd, ad, bc
  static constexpr size_t ND = NKET + 2 * size_t(NCA * NCC + NCB * NCD + NCA * NCD + NCB * NCC);
  static constexpr size_t NEK =
      (sizeof(HermiteE1D<LCD + 1, 0, vd>) * 3 + sizeof(vd) - 1) / sizeof(vd);

  // Wk0, Wkg, acc0, accA, accB, accG, Gamma (shell functions, half and fully
  // Cartesian), Gamma through the ket and the bra relations, a shifted
  // class, two transfer levels, R packed and dense, the ket E, the density
  // blocks
  static constexpr size_t scratch_size() {
    return size_t(NH) * NF0 + size_t(NHG) * NFG + size_t(NE0) * NF0 + size_t(NEA) * NFP +
           size_t(NEB) * NFP + size_t(NEP) * NFG + 3 * size_t(NAB) * NKET + size_t(NAB) * NFP +
           size_t(NEP) * NKET + NX + 2 * NT + nherm(L) + size_t(dense.N) + NEK + ND;
  }

  EriLaunch a;

  void operator()(const int i) const { run(i, eri_arena(scratch_size())); }

  void run(const int i, vd *buf) const {
    const auto &bra = a.bra;
    const auto &ket = a.ket;
    const double cut = a.threshold / bra.Q[i];
    const int bsub = bra.sub_of[i];
    double *grad = a.grad + size_t(thread_id()) * a.nshell * 3;
    for (int y = 0; y < ket.nsub; ++y) {
      if (a.same_class && y > bsub)
        break;
      const auto &sub = ket.subs[y];
      int n = sub.n;
      if (a.same_class && y == bsub)
        n = i - sub.off + 1;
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
      for (int c0 = 0; c0 < n; c0 += W)
        quartets(i, sub.off + c0, std::min(W, n - c0),
                 ket.chunk + sub.chunk_off + size_t(c0 / W) * sub.np * eri_fields * W, sub.np, buf,
                 grad);
    }
  }

  // Wk[h][k] (+)= sum_tuv E^f0_tuv (-1)^|tuv| pref w R[h + tuv] for the
  // Cartesians f of l = FLO..FHI (k from 0), h < NHR
  template <int NHR, int LDW, int FLO, int FHI>
  static void ket_step(vd *Wk, const vd *Rd, const HermiteE1D<LCD + 1, 0, vd> *E, vd w,
                       bool first) {
    constexpr int S = dense.S;
    for (int lf = FLO; lf <= FHI; ++lf)
      for (int kf = 0; kf < ncart(lf); ++kf) {
        const auto c = cart_powers(lf, kf);
        const int k = nherm(lf - 1) - nherm(FLO - 1) + kf;
        reg_blocks_ct<NHR, RB>([&](auto h0c, auto bs) {
          constexpr int HB = decltype(bs)::value;
          const int h0 = int(h0c);
          vd rr[HB];
#pragma GCC unroll 20
          for (int j = 0; j < HB; ++j)
            rr[j] = first ? vd(0.0) : Wk[size_t(h0 + j) * LDW + k];
          for (int t = 0; t <= c.x; ++t)
            for (int u = 0; u <= c.y; ++u) {
              const vd etu = E[0](c.x, 0, t) * E[1](c.y, 0, u) * w;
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
            Wk[size_t(h0 + j) * LDW + k] = rr[j];
        });
      }
  }

  // acc[e][k] (+)= w sum_h E^e0_h Wk[h][COL0 + k] for the Cartesians e of
  // l = ELO..EHI, k < NCOL
  template <int ELO, int EHI, int NCOL, int LDW, int COL0>
  static void bra_step(vd *acc, const vd *Wk, const HermiteE1D<LAB + 1, 0, double> *E, double w,
                       bool first) {
    reg_blocks<NCOL, RB>([&](const int k0, auto bs) {
      constexpr int KB = decltype(bs)::value;
      for (int le = ELO; le <= EHI; ++le)
        for (int ke = 0; ke < ncart(le); ++ke) {
          const auto x = cart_powers(le, ke);
          vd *o = acc + size_t(nherm(le - 1) - nherm(ELO - 1) + ke) * NCOL + k0;
          vd rr[KB];
#pragma GCC unroll 20
          for (int j = 0; j < KB; ++j)
            rr[j] = first ? vd(0.0) : o[j];
          for (int t = 0; t <= x.x; ++t)
            for (int u = 0; u <= x.y; ++u) {
              const double etu = E[0](x.x, 0, t) * E[1](x.y, 0, u) * w;
              for (int v = 0; v <= x.z; ++v) {
                const double e = etu * E[2](x.z, 0, v);
                const vd *wr = Wk + size_t(hermite_index(t, u, v)) * LDW + COL0 + k0;
#pragma GCC unroll 20
                for (int j = 0; j < KB; ++j)
                  rr[j] += e * wr[j];
              }
            }
#pragma GCC unroll 20
          for (int j = 0; j < KB; ++j)
            o[j] = rr[j];
        }
    });
  }

  static vd dot(const vd *x, const vd *y, int n) {
    vd s(0.0);
    for (int k = 0; k < n; ++k)
      s += x[k] * y[k];
    return s;
  }

  void quartets(const int i, const int pos0, const int nl, const double *kc, const int np, vd *buf,
                double *grad) const {
    vd *Wk0 = buf, *Wkg = Wk0 + size_t(NH) * NF0, *acc0 = Wkg + size_t(NHG) * NFG,
       *accA = acc0 + size_t(NE0) * NF0, *accB = accA + size_t(NEA) * NFP,
       *accG = accB + size_t(NEB) * NFP, *Gs = accG + size_t(NEP) * NFG,
       *Gk = Gs + size_t(NAB) * NKET, *Gc = Gk + size_t(NAB) * NKET, *Gt = Gc + size_t(NAB) * NKET,
       *Gh = Gt + size_t(NAB) * NFP, *X = Gh + size_t(NEP) * NKET, *t0 = X + NX, *t1 = t0 + NT,
       *R = t1 + NT, *Rd = R + nherm(L), *Ebuf = Rd + dense.N, *Dblk = Ebuf + NEK;
    auto *E = reinterpret_cast<HermiteE1D<LCD + 1, 0, vd> *>(Ebuf);
    const double *bp0 = a.bra.prim + size_t(a.bra.prim_off[i]) * eri_fields;
    const int nbp = a.bra.prim_off[i + 1] - a.bra.prim_off[i];
    for (int ip = 0; ip < nbp; ++ip) {
      const double *bp = bp0 + size_t(ip) * eri_fields;
      const double p = bp[0], Kp = bp[4];
      HermiteE1D<LAB + 1, 0, double> Eab[3];
      for (int d = 0; d < 3; ++d)
        Eab[d].compute(bp[11], bp[5 + d], 0.0);
      for (int kp = 0; kp < np; ++kp) {
        const double *f = kc + size_t(kp) * eri_fields * W;
        const vd q = load_lanes(f);
        const vd r = 1.0 / (p + q);
        const vd alpha = p * q * r;
        const vd pref =
            (2.0 * pi * pi * std::sqrt(pi) * Kp) * load_lanes(f + 4 * W) * simd::sqrt(r);
        hermite_coulomb<L, vd>(a.boys, alpha, bp[1] - load_lanes(f + W),
                               bp[2] - load_lanes(f + 2 * W), bp[3] - load_lanes(f + 3 * W), R,
                               a.omega2);
        for (int h = 0; h < nherm(L); ++h)
          Rd[dense.d[h]] = R[h];
        const vd h2q = load_lanes(f + 11 * W);
        for (int d = 0; d < 3; ++d)
          E[d].compute(h2q, load_lanes(f + (5 + d) * W), vd(0.0));
        for (int d = 0; d < 3; ++d)
          for (int x = 0; x <= LCD + 1; ++x)
            for (int t = 0; t <= x; ++t) {
              vd &e = E[d].e[x][0][t];
              if (t & 1)
                e = -e;
              if (d == 2)
                e = e * pref;
            }
        ket_step<NH, NF0, LC0, LCD>(Wk0, Rd, E, vd(1.0), kp == 0);
        ket_step<NHG, NFG, LC + 1, LCD + 1>(Wkg, Rd, E, 2.0 * load_lanes(f + 12 * W), kp == 0);
      }
      const bool first = ip == 0;
      bra_step<LA0, LAB, NF0, NF0, 0>(acc0, Wk0, Eab, 1.0, first);
      bra_step<LA + 1, LAB + 1, NFP, NF0, NF0 - NFP>(accA, Wk0, Eab, 2.0 * bp[12], first);
      bra_step<LA, LAB + 1, NFP, NF0, NF0 - NFP>(accB, Wk0, Eab, 2.0 * bp[13], first);
      bra_step<LA, LAB, NFG, NFG, 0>(accG, Wkg, Eab, 1.0, first);
    }

    gamma(i, pos0, nl, Gs, Gk, Gc, Dblk);

    const double *A = &a.centers[3 * a.bra.sa[i]], *B = &a.centers[3 * a.bra.sb[i]];
    const double AB[3] = {A[0] - B[0], A[1] - B[1], A[2] - B[2]};
    vd CD[3];
    for (int d = 0; d < 3; ++d)
      CD[d] = load_lanes(kc + (8 + d) * W) - load_lanes(kc + (5 + d) * W);
    // Gamma back through the ket relation [ab][f], and the bra one [e][cd]
    hrr_adj_ct<LC, LD, NAB, 1, NKET, 1, NFP, vd>(CD, Gc, Gt, t0, t1);
    hrr_adj_ct<LA, LB, NKET, NKET, 1, NKET, 1, double>(AB, Gc, Gh, t0, t1);

    static constexpr CartShift<LA> sa{};
    static constexpr CartShift<LB> sb{};
    static constexpr CartShift<LC> sc{};
    vd gA[3], gB[3], gC[3];
    for (int d = 0; d < 3; ++d)
      gA[d] = gB[d] = gC[d] = vd(0.0);
    // A: 2 alpha (a + 1_x, b| - a_x (a - 1_x, b|
    hrr_ct<LA + 1, LB, NFP, NFP, 1, NFP, 1, double>(AB, accA, X, t0, t1);
    for (int ia = 0; ia < NCA; ++ia)
      for (int ib = 0; ib < NCB; ++ib)
        for (int d = 0; d < 3; ++d)
          gA[d] +=
              dot(X + size_t(sa.up[ia][d] * NCB + ib) * NFP, Gt + size_t(ia * NCB + ib) * NFP, NFP);
    if constexpr (LA > 0) {
      hrr_ct<LA - 1, LB, NFP, NF0, 1, NFP, 1, double>(AB, acc0 + (NF0 - NFP), X, t0, t1);
      for (int ia = 0; ia < NCA; ++ia)
        for (int d = 0; d < 3; ++d) {
          if (sa.dn[ia][d] < 0)
            continue;
          const double f = sa.pw[ia][d];
          for (int ib = 0; ib < NCB; ++ib)
            gA[d] -= f * dot(X + size_t(sa.dn[ia][d] * NCB + ib) * NFP,
                             Gt + size_t(ia * NCB + ib) * NFP, NFP);
        }
    }
    // B
    constexpr int NCB1 = ncart(LB + 1);
    hrr_ct<LA, LB + 1, NFP, NFP, 1, NFP, 1, double>(AB, accB, X, t0, t1);
    for (int ia = 0; ia < NCA; ++ia)
      for (int ib = 0; ib < NCB; ++ib)
        for (int d = 0; d < 3; ++d)
          gB[d] += dot(X + size_t(ia * NCB1 + sb.up[ib][d]) * NFP, Gt + size_t(ia * NCB + ib) * NFP,
                       NFP);
    if constexpr (LB > 0) {
      constexpr int NCBM = ncart(LB - 1);
      hrr_ct<LA, LB - 1, NFP, NF0, 1, NFP, 1, double>(
          AB, acc0 + size_t(span(LA0, LA - 1)) * NF0 + (NF0 - NFP), X, t0, t1);
      for (int ib = 0; ib < NCB; ++ib)
        for (int d = 0; d < 3; ++d) {
          if (sb.dn[ib][d] < 0)
            continue;
          const double f = sb.pw[ib][d];
          for (int ia = 0; ia < NCA; ++ia)
            gB[d] -= f * dot(X + size_t(ia * NCBM + sb.dn[ib][d]) * NFP,
                             Gt + size_t(ia * NCB + ib) * NFP, NFP);
        }
    }
    // C: the 2 gamma weight is already in accG
    hrr_ct<LC + 1, LD, NEP, 1, NFG, 1, NC1, vd>(CD, accG, X, t0, t1);
    for (int e = 0; e < NEP; ++e)
      for (int ic = 0; ic < NCC; ++ic)
        for (int d = 0; d < 3; ++d)
          gC[d] +=
              dot(X + size_t(e) * NC1 + sc.up[ic][d] * NCD, Gh + size_t(e) * NKET + ic * NCD, NCD);
    if constexpr (LC > 0) {
      hrr_ct<LC - 1, LD, NEP, 1, NF0, 1, NCM, vd>(CD, acc0 + size_t(span(LA0, LA - 1)) * NF0, X, t0,
                                                  t1);
      for (int ic = 0; ic < NCC; ++ic)
        for (int d = 0; d < 3; ++d) {
          if (sc.dn[ic][d] < 0)
            continue;
          const double f = sc.pw[ic][d];
          for (int e = 0; e < NEP; ++e)
            gC[d] -= f * dot(X + size_t(e) * NCM + sc.dn[ic][d] * NCD,
                             Gh + size_t(e) * NKET + ic * NCD, NCD);
        }
    }

    // shells: bra lanes summed, the ket's D by translational invariance
    for (int d = 0; d < 3; ++d) {
      double sa_ = 0.0, sb_ = 0.0;
      for (int l = 0; l < nl; ++l) {
        sa_ += gA[d][l];
        sb_ += gB[d][l];
        const int pos = pos0 + l;
        grad[a.ket.sa[pos] * 3 + d] += gC[d][l];
        grad[a.ket.sb[pos] * 3 + d] -= gA[d][l] + gB[d][l] + gC[d][l];
      }
      grad[a.bra.sa[i] * 3 + d] += sa_;
      grad[a.bra.sb[i] * 3 + d] += sb_;
    }
  }

  // Gamma_abcd = deg [jf/2 DJ_ab DJ_cd - kf/4 sum_s (DK_ac DK_bd + DK_ad
  // DK_bc)] for each lane's quartet, in Cartesians Gc [NAB][NKET] by way of
  // the shell-function Gs and the ket-Cartesian Gk; lanes past nl are zero.
  void gamma(const int i, const int pos0, const int nl, vd *Gs, vd *Gk, vd *Gc, vd *Dblk) const {
    const int n = a.nbf;
    const int sa = a.bra.sa[i], sb = a.bra.sb[i];
    const int fa = a.first_bf[sa], fb = a.first_bf[sb];
    const int nfa = nbf_shell(LA, a.pure), nfb = nbf_shell(LB, a.pure);
    const int nfc = nbf_shell(LC, a.pure), nfd = nbf_shell(LD, a.pure);
    int fc[W], fd[W];
    vd deg(0.0);
    for (int l = 0; l < W; ++l) {
      const int pos = pos0 + std::min(l, nl - 1);
      const int sc = a.ket.sa[pos], sd = a.ket.sb[pos];
      fc[l] = a.first_bf[sc];
      fd[l] = a.first_bf[sd];
      if (l < nl)
        deg.set(l, (sa == sb ? 1.0 : 2.0) * (sc == sd ? 1.0 : 2.0) *
                       (a.same_class && pos == i ? 1.0 : 2.0));
    }
    // M[(r0 + x) + n (c_l + y)] per lane, x < nr, y < nc, as [x][y]
    auto gather_ket = [&](const double *M, int r0, const int *cl, int nr, int nc, vd *out) {
      for (int x = 0; x < nr; ++x)
        for (int y = 0; y < nc; ++y)
          for (int l = 0; l < W; ++l)
            out[x * nc + y].set(l, M[size_t(r0 + x) + size_t(n) * (cl[l] + y)]);
    };
    vd *Jcd = Dblk, *Kac = Jcd + NKET;
    const int nket = nfc * nfd;
    for (int k = 0; k < nfa * nfb * nket; ++k)
      Gs[k] = vd(0.0);
    if (a.jf != 0.0) {
      for (int z = 0; z < nfc; ++z)
        for (int w = 0; w < nfd; ++w)
          for (int l = 0; l < W; ++l)
            Jcd[z * nfd + w].set(l, a.D[size_t(fc[l] + z) + size_t(n) * (fd[l] + w)]);
      for (int x = 0; x < nfa; ++x)
        for (int y = 0; y < nfb; ++y) {
          const double dab = 0.5 * a.jf * a.D[(fa + x) + size_t(n) * (fb + y)];
          vd *g = Gs + size_t(x * nfb + y) * nket;
          for (int k = 0; k < nket; ++k)
            g[k] += dab * Jcd[k];
        }
    }
    for (int s = 0; s < a.ndk; ++s) {
      const double *K = a.DK[s];
      vd *Kbd = Kac + NCA * NCC, *Kad = Kbd + NCB * NCD, *Kbc = Kad + NCA * NCD;
      gather_ket(K, fa, fc, nfa, nfc, Kac);
      gather_ket(K, fb, fd, nfb, nfd, Kbd);
      gather_ket(K, fa, fd, nfa, nfd, Kad);
      gather_ket(K, fb, fc, nfb, nfc, Kbc);
      const double kq = -0.25 * a.kf;
      for (int x = 0; x < nfa; ++x)
        for (int y = 0; y < nfb; ++y) {
          vd *g = Gs + size_t(x * nfb + y) * nket;
          for (int z = 0; z < nfc; ++z) {
            const vd ac = kq * Kac[x * nfc + z], bc = kq * Kbc[y * nfc + z];
            for (int w = 0; w < nfd; ++w)
              g[z * nfd + w] += ac * Kbd[y * nfd + w] + bc * Kad[x * nfd + w];
          }
        }
    }
    for (int k = 0; k < nfa * nfb * nket; ++k)
      Gs[k] *= deg;
    for (int ab = 0; ab < nfa * nfb; ++ab) {
      vd tw[NCC * NCD];
      for (int z = 0; z < nfc; ++z)
        from_shell_functions<LD>(
            a.pure, [&](int w) { return Gs[size_t(ab) * nket + z * nfd + w]; },
            [&](int cw, vd v) { tw[z * NCD + cw] = v; });
      for (int cw = 0; cw < NCD; ++cw)
        from_shell_functions<LC>(
            a.pure, [&](int z) { return tw[z * NCD + cw]; },
            [&](int cz, vd v) { Gk[size_t(ab) * NKET + cz * NCD + cw] = v; });
    }
    for (int k = 0; k < NKET; ++k) {
      vd ty[NCA * NCB];
      for (int x = 0; x < nfa; ++x)
        from_shell_functions<LB>(
            a.pure, [&](int y) { return Gk[size_t(x * nfb + y) * NKET + k]; },
            [&](int cy, vd v) { ty[x * NCB + cy] = v; });
      for (int cy = 0; cy < NCB; ++cy)
        from_shell_functions<LA>(
            a.pure, [&](int x) { return ty[x * NCB + cy]; },
            [&](int cx, vd v) { Gc[size_t(cx * NCB + cy) * NKET + k] = v; });
    }
  }

  static int thread_id() { return Kokkos::DefaultHostExecutionSpace::impl_hardware_thread_id(); }
};

} // namespace kint::detail

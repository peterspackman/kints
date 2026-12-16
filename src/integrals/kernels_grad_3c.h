#pragma once
// Host sum_abP G_abP d(ab|P)/dR over the shell centres R: one AO shell pair
// per task, W aux shells of class LC in SIMD lanes. Per primitive pair
//   d/dA_x (ab| = 2 alpha (a + 1_x, b| - a_x (a - 1_x, b|
// (and likewise for B), both from the Hermite expansion of (a b| one order
// up, contracted with G in Hermite space; the aux centre follows by
// translational invariance.
#include "core/hermite_coulomb.h"
#include "integrals/integral_plan.h"
#include "integrals/kernels_coulomb_simd.h"
#include <Kokkos_Core.hpp>
#include <kint/core/simd_special.h>

namespace kint::detail {

using simd::vd;

// TWO_C: (P|Q) as (P s0|Q), s0 a unit s function of exponent 0 on P's centre
// (LB = 0, pairs (P, P)); G is then [naux][naux].
template <int LA, int LB, int LC, bool TWO_C = false> struct Coulomb3cGradKernel {
  static_assert(!TWO_C || LB == 0);
  static constexpr int W = simd::W;
  static constexpr int NCA = ncart(LA), NCB = ncart(LB), NKC = ncart(LC), NKS = 2 * LC + 1;
  static constexpr int NAB = NCA * NCB;
  static constexpr int LAB = LA + LB, L = LAB + 1 + LC, NH = nherm(LAB + 1);
  static constexpr int LA0 = LA > 0 ? LA - 1 : 0;
  static constexpr int span(int lo, int hi) { return hi < lo ? 0 : nherm(hi) - nherm(lo - 1); }
  // (e0| rows: plain over LA0..LAB, 2 alpha over LA+1..LAB+1, 2 beta over
  // LA..LAB+1
  static constexpr int NE0 = span(LA0, LAB), NEA = span(LA + 1, LAB + 1), NEB = span(LA, LAB + 1);
  static constexpr HermiteDense<L> dense{};
  static constexpr size_t NT =
      std::max({hrr_level_max(LA + 1, LB), hrr_level_max(LA, LB + 1), size_t(1)});
  static constexpr size_t NX = size_t(std::max(ncart(LA + 1) * NCB, NCA *ncart(LB + 1))) * NKC;
  // Wc, Ws [NH][NKC], acc0, accA, accB, a shifted class, two transfer
  // levels, R packed and dense, G [NAB][NKC]; then the aux primitives
  static constexpr size_t NSCRATCH = 2 * size_t(NH) * NKC + size_t(NE0 + NEA + NEB) * NKC + NX +
                                     2 * NT + nherm(L) + size_t(dense.N) + size_t(NAB) * NKC;

  Basis::Device bs, aux;
  Kokkos::View<const int *[2], MemSpace> pairs;
  Kokkos::View<const int **, Kokkos::LayoutRight, MemSpace> chunks; // [nchunk][W], -1 pads
  const double *boys_table;
  bool pure, aux_pure;
  Grad3cLaunch g;

  static vd dot(const vd *x, const vd *y, int n) {
    vd s(0.0);
    for (int k = 0; k < n; ++k)
      s += x[k] * y[k];
    return s;
  }

  void operator()(int64_t task) const {
    if (aux_pure)
      body<NKS, true>(task);
    else
      body<NKC, false>(task);
  }

  // NK aux columns: the shell functions of a pure aux shell, else its
  // Cartesians
  template <int NK, bool AUX_PURE> void body(int64_t task) const {
    const int nchunk = int(chunks.extent(0));
    const int ip = int(task / nchunk), ch = int(task % nchunk);
    const int sa = pairs(ip, 0), sb = pairs(ip, 1);
    const double A[3] = {bs.center(sa, 0), bs.center(sa, 1), bs.center(sa, 2)};
    const double B[3] = {bs.center(sb, 0), bs.center(sb, 1), bs.center(sb, 2)};
    const double AB[3] = {A[0] - B[0], A[1] - B[1], A[2] - B[2]};
    const double AB2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
    int sc[W], nlane = 0;
    vd C[3];
    const int maxprim = aux_lanes<LC>(aux, chunks, ch, AUX_PURE, sc, nlane, C, nullptr, nullptr);
    vd *Wc = eri_arena(NSCRATCH + 2 * size_t(maxprim)), *Ws = Wc + size_t(NH) * NKC,
       *acc0 = Ws + size_t(NH) * NKC, *accA = acc0 + size_t(NE0) * NK,
       *accB = accA + size_t(NEA) * NK, *X = accB + size_t(NEB) * NK, *t0 = X + NX, *t1 = t0 + NT,
       *R = t1 + NT, *Rd = R + nherm(L), *Gc = Rd + dense.N, *gk = Gc + size_t(NAB) * NKC,
       *ck = gk + maxprim;
    aux_lanes<LC>(aux, chunks, ch, AUX_PURE, sc, nlane, C, gk, ck);
    // the unit s function of TWO_C is not r^0 Y_00
    const int nfa = nbf_shell(LA, pure), nfb = nbf_shell(LB, pure && !TWO_C);
    const int fa = bs.first_bf(sa), fb = bs.first_bf(sb);

    // G per lane, Cartesian on the bra: Gc[ab][f]; both orders of the pair
    for (int f = 0; f < NK; ++f) {
      vd gs[NAB];
      for (int x = 0; x < nfa; ++x)
        for (int y = 0; y < nfb; ++y) {
          vd v(0.0);
          for (int l = 0; l < nlane; ++l) {
            const size_t fc = size_t(aux.first_bf(sc[l]) + f);
            double s;
            if constexpr (TWO_C) {
              s = g.G[(fa + x) + size_t(g.n) * fc];
            } else {
              s = g.G[(fa + x) + size_t(g.n) * (fb + y) + fc * g.n * g.n];
              if (sa != sb)
                s += g.G[(fb + y) + size_t(g.n) * (fa + x) + fc * g.n * g.n];
            }
            v.set(l, s);
          }
          gs[x * nfb + y] = v;
        }
      // the transpose of the Cartesian -> shell-function transform, b then a
      vd tb[NCA * NCB];
      for (int x = 0; x < nfa; ++x)
        from_shell_functions<LB>(
            pure && !TWO_C, [&](int y) { return gs[x * nfb + y]; },
            [&](int cb, vd v) { tb[x * NCB + cb] = v; });
      for (int cb = 0; cb < NCB; ++cb)
        from_shell_functions<LA>(
            pure, [&](int x) { return tb[x * NCB + cb]; },
            [&](int ca, vd v) { Gc[size_t(ca * NCB + cb) * NK + f] = v; });
    }

    const int pa0 = bs.first_prim(sa), pb0 = bs.first_prim(sb);
    const int nbp = TWO_C ? 1 : bs.nprim(sb);
    bool first = true;
    for (int pa = pa0; pa < pa0 + bs.nprim(sa); ++pa)
      for (int pb = pb0; pb < pb0 + nbp; ++pb) {
        const double a = bs.exponent(pa), b = TWO_C ? 0.0 : bs.exponent(pb);
        const double p = a + b, ip_ = 1.0 / p;
        const double Kab =
            bs.coefficient(pa) * (TWO_C ? 1.0 : bs.coefficient(pb)) * std::exp(-a * b * ip_ * AB2);
        double P[3];
        HermiteE1D<LAB + 1, 0, double> E[3];
        for (int d = 0; d < 3; ++d) {
          P[d] = (a * A[d] + b * B[d]) * ip_;
          E[d].compute(0.5 * ip_, P[d] - A[d], 0.0);
        }
        const double base = 2.0 * pi * pi * std::sqrt(pi) * Kab * ip_;
        for (int k = 0; k < maxprim; ++k) {
          const vd gx = gk[k], pg = p + gx;
          const vd alpha = p * gx / pg;
          const vd pref = base * ck[k] / simd::sqrt(pg);
          hermite_coulomb<L, vd>(boys_table, alpha, P[0] - C[0], P[1] - C[1], P[2] - C[2], R,
                                 g.omega2);
          for (int h = 0; h < nherm(L); ++h)
            Rd[dense.d[h]] = R[h];
          if constexpr (AUX_PURE) {
            aux_step<LC, NH, L>(Wc, Rd, pref, nullptr, k == 0);
          } else {
            HermiteE1C<LC, vd> e;
            e.compute(0.5 / gx);
            aux_step<LC, NH, L>(Wc, Rd, pref, &e, k == 0);
          }
        }
        const vd *Wk = Wc;
        if constexpr (AUX_PURE) {
          aux_to_shell_functions<LC, NH>(Wc, Ws);
          Wk = Ws;
        }
        bra_step<LAB + 1, LA0, LAB, NK>(acc0, Wk, E, 1.0, first);
        bra_step<LAB + 1, LA + 1, LAB + 1, NK>(accA, Wk, E, 2.0 * a, first);
        if constexpr (!TWO_C)
          bra_step<LAB + 1, LA, LAB + 1, NK>(accB, Wk, E, 2.0 * b, first);
        first = false;
      }

    static constexpr CartShift<LA> csa{};
    static constexpr CartShift<LB> csb{};
    vd gA[3] = {vd(0.0), vd(0.0), vd(0.0)}, gB[3] = {vd(0.0), vd(0.0), vd(0.0)};
    // A: 2 alpha (a + 1_x, b| - a_x (a - 1_x, b|
    hrr_ct<LA + 1, LB, NK, NK, 1, NK, 1, double>(AB, accA, X, t0, t1);
    for (int ia = 0; ia < NCA; ++ia)
      for (int ib = 0; ib < NCB; ++ib)
        for (int d = 0; d < 3; ++d)
          gA[d] +=
              dot(X + size_t(csa.up[ia][d] * NCB + ib) * NK, Gc + size_t(ia * NCB + ib) * NK, NK);
    if constexpr (LA > 0) {
      hrr_ct<LA - 1, LB, NK, NK, 1, NK, 1, double>(AB, acc0, X, t0, t1);
      for (int ia = 0; ia < NCA; ++ia)
        for (int d = 0; d < 3; ++d) {
          if (csa.dn[ia][d] < 0)
            continue;
          const double f = csa.pw[ia][d];
          for (int ib = 0; ib < NCB; ++ib)
            gA[d] -= f * dot(X + size_t(csa.dn[ia][d] * NCB + ib) * NK,
                             Gc + size_t(ia * NCB + ib) * NK, NK);
        }
    }
    if constexpr (!TWO_C) {
      constexpr int NCB1 = ncart(LB + 1);
      hrr_ct<LA, LB + 1, NK, NK, 1, NK, 1, double>(AB, accB, X, t0, t1);
      for (int ia = 0; ia < NCA; ++ia)
        for (int ib = 0; ib < NCB; ++ib)
          for (int d = 0; d < 3; ++d)
            gB[d] += dot(X + size_t(ia * NCB1 + csb.up[ib][d]) * NK,
                         Gc + size_t(ia * NCB + ib) * NK, NK);
      if constexpr (LB > 0) {
        constexpr int NCBM = ncart(LB - 1);
        hrr_ct<LA, LB - 1, NK, NK, 1, NK, 1, double>(AB, acc0 + size_t(span(LA0, LA - 1)) * NK, X,
                                                     t0, t1);
        for (int ib = 0; ib < NCB; ++ib)
          for (int d = 0; d < 3; ++d) {
            if (csb.dn[ib][d] < 0)
              continue;
            const double f = csb.pw[ib][d];
            for (int ia = 0; ia < NCA; ++ia)
              gB[d] -= f * dot(X + size_t(ia * NCBM + csb.dn[ib][d]) * NK,
                               Gc + size_t(ia * NCB + ib) * NK, NK);
          }
      }
    }
    // gA, gB are d/dA and d/dB of phi(r - A), phi(r - B); the aux centre
    // takes minus their sum
    double *out = g.grad + size_t(thread_id()) * g.nshell_tot * 3;
    for (int d = 0; d < 3; ++d) {
      double ta = 0.0, tb = 0.0;
      for (int l = 0; l < nlane; ++l) {
        ta += gA[d][l];
        tb += gB[d][l];
        out[(g.nshell_ao + sc[l]) * 3 + d] -= gA[d][l] + gB[d][l];
      }
      out[sa * 3 + d] += ta;
      if constexpr (!TWO_C)
        out[sb * 3 + d] += tb;
    }
  }

  static int thread_id() { return Kokkos::DefaultHostExecutionSpace::impl_hardware_thread_id(); }
};

} // namespace kint::detail

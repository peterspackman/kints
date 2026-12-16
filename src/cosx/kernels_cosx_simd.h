#pragma once
// Host COSX ESP: lanes are W consecutive points of a grid batch (F and G are
// point-fastest, so each shell function's values are one vector load), the
// screened shell pairs and their primitives shared by every lane. Computes
// in fp64 whatever T the plan stores F and G in.
#include "cosx/kernels_cosx.h"
#include <kint/core/simd_special.h>

namespace kint::detail {

using simd::vd;

template <int LA, int LB, typename T, bool PURE, PotAlgo A> struct CosxEspSimdKernel {
  using Base = CosxEspKernel<LA, LB, T, PURE, A>;
  static constexpr int W = simd::W;
  static constexpr int NCA = ncart(LA), NCB = ncart(LB);
  static constexpr int NFA = PURE ? 2 * LA + 1 : NCA, NFB = PURE ? 2 * LB + 1 : NCB;
  Base k;
  const double *boys64, *rys64;

  vd load(const T *X, int g, int nl, size_t col) const {
    const T *x = X + g + k.ld * col;
    vd v(0.0);
    if (nl == W) {
      typedef T traw __attribute__((vector_size(sizeof(T) * W)));
      traw t;
      std::memcpy(&t, x, sizeof t);
      v = vd(__builtin_convertvector(t, simd::vraw));
    } else
      for (int l = 0; l < nl; ++l)
        v.set(l, double(x[l]));
    return v;
  }
  void store_add(T *X, int g, int nl, size_t col, vd v) const {
    T *x = X + g + k.ld * col;
    if (nl == W) {
      typedef T traw __attribute__((vector_size(sizeof(T) * W)));
      traw t;
      std::memcpy(&t, x, sizeof t);
      t += __builtin_convertvector(v.v, traw);
      std::memcpy(x, &t, sizeof t);
    } else
      for (int l = 0; l < nl; ++l)
        x[l] += T(v[l]);
  }

  void operator()(const int task) const {
    const int seg = task % k.nseg;
    const int b = k.order[k.b0 + task / k.nseg], bl = b - k.b0;
    const int s0 = k.gd.bo[b], np = k.gd.bo[b + 1] - s0;
    T *Gs = k.G + seg * k.slab;
    const double *sd = k.gd.sphere + 5 * size_t(b);
    const float sph[4] = {float(sd[0]), float(sd[1]), float(sd[2]), float(sd[3])};
    const float cutoff = float(k.thr * std::sqrt(sd[4]));
    const int istar = k.sel ? *k.sel : 0;
    PairEntry list[Base::TILE];
    int count = 0;
    for (int t0 = seg * int(Base::TILE); t0 < k.cd.npairs; t0 += k.nseg * int(Base::TILE)) {
      const int nt = std::min(int(Base::TILE), k.cd.npairs - t0);
      int nkeep = 0;
      for (int q = 0; q < nt; ++q) {
        const int ip = t0 + q;
        if (k.keep(ip, bl, sph, cutoff, istar))
          list[nkeep++] = PairEntry{k.first_bf[k.cd.pa[ip]], k.first_bf[k.cd.pb[ip]],
                                    k.cd.prim_off[ip], k.cd.prim_off[ip + 1]};
      }
      count += nkeep;
      for (int p0 = 0; p0 < np; p0 += W) {
        const int nl = std::min(W, np - p0), g = s0 + p0 - k.g0;
        vd C[3];
        for (int l = 0; l < W; ++l) {
          const double *pd = k.gd.pts + 4 * size_t(s0 + p0 + std::min(l, nl - 1));
          for (int d = 0; d < 3; ++d)
            C[d].set(l, pd[d]);
        }
        int cur = -1;
        vd Fa[NFA], Ga[NFA];
        for (int e = 0; e < nkeep; ++e) {
          const PairEntry pe = list[e];
          if (pe.fa != cur) {
            if (cur >= 0)
              for (int i = 0; i < NFA; ++i)
                store_add(Gs, g, nl, size_t(cur + i), Ga[i]);
            cur = pe.fa;
            for (int i = 0; i < NFA; ++i) {
              Fa[i] = load(k.F, g, nl, size_t(cur + i));
              Ga[i] = vd(0.0);
            }
          }
          point(Gs, pe, g, nl, C, Fa, Ga);
        }
        if (cur >= 0)
          for (int i = 0; i < NFA; ++i)
            store_add(Gs, g, nl, size_t(cur + i), Ga[i]);
      }
    }
    k.work[size_t(b) * k.nslab + seg] = count;
  }

  void point(T *G, const PairEntry &pe, int g, int nl, const vd *C, const vd *Fa, vd *Ga) const {
    vd Fb[NFB], Gb[NFB];
    for (int j = 0; j < NFB; ++j) {
      Fb[j] = load(k.F, g, nl, size_t(pe.fb + j));
      Gb[j] = vd(0.0);
    }
    vd acc[NCA * NCB];
    for (int i = 0; i < NCA * NCB; ++i)
      acc[i] = vd(0.0);
    for (int kp = pe.k0; kp < pe.k1; ++kp) {
      const double *r = k.cd.prim + 11 * size_t(kp);
      PrimPair<double> qs;
      qs.p = r[0];
      qs.pref = r[1];
      attenuate(qs, k.omega2);
      PrimPair<vd> q;
      q.p = vd(r[0]);
      q.pref = vd(qs.pref);
      q.a = vd(qs.a);
      q.s = vd(qs.s);
      q.h = vd(0.5 / r[0]);
      vd PC[3];
      for (int d = 0; d < 3; ++d) {
        PC[d] = r[2 + d] - C[d];
        q.PA[d] = vd(r[5 + d]);
        q.PB[d] = vd(r[8 + d]);
      }
      potential_block<A, LA, LB, vd>(boys64, rys64, q, PC, acc);
    }
    vd tmp[NCA][NFB];
    for (int ia = 0; ia < NCA; ++ia)
      to_shell_functions<LB>(
          PURE, [&](int c) { return acc[ia * NCB + c]; }, [&](int j, vd v) { tmp[ia][j] = v; });
    for (int j = 0; j < NFB; ++j)
      to_shell_functions<LA>(
          PURE, [&](int c) { return tmp[c][j]; },
          [&](int i, vd v) {
            Ga[i] += v * Fb[j];
            Gb[j] += v * Fa[i];
          });
    if (pe.fa != pe.fb)
      for (int j = 0; j < NFB; ++j)
        store_add(G, g, nl, size_t(pe.fb + j), Gb[j]);
  }
};

} // namespace kint::detail

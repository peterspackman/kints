#pragma once
// Host COSX ESP: lanes are W consecutive points of a grid batch (16 floats
// in fp32 mode, 8 doubles in fp64 on AVX-512), the screened shell pairs and
// their primitives shared by every lane. The batch's F and G columns are
// packed into contiguous L2-resident buffers to avoid DTLB thrashing across
// the full-grid column stride.
#include "cosx/kernels_cosx.h"
#include <kint/core/simd_special.h>
#include <vector>

namespace kint::detail {

template <int LA, int LB, typename T, bool PURE, PotAlgo A> struct CosxEspSimdKernel {
  using Base = CosxEspKernel<LA, LB, T, PURE, A>;
  static constexpr bool F32 = std::is_same_v<T, float>;
  using Vec = std::conditional_t<F32, simd::vf, simd::vd>;
  using VRaw = std::conditional_t<F32, simd::vrawf, simd::vraw>;
  static constexpr int W = F32 ? simd::WF : simd::W;
  static constexpr int NCA = ncart(LA), NCB = ncart(LB);
  static constexpr int NFA = PURE ? 2 * LA + 1 : NCA, NFB = PURE ? 2 * LB + 1 : NCB;
  Base k;

  static Vec load_vec(const T *p) {
    VRaw t;
    std::memcpy(&t, p, sizeof t);
    return Vec(t);
  }
  static void store_add_vec(T *p, Vec v) {
    VRaw t;
    std::memcpy(&t, p, sizeof t);
    t += v.v;
    std::memcpy(p, &t, sizeof t);
  }

  void operator()(const int task) const {
    const int seg = task % k.nseg;
    const int b = k.order[k.b0 + task / k.nseg], bl = b - k.b0;
    const int s0 = k.gd.bo[b], np = k.gd.bo[b + 1] - s0;
    T *Gs = k.G + seg * k.slab;
    const double *sd = k.gd.sphere + 5 * size_t(b);
    const float sph[4] = {float(sd[0]), float(sd[1]), float(sd[2]), float(sd[3])};
    const float cutoff = float(k.product ? k.thr : k.thr * std::sqrt(sd[4]));
    const int istar = k.sel ? *k.sel : 0;

    // Pack only the F/G columns actually touched by surviving pairs in this
    // batch into contiguous L2-resident [nbf][np_pad] buffers so inner-loop
    // vector loads/stores hit L1/L2 without wasting work on untouched shells.
    const int np_pad = (np + W - 1) / W * W;
    const int nbf = k.nbf;
    thread_local std::vector<T> Floc, Gloc, C_buf, Cl_buf;
    thread_local std::vector<uint8_t> touched;
    thread_local std::vector<int> active_cols;
    const size_t loc_sz = size_t(nbf) * np_pad;
    if (Floc.size() < loc_sz) {
      Floc.resize(loc_sz);
      Gloc.resize(loc_sz);
    }
    const size_t c_sz = size_t(3) * np_pad;
    if (C_buf.size() < c_sz) {
      C_buf.resize(c_sz);
      if constexpr (F32)
        Cl_buf.resize(c_sz);
    }
    for (int p = 0; p < np_pad; ++p) {
      const double *pd = k.gd.pts + 4 * size_t(s0 + std::min(p, np - 1));
      for (int d = 0; d < 3; ++d) {
        const T hi = T(pd[d]);
        C_buf[size_t(d) * np_pad + p] = hi;
        if constexpr (F32)
          Cl_buf[size_t(d) * np_pad + p] = float(pd[d] - double(hi));
      }
    }
    if (int(touched.size()) < nbf)
      touched.assign(nbf, 0);
    active_cols.clear();
    const int g_base = s0 - k.g0;
    auto ensure_col = [&](int col) {
      if (touched[col])
        return;
      touched[col] = 1;
      active_cols.push_back(col);
      T *fd = Floc.data() + size_t(col) * np_pad;
      if (k.fp == 1) {
        std::memcpy(fd, k.F + g_base + size_t(k.ldf) * col, size_t(np) * sizeof(T));
      } else {
        const T fv = k.F[size_t(k.ldf) * col];
        for (int p = 0; p < np; ++p)
          fd[p] = fv;
      }
      for (int p = np; p < np_pad; ++p)
        fd[p] = T(0);
      std::memset(Gloc.data() + size_t(col) * np_pad, 0, size_t(np_pad) * sizeof(T));
    };

    PairEntry list[Base::TILE];
    int count = 0;
    for (int t0 = seg * int(Base::TILE); t0 < k.cd.npairs; t0 += k.nseg * int(Base::TILE)) {
      const int nt = std::min(int(Base::TILE), k.cd.npairs - t0);
      int nkeep = 0;
      for (int q = 0; q < nt; ++q) {
        const int ip = t0 + q;
        if (k.keep(ip, bl, sph, cutoff, istar)) {
          const int fa = k.first_bf[k.cd.pa[ip]], fb = k.first_bf[k.cd.pb[ip]];
          list[nkeep++] = PairEntry{fa, fb, k.cd.prim_off[ip], k.cd.prim_off[ip + 1]};
          for (int i = 0; i < NFA; ++i)
            ensure_col(fa + i);
          if (fb != fa)
            for (int j = 0; j < NFB; ++j)
              ensure_col(fb + j);
        }
      }
      count += nkeep;
      if (nkeep == 0)
        continue;
      for (int p0 = 0; p0 < np; p0 += W) {
        Vec C[3], Cl[3];
        for (int d = 0; d < 3; ++d) {
          C[d] = load_vec(C_buf.data() + size_t(d) * np_pad + p0);
          if constexpr (F32)
            Cl[d] = load_vec(Cl_buf.data() + size_t(d) * np_pad + p0);
        }
        int cur = -1;
        Vec Fa[NFA], Ga[NFA];
        for (int e = 0; e < nkeep; ++e) {
          const PairEntry pe = list[e];
          if (pe.fa != cur) {
            if (cur >= 0)
              for (int i = 0; i < NFA; ++i)
                store_add_vec(Gloc.data() + size_t(cur + i) * np_pad + p0, Ga[i]);
            cur = pe.fa;
            for (int i = 0; i < NFA; ++i) {
              Fa[i] = load_vec(Floc.data() + size_t(cur + i) * np_pad + p0);
              Ga[i] = Vec(T(0));
            }
          }
          point(Floc.data(), Gloc.data(), np_pad, pe, p0, C, Cl, Fa, Ga);
        }
        if (cur >= 0)
          for (int i = 0; i < NFA; ++i)
            store_add_vec(Gloc.data() + size_t(cur + i) * np_pad + p0, Ga[i]);
      }
    }
    for (int col : active_cols) {
      touched[col] = 0;
      const T *gs = Gloc.data() + size_t(col) * np_pad;
      T *gd = Gs + g_base + size_t(k.ld) * col;
      for (int p = 0; p < np; ++p)
        gd[p] += gs[p];
    }
    if (k.count_work && k.work)
      k.work[size_t(b) * k.nslab + seg] = count;
  }

  void point(const T *Floc, T *Gloc, int np_pad, const PairEntry &pe, int p0, const Vec *C,
             const Vec *Cl, const Vec *Fa, Vec *Ga) const {
    Vec Fb[NFB], Gb[NFB];
    for (int j = 0; j < NFB; ++j) {
      Fb[j] = load_vec(Floc + size_t(pe.fb + j) * np_pad + p0);
      Gb[j] = Vec(T(0));
    }
    Vec acc[NCA * NCB];
    for (int i = 0; i < NCA * NCB; ++i)
      acc[i] = Vec(T(0));
    for (int kp = pe.k0; kp < pe.k1; ++kp) {
      PrimPair<T> qs;
      PrimPair<Vec> q;
      Vec PC[3];
      if constexpr (F32) {
        const float *r = k.cd.primf + 16 * size_t(kp);
        qs.p = r[0];
        qs.pref = r[1];
        attenuate(qs, float(k.omega2));
        q.p = Vec(qs.p);
        q.pref = Vec(qs.pref);
        q.a = Vec(qs.a);
        q.s = Vec(qs.s);
        q.h = Vec(r[14]);
        for (int d = 0; d < 3; ++d) {
          PC[d] = (r[2 + d] - C[d]) + (r[5 + d] - Cl[d]);
          q.PA[d] = Vec(r[8 + d]);
          q.PB[d] = Vec(r[11 + d]);
        }
      } else {
        const double *r = k.cd.prim + 11 * size_t(kp);
        qs.p = r[0];
        qs.pref = r[1];
        attenuate(qs, k.omega2);
        q.p = Vec(qs.p);
        q.pref = Vec(qs.pref);
        q.a = Vec(qs.a);
        q.s = Vec(qs.s);
        q.h = Vec(0.5 / r[0]);
        for (int d = 0; d < 3; ++d) {
          PC[d] = r[2 + d] - C[d];
          q.PA[d] = Vec(r[5 + d]);
          q.PB[d] = Vec(r[8 + d]);
        }
      }
      potential_block<A, LA, LB, Vec>(k.boys_table, k.rys_table, q, PC, acc);
    }
    Vec tmp[NCA][NFB];
    for (int ia = 0; ia < NCA; ++ia) {
      if constexpr (PURE) {
        generated::SphTransform<LB>::apply(
            [&](int c) { return acc[ia * NCB + c]; }, [&](int j, Vec v) { tmp[ia][j] = v; });
      } else {
        for (int c = 0; c < NCB; ++c)
          tmp[ia][c] = acc[ia * NCB + c];
      }
    }
    for (int j = 0; j < NFB; ++j) {
      if constexpr (PURE) {
        generated::SphTransform<LA>::apply(
            [&](int c) { return tmp[c][j]; },
            [&](int i, Vec v) {
              Ga[i] += v * Fb[j];
              Gb[j] += v * Fa[i];
            });
      } else {
        for (int i = 0; i < NCA; ++i) {
          Vec v = tmp[i][j];
          Ga[i] += v * Fb[j];
          Gb[j] += v * Fa[i];
        }
      }
    }
    if (pe.fa != pe.fb)
      for (int j = 0; j < NFB; ++j)
        store_add_vec(Gloc + size_t(pe.fb + j) * np_pad + p0, Gb[j]);
  }
};

} // namespace kint::detail

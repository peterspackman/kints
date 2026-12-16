#pragma once
// Host COSX gradient, integral stage. For each grid batch and each screened
// shell pair (sa, sb) of the class (LA, LB), lanes being W consecutive points:
//   G[g, a] += A_ab(g) F[g, b],   Gu[g, a] += A_ab(g) Fu[g, b]   (and a <-> b)
// with A_ab(g) = (ab | 1/|r - r_g|), and the derivative of
//   sum_g sum_ab A_ab(g) W_ab(g),   W_ab = Fu_a F_b + F_a Fu_b
// (halved when sa = sb, whose block counts once in the full sum) with respect
// to the two shell centres. The point's own derivative, minus their sum by
// translational invariance, goes to the atom the batch belongs to.
//
// McMurchie-Davidson, per primitive [ab] = sum_t E_ab,t R_t(P - r_g). With
// X the centre of lower angular momentum (exponent x) and the 1D identity
// E^{i+1,j}_t = E^{ij}_{t-1} / 2p + X_PA E^{ij}_t + (t+1) E^{ij}_{t+1},
//   d/dX_d [ab] = 2x X_PX,d E.R + 2x sum_t t_d E_t R_{t-e_d} - K^d.R
//                 + (x/p) E.R_{+e_d},   K^d_ab = a_d E^{a-e_d, b},
// while both centres together move P only: (d/dA + d/dB) [ab] = E.R_{+e_d}.
// The weights go into the Hermite density g_t = sum_ab W_ab E_ab,t first,
// so each point costs one E-sized pass for the values, one for g and a few
// Hermite dots; the K^d term goes through the integrals of the pair with
// X's shell lowered. The coefficient lists are built per pair, in the
// shells' own functions with the primitive prefactor folded in, over the
// union of the primitives' nonzero patterns.
#include "core/hermite_coulomb.h"
#include "cosx/kernels_cosx.h"
#include <algorithm>
#include <cstring>
#include <kint/core/simd_special.h>
#include <memory>
#include <vector>

namespace kint::detail {

// One pair's coefficient lists (see the top of this file).
struct FusedPair {
  // values: row ab has entries vstart[ab] .. vstart[ab + 1] of Hermite
  // columns vt, coefficient vc[ip * nv + k]
  std::vector<int> vstart, vt;
  std::vector<double> vc;
  // density: column t has entries estart[t] .. estart[t + 1] of rows eab,
  // coefficient ec[ip * ne + k]
  std::vector<int> estart, eab;
  std::vector<double> ec;
  // the lowered pair (X's shell at Cartesian c' of l_X - 1, the other at its
  // function o), row c' * no + o: entries lstart .. of columns lt, lc[ip * nl + k]
  std::vector<int> lstart, lt;
  std::vector<double> lc;
  // per primitive: p, P (3), 2x, 2x X_PX (3), x / p
  std::vector<double> scal;
  int nv{0}, ne{0}, nl{0};
};

template <int LA, int LB, bool PURE> struct CosxGradFusedKernel {
  using vd = simd::vd;
  static constexpr int W = simd::W;
  static constexpr int L = LA + LB;
  static constexpr int NCA = ncart(LA), NCB = ncart(LB);
  static constexpr int NFA = PURE ? 2 * LA + 1 : NCA, NFB = PURE ? 2 * LB + 1 : NCB;
  static constexpr int NAB = NFA * NFB;
  static constexpr int NH = nherm(L), NH1 = nherm(L + 1);
  // X: B when its l is lower, else A
  static constexpr bool XB = LB < LA;
  static constexpr int LX = XB ? LB : LA, LO = XB ? LA : LB;
  static constexpr int NFX = XB ? NFB : NFA, NFO = XB ? NFA : NFB;
  static constexpr bool HAS_K = LX > 0;
  static constexpr int NLC = HAS_K ? ncart(LX - 1) : 1, NLOW = HAS_K ? NLC * NFO : 1;
  static constexpr int NHL = HAS_K ? nherm(L - 1) : 1;

  CosxGradLaunch k;
  const FusedPair *fp; // per pair of the class
  // T^d entries: direction, X function, lowered Cartesian, value
  const int *td, *ts, *tc;
  const double *tv;
  int nt;

  // S[f][c]: the shell's function f in its Cartesian components
  template <int LL> static void transform(double (*S)[ncart(LL)]) {
    for (int c = 0; c < ncart(LL); ++c)
      to_shell_functions<LL>(
          PURE, [&](int q) { return q == c ? 1.0 : 0.0; }, [&](int f, double v) { S[f][c] = v; });
  }

  // T^d_{s c'} = (c'_d + 1) S_X[s, c' + e_d]
  static void lowering_entries(std::vector<int> &d_, std::vector<int> &s_, std::vector<int> &c_,
                               std::vector<double> &v_) {
    if constexpr (HAS_K) {
      double SX[NFX][ncart(LX)];
      transform<LX>(SX);
      for (int d = 0; d < 3; ++d)
        for (int sx = 0; sx < NFX; ++sx)
          for (int c = 0; c < NLC; ++c) {
            const auto pw = cart_powers(LX - 1, c);
            int e[3] = {pw.x, pw.y, pw.z};
            const double f = e[d] + 1;
            e[d] += 1;
            const double v = f * SX[sx][cart_index(e[0], e[1], e[2])];
            if (v != 0.0) {
              d_.push_back(d);
              s_.push_back(sx);
              c_.push_back(c);
              v_.push_back(v);
            }
          }
    }
  }

  static FusedPair build(const CosxClassData &cd, const double *ab, int ip, double omega2) {
    FusedPair out;
    double SA[NFA][NCA], SB[NFB][NCB];
    transform<LA>(SA);
    transform<LB>(SB);
    const int k0 = cd.prim_off[ip], k1 = cd.prim_off[ip + 1], np = k1 - k0;
    std::vector<double> ev(size_t(np) * NAB * NH, 0.0), el(size_t(np) * NLOW * NHL, 0.0);
    out.scal.resize(size_t(np) * 9);
    for (int q = 0; q < np; ++q) {
      const double *r = cd.prim + 11 * size_t(k0 + q);
      const double p = r[0];
      // the operator (attenuate): Boys exponent a, pref scaled
      const double s = omega2 > 0 ? omega2 / (omega2 + p) : 1.0;
      const double a = s * p, pref = r[1] * std::sqrt(s);
      HermiteE1D<LA, LB, double> E[3];
      for (int d = 0; d < 3; ++d)
        E[d].compute(0.5 / p, r[5 + d], r[8 + d]);
      auto e3 = [&](CartPowers i, CartPowers j, int t, int u, int v) {
        if (t > i.x + j.x || u > i.y + j.y || v > i.z + j.z)
          return 0.0;
        return E[0](i.x, j.x, t) * E[1](i.y, j.y, u) * E[2](i.z, j.z, v);
      };
      double *evq = ev.data() + size_t(q) * NAB * NH;
      for (int t = 0; t <= L; ++t)
        for (int u = 0; u <= L - t; ++u)
          for (int v = 0; v <= L - t - u; ++v) {
            const int h = hermite_index(t, u, v);
            double ec[NCA][NCB];
            for (int ca = 0; ca < NCA; ++ca)
              for (int cb = 0; cb < NCB; ++cb)
                ec[ca][cb] = e3(cart_powers(LA, ca), cart_powers(LB, cb), t, u, v);
            for (int fa = 0; fa < NFA; ++fa)
              for (int fb = 0; fb < NFB; ++fb) {
                double sum = 0;
                for (int ca = 0; ca < NCA; ++ca)
                  for (int cb = 0; cb < NCB; ++cb)
                    sum += SA[fa][ca] * SB[fb][cb] * ec[ca][cb];
                evq[size_t(fa * NFB + fb) * NH + h] = pref * sum;
              }
          }
      if constexpr (HAS_K) {
        double SO[NFO][ncart(LO)];
        transform<LO>(SO);
        double *elq = el.data() + size_t(q) * NLOW * NHL;
        for (int t = 0; t <= L - 1; ++t)
          for (int u = 0; u <= L - 1 - t; ++u)
            for (int v = 0; v <= L - 1 - t - u; ++v) {
              const int h = hermite_index(t, u, v);
              for (int c = 0; c < NLC; ++c)
                for (int fo = 0; fo < NFO; ++fo) {
                  double sum = 0;
                  for (int co = 0; co < ncart(LO); ++co) {
                    const auto pc = cart_powers(LX - 1, c), po = cart_powers(LO, co);
                    sum += SO[fo][co] * (XB ? e3(po, pc, t, u, v) : e3(pc, po, t, u, v));
                  }
                  elq[size_t(c * NFO + fo) * NHL + h] = pref * sum;
                }
            }
      }
      const double ea = ab[2 * size_t(k0 + q)], eb = ab[2 * size_t(k0 + q) + 1];
      const double x = XB ? eb : ea;
      double *sc = out.scal.data() + size_t(q) * 9;
      sc[0] = a;
      for (int d = 0; d < 3; ++d)
        sc[1 + d] = r[2 + d];
      sc[4] = 2.0 * x;
      for (int d = 0; d < 3; ++d)
        sc[5 + d] = 2.0 * x * r[(XB ? 8 : 5) + d];
      sc[8] = x / p;
    }
    auto nonzero = [&](const std::vector<double> &a, int rows, int cols, int row, int col) {
      for (int q = 0; q < np; ++q)
        if (a[(size_t(q) * rows + row) * cols + col] != 0.0)
          return true;
      return false;
    };
    out.vstart.push_back(0);
    for (int r = 0; r < NAB; ++r) {
      for (int h = 0; h < NH; ++h)
        if (nonzero(ev, NAB, NH, r, h))
          out.vt.push_back(h);
      out.vstart.push_back(int(out.vt.size()));
    }
    out.nv = int(out.vt.size());
    out.estart.push_back(0);
    for (int h = 0; h < NH; ++h) {
      for (int r = 0; r < NAB; ++r)
        if (nonzero(ev, NAB, NH, r, h))
          out.eab.push_back(r);
      out.estart.push_back(int(out.eab.size()));
    }
    out.ne = int(out.eab.size());
    for (int q = 0; q < np; ++q) {
      const double *evq = ev.data() + size_t(q) * NAB * NH;
      for (int r = 0; r < NAB; ++r)
        for (int kk = out.vstart[r]; kk < out.vstart[r + 1]; ++kk)
          out.vc.push_back(evq[size_t(r) * NH + out.vt[kk]]);
      for (int h = 0; h < NH; ++h)
        for (int kk = out.estart[h]; kk < out.estart[h + 1]; ++kk)
          out.ec.push_back(evq[size_t(out.eab[kk]) * NH + h]);
    }
    if constexpr (HAS_K) {
      out.lstart.push_back(0);
      for (int r = 0; r < NLOW; ++r) {
        for (int h = 0; h < NHL; ++h)
          if (nonzero(el, NLOW, NHL, r, h))
            out.lt.push_back(h);
        out.lstart.push_back(int(out.lt.size()));
      }
      out.nl = int(out.lt.size());
      for (int q = 0; q < np; ++q)
        for (int r = 0; r < NLOW; ++r)
          for (int kk = out.lstart[r]; kk < out.lstart[r + 1]; ++kk)
            out.lc.push_back(el[(size_t(q) * NLOW + r) * NHL + out.lt[kk]]);
    }
    return out;
  }

  vd load(const double *X, int g, int nl, int col) const {
    const double *x = X + g + size_t(k.ld) * col;
    vd v(0.0);
    if (nl == W)
      std::memcpy(&v.v, x, sizeof v.v);
    else
      for (int l = 0; l < nl; ++l)
        v.set(l, x[l]);
    return v;
  }
  void store_add(double *X, int g, int nl, int col, vd v) const {
    double *x = X + g + size_t(k.ld) * col;
    if (nl == W) {
      vd t;
      std::memcpy(&t.v, x, sizeof t.v);
      t += v;
      std::memcpy(x, &t.v, sizeof t.v);
    } else
      for (int l = 0; l < nl; ++l)
        x[l] += v[l];
  }
  static double hsum(vd v) {
    double s = 0;
    for (int l = 0; l < W; ++l)
      s += v[l];
    return s;
  }

  // Points per chunk: NV vectors of W, every array point-fastest, so each
  // sparse column's index and coefficient loads are paid once per chunk.
  static constexpr int NV = 32 / W > 0 ? 32 / W : 1, NP = NV * W;
  using V = simd::vraw;

  void operator()(const int bl) const {
    const int b = k.b0 + bl;
    const int s0 = k.bo[b], np = k.bo[b + 1] - s0;
    const float cutoff = float(k.thr);
    const float *mF = k.maxF + size_t(bl) * k.nshell;
    const int tid = Kokkos::DefaultHostExecutionSpace::impl_hardware_thread_id();
    double *out = k.grad + size_t(tid) * k.ncol * 3;
    // the batch's surviving pairs, in the class's order (by first shell)
    thread_local std::vector<int> keep;
    thread_local std::vector<V> acc; // per survivor: sX (3), sT (3)
    keep.clear();
    for (int ip = 0; ip < k.cd.npairs; ++ip) {
      const float ch = k.cd.screen[COSX_SCREEN * size_t(ip)];
      if (ch * mF[k.cd.pa[ip]] * mF[k.cd.pb[ip]] >= cutoff)
        keep.push_back(ip);
    }
    const int ns = int(keep.size());
    if (ns == 0)
      return;
    acc.assign(6 * size_t(ns), V{});

    auto vat = [](double *p) -> V & { return *reinterpret_cast<V *>(p); };
    auto cat = [](const double *p) -> const V & { return *reinterpret_cast<const V *>(p); };
    // rows of X from g, points g .. g + n, zero past n
    auto load_rows = [&](const double *X, int g, int n, int col0, int nrow, auto dst) {
      for (int r = 0; r < nrow; ++r) {
        const double *x = X + g + size_t(k.ld) * (col0 + r);
        std::memcpy(dst[r], x, sizeof(double) * n);
        std::fill(dst[r] + n, dst[r] + sizeof(dst[0]) / sizeof(double), 0.0);
      }
    };
    auto add_rows = [&](double *X, int g, int n, int col0, int nrow, auto src) {
      for (int r = 0; r < nrow; ++r) {
        double *x = X + g + size_t(k.ld) * (col0 + r);
        for (int i = 0; i < n; ++i)
          x[i] += src[r][i];
      }
    };

    // points p0 .. p0 + n of the batch, n <= NVc * W
    auto chunk = [&]<int NVc>(const int p0, const int n) {
      constexpr int NPc = NVc * W;
      alignas(64) double C[3][NPc];
      alignas(64) double Fa[NFA][NPc], Fua[NFA][NPc], Ga[NFA][NPc], Gua[NFA][NPc];
      alignas(64) double Fb[NFB][NPc], Fub[NFB][NPc];
      alignas(64) double Wm[NAB][NPc], Am[NAB][NPc], Al[NLOW][NPc], R[NH1][NPc];
      const int g = s0 + p0 - k.g0;
      for (int i = 0; i < NPc; ++i) {
        // padding points repeat a real one: finite, and weighted by zero
        const double *pd = k.pts + 4 * size_t(s0 + p0 + std::min(i, n - 1));
        for (int d = 0; d < 3; ++d)
          C[d][i] = pd[d];
      }
      int cur = -1, fa = 0;
      for (int e = 0; e < ns; ++e) {
        const int ip = keep[e];
        const int sa = k.cd.pa[ip], sb = k.cd.pb[ip];
        if (sa != cur) {
          if (cur >= 0) {
            add_rows(k.G, g, n, fa, NFA, Ga);
            add_rows(k.Gu, g, n, fa, NFA, Gua);
          }
          cur = sa;
          fa = k.first_bf[sa];
          load_rows(k.F, g, n, fa, NFA, Fa);
          load_rows(k.Fu, g, n, fa, NFA, Fua);
          std::fill(&Ga[0][0], &Ga[0][0] + NFA * NPc, 0.0);
          std::fill(&Gua[0][0], &Gua[0][0] + NFA * NPc, 0.0);
        }
        const FusedPair &f = fp[ip];
        const int fb = k.first_bf[sb];
        const double half = sa == sb ? 0.5 : 1.0;
        const int nprim = k.cd.prim_off[ip + 1] - k.cd.prim_off[ip];
        load_rows(k.F, g, n, fb, NFB, Fb);
        load_rows(k.Fu, g, n, fb, NFB, Fub);
        for (int a = 0; a < NFA; ++a)
          for (int c = 0; c < NFB; ++c)
            for (int j = 0; j < NPc; j += W) {
              vat(&Wm[a * NFB + c][j]) =
                  half * (cat(&Fua[a][j]) * cat(&Fb[c][j]) + cat(&Fa[a][j]) * cat(&Fub[c][j]));
              vat(&Am[a * NFB + c][j]) = V{};
            }
        if constexpr (HAS_K)
          std::fill(&Al[0][0], &Al[0][0] + NLOW * NPc, 0.0);
        V sX[3][NVc] = {}, sT[3][NVc] = {};
        const int *vstart = f.vstart.data(), *vt = f.vt.data();
        const int *estart = f.estart.data(), *eab = f.eab.data();
        const int *lstart = f.lstart.data(), *lt = f.lt.data();
        for (int q = 0; q < nprim; ++q) {
          const double *sc = f.scal.data() + size_t(q) * 9;
          for (int j = 0; j < NVc; ++j) {
            vd Rj[NH1];
            hermite_coulomb<L + 1, vd>(k.boys, vd(sc[0]), sc[1] - vd(cat(&C[0][j * W])),
                                       sc[2] - vd(cat(&C[1][j * W])), sc[3] - vd(cat(&C[2][j * W])),
                                       Rj);
            for (int h = 0; h < NH1; ++h)
              vat(&R[h][j * W]) = Rj[h].v;
          }
          const double *vc = f.vc.data() + size_t(q) * f.nv;
          for (int r = 0; r < NAB; ++r) {
            V a[NVc];
            for (int j = 0; j < NVc; ++j)
              a[j] = cat(&Am[r][j * W]);
            for (int kk = vstart[r]; kk < vstart[r + 1]; ++kk) {
              const double c = vc[kk];
              const double *rr = R[vt[kk]];
              for (int j = 0; j < NVc; ++j)
                a[j] += c * cat(rr + j * W);
            }
            for (int j = 0; j < NVc; ++j)
              vat(&Am[r][j * W]) = a[j];
          }
          if constexpr (HAS_K) {
            const double *lc = f.lc.data() + size_t(q) * f.nl;
            for (int r = 0; r < NLOW; ++r) {
              V a[NVc];
              for (int j = 0; j < NVc; ++j)
                a[j] = cat(&Al[r][j * W]);
              for (int kk = lstart[r]; kk < lstart[r + 1]; ++kk) {
                const double c = lc[kk];
                const double *rr = R[lt[kk]];
                for (int j = 0; j < NVc; ++j)
                  a[j] += c * cat(rr + j * W);
              }
              for (int j = 0; j < NVc; ++j)
                vat(&Al[r][j * W]) = a[j];
            }
          }
          // Hermite densities of the weights, column by column, each dotted
          // with R as soon as it is formed
          const double *ec = f.ec.data() + size_t(q) * f.ne;
          const double c2x = sc[4];
          V P0[NVc] = {}, M[3][NVc] = {}, P2[3][NVc] = {};
          int t = 0;
          for (int deg = 0; deg <= L; ++deg)
            for (int tx = deg; tx >= 0; --tx)
              for (int ty = deg - tx; ty >= 0; --ty, ++t) {
                const int tz = deg - tx - ty;
                V gt[NVc] = {};
                for (int kk = estart[t]; kk < estart[t + 1]; ++kk) {
                  const double c = ec[kk];
                  const double *w = Wm[eab[kk]];
                  for (int j = 0; j < NVc; ++j)
                    gt[j] += c * cat(w + j * W);
                }
                const double *r0 = R[t], *rx = R[hermite_index(tx + 1, ty, tz)],
                             *ry = R[hermite_index(tx, ty + 1, tz)],
                             *rz = R[hermite_index(tx, ty, tz + 1)];
                for (int j = 0; j < NVc; ++j) {
                  P0[j] += gt[j] * cat(r0 + j * W);
                  P2[0][j] += gt[j] * cat(rx + j * W);
                  P2[1][j] += gt[j] * cat(ry + j * W);
                  P2[2][j] += gt[j] * cat(rz + j * W);
                }
                const int td3[3] = {tx, ty, tz};
                for (int d = 0; d < 3; ++d)
                  if (td3[d] > 0) {
                    const double s = c2x * td3[d];
                    const double *rd =
                        R[hermite_index(tx - (d == 0), ty - (d == 1), tz - (d == 2))];
                    for (int j = 0; j < NVc; ++j)
                      M[d][j] += s * gt[j] * cat(rd + j * W);
                  }
              }
          for (int d = 0; d < 3; ++d)
            for (int j = 0; j < NVc; ++j) {
              sX[d][j] += sc[5 + d] * P0[j] + M[d][j] + sc[8] * P2[d][j];
              sT[d][j] += P2[d][j];
            }
        }
        // the lowered-shell term: sX_d -= sum T^d_{s c'} W_(s,o) Alow_(c' o)
        if constexpr (HAS_K)
          for (int tt = 0; tt < nt; ++tt) {
            V a[NVc] = {};
            for (int o = 0; o < NFO; ++o) {
              const int r = XB ? o * NFB + ts[tt] : ts[tt] * NFB + o;
              for (int j = 0; j < NVc; ++j)
                a[j] += cat(&Wm[r][j * W]) * cat(&Al[tc[tt] * NFO + o][j * W]);
            }
            for (int j = 0; j < NVc; ++j)
              sX[td[tt]][j] -= tv[tt] * a[j];
          }
        V *pacc = acc.data() + 6 * size_t(e);
        for (int d = 0; d < 3; ++d)
          for (int j = 0; j < NVc; ++j) {
            pacc[d] += sX[d][j];
            pacc[3 + d] += sT[d][j];
          }
        for (int a = 0; a < NFA; ++a)
          for (int j = 0; j < NPc; j += W) {
            V ga = cat(&Ga[a][j]), gua = cat(&Gua[a][j]);
            for (int c = 0; c < NFB; ++c) {
              const V av = cat(&Am[a * NFB + c][j]);
              ga += av * cat(&Fb[c][j]);
              gua += av * cat(&Fub[c][j]);
            }
            vat(&Ga[a][j]) = ga;
            vat(&Gua[a][j]) = gua;
          }
        if (sa != sb) {
          // reuse Fb / Fub as the b rows of G / Gu
          for (int c = 0; c < NFB; ++c)
            for (int j = 0; j < NPc; j += W) {
              V gb{}, gub{};
              for (int a = 0; a < NFA; ++a) {
                const V av = cat(&Am[a * NFB + c][j]);
                gb += av * cat(&Fa[a][j]);
                gub += av * cat(&Fua[a][j]);
              }
              vat(&Fb[c][j]) = gb;
              vat(&Fub[c][j]) = gub;
            }
          add_rows(k.G, g, n, fb, NFB, Fb);
          add_rows(k.Gu, g, n, fb, NFB, Fub);
        }
      }
      if (cur >= 0) {
        add_rows(k.G, g, n, fa, NFA, Ga);
        add_rows(k.Gu, g, n, fa, NFA, Gua);
      }
    };
    // whole chunks, then the rest a vector at a time
    int p0 = 0;
    for (; p0 + NP <= np; p0 += NP)
      chunk.template operator()<NV>(p0, NP);
    for (; p0 < np; p0 += W)
      chunk.template operator()<1>(p0, std::min(W, np - p0));
    double parent[3] = {0, 0, 0};
    for (int e = 0; e < ns; ++e) {
      const int ip = keep[e];
      const int sa = k.cd.pa[ip], sb = k.cd.pb[ip];
      const V *pacc = acc.data() + 6 * size_t(e);
      for (int d = 0; d < 3; ++d) {
        const double x = hsum(vd(pacc[d])), tot = hsum(vd(pacc[3 + d]));
        const double gA = XB ? tot - x : x;
        out[3 * sa + d] += gA;
        out[3 * sb + d] += tot - gA;
        parent[d] -= tot;
      }
    }
    double *pa = out + 3 * (k.nshell + k.batch_atom[b]);
    for (int d = 0; d < 3; ++d)
      pa[d] += parent[d];
  }
};

} // namespace kint::detail

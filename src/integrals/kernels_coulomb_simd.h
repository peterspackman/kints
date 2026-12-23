#pragma once
// Host-backend (ab|c): lanes are W aux shells of one class, the bra shell
// pair and its Hermite coefficients shared by all of them.
#include "core/hermite_coulomb.h"
#include "core/kernels_common.h"
#include "core/kernels_hrr_simd.h"
#include <kint/core/simd_special.h>

namespace kint::detail {

using simd::vd;

// Wc[h][k] (+)= w sum_tuv e_k,tuv (-1)^|tuv| R[h + tuv] (R dense to order L)
// over the Cartesians k of an aux shell of LC, h < NH: for a pure shell
// (e null) only the top level t + u + v = LC (Hobson; the sign and
// (2g)^-LC are in w), else the full expansion e.
template <int LC, int NH, int L>
inline void aux_step(vd *Wc, const vd *Rd, vd w, const HermiteE1C<LC, vd> *e, bool first) {
  static constexpr HermiteDense<L> dense{};
  constexpr int S = dense.S, NKC = ncart(LC), RB = 16;
  for (int k = 0; k < NKC; ++k) {
    const auto c = cart_powers(LC, k);
    reg_blocks_ct<NH, RB>([&](auto h0c, auto bs) {
      constexpr int HB = decltype(bs)::value;
      const int h0 = int(h0c);
      vd rr[HB];
#pragma GCC unroll 20
      for (int j = 0; j < HB; ++j)
        rr[j] = first ? vd(0.0) : Wc[size_t(h0 + j) * NKC + k];
      if (!e) {
        const vd *Rp = Rd + (c.x * S + c.y) * S + c.z;
#pragma GCC unroll 20
        for (int j = 0; j < HB; ++j)
          rr[j] += w * Rp[dense.d[h0 + j]];
      } else {
        for (int t = 0; t <= c.x; ++t)
          for (int u = 0; u <= c.y; ++u) {
            const vd etu = e->e[c.x][t] * e->e[c.y][u] * w;
            const vd *Rtu = Rd + (t * S + u) * S;
            for (int v = 0; v <= c.z; ++v) {
              const vd f = ((t + u + v) & 1) ? -(etu * e->e[c.z][v]) : etu * e->e[c.z][v];
#pragma GCC unroll 20
              for (int j = 0; j < HB; ++j)
                rr[j] += f * Rtu[v + dense.d[h0 + j]];
            }
          }
      }
#pragma GCC unroll 20
      for (int j = 0; j < HB; ++j)
        Wc[size_t(h0 + j) * NKC + k] = rr[j];
    });
  }
}

// Wc[h][k] over the aux Cartesians to Ws[h][m] over the shell functions,
// h < NH.
template <int LC, int NH> inline void aux_to_shell_functions(const vd *Wc, vd *Ws) {
  constexpr int NKC = ncart(LC), NKS = 2 * LC + 1;
  for (int h = 0; h < NH; ++h) {
    const vd *row = Wc + size_t(h) * NKC;
    vd tmp[NKS];
    generated::SphTransform<LC>::apply([&](int k) { return row[k]; },
                                       [&](int m, vd v) { tmp[m] = v; });
    for (int m = 0; m < NKS; ++m)
      Ws[size_t(h) * NKS + m] = tmp[m];
  }
}

// acc[e][k] (+)= w sum_h E^e0_h Wc[h][k] for the Cartesians e of l =
// ELO..EHI, k < NK.
template <int LE, int ELO, int EHI, int NK>
inline void bra_step(vd *acc, const vd *Wc, const HermiteE1D<LE, 0, double> *E, double w,
                     bool first) {
  constexpr int RB = 16;
  reg_blocks<NK, RB>([&](const int k0, auto bs) {
    constexpr int KB = decltype(bs)::value;
    for (int le = ELO; le <= EHI; ++le)
      for (int ke = 0; ke < ncart(le); ++ke) {
        const auto x = cart_powers(le, ke);
        vd *o = acc + size_t(nherm(le - 1) - nherm(ELO - 1) + ke) * NK + k0;
        vd rr[KB];
#pragma GCC unroll 20
        for (int j = 0; j < KB; ++j)
          rr[j] = first ? vd(0.0) : o[j];
        for (int t = 0; t <= x.x; ++t)
          for (int u = 0; u <= x.y; ++u) {
            const double etu = E[0](x.x, 0, t) * E[1](x.y, 0, u) * w;
            for (int v = 0; v <= x.z; ++v) {
              const double e = etu * E[2](x.z, 0, v);
              const vd *wr = Wc + size_t(hermite_index(t, u, v)) * NK + k0;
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

// Aux shells of chunk ch in lanes: shell indices sc (-1 padding), centres C
// (padding lanes copy lane 0); returns the largest primitive count. With gk,
// ck (maxprim each): per primitive k the exponent g and c / g, c the
// coefficient (0 in padding lanes), for a pure shell times Hobson's
// (-1)^LC (2g)^-LC.
template <int LC, typename Chunks>
inline int aux_lanes(const Basis::Device &aux, const Chunks &chunks, int ch, bool aux_pure, int *sc,
                     int &nlane, vd *C, vd *gk, vd *ck) {
  constexpr int W = simd::W;
  int maxprim = 0;
  nlane = 0;
  for (int l = 0; l < W; ++l) {
    const int s = chunks(ch, l);
    sc[l] = s;
    if (s < 0)
      continue;
    nlane = l + 1;
    maxprim = maxprim > aux.nprim(s) ? maxprim : aux.nprim(s);
    for (int d = 0; d < 3; ++d)
      C[d].set(l, aux.center(s, d));
  }
  for (int l = nlane; l < W; ++l)
    for (int d = 0; d < 3; ++d)
      C[d].set(l, C[d][0]);
  if (!gk)
    return maxprim;
  for (int k = 0; k < maxprim; ++k) {
    vd g(1.0), c(0.0);
    for (int l = 0; l < nlane; ++l)
      if (k < aux.nprim(sc[l])) {
        g.set(l, aux.exponent(aux.first_prim(sc[l]) + k));
        c.set(l, aux.coefficient(aux.first_prim(sc[l]) + k));
      }
    gk[k] = g;
    const vd invg = 1.0 / g;
    if (aux_pure) {
      vd s(1.0);
      if constexpr (LC > 0) {
        const vd inv2g = 0.5 * invg;
        for (int i = 0; i < LC; ++i)
          s = s * inv2g;
      }
      c = (LC & 1) ? -(c * s) : c * s;
    }
    ck[k] = c * invg;
  }
  return maxprim;
}

template <int LA, int LB, int LC> struct Coulomb3cSimdKernel {
  static constexpr int W = simd::W;
  static constexpr int NCA = ncart(LA), NCB = ncart(LB), NKC = ncart(LC);
  static constexpr int LAB = LA + LB, L = LAB + LC, NAB = NCA * NCB;
  // (e0| rows: the Cartesians of every l in LA..LAB; bra Hermite rows
  static constexpr int NE = nherm(LAB) - nherm(LA - 1), NH = nherm(LAB);
  static constexpr HermiteDense<L> dense{};
  static constexpr size_t NT = hrr_level_max(LA, LB) > 0 ? hrr_level_max(LA, LB) : 1;
  // Wc [NH][NKC], acc [NE][NKC], (ab|c) [NAB][NKC], two transfer levels, R
  // packed and dense, Wc in aux shell functions; then per aux primitive the
  // exponent and coefficient, and the (ab|c) columns [nkf][NAB]
  static constexpr int NKS = 2 * LC + 1;
  static constexpr size_t NSCRATCH = 2 * size_t(NH) * NKC + size_t(NE) * NKC +
                                     2 * size_t(NAB) * NKC + 2 * NT + nherm(L) + size_t(dense.N);

  Basis::Device bs, aux;
  Kokkos::View<const int *[2], MemSpace> pairs;
  Kokkos::View<const int **, Kokkos::LayoutRight, MemSpace> chunks; // [nchunk][W], -1 pads
  const double *boys_table;
  Tensor3 out;
  Kokkos::View<double **, Kokkos::LayoutLeft, MemSpace> packed;
  Kokkos::View<const int64_t *, MemSpace> pair_offset;
  bool pure, aux_pure;
  int col0;
  double omega2{0.0}; // erf(omega r) / r for omega2 = omega^2 > 0, else 1/r

  void operator()(int64_t task) const {
    const int nchunk = int(chunks.extent(0));
    const int ip = int(task / nchunk), ch = int(task % nchunk);
    const int sa = pairs(ip, 0), sb = pairs(ip, 1);
    const double A[3] = {bs.center(sa, 0), bs.center(sa, 1), bs.center(sa, 2)};
    const double B[3] = {bs.center(sb, 0), bs.center(sb, 1), bs.center(sb, 2)};
    const double AB[3] = {A[0] - B[0], A[1] - B[1], A[2] - B[2]};
    const double AB2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
    int sc[W], nlane = 0;
    vd C[3];
    const int maxprim = aux_lanes<LC>(aux, chunks, ch, aux_pure, sc, nlane, C, nullptr, nullptr);
    vd *Wc = eri_arena(NSCRATCH + 2 * size_t(maxprim)), *acc = Wc + size_t(NH) * NKC,
       *h2 = acc + size_t(NE) * NKC, *t0 = h2 + size_t(NAB) * NKC, *t1 = t0 + NT, *R = t1 + NT,
       *Rd = R + nherm(L), *Ws = Rd + dense.N, *gk = Ws + size_t(NH) * NKC, *ck = gk + maxprim;
    aux_lanes<LC>(aux, chunks, ch, aux_pure, sc, nlane, C, gk, ck);

    const int pa0 = bs.first_prim(sa), pb0 = bs.first_prim(sb);
    bool first = true;
    for (int pa = pa0; pa < pa0 + bs.nprim(sa); ++pa)
      for (int pb = pb0; pb < pb0 + bs.nprim(sb); ++pb) {
        const double a = bs.exponent(pa), b = bs.exponent(pb);
        const double p = a + b, ip_ = 1.0 / p;
        const double mu = a * b * ip_ * AB2;
        if (mu > 42.0)
          continue;
        const double Kab = bs.coefficient(pa) * bs.coefficient(pb) * std::exp(-mu);
        double P[3];
        HermiteE1D<LAB, 0, double> E[3];
        for (int d = 0; d < 3; ++d) {
          P[d] = (a * A[d] + b * B[d]) * ip_;
          E[d].compute(0.5 * ip_, P[d] - A[d], 0.0);
        }
        const double base = two_pi_5_2 * Kab * ip_;
        for (int k = 0; k < maxprim; ++k) {
          const vd g = gk[k], sr = simd::rsqrt(p + g), inv_pg = sr * sr;
          const vd alpha = p * g * inv_pg;
          const vd pref = base * ck[k] * sr;
          hermite_coulomb<L, vd>(boys_table, alpha, P[0] - C[0], P[1] - C[1], P[2] - C[2], R,
                                 omega2);
          for (int h = 0; h < nherm(L); ++h)
            Rd[dense.d[h]] = R[h];
          if (aux_pure) {
            aux_step<LC, NH, L>(Wc, Rd, pref, nullptr, k == 0);
          } else {
            HermiteE1C<LC, vd> e;
            e.compute(0.5 / g);
            aux_step<LC, NH, L>(Wc, Rd, pref, &e, k == 0);
          }
        }
        if (aux_pure) {
          // the aux shell functions now: the bra step and transfer run on
          // 2 LC + 1 columns
          aux_to_shell_functions<LC, NH>(Wc, Ws);
          bra_step<LAB, LA, LAB, NKS>(acc, Ws, E, 1.0, first);
        } else {
          bra_step<LAB, LA, LAB, NKC>(acc, Wc, E, 1.0, first);
        }
        first = false;
      }
    if (first) {
      const int fa = bs.first_bf(sa), fb = bs.first_bf(sb);
      const int nkf = nbf_shell(LC, aux_pure);
      const int na = nbf_shell(LA, pure), nb = nbf_shell(LB, pure);
      for (int f = 0; f < nkf; ++f)
        for (int l = 0; l < nlane; ++l) {
          const int c = aux.first_bf(sc[l]) + f;
          for (int j = 0; j < nb; ++j)
            for (int i = 0; i < na; ++i)
              if (packed.data())
                packed(pair_offset(ip) + i + na * j, c - col0) = 0.0;
              else {
                out(fa + i, fb + j, c) = 0.0;
                out(fb + j, fa + i, c) = 0.0;
              }
        }
      return;
    }
    if (aux_pure)
      hrr_ct<LA, LB, NKS, NKS, 1, NKS, 1, double>(AB, acc, h2, t0, t1);
    else
      hrr_ct<LA, LB, NKC, NKC, 1, NKC, 1, double>(AB, acc, h2, t0, t1);

    const int fa = bs.first_bf(sa), fb = bs.first_bf(sb);
    const int nkf = nbf_shell(LC, aux_pure);
    const int na = nbf_shell(LA, pure);
    vd *col = ck + maxprim; // [nkf][NAB]
    for (int ab = 0; ab < NAB; ++ab)
      for (int k = 0; k < nkf; ++k)
        col[size_t(k) * NAB + ab] = h2[size_t(ab) * nkf + k];
    for (int f = 0; f < nkf; ++f)
      transform_pair<LA, LB, vd>(pure, col + size_t(f) * NAB, [&](int i, int j, vd v) {
        for (int l = 0; l < nlane; ++l) {
          const int c = aux.first_bf(sc[l]) + f;
          if (packed.data())
            packed(pair_offset(ip) + i + na * j, c - col0) = v[l];
          else {
            out(fa + i, fb + j, c) = v[l];
            out(fb + j, fa + i, c) = v[l];
          }
        }
      });
  }
};

} // namespace kint::detail

namespace kint::detail {

// Nuclear attraction on the host: per primitive pair the charges enter only
// through sum_C q_C R_tuv(P - C), accumulated W charges at a time; the bra
// Hermite contraction then runs once per primitive pair.
template <int LA, int LB> struct NuclearSimdKernel {
  static constexpr int W = simd::W;
  static constexpr int NCA = ncart(LA), NCB = ncart(LB), L = LA + LB;

  Basis::Device bs;
  Kokkos::View<const int *[2], MemSpace> pairs;
  Kokkos::View<const double *[4], MemSpace> charges; // q, x, y, z
  const double *boys_table;
  Matrix out;
  bool pure;

  void operator()(const int ip) const {
    const int sa = pairs(ip, 0), sb = pairs(ip, 1);
    const double A[3] = {bs.center(sa, 0), bs.center(sa, 1), bs.center(sa, 2)};
    const double B[3] = {bs.center(sb, 0), bs.center(sb, 1), bs.center(sb, 2)};
    const double AB2 = (A[0] - B[0]) * (A[0] - B[0]) + (A[1] - B[1]) * (A[1] - B[1]) +
                       (A[2] - B[2]) * (A[2] - B[2]);
    const int nq = int(charges.extent(0));
    double acc[NCA * NCB] = {};
    const int pa0 = bs.first_prim(sa), pb0 = bs.first_prim(sb);
    for (int pa = pa0; pa < pa0 + bs.nprim(sa); ++pa)
      for (int pb = pb0; pb < pb0 + bs.nprim(sb); ++pb) {
        const double a = bs.exponent(pa), b = bs.exponent(pb);
        const double p = a + b, ip_ = 1.0 / p;
        const double K = bs.coefficient(pa) * bs.coefficient(pb) * std::exp(-a * b * ip_ * AB2);
        double P[3];
        for (int d = 0; d < 3; ++d)
          P[d] = (a * A[d] + b * B[d]) * ip_;
        vd Rs[nherm(L)];
        for (int h = 0; h < nherm(L); ++h)
          Rs[h] = vd(0.0);
        for (int c0 = 0; c0 < nq; c0 += W) {
          vd q(0.0), X(0.0), Y(0.0), Z(0.0);
          for (int l = 0; l < W && c0 + l < nq; ++l) {
            q.set(l, charges(c0 + l, 0));
            X.set(l, P[0] - charges(c0 + l, 1));
            Y.set(l, P[1] - charges(c0 + l, 2));
            Z.set(l, P[2] - charges(c0 + l, 3));
          }
          vd R[nherm(L)];
          hermite_coulomb<L, vd>(boys_table, vd(p), X, Y, Z, R);
          for (int h = 0; h < nherm(L); ++h)
            Rs[h] += q * R[h];
        }
        double r[nherm(L)];
        for (int h = 0; h < nherm(L); ++h) {
          double s = 0.0;
          for (int l = 0; l < W; ++l)
            s += Rs[h][l];
          r[h] = s;
        }
        const double pref = -2.0 * pi * ip_ * K;
        HermiteE1D<LA, LB, double> E[3];
        for (int d = 0; d < 3; ++d)
          E[d].compute(0.5 * ip_, P[d] - A[d], P[d] - B[d]);
        for (int ia = 0; ia < NCA; ++ia) {
          const auto i = cart_powers(LA, ia);
          for (int ib = 0; ib < NCB; ++ib) {
            const auto j = cart_powers(LB, ib);
            double s = 0.0;
            for (int t = 0; t <= i.x + j.x; ++t)
              for (int u = 0; u <= i.y + j.y; ++u) {
                const double etu = E[0](i.x, j.x, t) * E[1](i.y, j.y, u);
                for (int v = 0; v <= i.z + j.z; ++v)
                  s += etu * E[2](i.z, j.z, v) * r[hermite_index(t, u, v)];
              }
            acc[ia * NCB + ib] += pref * s;
          }
        }
      }
    const int fa = bs.first_bf(sa), fb = bs.first_bf(sb);
    transform_pair<LA, LB>(pure, acc, [&](int i, int j, double v) {
      out(fa + i, fb + j) = v;
      out(fb + j, fa + i) = v;
    });
  }
};

} // namespace kint::detail

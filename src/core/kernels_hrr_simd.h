#pragma once
// Host SIMD building blocks shared by the four- and three-centre kernels:
// Hermite index shifts, register blocking, the horizontal recurrence and its
// adjoint over W lanes, and the per-thread scratch arena.
#include "core/kernels_common.h"
#include <cstring>
#include <kint/core/simd_special.h>
#include <memory>

namespace kint::detail {

using simd::vd;

// S.s[k][h] = hermite_index(h + k) for Hermite triples h (t+u+v <= LAB) and
// k (<= LCD).
template <int LAB, int LCD> struct HermiteShift {
  int s[nherm(LCD)][nherm(LAB)]{};
  constexpr HermiteShift() {
    for (int a = 0; a <= LCD; ++a)
      for (int b = 0; a + b <= LCD; ++b)
        for (int c = 0; a + b + c <= LCD; ++c)
          for (int t = 0; t <= LAB; ++t)
            for (int u = 0; t + u <= LAB; ++u)
              for (int v = 0; t + u + v <= LAB; ++v)
                s[hermite_index(a, b, c)][hermite_index(t, u, v)] =
                    hermite_index(t + a, u + b, v + c);
  }
};

// Largest divisor of n not above 20: the register block over n accumulators.
constexpr int reg_block(int n) {
  for (int b = n < 20 ? n : 20; b > 1; --b)
    if (n % b == 0)
      return b;
  return 1;
}

// f(k0, size) over [0, N) in register blocks of at most B: compile-time k0
// for small N (<= 2 B), loop over full blocks of compile-time size B for large
// N so high-L kernels (NH up to 220) do not expand 10-14 copies of inner loops.
template <int N, int B, typename F> inline void reg_blocks_ct(F &&f) {
  if constexpr (N <= 2 * B) {
    constexpr int nb = (N + B - 1) / B;
    [&]<int... K>(std::integer_sequence<int, K...>) {
      (f(std::integral_constant<int, K * B>{},
         std::integral_constant<int, (K * B + B <= N ? B : N - K * B)>{}),
       ...);
    }(std::make_integer_sequence<int, nb>{});
  } else {
    constexpr int nfull = N / B, rem = N % B;
    for (int k0 = 0; k0 < nfull * B; k0 += B)
      f(k0, std::integral_constant<int, B>{});
    if constexpr (rem > 0)
      f(nfull * B, std::integral_constant<int, rem>{});
  }
}

// Hermite triples of t + u + v <= L in a dense (L+1)^3 array, so a shift by
// (t, u, v) is a constant offset: dense(t, u, v) = (t (L+1) + u) (L+1) + v.
template <int L> struct HermiteDense {
  static constexpr int S = L + 1, N = S * S * S;
  int d[nherm(L)]{};
  constexpr HermiteDense() {
    for (int t = 0; t <= L; ++t)
      for (int u = 0; t + u <= L; ++u)
        for (int v = 0; t + u + v <= L; ++v)
          d[hermite_index(t, u, v)] = (t * S + u) * S + v;
  }
};

// f(k0, size) over [0, N) in register blocks of at most B, the sizes as
// compile-time constants: N / B full blocks, then the remainder.
template <int N, int B, typename F> inline void reg_blocks(F &&f) {
  constexpr int nfull = N / B, rem = N % B;
  for (int k0 = 0; k0 < nfull * B; k0 += B)
    f(k0, std::integral_constant<int, B>{});
  if constexpr (rem > 0)
    f(nfull * B, std::integral_constant<int, rem>{});
}

// Largest intermediate level of the transfer relation from (e0| (e = la..
// la+lb) to (ab|: max over 0 < j < lb of sum_i ncart(i) ncart(j).
constexpr size_t hrr_level_max(int la, int lb) {
  size_t m = 0;
  for (int j = 1; j < lb; ++j) {
    size_t s = 0;
    for (int i = la; i <= la + lb - j; ++i)
      s += size_t(ncart(i)) * ncart(j);
    m = s > m ? s : m;
  }
  return m;
}

// The transfer relation from (e0| (e over the Cartesians of l = LA..LA+LB,
// row nherm(l-1) - nherm(LA-1) + cart_index) to (ab| (row ia * ncart(LB) +
// ib), as a table of steps
//   row dst of level j = row s1 + AB_d row s0, both of level j - 1
// where level j holds (i, b) for i = LA..LA+LB-j, |b| = j, at row
// (nherm(i-1) - nherm(LA-1) + ia) * ncart(j) + ib, and level LB is (ab|.
constexpr int hrr_steps(int la, int lb) {
  int n = 0;
  for (int j = 1; j <= lb; ++j)
    for (int i = la; i <= la + lb - j; ++i)
      n += ncart(i) * ncart(j);
  return n;
}

template <int LA, int LB> struct HrrTable {
  static constexpr int N = hrr_steps(LA, LB) > 0 ? hrr_steps(LA, LB) : 1;
  int level_end[LB + 1]{};
  int dst[N]{}, s1[N]{}, s0[N]{};
  signed char d[N]{};
  constexpr HrrTable() {
    int k = 0;
    for (int j = 1; j <= LB; ++j) {
      const int ncj = ncart(j), ncp = ncart(j - 1);
      for (int i = LA; i <= LA + LB - j; ++i) {
        const int oi = nherm(i - 1) - nherm(LA - 1), oi1 = nherm(i) - nherm(LA - 1);
        for (int ib = 0; ib < ncj; ++ib) {
          const auto b = cart_powers(j, ib);
          const int dd = b.x > 0 ? 0 : (b.y > 0 ? 1 : 2);
          const int ibp = cart_index(b.x - (dd == 0), b.y - (dd == 1), b.z - (dd == 2));
          for (int ia = 0; ia < ncart(i); ++ia, ++k) {
            const auto x = cart_powers(i, ia);
            const int ia1 = cart_index(x.x + (dd == 0), x.y + (dd == 1), x.z + (dd == 2));
            s1[k] = (oi1 + ia1) * ncp + ibp;
            s0[k] = (oi + ia) * ncp + ibp;
            dst[k] = j == LB ? ia * ncart(LB) + ib : (oi + ia) * ncj + ib;
            d[k] = static_cast<signed char>(dd);
          }
        }
      }
      level_end[j] = k;
    }
  }
};

// Columns per pass of the transfer relation: a block's rows, all levels,
// stay in L1.
inline constexpr int hrr_cols = 1;

// Applies HrrTable<LA, LB> on ncol columns: element (row, col) of in at
// in[row * irs + col * ics], of out likewise; t0, t1 hold
// hrr_level_max(LA, LB) * hrr_cols. Every level runs on hrr_cols columns
// before the next block.
template <int LA, int LB, typename S>
inline void hrr(const S *AB, int ncol, const vd *in, size_t irs, size_t ics, vd *out, size_t ors,
                size_t ocs, vd *t0, vd *t1) {
  if constexpr (LB == 0) {
    for (int r = 0; r < ncart(LA); ++r)
      for (int c = 0; c < ncol; ++c)
        out[r * ors + c * ocs] = in[r * irs + c * ics];
  } else {
    static constexpr HrrTable<LA, LB> tab{};
    constexpr int CB = hrr_cols;
    S ab3[3] = {AB[0], AB[1], AB[2]};
    auto pass = [&](const int c0, auto nb) {
      constexpr int NB = decltype(nb)::value;
      const vd *src = in + c0 * ics;
      size_t srs = irs, scs = ics;
      vd *bufs[2] = {t0, t1};
      int k = 0;
      for (int j = 1; j <= LB; ++j) {
        const bool last = j == LB;
        vd *dst = last ? out + c0 * ocs : bufs[j & 1];
        const size_t drs = last ? ors : size_t(NB), dcs = last ? ocs : 1;
        for (; k < tab.level_end[j]; ++k) {
          const S ab = ab3[tab.d[k]];
          const vd *x1 = src + tab.s1[k] * srs, *x0 = src + tab.s0[k] * srs;
          vd *o = dst + tab.dst[k] * drs;
#pragma GCC unroll 4
          for (int c = 0; c < NB; ++c)
            o[c * dcs] = x1[c * scs] + ab * x0[c * scs];
        }
        src = dst;
        srs = drs;
        scs = dcs;
      }
    };
    int c0 = 0;
    for (; c0 + CB <= ncol; c0 += CB)
      pass(c0, std::integral_constant<int, CB>{});
    for (; c0 < ncol; ++c0)
      pass(c0, std::integral_constant<int, 1>{});
  }
}

// hrr with every stride a compile-time constant and every step unrolled:
// element (row, col) of in at in[row * IRS + col * ICS], of out likewise;
// ncol columns in blocks of hrr_cols; t0, t1 hold hrr_level_max(LA, LB) *
// hrr_cols.
template <int LA, int LB, int J, int NB, size_t SRS, size_t SCS, size_t ORS, size_t OCS, typename S>
inline void hrr_level(const S *ab, const vd *src, vd *out, vd *t0, vd *t1) {
  static constexpr HrrTable<LA, LB> tab{};
  constexpr bool last = J == LB;
  vd *dst = last ? out : ((J & 1) ? t1 : t0);
  constexpr size_t DRS = last ? ORS : size_t(NB), DCS = last ? OCS : 1;
  constexpr int k0 = J == 1 ? 0 : tab.level_end[J - 1], k1 = tab.level_end[J];
  [&]<int... K>(std::integer_sequence<int, K...>) {
    (
        [&] {
          constexpr int k = k0 + K;
          const S a = ab[tab.d[k]];
#pragma GCC unroll 8
          for (int c = 0; c < NB; ++c)
            dst[tab.dst[k] * DRS + c * DCS] =
                src[tab.s1[k] * SRS + c * SCS] + a * src[tab.s0[k] * SRS + c * SCS];
        }(),
        ...);
  }(std::make_integer_sequence<int, k1 - k0>{});
  if constexpr (!last)
    hrr_level<LA, LB, J + 1, NB, size_t(NB), 1, ORS, OCS, S>(ab, dst, out, t0, t1);
}

template <int LA, int LB, int NCOL, size_t IRS, size_t ICS, size_t ORS, size_t OCS, typename S>
inline void hrr_ct(const S *AB, const vd *in, vd *out, vd *t0, vd *t1) {
  if constexpr (LB == 0) {
    for (int r = 0; r < ncart(LA); ++r)
      for (int c = 0; c < NCOL; ++c)
        out[r * ORS + c * OCS] = in[r * IRS + c * ICS];
  } else if constexpr (HrrTable<LA, LB>::N > 64) {
    // High-L transfers (up to 1,705 steps for (5,4)) overflow I-cache and
    // dominate GCC compile time if fully expanded via integer_sequence.
    hrr<LA, LB, S>(AB, NCOL, in, IRS, ICS, out, ORS, OCS, t0, t1);
  } else {
    constexpr int CB = hrr_cols;
    const S ab[3] = {AB[0], AB[1], AB[2]};
    int c0 = 0;
    for (; c0 + CB <= NCOL; c0 += CB)
      hrr_level<LA, LB, 1, CB, IRS, ICS, ORS, OCS, S>(ab, in + c0 * ICS, out + c0 * OCS, t0, t1);
    if constexpr (NCOL % CB != 0)
      for (; c0 < NCOL; ++c0)
        hrr_level<LA, LB, 1, 1, IRS, ICS, ORS, OCS, S>(ab, in + c0 * ICS, out + c0 * OCS, t0, t1);
  }
}

// Rows of level j of the transfer relation from (e0| (LA..LA+LB) to (ab|:
// level 0 the (e0| rows, level LB the (ab| ones.
constexpr int hrr_level_rows(int la, int lb, int j) {
  int s = 0;
  for (int i = la; i <= la + lb - j; ++i)
    s += ncart(i) * ncart(j);
  return s;
}

// The adjoint of hrr_ct: from the gradient with respect to (ab| (in) to the
// one with respect to (e0| (out), column by column, levels in reverse.
template <int LA, int LB, int J, size_t GRS, size_t ORS, typename S>
inline void hrr_adj_level(const S *ab, const vd *g, vd *out, vd *t0, vd *t1) {
  static constexpr HrrTable<LA, LB> tab{};
  constexpr bool to_out = J == 1;
  vd *dst = to_out ? out : (((J - 1) & 1) ? t1 : t0);
  constexpr size_t DRS = to_out ? ORS : 1;
  constexpr int nrow = hrr_level_rows(LA, LB, J - 1);
  for (int r = 0; r < nrow; ++r)
    dst[r * DRS] = vd(0.0);
  constexpr int k0 = J == 1 ? 0 : tab.level_end[J - 1], k1 = tab.level_end[J];
  [&]<int... K>(std::integer_sequence<int, K...>) {
    (
        [&] {
          constexpr int k = k0 + K;
          const vd gd = g[tab.dst[k] * GRS];
          dst[tab.s1[k] * DRS] += gd;
          dst[tab.s0[k] * DRS] += ab[tab.d[k]] * gd;
        }(),
        ...);
  }(std::make_integer_sequence<int, k1 - k0>{});
  if constexpr (!to_out)
    hrr_adj_level<LA, LB, J - 1, 1, ORS, S>(ab, dst, out, t0, t1);
}

template <int LA, int LB, int NCOL, size_t IRS, size_t ICS, size_t ORS, size_t OCS, typename S>
inline void hrr_adj_ct(const S *AB, const vd *in, vd *out, vd *t0, vd *t1) {
  if constexpr (LB == 0) {
    for (int r = 0; r < ncart(LA); ++r)
      for (int c = 0; c < NCOL; ++c)
        out[r * ORS + c * OCS] = in[r * IRS + c * ICS];
  } else if constexpr (HrrTable<LA, LB>::N > 64) {
    static constexpr HrrTable<LA, LB> tab{};
    const S ab[3] = {AB[0], AB[1], AB[2]};
    vd *bufs[2] = {t0, t1};
    for (int c = 0; c < NCOL; ++c) {
      const vd *g = in + c * ICS;
      size_t grs = IRS;
      for (int j = LB; j >= 1; --j) {
        const bool to_out = j == 1;
        vd *dst = to_out ? out + c * OCS : bufs[(j - 1) & 1];
        const size_t drs = to_out ? ORS : 1;
        const int nrow = hrr_level_rows(LA, LB, j - 1);
        for (int r = 0; r < nrow; ++r)
          dst[r * drs] = vd(0.0);
        const int k0 = j == 1 ? 0 : tab.level_end[j - 1], k1 = tab.level_end[j];
        for (int k = k0; k < k1; ++k) {
          const vd gd = g[tab.dst[k] * grs];
          dst[tab.s1[k] * drs] += gd;
          dst[tab.s0[k] * drs] += ab[tab.d[k]] * gd;
        }
        g = dst;
        grs = drs;
      }
    }
  } else {
    const S ab[3] = {AB[0], AB[1], AB[2]};
    for (int c = 0; c < NCOL; ++c)
      hrr_adj_level<LA, LB, LB, IRS, ORS, S>(ab, in + c * ICS, out + c * OCS, t0, t1);
  }
}

// Cartesian index of l's component k raised (by = 1) or lowered (by = -1)
// along d, -1 when that power would be negative; and the power itself.
template <int L> struct CartShift {
  int up[ncart(L) > 0 ? ncart(L) : 1][3]{}, dn[ncart(L) > 0 ? ncart(L) : 1][3]{},
      pw[ncart(L) > 0 ? ncart(L) : 1][3]{};
  constexpr CartShift() {
    for (int k = 0; k < ncart(L); ++k) {
      const auto c = cart_powers(L, k);
      const int p[3] = {c.x, c.y, c.z};
      for (int d = 0; d < 3; ++d) {
        int q[3] = {p[0], p[1], p[2]};
        q[d] += 1;
        up[k][d] = cart_index(q[0], q[1], q[2]);
        q[d] -= 2;
        dn[k][d] = q[d] < 0 ? -1 : cart_index(q[0], q[1], q[2]);
        pw[k][d] = p[d];
      }
    }
  }
};

// This thread's scratch for the four-centre kernels, at least n vectors,
// shared by every class and left uninitialised: it grows only when a class
// needs more than any before it on this thread.
inline vd *eri_arena(size_t n) {
  static thread_local std::unique_ptr<vd[]> buf;
  static thread_local size_t cap = 0;
  if (cap < n) {
    buf.reset(new vd[n]);
    cap = n;
  }
  return buf.get();
}

inline vd load_lanes(const double *p) {
  vd v;
  std::memcpy(&v.v, p, sizeof v.v);
  return v;
}

} // namespace kint::detail

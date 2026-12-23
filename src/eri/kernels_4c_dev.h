#pragma once
// The four-centre device kernels (method in eri_dev.h): included only
// by the per-class instance TUs, through eri_grad_dev_impl.h, so host code
// that launches them does not recompile when they change.
#include "core/hermite_coulomb.h"
#include "core/kernels_common.h"
#include "eri/eri_dev.h"
#include "eri/mfma.h"
#ifndef KINT_ERI_THREAD_MAX
#define KINT_ERI_THREAD_MAX 200
#endif

namespace kint::detail {

// A thread per (primitive pair, Hermite column): E in the shells' functions.
template <int LA, int LB> struct EriTablesKernel {
  static constexpr int LAB = LA + LB, NCA = ncart(LA), NCB = ncart(LB), NAB = NCA * NCB;
  static constexpr bool XB = LB < LA;
  static constexpr int LX = XB ? LB : LA;
  static constexpr int NHB = nherm(LAB), NHK = LX > 0 ? nherm(LAB - 1) : 0;
  static constexpr int NCOL = NHB + 3 * NHK, TS = eri_etab_size(LA, LB);
  const double *prim;
  double *tab;
  bool pure, pure_b; // pure_b false for a unit s function

  KINT_FN void operator()(const int64_t w) const {
    const int q = int(w / NCOL), col = int(w % NCOL);
    const double *pr = prim + 14 * size_t(q);
    int d = -1, h = col;
    if (col >= NHB) {
      d = (col - NHB) / (NHK > 0 ? NHK : 1);
      h = (col - NHB) % (NHK > 0 ? NHK : 1);
    }
    int tt[3];
    hermite_tuv(h, tt[0], tt[1], tt[2]);
    HermiteE1D<LA, LB, double> E[3];
    for (int x = 0; x < 3; ++x)
      E[x].compute(pr[11], pr[5 + x], pr[8 + x]);
    double cart[NAB];
    for (int ca = 0; ca < NCA; ++ca) {
      const auto pa = cart_powers(LA, ca);
      for (int cb = 0; cb < NCB; ++cb) {
        const auto pb = cart_powers(LB, cb);
        int i[3] = {pa.x, pa.y, pa.z}, j[3] = {pb.x, pb.y, pb.z};
        double wgt = 1.0;
        if (d >= 0) {
          int &p = XB ? j[d] : i[d];
          wgt = p;
          if (p > 0)
            --p;
        }
        double v = wgt;
        for (int x = 0; x < 3; ++x)
          v *= tt[x] <= i[x] + j[x] ? E[x](i[x], j[x], tt[x]) : 0.0;
        cart[ca * NCB + cb] = v;
      }
    }
    // to the shells' functions, [fa][fb]
    const int nfb = nbf_shell(LB, pure_b);
    double tmp[NCA * NCB];
    for (int ca = 0; ca < NCA; ++ca)
      to_shell_functions<LB>(
          pure_b, [&](int cb) { return cart[ca * NCB + cb]; },
          [&](int f, double v) { tmp[ca * nfb + f] = v; });
    double *o = tab + size_t(q) * TS;
    for (int f = 0; f < nfb; ++f)
      to_shell_functions<LA>(
          pure, [&](int ca) { return tmp[ca * nfb + f]; },
          [&](int g, double v) {
            const int ab = g * nfb + f;
            if (d < 0)
              o[ab * NHB + h] = v;
            else
              o[NAB * NHB + (d * NAB + ab) * NHK + h] = v;
          });
  }
};

// Real: the arithmetic of the integrals and their contraction, with
// primitive rows, E tables and densities in it (float for the
// mixed-precision tail); a quartet's sums are added to double.
template <int LA, int LB, int LC, int LD, typename Real = double> struct EriGradDevKernel {
  static constexpr bool F32 = std::is_same_v<Real, float>;
  static constexpr int PS = F32 ? 18 : 14; // primitive row stride
  static constexpr int LAB = LA + LB, LCD = LC + LD, L = LAB + LCD;
  static constexpr int NAB = ncart(LA) * ncart(LB), NCDc = ncart(LC) * ncart(LD);
  static constexpr bool XB = LB < LA;
  static constexpr int LX = XB ? LB : LA;
  static constexpr bool HAS_K = LX > 0;
  static constexpr int NHB = nherm(LAB), NHK = HAS_K ? nherm(LAB - 1) : 0;
  static constexpr int NHC = nherm(LCD), NHY = nherm(LAB + 1), NHR = nherm(L + 1);
  static constexpr int TSB = eri_etab_size(LA, LB), TSC = eri_etab_size(LC, LD);
  // Two orders of the contraction, per primitive quartet:
  //  Y:  Y = Ec R, then Gb.Y          ~ NHY NCD NHC
  //  GH: Gh = Eb^T (Ec Gamma), then Gh.R  ~ (NHB + 3 NHK) NHC NAB
  // (Ec Gamma per ket primitive, Eb^T Gamma per bra primitive: amortised)
  static constexpr long COST_Y = long(NHY) * NCDc * NHC + 10L * NHB * NCDc;
  static constexpr long COST_GH = long(NHB + 3 * NHK) * NHC * (NAB + 4);
  static constexpr bool GH = COST_GH < COST_Y;
  // per quartet, Y: Gamma, Gb, Kb, R, Y; GH: Gamma, Gc, Gh, Kh, R
  static constexpr int O_G = 0, O_GB = O_G + NAB * NCDc,
                       O_KB = O_GB + (GH ? NHC * NAB : NHB * NCDc),
                       O_R = O_KB + (GH ? (NHB + 3 * NHK) * NHC : 3 * NHK * NCDc);
  // a thread per quartet (state in its own local memory, R packed) while it
  // is small, else a team (state in team scratch)
  static constexpr bool THREAD = O_R + NHR + (GH ? 0 : NHY * NCDc) <= KINT_ERI_THREAD_MAX;
  // teams keep R dense, R(T,U,V) at (T DS + U) DS + V, so R_(t+tau) is a
  // thread's base for t plus a constant offset for tau
  // (when its blocks, ~16 KB, keep the scratch in level 0).
  static constexpr int DS = L + 2, ND = DS * DS * DS;
  static constexpr int RBD =
      16384 / int(ND * sizeof(Real)) < 16
          ? (16384 / int(ND * sizeof(Real)) > 1 ? 16384 / int(ND * sizeof(Real)) : 1)
          : 16;
  // Only the Y order with ket degree >= 2 gains: below that the sums over
  // tau are too short to repay the scatter and the larger scratch.
  static constexpr bool DENSE = !THREAD && !GH && LCD >= 2 && O_R + ND * RBD + NHY * NCDc <= 6000;
  static constexpr int NHRS = DENSE ? ND : NHR; // R block stride
  static constexpr int O_Y = O_R + NHRS, SIZE0 = O_Y + (GH ? 0 : NHY * NCDc);
  // R for up to RB primitive quartets at once, a thread each (teams)
  static constexpr int RB = THREAD ? 1 : DENSE ? RBD : (NHR <= 512 ? 16 : 8);
  static constexpr int SIZE = SIZE0 + (RB - 1) * NHRS;
  static constexpr int O_RX = SIZE0; // R of quartets 1.. of a block
  // teams: the (t, u, v) table of the Hermite indices they decode, after
  // the scratch, so a decode is a local read
  static constexpr int NTUV = NHY > NHC ? NHY : NHC;
  static constexpr int TUVR = int((NTUV * sizeof(int) + sizeof(Real) - 1) / sizeof(Real));
  static constexpr bool LEVEL1 = !THREAD && SIZE + TUVR > 6000;
  // The scratch decides how many teams share a compute unit, and latency
  // wants about four wavefronts on each: a team gets as many as its share of
  // the unit's scratch memory, up to four.
  static constexpr int WAVES =
      int((4 * (SIZE + TUVR) * sizeof(Real) + team_scratch_per_cu - 1) / team_scratch_per_cu);
  static constexpr int TEAM = THREAD ? 32 : 64 * (WAVES < 1 ? 1 : WAVES > 4 ? 4 : WAVES);
  // teams: their products on the matrix cores where there are some
  static constexpr bool MMA = has_mfma && !THREAD;
  static_assert(!MMA || TEAM % 64 == 0, "matrix-core teams are whole wavefronts");

  EriDevArgs k;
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
  KINT_FN const Real *dj() const {
    if constexpr (F32)
      return k.DJf;
    else
      return k.DJ;
  }
  KINT_FN const Real *dk(int m) const {
    if constexpr (F32)
      return k.DKf[m];
    else
      return k.DK[m];
  }
  using Team = Kokkos::TeamPolicy<ExecSpace>::member_type;
  using Scratch = Kokkos::View<Real *, typename ExecSpace::scratch_memory_space,
                               Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  static size_t scratch_bytes() { return THREAD ? 0 : Scratch::shmem_size(SIZE + TUVR); }

  // the threads working on one quartet: the whole team, or one thread
  struct Ctx {
    const Team *team;
    int rank, size;
    Real *s;
    const int *tv; // the (t, u, v) of each Hermite index, packed as k.tuv
    template <typename F> KINT_FN void loop(int n, F &&f) const {
      for (int i = rank; i < n; i += size)
        f(i);
    }
    KINT_FN void sync() const {
      if (size > 1)
        team->team_barrier();
    }
  };

  static constexpr bool HAS_SCHWARZ = (LA == LC && LB == LD && !F32);
  static constexpr bool HAS_DF_GRAD = (LD == 0);

  KINT_FN void operator()(const Team &team) const {
    const int row = team.league_rank(), ip = row / k.nseg, seg = row % k.nseg;
    int n0 = 0, n = 1; // Schwarz: (ab|ab), the bra against itself
    const bool is_schwarz = HAS_SCHWARZ && k.mode == EriDevMode::Schwarz;
    if (!is_schwarz) {
      // the kets with Q_ab Q_cd >= c: a prefix
      auto prefix = [&](double c) {
        const double need = c / k.bQ[ip];
        int lo = 0, hi = k.nket;
        while (lo < hi) {
          const int m = (lo + hi) / 2;
          if (k.kQ[m] >= need)
            lo = m + 1;
          else
            hi = m;
        }
        return lo;
      };
      n = prefix(k.cut);
      if (k.cut_hi > 0.0)
        n0 = Kokkos::min(n, prefix(k.cut_hi));
    }
    const int per = (n - n0 + k.nseg - 1) / k.nseg;
    const int q0 = n0 + seg * per, q1 = Kokkos::min(n, q0 + per);
    // d/dX, d/dA + d/dB, energy; then the quartet's d/dA + d/dB
    double acc[10] = {};
    double *kt = HAS_DF_GRAD ? k.kt : nullptr;
    if constexpr (THREAD) {
      Real s[SIZE];
      const Ctx c{&team, 0, 1, s, k.tuv};
      // fewer kets than threads (gradients, no per-quartet output): each
      // ket's bra primitives split over team_size / nq threads. One single
      // quartet() call site avoids duplicating its 8-way unrolled body.
      const int nq = q1 - q0, nt = team.team_size(), t = team.team_rank();
      const bool do_split = !is_schwarz && !kt && nq > 0 && nq < nt;
      const int split = do_split ? nt / nq : 1;
      const int qa_r = do_split ? t / nq : 0;
      if (!do_split || t < nq * split) {
        const int start = do_split ? q0 + t % nq : q0 + t;
        const int end = do_split ? start + 1 : q1;
        for (int q = start; q < end; q += nt) {
          quartet(c, ip, is_schwarz ? ip : q, acc, -1, qa_r, split);
          if constexpr (HAS_DF_GRAD) {
            if (kt)
              for (int d = 0; d < 3; ++d) {
                kt[(size_t(ip) * k.nket + q) * 3 + d] = acc[7 + d];
                acc[7 + d] = 0.0;
              }
          }
        }
      }
    } else {
      Scratch sm(team.team_scratch(LEVEL1 ? 1 : 0), SIZE + TUVR);
      int *tv = reinterpret_cast<int *>(sm.data() + SIZE);
      for (int h = team.team_rank(); h < NTUV; h += team.team_size())
        tv[h] = k.tuv[h];
      team.team_barrier();
      const Ctx c{&team, team.team_rank(), team.team_size(), sm.data(), tv};
      // gradients: R for a run of kets at once, unless one alone overflows
      // the slots
      int qe = q0, slot = 0;
      for (int q = q0; q < q1; ++q) {
        if (!is_schwarz && q == qe) {
          qe = coulomb_kets(c, ip, q, q1);
          slot = 0;
          if (qe == q) {
            qe = q + 1;
            slot = -1;
          }
        }
        quartet(c, ip, is_schwarz ? ip : q, acc, slot);
        if (slot >= 0)
          slot += (k.bpo[ip + 1] - k.bpo[ip]) * (k.kpo[q + 1] - k.kpo[q]);
        if constexpr (HAS_DF_GRAD) {
          if (kt)
            for (int d = 0; d < 3; ++d) {
              double v = acc[7 + d];
              team.team_reduce(Kokkos::Sum<double>(v));
              if (team.team_rank() == 0)
                kt[(size_t(ip) * k.nket + q) * 3 + d] = v;
              acc[7 + d] = 0.0;
            }
        }
      }
    }
    if constexpr (HAS_SCHWARZ) {
      if (is_schwarz) {
        double m = acc[0];
        team.team_reduce(Kokkos::Max<double>(m));
        if (team.team_rank() == 0)
          k.rows(row, 0) = m;
        return;
      }
    }
    for (int d = 0; d < 7; ++d) {
      double v = acc[d];
      team.team_reduce(Kokkos::Sum<double>(v));
      if (team.team_rank() == 0)
        k.rows(row, d) = v;
    }
  }

  // Gamma of the quartet in the shells' functions [ab][cd]: from densities
  // with the degeneracy of both pairs; ThreeC: G_abP + G_baP (ket (P s0|);
  // TwoC: G_PQ + G_QP (bra (P s0|, ket (Q s0|)
  template <int N = -1>
  KINT_FN void gamma(const Ctx &c, int sa, int sb, int sc, int sd, int nfb, int nfd, int nfab,
                     int nfcd, Real *G) const {
    if constexpr (HAS_DF_GRAD) {
      if (k.gamma_src != EriGamma::JK) {
        const int fa = k.first_bf[sa], fb = k.first_bf[sb], fc = k.kfirst_bf[sc];
        const size_t ng = size_t(k.ng), nn = ng * ng;
        const bool three = k.gamma_src == EriGamma::ThreeC, both = sa != sb;
        floop<N>(c, nfab * nfcd, [&](int x) {
          const int ab = x / nfcd, cd = x % nfcd;
          const size_t a = fa + ab / nfb, b = fb + ab % nfb, P = fc + cd;
          G[x] = Real(three ? k.G[a + ng * b + nn * P] + (both ? k.G[b + ng * a + nn * P] : 0.0)
                            : k.G[a + ng * P] + k.G[P + ng * a]);
        });
        return;
      }
    }
    const int fa = k.first_bf[sa], fb = k.first_bf[sb], fc = k.first_bf[sc], fd = k.first_bf[sd];
    const double deg = (sa == sb ? 1.0 : 2.0) * (sc == sd ? 1.0 : 2.0);
    const size_t n = size_t(k.nbf);
    floop<N>(c, nfab * nfcd, [&](int x) {
      const int ab = x / nfcd, cd = x % nfcd;
      const int a = fa + ab / nfb, b = fb + ab % nfb, cc = fc + cd / nfd, d = fd + cd % nfd;
      const Real *DJ = dj();
      Real g = Real(0.5 * k.jf) * DJ[a + n * b] * DJ[cc + n * d];
      for (int m = 0; m < k.ndk; ++m) {
        const Real *D = dk(m);
        g -= Real(0.25 * k.kf) * (D[a + n * cc] * D[b + n * d] + D[a + n * d] * D[b + n * cc]);
      }
      G[x] = Real(deg) * g;
    });
  }

  // the gradient sums of one primitive quartet, linear in this thread's
  // partial V0, M, P2, K
  KINT_FN static void finish(const Real *pa, Real pref, Real V0, const Real *M, const Real *P2,
                             const Real *K, Real *acc) {
    const Real p = pa[0], x = pa[XB ? 13 : 12];
    for (int d = 0; d < 3; ++d) {
      const Real xpx = pa[(XB ? 8 : 5) + d];
      const Real sx = pref * (Real(2) * x * (xpx * V0 + M[d]) + x / p * P2[d] - K[d]);
      const Real tot = pref * P2[d];
      acc[d] += XB ? tot - sx : sx;
      acc[3 + d] += tot;
      acc[7 + d] += tot;
    }
    acc[6] += pref * V0;
  }

  // (t, u, v) of Hermite index h, from the table
  KINT_FN static void tuv(const Ctx &c, int h, int &t, int &u, int &v) {
    const int x = c.tv[h];
    t = x & 63;
    u = (x >> 6) & 63;
    v = x >> 12;
  }
  // (-1)^|t|
  KINT_FN static Real sign(int t, int u, int v) { return (t + u + v) & 1 ? Real(-1) : Real(1); }
  // row r of the bra E tables, over the function pairs ab: Eb for r < NHB,
  // then the lowered tables of the three directions
  struct ERow {
    const Real *e;
    int st;
    KINT_FN Real operator()(int ab) const { return e[ab * st]; }
  };
  KINT_FN static ERow erow(const Real *Eb, const Real *Ek, int r) {
    if (r < NHB)
      return {Eb + r, NHB};
    const int d = (r - NHB) / (NHK > 0 ? NHK : 1), h = (r - NHB) % (NHK > 0 ? NHK : 1);
    return {Ek + d * NAB * NHK + h, NHK};
  }
  // f(h, t, u, v) over the Hermite indices of degrees DLO..LMAX, unrolled
  // (h and t, u, v constants)
  template <int LMAX, int DLO, typename F> KINT_FN static void hermite_for(F &&f) {
    int h = nherm(DLO - 1);
#pragma unroll
    for (int deg = DLO; deg <= LMAX; ++deg)
#pragma unroll
      for (int t = deg; t >= 0; --t)
#pragma unroll
        for (int u = deg - t; u >= 0; --u, ++h)
          f(h, t, u, deg - t - u);
  }
  // f(i), i < n: unrolled when the count N is fixed (N >= 0, one thread
  // per quartet), else split over the context's threads
  template <int N, typename F> KINT_FN static void floop(const Ctx &c, int n, F &&f) {
    if constexpr (N >= 0) {
      static_for<N>([&](auto i) { f(int(i)); });
    } else
      c.loop(n, f);
  }

  KINT_FN static Real prefactor(const Real *pa, const Real *pc) {
    if constexpr (F32)
      return Real(two_pi_5_2) * pa[4] * pc[4] * fast_rsqrt(pa[0] + pc[0]);
    else
      return Real(two_pi_5_2) * pa[4] * pc[4] / Kokkos::sqrt(pa[0] + pc[0]);
  }
  // R of the primitive quartet (a, b), at Q - P: as R_tuv(-PQ) =
  // (-1)^(t+u+v) R_tuv(PQ), the ket's sign (-1)^|tau| in
  // sum_tau (-1)^|tau| E_tau R_(t+tau)(PQ) becomes the bra's (-1)^|t|, which
  // the contractions apply where they know t (and the neighbours t +- 1
  // carry the opposite sign)
  KINT_FN void rints(const Real *a, const Real *b, Real *R) const {
    const Real p = a[0], q = b[0];
    const Real *boys;
    Real pq[3];
    for (int d = 0; d < 3; ++d)
      pq[d] = b[1 + d] - a[1 + d];
    if constexpr (F32) {
      boys = k.boys_f32;
      for (int d = 0; d < 3; ++d)
        pq[d] += b[14 + d] - a[14 + d];
    } else
      boys = k.boys;
    if constexpr (DENSE) {
      Real Rp[NHR];
      hermite_coulomb<L + 1, Real>(boys, p * q / (p + q), pq[0], pq[1], pq[2], Rp, k.omega2);
      hermite_for<L + 1, 0>([&](int h, int t, int u, int v) { R[rsum(t, u, v, 0, 0, 0)] = Rp[h]; });
    } else
      hermite_coulomb<L + 1, Real>(boys, p * q / (p + q), pq[0], pq[1], pq[2], R, k.omega2);
  }
  KINT_FN void coulomb(const Ctx &c, const Real *pa, const Real *pc, Real *R) const {
    if (c.rank == 0)
      rints(pa, pc, R);
  }
  // R of the block's j-th quartet
  KINT_FN static Real *rblock(Real *s, int j) {
    return j == 0 ? s + O_R : s + O_RX + (j - 1) * NHRS;
  }
  // where R(t + t2, u + u2, v + v2) is in a block
  KINT_FN static constexpr int rsum(int t, int u, int v, int t2, int u2, int v2) {
    if constexpr (DENSE)
      return (t * DS + u) * DS + v + ((t2 * DS + u2) * DS + v2);
    else
      return hermite_index(t + t2, u + u2, v + v2);
  }
  // R for primitive quartets (pa, pc(j)) or (pa(j), pc), j < nj, a thread each
  KINT_FN void coulomb_block(const Ctx &c, Real *s, const Real *pa, const Real *pc, int nj,
                             bool vary_bra) const {
    c.loop(nj, [&](int j) {
      const Real *a = vary_bra ? pa + PS * size_t(j) : pa;
      const Real *b = vary_bra ? pc : pc + PS * size_t(j);
      rints(a, b, rblock(s, j));
    });
  }

  // (ab|ab) on the diagonal functions, max over them: the Schwarz bound
  KINT_FN void schwarz(const Ctx &c, int ip, double *acc) const {
    Real *G = c.s + O_G, *R = c.s + O_R;
    const int nfab = nbf_shell(LA, k.pure) * nbf_shell(LB, k.pure);
    c.sync();
    c.loop(nfab, [&](int f) { G[f] = 0.0; });
    for (int qa = k.bpo[ip]; qa < k.bpo[ip + 1]; ++qa)
      for (int qc = k.bpo[ip]; qc < k.bpo[ip + 1]; ++qc) {
        const Real *pa = bp() + PS * size_t(qa), *pc = bp() + PS * size_t(qc);
        const Real *Eb = bt() + size_t(qa) * TSB, *Ec = bt() + size_t(qc) * TSB;
        c.sync();
        coulomb(c, pa, pc, R);
        c.sync();
        const Real pref = prefactor(pa, pc);
        c.loop(nfab, [&](int f) {
          double v = 0.0;
          for (int h = 0; h < NHB; ++h) {
            int t, u, w;
            tuv(c, h, t, u, w);
            int hc = 0;
            for (int deg = 0; deg <= LAB; ++deg)
              for (int t2 = deg; t2 >= 0; --t2)
                for (int u2 = deg - t2; u2 >= 0; --u2, ++hc)
                  v += sign(t, u, w) * Eb[f * NHB + h] * Ec[f * NHB + hc] *
                       R[rsum(t, u, w, t2, u2, deg - t2 - u2)];
          }
          G[f] += pref * Real(v);
        });
      }
    c.sync();
    double m = 0.0;
    c.loop(nfab, [&](int f) { m = Kokkos::fmax(m, Kokkos::fabs(double(G[f]))); });
    acc[0] = Kokkos::fmax(acc[0], m);
  }

  // R of every primitive quartet of kets q0 ..: as many whole kets as fit in
  // the RB slots, a thread per primitive quartet; returns the ket past them
  KINT_FN int coulomb_kets(const Ctx &c, int ip, int q0, int q1) const {
    const int nbp = k.bpo[ip + 1] - k.bpo[ip];
    int qe = q0, n = 0;
    while (qe < q1 && n + nbp * (k.kpo[qe + 1] - k.kpo[qe]) <= RB) {
      n += nbp * (k.kpo[qe + 1] - k.kpo[qe]);
      ++qe;
    }
    c.sync(); // the previous quartets are done with the slots
    c.loop(n, [&](int j) {
      int q = q0, r = j;
      while (r >= nbp * (k.kpo[q + 1] - k.kpo[q])) {
        r -= nbp * (k.kpo[q + 1] - k.kpo[q]);
        ++q;
      }
      const int nkp = k.kpo[q + 1] - k.kpo[q];
      rints(bp() + PS * size_t(k.bpo[ip] + r / nkp), kp() + PS * size_t(k.kpo[q] + r % nkp),
            rblock(c.s, j));
    });
    return qe;
  }

  // The gradient sums of quartet (ip, iq), over its bra primitives pa0,
  // pa0 + pstep, ..; with slot >= 0 its R are in the slots from there
  // (coulomb_kets), bra primitive major.
  // The quartet's pure flags and first ket degree as template values (FIX),
  // so every loop count and divisor is a constant; with one thread per
  // quartet the loops also unroll. Only the flags that change a shell's
  // size vary.
  static constexpr bool VB = LA >= 2 || LB >= 2, VK = LC >= 2 || LD >= 2, VD = LD == 0 && LC >= 1;
  KINT_FN void quartet(const Ctx &c, int ip, int iq, double *acc, int slot = -1, int pa0 = 0,
                       int pstep = 1) const {
    if constexpr (HAS_SCHWARZ) {
      if (k.mode == EriDevMode::Schwarz) {
        schwarz(c, ip, acc);
        return;
      }
    }
    // fixed variants: only for THREAD kernels (where U = FIX && THREAD
    // enables full loop unrolling and register-resident scratch); for TEAM
    // kernels every loop is dynamic c.loop anyway, so specialising 4-8 copies
    // only multiplies compile time and binary size.
    if constexpr (THREAD) {
      const bool pb = VB && k.pure, pk = VK && k.kpure, kd = VD && k.ket_deg0 == LC;
      bool done = false;
      if (k.ket_deg0 == 0 || kd)
        static_for<8>([&](auto I) {
          constexpr bool B = I() & 1, K = I() & 2, D = I() & 4;
          if constexpr ((VB || !B) && (VK || !K) && (VD || !D) && (!(VB && VK) || B == K))
            if (pb == B && pk == K && kd == D) {
              quartet_<true, B, K, D>(c, ip, iq, acc, slot, pa0, pstep);
              done = true;
            }
        });
      if (!done)
        quartet_<false, false, false, false>(c, ip, iq, acc, slot, pa0, pstep);
    } else {
      quartet_<false, false, false, false>(c, ip, iq, acc, slot, pa0, pstep);
    }
  }
  template <bool FIX, bool PB, bool PK, bool KD>
  KINT_FN void quartet_(const Ctx &c, int ip, int iq, double *acc, int slot, int pa0,
                        int pstep) const {
    // one thread per quartet: the scratch declared here, so its address
    // space is known and, indexed by constants, it can live in registers
    constexpr bool U = FIX && THREAD;
    Real sl[U ? SIZE : 1];
    Real *s = U ? sl : c.s;
    Real *G = s + O_G, *R = s + O_R;
    const int sa = k.bsa[ip], sb = k.bsb[ip], sc = k.ksa[iq], sd = k.ksb[iq];
    constexpr int FB = nbf_shell(LB, PB), FD = nbf_shell(LD, PK);
    constexpr int FAB = nbf_shell(LA, PB) * FB, FCD = nbf_shell(LC, PK) * FD;
    constexpr int D0 = KD ? LC : 0, H0 = nherm(D0 - 1);
    const int nfb = FIX ? FB : nbf_shell(LB, k.pure), nfd = FIX ? FD : nbf_shell(LD, k.kpure);
    const int nfab = FIX ? FAB : nbf_shell(LA, k.pure) * nfb,
              nfcd = FIX ? FCD : nbf_shell(LC, k.kpure) * nfd;
    c.sync(); // the previous quartet is done with the scratch
    gamma<U ? FAB * FCD : -1>(c, sa, sb, sc, sd, nfb, nfd, nfab, nfcd, G);
    Real qacc[10] = {}; // this quartet's sums, as acc
    const int deg0 = HAS_DF_GRAD ? (FIX ? D0 : k.ket_deg0) : 0;
    const int hc0 = HAS_DF_GRAD ? (FIX ? H0 : nherm(k.ket_deg0 - 1)) : 0;
    // unrolled loop counts, or -1
    constexpr int NGH = U ? (NHB + 3 * NHK) * (NHC - H0) : -1, NKB = U ? (NHB + 3 * NHK) * FCD : -1;
    if constexpr (GH) {
      Real *Gc = s + O_GB, *Gh = s + O_KB;
      for (int qc = k.kpo[iq]; qc < k.kpo[iq + 1]; ++qc) {
        const Real *pc = kp() + PS * size_t(qc);
        const Real *Ec = ktb() + size_t(qc) * TSC;
        c.sync(); // the previous ket primitive is done with Gc
        // Gc[tau][ab] = sum_cd Ec[cd][tau] Gamma[ab][cd]
        auto gc = [&](int ab, int hc) {
          Real g = 0;
          for (int cd = 0; cd < nfcd; ++cd)
            g += Ec[cd * NHC + hc] * G[ab * nfcd + cd];
          Gc[hc * nfab + ab] = g;
        };
        if constexpr (U) {
#pragma unroll
          for (int ab = 0; ab < FAB; ++ab)
#pragma unroll
            for (int hc = H0; hc < NHC; ++hc)
              gc(ab, hc);
        } else if constexpr (MMA)
          team_mma<Real>(
              c.rank, c.size, NHC - hc0, nfab, nfcd, [&](int i) { return ERow{Ec + hc0 + i, NHC}; },
              [&](int cd, int ab) { return G[ab * nfcd + cd]; },
              [&](int i, int ab, Real g) { Gc[(hc0 + i) * nfab + ab] = g; });
        else
          c.loop((NHC - hc0) * nfab, [&](int w) { gc(w % nfab, hc0 + w / nfab); });
        for (int qa = k.bpo[ip] + pa0; qa < k.bpo[ip + 1]; qa += pstep) {
          const Real *pa = bp() + PS * size_t(qa);
          const Real *Eb = bt() + size_t(qa) * TSB, *Ek = Eb + NAB * NHB;
          const int j = (qa - k.bpo[ip]) % RB;
          c.sync(); // Gc is complete; the previous bra primitive is done with Gh, R
          if (slot >= 0)
            R = rblock(s, slot + (qa - k.bpo[ip]) * (k.kpo[iq + 1] - k.kpo[iq]) + (qc - k.kpo[iq]));
          else {
            if (j == 0)
              coulomb_block(c, s, pa, pc, Kokkos::min(int(RB), k.bpo[ip + 1] - qa), true);
            R = rblock(s, j);
          }
          // Gh[t][tau] = sum_ab Eb[ab][t] Gc[tau][ab], then the lowered rows
          if constexpr (MMA)
            team_mma<Real>(
                c.rank, c.size, NHB + 3 * NHK, NHC - hc0, nfab,
                [&](int r) { return erow(Eb, Ek, r); },
                [&](int ab, int j) { return Gc[(hc0 + j) * nfab + ab]; },
                [&](int r, int j, Real g) { Gh[r * NHC + hc0 + j] = g; });
          else
            floop<NGH>(c, (NHB + 3 * NHK) * (NHC - hc0), [&](int w) {
              const int hc = hc0 + w % (NHC - hc0), r = w / (NHC - hc0);
              const ERow e = erow(Eb, Ek, r);
              Real g = 0;
              for (int ab = 0; ab < nfab; ++ab)
                g += e(ab) * Gc[hc * nfab + ab];
              Gh[r * NHC + hc] = g;
            });
          c.sync();
          Real V0 = 0, M[3] = {}, P2[3] = {}, K[3] = {};
          // with the bra's (-1)^|t|: + on t (V0, K), - on t +- 1 (P2, M)
          auto gr = [&](int h, int t, int u, int v, int hc, int t2, int u2, int v2) {
            const Real sg = sign(t, u, v), g = sg * Gh[h * NHC + hc];
            const int r0 = rsum(t, u, v, t2, u2, v2);
            V0 += g * R[r0];
            P2[0] -= g * R[rsum(t + 1, u, v, t2, u2, v2)];
            P2[1] -= g * R[rsum(t, u + 1, v, t2, u2, v2)];
            P2[2] -= g * R[rsum(t, u, v + 1, t2, u2, v2)];
            if (t > 0)
              M[0] -= t * g * R[rsum(t - 1, u, v, t2, u2, v2)];
            if (u > 0)
              M[1] -= u * g * R[rsum(t, u - 1, v, t2, u2, v2)];
            if (v > 0)
              M[2] -= v * g * R[rsum(t, u, v - 1, t2, u2, v2)];
            if (HAS_K && h < NHK)
              for (int d = 0; d < 3; ++d)
                K[d] += sg * Gh[(NHB + d * NHK + h) * NHC + hc] * R[r0];
          };
          if constexpr (U)
            hermite_for<LAB, 0>([&](int h, int t, int u, int v) {
              hermite_for<LCD, D0>(
                  [&](int hc, int t2, int u2, int v2) { gr(h, t, u, v, hc, t2, u2, v2); });
            });
          else
            c.loop(NHB * (NHC - hc0), [&](int w) {
              const int hc = hc0 + w % (NHC - hc0), h = w / (NHC - hc0);
              int t, u, v, t2, u2, v2;
              tuv(c, h, t, u, v);
              tuv(c, hc, t2, u2, v2);
              gr(h, t, u, v, hc, t2, u2, v2);
            });
          finish(pa, prefactor(pa, pc), V0, M, P2, K, qacc);
        }
      }
    } else {
      Real *Gb = s + O_GB, *Kb = s + O_KB, *Y = s + O_Y;
      for (int qa = k.bpo[ip] + pa0; qa < k.bpo[ip + 1]; qa += pstep) {
        const Real *pa = bp() + PS * size_t(qa);
        const Real *Eb = bt() + size_t(qa) * TSB, *Ek = Eb + NAB * NHB;
        c.sync(); // Gamma is complete; the previous bra primitive is done with Gb, Kb
        // Gb (rows r < NHB) and Kb (the lowered rows after them) in one
        // product: Gb[r][cd] = sum_ab Eb[ab][r] Gamma[ab][cd]
        if constexpr (MMA)
          team_mma<Real>(
              c.rank, c.size, NHB + 3 * NHK, nfcd, nfab, [&](int r) { return erow(Eb, Ek, r); },
              [&](int f, int cd) { return G[f * nfcd + cd]; },
              [&](int r, int cd, Real g) {
                if (r < NHB)
                  Gb[r * nfcd + cd] = g;
                else
                  Kb[(r - NHB) * nfcd + cd] = g;
              });
        else
          floop<NKB>(c, (NHB + 3 * NHK) * nfcd, [&](int w) {
            const int cd = w % nfcd, r = w / nfcd;
            Real g = 0;
            if (r < NHB) {
              for (int f = 0; f < nfab; ++f)
                g += Eb[f * NHB + r] * G[f * nfcd + cd];
              Gb[r * nfcd + cd] = g;
            } else {
              const int d = (r - NHB) / (NHK > 0 ? NHK : 1), h = (r - NHB) % (NHK > 0 ? NHK : 1);
              for (int f = 0; f < nfab; ++f)
                g += Ek[(d * NAB + f) * NHK + h] * G[f * nfcd + cd];
              Kb[(d * NHK + h) * nfcd + cd] = g;
            }
          });
        for (int qc = k.kpo[iq]; qc < k.kpo[iq + 1]; ++qc) {
          const Real *pc = kp() + PS * size_t(qc);
          // one thread per quartet: its ket's E table read once into
          // registers, not again in every unrolled step
          Real ecl[U ? TSC : 1];
          const Real *Ec = ktb() + size_t(qc) * TSC;
          if constexpr (U) {
            static_for<TSC>([&](auto i) { ecl[i()] = Ec[i()]; });
            Ec = ecl;
          }
          const int j = (qc - k.kpo[iq]) % RB;
          c.sync(); // the previous ket primitive is done with R and Y
          if (slot >= 0) {
            R = rblock(s, slot + (qa - k.bpo[ip]) * (k.kpo[iq + 1] - k.kpo[iq]) + (qc - k.kpo[iq]));
          } else {
            if (j == 0)
              coulomb_block(c, s, pa, pc, Kokkos::min(int(RB), k.kpo[iq + 1] - qc), false);
            c.sync();
            R = rblock(s, j);
          }
          // h fastest: a warp's threads share cd, so Ec is a broadcast load
          auto yb = [&](int h, int cd, int t, int u, int v) {
            Real y = 0;
            int hc = hc0;
            const Real *ec = Ec + cd * NHC;
#pragma unroll
            for (int deg = deg0; deg <= LCD; ++deg)
#pragma unroll
              for (int t2 = deg; t2 >= 0; --t2)
#pragma unroll
                for (int u2 = deg - t2; u2 >= 0; --u2, ++hc)
                  y += ec[hc] * R[rsum(t, u, v, t2, u2, deg - t2 - u2)];
            Y[h * nfcd + cd] = y;
          };
          if constexpr (U) {
#pragma unroll
            for (int cd = 0; cd < FCD; ++cd)
              hermite_for<LAB + 1, 0>([&](int h, int t, int u, int v) { yb(h, cd, t, u, v); });
          } else if constexpr (MMA)
            // Y[h][cd] = sum_tau R[h + tau] Ec[cd][tau]: h decoded once a row
            team_mma<Real>(
                c.rank, c.size, NHY, nfcd, NHC - hc0,
                [&](int h) {
                  int t, u, v;
                  tuv(c, h, t, u, v);
                  return [&c, R, t, u, v, hc0](int j) {
                    int t2, u2, v2;
                    tuv(c, hc0 + j, t2, u2, v2);
                    return R[rsum(t, u, v, t2, u2, v2)];
                  };
                },
                [&](int j, int cd) { return Ec[cd * NHC + hc0 + j]; },
                [&](int h, int cd, Real y) { Y[h * nfcd + cd] = y; });
          else
            c.loop(NHY * nfcd, [&](int w) {
              const int h = w % NHY, cd = w / NHY;
              int t, u, v;
              tuv(c, h, t, u, v);
              yb(h, cd, t, u, v);
            });
          c.sync();
          Real V0 = 0, M[3] = {}, P2[3] = {}, K[3] = {};
          // with the bra's (-1)^|t|, as gr
          auto fy = [&](int h, int cd, int t, int u, int v) {
            const Real sg = sign(t, u, v), gb = sg * Gb[h * nfcd + cd];
            V0 += gb * Y[h * nfcd + cd];
            P2[0] -= gb * Y[hermite_index(t + 1, u, v) * nfcd + cd];
            P2[1] -= gb * Y[hermite_index(t, u + 1, v) * nfcd + cd];
            P2[2] -= gb * Y[hermite_index(t, u, v + 1) * nfcd + cd];
            if (t > 0)
              M[0] -= t * gb * Y[hermite_index(t - 1, u, v) * nfcd + cd];
            if (u > 0)
              M[1] -= u * gb * Y[hermite_index(t, u - 1, v) * nfcd + cd];
            if (v > 0)
              M[2] -= v * gb * Y[hermite_index(t, u, v - 1) * nfcd + cd];
            if (HAS_K && h < NHK)
              for (int d = 0; d < 3; ++d)
                K[d] += sg * Kb[(d * NHK + h) * nfcd + cd] * Y[h * nfcd + cd];
          };
          if constexpr (U) {
#pragma unroll
            for (int cd = 0; cd < FCD; ++cd)
              hermite_for<LAB, 0>([&](int h, int t, int u, int v) { fy(h, cd, t, u, v); });
          } else
            c.loop(NHB * nfcd, [&](int w) {
              const int cd = w % nfcd, h = w / nfcd;
              int t, u, v;
              tuv(c, h, t, u, v);
              fy(h, cd, t, u, v);
            });
          finish(pa, prefactor(pa, pc), V0, M, P2, K, qacc);
        }
      }
    }
    for (int i = 0; i < 10; ++i)
      acc[i] += double(qacc[i]);
  }
};

} // namespace kint::detail

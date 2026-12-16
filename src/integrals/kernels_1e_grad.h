#pragma once
#include "integrals/kernels_potential.h"
#include "integrals/one_electron_grad.h"
#include <kint/core/spherical.h>
#include <type_traits>

namespace kint::detail {

template <int LA, int LB> struct OneElectronGradKernel {
  static constexpr int NCA = ncart(LA), NCB = ncart(LB);
  OneElectronGradLaunch g;
  Kokkos::View<const int *[2], MemSpace> pairs;

  // The Cartesian block of the symmetric M for this pair, times the pair's
  // multiplicity in the full sum.
  KINT_FN void cart_block(const double *M, int sa, int sb, double *out) const {
    const int nfa = nbf_shell(LA, g.pure), nfb = nbf_shell(LB, g.pure);
    const int fa = g.bs.first_bf(sa), fb = g.bs.first_bf(sb);
    const double f = sa == sb ? 1.0 : 2.0;
    // the shell functions' block first in out, then through tb
    double *ms = out, tb[NCA * NCB];
    for (int x = 0; x < nfa; ++x)
      for (int y = 0; y < nfb; ++y)
        ms[x * nfb + y] = f * M[(fa + x) + size_t(g.n) * (fb + y)];
    for (int x = 0; x < nfa; ++x)
      from_shell_functions<LB>(
          g.pure, [&](int y) { return ms[x * nfb + y]; },
          [&](int cb, double v) { tb[x * NCB + cb] = v; });
    for (int cb = 0; cb < NCB; ++cb)
      from_shell_functions<LA>(
          g.pure, [&](int x) { return tb[x * NCB + cb]; },
          [&](int ca, double v) { out[ca * NCB + cb] = v; });
  }

  struct Geom {
    int sa, sb;
    double A[3], B[3], AB2;
  };
  KINT_FN Geom geom(int sa, int sb) const {
    Geom q{sa, sb, {}, {}, 0.0};
    for (int d = 0; d < 3; ++d) {
      q.A[d] = g.bs.center(sa, d);
      q.B[d] = g.bs.center(sb, d);
      q.AB2 += (q.A[d] - q.B[d]) * (q.A[d] - q.B[d]);
    }
    return q;
  }

  // d/dA of sum P (T) - W (S); d/dB is its negative
  KINT_FN void overlap_kinetic(const Geom &q, const double *Wc, const double *Pc,
                               double *gST) const {
    const int pa0 = g.bs.first_prim(q.sa), pb0 = g.bs.first_prim(q.sb);
    for (int pa = pa0; pa < pa0 + g.bs.nprim(q.sa); ++pa)
      for (int pb = pb0; pb < pb0 + g.bs.nprim(q.sb); ++pb) {
        const double a = g.bs.exponent(pa), b = g.bs.exponent(pb);
        const double p = a + b, ip_ = 1.0 / p;
        const double K =
            g.bs.coefficient(pa) * g.bs.coefficient(pb) * Kokkos::exp(-a * b * ip_ * q.AB2);
        // 1D factors S(i, j), T(i, j) for i <= LA + 1, from the overlap
        // recursion E(i + 1, j) = X_PA E(i, j) + (i E(i - 1, j) + j E(i, j - 1)) / 2p
        // (likewise in j) to j <= LB + 2
        double S[3][LA + 2][LB + 1], T[3][LA + 2][LB + 1];
        for (int d = 0; d < 3; ++d) {
          const double P = (a * q.A[d] + b * q.B[d]) * ip_;
          const double xa = P - q.A[d], xb = P - q.B[d], h = 0.5 * ip_;
          double E[LA + 2][LB + 3];
          E[0][0] = 1.0;
          for (int i = 0; i <= LA; ++i)
            E[i + 1][0] = xa * E[i][0] + (i > 0 ? i * h * E[i - 1][0] : 0.0);
          for (int j = 0; j <= LB + 1; ++j)
            for (int i = 0; i <= LA + 1; ++i)
              E[i][j + 1] = xb * E[i][j] +
                            h * ((i > 0 ? i * E[i - 1][j] : 0.0) + (j > 0 ? j * E[i][j - 1] : 0.0));
          for (int i = 0; i <= LA + 1; ++i)
            for (int j = 0; j <= LB; ++j) {
              S[d][i][j] = E[i][j];
              double t = -2.0 * b * (2 * j + 1) * E[i][j] + 4.0 * b * b * E[i][j + 2];
              if (j >= 2)
                t += j * (j - 1) * E[i][j - 2];
              T[d][i][j] = -0.5 * t;
            }
        }
        const double s = K * ip_ * Kokkos::sqrt(pi * pi * pi * ip_);
        for (int ia = 0; ia < NCA; ++ia) {
          const auto ci = cart_powers(LA, ia);
          const int i[3] = {ci.x, ci.y, ci.z};
          for (int ib = 0; ib < NCB; ++ib) {
            const auto cj = cart_powers(LB, ib);
            const int j[3] = {cj.x, cj.y, cj.z};
            const double w = s * Wc[ia * NCB + ib], pp = s * Pc[ia * NCB + ib];
            double s1[3], t1[3], ds[3], dt[3];
            for (int d = 0; d < 3; ++d) {
              s1[d] = S[d][i[d]][j[d]];
              t1[d] = T[d][i[d]][j[d]];
              ds[d] = 2.0 * a * S[d][i[d] + 1][j[d]];
              dt[d] = 2.0 * a * T[d][i[d] + 1][j[d]];
              if (i[d] > 0) {
                ds[d] -= i[d] * S[d][i[d] - 1][j[d]];
                dt[d] -= i[d] * T[d][i[d] - 1][j[d]];
              }
            }
            for (int d = 0; d < 3; ++d) {
              const int e = (d + 1) % 3, f = (d + 2) % 3;
              const double dS = ds[d] * s1[e] * s1[f];
              const double dT = dt[d] * s1[e] * s1[f] + ds[d] * (t1[e] * s1[f] + s1[e] * t1[f]);
              gST[d] += pp * dT - w * dS;
            }
          }
        }
      }
  }

  // the attraction of charge c: d/dA and d/dB (the charge takes minus both)
  KINT_FN void attraction(const Geom &q, const double *Pc, int c, double *cA, double *cB) const {
    const double qc = g.charges(c, 0), Cx[3] = {g.charges(c, 1), g.charges(c, 2), g.charges(c, 3)};
    const int pa0 = g.bs.first_prim(q.sa), pb0 = g.bs.first_prim(q.sb);
    for (int pa = pa0; pa < pa0 + g.bs.nprim(q.sa); ++pa)
      for (int pb = pb0; pb < pb0 + g.bs.nprim(q.sb); ++pb) {
        const double a = g.bs.exponent(pa), b = g.bs.exponent(pb);
        const double p = a + b, ip_ = 1.0 / p;
        const double K =
            g.bs.coefficient(pa) * g.bs.coefficient(pb) * Kokkos::exp(-a * b * ip_ * q.AB2);
        PrimPair<double> pp;
        pp.p = p;
        pp.a = p;
        pp.s = 1.0;
        pp.h = 0.5 * ip_;
        double PC[3];
        for (int d = 0; d < 3; ++d) {
          const double P = (a * q.A[d] + b * q.B[d]) * ip_;
          pp.PA[d] = P - q.A[d];
          pp.PB[d] = P - q.B[d];
          PC[d] = P - Cx[d];
        }
        pp.pref = -qc * 2.0 * pi * ip_ * K;
        potential_rys<LA + 1, LB + 1, double, (LA + LB + 1) / 2 + 1>(
            g.rys_table, pp, PC, [&](const auto &Ix, const auto &Iy, const auto &Iz) {
              using Arr = std::remove_cvref_t<decltype(Ix)>;
              const Arr *I[3] = {&Ix, &Iy, &Iz};
              for (int ia = 0; ia < NCA; ++ia) {
                const auto ci = cart_powers(LA, ia);
                const int i[3] = {ci.x, ci.y, ci.z};
                for (int ib = 0; ib < NCB; ++ib) {
                  const double w = Pc[ia * NCB + ib];
                  const auto cj = cart_powers(LB, ib);
                  const int j[3] = {cj.x, cj.y, cj.z};
                  double v[3], dA[3], dB[3];
                  for (int d = 0; d < 3; ++d) {
                    const auto &Id = *I[d];
                    v[d] = Id[i[d]][j[d]];
                    dA[d] = 2.0 * a * Id[i[d] + 1][j[d]];
                    if (i[d] > 0)
                      dA[d] -= i[d] * Id[i[d] - 1][j[d]];
                    dB[d] = 2.0 * b * Id[i[d]][j[d] + 1];
                    if (j[d] > 0)
                      dB[d] -= j[d] * Id[i[d]][j[d] - 1];
                  }
                  for (int d = 0; d < 3; ++d) {
                    const int e = (d + 1) % 3, f = (d + 2) % 3;
                    cA[d] += w * dA[d] * v[e] * v[f];
                    cB[d] += w * dB[d] * v[e] * v[f];
                  }
                }
              }
            });
      }
  }

  // Host: one pair per call, into the calling thread's slab.
  void operator()(const int ip) const {
    const Geom q = geom(pairs(ip, 0), pairs(ip, 1));
    double Wc[NCA * NCB], Pc[NCA * NCB];
    cart_block(g.W, q.sa, q.sb, Wc);
    cart_block(g.P, q.sa, q.sb, Pc);
    const int tid = Kokkos::DefaultHostExecutionSpace::impl_hardware_thread_id();
    double *out = g.grad + size_t(tid) * g.ncol * 3;
    double gST[3] = {}, gA[3] = {}, gB[3] = {};
    overlap_kinetic(q, Wc, Pc, gST);
    for (int c = 0; c < int(g.charges.extent(0)); ++c) {
      double cA[3] = {}, cB[3] = {};
      attraction(q, Pc, c, cA, cB);
      double *oc = out + 3 * (g.nshell + c);
      for (int d = 0; d < 3; ++d) {
        gA[d] += cA[d];
        gB[d] += cB[d];
        oc[d] -= cA[d] + cB[d];
      }
    }
    for (int d = 0; d < 3; ++d) {
      out[3 * q.sa + d] += gA[d] + gST[d];
      out[3 * q.sb + d] += gB[d] - gST[d];
    }
  }
};

// Device: a team per (block of TEAM pairs, chunk of charges), a thread per
// pair. Rows of part: per pair, side (d/dA, d/dB) and chunk, from
// pair_row0, the overlap and kinetic terms in chunk 0; then per block and
// charge the charge's own derivative, summed over the block's pairs, from
// block_row0.
template <int LA, int LB> struct OneElectronGradTeamKernel {
  static constexpr int TEAM = one_electron_grad_team;
  using Base = OneElectronGradKernel<LA, LB>;
  using Team = Kokkos::TeamPolicy<ExecSpace>::member_type;
  Base k;
  GradRows part;
  int pair_row0, block_row0, nchunk;

  KINT_FN void operator()(const Team &t) const {
    constexpr int NAB = Base::NCA * Base::NCB;
    const int npair = int(k.pairs.extent(0)), nq = int(k.g.charges.extent(0));
    const int blk = t.league_rank() / nchunk, ch = t.league_rank() % nchunk;
    const int ip = blk * TEAM + t.team_rank();
    const int per = (nq + nchunk - 1) / nchunk, c0 = ch * per, c1 = Kokkos::min(nq, c0 + per);
    const bool on = ip < npair;
    typename Base::Geom q{};
    double Pc[NAB];
    double gA[3] = {}, gB[3] = {}, gST[3] = {};
    if (on) {
      q = k.geom(k.pairs(ip, 0), k.pairs(ip, 1));
      k.cart_block(k.g.P, q.sa, q.sb, Pc);
      if (ch == 0) {
        double Wc[NAB];
        k.cart_block(k.g.W, q.sa, q.sb, Wc);
        k.overlap_kinetic(q, Wc, Pc, gST);
      }
    }
    for (int c = c0; c < c1; ++c) {
      double cA[3] = {}, cB[3] = {};
      if (on)
        k.attraction(q, Pc, c, cA, cB);
      for (int d = 0; d < 3; ++d) {
        gA[d] += cA[d];
        gB[d] += cB[d];
        double s = -(cA[d] + cB[d]);
        t.team_reduce(Kokkos::Sum<double>(s));
        if (t.team_rank() == 0)
          part(block_row0 + size_t(blk) * nq + c, d) = s;
      }
    }
    if (on)
      for (int d = 0; d < 3; ++d) {
        part(pair_row0 + size_t(2 * ip) * nchunk + ch, d) = gA[d] + gST[d];
        part(pair_row0 + size_t(2 * ip + 1) * nchunk + ch, d) = gB[d] - gST[d];
      }
  }
};

} // namespace kint::detail

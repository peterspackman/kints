#pragma once
#include "core/hermite_coulomb.h"
#include "core/kernels_common.h"

namespace kint::detail {

// (ab|c): one thread per (shell pair of class (LA, LB), aux shell of LC).
// SPLIT: one thread per (item, ket function) instead of per item. R is
// recomputed per ket function, but the per-thread state shrinks by the ket
// size, which keeps high-L classes out of local memory.
template <int LA, int LB, int LC> struct Coulomb3cKernel {
  static constexpr int NCA = ncart(LA), NCB = ncart(LB);
  static constexpr int LAB = LA + LB, L = LAB + LC;
  // On the host there are no registers to save: one thread per item.
  static constexpr bool SPLIT = device_build && NCA * NCB * ncart(LC) > 160;
  static constexpr int NKC = SPLIT ? 1 : ncart(LC);
  // Unrolled only up to la + lb = 4: past 6 the Cartesian block lives in
  // local memory anyway, and at 5-6 unrolling gains ~6% (benzene def2-QZVP)
  // for a third of the 3c compile time.
  static constexpr bool UNROLL = LAB <= 4;

  Basis::Device bs, aux;
  Kokkos::View<const int *[2], MemSpace> pairs;
  Kokkos::View<const int *, MemSpace> aux_shells; // aux shells with l == LC
  const double *boys_table;
  Tensor3 out;                                                  // full [nbf, nbf, naux], or
  Kokkos::View<double **, Kokkos::LayoutLeft, MemSpace> packed; // [npf, naux]
  Kokkos::View<const int64_t *, MemSpace> pair_offset;          // packed offsets
  bool pure, aux_pure;
  int col0;
  double omega2{0.0}; // erf(omega r) / r for omega2 = omega^2 > 0, else 1/r

  KINT_FN void operator()(int64_t idx) const {
    int fsel = 0;
    if constexpr (SPLIT) {
      const int nk = nbf_shell(LC, aux_pure);
      fsel = int(idx % nk);
      idx /= nk;
    }
    const int naux = int(aux_shells.extent(0));
    const int ip = int(idx / naux), sc = aux_shells(int(idx % naux));
    const int sa = pairs(ip, 0), sb = pairs(ip, 1);
    const double A[3] = {bs.center(sa, 0), bs.center(sa, 1), bs.center(sa, 2)};
    const double B[3] = {bs.center(sb, 0), bs.center(sb, 1), bs.center(sb, 2)};
    const double C[3] = {aux.center(sc, 0), aux.center(sc, 1), aux.center(sc, 2)};
    const double AB2 = (A[0] - B[0]) * (A[0] - B[0]) + (A[1] - B[1]) * (A[1] - B[1]) +
                       (A[2] - B[2]) * (A[2] - B[2]);
    const int nkc = SPLIT ? 1 : nbf_shell(LC, aux_pure);
    double acc[NKC][NCA * NCB] = {};

    const int pa0 = bs.first_prim(sa), pb0 = bs.first_prim(sb);
    const int pc0 = aux.first_prim(sc);
    for (int pa = pa0; pa < pa0 + bs.nprim(sa); ++pa)
      for (int pb = pb0; pb < pb0 + bs.nprim(sb); ++pb) {
        const double a = bs.exponent(pa), b = bs.exponent(pb);
        const double p = a + b, ip_ = 1.0 / p;
        const double Kab =
            bs.coefficient(pa) * bs.coefficient(pb) * Kokkos::exp(-a * b * ip_ * AB2);
        double P[3];
        HermiteE1D<LA, LB, double> E[3];
        for (int d = 0; d < 3; ++d) {
          P[d] = (a * A[d] + b * B[d]) * ip_;
          E[d].compute(0.5 * ip_, P[d] - A[d], P[d] - B[d]);
        }
        // W[h][f]: ket function f contracted against R_{h + k}.
        double W[nherm(LAB)][NKC] = {};
        for (int pc = pc0; pc < pc0 + aux.nprim(sc); ++pc) {
          const double g = aux.exponent(pc);
          const double alpha = p * g / (p + g);
          const double pref = 2.0 * pi * pi * Kokkos::sqrt(pi) / (p * g * Kokkos::sqrt(p + g)) *
                              Kab * aux.coefficient(pc);
          double R[nherm(L)];
          hermite_coulomb<L, double>(boys_table, alpha, P[0] - C[0], P[1] - C[1], P[2] - C[2], R,
                                     omega2);
          for (int s = 0; s <= LAB; ++s)
            for (int t = s; t >= 0; --t)
              for (int u = s - t; u >= 0; --u) {
                const int v = s - t - u;
                double w[ncart(LC)];
                single_centre_contract<LC, double>(
                    aux_pure, g, true,
                    [&](int x, int y, int z) { return R[hermite_index(t + x, u + y, v + z)]; }, w);
                const int h = hermite_index(t, u, v);
                for (int f = 0; f < nkc; ++f)
                  W[h][f] += pref * w[f + fsel];
              }
        }
        auto block = [&](int ia, int ib) {
          const auto i = cart_powers(LA, ia), j = cart_powers(LB, ib);
          for (int t = 0; t <= i.x + j.x; ++t)
            for (int u = 0; u <= i.y + j.y; ++u) {
              const double etu = E[0](i.x, j.x, t) * E[1](i.y, j.y, u);
              for (int v = 0; v <= i.z + j.z; ++v) {
                const double e = etu * E[2](i.z, j.z, v);
                const int h = hermite_index(t, u, v);
                for (int f = 0; f < nkc; ++f)
                  acc[f][ia * NCB + ib] += e * W[h][f];
              }
            }
        };
        if constexpr (UNROLL) {
#pragma unroll
          for (int ia = 0; ia < NCA; ++ia)
#pragma unroll
            for (int ib = 0; ib < NCB; ++ib)
              block(ia, ib);
        } else {
          for (int ia = 0; ia < NCA; ++ia)
            for (int ib = 0; ib < NCB; ++ib)
              block(ia, ib);
        }
      }

    const int fa = bs.first_bf(sa), fb = bs.first_bf(sb), fc = aux.first_bf(sc);
    if (packed.data()) {
      // block of the pair: i over sa's functions fastest, then j over sb's
      const int64_t off = pair_offset(ip);
      const int na = nbf_shell(LA, pure);
      for (int f = 0; f < nkc; ++f)
        transform_pair<LA, LB>(pure, acc[f], [&](int i, int j, double v) {
          packed(off + i + na * j, fc + f + fsel - col0) = v;
        });
    } else {
      for (int f = 0; f < nkc; ++f)
        transform_pair<LA, LB>(pure, acc[f], [&](int i, int j, double v) {
          out(fa + i, fb + j, fc + f + fsel) = v;
          out(fb + j, fa + i, fc + f + fsel) = v;
        });
    }
  }
};

// (ab|c) with one team per (shell pair, aux shell): the Hermite integrals R,
// the ket-contracted W and the bra expansion coefficients E live in team
// scratch, and each thread owns a strided share of the Cartesian (ab|f)
// outputs. For classes whose per-thread state in Coulomb3cKernel spills.
template <int LA, int LB, int LC> struct Coulomb3cTeamKernel {
  static constexpr int NCA = ncart(LA), NCB = ncart(LB), NCC = ncart(LC);
  static constexpr int LAB = LA + LB, L = LAB + LC;
  static constexpr int NH = nherm(LAB);
  static constexpr int TEAM = 128;
  static constexpr int NOUT = NCA * NCB * NCC; // Cartesian outputs, worst case
  static constexpr int ACC = (NOUT + TEAM - 1) / TEAM;
  static constexpr int NE = 3 * (LA + 1) * (LB + 1) * (LAB + 1);
  // final transform: the Cartesian block of FC ket functions at a time
  static constexpr int FC = NCC < 8 ? NCC : 8;
  static constexpr int SCRATCH = nherm(L) + NH * NCC + NE > 2 * NCA *NCB *FC
                                     ? nherm(L) + NH *NCC + NE
                                     : 2 * NCA *NCB *FC;

  Basis::Device bs, aux;
  Kokkos::View<const int *[2], MemSpace> pairs;
  Kokkos::View<const int *, MemSpace> aux_shells;
  const double *boys_table;
  Tensor3 out;
  Kokkos::View<double **, Kokkos::LayoutLeft, MemSpace> packed;
  Kokkos::View<const int64_t *, MemSpace> pair_offset;
  bool pure, aux_pure;
  int col0;
  double omega2{0.0}; // erf(omega r) / r for omega2 = omega^2 > 0, else 1/r

  using Team = Kokkos::TeamPolicy<ExecSpace>::member_type;
  using Scratch = Kokkos::View<double *, typename ExecSpace::scratch_memory_space,
                               Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  static size_t scratch_bytes() { return Scratch::shmem_size(SCRATCH); }

  KINT_FN void operator()(const Team &team) const {
    const int tid = team.team_rank(), nt = team.team_size();
    const int naux = int(aux_shells.extent(0));
    const int64_t item = team.league_rank();
    const int ip = int(item / naux), sc = aux_shells(int(item % naux));
    const int sa = pairs(ip, 0), sb = pairs(ip, 1);
    const double A[3] = {bs.center(sa, 0), bs.center(sa, 1), bs.center(sa, 2)};
    const double B[3] = {bs.center(sb, 0), bs.center(sb, 1), bs.center(sb, 2)};
    const double C[3] = {aux.center(sc, 0), aux.center(sc, 1), aux.center(sc, 2)};
    const double AB2 = (A[0] - B[0]) * (A[0] - B[0]) + (A[1] - B[1]) * (A[1] - B[1]) +
                       (A[2] - B[2]) * (A[2] - B[2]);
    const int nkf = nbf_shell(LC, aux_pure);
    const int nout = NCA * NCB * nkf;
    Scratch sm(team.team_scratch(0), SCRATCH);
    double *R = sm.data();
    double *W = R + nherm(L); // [NH][nkf]
    double *E = W + NH * NCC; // [3][LA+1][LB+1][LAB+1]
    auto e = [&](int d, int i, int j, int t) {
      return E[((d * (LA + 1) + i) * (LB + 1) + j) * (LAB + 1) + t];
    };

    double acc[ACC] = {};
    const int pa0 = bs.first_prim(sa), pb0 = bs.first_prim(sb), pc0 = aux.first_prim(sc);
    for (int pa = pa0; pa < pa0 + bs.nprim(sa); ++pa)
      for (int pb = pb0; pb < pb0 + bs.nprim(sb); ++pb) {
        const double a = bs.exponent(pa), b = bs.exponent(pb);
        const double p = a + b, ip_ = 1.0 / p;
        const double Kab =
            bs.coefficient(pa) * bs.coefficient(pb) * Kokkos::exp(-a * b * ip_ * AB2);
        double P[3];
        for (int d = 0; d < 3; ++d)
          P[d] = (a * A[d] + b * B[d]) * ip_;
        team.team_barrier(); // the previous pair's contraction is done with E and W
        if (tid < 3) {
          HermiteE1D<LA, LB, double> Ed;
          Ed.compute(0.5 * ip_, P[tid] - A[tid], P[tid] - B[tid]);
          for (int i = 0; i <= LA; ++i)
            for (int j = 0; j <= LB; ++j)
              for (int t = 0; t <= LAB; ++t)
                E[((tid * (LA + 1) + i) * (LB + 1) + j) * (LAB + 1) + t] = Ed(i, j, t);
        }
        for (int k = tid; k < NH * nkf; k += nt)
          W[k] = 0.0;
        for (int pc = pc0; pc < pc0 + aux.nprim(sc); ++pc) {
          const double g = aux.exponent(pc);
          const double alpha = p * g / (p + g);
          const double pref = 2.0 * pi * pi * Kokkos::sqrt(pi) / (p * g * Kokkos::sqrt(p + g)) *
                              Kab * aux.coefficient(pc);
          team.team_barrier(); // W of the previous aux primitive is accumulated
          if (tid == 0)
            hermite_coulomb<L, double>(boys_table, alpha, P[0] - C[0], P[1] - C[1], P[2] - C[2], R,
                                       omega2);
          team.team_barrier();
          for (int h = tid; h < NH; h += nt) {
            int s = 0;
            while (nherm(s) <= h)
              ++s;
            const auto tuv = cart_powers(s, h - nherm(s - 1));
            const int t = tuv.x, u = tuv.y, v = tuv.z;
            double w[NCC];
            single_centre_contract<LC, double>(
                aux_pure, g, true,
                [&](int x, int y, int z) { return R[hermite_index(t + x, u + y, v + z)]; }, w);
            for (int f = 0; f < nkf; ++f)
              W[h * nkf + f] += pref * w[f];
          }
        }
        team.team_barrier();
#pragma unroll
        for (int k = 0; k < ACC; ++k) {
          const int o = tid + k * TEAM;
          if (o >= nout)
            break;
          const int f = o % nkf, iab = o / nkf;
          const auto i = cart_powers(LA, iab / NCB), j = cart_powers(LB, iab % NCB);
          double s = 0.0;
          for (int t = 0; t <= i.x + j.x; ++t)
            for (int u = 0; u <= i.y + j.y; ++u) {
              const double etu = e(0, i.x, j.x, t) * e(1, i.y, j.y, u);
              for (int v = 0; v <= i.z + j.z; ++v)
                s += etu * e(2, i.z, j.z, v) * W[hermite_index(t, u, v) * nkf + f];
            }
          acc[k] += s;
        }
      }

    // Cartesian block -> shell functions, FC ket functions at a time.
    const int fa = bs.first_bf(sa), fb = bs.first_bf(sb), fc = aux.first_bf(sc);
    const int na = nbf_shell(LA, pure);
    double *S = sm.data(); // [iab][FC]
    for (int f0 = 0; f0 < nkf; f0 += FC) {
      const int nf = nkf - f0 < FC ? nkf - f0 : int(FC);
      team.team_barrier();
#pragma unroll
      for (int k = 0; k < ACC; ++k) {
        const int o = tid + k * TEAM;
        if (o >= nout)
          break;
        const int f = o % nkf;
        if (f >= f0 && f < f0 + nf)
          S[(o / nkf) * FC + f - f0] = acc[k];
      }
      team.team_barrier();
      // A side: T1[ii][ib][f] for each Cartesian ib and ket function f
      double *T1 = S + NCA * NCB * FC;
      for (int q = tid; q < NCB * nf; q += nt) {
        const int ib = q / nf, f = q % nf;
        to_shell_functions<LA>(
            pure, [&](int ia) { return S[(ia * NCB + ib) * FC + f]; },
            [&](int ii, double v) { T1[(ii * NCB + ib) * FC + f] = v; });
      }
      team.team_barrier();
      for (int q = tid; q < na * nf; q += nt) {
        const int ii = q / nf, f = q % nf, col = fc + f0 + f;
        to_shell_functions<LB>(
            pure, [&](int ib) { return T1[(ii * NCB + ib) * FC + f]; },
            [&](int jj, double v) {
              if (packed.data())
                packed(pair_offset(ip) + ii + na * jj, col - col0) = v;
              else {
                out(fa + ii, fb + jj, col) = v;
                out(fb + jj, fa + ii, col) = v;
              }
            });
      }
    }
  }
};

// (P|Q): one thread per aux shell pair of class (LP, LQ), LP >= LQ.
template <int LP, int LQ> struct Coulomb2cKernel {
  static constexpr int NP = ncart(LP), NQ = ncart(LQ), L = LP + LQ;

  Basis::Device aux;
  Kokkos::View<const int *[2], MemSpace> pairs;
  const double *boys_table;
  Matrix out;
  bool pure;
  double omega2{0.0}; // erf(omega r) / r for omega2 = omega^2 > 0, else 1/r

  KINT_FN void operator()(const int ip) const {
    const int sp = pairs(ip, 0), sq = pairs(ip, 1);
    double X[3];
    for (int d = 0; d < 3; ++d)
      X[d] = aux.center(sp, d) - aux.center(sq, d);
    const int nfp = nbf_shell(LP, pure), nfq = nbf_shell(LQ, pure);
    double acc[NP][NQ] = {};
    const int p0 = aux.first_prim(sp), q0 = aux.first_prim(sq);
    for (int pp = p0; pp < p0 + aux.nprim(sp); ++pp)
      for (int pq = q0; pq < q0 + aux.nprim(sq); ++pq) {
        const double gp = aux.exponent(pp), gq = aux.exponent(pq);
        const double alpha = gp * gq / (gp + gq);
        const double pref = 2.0 * pi * pi * Kokkos::sqrt(pi) / (gp * gq * Kokkos::sqrt(gp + gq)) *
                            aux.coefficient(pp) * aux.coefficient(pq);
        double R[nherm(L)];
        hermite_coulomb<L, double>(boys_table, alpha, X[0], X[1], X[2], R, omega2);
        double W[nherm(LP)][NQ];
        for (int s = 0; s <= LP; ++s)
          for (int t = s; t >= 0; --t)
            for (int u = s - t; u >= 0; --u) {
              const int v = s - t - u;
              single_centre_contract<LQ, double>(
                  pure, gq, true,
                  [&](int x, int y, int z) { return R[hermite_index(t + x, u + y, v + z)]; },
                  W[hermite_index(t, u, v)]);
            }
        for (int fq = 0; fq < nfq; ++fq) {
          double w[NP];
          single_centre_contract<LP, double>(
              pure, gp, false, [&](int x, int y, int z) { return W[hermite_index(x, y, z)][fq]; },
              w);
          for (int fp = 0; fp < nfp; ++fp)
            acc[fp][fq] += pref * w[fp];
        }
      }
    const int f0 = aux.first_bf(sp), g0 = aux.first_bf(sq);
    for (int i = 0; i < nfp; ++i)
      for (int j = 0; j < nfq; ++j) {
        out(f0 + i, g0 + j) = acc[i][j];
        out(g0 + j, f0 + i) = acc[i][j];
      }
  }
};

} // namespace kint::detail

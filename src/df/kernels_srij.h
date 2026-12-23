#pragma once
// Split-RI-J (Neese): density-fitted Coulomb without the three-centre tensor.
// Both sides of (ab|P) are taken through Hermite Gaussians, so the work per
// (AO primitive pair, aux primitive) is one R_{t+t'} block:
//   X_pp[t]  = K_ab sum_ab D_ab E^{ab}_t                       (pair side)
//   Y_k[t']  = sum_pp S(p, g_k) sum_t R_{t+t'}(P - C_k) X_pp[t] (forward)
//   g_P      = sum_{k in P} c_k sum_t' M^P_{t'} Y_k[t']         (aux side)
// and back again with the fitted coefficients d = V^-1 g:
//   T_k[t']  = c_k sum_P d_P M^P_{t'}
//   U_pp[t]  = sum_k S(p, g_k) sum_t' R_{t+t'}(P - C_k) T_k[t']
//   J_ab     = sum_pp K_ab sum_t E^{ab}_t U_pp[t]
// with S = 2 pi^{5/2} / (p g sqrt(p + g)) and M the single-centre expansion
// of the aux shell (with the ket sign). Every kernel owns its outputs.
#include "core/hermite_coulomb.h"
#include "core/kernels_common.h"
#include "df/srij.h"

namespace kint::detail {

KINT_FN double srij_scale(double p, double g) {
  return two_pi_5_2 / (p * g * Kokkos::sqrt(p + g));
}

// sum_{ij} C_ia C_jb B_ij for a pure block B (i over the first shell,
// fastest), C the pure-from-Cartesian coefficients: the adjoint of
// transform_pair. Cartesian blocks pass through.
template <int LA, int LB> KINT_FN void pair_to_cartesian(bool pure, const double *B, double *out) {
  constexpr int NCA = ncart(LA), NCB = ncart(LB);
  if (!pure) {
    for (int j = 0; j < NCB; ++j)
      for (int i = 0; i < NCA; ++i)
        out[i * NCB + j] = B[i + NCA * j];
    return;
  }
  constexpr int NA = 2 * LA + 1;
  double tmp[NA][NCB];
  for (int i = 0; i < NA; ++i)
    for (int b = 0; b < NCB; ++b)
      tmp[i][b] = 0.0;
  for (int b = 0; b < NCB; ++b)
    to_shell_functions<LB>(
        true, [&](int k) { return k == b ? 1.0 : 0.0; },
        [&](int j, double c) {
          for (int i = 0; i < NA; ++i)
            tmp[i][b] += c * B[i + NA * j];
        });
  for (int a = 0; a < NCA; ++a) {
    for (int b = 0; b < NCB; ++b)
      out[a * NCB + b] = 0.0;
    to_shell_functions<LA>(
        true, [&](int k) { return k == a ? 1.0 : 0.0; },
        [&](int i, double c) {
          for (int b = 0; b < NCB; ++b)
            out[a * NCB + b] += c * tmp[i][b];
        });
  }
}

// X_pp for the shell pairs of class (LA, LB): one thread per shell pair.
template <int LA, int LB> struct SrijDensityKernel {
  static constexpr int NCA = ncart(LA), NCB = ncart(LB), NH = nherm(LA + LB);
  Basis::Device bs;
  Kokkos::View<const int *[2], MemSpace> pairs;
  Kokkos::View<const int64_t *, MemSpace> offset;   // packed block offsets
  Kokkos::View<const int64_t *, MemSpace> pp_first; // per pair, into pp
  PrimPairs pp;
  Kokkos::View<const double *, MemSpace> Dp;
  double *X;       // Hermite buffer
  int64_t pp_base; // first primitive pair of the la + lb group
  int64_t x_base;  // its offset in X
  bool pure;

  KINT_FN void operator()(int ip) const {
    const int sa = pairs(ip, 0), sb = pairs(ip, 1);
    const int na = nbf_shell(LA, pure), nb = nbf_shell(LB, pure);
    double Db[NCA * NCB > 1 ? NCA * NCB : 1];
    {
      double B[NCA * NCB > 1 ? NCA * NCB : 1];
      const int64_t o = offset(ip);
      for (int j = 0; j < nb; ++j)
        for (int i = 0; i < na; ++i)
          B[i + na * j] = Dp(o + i + na * j);
      pair_to_cartesian<LA, LB>(pure, B, Db);
    }
    const double A[3] = {bs.center(sa, 0), bs.center(sa, 1), bs.center(sa, 2)};
    const double Bc[3] = {bs.center(sb, 0), bs.center(sb, 1), bs.center(sb, 2)};
    for (int64_t q = pp_first(ip); q < pp_first(ip + 1); ++q) {
      const double p = pp(q, 0), K = pp(q, 4);
      HermiteE1D<LA, LB, double> E[3];
      for (int d = 0; d < 3; ++d)
        E[d].compute(0.5 / p, pp(q, 1 + d) - A[d], pp(q, 1 + d) - Bc[d]);
      double x[NH] = {};
      for (int ia = 0; ia < NCA; ++ia) {
        const auto i = cart_powers(LA, ia);
        for (int ib = 0; ib < NCB; ++ib) {
          const auto j = cart_powers(LB, ib);
          const double dab = K * Db[ia * NCB + ib];
          for (int t = 0; t <= i.x + j.x; ++t)
            for (int u = 0; u <= i.y + j.y; ++u) {
              const double etu = dab * E[0](i.x, j.x, t) * E[1](i.y, j.y, u);
              for (int v = 0; v <= i.z + j.z; ++v)
                x[hermite_index(t, u, v)] += etu * E[2](i.z, j.z, v);
            }
        }
      }
      double *xo = X + x_base + (q - pp_base) * NH;
      for (int h = 0; h < NH; ++h)
        xo[h] = x[h];
    }
  }
};

// J for the shell pairs of class (LA, LB) from U_pp: one thread per pair.
template <int LA, int LB> struct SrijAssembleKernel {
  static constexpr int NCA = ncart(LA), NCB = ncart(LB), NH = nherm(LA + LB);
  Basis::Device bs;
  Kokkos::View<const int *[2], MemSpace> pairs;
  Kokkos::View<const int64_t *, MemSpace> offset;
  Kokkos::View<const int64_t *, MemSpace> pp_first;
  PrimPairs pp;
  const double *U;
  int64_t pp_base, x_base;
  Kokkos::View<double *, MemSpace> Jp;
  bool pure;

  KINT_FN void operator()(int ip) const {
    const int sa = pairs(ip, 0), sb = pairs(ip, 1);
    const double A[3] = {bs.center(sa, 0), bs.center(sa, 1), bs.center(sa, 2)};
    const double Bc[3] = {bs.center(sb, 0), bs.center(sb, 1), bs.center(sb, 2)};
    double acc[NCA * NCB] = {};
    for (int64_t q = pp_first(ip); q < pp_first(ip + 1); ++q) {
      const double p = pp(q, 0), K = pp(q, 4);
      HermiteE1D<LA, LB, double> E[3];
      for (int d = 0; d < 3; ++d)
        E[d].compute(0.5 / p, pp(q, 1 + d) - A[d], pp(q, 1 + d) - Bc[d]);
      const double *u = U + x_base + (q - pp_base) * NH;
      for (int ia = 0; ia < NCA; ++ia) {
        const auto i = cart_powers(LA, ia);
        for (int ib = 0; ib < NCB; ++ib) {
          const auto j = cart_powers(LB, ib);
          double s = 0.0;
          for (int t = 0; t <= i.x + j.x; ++t)
            for (int uu = 0; uu <= i.y + j.y; ++uu) {
              const double etu = E[0](i.x, j.x, t) * E[1](i.y, j.y, uu);
              for (int v = 0; v <= i.z + j.z; ++v)
                s += etu * E[2](i.z, j.z, v) * u[hermite_index(t, uu, v)];
            }
          acc[ia * NCB + ib] += K * s;
        }
      }
    }
    const int na = nbf_shell(LA, pure);
    const int64_t o = offset(ip);
    transform_pair<LA, LB>(pure, acc, [&](int i, int j, double v) { Jp(o + i + na * j) = v; });
  }
};

// Forward: Y_k[t'] over the aux primitives of l = LC against the primitive
// pairs of la + lb = LAB, one thread per (aux primitive, chunk of pairs);
// chunk r accumulates into row r of the class's partial sums.
template <int LAB, int LC> struct SrijForwardKernel {
  static constexpr int NH = nherm(LAB), NHC = nherm(LC), L = LAB + LC;
  PrimPairs pp;
  const double *X;
  int64_t pp_base, x_base, npp, chunk;
  AuxPrims aux;
  int nk;
  const double *boys;
  double *Ypart; // [row][k][NHC] from ybase
  int64_t ybase;
  bool aux_pure;

  KINT_FN void operator()(int64_t idx) const {
    const int k = int(idx % nk);
    const int64_t r = idx / nk;
    const int64_t q0 = r * chunk, q1 = q0 + chunk < npp ? q0 + chunk : npp;
    const double g = aux.prim(k, 0);
    const double C[3] = {aux.prim(k, 1), aux.prim(k, 2), aux.prim(k, 3)};
    const int lo = aux_pure ? LC : 0;
    double y[NHC] = {};
    for (int64_t q = q0; q < q1; ++q) {
      const int64_t qq = pp_base + q;
      const double p = pp(qq, 0);
      const double inv_pg = 1.0 / (p + g);
      double R[nherm(L)];
      hermite_coulomb<L, double>(boys, p * g * inv_pg, pp(qq, 1) - C[0], pp(qq, 2) - C[1],
                                 pp(qq, 3) - C[2], R);
      const double s = two_pi_5_2 * Kokkos::sqrt(inv_pg) / (p * g);
      const double *x = X + x_base + q * NH;
      for (int d2 = lo; d2 <= LC; ++d2)
        for (int t2 = d2; t2 >= 0; --t2)
          for (int u2 = d2 - t2; u2 >= 0; --u2) {
            const int v2 = d2 - t2 - u2;
            double acc = 0.0;
            for (int d1 = 0; d1 <= LAB; ++d1)
              for (int t1 = d1; t1 >= 0; --t1)
                for (int u1 = d1 - t1; u1 >= 0; --u1) {
                  const int v1 = d1 - t1 - u1;
                  acc += x[hermite_index(t1, u1, v1)] * R[hermite_index(t1 + t2, u1 + u2, v1 + v2)];
                }
            y[hermite_index(t2, u2, v2)] += s * acc;
          }
    }
    double *out = Ypart + ybase + (r * nk + k) * NHC;
    for (int h = 0; h < NHC; ++h)
      out[h] += y[h];
  }
};

// Backward: U_pp[t] over the aux primitives of l = LC, one thread per
// (primitive pair of la + lb = LAB, chunk of aux primitives). With one chunk
// the thread adds into U; otherwise chunk r writes row r of Upart, which the
// caller sums into U.
template <int LAB, int LC> struct SrijBackwardKernel {
  static constexpr int NH = nherm(LAB), NHC = nherm(LC), L = LAB + LC;
  PrimPairs pp;
  double *U;
  int64_t pp_base, x_base, npp;
  AuxPrims aux;
  int nk, kchunk, rows;
  const double *boys;
  const double *T;
  double *Upart; // [row][pair][NH]
  bool aux_pure;

  KINT_FN void operator()(int64_t idx) const {
    const int64_t q = idx % npp;
    const int r = int(idx / npp);
    const int k0 = r * kchunk, k1 = k0 + kchunk < nk ? k0 + kchunk : nk;
    const int64_t qq = pp_base + q;
    const double p = pp(qq, 0);
    const double P[3] = {pp(qq, 1), pp(qq, 2), pp(qq, 3)};
    const int lo = aux_pure ? LC : 0;
    double u[NH] = {};
    for (int k = k0; k < k1; ++k) {
      const double g = aux.prim(k, 0);
      const double inv_pg = 1.0 / (p + g);
      double R[nherm(L)];
      hermite_coulomb<L, double>(boys, p * g * inv_pg, P[0] - aux.prim(k, 1),
                                 P[1] - aux.prim(k, 2), P[2] - aux.prim(k, 3), R);
      const double s = two_pi_5_2 * Kokkos::sqrt(inv_pg) / (p * g);
      const double *tk = T + aux.herm(k);
      for (int d1 = 0; d1 <= LAB; ++d1)
        for (int t1 = d1; t1 >= 0; --t1)
          for (int u1 = d1 - t1; u1 >= 0; --u1) {
            const int v1 = d1 - t1 - u1;
            double acc = 0.0;
            for (int d2 = lo; d2 <= LC; ++d2)
              for (int t2 = d2; t2 >= 0; --t2)
                for (int u2 = d2 - t2; u2 >= 0; --u2) {
                  const int v2 = d2 - t2 - u2;
                  acc +=
                      tk[hermite_index(t2, u2, v2)] * R[hermite_index(t1 + t2, u1 + u2, v1 + v2)];
                }
            u[hermite_index(t1, u1, v1)] += s * acc;
          }
    }
    if (rows == 1) {
      double *uo = U + x_base + q * NH;
      for (int h = 0; h < NH; ++h)
        uo[h] += u[h];
    } else {
      double *uo = Upart + (int64_t(r) * npp + q) * NH;
      for (int h = 0; h < NH; ++h)
        uo[h] = u[h];
    }
  }
};

// g_P from Y over the aux shells of l = LC, one thread per shell.
template <int LC> struct SrijGatherKernel {
  static constexpr int NHC = nherm(LC);
  AuxPrims aux;
  const double *Ypart; // [row][k][NHC] from ybase
  int64_t ybase;
  int nrows, nk;
  Kokkos::View<double *, MemSpace> g;
  bool aux_pure;

  KINT_FN void operator()(int s) const {
    constexpr int NF = ncart(LC);
    double out[NF] = {};
    const int k0 = aux.shell_first(s);
    for (int k = k0; k < k0 + aux.shell_nprim(s); ++k) {
      double y[NHC];
      for (int h = 0; h < NHC; ++h) {
        double v = 0.0;
        for (int r = 0; r < nrows; ++r)
          v += Ypart[ybase + (int64_t(r) * nk + k) * NHC + h];
        y[h] = v;
      }
      double w[NF];
      single_centre_contract<LC, double>(
          aux_pure, aux.prim(k, 0), true,
          [&](int x, int yy, int z) { return y[hermite_index(x, yy, z)]; }, w);
      const double c = aux.prim(k, 4);
      for (int f = 0; f < NF; ++f)
        out[f] += c * w[f];
    }
    const int nf = nbf_shell(LC, aux_pure), f0 = aux.first_bf(k0);
    for (int f = 0; f < nf; ++f)
      g(f0 + f) = out[f];
  }
};

// T_k from the fitted coefficients, one thread per aux primitive of l = LC.
template <int LC> struct SrijScatterKernel {
  static constexpr int NHC = nherm(LC);
  AuxPrims aux;
  Kokkos::View<const double *, MemSpace> d;
  double *T;
  bool aux_pure;

  KINT_FN void operator()(int k) const {
    constexpr int NF = ncart(LC);
    const int nf = nbf_shell(LC, aux_pure), f0 = aux.first_bf(k);
    const double g = aux.prim(k, 0), c = aux.prim(k, 4);
    double *tk = T + aux.herm(k);
    for (int h = 0; h < NHC; ++h) {
      double w[NF];
      single_centre_contract<LC, double>(
          aux_pure, g, true,
          [&](int x, int y, int z) { return hermite_index(x, y, z) == h ? 1.0 : 0.0; }, w);
      double s = 0.0;
      for (int f = 0; f < nf; ++f)
        s += d(f0 + f) * w[f];
      tk[h] = c * s;
    }
  }
};

} // namespace kint::detail

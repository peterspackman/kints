#pragma once
#include "core/hermite_coulomb.h"
#include "core/kernels_common.h"

namespace kint::detail {

KINT_FN constexpr CartPowers hermite_tuv(int h) {
  int i = 0;
  for (int deg = 0; deg <= 12; ++deg)
    for (int t = deg; t >= 0; --t)
      for (int u = deg - t; u >= 0; --u, ++i)
        if (i == h)
          return {t, u, deg - t - u};
  return {0, 0, 0};
}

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
  static constexpr int NKP = SPLIT ? 1 : (2 * LC + 1);
  // Fully static compile-time indexing for small device classes so R, W, E,
  // and acc stay in registers with zero local-memory stack spills.
  static constexpr bool STATIC_3C =
      device_build && !SPLIT && ((LAB == 1 && LC <= 3) || (LAB == 2 && LC <= 2));
  // Unrolled only on device builds up to la + lb = 4: on host the SIMD kernel
  // runs in production (this scalar kernel is only a KINT_NO_SIMD fallback),
  // and past 6 the Cartesian block lives in local memory anyway.
  static constexpr bool UNROLL = device_build && LAB <= 4;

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
  Kokkos::View<const int *, MemSpace> prim_off;
  Kokkos::View<const double *[12], MemSpace> prim_data;

  KINT_FN void operator()(int64_t idx) const {
    int fsel = 0;
    if constexpr (SPLIT) {
      const int nk = nbf_shell(LC, aux_pure);
      fsel = int(idx % nk);
      idx /= nk;
    }
    const int npairs = int(pairs.extent(0));
    const int ip = int(idx % npairs), sc = aux_shells(int(idx / npairs));
    const int sa = pairs(ip, 0), sb = pairs(ip, 1);
    const double C[3] = {aux.center(sc, 0), aux.center(sc, 1), aux.center(sc, 2)};
    const int pc0 = aux.first_prim(sc), nprim_c = aux.nprim(sc);
    const int fa = bs.first_bf(sa), fb = bs.first_bf(sb), fc = aux.first_bf(sc);

    if constexpr (LAB == 0) {
      // (ss|c): E = 1, nherm(0) = 1; no W or E arrays, Hobson SphTransform<LC>
      // hoisted outside the bra primitive-pair loop.
      double acc[ncart(LC)] = {};
      auto run_bra = [&](double p, double base_pref, double Px, double Py, double Pz) {
        const double dx = Px - C[0], dy = Py - C[1], dz = Pz - C[2];
        for (int pc = pc0; pc < pc0 + nprim_c; ++pc) {
          const double g = aux.exponent(pc);
          const double inv_pg = 1.0 / (p + g);
          const double alpha = p * g * inv_pg;
          const double pref = base_pref * aux.coefficient(pc) * Kokkos::sqrt(inv_pg) / g;
          double R[nherm(LC)];
          hermite_coulomb<LC, double>(boys_table, alpha, dx, dy, dz, R, omega2);
          if (aux_pure) {
            double scale = pref;
            if constexpr (LC > 0) {
              const double inv2g = 0.5 / g;
#pragma unroll
              for (int i = 0; i < LC; ++i)
                scale *= inv2g;
              if constexpr (LC & 1)
                scale = -scale;
            }
            static_for<ncart(LC)>([&](auto K) {
              constexpr auto qk = cart_powers(LC, K());
              acc[K()] += scale * R[hermite_index(qk.x, qk.y, qk.z)];
            });
          } else {
            double w[ncart(LC)];
            single_centre_contract<LC, double>(
                false, g, true,
                [&](int x, int y, int z) { return R[hermite_index(x, y, z)]; }, w);
            static_for<ncart(LC)>([&](auto K) { acc[K()] += pref * w[K()]; });
          }
        }
      };
      if constexpr (device_build) {
        const int q0 = prim_off(ip), q1 = prim_off(ip + 1);
        for (int q = q0; q < q1; ++q)
          run_bra(prim_data(q, 0), prim_data(q, 2), prim_data(q, 3), prim_data(q, 4),
                  prim_data(q, 5));
      } else {
        const double A[3] = {bs.center(sa, 0), bs.center(sa, 1), bs.center(sa, 2)};
        const double B[3] = {bs.center(sb, 0), bs.center(sb, 1), bs.center(sb, 2)};
        const double AB2 = (A[0] - B[0]) * (A[0] - B[0]) + (A[1] - B[1]) * (A[1] - B[1]) +
                           (A[2] - B[2]) * (A[2] - B[2]);
        const int pa0 = bs.first_prim(sa), pb0 = bs.first_prim(sb);
        for (int pa = pa0; pa < pa0 + bs.nprim(sa); ++pa)
          for (int pb = pb0; pb < pb0 + bs.nprim(sb); ++pb) {
            const double a = bs.exponent(pa), b = bs.exponent(pb);
            const double p = a + b, ip_ = 1.0 / p;
            const double mu = a * b * ip_ * AB2;
            if (mu > 42.0)
              continue;
            const double base_pref =
                two_pi_5_2 * ip_ * bs.coefficient(pa) * bs.coefficient(pb) * Kokkos::exp(-mu);
            run_bra(p, base_pref, (a * A[0] + b * B[0]) * ip_, (a * A[1] + b * B[1]) * ip_,
                    (a * A[2] + b * B[2]) * ip_);
          }
      }
      auto emit = [&](int f, double v) {
        transform_pair<0, 0>(pure, &v, [&](int i, int j, double tv) {
          if (packed.data())
            packed(pair_offset(ip) + i + j, fc + f - col0) = tv;
          else {
            out(fa + i, fb + j, fc + f) = tv;
            out(fb + j, fa + i, fc + f) = tv;
          }
        });
      };
      if (aux_pure) {
        generated::SphTransform<LC>::apply([&](int k) { return acc[k]; },
                                           [&](int m, double v) { emit(m, v); });
      } else {
        static_for<ncart(LC)>([&](auto K) { emit(K(), acc[K()]); });
      }
      return;
    }

    const int nkc = SPLIT ? 1 : nbf_shell(LC, aux_pure);
    double acc[NKC][NCA * NCB] = {};

    auto run_bra = [&](double p, double h_half, double base_pref, double Px, double Py, double Pz,
                       double PAx, double PAy, double PAz, double PBx, double PBy, double PBz) {
      HermiteE1D<LA, LB, double> E[3];
      E[0].compute(h_half, PAx, PBx);
      E[1].compute(h_half, PAy, PBy);
      E[2].compute(h_half, PAz, PBz);
      const double dx = Px - C[0], dy = Py - C[1], dz = Pz - C[2];
      // W[h][f]: ket function f contracted against R_{h + k}.
      double W[nherm(LAB)][NKC] = {};
      for (int pc = pc0; pc < pc0 + nprim_c; ++pc) {
        const double g = aux.exponent(pc);
        const double inv_pg = 1.0 / (p + g);
        const double alpha = p * g * inv_pg;
        const double pref = base_pref * aux.coefficient(pc) * Kokkos::sqrt(inv_pg) / g;
        double R[nherm(L)];
        hermite_coulomb<L, double>(boys_table, alpha, dx, dy, dz, R, omega2);
        if constexpr (!SPLIT) {
          if (aux_pure) {
            // Hobson: accumulate Cartesian top-level R over aux primitives,
            // transform to pure spherical once after the pc loop.
            double scale = pref;
            if constexpr (LC > 0) {
              const double inv2g = 0.5 / g;
#pragma unroll
              for (int i = 0; i < LC; ++i)
                scale *= inv2g;
              if constexpr (LC & 1)
                scale = -scale;
            }
            if constexpr (STATIC_3C) {
              static_for<nherm(LAB)>([&](auto H) {
                constexpr int h = H();
                constexpr auto tuv = hermite_tuv(h);
                static_for<ncart(LC)>([&](auto K) {
                  constexpr auto q = cart_powers(LC, K());
                  W[h][K()] += scale * R[hermite_index(tuv.x + q.x, tuv.y + q.y, tuv.z + q.z)];
                });
              });
            } else {
              for (int s = 0; s <= LAB; ++s)
                for (int t = s; t >= 0; --t)
                  for (int u = s - t; u >= 0; --u) {
                    const int v = s - t - u;
                    const int h = hermite_index(t, u, v);
#pragma unroll
                    for (int k = 0; k < ncart(LC); ++k) {
                      const auto q = cart_powers(LC, k);
                      W[h][k] += scale * R[hermite_index(t + q.x, u + q.y, v + q.z)];
                    }
                  }
            }
            continue;
          }
        }
        if constexpr (STATIC_3C) {
          static_for<nherm(LAB)>([&](auto H) {
            constexpr int h = H();
            constexpr auto tuv = hermite_tuv(h);
            double w[ncart(LC)];
            single_centre_contract<LC, double>(
                false, g, true,
                [&](int x, int y, int z) {
                  return R[hermite_index(tuv.x + x, tuv.y + y, tuv.z + z)];
                },
                w);
            static_for<ncart(LC)>([&](auto F) { W[h][F()] += pref * w[F()]; });
          });
        } else {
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
      }
      if constexpr (!SPLIT) {
        if (aux_pure) {
          if constexpr (STATIC_3C) {
            static_for<nherm(LAB)>([&](auto H) {
              constexpr int h = H();
              double tmp[NKP];
              generated::SphTransform<LC>::apply([&](int k) { return W[h][k]; },
                                                 [&](int m, double v) { tmp[m] = v; });
              static_for<NKP>([&](auto M) { W[h][M()] = tmp[M()]; });
            });
          } else {
            for (int h = 0; h < nherm(LAB); ++h) {
              double tmp[2 * LC + 1];
              generated::SphTransform<LC>::apply([&](int k) { return W[h][k]; },
                                                 [&](int m, double v) { tmp[m] = v; });
              for (int m = 0; m < 2 * LC + 1; ++m)
                W[h][m] = tmp[m];
            }
          }
        }
      }
      if constexpr (STATIC_3C) {
        auto contract_static = [&](auto NF) {
          constexpr int nf_c = NF();
          static_for<NCA>([&](auto IA) {
            constexpr auto i = cart_powers(LA, IA());
            static_for<NCB>([&](auto IB) {
              constexpr auto j = cart_powers(LB, IB());
              static_for<i.x + j.x + 1>([&](auto T) {
                static_for<i.y + j.y + 1>([&](auto U) {
                  const double etu = E[0](i.x, j.x, T()) * E[1](i.y, j.y, U());
                  static_for<i.z + j.z + 1>([&](auto V) {
                    const double e = etu * E[2](i.z, j.z, V());
                    constexpr int h = hermite_index(T(), U(), V());
                    static_for<nf_c>([&](auto F) { acc[F()][IA() * NCB + IB()] += e * W[h][F()]; });
                  });
                });
              });
            });
          });
        };
        if (aux_pure)
          contract_static(std::integral_constant<int, NKP>{});
        else
          contract_static(std::integral_constant<int, NKC>{});
      } else {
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
    };

    if constexpr (device_build) {
      const int q0 = prim_off(ip), q1 = prim_off(ip + 1);
      for (int q = q0; q < q1; ++q)
        run_bra(prim_data(q, 0), prim_data(q, 1), prim_data(q, 2), prim_data(q, 3),
                prim_data(q, 4), prim_data(q, 5), prim_data(q, 6), prim_data(q, 7),
                prim_data(q, 8), prim_data(q, 9), prim_data(q, 10), prim_data(q, 11));
    } else {
      const double A[3] = {bs.center(sa, 0), bs.center(sa, 1), bs.center(sa, 2)};
      const double B[3] = {bs.center(sb, 0), bs.center(sb, 1), bs.center(sb, 2)};
      const double AB2 = (A[0] - B[0]) * (A[0] - B[0]) + (A[1] - B[1]) * (A[1] - B[1]) +
                         (A[2] - B[2]) * (A[2] - B[2]);
      const int pa0 = bs.first_prim(sa), pb0 = bs.first_prim(sb);
      for (int pa = pa0; pa < pa0 + bs.nprim(sa); ++pa)
        for (int pb = pb0; pb < pb0 + bs.nprim(sb); ++pb) {
          const double a = bs.exponent(pa), b = bs.exponent(pb);
          const double p = a + b, ip_ = 1.0 / p;
          const double mu = a * b * ip_ * AB2;
          if (mu > 42.0)
            continue;
          const double base_pref =
              two_pi_5_2 * ip_ * bs.coefficient(pa) * bs.coefficient(pb) * Kokkos::exp(-mu);
          const double Px = (a * A[0] + b * B[0]) * ip_;
          const double Py = (a * A[1] + b * B[1]) * ip_;
          const double Pz = (a * A[2] + b * B[2]) * ip_;
          run_bra(p, 0.5 * ip_, base_pref, Px, Py, Pz, Px - A[0], Py - A[1], Pz - A[2],
                  Px - B[0], Py - B[1], Pz - B[2]);
        }
    }

    auto emit_f = [&](int f, const double *af) {
      if (packed.data()) {
        const int64_t off = pair_offset(ip);
        const int na = nbf_shell(LA, pure);
        transform_pair<LA, LB>(pure, af, [&](int i, int j, double v) {
          packed(off + i + na * j, fc + f + fsel - col0) = v;
        });
      } else {
        transform_pair<LA, LB>(pure, af, [&](int i, int j, double v) {
          out(fa + i, fb + j, fc + f + fsel) = v;
          out(fb + j, fa + i, fc + f + fsel) = v;
        });
      }
    };
    if constexpr (STATIC_3C) {
      if (aux_pure)
        static_for<NKP>([&](auto F) { emit_f(F(), acc[F()]); });
      else
        static_for<NKC>([&](auto F) { emit_f(F(), acc[F()]); });
    } else {
      for (int f = 0; f < nkc; ++f)
        emit_f(f, acc[f]);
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
  Kokkos::View<const int *, MemSpace> prim_off;
  Kokkos::View<const double *[12], MemSpace> prim_data;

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
        const double mu = a * b * ip_ * AB2;
        if (mu > 42.0)
          continue;
        const double base_pref =
            two_pi_5_2 * ip_ * bs.coefficient(pa) * bs.coefficient(pb) * Kokkos::exp(-mu);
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
          const double inv_pg = 1.0 / (p + g);
          const double alpha = p * g * inv_pg;
          const double pref = base_pref * aux.coefficient(pc) * Kokkos::sqrt(inv_pg) / g;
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
    if (pure) {
      // Hobson's theorem: pure shells only read degree-LP and degree-LQ
      // derivatives; accumulate Cartesian top-level R over all primitive
      // pairs and apply SphTransform<LQ> / SphTransform<LP> once.
      double cart[NP][NQ] = {};
      for (int pp = p0; pp < p0 + aux.nprim(sp); ++pp)
        for (int pq = q0; pq < q0 + aux.nprim(sq); ++pq) {
          const double gp = aux.exponent(pp), gq = aux.exponent(pq);
          const double inv_g = 1.0 / (gp + gq);
          const double alpha = gp * gq * inv_g;
          double scale = two_pi_5_2 * Kokkos::sqrt(inv_g) / (gp * gq) * aux.coefficient(pp) *
                         aux.coefficient(pq);
          if constexpr (LP > 0) {
            const double inv2p = 0.5 / gp;
#pragma unroll
            for (int i = 0; i < LP; ++i)
              scale *= inv2p;
          }
          if constexpr (LQ > 0) {
            const double inv2q = 0.5 / gq;
#pragma unroll
            for (int i = 0; i < LQ; ++i)
              scale *= inv2q;
            if constexpr (LQ & 1)
              scale = -scale;
          }
          double R[nherm(L)];
          hermite_coulomb<L, double>(boys_table, alpha, X[0], X[1], X[2], R, omega2);
          for (int ip_c = 0; ip_c < NP; ++ip_c) {
            const auto p = cart_powers(LP, ip_c);
            for (int iq_c = 0; iq_c < NQ; ++iq_c) {
              const auto q = cart_powers(LQ, iq_c);
              cart[ip_c][iq_c] += scale * R[hermite_index(p.x + q.x, p.y + q.y, p.z + q.z)];
            }
          }
        }
      double tmp[NP][2 * LQ + 1];
      for (int ip_c = 0; ip_c < NP; ++ip_c)
        generated::SphTransform<LQ>::apply([&](int k) { return cart[ip_c][k]; },
                                           [&](int m, double v) { tmp[ip_c][m] = v; });
      for (int fq = 0; fq < nfq; ++fq)
        generated::SphTransform<LP>::apply([&](int k) { return tmp[k][fq]; },
                                           [&](int fp, double v) { acc[fp][fq] = v; });
    } else {
      for (int pp = p0; pp < p0 + aux.nprim(sp); ++pp)
        for (int pq = q0; pq < q0 + aux.nprim(sq); ++pq) {
          const double gp = aux.exponent(pp), gq = aux.exponent(pq);
          const double inv_g = 1.0 / (gp + gq);
          const double alpha = gp * gq * inv_g;
          const double pref = two_pi_5_2 * Kokkos::sqrt(inv_g) / (gp * gq) * aux.coefficient(pp) *
                              aux.coefficient(pq);
          double R[nherm(L)];
          hermite_coulomb<L, double>(boys_table, alpha, X[0], X[1], X[2], R, omega2);
          double W[nherm(LP)][NQ];
          for (int s = 0; s <= LP; ++s)
            for (int t = s; t >= 0; --t)
              for (int u = s - t; u >= 0; --u) {
                const int v = s - t - u;
                single_centre_contract<LQ, double>(
                    false, gq, true,
                    [&](int x, int y, int z) { return R[hermite_index(t + x, u + y, v + z)]; },
                    W[hermite_index(t, u, v)]);
              }
          for (int fq = 0; fq < nfq; ++fq) {
            double w[NP];
            single_centre_contract<LP, double>(
                false, gp, false,
                [&](int x, int y, int z) { return W[hermite_index(x, y, z)][fq]; }, w);
            for (int fp = 0; fp < nfp; ++fp)
              acc[fp][fq] += pref * w[fp];
          }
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

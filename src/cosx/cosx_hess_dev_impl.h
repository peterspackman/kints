#pragma once
// The COSX exchange Hessian's derivative integrals, included only by the
// generated instance files, one class each. Both kernels differentiate the
// potential integrals A_ab(C) = (a| 1/|r - C| |b) through the second shell
// (B, the one of lower l, exponent b) and the point C:
//   d/dB_d (a|b) = 2b (a|b + 1_d) - b_d (a|b - 1_d),
//   d/dC_d sum_t E_t R_t = -sum_t E_t R_(t + e_d),
// the first shell's from translational invariance, d/dA = -d/dB - d/dC.
//
// Both kernels cache the primitive's 1D Hermite E tables in team-shared
// memory (computed once per primitive across all points in the batch), use
// the packed float primitive table on the fp32 path, and factor the 3D
// Hermite contraction z -> y -> x (outer loop over (iz, jz) to reuse the
// z-contracted planes Z[t, u] across all (ix, iy, jx, jy) sharing (iz, jz)).
#include "core/hermite_coulomb.h"
#include "core/kernels_common.h"
#include "cosx/cosx_data.h"
#include <kint/core/hermite.h>
#include <kint/core/indexing.h>
#include <kint/core/spherical.h>
#include <type_traits>

namespace kint::detail {

// Per axis, for powers i (on A) and j (on B): e0 = E^(ij), e1 its first B
// derivative 2b E^(i,j+1) - j E^(i,j-1), and e2 its second.
template <int LA, int LBX, typename T>
KINT_FN void cosx_axis_vectors(const HermiteE1D<LA, LBX, T> &E, int i, int j, T b2, T *e0, T *e1,
                               T *e2) {
  const int n0 = i + j + 1;
  for (int t = 0; t < n0; ++t)
    e0[t] = E(i, j, t);
  if (e1) {
    for (int t = 0; t <= n0; ++t) {
      const T ejp = j + 1 <= LBX ? E(i, j + 1, t) : T(0);
      const T ejm = (j >= 1 && t <= i + j - 1) ? E(i, j - 1, t) : T(0);
      e1[t] = b2 * ejp - T(j) * ejm;
    }
  }
  if (e2) {
    for (int t = 0; t <= n0 + 1; ++t) {
      const T ej = t < n0 ? E(i, j, t) : T(0);
      const T ejp2 = j + 2 <= LBX ? E(i, j + 2, t) : T(0);
      const T ejm2 = (j >= 2 && t <= i + j - 2) ? E(i, j - 2, t) : T(0);
      e2[t] = b2 * (b2 * ejp2 - T(2 * j + 1) * ej) + T(j * (j - 1)) * ejm2;
    }
  }
}

// Triangular index for (t, u) with t + u <= M: s = t + u, s*(s+1)/2 + u.
KINT_FN constexpr int cosx_tri2(int t, int u) {
  const int s = t + u;
  return ((s * (s + 1)) >> 1) + u;
}

// The primitive's exponent for the operator, its prefactor scaled to it
// (erf(omega r) / r when omega2 > 0).
template <typename T> KINT_FN T cosx_attenuated(T p, T omega2, T &pref) {
  if (omega2 > T(0)) {
    const T s = omega2 / (omega2 + p);
    pref *= Kokkos::sqrt(s);
    return s * p;
  }
  return p;
}

// 21 sums reduced at once
struct CosxS21 {
  double v[21];
  KINT_FN CosxS21 &operator+=(const CosxS21 &o) {
    for (int i = 0; i < 21; ++i)
      v[i] += o.v[i];
    return *this;
  }
};

} // namespace kint::detail

template <> struct Kokkos::reduction_identity<kint::detail::CosxS21> {
  KOKKOS_FORCEINLINE_FUNCTION static kint::detail::CosxS21 sum() { return {}; }
};

namespace kint::detail {

// TV_c += (dA/dX_c) V and TU_c += (dA/dX_c) U for the coordinates c of one
// atom: a team per (chunk batch, atom), over the class's pairs with a shell
// on the atom; each thread owns its points' columns. Real: the integrals'
// arithmetic (each pair's derivative block applied in fp64).
template <int LA, int LB, bool PURE, typename Real> struct CosxHessDerivKernel {
  static constexpr bool F32 = std::is_same_v<Real, float>;
  static constexpr int NCA = ncart(LA), NCB = ncart(LB), NAB = NCA * NCB;
  static constexpr int NFA = PURE ? 2 * LA + 1 : NCA, NFB = PURE ? 2 * LB + 1 : NCB;
  static constexpr int L = LA + LB, NE = L + 2;
  static constexpr int NZ = (L + 2) * (L + 3) / 2, NZ0 = (L + 1) * (L + 2) / 2;
  using E1D = HermiteE1D<LA, LB + 1, Real>;
  using EScratch = Kokkos::View<E1D *, typename ExecSpace::scratch_memory_space,
                                Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  CosxHessIntArgs k;
  using Policy = std::conditional_t<device_build,
                                    Kokkos::TeamPolicy<ExecSpace, Kokkos::LaunchBounds<256, 2>>,
                                    Kokkos::TeamPolicy<ExecSpace>>;
  using Team = typename Policy::member_type;

  static size_t scratch_bytes() { return EScratch::shmem_size(3); }

  KINT_FN bool keep(int ip, const float *mF) const {
    return k.cd.screen[COSX_SCREEN * size_t(ip)] * mF[k.cd.pa[ip]] * mF[k.cd.pb[ip]] >=
           float(k.thr);
  }

  KINT_FN void operator()(const Team &team) const {
    const int bl = team.league_rank() / k.natom, A = team.league_rank() % k.natom;
    const int b = k.b0 + bl;
    const int s0 = k.bo[b], np = k.bo[b + 1] - s0;
    const float *mF = k.maxF + size_t(bl) * k.nshell;
    const int q0 = k.atom_off[A], q1 = k.atom_off[A + 1];
    EScratch sE(team.team_scratch(0), 3);
    if constexpr (!device_build) {
      // Host: loop pairs and primitives outer so sE[0..2] is computed once per
      // primitive across all np points of the batch.
      for (int qi = q0; qi < q1; ++qi) {
        const int ip = k.atom_pairs[qi];
        if (!keep(ip, mF))
          continue;
        const int sa = k.cd.pa[ip], sb = k.cd.pb[ip];
        const bool onA = k.shell_atom[sa] == A, onB = k.shell_atom[sb] == A;
        const bool needB = !(onA && onB), needC = onA;
        const int fa = k.first_bf[sa], fb = k.first_bf[sb];
        const bool off = sa != sb;
        const size_t ld = size_t(k.np), cs = size_t(k.nbf) * ld;
        for (int q = k.cd.prim_off[ip]; q < k.cd.prim_off[ip + 1]; ++q) {
          for (int d = 0; d < 3; ++d) {
            if constexpr (F32) {
              const float *pr = k.cd.primf + 16 * size_t(q);
              sE[d].compute(pr[14], pr[8 + d], pr[11 + d]);
            } else {
              const double *pr = k.cd.prim + 11 * size_t(q);
              sE[d].compute(0.5 / pr[0], pr[5 + d], pr[8 + d]);
            }
          }
          Real p, pref;
          float P_hi[3] = {}, P_lo[3] = {};
          double Pd[3] = {};
          if constexpr (F32) {
            const float *pr = k.cd.primf + 16 * size_t(q);
            p = pr[0];
            pref = pr[1];
            for (int d = 0; d < 3; ++d) {
              P_hi[d] = pr[2 + d];
              P_lo[d] = pr[5 + d];
            }
          } else {
            const double *pr = k.cd.prim + 11 * size_t(q);
            p = pr[0];
            pref = pr[1];
            for (int d = 0; d < 3; ++d)
              Pd[d] = pr[2 + d];
          }
          const Real alpha = cosx_attenuated<Real>(p, Real(k.omega2), pref);
          const Real b2 = Real(2.0 * k.ab[2 * size_t(q) + 1]);
          const Real sB = needB ? (onA ? -pref : pref) : Real(0);
          const Real sC = needC ? pref : Real(0);
          for (int t = 0; t < np; ++t) {
            const int gp = s0 + t, g = gp - k.g0;
            Real PC[3];
            if constexpr (F32) {
              for (int d = 0; d < 3; ++d) {
                const double cv = k.pts[4 * size_t(gp) + d];
                const float chi = float(cv), clo = float(cv - double(chi));
                PC[d] = (P_hi[d] - chi) + (P_lo[d] - clo);
              }
            } else {
              for (int d = 0; d < 3; ++d)
                PC[d] = Pd[d] - k.pts[4 * size_t(gp) + d];
            }
            Real dX[3][NAB];
            for (int d = 0; d < 3; ++d)
              for (int i = 0; i < NAB; ++i)
                dX[d][i] = Real(0);
            accum_prim(alpha, b2, sB, sC, needB, needC, PC, sE.data(), dX);
            scatter(A, fa, fb, off, g, ld, cs, dX);
          }
        }
      }
      return;
    }
    const int tid = team.team_rank(), nt = team.team_size();
    for (int tbase = 0; tbase < np; tbase += nt) {
      const int t = tbase + tid;
      const bool on = t < np;
      const int gp = on ? (s0 + t) : s0;
      const int g = gp - k.g0;
      double C[3];
      float Cf[6];
      if constexpr (F32) {
        for (int d = 0; d < 3; ++d) {
          const double cv = k.pts[4 * size_t(gp) + d];
          Cf[d] = float(cv);
          Cf[3 + d] = float(cv - double(Cf[d]));
          C[d] = 0.0;
        }
      } else {
        for (int d = 0; d < 3; ++d) {
          C[d] = k.pts[4 * size_t(gp) + d];
          Cf[d] = Cf[3 + d] = 0.0f;
        }
      }
      for (int qi = q0; qi < q1; ++qi) {
        const int ip = k.atom_pairs[qi];
        if (keep(ip, mF))
          pair(team, ip, A, on, g, C, Cf, sE.data());
      }
    }
  }

  KINT_FN void accum_prim(Real alpha, Real b2, Real sB, Real sC, bool needB, bool needC,
                          const Real *PC, const E1D *sE, Real dX[3][NAB]) const {
    Real R[nherm(L + 1)];
    if constexpr (F32)
      hermite_coulomb<L + 1, float>(k.boys_f32, alpha, PC[0], PC[1], PC[2], R);
    else
      hermite_coulomb<L + 1, double>(k.boys, alpha, PC[0], PC[1], PC[2], R);

    // Factorized z -> y -> x contraction with fused single v-loop over R.
    Real Z0[NZ], ZB[NZ0], ZC[NZ0];
    for (int iz = 0; iz <= LA; ++iz) {
      for (int jz = 0; jz <= LB; ++jz) {
        const int nz0 = iz + jz + 1;
        const int Lxy = L - iz - jz;
        Real ez0[NE], ez1[NE];
        cosx_axis_vectors<LA, LB + 1, Real>(sE[2], iz, jz, b2, ez0, needB ? ez1 : nullptr, nullptr);
        for (int t = 0; t <= Lxy + 1; ++t) {
          for (int u = 0; u <= Lxy + 1 - t; ++u) {
            const int s = t + u;
            const int tu = cosx_tri2(t, u);
            const int vmax = Kokkos::min(nz0, L + 1 - s);
            Real z0 = 0, zb = 0, zc = 0;
            for (int v = 0; v <= vmax; ++v) {
              const Real rv = R[hermite_index(t, u, v)];
              if (v < nz0)
                z0 += ez0[v] * rv;
              if (s <= Lxy) {
                if (needB)
                  zb += ez1[v] * rv;
                if (needC && v >= 1)
                  zc += ez0[v - 1] * rv;
              }
            }
            Z0[tu] = z0;
            if (s <= Lxy) {
              if (needB)
                ZB[tu] = zb;
              if (needC)
                ZC[tu] = zc;
            }
          }
        }
        for (int iy = 0; iy <= LA - iz; ++iy) {
          const int ix = LA - iz - iy;
          const int ia = cart_index(ix, iy, iz);
          for (int jy = 0; jy <= LB - jz; ++jy) {
            const int jx = LB - jz - jy;
            const int ib = cart_index(jx, jy, jz);
            const int nx0 = ix + jx + 1, ny0 = iy + jy + 1;
            Real ex0[NE], ex1[NE], ey0[NE], ey1[NE];
            cosx_axis_vectors<LA, LB + 1, Real>(sE[0], ix, jx, b2, ex0, needB ? ex1 : nullptr,
                                                nullptr);
            cosx_axis_vectors<LA, LB + 1, Real>(sE[1], iy, jy, b2, ey0, needB ? ey1 : nullptr,
                                                nullptr);
            Real vxB = 0, vxC = 0, vyB = 0, vyC = 0, vzB = 0, vzC = 0;
            for (int t = 0; t <= nx0; ++t) {
              Real y0 = 0;
              for (int u = 0; u < ny0; ++u)
                y0 += ey0[u] * Z0[cosx_tri2(t, u)];
              if (needB)
                vxB += ex1[t] * y0;
              if (needC && t > 0)
                vxC += ex0[t - 1] * y0;
              if (t < nx0) {
                const Real ex = ex0[t];
                if (needB) {
                  Real y1 = 0, yz = 0;
                  for (int u = 0; u <= ny0; ++u)
                    y1 += ey1[u] * Z0[cosx_tri2(t, u)];
                  for (int u = 0; u < ny0; ++u)
                    yz += ey0[u] * ZB[cosx_tri2(t, u)];
                  vyB += ex * y1;
                  vzB += ex * yz;
                }
                if (needC) {
                  Real y1 = 0, yz = 0;
                  for (int u = 0; u < ny0; ++u) {
                    y1 += ey0[u] * Z0[cosx_tri2(t, u + 1)];
                    yz += ey0[u] * ZC[cosx_tri2(t, u)];
                  }
                  vyC += ex * y1;
                  vzC += ex * yz;
                }
              }
            }
            const int iab = ia * NCB + ib;
            dX[0][iab] += sB * vxB + sC * vxC;
            dX[1][iab] += sB * vyB + sC * vyC;
            dX[2][iab] += sB * vzB + sC * vzC;
          }
        }
      }
    }
  }

  KINT_FN void scatter(int A, int fa, int fb, bool off, int g, size_t ld, size_t cs,
                       const Real dX[3][NAB]) const {
    for (int d = 0; d < 3; ++d) {
      double tmp[NCA][NFB], blk[NFA][NFB];
      for (int ia = 0; ia < NCA; ++ia)
        to_shell_functions<LB, PURE>(
            [&](int c) { return double(dX[d][ia * NCB + c]); },
            [&](int j, double v) { tmp[ia][j] = v; });
      for (int j = 0; j < NFB; ++j)
        to_shell_functions<LA, PURE>(
            [&](int c) { return tmp[c][j]; }, [&](int i, double v) { blk[i][j] = v; });
      double *tv = k.TV + (3 * A + d) * cs, *tu = k.TU + (3 * A + d) * cs;
      for (int i = 0; i < NFA; ++i) {
        double sv = 0, su = 0;
        for (int j = 0; j < NFB; ++j) {
          sv += blk[i][j] * k.V[g + ld * (fb + j)];
          su += blk[i][j] * k.U[g + ld * (fb + j)];
        }
        tv[g + ld * (fa + i)] += sv;
        tu[g + ld * (fa + i)] += su;
      }
      if (off)
        for (int j = 0; j < NFB; ++j) {
          double sv = 0, su = 0;
          for (int i = 0; i < NFA; ++i) {
            sv += blk[i][j] * k.V[g + ld * (fa + i)];
            su += blk[i][j] * k.U[g + ld * (fa + i)];
          }
          tv[g + ld * (fb + j)] += sv;
          tu[g + ld * (fb + j)] += su;
        }
    }
  }

  KINT_FN void pair(const Team &team, int ip, int A, bool on, int g, const double *C,
                    const float *Cf, E1D *sE) const {
    const int sa = k.cd.pa[ip], sb = k.cd.pb[ip];
    const bool onA = k.shell_atom[sa] == A, onB = k.shell_atom[sb] == A;
    const bool needB = !(onA && onB), needC = onA;
    Real dX[3][NAB];
    if (on) {
      for (int d = 0; d < 3; ++d)
        for (int i = 0; i < NAB; ++i)
          dX[d][i] = Real(0);
    }
    const int tid = team.team_rank(), nt = team.team_size();
    for (int q = k.cd.prim_off[ip]; q < k.cd.prim_off[ip + 1]; ++q) {
      team.team_barrier();
      for (int d = tid; d < 3; d += nt) {
        if constexpr (F32) {
          const float *pr = k.cd.primf + 16 * size_t(q);
          sE[d].compute(pr[14], pr[8 + d], pr[11 + d]);
        } else {
          const double *pr = k.cd.prim + 11 * size_t(q);
          sE[d].compute(0.5 / pr[0], pr[5 + d], pr[8 + d]);
        }
      }
      team.team_barrier();
      if (!on)
        continue;

      Real p, pref, PC[3];
      if constexpr (F32) {
        const Float4 *r = reinterpret_cast<const Float4 *>(k.cd.primf + 16 * size_t(q));
        const Float4 r0 = r[0], r1 = r[1];
        p = r0.x;
        pref = r0.y;
        PC[0] = (r0.z - Cf[0]) + (r1.y - Cf[3]);
        PC[1] = (r0.w - Cf[1]) + (r1.z - Cf[4]);
        PC[2] = (r1.x - Cf[2]) + (r1.w - Cf[5]);
      } else {
        const double *pr = k.cd.prim + 11 * size_t(q);
        p = pr[0];
        pref = pr[1];
        PC[0] = pr[2] - C[0];
        PC[1] = pr[3] - C[1];
        PC[2] = pr[4] - C[2];
      }
      const Real alpha = cosx_attenuated<Real>(p, Real(k.omega2), pref);
      const Real b2 = Real(2.0 * k.ab[2 * size_t(q) + 1]);
      const Real sB = needB ? (onA ? -pref : pref) : Real(0);
      const Real sC = needC ? pref : Real(0);
      accum_prim(alpha, b2, sB, sC, needB, needC, PC, sE, dX);
    }
    if (!on)
      return;
    scatter(A, k.first_bf[sa], k.first_bf[sb], sa != sb, g, size_t(k.np),
            size_t(k.nbf) * size_t(k.np), dX);
  }
};

// sum_g sum_ab W_ab d2 A_ab / dX dY, W = w (u_a v_b + v_a u_b) (halved for
// one shell twice), for X, Y among the pair's centres and the point, which
// moves with its atom. A team of NW warps per (chunk batch, segment of the
// class's pairs), a warp per pair with its lanes over the batch's points;
// each primitive's 1D Hermite E tables live in team-shared memory (computed
// once per primitive across all points in the batch).
template <int LA, int LB, bool PURE, typename Real> struct CosxHessSecondKernel {
  static constexpr bool F32 = std::is_same_v<Real, float>;
  static constexpr int NCA = ncart(LA), NCB = ncart(LB), NAB = NCA * NCB;
  static constexpr int NFA = PURE ? 2 * LA + 1 : NCA, NFB = PURE ? 2 * LB + 1 : NCB;
  static constexpr int L = LA + LB, NT = L + 3;
  static constexpr int NZ = (L + 3) * (L + 4) / 2, NZ1 = (L + 2) * (L + 3) / 2,
                       NZ0 = (L + 1) * (L + 2) / 2;
  static constexpr int NW = device_build ? 4 : 1, LANES = device_build ? 32 : 1;
  using E1D = HermiteE1D<LA, LB + 2, Real>;
  using EScratch = Kokkos::View<E1D *, typename ExecSpace::scratch_memory_space,
                                Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  CosxHessIntArgs k;
  using Policy = std::conditional_t<device_build,
                                    Kokkos::TeamPolicy<ExecSpace, Kokkos::LaunchBounds<128, 4>>,
                                    Kokkos::TeamPolicy<ExecSpace>>;
  using Team = typename Policy::member_type;

  static size_t scratch_bytes() { return EScratch::shmem_size(3 * size_t(NW)); }

  KINT_FN bool keep(int ip, const float *mF) const {
    return k.cd.screen[COSX_SCREEN * size_t(ip)] * mF[k.cd.pa[ip]] * mF[k.cd.pb[ip]] >=
           float(k.thr);
  }

  KINT_FN void operator()(const Team &team) const {
    const int row = team.league_rank(), bl = row / k.nseg, seg = row % k.nseg;
    const int b = k.b0 + bl, P = k.batch_atom[b];
    const int s0 = k.bo[b], np = k.bo[b + 1] - s0;
    const int per = (k.cd.npairs + k.nseg - 1) / k.nseg;
    const int q0 = seg * per, q1 = Kokkos::min(k.cd.npairs, q0 + per);
    const float *mF = k.maxF + size_t(bl) * k.nshell;
    const int w = team.team_rank();
    const int n3 = 3 * k.natom;
    double *H = k.rows + (size_t(row) * NW + w) * n3 * n3;
    EScratch allE(team.team_scratch(0), 3 * size_t(NW));
    E1D *sE = allE.data() + 3 * w;
    for (int ip = q0 + w; ip < q1; ip += NW) {
      if (!keep(ip, mF))
        continue;
      const int sa = k.cd.pa[ip], sb = k.cd.pb[ip];
      const int fa = k.first_bf[sa], fb = k.first_bf[sb];
      const Real half = sa == sb ? Real(0.5) : Real(1);
      CosxS21 res{};
      for (int q = k.cd.prim_off[ip]; q < k.cd.prim_off[ip + 1]; ++q) {
        Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, 3), [&](const int d) {
          if constexpr (F32) {
            const float *pr = k.cd.primf + 16 * size_t(q);
            sE[d].compute(pr[14], pr[8 + d], pr[11 + d]);
          } else {
            const double *pr = k.cd.prim + 11 * size_t(q);
            sE[d].compute(0.5 / pr[0], pr[5 + d], pr[8 + d]);
          }
        });
        Real p, pref;
        float P_hi[3] = {}, P_lo[3] = {};
        double Pd[3] = {};
        if constexpr (F32) {
          const Float4 *r = reinterpret_cast<const Float4 *>(k.cd.primf + 16 * size_t(q));
          const Float4 r0 = r[0], r1 = r[1];
          p = r0.x;
          pref = r0.y;
          P_hi[0] = r0.z;
          P_hi[1] = r0.w;
          P_hi[2] = r1.x;
          P_lo[0] = r1.y;
          P_lo[1] = r1.z;
          P_lo[2] = r1.w;
        } else {
          const double *pr = k.cd.prim + 11 * size_t(q);
          p = pr[0];
          pref = pr[1];
          Pd[0] = pr[2];
          Pd[1] = pr[3];
          Pd[2] = pr[4];
        }
        const Real alpha = cosx_attenuated<Real>(p, Real(k.omega2), pref);
        const Real b2 = Real(2.0 * k.ab[2 * size_t(q) + 1]);
        CosxS21 qres{};
        Kokkos::parallel_reduce(
            Kokkos::ThreadVectorRange(team, np),
            [&](const int t, CosxS21 &a) {
              point_prim(fa, fb, half, s0 + t, alpha, pref, b2, P_hi, P_lo, Pd, sE, a.v);
            },
            Kokkos::Sum<CosxS21>(qres));
        res += qres;
      }
      add(team, H, n3, ip, P, res.v);
    }
  }

  // Add the pair's 3x3 blocks over (A, B, point) directly into H on lane 0
  // (avoids 1.3 KB of per-lane blk/M scratch).
  KINT_FN void add(const Team &team, double *H, int n3, int ip, int P, const double *s) const {
    Kokkos::single(Kokkos::PerThread(team), [&]() {
      constexpr int sym3[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
      const int at[3] = {k.shell_atom[k.cd.pa[ip]], k.shell_atom[k.cd.pb[ip]], P};
      for (int d = 0; d < 3; ++d) {
        const int rA = 3 * at[0] + d, rB = 3 * at[1] + d, rC = 3 * at[2] + d;
        for (int f = 0; f < 3; ++f) {
          const double bb = s[sym3[d][f]];
          const double bc = s[6 + 3 * d + f];
          const double cb = s[6 + 3 * f + d];
          const double cc = s[15 + sym3[d][f]];
          const double ab = -bb - cb;
          const double ac = -bc - cc;
          const double ba = -bb - bc;
          const double ca = -cb - cc;
          const double aa = -ab - ac;
          const size_t cA = size_t(n3) * (3 * at[0] + f);
          const size_t cB = size_t(n3) * (3 * at[1] + f);
          const size_t cC = size_t(n3) * (3 * at[2] + f);
          H[rA + cA] += aa;
          H[rA + cB] += ab;
          H[rA + cC] += ac;
          H[rB + cA] += ba;
          H[rB + cB] += bb;
          H[rB + cC] += bc;
          H[rC + cA] += ca;
          H[rC + cB] += cb;
          H[rC + cC] += cc;
        }
      }
    });
  }

  KINT_FN void point_prim(int fa, int fb, Real half, int gp, Real alpha, Real pref, Real b2,
                          const float *P_hi, const float *P_lo, const double *Pd, const E1D *sE,
                          double *acc) const {
    const int g = gp - k.g0;
    const size_t ld = size_t(k.np);
    const Real w = Real(k.pts[4 * size_t(gp) + 3]) * half * pref;
    if (w == Real(0))
      return;
    Real Wc[NAB];
    {
      Real ws[NFA * NFB], tb[NFA * NCB];
      for (int i = 0; i < NFA; ++i) {
        const Real ua = Real(k.U[g + ld * (fa + i)]), va = Real(k.V[g + ld * (fa + i)]);
        for (int j = 0; j < NFB; ++j)
          ws[i * NFB + j] =
              w * (ua * Real(k.V[g + ld * (fb + j)]) + va * Real(k.U[g + ld * (fb + j)]));
      }
      for (int i = 0; i < NFA; ++i)
        from_shell_functions<LB, PURE>(
            [&](int j) { return ws[i * NFB + j]; },
            [&](int cb, Real v) { tb[i * NCB + cb] = v; });
      for (int cb = 0; cb < NCB; ++cb)
        from_shell_functions<LA, PURE>(
            [&](int i) { return tb[i * NCB + cb]; },
            [&](int ca, Real v) { Wc[ca * NCB + cb] = v; });
    }
    Real PC[3];
    if constexpr (F32) {
      for (int d = 0; d < 3; ++d) {
        const double cv = k.pts[4 * size_t(gp) + d];
        const float chi = float(cv), clo = float(cv - double(chi));
        PC[d] = (P_hi[d] - chi) + (P_lo[d] - clo);
      }
    } else {
      for (int d = 0; d < 3; ++d)
        PC[d] = Pd[d] - k.pts[4 * size_t(gp) + d];
    }
    Real R[nherm(L + 2)];
    if constexpr (F32)
      hermite_coulomb<L + 2, float>(k.boys_f32, alpha, PC[0], PC[1], PC[2], R);
    else
      hermite_coulomb<L + 2, double>(k.boys, alpha, PC[0], PC[1], PC[2], R);

    Real sum[21] = {};
    Real Z00[NZ], Z10[NZ1], Z01[NZ1], Z20[NZ0], Z11[NZ0], Z02[NZ0];
    for (int iz = 0; iz <= LA; ++iz) {
      for (int jz = 0; jz <= LB; ++jz) {
        const int nz0 = iz + jz + 1;
        const int Lxy = L - iz - jz;
        Real ez0[NT], ez1[NT], ez2[NT];
        cosx_axis_vectors<LA, LB + 2, Real>(sE[2], iz, jz, b2, ez0, ez1, ez2);
        for (int t = 0; t <= Lxy + 2; ++t) {
          for (int u = 0; u <= Lxy + 2 - t; ++u) {
            const int s = t + u;
            const int tu = cosx_tri2(t, u);
            const int vmax = Kokkos::min(nz0 + 1, L + 2 - s);
            Real z00 = 0, z10 = 0, z01 = 0, z20 = 0, z11 = 0, z02 = 0;
            for (int v = 0; v <= vmax; ++v) {
              const Real rv = R[hermite_index(t, u, v)];
              if (v < nz0)
                z00 += ez0[v] * rv;
              if (s <= Lxy + 1) {
                if (v <= nz0)
                  z10 += ez1[v] * rv;
                if (v >= 1 && v <= nz0)
                  z01 += ez0[v - 1] * rv;
              }
              if (s <= Lxy) {
                z20 += ez2[v] * rv;
                if (v >= 1)
                  z11 += ez1[v - 1] * rv;
                if (v >= 2)
                  z02 += ez0[v - 2] * rv;
              }
            }
            Z00[tu] = z00;
            if (s <= Lxy + 1) {
              Z10[tu] = z10;
              Z01[tu] = z01;
            }
            if (s <= Lxy) {
              Z20[tu] = z20;
              Z11[tu] = z11;
              Z02[tu] = z02;
            }
          }
        }
        for (int iy = 0; iy <= LA - iz; ++iy) {
          const int ix = LA - iz - iy;
          const int ia = cart_index(ix, iy, iz);
          for (int jy = 0; jy <= LB - jz; ++jy) {
            const int jx = LB - jz - jy;
            const int ib = cart_index(jx, jy, jz);
            const Real wab = Wc[ia * NCB + ib];
            if (wab == Real(0))
              continue;
            const int nx0 = ix + jx + 1, ny0 = iy + jy + 1;
            Real ex0[NT], ex1[NT], ex2[NT], ey0[NT], ey1[NT], ey2[NT];
            cosx_axis_vectors<LA, LB + 2, Real>(sE[0], ix, jx, b2, ex0, ex1, ex2);
            cosx_axis_vectors<LA, LB + 2, Real>(sE[1], iy, jy, b2, ey0, ey1, ey2);
            for (int t = 0; t <= nx0 + 1; ++t) {
              Real y00 = 0;
              for (int u = 0; u < ny0; ++u)
                y00 += ey0[u] * Z00[cosx_tri2(t, u)];
              const Real wy = wab * y00;
              sum[0] += wy * ex2[t];
              if (t > 0)
                sum[6] -= wy * ex1[t - 1];
              if (t >= 2)
                sum[15] += wy * ex0[t - 2];

              if (t <= nx0) {
                Real y10 = 0, y01 = 0, yz10 = 0, yz01 = 0;
                for (int u = 0; u <= ny0; ++u)
                  y10 += ey1[u] * Z00[cosx_tri2(t, u)];
                for (int u = 0; u < ny0; ++u) {
                  const int tu = cosx_tri2(t, u);
                  y01 += ey0[u] * Z00[cosx_tri2(t, u + 1)];
                  yz10 += ey0[u] * Z10[tu];
                  yz01 += ey0[u] * Z01[tu];
                }
                const Real wx1 = wab * ex1[t];
                sum[1] += wx1 * y10;
                sum[2] += wx1 * yz10;
                sum[7] -= wx1 * y01;
                sum[8] -= wx1 * yz01;
                if (t > 0) {
                  const Real wx0 = wab * ex0[t - 1];
                  sum[9] -= wx0 * y10;
                  sum[12] -= wx0 * yz10;
                  sum[16] += wx0 * y01;
                  sum[17] += wx0 * yz01;
                }
              }

              if (t < nx0) {
                const Real wx = wab * ex0[t];
                Real y20 = 0, y11 = 0, y1z0 = 0, y1z1 = 0;
                Real y02 = 0, y0z2 = 0, y0z11 = 0, y0z02 = 0, y01z10 = 0, y01z01 = 0;
                for (int u = 0; u <= ny0 + 1; ++u)
                  y20 += ey2[u] * Z00[cosx_tri2(t, u)];
                for (int u = 0; u <= ny0; ++u) {
                  const int tu = cosx_tri2(t, u);
                  y11 += ey1[u] * Z00[cosx_tri2(t, u + 1)];
                  y1z0 += ey1[u] * Z10[tu];
                  y1z1 += ey1[u] * Z01[tu];
                }
                for (int u = 0; u < ny0; ++u) {
                  const int tu = cosx_tri2(t, u);
                  const int tu1 = cosx_tri2(t, u + 1);
                  y02 += ey0[u] * Z00[cosx_tri2(t, u + 2)];
                  y0z2 += ey0[u] * Z20[tu];
                  y0z11 += ey0[u] * Z11[tu];
                  y0z02 += ey0[u] * Z02[tu];
                  y01z10 += ey0[u] * Z10[tu1];
                  y01z01 += ey0[u] * Z01[tu1];
                }
                sum[3] += wx * y20;
                sum[4] += wx * y1z0;
                sum[5] += wx * y0z2;
                sum[10] -= wx * y11;
                sum[11] -= wx * y1z1;
                sum[13] -= wx * y01z10;
                sum[14] -= wx * y0z11;
                sum[18] += wx * y02;
                sum[19] += wx * y01z01;
                sum[20] += wx * y0z02;
              }
            }
          }
        }
      }
    }
    for (int i = 0; i < 21; ++i)
      acc[i] += double(sum[i]);
  }
};

template <int LA, int LB, bool PURE> void launch_cosx_hess_deriv(const CosxHessIntArgs &a) {
  if (a.nb <= 0 || a.cd.npairs <= 0)
    return;
  auto run = [&](auto real) {
    using K = CosxHessDerivKernel<LA, LB, PURE, decltype(real)>;
    Kokkos::parallel_for(
        "kint::cosx::hess_deriv",
        typename K::Policy(a.nb * a.natom, a.team)
            .set_scratch_size(0, Kokkos::PerTeam(K::scratch_bytes())),
        K{a});
  };
  if (a.f32)
    run(0.0f);
  else
    run(0.0);
}

template <int LA, int LB, bool PURE> void launch_cosx_hess_second(const CosxHessIntArgs &a) {
  if (a.nb <= 0 || a.cd.npairs <= 0)
    return;
  auto run = [&](auto real) {
    using K = CosxHessSecondKernel<LA, LB, PURE, decltype(real)>;
    Kokkos::parallel_for(
        "kint::cosx::hess_second",
        typename K::Policy(a.nb * a.nseg, K::NW, K::LANES)
            .set_scratch_size(0, Kokkos::PerTeam(K::scratch_bytes())),
        K{a});
  };
  if (a.f32)
    run(0.0f);
  else
    run(0.0);
}

} // namespace kint::detail

#define KINT_INSTANTIATE_COSX_HESS_DEV(LA, LB, PURE)                                               \
  template void launch_cosx_hess_deriv<LA, LB, PURE>(const CosxHessIntArgs &a);                    \
  template void launch_cosx_hess_second<LA, LB, PURE>(const CosxHessIntArgs &a);

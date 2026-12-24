#pragma once
#include "cosx/cosx_data.h"
#include "cosx/kernels_collocation.h"
#include "integrals/kernels_potential.h"
#include <kint/grid.h>
#include <type_traits>

namespace kint::detail {

// G[g, a] += sum_b A_ab(g) F[g, b] (and the transpose when a != b) for the
// class (LA, LB) pairs that pass the screen on each batch, the potential
// integrals by algorithm A. One team per (batch, segment of the pair list);
// each thread owns a point.
template <int LA, int LB, typename T, bool PURE, PotAlgo A, int ND = 1> struct CosxEspKernel {
  static constexpr int NCA = ncart(LA), NCB = ncart(LB), L = LA + LB;
  static constexpr int NFA = PURE ? 2 * LA + 1 : NCA, NFB = PURE ? 2 * LB + 1 : NCB;
  static constexpr int TILE = 512;
  CosxClassData cd;
  CosxGridData gd;
  const int *first_bf;
  const double *centers; // [nshell][3] row-major
  const T *boys_table;
  const T *rys_table;
  const float *maxF; // [nbatch_chunk][nshell]
  const float *nF;   // [nbatch_chunk][nshell]
  const int *sel;    // the selected bin (K builds), else null
  const T *F;        // chunk, point-fastest, ld
  T *G;              // accumulated in the working precision
  int nbf, nshell, b0, g0, ld, nseg;
  size_t slab; // G slab stride: segment s of a batch writes G + s * slab
  double thr;
  double omega2; // the operator: erf(omega r) / r for omega2 = omega^2 > 0, else 1/r
  // per batch of this class, in launch order: the batch index (global), and
  // the surviving pairs each segment evaluated ([nbatch][nslab], global batch)
  const int *order;
  int *work;
  int nslab;
  // ND F columns per integral (see CosxEspLaunch): F_d = F + d fstride
  // (leading dimension ldf), G_d = G + d gstride
  int ldf{0}, fp{1}; // F's function and point strides
  size_t fstride{0}, gstride{0};
  bool product{false}; // the screen: charge bound times both shells' maxF against thr
  int ngroup{1};
  bool count_work{true};

  using Team = Kokkos::TeamPolicy<ExecSpace>::member_type;
  using ListView =
      Kokkos::View<PairEntry *, Kokkos::LayoutRight, typename ExecSpace::scratch_memory_space,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  static size_t scratch_bytes() { return ListView::shmem_size(TILE); }

  KOKKOS_FORCEINLINE_FUNCTION void add(T *x, T v) const { *x += v; }

  // Whether pair ip is evaluated on chunk batch bl (sphere sph): K builds
  // (sel set) keep items whose bound lies above the selected bin, istar;
  // gradients those whose charge bound times the larger of the shells'
  // max |F| reaches the cutoff.
  KOKKOS_FORCEINLINE_FUNCTION bool keep(int ip, int bl, const float *sph, float cutoff,
                                        int istar) const {
    const float *f = cd.screen + COSX_SCREEN * size_t(ip);
    const int a = cd.pa[ip], b = cd.pb[ip];
    if (sel) {
      const float *n = nF + size_t(bl) * nshell;
      return cosx_bin(cosx_item_bound(f, sph, n[a], n[b], a == b)) > istar;
    }
    const float *mF = maxF + size_t(bl) * nshell;
    if (product)
      return f[0] * mF[a] * mF[b] >= cutoff;
    return f[0] * Kokkos::fmax(mF[a], mF[b]) >= cutoff;
  }

  // Rys contracts each root's factors with F directly, so it holds the first
  // shell's F and G as Cartesian components.
  static constexpr bool RYS = A == PotAlgo::Rys;

  // league: (batch, segment, column group); group gi takes the ND columns
  // from gi ND on
  KINT_FN void operator()(const Team &team) const {
    const int gi = team.league_rank() % ngroup, r = team.league_rank() / ngroup;
    run(team, r, F + size_t(gi) * ND * fstride, G + size_t(gi) * ND * gstride,
        gi == 0 && count_work);
  }

  KINT_FN void run(const Team &team, const int r, const T *Fp, T *Gp, bool do_count) const {
    constexpr int NA = RYS ? NCA : NFA;
    const int seg = r % nseg;
    const int b = order[b0 + r / nseg], bl = b - b0;
    const int s0 = gd.bo[b], np = gd.bo[b + 1] - s0;
    T *Gs = Gp + seg * slab;
    const double *sd = gd.sphere + 5 * size_t(b);
    const float sph[4] = {float(sd[0]), float(sd[1]), float(sd[2]), float(sd[3])};
    const float cutoff = float(product ? thr : thr * Kokkos::sqrt(sd[4]));
    const int istar = sel ? *sel : 0;
    ListView list(team.team_scratch(0), int(TILE));
    int count = 0;
    for (int t0 = seg * int(TILE); t0 < cd.npairs; t0 += nseg * int(TILE)) {
      const int nt = Kokkos::min(int(TILE), cd.npairs - t0);
      int nkeep = 0;
      Kokkos::parallel_scan(
          Kokkos::TeamThreadRange(team, nt),
          [&](const int k, int &acc, const bool final) {
            const int ip = t0 + k;
            const bool on = keep(ip, bl, sph, cutoff, istar);
            if (final && on) {
              list(acc) = PairEntry{first_bf[cd.pa[ip]], first_bf[cd.pb[ip]], cd.prim_off[ip],
                                    cd.prim_off[ip + 1]};
            }
            acc += on;
          },
          nkeep);
      team.team_barrier();
      count += nkeep;
      // Each point runs over the survivors in order; the first shell's F
      // and G stay in registers while it repeats (pairs are sorted by it).
      Kokkos::parallel_for(Kokkos::TeamThreadRange(team, np), [&](const int t) {
        const int gp = s0 + t, g = gp - g0;
        const double *pd = gd.pts + 4 * size_t(gp);
        T C[3], Cl[3];
        for (int d = 0; d < 3; ++d) {
          C[d] = T(pd[d]);
          Cl[d] = T(pd[d] - double(C[d])); // zero in fp64
        }
        if constexpr (ND > 1) {
          int cur = -1;
          T Fa[ND][NFA], Ga[ND][NFA];
          for (int k = 0; k < nkeep; ++k) {
            const PairEntry e = list(k);
            if (e.fa != cur) {
              flush_nd(Gs, cur, g, Ga);
              cur = e.fa;
#pragma unroll
              for (int d = 0; d < ND; ++d)
#pragma unroll
                for (int i = 0; i < NFA; ++i) {
                  Fa[d][i] = Fp[d * fstride + fp * g + ldf * size_t(e.fa + i)];
                  Ga[d][i] = T(0);
                }
            }
            point_nd(Fp, Gs, e.fa, e.fb, e.k0, e.k1, g, C, Cl, Fa, Ga);
          }
          flush_nd(Gs, cur, g, Ga);
          return;
        }
        int cur = -1;
        T Fa[NA], Ga[NA];
        for (int k = 0; k < nkeep; ++k) {
          const PairEntry e = list(k);
          if (e.fa != cur) {
            flush(Gs, cur, g, Ga);
            cur = e.fa;
            if constexpr (RYS) {
              T f[NFA];
#pragma unroll
              for (int i = 0; i < NFA; ++i)
                f[i] = Fp[fp * g + ldf * size_t(e.fa + i)];
              from_shell_functions<LA>(
                  PURE, [&](int i) { return f[i]; }, [&](int c, T v) { Fa[c] = v; });
            } else {
#pragma unroll
              for (int i = 0; i < NFA; ++i)
                Fa[i] = Fp[fp * g + ldf * size_t(e.fa + i)];
            }
#pragma unroll
            for (int i = 0; i < NA; ++i)
              Ga[i] = T(0);
          }
          if constexpr (RYS)
            point_rys(Fp, Gs, e.fa, e.fb, e.k0, e.k1, g, C, Cl, Fa, Ga);
          else
            point(Fp, Gs, e.fa, e.fb, e.k0, e.k1, g, C, Cl, Fa, Ga);
        }
        flush(Gs, cur, g, Ga);
      });
      team.team_barrier();
    }
    if (do_count && work)
      Kokkos::single(Kokkos::PerTeam(team), [&]() { work[size_t(b) * nslab + seg] = count; });
  }

  KOKKOS_FORCEINLINE_FUNCTION void flush(T *G, int fa, int g, const T *Ga) const {
    if (fa < 0)
      return;
    if constexpr (RYS) {
      to_shell_functions<LA>(
          PURE, [&](int c) { return Ga[c]; },
          [&](int i, T v) { add(&G[g + ld * size_t(fa + i)], v); });
    } else {
#pragma unroll
      for (int i = 0; i < NFA; ++i)
        add(&G[g + ld * size_t(fa + i)], Ga[i]);
    }
  }

  // point() by Rys quadrature, on the Cartesian components of the first
  // shell's F (Fa) and G (Ga).
  KOKKOS_FORCEINLINE_FUNCTION void point_rys(const T *Fp, T *G, int fa, int fb, int k0, int k1,
                                             int g, const T *C, const T *Cl, const T *Fa,
                                             T *Ga) const {
    T Fb[NCB], Gb[NCB], Gold[NFB];
    const bool off = fa != fb;
    {
      T f[NFB];
#pragma unroll
      for (int j = 0; j < NFB; ++j) {
        f[j] = Fp[fp * g + ldf * size_t(fb + j)];
        Gold[j] = off ? G[g + ld * size_t(fb + j)] : T(0);
      }
      from_shell_functions<LB>(PURE, [&](int j) { return f[j]; }, [&](int c, T v) { Fb[c] = v; });
    }
#pragma unroll
    for (int j = 0; j < NCB; ++j)
      Gb[j] = T(0);
    for (int k = k0; k < k1; ++k) {
      PrimPair<T> q;
      T PC[3];
      load_prim(k, C, Cl, q, PC);
      potential_rys<LA, LB, T>(rys_table, q, PC,
                               [&](const auto &Ix, const auto &Iy, const auto &Iz) {
#pragma unroll
                                 for (int ia = 0; ia < NCA; ++ia) {
                                   const auto i = cart_powers(LA, ia);
#pragma unroll
                                   for (int ib = 0; ib < NCB; ++ib) {
                                     const auto j = cart_powers(LB, ib);
                                     const T v = Ix[i.x][j.x] * Iy[i.y][j.y] * Iz[i.z][j.z];
                                     Ga[ia] += v * Fb[ib];
                                     Gb[ib] += v * Fa[ia];
                                   }
                                 }
                               });
    }
    if (off) {
      to_shell_functions<LB>(
          PURE, [&](int c) { return Gb[c]; },
          [&](int j, T v) { G[g + ld * size_t(fb + j)] = Gold[j] + v; });
    }
  }

  // Primitive pair k and P - C for the point C (fp32: P - C from hi/lo
  // float splits, accurate where it matters, P near C).
  KOKKOS_FORCEINLINE_FUNCTION void load_prim(int k, const T *C, const T *Cl, PrimPair<T> &q,
                                             T *PC) const {
    if constexpr (std::is_same_v<T, float>) {
      const Float4 *r = reinterpret_cast<const Float4 *>(cd.primf + 16 * size_t(k));
      // r0: p, pref, P hi x y; r1: P hi z, P lo xyz
      const Float4 r0 = r[0], r1 = r[1];
      q.p = r0.x;
      q.pref = r0.y;
      PC[0] = (r0.z - C[0]) + (r1.y - Cl[0]);
      PC[1] = (r0.w - C[1]) + (r1.z - Cl[1]);
      PC[2] = (r1.x - C[2]) + (r1.w - Cl[2]);
      if constexpr (L == 0) {
        q.h = 0.0f;
        q.PA[0] = q.PA[1] = q.PA[2] = q.PB[0] = q.PB[1] = q.PB[2] = 0.0f;
      } else {
        // r2: P - A xyz, (P - B)x; r3: (P - B)yz, 1/2p
        const Float4 r2 = r[2], r3 = r[3];
        q.PA[0] = r2.x, q.PA[1] = r2.y, q.PA[2] = r2.z;
        q.PB[0] = r2.w, q.PB[1] = r3.x, q.PB[2] = r3.y;
        q.h = r3.z;
      }
      attenuate(q, T(omega2));
    } else {
      const double *r = cd.prim + 11 * size_t(k);
      q.p = r[0];
      q.pref = r[1];
      q.h = T(0.5) / q.p;
      for (int d = 0; d < 3; ++d) {
        PC[d] = r[2 + d] - C[d];
        q.PA[d] = r[5 + d];
        q.PB[d] = r[8 + d];
      }
      attenuate(q, T(omega2));
    }
  }

  KOKKOS_FORCEINLINE_FUNCTION void flush_nd(T *G, int fa, int g, const T (*Ga)[NFA]) const {
    if (fa < 0)
      return;
#pragma unroll
    for (int d = 0; d < ND; ++d)
#pragma unroll
      for (int i = 0; i < NFA; ++i)
        add(&G[d * gstride + g + ld * size_t(fa + i)], Ga[d][i]);
  }

  // The pair's block at point g applied to ND F columns (OS and MD classes),
  // the first shell's F and G in registers as in point().
  KOKKOS_FORCEINLINE_FUNCTION void point_nd(const T *Fp, T *G, int fa, int fb, int k0, int k1,
                                            int g, const T *C, const T *Cl, const T (*Fa)[NFA],
                                            T (*Ga)[NFA]) const {
    if constexpr (!RYS) {
      const bool off = fa != fb;
      const size_t gf = size_t(g) * fp;
      if constexpr (ND == 2) {
        T Fb[2][NFB], Gb[2][NFB], Gold[2][NFB];
#pragma unroll
        for (int d = 0; d < 2; ++d)
#pragma unroll
          for (int j = 0; j < NFB; ++j) {
            Fb[d][j] = Fp[d * fstride + gf + ldf * size_t(fb + j)];
            Gold[d][j] = off ? G[d * gstride + g + ld * size_t(fb + j)] : T(0);
            Gb[d][j] = T(0);
          }
        T acc[NCA * NCB] = {};
        for (int k = k0; k < k1; ++k) {
          PrimPair<T> q;
          T PC[3];
          load_prim(k, C, Cl, q, PC);
          potential_block<A, LA, LB, T>(boys_table, rys_table, q, PC, acc);
        }
        T tmp[NCA][NFB];
#pragma unroll
        for (int ia = 0; ia < NCA; ++ia) {
          if constexpr (PURE) {
            generated::SphTransform<LB>::apply(
                [&](int k) { return acc[ia * NCB + k]; }, [&](int j, T v) { tmp[ia][j] = v; });
          } else {
#pragma unroll
            for (int k = 0; k < NCB; ++k)
              tmp[ia][k] = acc[ia * NCB + k];
          }
        }
#pragma unroll
        for (int j = 0; j < NFB; ++j) {
          if constexpr (PURE) {
            generated::SphTransform<LA>::apply(
                [&](int k) { return tmp[k][j]; },
                [&](int i, T v) {
                  Ga[0][i] += v * Fb[0][j];
                  Gb[0][j] += v * Fa[0][i];
                  Ga[1][i] += v * Fb[1][j];
                  Gb[1][j] += v * Fa[1][i];
                });
          } else {
#pragma unroll
            for (int i = 0; i < NCA; ++i) {
              const T v = tmp[i][j];
              Ga[0][i] += v * Fb[0][j];
              Gb[0][j] += v * Fa[0][i];
              Ga[1][i] += v * Fb[1][j];
              Gb[1][j] += v * Fa[1][i];
            }
          }
        }
        if (off) {
#pragma unroll
          for (int d = 0; d < 2; ++d)
#pragma unroll
            for (int j = 0; j < NFB; ++j)
              G[d * gstride + g + ld * size_t(fb + j)] = Gold[d][j] + Gb[d][j];
        }
        return;
      }
      T acc[NCA * NCB] = {};
      for (int k = k0; k < k1; ++k) {
        PrimPair<T> q;
        T PC[3];
        load_prim(k, C, Cl, q, PC);
        potential_block<A, LA, LB, T>(boys_table, rys_table, q, PC, acc);
      }
      T tmp[NCA][NFB], blk[NFA][NFB];
#pragma unroll
      for (int ia = 0; ia < NCA; ++ia)
        to_shell_functions<LB>(
            PURE, [&](int k) { return acc[ia * NCB + k]; }, [&](int j, T v) { tmp[ia][j] = v; });
#pragma unroll
      for (int j = 0; j < NFB; ++j)
        to_shell_functions<LA>(
            PURE, [&](int k) { return tmp[k][j]; }, [&](int i, T v) { blk[i][j] = v; });
#pragma unroll
      for (int d = 0; d < ND; ++d) {
        T Fb[NFB];
#pragma unroll
        for (int j = 0; j < NFB; ++j)
          Fb[j] = Fp[d * fstride + gf + ldf * size_t(fb + j)];
#pragma unroll
        for (int i = 0; i < NFA; ++i)
#pragma unroll
          for (int j = 0; j < NFB; ++j)
            Ga[d][i] += blk[i][j] * Fb[j];
        if (off) {
          T *Gd = G + d * gstride;
#pragma unroll
          for (int j = 0; j < NFB; ++j) {
            T v = T(0);
#pragma unroll
            for (int i = 0; i < NFA; ++i)
              v += blk[i][j] * Fa[d][i];
            Gd[g + ld * size_t(fb + j)] += v;
          }
        }
      }
    }
  }

  KOKKOS_FORCEINLINE_FUNCTION void point(const T *Fp, T *G, int fa, int fb, int k0, int k1, int g,
                                         const T *C, const T *Cl, const T *Fa, T *Ga) const {
    // F and G of the second shell are loaded first: their latency overlaps
    // the primitive loop instead of following it
    T Fb[NFB], Gb[NFB], Gold[NFB];
    const bool off = fa != fb;
#pragma unroll
    for (int j = 0; j < NFB; ++j) {
      Fb[j] = Fp[fp * g + ldf * size_t(fb + j)];
      Gold[j] = off ? G[g + ld * size_t(fb + j)] : T(0);
      Gb[j] = T(0);
    }
    T acc[NCA * NCB] = {};
    for (int k = k0; k < k1; ++k) {
      PrimPair<T> q;
      T PC[3];
      load_prim(k, C, Cl, q, PC);
      potential_block<A, LA, LB, T>(boys_table, rys_table, q, PC, acc);
    }
    // Cartesian block -> shell functions on both sides, contracted with F.
    T tmp[NCA][NFB];
#pragma unroll
    for (int ia = 0; ia < NCA; ++ia) {
      if constexpr (PURE) {
        generated::SphTransform<LB>::apply(
            [&](int k) { return acc[ia * NCB + k]; }, [&](int j, T v) { tmp[ia][j] = v; });
      } else {
#pragma unroll
        for (int k = 0; k < NCB; ++k)
          tmp[ia][k] = acc[ia * NCB + k];
      }
    }
#pragma unroll
    for (int j = 0; j < NFB; ++j) {
      if constexpr (PURE) {
        generated::SphTransform<LA>::apply(
            [&](int k) { return tmp[k][j]; },
            [&](int i, T v) {
              Ga[i] += v * Fb[j];
              Gb[j] += v * Fa[i];
            });
      } else {
#pragma unroll
        for (int i = 0; i < NCA; ++i) {
          const T v = tmp[i][j];
          Ga[i] += v * Fb[j];
          Gb[j] += v * Fa[i];
        }
      }
    }
    if (off) {
#pragma unroll
      for (int j = 0; j < NFB; ++j)
        G[g + ld * size_t(fb + j)] = Gold[j] + Gb[j];
    }
  }
};

} // namespace kint::detail

#pragma once
// Symmetric 2-sided device J-engine (method in eri_dev.h, EriJArgs): included
// only by the per-class instance TUs, through eri_j_dev_impl.h.
//
// Exploits bra-ket symmetry (LAB >= LCD; for same class, q <= ip only):
// each team owns TEAM consecutive bra primitives and steps synchronously
// across ket shell pairs q. For each surviving (bra_prim, ket_prim), computes
// hermite_coulomb<L, Real> ONCE, updates bra Wb[NHB] in registers, and
// warp-reduces the symmetric ket contribution into kwacc[qc] via
// __shfl_down_sync (zero block barriers, 2x fewer Boys/R evaluations, L1
// broadcast of ket primitives/rho across the warp).
#include "core/hermite_coulomb.h"
#include "core/kernels_common.h"
#include "eri/eri_dev.h"

namespace kint::detail {

template <int LAB, int LCD, typename Real> struct EriJDevKernel {
  static constexpr bool F32 = std::is_same_v<Real, float>;
  static constexpr int PS = F32 ? 18 : 14;
  static constexpr int L = LAB + LCD, NHB = nherm(LAB), NHC = nherm(LCD), NHR = nherm(L);
  // Two warps/team for low-L (<= 64 regs, full 1024 threads/SM); one warp/team
  // for higher-L (same max occupancy at >= 128 regs, 2x finer block granularity).
  static constexpr int TEAM = device_build ? (L <= 2 ? 64 : 32) : 1;
  static constexpr bool CACHE_BRHO = (NHB <= 10);
  EriJArgs k;
  int nbra_prim{0};

  using Team = Kokkos::TeamPolicy<ExecSpace>::member_type;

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
  KINT_FN const Real *brho() const {
    if constexpr (F32)
      return k.brho_f;
    else
      return k.brho;
  }
  KINT_FN const Real *rho() const {
    if constexpr (F32)
      return k.rho_f;
    else
      return k.rho;
  }

  KINT_FN void operator()(const Team &team) const {
    const int blk = team.league_rank() / k.nseg, seg = team.league_rank() % k.nseg;
    const int r = team.team_rank();
    const int qa0 = blk * TEAM;
    const int qa_last = Kokkos::min(nbra_prim - 1, qa0 + TEAM - 1);
    // Uniform tile bounds: bQ is monotonically non-increasing with qa, owner is
    // monotonically non-decreasing with qa.
    const double bq_top = k.bQ[k.owner[qa0]];
    const double need = k.cut / (bq_top * k.dmax_all);
    int lo = 0, hi = k.nket;
    while (lo < hi) {
      const int m = (lo + hi) >> 1;
      if (k.kQ[m] >= need)
        lo = m + 1;
      else
        hi = m;
    }
    int n = lo;
    if (k.same) {
      const int max_ip = k.owner[qa_last];
      if (max_ip + 1 < n)
        n = max_ip + 1;
    }
    const int per = (n + k.nseg - 1) / k.nseg;
    const int q0 = seg * per, q1 = Kokkos::min(n, q0 + per);
    if (q0 >= q1)
      return;

    const int qa = qa0 + r;
    const bool valid = qa < nbra_prim;
    const int ip = valid ? k.owner[qa] : 0;
    const double bq = valid ? k.bQ[ip] : 0.0;
    const double bdm = valid ? k.bdmax[ip] : 0.0;

    double W[NHB] = {};
    Real p = Real(0), pa4 = Real(0);
    Real ax[3] = {}, al[3] = {};
    Real rb_s[CACHE_BRHO ? NHB : 1] = {};
    const Real *rb_ptr = nullptr;
    if (valid) {
      const Real *pa = bp() + PS * size_t(qa);
      p = pa[0];
      pa4 = pa[4];
      for (int d = 0; d < 3; ++d) {
        ax[d] = pa[1 + d];
        if constexpr (F32)
          al[d] = pa[14 + d];
      }
      rb_ptr = brho() + size_t(qa) * NHB;
      if constexpr (CACHE_BRHO) {
        int h = 0;
#pragma unroll
        for (int db = 0; db <= LAB; ++db)
#pragma unroll
          for (int t = db; t >= 0; --t)
#pragma unroll
            for (int u = db - t; u >= 0; --u, ++h)
              rb_s[h] = (db & 1) ? -rb_ptr[h] : rb_ptr[h];
      }
    }
    const Real *boys;
    if constexpr (F32)
      boys = k.boys_f32;
    else
      boys = k.boys;

#if defined(__CUDA_ARCH__)
    const int lane = r & 31;
#endif

    for (int q = q0; q < q1; ++q) {
      bool act = valid && (!k.same || q <= ip);
      if (act) {
        const double b = bq * k.kQ[q] * Kokkos::fmax(bdm, k.dmax[q]);
        act = (b >= k.cut && (k.cut_hi <= 0.0 || b < k.cut_hi));
      }
#if defined(__CUDA_ARCH__)
      const unsigned act_mask = __ballot_sync(0xffffffffu, act);
      if (act_mask == 0u)
        continue;
      const bool update_ket = act && (!k.same || q < ip);
      const bool any_ket = !k.same ? true : (__any_sync(0xffffffffu, update_ket) != 0);
#else
      if (!act)
        continue;
      const bool update_ket = !k.same || q < ip;
      const bool any_ket = update_ket;
#endif
      Real Wq_buf[F32 ? NHB : 1] = {};
      auto add_w = [&](int h, Real val) {
        if constexpr (F32)
          Wq_buf[h] += val;
        else
          W[h] += val;
      };
      for (int qc = k.kpo[q]; qc < k.kpo[q + 1]; ++qc) {
        Real R[NHR];
        Real pref = Real(0);
        if (act) {
          const Real *pc = kp() + PS * size_t(qc);
          const Real qe = pc[0], qc4 = pc[4];
          Real pq[3];
          for (int d = 0; d < 3; ++d)
            pq[d] = pc[1 + d] - ax[d];
          if constexpr (F32)
            for (int d = 0; d < 3; ++d)
              pq[d] += pc[14 + d] - al[d];
          Real inv_pq, rs;
          if constexpr (F32) {
            rs = fast_rsqrt(p + qe);
            inv_pq = rs * rs;
          } else {
            inv_pq = Real(1) / (p + qe);
            rs = Kokkos::sqrt(inv_pq);
          }
          hermite_coulomb<L, Real>(boys, p * qe * inv_pq, pq[0], pq[1], pq[2], R, k.omega2);
          pref = Real(two_pi_5_2) * pa4 * qc4 * rs;
          const Real *rh = rho() + size_t(qc) * NHC;
          if constexpr (NHB * NHC <= 256) {
            int h = 0;
#pragma unroll
            for (int db = 0; db <= LAB; ++db)
#pragma unroll
              for (int t = db; t >= 0; --t)
#pragma unroll
                for (int u = db - t; u >= 0; --u, ++h) {
                  const int v = db - t - u;
                  Real s = Real(0);
                  int hc = 0;
#pragma unroll
                  for (int dc = 0; dc <= LCD; ++dc)
#pragma unroll
                    for (int t2 = dc; t2 >= 0; --t2)
#pragma unroll
                      for (int u2 = dc - t2; u2 >= 0; --u2, ++hc)
                        s += rh[hc] * R[hermite_index(t + t2, u + u2, v + (dc - t2 - u2))];
                  add_w(h, ((db & 1) ? -pref : pref) * s);
                }
          } else {
            for (int h = 0; h < NHB; ++h) {
              const int x = k.tuv[h], t = x & 63, u = (x >> 6) & 63, v = x >> 12;
              Real s = Real(0);
              for (int hc = 0; hc < NHC; ++hc) {
                const int y = k.tuv[hc];
                s += rh[hc] * R[hermite_index(t + (y & 63), u + ((y >> 6) & 63), v + (y >> 12))];
              }
              add_w(h, ((t + u + v) & 1 ? -pref : pref) * s);
            }
          }
        }
        // Symmetric ket update: (-1)^|h| * pref * R[h + hc] * brho[h], reduced per warp.
        if (any_ket) {
          double *ko = k.kwacc + size_t(qc) * NHC;
          if constexpr (NHB * NHC <= 256) {
            int hc = 0;
#pragma unroll
            for (int dc = 0; dc <= LCD; ++dc)
#pragma unroll
              for (int t2 = dc; t2 >= 0; --t2)
#pragma unroll
                for (int u2 = dc - t2; u2 >= 0; --u2, ++hc) {
                  const int v2 = dc - t2 - u2;
                  Real wk = Real(0);
                  if (update_ket) {
                    Real s = Real(0);
                    int h = 0;
#pragma unroll
                    for (int db = 0; db <= LAB; ++db)
#pragma unroll
                      for (int t = db; t >= 0; --t)
#pragma unroll
                        for (int u = db - t; u >= 0; --u, ++h) {
                          Real bval;
                          if constexpr (CACHE_BRHO)
                            bval = rb_s[h];
                          else
                            bval = (db & 1) ? -rb_ptr[h] : rb_ptr[h];
                          s += bval * R[hermite_index(t + t2, u + u2, (db - t - u) + v2)];
                        }
                    wk = pref * s;
                  }
#if defined(__CUDA_ARCH__)
#pragma unroll
                  for (int off = 16; off > 0; off >>= 1)
                    wk += __shfl_down_sync(0xffffffffu, wk, off);
                  if (lane == 0 && wk != Real(0))
                    Kokkos::atomic_add(&ko[hc], double(wk));
#else
                  if (wk != Real(0))
                    Kokkos::atomic_add(&ko[hc], double(wk));
#endif
                }
          } else {
            for (int hc = 0; hc < NHC; ++hc) {
              const int y = k.tuv[hc], t2 = y & 63, u2 = (y >> 6) & 63, v2 = y >> 12;
              Real wk = Real(0);
              if (update_ket) {
                Real s = Real(0);
                for (int h = 0; h < NHB; ++h) {
                  const int x = k.tuv[h], t = x & 63, u = (x >> 6) & 63, v = x >> 12;
                  const Real bval = ((t + u + v) & 1) ? -rb_ptr[h] : rb_ptr[h];
                  s += bval * R[hermite_index(t + t2, u + u2, v + v2)];
                }
                wk = pref * s;
              }
#if defined(__CUDA_ARCH__)
#pragma unroll
              for (int off = 16; off > 0; off >>= 1)
                wk += __shfl_down_sync(0xffffffffu, wk, off);
              if (lane == 0 && wk != Real(0))
                Kokkos::atomic_add(&ko[hc], double(wk));
#else
              if (wk != Real(0))
                Kokkos::atomic_add(&ko[hc], double(wk));
#endif
            }
          }
        }
      }
      if constexpr (F32)
        if (act)
          for (int h = 0; h < NHB; ++h)
            W[h] += double(Wq_buf[h]);
    }
    if (valid) {
      double *o = k.wacc + size_t(qa) * NHB;
      for (int h = 0; h < NHB; ++h)
        if (W[h] != 0.0)
          Kokkos::atomic_add(&o[h], W[h]);
    }
  }
};

} // namespace kint::detail

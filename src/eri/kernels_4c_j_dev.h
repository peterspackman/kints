#pragma once
// The device J-engine (method in eri_dev.h, EriJArgs): included only by the
// per-class instance TUs, through eri_j_dev_impl.h.
#include "core/hermite_coulomb.h"
#include "core/kernels_common.h"
#include "eri/eri_dev.h"

namespace kint::detail {

// A thread per bra primitive pair and ket segment:
//   W[t] = sum_kets sum_ket prims pref (-1)^|t| sum_tau rho_tau R_(t+tau)(Q - P)
// over the segment's kets with Q_ab Q_cd dmax_cd in [cut, cut_hi), written
// to its own slot of wseg.
template <int LAB, int LCD, typename Real> struct EriJDevKernel {
  static constexpr bool F32 = std::is_same_v<Real, float>;
  static constexpr int PS = F32 ? 18 : 14;
  static constexpr int L = LAB + LCD, NHB = nherm(LAB), NHC = nherm(LCD), NHR = nherm(L);
  EriJArgs k;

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
  KINT_FN const Real *rho() const {
    if constexpr (F32)
      return k.rho_f;
    else
      return k.rho;
  }

  KINT_FN void operator()(const int64_t w) const {
    const int qa = int(w / k.nseg), seg = int(w % k.nseg);
    const int ip = k.owner[qa];
    // kets by Q, largest first: those with Q_ab Q_cd dmax >= cut lie in the
    // prefix with Q_cd >= cut / (Q_ab dmax_all)
    const double bq = k.bQ[ip];
    const double need = k.cut / (bq * k.dmax_all);
    int lo = 0, hi = k.nket;
    while (lo < hi) {
      const int m = (lo + hi) / 2;
      if (k.kQ[m] >= need)
        lo = m + 1;
      else
        hi = m;
    }
    const int n = lo, per = (n + k.nseg - 1) / k.nseg;
    const int q0 = seg * per, q1 = Kokkos::min(n, q0 + per);
    double W[NHB] = {};
    // the bra primitive's exponent, centre and coefficient, read once
    const Real *pa = bp() + PS * size_t(qa);
    const Real p = pa[0], pa4 = pa[4];
    Real ax[3], al[3] = {};
    for (int d = 0; d < 3; ++d) {
      ax[d] = pa[1 + d];
      if constexpr (F32)
        al[d] = pa[14 + d];
    }
    const Real *boys;
    if constexpr (F32)
      boys = k.boys_f32;
    else
      boys = k.boys;
    for (int q = q0; q < q1; ++q) {
      const double b = bq * k.kQ[q] * k.dmax[q];
      if (b < k.cut || (k.cut_hi > 0.0 && b >= k.cut_hi))
        continue;
      Real Wq[NHB] = {};
      for (int qc = k.kpo[q]; qc < k.kpo[q + 1]; ++qc) {
        const Real *pc = kp() + PS * size_t(qc);
        const Real qe = pc[0], qc4 = pc[4];
        Real pq[3];
        for (int d = 0; d < 3; ++d)
          pq[d] = pc[1 + d] - ax[d];
        if constexpr (F32)
          for (int d = 0; d < 3; ++d)
            pq[d] += pc[14 + d] - al[d];
        Real R[NHR];
        Real inv_pq, rs;
        if constexpr (F32) {
          rs = fast_rsqrt(p + qe);
          inv_pq = rs * rs;
        } else {
          inv_pq = Real(1) / (p + qe);
          rs = Kokkos::sqrt(inv_pq);
        }
        hermite_coulomb<L, Real>(boys, p * qe * inv_pq, pq[0], pq[1], pq[2], R, k.omega2);
        const Real pref = Real(two_pi_5_2) * pa4 * qc4 * rs;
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
                Wq[h] += ((db & 1) ? -pref : pref) * s;
              }
        } else {
          for (int h = 0; h < NHB; ++h) {
            const int x = k.tuv[h], t = x & 63, u = (x >> 6) & 63, v = x >> 12;
            Real s = Real(0);
            for (int hc = 0; hc < NHC; ++hc) {
              const int y = k.tuv[hc];
              s += rh[hc] * R[hermite_index(t + (y & 63), u + ((y >> 6) & 63), v + (y >> 12))];
            }
            Wq[h] += ((t + u + v) & 1 ? -pref : pref) * s;
          }
        }
      }
      for (int h = 0; h < NHB; ++h)
        W[h] += double(Wq[h]);
    }
    double *o = k.wseg + (size_t(qa) * k.nseg + seg) * NHB;
    for (int h = 0; h < NHB; ++h)
      o[h] = W[h];
  }
};

} // namespace kint::detail

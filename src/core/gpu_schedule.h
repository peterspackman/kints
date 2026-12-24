#pragma once
// Ahead-of-time GPU integral planner and multi-stream LPT scheduler.
//
// Shared across 1e, 2c, 3c, 4c J/K, 4c gradients, and 3c/2c DF gradients:
//   - gpu_streams(): lazily created 8-stream Kokkos ExecSpace pool.
//   - SchwarzProfile: compact host-side quantile summary of a class's sorted
//     Schwarz bounds Q[0..npairs-1], built once at plan construction time for
//     O(1) zero-work pruning and surviving-quartet cost estimation.
//   - schedule_lpt(): Longest-Processing-Time-First list scheduling across
//     streams to minimize multi-stream makespan and eliminate tail stalls.
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <kint/core/config.h>
#include <vector>

namespace kint::detail {

inline const std::vector<ExecSpace> &gpu_streams() {
  static std::vector<ExecSpace> *s = nullptr;
  if (!s) {
    s = new std::vector<ExecSpace>(
        Kokkos::Experimental::partition_space(ExecSpace(), std::vector<int>(8, 1)));
    Kokkos::push_finalize_hook([] {
      delete s;
      s = nullptr;
    });
  }
  return *s;
}

inline void fence_streams(const std::vector<ExecSpace> &streams, int used) {
  const int n = std::min<int>(used, int(streams.size()));
  for (int i = 0; i < n; ++i)
    streams[i].fence();
}

// Compact host-side summary of a class's descending Schwarz bounds Q.
struct SchwarzProfile {
  static constexpr int NBINS = 32;
  int npairs{0};
  double q_max{0.0}, q_min{0.0}, avg_prim{1.0};
  std::array<double, NBINS> q_quant{}; // Q at uniform quantile positions (descending)

  void build(const std::vector<double> &Q_desc, int nprim) {
    npairs = int(Q_desc.size());
    if (npairs == 0) {
      q_max = q_min = 0.0;
      avg_prim = 1.0;
      q_quant.fill(0.0);
      return;
    }
    q_max = Q_desc.front();
    q_min = Q_desc.back();
    avg_prim = double(std::max(1, nprim)) / double(npairs);
    for (int k = 0; k < NBINS; ++k) {
      const int idx = (npairs == 1) ? 0 : int((int64_t(k) * (npairs - 1)) / (NBINS - 1));
      q_quant[k] = Q_desc[idx];
    }
  }

  // Estimated number of pairs in this class with Q >= need (exact 0 if need > q_max).
  double count_above(double need) const {
    if (npairs == 0 || need > q_max)
      return 0.0;
    if (need <= q_min)
      return double(npairs);
    // q_quant is descending; find first bin < need.
    int lo = 0, hi = NBINS;
    while (lo < hi) {
      const int m = (lo + hi) >> 1;
      if (q_quant[m] >= need)
        lo = m + 1;
      else
        hi = m;
    }
    // Interpolate linearly within the straddling bin for smooth estimates.
    const double frac = (lo <= 0) ? 0.0 : (lo >= NBINS) ? 1.0 : double(lo) / double(NBINS);
    return std::max(1.0, frac * double(npairs));
  }
};

// Estimated surviving quartets (bra, ket) with Q_bra * Q_ket * d_scale in [cut_lo, cut_hi)
// (cut_hi <= 0 means no upper bound). Returns exact 0.0 when the entire class pair is pruned.
inline double estimate_quartets(const SchwarzProfile &bra, const SchwarzProfile &ket, double cut_lo,
                                double cut_hi, double d_scale) {
  if (bra.npairs == 0 || ket.npairs == 0 || d_scale <= 0.0)
    return 0.0;
  if (cut_lo > 0.0 && bra.q_max * ket.q_max * d_scale < cut_lo)
    return 0.0;
  if (cut_lo <= 0.0 && cut_hi <= 0.0)
    return double(bra.npairs) * double(ket.npairs);
  double total = 0.0;
  const double bw = double(bra.npairs) / double(SchwarzProfile::NBINS);
  for (int i = 0; i < SchwarzProfile::NBINS; ++i) {
    const double qb = bra.q_quant[i];
    if (qb <= 0.0)
      break;
    const double c_lo = cut_lo > 0.0 ? ket.count_above(cut_lo / (qb * d_scale)) : double(ket.npairs);
    const double c_hi = cut_hi > 0.0 ? ket.count_above(cut_hi / (qb * d_scale)) : 0.0;
    if (c_lo > c_hi)
      total += bw * (c_lo - c_hi);
  }
  // If bounds did not provably exclude the class pair, guarantee > 0 so we never drop live work.
  return std::max(total, 1.0);
}

struct GpuTask {
  int id{0};
  double cost{0.0};
  int stream{0};
};

// Longest-Processing-Time-First list scheduling across nstreams streams.
// Drops zero-cost tasks, sorts descending by cost, and assigns each task to the
// least-loaded stream.
inline std::vector<GpuTask> schedule_lpt(std::vector<GpuTask> tasks, int nstreams) {
  tasks.erase(std::remove_if(tasks.begin(), tasks.end(),
                             [](const GpuTask &t) { return t.cost <= 0.0; }),
              tasks.end());
  if (tasks.empty())
    return tasks;
  std::stable_sort(tasks.begin(), tasks.end(),
                   [](const GpuTask &a, const GpuTask &b) { return a.cost > b.cost; });
  const int ns = std::max(1, nstreams);
  std::vector<double> load(ns, 0.0);
  for (auto &t : tasks) {
    int best = 0;
    for (int s = 1; s < ns; ++s)
      if (load[s] < load[best])
        best = s;
    t.stream = best;
    load[best] += t.cost;
  }
  return tasks;
}

} // namespace kint::detail

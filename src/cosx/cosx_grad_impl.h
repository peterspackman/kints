#pragma once
// The host COSX gradient's per-class objects, included only by the generated
// per-class TUs.
#include "cosx/kernels_cosx_grad.h"

namespace kint::detail {

template <int LA, int LB, bool PURE> struct CosxGradClassImpl final : CosxGradClass {
  using K = CosxGradFusedKernel<LA, LB, PURE>;
  std::vector<FusedPair> pairs;
  std::vector<int> td, ts, tc;
  std::vector<double> tv;
  K ks;
  explicit CosxGradClassImpl(const CosxGradLaunch &a) : pairs(a.cd.npairs) {
    Kokkos::parallel_for(
        "kint::cosx::grad_pairs",
        Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace, Kokkos::Schedule<Kokkos::Dynamic>>(
            0, a.cd.npairs),
        [&](const int ip) { pairs[ip] = K::build(a.cd, a.ab, ip, a.omega2); });
    K::lowering_entries(td, ts, tc, tv);
    ks = K{a, pairs.data(), td.data(), ts.data(), tc.data(), tv.data(), int(tv.size())};
  }
  void operator()(const int bl) const override { ks(bl); }
};

template <int LA, int LB, bool PURE>
std::unique_ptr<CosxGradClass> make_cosx_grad(const CosxGradLaunch &a) {
  return std::make_unique<CosxGradClassImpl<LA, LB, PURE>>(a);
}

} // namespace kint::detail

#define KINT_INSTANTIATE_COSX_GRAD(LA, LB, PURE)                                                   \
  template std::unique_ptr<CosxGradClass> make_cosx_grad<LA, LB, PURE>(const CosxGradLaunch &);

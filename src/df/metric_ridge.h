#pragma once
#include <algorithm>
#include <kint/core/config.h>
#include <stdexcept>
#include <vector>

namespace kint::detail {

// Adds ridge times the largest diagonal of V to its diagonal in the basis
// s_P phi_P (s empty: s = 1), as V_PP += ridge max_Q(s_Q^2 V_QQ) / s_P^2.
inline void add_metric_ridge(Kokkos::View<double **, Kokkos::LayoutLeft, MemSpace> V, double ridge,
                             const std::vector<double> &s) {
  const int n = int(V.extent(0));
  if (ridge <= 0.0 || n == 0)
    return;
  if (!s.empty() && s.size() != size_t(n))
    throw std::invalid_argument("kint: metric ridge scale size");
  Kokkos::View<double *, MemSpace> s2("kint::ridge_scale", n);
  auto h = Kokkos::create_mirror_view(s2);
  for (int i = 0; i < n; ++i)
    h(i) = s.empty() ? 1.0 : s[i] * s[i];
  Kokkos::deep_copy(s2, h);
  double dmax = 0.0;
  Kokkos::parallel_reduce(
      "kint::ridge_max", Kokkos::RangePolicy<ExecSpace>(0, n),
      KOKKOS_LAMBDA(const int i, double &v) { v = Kokkos::fmax(v, s2(i) * V(i, i)); },
      Kokkos::Max<double>(dmax));
  const double r = ridge * dmax;
  Kokkos::parallel_for(
      "kint::ridge_add", Kokkos::RangePolicy<ExecSpace>(0, n),
      KOKKOS_LAMBDA(const int i) { V(i, i) += r / s2(i); });
}

} // namespace kint::detail

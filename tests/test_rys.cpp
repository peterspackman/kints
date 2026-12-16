// Rys roots and weights reproduce the Boys moments sum_i w_i u_i^k = F_k(x).
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <kint/core/rys.h>
#include <vector>

using namespace kint;

namespace {

long double boys_ref(int m, long double x) {
  long double term = 1.0L / (2 * m + 1), sum = term;
  for (int k = 1; k < 100000; ++k) {
    term *= 2.0L * x / (2 * m + 2 * k + 1);
    sum += term;
    if (term < sum * 1e-22L)
      break;
  }
  return std::exp(-x) * sum;
}

template <int N, typename T> double worst(const std::vector<double> &xs) {
  const auto &tab = RysTable::instance();
  const int nx = int(xs.size());
  Kokkos::View<T *, MemSpace> x("x", nx), uw("uw", nx * 2 * N);
  {
    auto h = Kokkos::create_mirror_view(x);
    for (int i = 0; i < nx; ++i)
      h(i) = T(xs[i]);
    Kokkos::deep_copy(x, h);
  }
  const T *table;
  if constexpr (std::is_same_v<T, float>)
    table = RysTable::f32().data();
  else
    table = tab.data.data();
  Kokkos::parallel_for(
      Kokkos::RangePolicy<ExecSpace>(0, nx), KOKKOS_LAMBDA(const int i) {
        T u[N], w[N];
        rys_roots<N, T>(table, x(i), u, w);
        for (int j = 0; j < N; ++j) {
          uw(i * 2 * N + j) = u[j];
          uw(i * 2 * N + N + j) = w[j];
        }
      });
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, uw);
  auto hx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, x);
  double e = 0;
  for (int i = 0; i < nx; ++i)
    for (int k = 0; k < 2 * N; ++k) {
      long double s = 0;
      for (int j = 0; j < N; ++j)
        s += (long double)h(i * 2 * N + N + j) * std::pow((long double)h(i * 2 * N + j), k);
      const long double f = boys_ref(k, (long double)hx(i));
      e = std::max(e, double(std::fabs(s - f) / f));
    }
  return e;
}

template <int N> void check(const std::vector<double> &xs) {
  INFO("N = " << N);
  CHECK(worst<N, double>(xs) < 1e-12);
  CHECK(worst<N, float>(xs) < 2e-6);
}

} // namespace

TEST_CASE("Rys roots and weights against Boys moments", "[rys]") {
  std::vector<double> xs;
  for (int i = 0; i <= 2000; ++i)
    xs.push_back(i * 0.0503);
  for (double x : {0.0, 1e-12, 1.0, 63.0, 63.9999, 64.0, 64.0001, 70.0, 200.0, 2000.0})
    xs.push_back(x);
  check<1>(xs);
  check<2>(xs);
  check<3>(xs);
  check<4>(xs);
  check<5>(xs);
  check<6>(xs);
}

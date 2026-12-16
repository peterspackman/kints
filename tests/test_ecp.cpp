// ECP identities that need no external reference.
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstdio>
#include <kint/integrals.h>

using namespace kint;

namespace {

Shell sh(int l, std::array<double, 3> c, std::vector<double> e, std::vector<double> k) {
  return Shell{l, c, std::move(e), std::move(k)};
}

double max_diff(const Matrix &a, const Matrix &b) {
  auto ha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, a);
  auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, b);
  double e = 0;
  for (size_t i = 0; i < ha.extent(0); ++i)
    for (size_t j = 0; j < ha.extent(1); ++j)
      e = std::max(e, std::abs(ha(i, j) - hb(i, j)));
  return e;
}

double max_abs(const Matrix &a) {
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, a);
  double e = 0;
  for (size_t i = 0; i < h.extent(0); ++i)
    for (size_t j = 0; j < h.extent(1); ++j)
      e = std::max(e, std::abs(h(i, j)));
  return e;
}

} // namespace

TEST_CASE("ECP local r^0 term with a vanishing exponent is the overlap", "[ecp]") {
  const bool pure = GENERATE(true, false);
  const std::array<double, 3> A{0, 0, 0}, B{0.4, -0.3, 1.1};
  std::vector<Shell> s{sh(0, A, {3.0, 0.5}, {0.4, 0.7}), sh(1, B, {0.9}, {1.0}),
                       sh(2, A, {1.2}, {1.0}),           sh(3, B, {0.8}, {1.0}),
                       sh(4, A, {0.7}, {1.0}),           sh(4, B, {1.1}, {1.0})};
  IntegralPlan plan(Basis(s, pure));
  EcpCentre c;
  c.origin = {0.2, 0.1, -0.3};
  c.local = {{2, 1e-14, 1.0}};
  const double e = max_diff(plan.ecp({c}), plan.overlap());
  std::printf("pure=%d local r^0 vs overlap %.2e\n", pure, e);
  CHECK(e < 1e-12);
}

TEST_CASE("ECP semilocal channels 0..4 reproduce a local term on-centre", "[ecp]") {
  const bool pure = GENERATE(true, false);
  const std::array<double, 3> C{0.3, -0.2, 0.5};
  std::vector<Shell> s;
  for (int l = 0; l <= 4; ++l)
    s.push_back(sh(l, C, {2.0 - 0.3 * l, 0.4}, {0.6, 0.5}));
  IntegralPlan plan(Basis(s, pure));
  for (int n = 0; n <= 2; ++n) {
    EcpCentre loc, semi;
    loc.origin = semi.origin = C;
    loc.local = {{n, 0.9, 1.7}};
    // channels 0..4 with U_l - U_L = the term, and an empty local channel at L = 5
    semi.semilocal.assign(5, {{n, 0.9, 1.7}});
    const Matrix Ul = plan.ecp({loc}), Us = plan.ecp({semi});
    const double e = max_diff(Ul, Us) / max_abs(Ul);
    std::printf("pure=%d n=%d semilocal vs local %.2e\n", pure, n, e);
    CHECK(e < 1e-12);
  }
}

#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdio>
#include <kint/ozaki.h>
#include <random>

using namespace kint;

namespace {
using M = Kokkos::View<double **, Kokkos::LayoutLeft, MemSpace>;
M random(int r, int c, int seed, double spread) {
  M a("a", r, c);
  auto h = Kokkos::create_mirror_view(a);
  std::mt19937 rng(seed);
  std::normal_distribution<double> g;
  std::uniform_real_distribution<double> u(-spread, spread);
  for (int j = 0; j < c; ++j)
    for (int i = 0; i < r; ++i)
      h(i, j) = g(rng) * std::pow(10.0, u(rng));
  Kokkos::deep_copy(a, h);
  return a;
}
} // namespace

TEST_CASE("Ozaki-II emulated DGEMM", "[ozaki]") {
  const int m = 37, n = 29, k = 203;
  for (double spread : {0.0, 6.0}) {
    for (auto [ta, tb] : {std::pair{linalg::Op::N, linalg::Op::N},
                          {linalg::Op::T, linalg::Op::N},
                          {linalg::Op::N, linalg::Op::T}}) {
      M A = ta == linalg::Op::N ? random(m, k, 1, spread) : random(k, m, 1, spread);
      M B = tb == linalg::Op::N ? random(k, n, 2, spread) : random(n, k, 2, spread);
      M C("C", m, n), R("R", m, n);
      linalg::gemm(ta, tb, m, n, k, 1.0, A.data(), int(A.extent(0)), B.data(), int(B.extent(0)),
                   0.0, R.data(), m);
      auto hA = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, A);
      auto hB = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, B);
      auto hR = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, R);
      for (int nmod : {8, 12, 16}) {
        const int bits = ozaki::bits_for(nmod, k);
        ozaki::gemm(ta, tb, m, n, k, 1.0, A.data(), int(A.extent(0)), B.data(), int(B.extent(0)),
                    0.0, C.data(), m, nmod);
        auto hC = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, C);
        // error relative to the |A||B| bound
        double worst = 0;
        for (int i = 0; i < m; ++i)
          for (int j = 0; j < n; ++j) {
            double ab = 0;
            for (int l = 0; l < k; ++l) {
              const double a = ta == linalg::Op::N ? hA(i, l) : hA(l, i);
              const double b = tb == linalg::Op::N ? hB(l, j) : hB(j, l);
              ab += std::abs(a * b);
            }
            worst = std::max(worst, std::abs(hC(i, j) - hR(i, j)) / ab);
          }
        // row/col scaling keeps `bits` bits of each row's max, so elements
        // well below their row max lose relative precision: the bound is
        // against |A||B| with the row/col maxima, which spread inflates.
        const double bound = std::ldexp(1.0, -bits + 1) * std::pow(10.0, 2 * spread) * k;
        std::printf("ozaki spread %.0f nmod %2d bits %2d: max err/(|A||B|) %.2e\n", spread, nmod,
                    bits, worst);
        CHECK(worst < bound);
      }
    }
  }
}

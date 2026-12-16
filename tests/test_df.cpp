// DF J and K against a brute-force host evaluation from the full 3c tensor.
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <kint/df.h>
#include <kint/integrals.h>
#include <random>

using namespace kint;

namespace {
// near-linearly-dependent aux: even-tempered exponents at ratio 1.3 on every
// centre give a badly conditioned metric, as large aux sets on crowded atoms do
Basis toy_dense_aux() {
  const std::vector<std::array<double, 3>> R = {
      {0.0, 0.1, -0.2}, {0.3, 1.5, 0.8}, {-1.2, -0.6, 1.1}, {1.9, -0.3, -0.7}};
  std::vector<Shell> s;
  for (auto &r : R)
    for (int l = 0; l <= 2; ++l)
      for (int k = 0; k < 6; ++k)
        s.push_back({l, r, {0.3 * std::pow(1.3, k)}, {1.0}});
  return Basis(s, true);
}

Basis toy(bool aux, bool pure = true) {
  const std::vector<std::array<double, 3>> R = {
      {0.0, 0.1, -0.2}, {0.3, 1.5, 0.8}, {-1.2, -0.6, 1.1}, {1.9, -0.3, -0.7}};
  std::vector<Shell> s;
  for (auto &r : R) {
    if (!aux) {
      s.push_back({0, r, {30.0, 5.0, 1.1}, {0.15, 0.53, 0.44}});
      s.push_back({0, r, {0.3}, {1.0}});
      s.push_back({1, r, {2.0, 0.5}, {0.4, 0.7}});
      s.push_back({2, r, {0.8}, {1.0}});
    } else {
      s.push_back({0, r, {12.0, 2.0}, {0.4, 0.7}});
      s.push_back({0, r, {0.5}, {1.0}});
      s.push_back({1, r, {1.5}, {1.0}});
      s.push_back({2, r, {1.2}, {1.0}});
      s.push_back({3, r, {0.9}, {1.0}});
      s.push_back({4, r, {1.0}, {1.0}});
    }
  }
  return Basis(s, pure);
}
} // namespace

TEST_CASE("DF J and K against brute force", "[df]") {
  // pure AO, pure AO + ill-conditioned aux, Cartesian AO and aux, and the
  // higher-l aux shell set as a pure AO basis
  // and the long-range operator (variant 4: K only)
  for (int variant : {0, 1, 2, 3, 4}) {
    const bool dense = variant == 1, cart = variant == 2;
    const double omega = variant == 4 ? 0.3 : 0.0;
    Basis ao = variant == 3 ? toy(true) : toy(false, !cart);
    Basis aux = dense ? toy_dense_aux() : toy(true, !cart);
    const int n = ao.nbf(), na = aux.nbf(), nocc = 7;
    IntegralPlan plan(ao);
    auto A = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, plan.coulomb_3c(aux, omega));
    auto V = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                 IntegralPlan::coulomb_2c(aux, omega));
    // host Cholesky V = L L^T and the fit, in extended precision so the
    // reference does not carry the dense aux set's cond(V) * eps
    using ld = long double;
    std::vector<ld> L(na * na, 0.0);
    for (int j = 0; j < na; ++j) {
      ld d = V(j, j);
      for (int k = 0; k < j; ++k)
        d -= L[j + na * k] * L[j + na * k];
      L[j + na * j] = std::sqrt(d);
      for (int i = j + 1; i < na; ++i) {
        ld v = V(i, j);
        for (int k = 0; k < j; ++k)
          v -= L[i + na * k] * L[j + na * k];
        L[i + na * j] = v / L[j + na * j];
      }
    }
    // Bref[mn, :] = A[mn, :] L^-T  (forward substitution per row)
    std::vector<double> Bref(size_t(n) * n * na);
    for (int m = 0; m < n; ++m)
      for (int nn = 0; nn < n; ++nn) {
        std::vector<ld> x(na);
        for (int p = 0; p < na; ++p) {
          ld v = A(m, nn, p);
          for (int k = 0; k < p; ++k)
            v -= L[p + na * k] * x[k];
          x[p] = v / L[p + na * p];
        }
        for (int p = 0; p < na; ++p)
          Bref[m + n * (nn + size_t(n) * p)] = double(x[p]);
      }
    // random occupied coefficients, D = C C^T
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> u(-0.5, 0.5);
    Matrix C("C", n, nocc), D("D", n, n);
    auto hC = Kokkos::create_mirror_view(C);
    auto hD = Kokkos::create_mirror_view(D);
    for (int i = 0; i < nocc; ++i)
      for (int m = 0; m < n; ++m)
        hC(m, i) = u(rng);
    for (int a = 0; a < n; ++a)
      for (int b = 0; b < n; ++b) {
        double s = 0;
        for (int i = 0; i < nocc; ++i)
          s += hC(a, i) * hC(b, i);
        hD(a, b) = s;
      }
    Kokkos::deep_copy(C, hC);
    Kokkos::deep_copy(D, hD);
    std::vector<double> Jr(n * n, 0.0), Kr(n * n, 0.0), g(na, 0.0);
    for (int p = 0; p < na; ++p)
      for (int a = 0; a < n; ++a)
        for (int b = 0; b < n; ++b)
          g[p] += Bref[a + n * (b + size_t(n) * p)] * hD(a, b);
    for (int p = 0; p < na; ++p)
      for (int a = 0; a < n; ++a)
        for (int b = 0; b < n; ++b) {
          Jr[a + n * b] += Bref[a + n * (b + size_t(n) * p)] * g[p];
          double s = 0;
          for (int l = 0; l < n; ++l)
            for (int t = 0; t < n; ++t)
              s += Bref[a + n * (l + size_t(n) * p)] * hD(l, t) * Bref[t + n * (b + size_t(n) * p)];
          Kr[a + n * b] += s;
        }

    // stored B; direct with a budget so small that every aux shell is its own
    // block and every occupied orbital its own batch; direct in one batch
    for (int storage : {0, 1, 2})
      for (double thr : {0.0, 1e-12}) {
        DFOptions o;
        o.pair_threshold = thr;
        o.k_batch = 17; // several batches, last one ragged
        o.k_storage = storage == 0 ? DFOptions::KStorage::Stored : DFOptions::KStorage::Direct;
        if (storage == 1)
          o.tensor_limit = 1;
        o.omega = omega;
        DFPlan df(ao, aux, o);
        Matrix J("J", n, n), K;
        if (omega == 0.0)
          df.J(D, J);
        df.K(C, K);
        auto hJ = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, J);
        auto hK = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, K);
        double eJ = 0, eK = 0, mJ = 0, mK = 0;
        for (int a = 0; a < n; ++a)
          for (int b = 0; b < n; ++b) {
            eJ = std::max(eJ, std::abs(hJ(a, b) - Jr[a + n * b]));
            eK = std::max(eK, std::abs(hK(a, b) - Kr[a + n * b]));
            mJ = std::max(mJ, std::abs(Jr[a + n * b]));
            mK = std::max(mK, std::abs(Kr[a + n * b]));
          }
        CHECK(df.k_direct() == (storage != 0));
        if (omega != 0.0)
          eJ = mJ = 0.0;
        std::printf("DF %s%s aux, threshold %.0e: %d shell pairs, J err %.2e (max %.2f), K "
                    "err %.2e (max %.2f)\n",
                    storage == 0   ? ""
                    : storage == 1 ? "direct-1 "
                                   : "direct ",
                    variant == 0   ? "toy"
                    : variant == 1 ? "dense"
                    : variant == 2 ? "cartesian"
                    : variant == 3 ? "l=4 AO"
                                   : "long-range",
                    thr, df.nshell_pairs(), eJ, mJ, eK, mK);
        // the dense aux metric is ill-conditioned: any backward-stable fit is
        // off by about cond(V) * eps
        const double tol = dense ? 2e-11 : 5e-12;
        CHECK(eK < tol * mK);
        if (omega != 0.0)
          continue;
        CHECK(eJ < tol * mJ);
        // J from the fitted integrals once K has fitted them
        df.J(D, J);
        Kokkos::deep_copy(hJ, J);
        double eJ2 = 0;
        for (int a = 0; a < n; ++a)
          for (int b = 0; b < n; ++b)
            eJ2 = std::max(eJ2, std::abs(hJ(a, b) - Jr[a + n * b]));
        CHECK(eJ2 < tol * mJ);
      }
  }
}

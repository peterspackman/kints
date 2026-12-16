#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <kint/host.h>
#include <kint/linalg.h>
#include <random>
#include <vector>

using namespace kint;

TEST_CASE("gemm, potrf and trsm on device", "[linalg]") {
  const int n = 70, k = 45;
  Kokkos::View<double **, Kokkos::LayoutLeft, MemSpace> A("A", n, k), M("M", n, n);
  auto hA = Kokkos::create_mirror_view(A);
  std::mt19937 rng(3);
  std::uniform_real_distribution<double> u(-1, 1);
  for (int j = 0; j < k; ++j)
    for (int i = 0; i < n; ++i)
      hA(i, j) = u(rng);
  Kokkos::deep_copy(A, hA);
  // M = A A^T + n I is SPD
  linalg::gemm(linalg::Op::N, linalg::Op::T, n, n, k, 1.0, A.data(), n, A.data(), n, 0.0, M.data(),
               n);
  Kokkos::parallel_for(
      Kokkos::RangePolicy<ExecSpace>(0, n), KOKKOS_LAMBDA(int i) { M(i, i) += n; });
  auto hM = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, M);
  double err = 0;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      double r = (i == j) ? n : 0.0;
      for (int l = 0; l < k; ++l)
        r += hA(i, l) * hA(j, l);
      err = std::max(err, std::abs(r - hM(i, j)));
    }
  CHECK(err < 1e-12);

  // L L^T = M, then M L^-T = L
  Kokkos::View<double **, Kokkos::LayoutLeft, MemSpace> L("L", n, n);
  Kokkos::deep_copy(L, M);
  REQUIRE(linalg::potrf_lower(n, L.data(), n) == 0);
  Kokkos::parallel_for(
      Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>({0, 0}, {n, n}),
      KOKKOS_LAMBDA(int i, int j) {
        if (i < j)
          L(i, j) = 0.0;
      });
  Kokkos::View<double **, Kokkos::LayoutLeft, MemSpace> X("X", n, n);
  Kokkos::deep_copy(X, M);
  linalg::trsm_lower(linalg::Side::Right, linalg::Op::T, n, n, 1.0, L.data(), n, X.data(), n);
  auto hX = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, X);
  auto hL = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, L);
  double e2 = 0;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      e2 = std::max(e2, std::abs(hX(i, j) - hL(i, j)));
  CHECK(e2 < 1e-12);
}

TEST_CASE("host eigensolver through a rectangular orthonormaliser", "[linalg]") {
  const int n = 90, m = 77;
  std::mt19937 rng(11);
  std::uniform_real_distribution<double> u(-1, 1);
  // X: orthonormal columns (S = 1), by modified Gram-Schmidt
  std::vector<double> X(size_t(n) * m), F(size_t(n) * n);
  for (auto &x : X)
    x = u(rng);
  for (int j = 0; j < m; ++j) {
    double *xj = X.data() + size_t(n) * j;
    for (int k = 0; k < j; ++k) {
      const double *xk = X.data() + size_t(n) * k;
      double d = 0;
      for (int i = 0; i < n; ++i)
        d += xk[i] * xj[i];
      for (int i = 0; i < n; ++i)
        xj[i] -= d * xk[i];
    }
    double nrm = 0;
    for (int i = 0; i < n; ++i)
      nrm += xj[i] * xj[i];
    for (int i = 0; i < n; ++i)
      xj[i] /= std::sqrt(nrm);
  }
  for (int j = 0; j < n; ++j)
    for (int i = 0; i <= j; ++i)
      F[i + size_t(n) * j] = F[j + size_t(n) * i] = u(rng);

  kint::host::Eigensolver solver;
  solver.set_transform(X.data(), n, m);
  std::vector<double> C(size_t(n) * m), e(m);
  solver.solve(F.data(), C.data(), e.data());

  // C^T C = 1 and X^T F C = (X^T C) diag(e)
  double orth = 0, res = 0;
  for (int b = 0; b < m; ++b) {
    std::vector<double> FC(n, 0.0);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        FC[i] += F[i + size_t(n) * j] * C[j + size_t(n) * b];
    for (int a = 0; a < m; ++a) {
      double cc = 0, xfc = 0, xc = 0;
      for (int i = 0; i < n; ++i) {
        cc += C[i + size_t(n) * a] * C[i + size_t(n) * b];
        xfc += X[i + size_t(n) * a] * FC[i];
        xc += X[i + size_t(n) * a] * C[i + size_t(n) * b];
      }
      orth = std::max(orth, std::abs(cc - (a == b ? 1.0 : 0.0)));
      res = std::max(res, std::abs(xfc - xc * e[b]));
    }
  }
  CHECK(orth < 1e-12);
  CHECK(res < 1e-12);
  for (int a = 1; a < m; ++a)
    CHECK(e[a] >= e[a - 1]);
}

TEST_CASE("host triple product", "[linalg]") {
  const int n = 157;
  std::mt19937 rng(11);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<double> A(n * n), B(n * n), C(n * n), out(n * n);
  for (auto *v : {&A, &B, &C})
    for (auto &x : *v)
      x = u(rng);
  kint::host::Products prod;
  prod.triple(A.data(), B.data(), C.data(), n, out.data());
  double err = 0, mx = 0;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      double s = 0;
      for (int k = 0; k < n; ++k) {
        double bc = 0;
        for (int l = 0; l < n; ++l)
          bc += B[k + size_t(n) * l] * C[l + size_t(n) * j];
        s += A[i + size_t(n) * k] * bc;
      }
      err = std::max(err, std::abs(out[i + size_t(n) * j] - s));
      mx = std::max(mx, std::abs(s));
    }
  CHECK(err < 1e-12 * mx);
}

TEST_CASE("host symmetric eigendecomposition", "[linalg]") {
  const int n = 143;
  std::mt19937 rng(3);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<double> A(n * n), w(n), V(n * n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i <= j; ++i)
      A[i + size_t(n) * j] = A[j + size_t(n) * i] = u(rng);
  kint::host::Products prod;
  prod.eigh(A.data(), n, w.data(), V.data());
  double res = 0, orth = 0;
  for (int k = 0; k < n; ++k) {
    for (int i = 0; i < n; ++i) {
      double s = 0;
      for (int j = 0; j < n; ++j)
        s += A[i + size_t(n) * j] * V[j + size_t(n) * k];
      res = std::max(res, std::abs(s - w[k] * V[i + size_t(n) * k]));
    }
    for (int l = 0; l < n; ++l) {
      double s = 0;
      for (int i = 0; i < n; ++i)
        s += V[i + size_t(n) * k] * V[i + size_t(n) * l];
      orth = std::max(orth, std::abs(s - (k == l ? 1.0 : 0.0)));
    }
    if (k > 0)
      CHECK(w[k] >= w[k - 1]);
  }
  CHECK(res < 1e-12);
  CHECK(orth < 1e-12);
}

TEST_CASE("host SPD solve", "[linalg]") {
  const int n = 131, m = 17;
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<double> M(n * n), A(n * n, 0.0), B(n * m), X(n * m);
  for (auto &x : M)
    x = u(rng);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      double s = i == j ? n : 0.0;
      for (int k = 0; k < n; ++k)
        s += M[i + size_t(n) * k] * M[j + size_t(n) * k];
      A[i + size_t(n) * j] = s;
    }
  for (auto &x : B)
    x = u(rng);
  kint::host::Products prod;
  prod.spd_solve(A.data(), n, B.data(), m, X.data());
  double res = 0;
  for (int c = 0; c < m; ++c)
    for (int i = 0; i < n; ++i) {
      double s = 0;
      for (int k = 0; k < n; ++k)
        s += A[i + size_t(n) * k] * X[k + size_t(n) * c];
      res = std::max(res, std::abs(s - B[i + size_t(n) * c]));
    }
  CHECK(res < 1e-11);
}

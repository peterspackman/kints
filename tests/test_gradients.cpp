// Contracted derivative integrals against central differences of the
// integrals themselves, shell centre by shell centre.
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstdio>
#include <kint/core/spherical.h>
#include <kint/eri.h>
#include <kint/host.h>
#include <kint/integrals.h>

using namespace kint;

namespace {

const std::array<double, 3> centres[3] = {{0.0, 0.1, -0.2}, {0.3, 1.5, 0.8}, {-1.2, -0.6, 1.1}};

std::vector<Shell> ao_shells() {
  std::vector<Shell> s;
  for (auto &r : centres) {
    s.push_back({0, r, {130.7, 23.8, 6.44}, {0.154, 0.535, 0.444}});
    s.push_back({1, r, {5.03, 1.17, 0.38}, {0.156, 0.607, 0.392}});
    s.push_back({2, r, {1.2, 0.4}, {0.6, 0.5}});
  }
  s.push_back({3, centres[0], {0.9}, {1.0}});
  s.push_back({4, centres[2], {1.1}, {1.0}});
  return s;
}

std::vector<Shell> aux_shells() {
  std::vector<Shell> s;
  for (auto &r : centres) {
    s.push_back({0, r, {40.0, 8.0}, {0.3, 0.8}});
    s.push_back({1, r, {3.0}, {1.0}});
    s.push_back({2, r, {2.0, 0.6}, {0.5, 0.6}});
  }
  for (int l = 3; l <= 6; ++l)
    s.push_back({l, centres[l % 3], {1.5 - 0.15 * l}, {1.0}});
  return s;
}

template <typename V1, typename V2> double contract(const V1 &G, const V2 &I) {
  double e = 0.0;
  for (size_t k = 0; k < G.extent(2); ++k)
    for (size_t j = 0; j < G.extent(1); ++j)
      for (size_t i = 0; i < G.extent(0); ++i)
        e += G(i, j, k) * I(i, j, k);
  return e;
}

} // namespace

TEST_CASE("three-centre Coulomb gradient against finite differences", "[gradient]") {
  const bool pure = GENERATE(true, false);
  const double omega = GENERATE(0.0, 0.4);
  auto ao = ao_shells();
  auto aux = aux_shells();
  const Basis b0(ao, pure), x0(aux, pure);
  const int n = b0.nbf(), na = x0.nbf();
  Tensor3 G("G", n, n, na);
  auto Gh = Kokkos::create_mirror_view(G);
  for (int k = 0; k < na; ++k)
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        Gh(i, j, k) = std::sin(0.3 + 0.7 * i + 0.11 * j + 0.05 * k) / (1.0 + 0.01 * k);
  Kokkos::deep_copy(G, Gh);
  const auto grad = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace{}, IntegralPlan(b0).coulomb_3c_gradient(x0, G, 0.0, omega));
  const double h = 1e-4;
  double err = 0.0, big = 0.0;
  const int nsa = int(ao.size()), nst = nsa + int(aux.size());
  for (int s = 0; s < nst; ++s)
    for (int d = 0; d < 3; ++d) {
      double e[2];
      for (int k = 0; k < 2; ++k) {
        auto a = ao;
        auto x = aux;
        auto &c = s < nsa ? a[s].center : x[s - nsa].center;
        c[d] += k ? -h : h;
        e[k] = contract(Gh, Kokkos::create_mirror_view_and_copy(
                                Kokkos::HostSpace{},
                                IntegralPlan(Basis(a, pure)).coulomb_3c(Basis(x, pure), omega)));
      }
      const double fd = (e[0] - e[1]) / (2 * h);
      err = std::max(err, std::abs(fd - grad(s, d)));
      big = std::max(big, std::abs(fd));
    }
  std::printf("pure=%d omega %.1f d(ab|P) contracted: worst error %.2e of %.2e\n", pure, omega, err,
              big);
  CHECK(err / big < 1e-7);
}

TEST_CASE("two-centre Coulomb gradient against finite differences", "[gradient]") {
  const bool pure = GENERATE(true, false);
  const double omega = GENERATE(0.0, 0.4);
  auto aux = aux_shells();
  const Basis x0(aux, pure);
  const int na = x0.nbf();
  Matrix G("G", na, na);
  auto Gh = Kokkos::create_mirror_view(G);
  for (int j = 0; j < na; ++j)
    for (int i = 0; i < na; ++i)
      Gh(i, j) = std::cos(0.2 + 0.3 * i - 0.17 * j);
  Kokkos::deep_copy(G, Gh);
  const auto grad = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace{}, IntegralPlan::coulomb_2c_gradient(x0, G, 0.0, omega));
  const double h = 1e-4;
  double err = 0.0, big = 0.0;
  for (size_t s = 0; s < aux.size(); ++s)
    for (int d = 0; d < 3; ++d) {
      double e[2];
      for (int k = 0; k < 2; ++k) {
        auto x = aux;
        x[s].center[d] += k ? -h : h;
        const auto M = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace{}, IntegralPlan::coulomb_2c(Basis(x, pure), omega));
        e[k] = 0.0;
        for (int j = 0; j < na; ++j)
          for (int i = 0; i < na; ++i)
            e[k] += Gh(i, j) * M(i, j);
      }
      const double fd = (e[0] - e[1]) / (2 * h);
      err = std::max(err, std::abs(fd - grad(s, d)));
      big = std::max(big, std::abs(fd));
    }
  std::printf("pure=%d omega %.1f d(P|Q) contracted: worst error %.2e of %.2e\n", pure, omega, err,
              big);
  CHECK(err / big < 1e-7);
}

namespace {
// from_shell_functions<L> against the transpose of to_shell_functions<L>
template <int L> double transpose_error() {
  constexpr int nc = (L + 1) * (L + 2) / 2, ns = 2 * L + 1;
  double M[ns][nc];
  for (int k = 0; k < nc; ++k) {
    double in[nc] = {};
    in[k] = 1.0;
    to_shell_functions<L>(
        true, [&](int c) { return in[c]; }, [&](int i, double v) { M[i][k] = v; });
  }
  double err = 0;
  for (int i = 0; i < ns; ++i) {
    double in[ns] = {};
    in[i] = 1.0;
    double out[nc] = {};
    from_shell_functions<L>(
        true, [&](int j) { return in[j]; }, [&](int c, double v) { out[c] = v; });
    for (int k = 0; k < nc; ++k)
      err = std::max(err, std::abs(out[k] - M[i][k]));
  }
  return err;
}
} // namespace

TEST_CASE("solid harmonic transform and its transpose agree", "[gradient]") {
  const double e[] = {transpose_error<0>(), transpose_error<1>(), transpose_error<2>(),
                      transpose_error<3>(), transpose_error<4>(), transpose_error<5>(),
                      transpose_error<6>()};
  for (int l = 0; l <= 6; ++l) {
    std::printf("l=%d transpose error %.2e\n", l, e[l]);
    CHECK(e[l] < 1e-14);
  }
}

TEST_CASE("four-centre J/K gradient against finite differences", "[gradient][eri]") {
  constexpr bool host = !device_build;
  const bool pure = GENERATE(true, false);
  const bool unrestricted = GENERATE(false, true);
  const double omega = GENERATE(0.0, 0.4);
  auto ao = ao_shells();
  const Basis b0(ao, pure);
  const int n = b0.nbf();
  auto sym = [&](double s0, double s1) {
    Matrix M("D", n, n);
    auto h = Kokkos::create_mirror_view(M);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i <= j; ++i)
        h(i, j) = h(j, i) = std::sin(s0 + 0.31 * i + s1 * j) / (1.0 + 0.05 * std::abs(i - j));
    Kokkos::deep_copy(M, h);
    return M;
  };
  const Matrix DJ = sym(0.4, 0.27), Da = sym(1.1, 0.13), Db = sym(-0.3, 0.41);
  std::vector<Matrix> DK = {Da};
  if (unrestricted)
    DK.push_back(Db);
  const double jf = 1.0, kf = 0.7;
  double e0 = 0.0;
  const auto grad = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace{}, ERIPlan(b0, 0.0, omega).jk_gradient(DJ, DK, jf, kf, 0.0, &e0));
  // the energy from J and K on host backends; on devices, from the gradient
  // pass itself (checked against J and K there by the host build)
  auto energy = [&](const std::vector<Shell> &sh) {
    ERIPlan plan(Basis(sh, pure), 0.0, omega);
    if constexpr (!host) {
      double e = 0.0;
      plan.jk_gradient(DJ, DK, jf, kf, 0.0, &e);
      return e;
    } else {
      Matrix J("J", n, n), K("K", n, n), none;
      plan.jk(DJ, J, none, 0.0);
      double e = 0.0;
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
          e += 0.5 * jf * J(i, j) * DJ(i, j);
      for (const auto &D : DK) {
        plan.jk(D, none, K, 0.0);
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < n; ++i)
            e -= 0.5 * kf * K(i, j) * D(i, j);
      }
      return e;
    }
  };
  const double h = 1e-4;
  double err = 0.0, big = 0.0;
  for (size_t s = 0; s < ao.size(); ++s)
    for (int d = 0; d < 3; ++d) {
      double e[2];
      for (int k = 0; k < 2; ++k) {
        auto a = ao;
        a[s].center[d] += k ? -h : h;
        e[k] = energy(a);
      }
      const double fd = (e[0] - e[1]) / (2 * h);
      err = std::max(err, std::abs(fd - grad(s, d)));
      big = std::max(big, std::abs(fd));
    }
  std::printf("pure=%d unrestricted=%d omega %.1f d(ab|cd) J/K: worst error %.2e of %.2e, E "
              "%.12f\n",
              pure, unrestricted, omega, err, big, e0);
  CHECK(err / big < 1e-7);
}

TEST_CASE("one-electron gradient against finite differences", "[gradient]") {
  const bool pure = GENERATE(true, false);
  const auto ao = ao_shells();
  const Basis b0(ao, pure);
  const int n = b0.nbf();
  Matrix W("W", n, n), P("P", n, n);
  auto Wh = Kokkos::create_mirror_view(W), Ph = Kokkos::create_mirror_view(P);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i <= j; ++i) {
      Wh(i, j) = Wh(j, i) = std::cos(0.4 + 0.3 * i + 0.11 * j);
      Ph(i, j) = Ph(j, i) = std::sin(1.0 + 0.2 * i * j + 0.05 * j);
    }
  Kokkos::deep_copy(W, Wh);
  Kokkos::deep_copy(P, Ph);
  std::vector<PointCharge> q = {
      {1.3, {0.2, -0.4, 0.3}}, {-0.7, {1.1, 0.9, -0.5}}, {2.0, centres[1]}};
  auto energy = [&](const std::vector<Shell> &s, const std::vector<PointCharge> &c) {
    const IntegralPlan plan(Basis(s, pure));
    const auto S = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, plan.overlap());
    const auto T = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, plan.kinetic());
    const auto V = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, plan.nuclear(c));
    double e = 0.0;
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        e += Ph(i, j) * (T(i, j) + V(i, j)) - Wh(i, j) * S(i, j);
    return e;
  };
  const auto g = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace{}, IntegralPlan(b0).one_electron_gradient(W, P, q));
  const double h = 1e-4;
  double err = 0.0, big = 0.0;
  for (size_t s = 0; s < ao.size() + q.size(); ++s)
    for (int d = 0; d < 3; ++d) {
      auto sp = ao, sm = ao;
      auto qp = q, qm = q;
      if (s < ao.size()) {
        sp[s].center[d] += h;
        sm[s].center[d] -= h;
      } else {
        qp[s - ao.size()].r[d] += h;
        qm[s - ao.size()].r[d] -= h;
      }
      const double fd = (energy(sp, qp) - energy(sm, qm)) / (2 * h);
      err = std::max(err, std::abs(fd - g(s, d)));
      big = std::max(big, std::abs(fd));
    }
  std::printf("pure=%d one-electron gradient: max |fd - analytic| %.2e (max |g| %.2e)\n", pure, err,
              big);
  CHECK(err < 1e-6 * std::max(1.0, big));
}

TEST_CASE("device gradients in fp32 agree with fp64", "[gradient][fp32]") {
  constexpr bool host = !device_build;
  if constexpr (host)
    return; // host backends are fp64 throughout
  const bool pure = GENERATE(true, false);
  auto ao = ao_shells();
  auto aux = aux_shells();
  const Basis b(ao, pure), x(aux, pure);
  const int n = b.nbf(), na = x.nbf();
  auto worst = [](const Matrix &a, const Matrix &r) {
    const auto ah = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, a);
    const auto rh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, r);
    double err = 0.0, big = 0.0;
    for (size_t s = 0; s < rh.extent(0); ++s)
      for (int d = 0; d < 3; ++d) {
        err = std::max(err, std::abs(ah(s, d) - rh(s, d)));
        big = std::max(big, std::abs(rh(s, d)));
      }
    return err / big;
  };
  Matrix D("D", n, n);
  {
    auto h = Kokkos::create_mirror_view(D);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i <= j; ++i)
        h(i, j) = h(j, i) = std::sin(0.4 + 0.31 * i + 0.27 * j) / (1.0 + 0.05 * std::abs(i - j));
    Kokkos::deep_copy(D, h);
  }
  ERIPlan plan(b, 0.0);
  const Matrix g64 = plan.jk_gradient(D, {D}, 1.0, 0.7, 0.0);
  plan.set_gradient_fp32(1e30);
  const double e4 = worst(plan.jk_gradient(D, {D}, 1.0, 0.7, 0.0), g64);
  // a split: the largest quartets in fp64
  plan.set_gradient_fp32(1e-2);
  const double e4s = worst(plan.jk_gradient(D, {D}, 1.0, 0.7, 0.0), g64);
  Tensor3 G("G", n, n, na);
  Matrix G2("G2", na, na);
  {
    auto h = Kokkos::create_mirror_view(G);
    for (int k = 0; k < na; ++k)
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
          h(i, j, k) = std::sin(0.3 + 0.7 * i + 0.11 * j + 0.05 * k) / (1.0 + 0.01 * k);
    Kokkos::deep_copy(G, h);
    auto h2 = Kokkos::create_mirror_view(G2);
    for (int j = 0; j < na; ++j)
      for (int i = 0; i < na; ++i)
        h2(i, j) = std::cos(0.2 + 0.3 * i - 0.17 * j);
    Kokkos::deep_copy(G2, h2);
  }
  const IntegralPlan ip(b);
  const double e3 = worst(ip.coulomb_3c_gradient(x, G, 1e30), ip.coulomb_3c_gradient(x, G));
  const double e2 = worst(IntegralPlan::coulomb_2c_gradient(x, G2, 1e30),
                          IntegralPlan::coulomb_2c_gradient(x, G2));
  std::printf("pure=%d fp32 vs fp64: 4c %.1e (split %.1e), 3c %.1e, 2c %.1e\n", pure, e4, e4s, e3,
              e2);
  CHECK(e4 < 1e-5);
  CHECK(e4s < e4);
  CHECK(e3 < 1e-5);
  CHECK(e2 < 1e-5);
}

TEST_CASE("density-fitted exchange gradient against finite differences", "[gradient][host]") {
  const bool pure = GENERATE(true, false);
  const int ozaki = GENERATE(0, 14);
  // and the long-range operator with a ridged metric
  const double omega = GENERATE(0.0, 0.3), ridge = omega > 0.0 ? 1e-3 : 0.0;
  auto conv = [](const std::vector<Shell> &v) {
    std::vector<host::Shell> h;
    for (auto &s : v)
      h.push_back({s.l, s.center, s.exponents, s.coefficients});
    return h;
  };
  const auto ao0 = conv(ao_shells()), aux0 = conv(aux_shells());
  const int o = 3;
  host::TwoElectron t0(ao0, pure);
  const int n = t0.nbf();
  std::vector<double> C(size_t(n) * o);
  for (int j = 0; j < o; ++j)
    for (int i = 0; i < n; ++i)
      C[i + size_t(n) * j] = std::sin(0.2 + 0.37 * i + 1.3 * j) / (1.0 + 0.02 * i);
  // the ridge in a basis of rescaled aux functions
  auto rscale = [](int P) { return 1.0 + 0.05 * (P % 7); };
  // E = sum_ij sum_PQ T^P_ij (V^-1)_PQ T^Q_ij
  auto energy = [&](const std::vector<host::Shell> &ao, const std::vector<host::Shell> &aux) {
    auto back = [](const std::vector<host::Shell> &v) {
      std::vector<Shell> b;
      for (auto &x : v)
        b.push_back({x.l, x.center, x.exponents, x.coefficients});
      return b;
    };
    const Basis bao(back(ao), pure), baux(back(aux), pure);
    const int na = baux.nbf(), oo = o * o;
    std::vector<double> T(size_t(oo) * na), Tt(size_t(oo) * na), X(size_t(oo) * na),
        V(size_t(na) * na);
    const auto A = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                       IntegralPlan(bao).coulomb_3c(baux, omega));
    for (int P = 0; P < na; ++P)
      for (int i = 0; i < o; ++i)
        for (int j = 0; j < o; ++j) {
          double v = 0.0;
          for (int a = 0; a < n; ++a)
            for (int b = 0; b < n; ++b)
              v += C[a + size_t(n) * i] * A(a, b, P) * C[b + size_t(n) * j];
          T[i + o * j + size_t(oo) * P] = v;
        }
    const auto Vd = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                        IntegralPlan::coulomb_2c(baux, omega));
    double dmax = 0.0;
    for (int P = 0; P < na; ++P)
      dmax = std::max(dmax, rscale(P) * rscale(P) * Vd(P, P));
    for (int Q = 0; Q < na; ++Q)
      for (int P = 0; P < na; ++P)
        V[P + size_t(na) * Q] = Vd(P, Q) + (P == Q ? ridge * dmax / (rscale(P) * rscale(P)) : 0.0);
    for (int P = 0; P < na; ++P)
      for (int k = 0; k < oo; ++k)
        Tt[P + size_t(na) * k] = T[k + size_t(oo) * P];
    host::Products().spd_solve(V.data(), na, Tt.data(), oo, X.data());
    double e = 0.0;
    for (size_t i = 0; i < X.size(); ++i)
      e += Tt[i] * X[i];
    return e;
  };
  host::TwoElectron t(ao0, pure);
  t.set_aux(aux0, pure);
  const int nsh = int(ao0.size()), nsa = int(aux0.size());
  std::vector<double> g(size_t(nsh + nsa) * 3);
  std::vector<double> rs(t.naux());
  for (int P = 0; P < t.naux(); ++P)
    rs[P] = rscale(P);
  t.df_exchange_gradient(C.data(), o, g.data(), ozaki, omega, ridge, rs.data());
  const double h = 1e-4;
  double err = 0.0, big = 0.0;
  for (int s = 0; s < nsh + nsa; ++s)
    for (int d = 0; d < 3; ++d) {
      double e[2];
      for (int k = 0; k < 2; ++k) {
        auto a = ao0;
        auto x = aux0;
        auto &c = s < nsh ? a[s].center : x[s - nsh].center;
        c[d] += k ? -h : h;
        e[k] = energy(a, x);
      }
      const double fd = (e[0] - e[1]) / (2 * h);
      err = std::max(err, std::abs(fd - g[s + size_t(nsh + nsa) * d]));
      big = std::max(big, std::abs(fd));
    }
  std::printf("pure=%d ozaki=%d omega %.1f DF exchange gradient: worst error %.2e of %.2e\n", pure,
              ozaki, omega, err, big);
  CHECK(err / big < 1e-7);
}

TEST_CASE("df_coulomb_gradient against finite differences", "[grad][df]") {
  const bool pure = GENERATE(true, false);
  const std::vector<host::Shell> ao0 = {
      {0, {0.0, 0.0, 0.0}, {3.42525, 0.62391, 0.16886}, {0.15433, 0.53533, 0.44463}},
      {1, {0.3, -0.2, 0.1}, {1.2, 0.35}, {0.4, 0.7}},
      {2, {1.1, 0.4, -0.5}, {0.9, 0.25}, {0.5, 0.6}},
  };
  const std::vector<host::Shell> aux0 = {
      {0, {0.1, 0.0, 0.0}, {2.0, 0.5}, {0.5, 0.6}},
      {1, {0.6, 0.2, -0.3}, {1.1}, {1.0}},
      {2, {1.0, 0.3, -0.4}, {0.7}, {1.0}},
  };
  host::TwoElectron t(ao0, pure);
  t.set_aux(aux0, pure);
  const int n = t.nbf(), nsh = int(ao0.size()), nsa = int(aux0.size());
  std::vector<double> P(size_t(n) * n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i <= j; ++i) {
      const double v = std::sin(0.7 * (i + 1) + 1.3 * (j + 1)) * 0.4;
      P[i + size_t(n) * j] = P[j + size_t(n) * i] = v;
    }
  auto energy = [&](const std::vector<host::Shell> &a, const std::vector<host::Shell> &x) {
    host::TwoElectron te(a, pure);
    te.set_aux(x, pure);
    const int na = te.naux();
    std::vector<double> V(size_t(na) * na), t3(size_t(n) * n * na), b(na, 0.0);
    te.coulomb_2c(V.data());
    te.coulomb_3c(0, int(x.size()), t3.data());
    for (int r = 0; r < na; ++r)
      for (int ij = 0; ij < n * n; ++ij)
        b[r] += t3[ij + size_t(n) * n * r] * P[ij];
    // Cholesky solve V c = b on host
    std::vector<double> L = V;
    for (int j = 0; j < na; ++j) {
      double s = L[j + size_t(na) * j];
      for (int k = 0; k < j; ++k)
        s -= L[j + size_t(na) * k] * L[j + size_t(na) * k];
      L[j + size_t(na) * j] = std::sqrt(s);
      for (int i = j + 1; i < na; ++i) {
        double u = L[i + size_t(na) * j];
        for (int k = 0; k < j; ++k)
          u -= L[i + size_t(na) * k] * L[j + size_t(na) * k];
        L[i + size_t(na) * j] = u / L[j + size_t(na) * j];
      }
    }
    std::vector<double> c = b;
    for (int i = 0; i < na; ++i) {
      for (int k = 0; k < i; ++k)
        c[i] -= L[i + size_t(na) * k] * c[k];
      c[i] /= L[i + size_t(na) * i];
    }
    for (int i = na - 1; i >= 0; --i) {
      for (int k = i + 1; k < na; ++k)
        c[i] -= L[k + size_t(na) * i] * c[k];
      c[i] /= L[i + size_t(na) * i];
    }
    double e = 0.0;
    for (int r = 0; r < na; ++r)
      e += b[r] * c[r];
    return 0.5 * e;
  };
  std::vector<double> g(size_t(nsh + nsa) * 3);
  REQUIRE(t.df_coulomb_gradient(P.data(), g.data()));
  const double h = 1e-4;
  double err = 0.0, big = 0.0;
  for (int s = 0; s < nsh + nsa; ++s)
    for (int d = 0; d < 3; ++d) {
      double e[2];
      for (int k = 0; k < 2; ++k) {
        auto a = ao0;
        auto x = aux0;
        auto &c = s < nsh ? a[s].center : x[s - nsh].center;
        c[d] += k ? -h : h;
        e[k] = energy(a, x);
      }
      const double fd = (e[0] - e[1]) / (2 * h);
      err = std::max(err, std::abs(fd - g[s + size_t(nsh + nsa) * d]));
      big = std::max(big, std::abs(fd));
    }
  std::printf("pure=%d DF coulomb gradient: worst error %.2e of %.2e\n", pure, err, big);
  CHECK(err / big < 1e-7);
}

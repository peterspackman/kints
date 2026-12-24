// COSX exchange against exact exchange from libcint four-index integrals.
#include "../src/cosx/cosx_bound.h"
#include "libcint_ref.h"
#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <kint/core/spherical.h>
#include <kint/cosx.h>
#include <random>

extern "C" {
int int2e_sph(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int2e_cart(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int1e_rinv_sph(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int1e_rinv_cart(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
}

using namespace kint;
using namespace kint::test;

namespace {

const std::vector<Atom> mol = {
    {8, {0.0, 0.0, 0.22}}, {1, {0.0, 1.43, -0.89}}, {1, {0.0, -1.43, -0.89}}, {6, {2.9, 0.4, 1.3}}};

std::vector<std::pair<int, Shell>> shells() {
  std::vector<std::pair<int, Shell>> s;
  for (int a = 0; a < int(mol.size()); ++a) {
    const auto r = mol[a].r;
    if (mol[a].Z == 1) {
      s.push_back({a, Shell{0, r, {13.0, 1.96, 0.444}, {0.0197, 0.138, 0.478}}});
      s.push_back({a, Shell{0, r, {0.122}, {0.3}}});
      s.push_back({a, Shell{1, r, {0.8}, {1.0}}});
    } else {
      s.push_back(
          {a, Shell{0, r, {2266.0, 340.0, 77.0, 21.0, 6.6}, {0.0053, 0.039, 0.17, 0.47, 0.43}}});
      s.push_back({a, Shell{0, r, {0.85, 0.27}, {0.5, 0.6}}});
      s.push_back({a, Shell{1, r, {17.7, 3.86, 1.05}, {0.043, 0.23, 0.51}}});
      s.push_back({a, Shell{1, r, {0.27}, {0.6}}});
      s.push_back({a, Shell{2, r, {1.2}, {1.0}}});
    }
  }
  s.push_back({0, Shell{3, mol[0].r, {1.1}, {1.0}}});
  return s;
}

// K_mn = sum_lk D_lk (ml|nk) from libcint, with the operator
// erf(omega r12) / r12 for omega > 0.
std::vector<double> exact_exchange(CintSystem &cs, bool pure, const std::vector<double> &Dh, int n,
                                   double omega = 0.0) {
  cs.env[PTR_RANGE_OMEGA] = omega;
  std::vector<double> Kx(size_t(n) * n, 0.0);
  std::vector<int> off(cs.nbas + 1, 0);
  for (int s = 0; s < cs.nbas; ++s) {
    const int l = cs.bas[s * BAS_SLOTS + ANG_OF];
    off[s + 1] = off[s] + (pure ? 2 * l + 1 : (l + 1) * (l + 2) / 2);
  }
  for (int a = 0; a < cs.nbas; ++a)
    for (int b = 0; b < cs.nbas; ++b)
      for (int c = 0; c < cs.nbas; ++c)
        for (int d = 0; d < cs.nbas; ++d) {
          const int na = off[a + 1] - off[a], nb = off[b + 1] - off[b], nc = off[c + 1] - off[c],
                    nd = off[d + 1] - off[d];
          std::vector<double> buf(na * nb * nc * nd);
          int shls[4] = {a, b, c, d};
          (pure ? int2e_sph : int2e_cart)(buf.data(), nullptr, shls, cs.atm.data(), cs.natm,
                                          cs.bas.data(), cs.nbas, cs.env.data(), nullptr, nullptr);
          // (m l | n k): m in a, l in b, n in c, k in d
          for (int k = 0; k < nd; ++k)
            for (int nn = 0; nn < nc; ++nn)
              for (int l = 0; l < nb; ++l)
                for (int m = 0; m < na; ++m)
                  Kx[(off[a] + m) + n * (off[c] + nn)] +=
                      Dh[(off[b] + l) + n * (off[d] + k)] * buf[m + na * (l + nb * (nn + nc * k))];
        }
  cs.env[PTR_RANGE_OMEGA] = 0.0;
  return Kx;
}

} // namespace

TEST_CASE("COSX K against exact exchange", "[cosx]") {
  const bool pure = GENERATE(true, false);
  INFO("pure = " << pure);
  CintSystem cs;
  cs.env.assign(PTR_ENV_START, 0.0);
  for (auto &a : mol)
    cs.add_centre(a.r, a.Z);
  std::vector<Shell> v;
  for (auto &[a, s] : shells()) {
    cs.add_shell(s, a, !pure);
    v.push_back(s);
  }
  Basis ao(v, pure);
  const int n = ao.nbf(), nocc = 7;

  // D = C C^T, C random
  std::mt19937 rng(3);
  std::normal_distribution<double> g(0, 0.3);
  std::vector<double> C(n * nocc), Dh(n * n);
  for (auto &c : C)
    c = g(rng);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      double s = 0;
      for (int k = 0; k < nocc; ++k)
        s += C[i + n * k] * C[j + n * k];
      Dh[i + n * j] = s;
    }
  Matrix D("D", n, n);
  {
    auto h = Kokkos::create_mirror_view(D);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
        h(i, j) = Dh[i + n * j];
    Kokkos::deep_copy(D, h);
  }

  // exact K_mn = sum_lk D_lk (ml|nk)
  std::vector<double> Kx = exact_exchange(cs, pure, Dh, n);
  double kmax = 0;
  for (double x : Kx)
    kmax = std::max(kmax, std::abs(x));

  auto err = [&](const Matrix &K) {
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, K);
    double e = 0;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
        e = std::max(e, std::abs(h(i, j) - Kx[i + n * j]));
    return e / kmax;
  };
  auto diff = [&](const Matrix &A, const Matrix &B) {
    auto ha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, A);
    auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, B);
    double e = 0;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
        e = std::max(e, std::abs(ha(i, j) - hb(i, j)));
    return e / kmax;
  };

  double prev = 1e300;
  for (int level = 1; level <= 3; ++level) {
    auto grid = MolecularGrid::cosx(mol, level);
    COSXOptions o;
    o.tolerance = 0.0;
    o.precision = COSXOptions::Precision::FP64;
    COSXPlan plan(ao, grid, o);
    Matrix K;
    plan.K(D, K);
    o.overlap_fit = false;
    COSXPlan raw(ao, grid, o);
    Matrix Kr;
    raw.K(D, Kr);
    const double e = err(K), er = err(Kr);
    std::printf("pure=%d level %d %6d points: K rel err fitted %.2e, unfitted %.2e\n", pure, level,
                grid.npoints(), e, er);
    CHECK(e < 2e-3);
    if (level == 3) {
      CHECK(e < prev);
      // screening changes K by much less than the grid
      COSXOptions os; // defaults
      COSXPlan scr(ao, grid, os);
      Matrix Ks;
      scr.K(D, Ks);
      const double es = diff(Ks, K);
      std::printf("pure=%d screened (tolerance %.0e) vs unscreened %.2e\n", pure, os.tolerance, es);
      CHECK(es < 1e-5);
      // incremental mode is the same operator
      Matrix Ki;
      scr.K(D, Ki, true);
      CHECK(diff(Ki, K) < 1e-5);
      // fp32 potential integrals
      COSXOptions o32 = o;
      o32.precision = COSXOptions::Precision::FP32;
      o32.overlap_fit = true;
      COSXPlan p32(ao, grid, o32);
      Matrix K32;
      p32.K(D, K32);
      const double e32 = diff(K32, K);
      std::printf("pure=%d fp32 integrals vs fp64 %.2e\n", pure, e32);
      CHECK(e32 < 1e-6);
      // and fp32 products
      o32.fp32_products = true;
      COSXPlan pp(ao, grid, o32);
      Matrix Kp;
      pp.K(D, Kp);
      const double ep = diff(Kp, K);
      std::printf("pure=%d fp32 integrals and products vs fp64 %.2e\n", pure, ep);
      CHECK(ep < 1e-5);
      // several densities at once: the same operator on each
      {
        std::vector<Matrix> Ds, Ks;
        for (int d = 0; d < 6; ++d) {
          Matrix Dd("Dd", D.extent(0), D.extent(1));
          auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, D);
          for (size_t i = 0; i < h.extent(0); ++i)
            for (size_t j = 0; j < h.extent(1); ++j)
              h(i, j) *= 1.0 + 0.3 * d + 0.01 * double((i + j) % 5);
          Kokkos::deep_copy(Dd, h);
          Ds.push_back(Dd);
        }
        pp.K(Ds, Ks);
        for (int d = 0; d < 6; ++d) {
          Matrix K1;
          pp.K(Ds[d], K1);
          const double eb = diff(Ks[d], K1);
          std::printf("pure=%d batched K density %d vs single %.2e\n", pure, d, eb);
          CHECK(eb < 1e-5);
        }
      }
    }
    prev = e;
  }
}

TEST_CASE("COSX envelope bounds every potential integral", "[cosx]") {
  const bool pure = GENERATE(true, false);
  INFO("pure = " << pure);
  CintSystem cs;
  cs.env.assign(PTR_ENV_START, 0.0);
  for (auto &a : mol)
    cs.add_centre(a.r, a.Z);
  std::vector<std::pair<int, Shell>> sh = shells();
  // diffuse and high-l shells besides the molecule's
  sh.push_back({3, Shell{0, mol[3].r, {0.03}, {1.0}}});
  sh.push_back({1, Shell{2, mol[1].r, {0.09}, {1.0}}});
  sh.push_back({3, Shell{4, mol[3].r, {2.1, 0.7}, {0.6, 0.5}}});
  sh.push_back({2, Shell{4, mol[2].r, {0.25}, {1.0}}});
  sh.push_back({0, Shell{3, mol[0].r, {0.06}, {1.0}}});
  for (auto &[a, s] : sh)
    cs.add_shell(s, a, !pure);
  std::mt19937 rng(11);
  std::uniform_real_distribution<double> u(-4.0, 4.0);
  std::vector<double> ratios;
  double worst = 1e300;
  for (int i = 0; i < int(sh.size()); ++i)
    for (int j = 0; j <= i; ++j) {
      const auto &A = sh[i].second, &B = sh[j].second;
      const int na = pure ? 2 * A.l + 1 : (A.l + 1) * (A.l + 2) / 2,
                nb = pure ? 2 * B.l + 1 : (B.l + 1) * (B.l + 2) / 2;
      std::vector<double> buf(size_t(na) * nb);
      // points at the centres, between them and around the molecule
      std::vector<std::array<double, 3>> pts{A.center, B.center};
      for (int d = 0; d < 3; ++d)
        pts.push_back({0.5 * (A.center[0] + B.center[0]), 0.5 * (A.center[1] + B.center[1]),
                       0.5 * (A.center[2] + B.center[2])});
      for (int k = 0; k < 40; ++k) {
        const auto &c = k % 2 ? A.center : B.center;
        const double r = 0.1 * (k / 2 + 1);
        pts.push_back({c[0] + r * u(rng) / 4, c[1] + r * u(rng) / 4, c[2] + r * u(rng) / 4});
        pts.push_back({c[0] + u(rng), c[1] + u(rng), c[2] + u(rng)});
      }
      for (const auto &C : pts) {
        cs.env[PTR_RINV_ORIG] = C[0];
        cs.env[PTR_RINV_ORIG + 1] = C[1];
        cs.env[PTR_RINV_ORIG + 2] = C[2];
        int shls[2] = {i, j};
        (pure ? int1e_rinv_sph : int1e_rinv_cart)(buf.data(), nullptr, shls, cs.atm.data(), cs.natm,
                                                  cs.bas.data(), cs.nbas, cs.env.data(), nullptr,
                                                  nullptr);
        double vmax = 0.0;
        for (double v : buf)
          vmax = std::max(vmax, std::abs(v));
        const double bound = detail::cosx_envelope_bound(A, B, pure, C);
        if (vmax > 1e-14) {
          ratios.push_back(bound / vmax);
          worst = std::min(worst, bound / vmax);
        }
        INFO("shells " << i << " (l " << A.l << ") " << j << " (l " << B.l << ")");
        // libcint's own rounding near 1e-16
        CHECK(bound >= vmax * (1.0 - 1e-10) - 1e-15);
      }
    }
  std::sort(ratios.begin(), ratios.end());
  std::printf("pure=%d envelope / max |V|: min %.3g, median %.3g, 90%% %.3g (%zu)\n", pure, worst,
              ratios[ratios.size() / 2], ratios[ratios.size() * 9 / 10], ratios.size());
}

TEST_CASE("COSX screening error within its tolerance", "[cosx]") {
  const bool pure = GENERATE(true, false);
  INFO("pure = " << pure);
  std::vector<Shell> v;
  for (auto &[a, s] : shells())
    v.push_back(s);
  Basis ao(v, pure);
  const int n = ao.nbf(), nocc = 7;
  std::mt19937 rng(5);
  std::normal_distribution<double> g(0, 0.3);
  auto density = [&](double scale) {
    std::vector<double> C(size_t(n) * nocc);
    for (auto &c : C)
      c = g(rng);
    Matrix D("D", n, n);
    auto h = Kokkos::create_mirror_view(D);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        double s = 0;
        for (int k = 0; k < nocc; ++k)
          s += C[i + n * k] * C[j + n * k];
        h(i, j) = scale * s;
      }
    Kokkos::deep_copy(D, h);
    return D;
  };
  auto fro = [&](const Matrix &A, const Matrix &B) {
    auto ha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, A);
    auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, B);
    double e = 0;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
        e += (ha(i, j) - hb(i, j)) * (ha(i, j) - hb(i, j));
    return std::sqrt(e);
  };
  for (int level = 1; level <= 2; ++level) {
    auto grid = MolecularGrid::cosx(mol, level);
    COSXOptions o;
    o.precision = COSXOptions::Precision::FP64;
    o.tolerance = 0.0;
    COSXPlan exact(ao, grid, o);
    for (double scale : {1.0, 1e-4}) {
      const Matrix D = density(scale);
      Matrix K0;
      exact.K(D, K0);
      for (double tol : {1e-3, 1e-5, 1e-7, 1e-9}) {
        o.tolerance = tol;
        COSXPlan plan(ao, grid, o);
        Matrix K;
        plan.K(D, K, scale < 1.0);
        const double e = fro(K, K0);
        std::printf("pure=%d level %d |D| x %.0e tolerance %.0e: |dK|_F %.2e (%.1e of it), "
                    "evaluated %.3f\n",
                    pure, level, scale, tol, e, e / tol, plan.last_timings().pairs_evaluated);
        CHECK(e <= tol);
      }
    }
  }
}

TEST_CASE("COSX long-range K against exact long-range exchange", "[cosx]") {
  const bool pure = GENERATE(true, false);
  CintSystem cs;
  cs.env.assign(PTR_ENV_START, 0.0);
  for (auto &a : mol)
    cs.add_centre(a.r, a.Z);
  std::vector<Shell> v;
  for (auto &[a, s] : shells()) {
    cs.add_shell(s, a, !pure);
    v.push_back(s);
  }
  Basis ao(v, pure);
  const int n = ao.nbf(), nocc = 7;
  std::mt19937 rng(3);
  std::normal_distribution<double> g(0, 0.3);
  std::vector<double> C(n * nocc), Dh(n * n);
  for (auto &c : C)
    c = g(rng);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      double s = 0;
      for (int k = 0; k < nocc; ++k)
        s += C[i + n * k] * C[j + n * k];
      Dh[i + n * j] = s;
    }
  Matrix D("D", n, n);
  {
    auto h = Kokkos::create_mirror_view(D);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
        h(i, j) = Dh[i + n * j];
    Kokkos::deep_copy(D, h);
  }
  auto grid = MolecularGrid::cosx(mol, 3);
  const std::vector<double> K0 = exact_exchange(cs, pure, Dh, n);
  for (const double omega : {0.11, 0.33, 1.0}) {
    const std::vector<double> Kx = exact_exchange(cs, pure, Dh, n, omega);
    double kmax = 0, dmax = 0;
    for (size_t i = 0; i < Kx.size(); ++i) {
      kmax = std::max(kmax, std::abs(Kx[i]));
      dmax = std::max(dmax, std::abs(Kx[i] - K0[i]));
    }
    for (const auto prec : {COSXOptions::Precision::FP64, COSXOptions::Precision::FP32}) {
      COSXOptions o;
      o.precision = prec;
      COSXPlan plan(ao, grid, o);
      Matrix K;
      plan.K(D, K, false, omega);
      auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, K);
      double e = 0;
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
          e = std::max(e, std::abs(h(i, j) - Kx[i + n * j]));
      std::printf("pure=%d omega %.2f %s: long-range K rel err %.2e (differs from the Coulomb "
                  "K by %.2e)\n",
                  pure, omega, prec == COSXOptions::Precision::FP64 ? "fp64" : "fp32", e / kmax,
                  dmax / kmax);
      // the grid's error, as for the Coulomb K on this grid
      CHECK(e / kmax < 2e-4);
      CHECK(e < 1e-2 * dmax);
    }
  }
}

// Every potential-integral algorithm compiled for a class gives the same K
// (in default builds only the chosen one is, so this compares it with itself;
// KINT_ALGORITHM_SWEEP builds compare them all).
TEST_CASE("COSX K by each potential-integral algorithm", "[cosx]") {
  const bool pure = GENERATE(true, false);
  const bool f32 = GENERATE(false, true);
  INFO("pure = " << pure << ", fp32 = " << f32);
  std::vector<Shell> v;
  for (auto &[a, s] : shells())
    v.push_back(s);
  v.push_back(Shell{4, mol[0].r, {1.6}, {1.0}});
  v.push_back(Shell{4, mol[3].r, {0.9}, {1.0}});
  v.push_back(Shell{3, mol[3].r, {0.7, 2.1}, {0.6, 0.5}});
  v.push_back(Shell{2, mol[1].r, {1.3, 0.4}, {0.5, 0.7}});
  Basis ao(v, pure);
  const int n = ao.nbf();
  std::mt19937 rng(5);
  std::normal_distribution<double> g(0, 0.3);
  std::vector<double> C(n * 6);
  for (auto &c : C)
    c = g(rng);
  Matrix D("D", n, n);
  {
    auto h = Kokkos::create_mirror_view(D);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        double s = 0;
        for (int k = 0; k < 6; ++k)
          s += C[i + n * k] * C[j + n * k];
        h(i, j) = s;
      }
    Kokkos::deep_copy(D, h);
  }
  auto grid = MolecularGrid::cosx(mol, 1);
  auto build = [&](const char *algo) {
    setenv("KINT_POTENTIAL_ALGO", algo, 1);
    COSXOptions o;
    o.tolerance = 0.0;
    o.precision = f32 ? COSXOptions::Precision::FP32 : COSXOptions::Precision::FP64;
    COSXPlan plan(ao, grid, o);
    Matrix K;
    plan.K(D, K);
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, K);
    unsetenv("KINT_POTENTIAL_ALGO");
    return h;
  };
  const auto Km = build("md");
  for (const char *algo : {"rys", "os"}) {
    const auto Ka = build(algo);
    double e = 0, kmax = 0;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        e = std::max(e, std::abs(Km(i, j) - Ka(i, j)));
        kmax = std::max(kmax, std::abs(Km(i, j)));
      }
    INFO(algo << ": max |K - K_md| / max |K| = " << e / kmax);
    CHECK(e / kmax < (f32 ? 2e-6 : 1e-12));
  }
}

TEST_CASE("COSX gradient against finite differences", "[cosx][gradient]") {
  const bool pure = GENERATE(true, false);
  const bool fit = GENERATE(true, false);
  const double omega = GENERATE(0.0, 0.4);
  INFO("pure = " << pure << ", overlap fit = " << fit << ", omega = " << omega);
  const auto sh = shells();
  const int natom = int(mol.size());
  std::vector<Shell> v;
  for (auto &[a, s] : sh)
    v.push_back(s);
  const Basis ao(v, pure);
  const int n = ao.nbf();
  std::mt19937 rng(11);
  std::normal_distribution<double> g(0, 0.3);
  std::vector<double> C(n * 5);
  for (auto &c : C)
    c = g(rng);
  Matrix D("D", n, n);
  auto Dh = Kokkos::create_mirror_view(D);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      double s = 0;
      for (int k = 0; k < 5; ++k)
        s += C[i + n * k] * C[j + n * k];
      Dh(i, j) = s;
    }
  Kokkos::deep_copy(D, Dh);
  COSXOptions o;
  o.tolerance = 0.0;
  o.precision = COSXOptions::Precision::FP64;
  o.overlap_fit = fit;
  auto energy = [&](const std::vector<Atom> &atoms) {
    std::vector<Shell> s;
    for (auto &[a, x] : sh) {
      s.push_back(x);
      s.back().center = atoms[a].r;
    }
    COSXPlan plan(Basis(s, pure), MolecularGrid::cosx(atoms, 1), o);
    Matrix K;
    plan.K(D, K, false, omega);
    const auto Kh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, K);
    double e = 0;
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        e += Dh(i, j) * Kh(i, j);
    return e;
  };
  const auto G = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace{},
      COSXPlan(ao, MolecularGrid::cosx(mol, 1), o).gradient({D}, 1e-11, omega));
  std::vector<std::array<double, 3>> ga(natom, {0, 0, 0});
  for (size_t s = 0; s < sh.size(); ++s)
    for (int d = 0; d < 3; ++d)
      ga[sh[s].first][d] += G(s, d);
  for (int a = 0; a < natom; ++a)
    for (int d = 0; d < 3; ++d)
      ga[a][d] += G(sh.size() + a, d);
  const double h = 1e-4;
  double err = 0, big = 0;
  for (int a = 0; a < natom; ++a)
    for (int d = 0; d < 3; ++d) {
      auto p = mol, m = mol;
      p[a].r[d] += h;
      m[a].r[d] -= h;
      const double fd = (energy(p) - energy(m)) / (2 * h);
      std::printf("  atom %d %c fd % .8e analytic % .8e\n", a, "xyz"[d], fd, ga[a][d]);
      err = std::max(err, std::abs(fd - ga[a][d]));
      big = std::max(big, std::abs(fd));
    }
  std::printf("pure=%d fit=%d omega %.1f COSX gradient: max |fd - analytic| %.2e (max |g| %.2e)\n",
              pure, fit, omega, err, big);
  CHECK(err < 1e-6 * std::max(1.0, big));
  // fp32 potential integrals: atom sums against fp64
  auto o32 = o;
  o32.precision = COSXOptions::Precision::FP32;
  const auto G32 = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace{},
      COSXPlan(ao, MolecularGrid::cosx(mol, 1), o32).gradient({D}, 1e-11, omega));
  std::vector<std::array<double, 3>> g32(natom, {0, 0, 0});
  for (size_t s = 0; s < sh.size(); ++s)
    for (int d = 0; d < 3; ++d)
      g32[sh[s].first][d] += G32(s, d);
  for (int a = 0; a < natom; ++a)
    for (int d = 0; d < 3; ++d)
      g32[a][d] += G32(sh.size() + a, d);
  double e32 = 0;
  for (int a = 0; a < natom; ++a)
    for (int d = 0; d < 3; ++d)
      e32 = std::max(e32, std::abs(g32[a][d] - ga[a][d]));
  std::printf("pure=%d fit=%d omega %.1f COSX gradient fp32 vs fp64: %.2e\n", pure, fit, omega,
              e32);
  CHECK(e32 < 1e-5 * std::max(1.0, big));
}

TEST_CASE("fp32 COSX K has no systematic scale error", "[cosx]") {
  // A rounded constant shared by every integral (a transform coefficient, a
  // prefactor) scales fp32 K by a fixed relative error that no sum averages
  // away, and the SCF energy inherits it in full. Fit K32 = (1 + eps) K64 and
  // require eps well below a float rounding.
  const bool pure = GENERATE(true, false);
  INFO("pure = " << pure);
  std::vector<Shell> v;
  for (auto &[a, s] : shells())
    v.push_back(s);
  Basis ao(v, pure);
  const int n = ao.nbf(), nocc = 7;
  std::mt19937 rng(5);
  std::normal_distribution<double> g(0, 0.3);
  std::vector<double> C(n * nocc);
  for (auto &c : C)
    c = g(rng);
  Matrix D("D", n, n);
  auto hd = Kokkos::create_mirror_view(D);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      double s = 0;
      for (int k = 0; k < nocc; ++k)
        s += C[i + n * k] * C[j + n * k];
      hd(i, j) = s;
    }
  Kokkos::deep_copy(D, hd);
  auto grid = MolecularGrid::cosx(mol, 2);
  Matrix K[2];
  for (int p = 0; p < 2; ++p) {
    COSXOptions o;
    o.tolerance = 0.0;
    o.precision = p ? COSXOptions::Precision::FP32 : COSXOptions::Precision::FP64;
    COSXPlan(ao, grid, o).K(D, K[p]);
  }
  auto k64 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, K[0]);
  auto k32 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, K[1]);
  double kk = 0, dk = 0;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      kk += k64(i, j) * k64(i, j);
      dk += (k32(i, j) - k64(i, j)) * k64(i, j);
    }
  const double eps = dk / kk;
  std::printf("pure=%d fp32 K = (1 %+.2e) fp64 K\n", pure, eps);
  CHECK(std::abs(eps) < 2.5e-8);
}

TEST_CASE("COSX overlap derivatives against finite differences", "[cosx]") {
  const bool pure = GENERATE(true, false);
  const auto sh = shells();
  const int natom = int(mol.size());
  std::vector<Shell> v;
  std::vector<int> sh_atom;
  for (auto &[a, s] : sh) {
    v.push_back(s);
    sh_atom.push_back(a);
  }
  const Basis ao(v, pure);
  const int n = ao.nbf(), nc = 3;
  std::mt19937 rng(23);
  std::normal_distribution<double> gdist(0.0, 0.4);
  Matrix Y("Y", n, nc);
  auto Yh = Kokkos::create_mirror_view(Y);
  for (int j = 0; j < nc; ++j)
    for (int i = 0; i < n; ++i)
      Yh(i, j) = gdist(rng);
  Kokkos::deep_copy(Y, Yh);

  GridOptions gopt;
  gopt.partition_cutoff = 0.0;
  COSXOptions o;
  o.overlap_fit = false;
  const COSXPlan plan(ao, MolecularGrid::cosx(mol, 1, gopt), o);
  const auto dSY = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                       plan.overlap_derivatives(Y, sh_atom));

  // Numerical overlap times Y at arbitrary geometry
  auto snum_Y = [&](const std::vector<Atom> &atoms) {
    std::vector<Shell> s;
    for (auto &[a, x] : sh) {
      s.push_back(x);
      s.back().center = atoms[a].r;
    }
    const Basis b(s, pure);
    const auto &bd = b.device();
    auto coef_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, bd.coefficient);
    auto exp_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, bd.exponent);
    auto fp_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, bd.first_prim);
    auto np_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, bd.nprim);
    const auto grid = MolecularGrid::cosx(atoms, 1, gopt);
    auto pts = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, grid.device().points);
    const int npts = grid.npoints();
    std::vector<double> SY(size_t(n) * nc, 0.0), phi(n);
    for (int g = 0; g < npts; ++g) {
      const double x = pts(g, 0), y = pts(g, 1), z = pts(g, 2), w = pts(g, 3);
      for (int is = 0; is < b.nshells(); ++is) {
        const auto &sc = s[is];
        const double dx = x - sc.center[0], dy = y - sc.center[1], dz = z - sc.center[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        double rad = 0.0;
        for (int p = fp_h(is); p < fp_h(is) + np_h(is); ++p)
          rad += coef_h(p) * std::exp(-exp_h(p) * r2);
        const int f0 = b.first_bf()[is], L = sc.l;
        double cart[15];
        const int nca = ncart(L);
        for (int k = 0; k < nca; ++k) {
          const auto pw = cart_powers(L, k);
          double val = rad;
          for (int q = 0; q < pw.x; ++q)
            val *= dx;
          for (int q = 0; q < pw.y; ++q)
            val *= dy;
          for (int q = 0; q < pw.z; ++q)
            val *= dz;
          cart[k] = val;
        }
        auto store = [&](auto Ld) {
          to_shell_functions<decltype(Ld)::value>(
              pure, [&](int k) { return cart[k]; }, [&](int m, double val) { phi[f0 + m] = val; });
        };
        if (L == 0)
          store(std::integral_constant<int, 0>{});
        else if (L == 1)
          store(std::integral_constant<int, 1>{});
        else if (L == 2)
          store(std::integral_constant<int, 2>{});
        else if (L == 3)
          store(std::integral_constant<int, 3>{});
        else if (L == 4)
          store(std::integral_constant<int, 4>{});
      }
      double py[3] = {0.0, 0.0, 0.0};
      for (int j = 0; j < nc; ++j)
        for (int nu = 0; nu < n; ++nu)
          py[j] += phi[nu] * Yh(nu, j);
      for (int j = 0; j < nc; ++j) {
        const double wpy = w * py[j];
        for (int mu = 0; mu < n; ++mu)
          SY[mu + size_t(n) * j] += phi[mu] * wpy;
      }
    }
    return SY;
  };

  const double h = 1e-5;
  double max_err = 0.0, max_val = 0.0;
  for (int a = 0; a < natom; ++a) {
    for (int d = 0; d < 3; ++d) {
      auto ap = mol, am = mol;
      ap[a].r[d] += h;
      am[a].r[d] -= h;
      const auto sp = snum_Y(ap), sm = snum_Y(am);
      const int X = 3 * a + d;
      for (int j = 0; j < nc; ++j) {
        for (int mu = 0; mu < n; ++mu) {
          const double fd = (sp[mu + size_t(n) * j] - sm[mu + size_t(n) * j]) / (2.0 * h);
          const double an = dSY(mu, X * nc + j);
          max_err = std::max(max_err, std::abs(an - fd));
          max_val = std::max(max_val, std::abs(an));
        }
      }
    }
  }
  std::printf("COSX overlap_derivatives pure=%d: max |an - fd| %.2e (max %.2e)\n", pure, max_err,
              max_val);
  CHECK(max_err < 1e-7 * max_val);
}

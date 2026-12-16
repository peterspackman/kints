// kint vs libcint, component by component, pure and Cartesian.
#include "libcint_ref.h"
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <kint/eri.h>
#include <kint/integrals.h>

extern "C" {
int int1e_ovlp_sph(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int1e_kin_sph(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int1e_nuc_sph(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int2c2e_sph(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int3c2e_sph(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int2e_sph(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int2e_cart(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int1e_ovlp_cart(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int1e_kin_cart(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int1e_nuc_cart(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int2c2e_cart(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int3c2e_cart(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int1e_r_sph(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int1e_rr_sph(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int1e_rrr_sph(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int1e_rrrr_sph(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int1e_r_cart(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int1e_rr_cart(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int1e_rrr_cart(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int1e_rrrr_cart(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
}

using namespace kint;
using namespace kint::test;

namespace {

struct Atom {
  int Z;
  std::array<double, 3> r;
};

const std::vector<Atom> atoms = {
    {8, {0.0, 0.1, -0.2}}, {1, {0.3, 1.5, 0.8}}, {6, {-1.2, -0.6, 1.1}}};

Shell sh(int l, std::array<double, 3> r, std::vector<double> e, std::vector<double> c) {
  return Shell{l, r, std::move(e), std::move(c)};
}

std::vector<std::pair<int, Shell>> ao_shells() {
  std::vector<std::pair<int, Shell>> s;
  for (int a = 0; a < 3; ++a) {
    const auto r = atoms[a].r;
    s.push_back({a, sh(0, r, {130.7, 23.8, 6.44}, {0.154, 0.535, 0.444})});
    s.push_back({a, sh(0, r, {0.52}, {1.0})});
    s.push_back({a, sh(1, r, {5.03, 1.17, 0.38}, {0.156, 0.607, 0.392})});
    s.push_back({a, sh(2, r, {1.2, 0.4}, {0.6, 0.5})});
  }
  s.push_back({0, sh(3, atoms[0].r, {0.9}, {1.0})});
  s.push_back({2, sh(4, atoms[2].r, {1.1}, {1.0})});
  s.push_back({0, sh(4, atoms[0].r, {1.7}, {1.0})});
  s.push_back({1, sh(3, atoms[1].r, {0.7, 0.25}, {0.4, 0.7})});
  return s;
}

std::vector<std::pair<int, Shell>> aux_shells() {
  std::vector<std::pair<int, Shell>> s;
  for (int a = 0; a < 3; ++a) {
    const auto r = atoms[a].r;
    s.push_back({a, sh(0, r, {40.0, 8.0}, {0.3, 0.8})});
    s.push_back({a, sh(1, r, {3.0}, {1.0})});
    s.push_back({a, sh(2, r, {2.0, 0.6}, {0.5, 0.6})});
  }
  for (int l = 3; l <= 6; ++l)
    s.push_back({l % 3, sh(l, atoms[l % 3].r, {1.5 - 0.15 * l}, {1.0})});
  return s;
}

Basis make_basis(const std::vector<std::pair<int, Shell>> &s, bool pure) {
  std::vector<Shell> v;
  for (auto &[a, x] : s)
    v.push_back(x);
  return Basis(v, pure);
}

CintSystem make_cint(bool cart) {
  CintSystem cs;
  cs.env.assign(PTR_ENV_START, 0.0);
  for (auto &a : atoms)
    cs.add_centre(a.r, a.Z);
  for (auto &[a, s] : ao_shells()) {
    cs.ao_shells.push_back(cs.nbas);
    cs.add_shell(s, a, cart);
  }
  for (auto &[a, s] : aux_shells()) {
    cs.aux_shells.push_back(cs.nbas);
    cs.add_shell(s, a, cart);
  }
  return cs;
}

using Fn = int (*)(double *, int *, int *, int *, int, int *, int, double *, void *, double *);

int nfun(int l, bool pure) { return pure ? 2 * l + 1 : (l + 1) * (l + 2) / 2; }

double compare_2(const Matrix &dev, CintSystem &cs, const std::vector<int> &shells, Fn fn,
                 bool pure) {
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, dev);
  double err = 0, big = 0;
  int fi = 0;
  for (int si : shells) {
    const int ni = nfun(cs.bas[si * BAS_SLOTS + ANG_OF], pure);
    int fj = 0;
    for (int sj : shells) {
      const int nj = nfun(cs.bas[sj * BAS_SLOTS + ANG_OF], pure);
      std::vector<double> buf(ni * nj);
      int shls[2] = {si, sj};
      fn(buf.data(), nullptr, shls, cs.atm.data(), cs.natm, cs.bas.data(), cs.nbas, cs.env.data(),
         nullptr, nullptr);
      for (int j = 0; j < nj; ++j)
        for (int i = 0; i < ni; ++i) {
          err = std::max(err, std::abs(buf[i + ni * j] - h(fi + i, fj + j)));
          big = std::max(big, std::abs(buf[i + ni * j]));
        }
      fj += nj;
    }
    fi += ni;
  }
  return err / big;
}

} // namespace

TEST_CASE("one-electron and 2c/3c Coulomb against libcint", "[reference]") {
  const bool pure = GENERATE(true, false);
  INFO("pure = " << pure);
  auto cs = make_cint(!pure);
  Basis ao = make_basis(ao_shells(), pure);
  Basis aux = make_basis(aux_shells(), pure);
  IntegralPlan plan(ao);

  const double tol = 1e-13; // relative to the largest element
  auto S = plan.overlap();
  auto T = plan.kinetic();
  std::vector<PointCharge> charges;
  for (auto &a : atoms)
    charges.push_back({double(a.Z), a.r});
  auto V = plan.nuclear(charges);
  // each potential-integral algorithm, where compiled (KINT_ALGORITHM_SWEEP)
  std::vector<std::pair<const char *, Matrix>> Valgo;
  for (const char *algo : {"md", "rys", "os"}) {
    setenv("KINT_POTENTIAL_ALGO", algo, 1);
    Valgo.push_back({algo, plan.nuclear(charges)});
  }
  unsetenv("KINT_POTENTIAL_ALGO");
  auto J2 = IntegralPlan::coulomb_2c(aux);

  const double eS = compare_2(S, cs, cs.ao_shells, pure ? int1e_ovlp_sph : int1e_ovlp_cart, pure);
  const double eT = compare_2(T, cs, cs.ao_shells, pure ? int1e_kin_sph : int1e_kin_cart, pure);
  const double eV = compare_2(V, cs, cs.ao_shells, pure ? int1e_nuc_sph : int1e_nuc_cart, pure);
  const double e2 = compare_2(J2, cs, cs.aux_shells, pure ? int2c2e_sph : int2c2e_cart, pure);
  std::printf("pure=%d  S %.2e  T %.2e  V %.2e  (P|Q) %.2e\n", pure, eS, eT, eV, e2);
  CHECK(eS < tol);
  CHECK(eT < tol);
  CHECK(eV < tol);
  for (auto &[algo, Va] : Valgo) {
    const double ea = compare_2(Va, cs, cs.ao_shells, pure ? int1e_nuc_sph : int1e_nuc_cart, pure);
    INFO("potential algorithm " << algo << ": V " << ea);
    CHECK(ea < tol);
  }
  CHECK(e2 < tol);

  // each 3c algorithm, where compiled (KINT_ALGORITHM_SWEEP)
  for (const char *algo : {"thread", "team"}) {
    setenv("KINT_3C_ALGO", algo, 1);
    auto J3 = plan.coulomb_3c(aux);
    unsetenv("KINT_3C_ALGO");
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, J3);
    Fn fn = pure ? int3c2e_sph : int3c2e_cart;
    double e3 = 0, big3 = 0;
    int fi = 0;
    for (int si : cs.ao_shells) {
      const int ni = nfun(cs.bas[si * BAS_SLOTS + ANG_OF], pure);
      int fj = 0;
      for (int sj : cs.ao_shells) {
        const int nj = nfun(cs.bas[sj * BAS_SLOTS + ANG_OF], pure);
        int fk = 0;
        for (int sk : cs.aux_shells) {
          const int nk = nfun(cs.bas[sk * BAS_SLOTS + ANG_OF], pure);
          std::vector<double> buf(ni * nj * nk);
          int shls[3] = {si, sj, sk};
          fn(buf.data(), nullptr, shls, cs.atm.data(), cs.natm, cs.bas.data(), cs.nbas,
             cs.env.data(), nullptr, nullptr);
          for (int k = 0; k < nk; ++k)
            for (int j = 0; j < nj; ++j)
              for (int i = 0; i < ni; ++i) {
                const double r = buf[i + ni * (j + nj * k)];
                e3 = std::max(e3, std::abs(r - h(fi + i, fj + j, fk + k)));
                big3 = std::max(big3, std::abs(r));
              }
          fk += nk;
        }
        fj += nj;
      }
      fi += ni;
    }
    e3 /= big3;
    std::printf("pure=%d  %s (ab|P) %.2e (max |ref| %.1f)\n", pure, algo, e3, big3);
    CHECK(e3 < tol);
  }
}

TEST_CASE("long-range 2c/3c integrals against libcint", "[reference]") {
  const bool pure = GENERATE(true, false);
  const double omega = GENERATE(0.2, 0.7);
  INFO("pure = " << pure << ", omega = " << omega);
  auto cs = make_cint(!pure);
  cs.env[PTR_RANGE_OMEGA] = omega;
  Basis ao = make_basis(ao_shells(), pure);
  Basis aux = make_basis(aux_shells(), pure);
  IntegralPlan plan(ao);
  // libcint's attenuated l = 6 pure (P|P) carries ~1e-11 in elements that
  // vanish by symmetry, larger relative to the smaller long-range values
  const double tol = 1e-9;
  const double e2 = compare_2(IntegralPlan::coulomb_2c(aux, omega), cs, cs.aux_shells,
                              pure ? int2c2e_sph : int2c2e_cart, pure);
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, plan.coulomb_3c(aux, omega));
  Fn fn = pure ? int3c2e_sph : int3c2e_cart;
  double e3 = 0, big3 = 0;
  int fi = 0;
  for (int si : cs.ao_shells) {
    const int ni = nfun(cs.bas[si * BAS_SLOTS + ANG_OF], pure);
    int fj = 0;
    for (int sj : cs.ao_shells) {
      const int nj = nfun(cs.bas[sj * BAS_SLOTS + ANG_OF], pure);
      int fk = 0;
      for (int sk : cs.aux_shells) {
        const int nk = nfun(cs.bas[sk * BAS_SLOTS + ANG_OF], pure);
        std::vector<double> buf(ni * nj * nk);
        int shls[3] = {si, sj, sk};
        fn(buf.data(), nullptr, shls, cs.atm.data(), cs.natm, cs.bas.data(), cs.nbas, cs.env.data(),
           nullptr, nullptr);
        for (int k = 0; k < nk; ++k)
          for (int j = 0; j < nj; ++j)
            for (int i = 0; i < ni; ++i) {
              const double r = buf[i + ni * (j + nj * k)];
              e3 = std::max(e3, std::abs(r - h(fi + i, fj + j, fk + k)));
              big3 = std::max(big3, std::abs(r));
            }
        fk += nk;
      }
      fj += nj;
    }
    fi += ni;
  }
  e3 /= big3;
  std::printf("pure=%d omega %.1f: long-range (P|Q) %.2e, (ab|P) %.2e\n", pure, omega, e2, e3);
  CHECK(e2 < tol);
  CHECK(e3 < tol);
}

TEST_CASE("multipole integrals against libcint", "[reference]") {
  const bool pure = GENERATE(true, false);
  INFO("pure = " << pure);
  auto cs = make_cint(!pure);
  const std::array<double, 3> O{0.3, -0.2, 0.5};
  for (int k = 0; k < 3; ++k)
    cs.env[PTR_COMMON_ORIG + k] = O[k];
  Basis ao = make_basis(ao_shells(), pure);
  IntegralPlan plan(ao);
  auto M = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, plan.multipole(4, O));
  Fn fns[2][5] = {{int1e_ovlp_cart, int1e_r_cart, int1e_rr_cart, int1e_rrr_cart, int1e_rrrr_cart},
                  {int1e_ovlp_sph, int1e_r_sph, int1e_rr_sph, int1e_rrr_sph, int1e_rrrr_sph}};
  double worst = 0;
  int comp = 0;
  for (int d = 0; d <= 4; ++d)
    for (int i = d; i >= 0; --i)
      for (int j = d - i; j >= 0; --j, ++comp) {
        const int k = d - i - j;
        // libcint component: axes of r_a r_b ..., first outermost
        int lc = 0;
        for (int m = 0; m < i; ++m)
          lc = 3 * lc + 0;
        for (int m = 0; m < j; ++m)
          lc = 3 * lc + 1;
        for (int m = 0; m < k; ++m)
          lc = 3 * lc + 2;
        int ncomp = 1;
        for (int m = 0; m < d; ++m)
          ncomp *= 3;
        double err = 0, big = 0;
        int fi = 0;
        for (int si : cs.ao_shells) {
          const int ni = nfun(cs.bas[si * BAS_SLOTS + ANG_OF], pure);
          int fj = 0;
          for (int sj : cs.ao_shells) {
            const int nj = nfun(cs.bas[sj * BAS_SLOTS + ANG_OF], pure);
            std::vector<double> buf(ni * nj * ncomp);
            int shls[2] = {si, sj};
            fns[pure][d](buf.data(), nullptr, shls, cs.atm.data(), cs.natm, cs.bas.data(), cs.nbas,
                         cs.env.data(), nullptr, nullptr);
            for (int b = 0; b < nj; ++b)
              for (int a = 0; a < ni; ++a) {
                const double ref = buf[lc * ni * nj + a + ni * b];
                err = std::max(err, std::abs(ref - M(fi + a, fj + b, comp)));
                big = std::max(big, std::abs(ref));
              }
            fj += nj;
          }
          fi += ni;
        }
        worst = std::max(worst, err / big);
        INFO("component " << i << j << k << " error " << err / big);
        CHECK(err / big < 1e-13);
      }
  std::printf("pure=%d multipoles to order 4: worst relative error %.2e\n", pure, worst);
}

TEST_CASE("four-centre integrals and J/K against libcint", "[reference][eri]") {
  if (device_build)
    SKIP("four-centre integrals run on host backends only");
  const bool pure = GENERATE(true, false);
  const double omega = GENERATE(0.0, 0.4);
  auto all = ao_shells();
  all.resize(14); // s to g, without the heaviest quartets
  CintSystem cs;
  cs.env.assign(PTR_ENV_START, 0.0);
  for (auto &a : atoms)
    cs.add_centre(a.r, a.Z);
  for (auto &[a, s] : all) {
    cs.ao_shells.push_back(cs.nbas);
    cs.add_shell(s, a, !pure);
  }
  cs.env[PTR_RANGE_OMEGA] = omega;
  const Basis ao = make_basis(all, pure);
  const int n = ao.nbf();
  ERIPlan plan(ao, 0.0, omega);
  auto t = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, plan.tensor());
  Fn fn = pure ? int2e_sph : int2e_cart;
  std::vector<int> off;
  {
    int f = 0;
    for (int s : cs.ao_shells) {
      off.push_back(f);
      f += nfun(cs.bas[s * BAS_SLOTS + ANG_OF], pure);
    }
  }
  double err = 0, big = 0;
  const int ns = int(cs.ao_shells.size());
  std::vector<double> buf;
  for (int i = 0; i < ns; ++i)
    for (int j = 0; j < ns; ++j)
      for (int k = 0; k < ns; ++k)
        for (int l = 0; l < ns; ++l) {
          int sh[4] = {i, j, k, l};
          int nf[4];
          for (int q = 0; q < 4; ++q)
            nf[q] = nfun(cs.bas[sh[q] * BAS_SLOTS + ANG_OF], pure);
          buf.assign(size_t(nf[0]) * nf[1] * nf[2] * nf[3], 0.0);
          fn(buf.data(), nullptr, sh, cs.atm.data(), cs.natm, cs.bas.data(), cs.nbas, cs.env.data(),
             nullptr, nullptr);
          for (int d = 0; d < nf[3]; ++d)
            for (int c = 0; c < nf[2]; ++c)
              for (int b = 0; b < nf[1]; ++b)
                for (int a = 0; a < nf[0]; ++a) {
                  const double r = buf[a + nf[0] * (b + nf[1] * (c + nf[2] * d))];
                  err = std::max(err,
                                 std::abs(r - t(off[i] + a, off[j] + b, off[k] + c, off[l] + d)));
                  big = std::max(big, std::abs(r));
                }
        }
  std::printf("pure=%d omega %.1f (ab|cd) n=%d: worst relative error %.2e\n", pure, omega, n,
              err / big);
  CHECK(err / big < 1e-12);

  // J and K of a symmetric D against the contracted tensor
  Matrix D("D", n, n), J("J", n, n), K("K", n, n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i <= j; ++i)
      D(i, j) = D(j, i) = std::sin(1.0 + i + 0.37 * j);
  plan.jk(D, J, K, 0.0);
  double ej = 0, ek = 0, bj = 0, bk = 0;
  for (int a = 0; a < n; ++a)
    for (int b = 0; b < n; ++b) {
      double jr = 0, kr = 0;
      for (int c = 0; c < n; ++c)
        for (int d = 0; d < n; ++d) {
          jr += t(a, b, c, d) * D(c, d);
          kr += t(a, c, b, d) * D(c, d);
        }
      ej = std::max(ej, std::abs(jr - J(a, b)));
      ek = std::max(ek, std::abs(kr - K(a, b)));
      bj = std::max(bj, std::abs(jr));
      bk = std::max(bk, std::abs(kr));
    }
  std::printf("pure=%d J rel err %.2e, K rel err %.2e\n", pure, ej / bj, ek / bk);
  CHECK(ej / bj < 1e-12);
  CHECK(ek / bk < 1e-12);

  // several densities at once match one at a time
  Matrix D2("D2", n, n), J2("J2", n, n), K2("K2", n, n), Jm[2], Km[2];
  for (int j = 0; j < n; ++j)
    for (int i = 0; i <= j; ++i)
      D2(i, j) = D2(j, i) = std::cos(0.3 + 0.7 * i * j);
  plan.jk(D2, J2, K2, 0.0);
  for (int s = 0; s < 2; ++s)
    Jm[s] = Matrix("Jm", n, n), Km[s] = Matrix("Km", n, n);
  plan.jk(std::vector<Matrix>{D, D2}, std::vector<Matrix>{Jm[0], Jm[1]},
          std::vector<Matrix>{Km[0], Km[1]}, 0.0);
  double em = 0;
  for (int a = 0; a < n; ++a)
    for (int b = 0; b < n; ++b)
      em = std::max({em, std::abs(Jm[0](a, b) - J(a, b)), std::abs(Km[0](a, b) - K(a, b)),
                     std::abs(Jm[1](a, b) - J2(a, b)), std::abs(Km[1](a, b) - K2(a, b))});
  CHECK(em < 1e-12 * std::max(bj, bk));
}

TEST_CASE("J and K of a density against libcint on every backend", "[reference][eri]") {
  const bool pure = GENERATE(true, false);
  const double omega = GENERATE(0.0, 0.4);
  auto all = ao_shells();
  all.resize(14);
  CintSystem cs;
  cs.env.assign(PTR_ENV_START, 0.0);
  for (auto &a : atoms)
    cs.add_centre(a.r, a.Z);
  for (auto &[a, s] : all) {
    cs.ao_shells.push_back(cs.nbas);
    cs.add_shell(s, a, !pure);
  }
  cs.env[PTR_RANGE_OMEGA] = omega;
  const Basis ao = make_basis(all, pure);
  const int n = ao.nbf();
  std::vector<int> off;
  {
    int f = 0;
    for (int s : cs.ao_shells) {
      off.push_back(f);
      f += nfun(cs.bas[s * BAS_SLOTS + ANG_OF], pure);
    }
  }
  std::vector<double> Dh(size_t(n) * n), Jr(size_t(n) * n, 0.0), Kr(size_t(n) * n, 0.0);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i <= j; ++i)
      Dh[i + size_t(n) * j] = Dh[j + size_t(n) * i] = std::sin(1.0 + i + 0.37 * j);
  Fn fn = pure ? int2e_sph : int2e_cart;
  const int ns = int(cs.ao_shells.size());
  std::vector<double> buf;
  for (int i = 0; i < ns; ++i)
    for (int j = 0; j < ns; ++j)
      for (int k = 0; k < ns; ++k)
        for (int l = 0; l < ns; ++l) {
          int sh[4] = {i, j, k, l};
          int nf[4];
          for (int q = 0; q < 4; ++q)
            nf[q] = nfun(cs.bas[sh[q] * BAS_SLOTS + ANG_OF], pure);
          buf.assign(size_t(nf[0]) * nf[1] * nf[2] * nf[3], 0.0);
          fn(buf.data(), nullptr, sh, cs.atm.data(), cs.natm, cs.bas.data(), cs.nbas, cs.env.data(),
             nullptr, nullptr);
          for (int d = 0; d < nf[3]; ++d)
            for (int c = 0; c < nf[2]; ++c)
              for (int b = 0; b < nf[1]; ++b)
                for (int a = 0; a < nf[0]; ++a) {
                  const double v = buf[a + nf[0] * (b + nf[1] * (c + nf[2] * d))];
                  Jr[(off[i] + a) + size_t(n) * (off[j] + b)] +=
                      v * Dh[(off[k] + c) + size_t(n) * (off[l] + d)];
                  // (ab|cd) D_bd -> K_ac
                  Kr[(off[i] + a) + size_t(n) * (off[k] + c)] +=
                      v * Dh[(off[j] + b) + size_t(n) * (off[l] + d)];
                }
        }
  ERIPlan plan(ao, 0.0, omega);
  Matrix D("D", n, n), J("J", n, n), K("K", n, n);
  {
    auto h = Kokkos::create_mirror_view(D);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        h(i, j) = Dh[i + size_t(n) * j];
    Kokkos::deep_copy(D, h);
  }
  plan.jk(D, J, K, 0.0);
  auto err = [&](const Matrix &M, const std::vector<double> &ref) {
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, M);
    double e = 0, big = 0;
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        e = std::max(e, std::abs(h(i, j) - ref[i + size_t(n) * j]));
        big = std::max(big, std::abs(ref[i + size_t(n) * j]));
      }
    return e / big;
  };
  const double ej = err(J, Jr), ek = err(K, Kr);
  std::printf("pure=%d omega %.1f n=%d: J relative error %.2e, K %.2e\n", pure, omega, n, ej, ek);
  CHECK(ej < 1e-12);
  CHECK(ek < 1e-12);
  // every quartet in fp32 (device builds; host builds ignore the bound)
  plan.set_jk_fp32(1e30);
  plan.jk(D, J, K, 0.0);
  const double ej32 = err(J, Jr), ek32 = err(K, Kr);
  std::printf("  fp32: J %.2e, K %.2e\n", ej32, ek32);
  CHECK(ej32 < (device_build ? 1e-6 : 1e-12));
  CHECK(ek32 < (device_build ? 1e-6 : 1e-12));
}

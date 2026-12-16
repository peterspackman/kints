// kint_cosx_bench <molecule> <basis> [--level N] [--reps N] [--tolerance t]
//                 [--precision] [--screen-error]
// COSX K timings by stage, and the difference from DF-K for the same density.
// --precision: the density from S-orthonormal occupied orbitals, and the
// fp32 K against fp64 for it. --screen-error: the screened K against K with
// nothing skipped, and the fraction of (pair, batch) items evaluated.
// Built with KINT_ALGORITHM_SWEEP, KINT_POTENTIAL_ALGO=md|rys|os picks the
// potential-integral algorithm for every class where it is compiled.
#include "basis_io.h"
#include <cstdio>
#include <kint/cosx.h>
#include <kint/df.h>
#include <kint/integrals.h>
#include <random>

using namespace kint;

int main(int argc, char **argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  std::string mol = argv[1], bname = argv[2];
  int level = 1, reps = 5;
  GridOptions gopt;
  double thr = -1;
  bool df = true, grad = false, precision = false, screen = false;
  for (int i = 3; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--level")
      level = std::atoi(argv[++i]);
    else if (a == "--reps")
      reps = std::atoi(argv[++i]);
    else if (a == "--tolerance")
      thr = std::atof(argv[++i]);
    else if (a == "--batch")
      gopt.batch_size = std::atoi(argv[++i]);
    else if (a == "--grad")
      grad = true;
    else if (a == "--no-df")
      df = false;
    else if (a == "--precision")
      precision = true;
    else if (a == "--screen-error")
      screen = true;
  }
  const std::string bdir = bench::basis_dir();
  auto atoms = bench::read_xyz(std::string(KINT_BENCH_DIR) + "/molecules/" + mol + ".xyz");
  Basis ao = bench::load_basis(bdir + "/" + bname + ".json", atoms);
  int nelec = 0;
  for (auto &a : atoms)
    nelec += a.Z;
  const int n = ao.nbf(), nocc = nelec / 2;

  {
    auto g = MolecularGrid::cosx(atoms, level, gopt);
    COSXPlan warm(ao, g);
  }
  ExecSpace().fence();
  Kokkos::Timer t;
  auto grid = MolecularGrid::cosx(atoms, level, gopt);
  ExecSpace().fence();
  const double t_grid = t.seconds();
  t.reset();
  COSXOptions o;
  if (thr >= 0)
    o.tolerance = thr;
  COSXPlan plan(ao, grid, o);
  ExecSpace().fence();
  const double t_plan = t.seconds();

  Matrix C("C", n, nocc), D("D", n, n);
  {
    auto h = Kokkos::create_mirror_view(C);
    std::mt19937 rng(1);
    std::normal_distribution<double> g(0, 1.0 / std::sqrt(double(n)));
    for (int i = 0; i < nocc; ++i)
      for (int m = 0; m < n; ++m)
        h(m, i) = g(rng);
    if (precision) {
      // Gram-Schmidt in the S metric: C^T S C = 1
      auto S = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, IntegralPlan(ao).overlap());
      std::vector<double> Sc(n);
      for (int i = 0; i < nocc; ++i) {
        for (int pass = 0; pass < 2; ++pass)
          for (int j = 0; j <= i; ++j) {
            for (int a = 0; a < n; ++a) {
              double v = 0;
              for (int b = 0; b < n; ++b)
                v += S(a, b) * h(b, j);
              Sc[a] = v;
            }
            double ov = 0;
            for (int a = 0; a < n; ++a)
              ov += h(a, i) * Sc[a];
            if (j < i)
              for (int a = 0; a < n; ++a)
                h(a, i) -= ov * h(a, j);
            else
              for (int a = 0; a < n; ++a)
                h(a, i) /= std::sqrt(ov);
          }
      }
    }
    Kokkos::deep_copy(C, h);
    auto hd = Kokkos::create_mirror_view(D);
    for (int a = 0; a < n; ++a)
      for (int b = 0; b < n; ++b) {
        double s = 0;
        for (int i = 0; i < nocc; ++i)
          s += h(a, i) * h(b, i);
        hd(a, b) = s;
      }
    Kokkos::deep_copy(D, hd);
  }
  Matrix K;
  plan.K(D, K);
  ExecSpace().fence();
  t.reset();
  for (int r = 0; r < reps; ++r)
    plan.K(D, K);
  ExecSpace().fence();
  const double tK = t.seconds() / reps;
  std::printf("kint-cosx %s %s level %d nao=%d points=%d batches=%d pairs=%d chunk=%d | "
              "grid %.3fs plan %.3fs  K %.2f ms\n",
              mol.c_str(), bname.c_str(), level, n, grid.npoints(), grid.nbatches(),
              plan.nshell_pairs(), plan.chunk_points(), t_grid, t_plan, tK * 1e3);
  if (precision) {
    COSXOptions o64 = o;
    o64.precision = COSXOptions::Precision::FP64;
    COSXOptions o32 = o;
    o32.precision = COSXOptions::Precision::FP32;
    Matrix K64, K32;
    COSXPlan(ao, grid, o64).K(D, K64);
    COSXPlan(ao, grid, o32).K(D, K32);
    auto a = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, K32);
    auto b = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, K64);
    auto hd = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, D);
    double e = 0, m = 0, t32 = 0, t64 = 0;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        e = std::max(e, std::abs(a(i, j) - b(i, j)));
        m = std::max(m, std::abs(b(i, j)));
        t32 += hd(i, j) * a(i, j);
        t64 += hd(i, j) * b(i, j);
      }
    // fp32 K as (1 + eps) times fp64 K, by least squares, and what is left
    double kk = 0, dk = 0;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        kk += b(i, j) * b(i, j);
        dk += (a(i, j) - b(i, j)) * b(i, j);
      }
    const double eps = dk / kk;
    double res = 0;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
        res = std::max(res, std::abs(a(i, j) - (1 + eps) * b(i, j)));
    std::printf("  fp32 vs fp64 K: max abs diff %.2e (max |K| %.2f); tr(DK) fp64 %.10f, "
                "fp32 - fp64 %.2e; K32 ~ (1 %+.2e) K64, residual %.2e\n",
                e, m, t64, t32 - t64, eps, res);
  }
  if (screen) {
    const double evaluated = plan.last_timings().pairs_evaluated;
    COSXOptions o0 = o;
    o0.tolerance = 0.0;
    Matrix K0;
    COSXPlan(ao, grid, o0).K(D, K0);
    auto a = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, K);
    auto b = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, K0);
    auto hd = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, D);
    double f = 0, tr = 0;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        f += (a(i, j) - b(i, j)) * (a(i, j) - b(i, j));
        tr += hd(i, j) * (a(i, j) - b(i, j));
      }
    std::printf("  screen: |dK|_F %.2e, tr(D dK) %.2e, evaluated %.2f%%\n", std::sqrt(f), tr,
                100 * evaluated);
  }
  if (grad) {
    const auto G0 =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, plan.gradient({D}, 0.0));
    for (double gt : {1e-13, 1e-12, 1e-11, 1e-10, 1e-9}) {
      Kokkos::Timer tg;
      const auto G =
          Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, plan.gradient({D}, gt));
      const double tt = tg.seconds();
      double e = 0, gm = 0;
      for (size_t i = 0; i < G.extent(0); ++i)
        for (int d = 0; d < 3; ++d) {
          e = std::max(e, std::abs(G(i, d) - G0(i, d)));
          gm = std::max(gm, std::abs(G0(i, d)));
        }
      std::printf("  gradient threshold %.0e: %.1f ms, max error %.2e (max |g| %.2e)\n", gt,
                  tt * 1e3, e, gm);
    }
  }
  if (std::getenv("KINT_PROFILE")) {
    const auto &s = plan.last_timings();
    std::printf("  stages (ms): collocation %.2f  F %.2f  screen %.2f  esp %.2f  XtG %.2f  "
                "total %.2f; (pair,batch) evaluated %.1f%%\n",
                s.collocation * 1e3, s.fock_f * 1e3, s.screen * 1e3, s.esp * 1e3, s.contract * 1e3,
                s.total * 1e3, 100 * s.pairs_evaluated);
  }
  if (df) {
    Basis aux = bench::load_basis(bdir + "/def2-universal-jkfit.json", atoms);
    DFOptions dfo;
    dfo.k_method = DFOptions::KMethod::FP64;
    dfo.fit_method = DFOptions::FitMethod::FP64;
    dfo.max_occupied = nocc;
    DFPlan dfp(ao, aux, dfo);
    Matrix Kd;
    dfp.K(C, Kd);
    auto a = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, K);
    auto b = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, Kd);
    double e = 0, m = 0, ex = 0, ed = 0;
    auto hd = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, D);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        e = std::max(e, std::abs(a(i, j) - b(i, j)));
        m = std::max(m, std::abs(b(i, j)));
        ex += hd(i, j) * a(i, j);
        ed += hd(i, j) * b(i, j);
      }
    std::printf("  vs DF-K: max abs diff %.2e (max |K| %.2f); tr(DK) cosx %.8f df %.8f "
                "(diff %.2e)\n",
                e, m, ex, ed, ex - ed);
  }
  return 0;
}

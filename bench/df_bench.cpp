// kint_df_bench <molecule> <basis> [aux] [--emulate] [--reps N]
// Molecules from bench/molecules/<name>.xyz, basis sets from
// $KINT_BASIS_DIR/<name>.json.
#include "basis_io.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <kint/df.h>
#include <kint/integrals.h>
#include <random>

using namespace kint;

int main(int argc, char **argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  if (argc < 3) {
    std::fprintf(stderr, "usage: kint_df_bench molecule basis [aux] [--emulate] [--reps N]\n");
    return 1;
  }
  std::string mol = argv[1], bname = argv[2], aname = "def2-universal-jkfit";
  bool emulate = false, check = false;
  int ozaki = 0;
  double pair_threshold = -1;
  bool fp64 = false;
  std::string io; // directory: read C.bin, write S/J/K (and reference) .bin
  int reps = 10;
  for (int i = 3; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--emulate")
      emulate = true;
    else if (a == "--check")
      check = true;
    else if (a == "--ozaki")
      ozaki = std::atoi(argv[++i]);
    else if (a == "--fp64")
      fp64 = true;
    else if (a == "--pair-threshold")
      pair_threshold = std::atof(argv[++i]);
    else if (a == "--io")
      io = argv[++i];
    else if (a == "--reps")
      reps = std::atoi(argv[++i]);
    else
      aname = a;
  }
  const std::string bdir = bench::basis_dir();
  auto atoms = bench::read_xyz(std::string(KINT_BENCH_DIR) + "/molecules/" + mol + ".xyz");
  Kokkos::Timer t;
  Basis ao = bench::load_basis(bdir + "/" + bname + ".json", atoms);
  Basis aux = bench::load_basis(bdir + "/" + aname + ".json", atoms);
  const double t_basis = t.seconds();
  int nelec = 0;
  for (auto &a : atoms)
    nelec += a.Z;
  const int n = ao.nbf(), nocc = nelec / 2;

  DFOptions o;
  if (pair_threshold >= 0)
    o.pair_threshold = pair_threshold;
  if (fp64) {
    o.k_method = DFOptions::KMethod::FP64;
    o.fit_method = DFOptions::FitMethod::FP64;
  }
  if (std::getenv("KINT_K_FP64"))
    o.k_method = DFOptions::KMethod::FP64;
  o.max_occupied = nocc;
  if (emulate) {
    o.k_method = DFOptions::KMethod::VendorEmulated;
  }
  if (ozaki) {
    o.k_method = DFOptions::KMethod::Ozaki;
    o.k_moduli = ozaki;
  }
  // warm-up plan (first CUDA/BLAS use, Boys table), then the timed one
  {
    DFPlan warm(ao, aux, o);
  }
  ExecSpace().fence();
  t.reset();
  DFPlan df(ao, aux, o);
  ExecSpace().fence();
  const double t_plan = t.seconds();
  const auto &st = df.setup_timings();

  Matrix C("C", n, nocc), D("D", n, n);
  {
    auto h = Kokkos::create_mirror_view(C);
    std::mt19937 rng(1);
    std::normal_distribution<double> g(0, 1.0 / std::sqrt(double(n)));
    std::ifstream cf(io + "/C.bin", std::ios::binary);
    if (!io.empty() && cf) {
      cf.read(reinterpret_cast<char *>(h.data()), sizeof(double) * n * nocc);
      if (!cf)
        throw std::runtime_error("C.bin is not nao x nocc");
    } else {
      for (int i = 0; i < nocc; ++i)
        for (int m = 0; m < n; ++m)
          h(m, i) = g(rng);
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
  Matrix J, K;
  df.J(D, J);
  df.K(C, K);
  ExecSpace().fence();
  t.reset();
  for (int r = 0; r < reps; ++r)
    df.J(D, J);
  ExecSpace().fence();
  const double tJ = t.seconds() / reps;
  t.reset();
  for (int r = 0; r < reps; ++r)
    df.K(C, K);
  ExecSpace().fence();
  const double tK = t.seconds() / reps;
  const double kflops = 4.0 * n * double(n) * aux.nbf() * nocc;
  std::printf("kint %s %s nao=%d naux=%d nocc=%d shellpairs=%d npf=%lld | "
              "basis %.3fs plan %.3fs (metric %.3f ints %.3f fit %.3f)  "
              "J %.2fms  K %.2fms (%.0f GF/s) ws %.2f GB%s\n",
              mol.c_str(), bname.c_str(), n, aux.nbf(), nocc, df.nshell_pairs(),
              (long long)df.npair_functions(), t_basis, t_plan, st.metric, st.integrals, st.fit,
              tJ * 1e3, tK * 1e3, kflops / tK * 1e-9, df.workspace_bytes() / 1e9,
              ozaki     ? " [ozaki]"
              : emulate ? " [emulated fp64]"
                        : "");
  auto dump = [&](const std::string &name, const Matrix &M) {
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, M);
    std::ofstream f(io + "/" + name, std::ios::binary);
    f.write(reinterpret_cast<const char *>(h.data()), sizeof(double) * h.size());
  };
  if (!io.empty()) {
    dump("kint_S.bin", IntegralPlan(ao).overlap());
    std::ofstream sf(io + "/kint_shells.txt");
    sf.precision(17);
    for (int i = 0; i < ao.nshells(); ++i) {
      const auto &sh = ao.shells()[i];
      sf << sh.center[0] << ' ' << sh.center[1] << ' ' << sh.center[2] << ' ' << sh.l << ' '
         << sh.exponents[0] << ' ' << ao.first_bf()[i] << '\n';
    }
    dump("kint_J.bin", J);
    dump("kint_K.bin", K);
    // common reference: all fp64, effectively unscreened
    DFOptions ro;
    ro.pair_threshold = 1e-16;
    ro.k_method = DFOptions::KMethod::FP64;
    ro.fit_method = DFOptions::FitMethod::FP64;
    ro.max_occupied = nocc;
    DFPlan ref(ao, aux, ro);
    Matrix Jr, Kr;
    ref.J(D, Jr);
    ref.K(C, Kr);
    dump("ref_J.bin", Jr);
    dump("ref_K.bin", Kr);
  }
  if (check) {
    DFOptions ro;
    ro.k_method = DFOptions::KMethod::FP64;
    ro.fit_method = DFOptions::FitMethod::FP64;
    DFPlan ref(ao, aux, ro);
    Matrix Jr, Kr;
    ref.J(D, Jr);
    ref.K(C, Kr);
    auto diff = [](const Matrix &a, const Matrix &b) {
      auto ha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, a);
      auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, b);
      double e = 0, m = 0;
      for (size_t i = 0; i < ha.extent(0); ++i)
        for (size_t j = 0; j < ha.extent(1); ++j) {
          e = std::max(e, std::abs(ha(i, j) - hb(i, j)));
          m = std::max(m, std::abs(hb(i, j)));
        }
      return std::make_pair(e, m);
    };
    auto [eJ, mJ] = diff(J, Jr);
    auto [eK, mK] = diff(K, Kr);
    std::printf("  vs fp64 plan: J max abs err %.2e (max |J| %.2f), K max abs "
                "err %.2e (max |K| %.2f)\n",
                eJ, mJ, eK, mK);
  }
  return 0;
}

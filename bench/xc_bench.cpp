// kint_xc_bench <molecule> <basis> <grid> [--chunk N] [--reps N] [--mixed] [--fp32] [--grad]
//   [--stats] [--factors] [--func id[,id...]]
// XC (B3LYP unless --func) energy and potential timings on a grid file of x, y, z, w
// (doubles) and the point's atom (int) per point, for a density from random
// orbitals. --stats: chunk count and mean functions per chunk against
// chunk_points.
#include "basis_io.h"
#include <cstdio>
#include <kint/xc.h>
#include <random>

using namespace kint;

int main(int argc, char **argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  std::string mol = argv[1], bname = argv[2], gname = argv[3];
  int reps = 3;
  XCOptions o;
  bool grad = false, stats = false, use_factors = false;
  std::vector<xc::Component> comps{{402, 1.0}};
  for (int i = 4; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--chunk")
      o.chunk_points = std::atoi(argv[++i]);
    else if (a == "--reps")
      reps = std::atoi(argv[++i]);
    else if (a == "--mixed")
      o.precision = XCOptions::Precision::Mixed;
    else if (a == "--fp32")
      o.precision = XCOptions::Precision::FP32;
    else if (a == "--grad")
      grad = true;
    else if (a == "--stats")
      stats = true;
    else if (a == "--factors")
      use_factors = true;
    else if (a == "--func") {
      comps.clear();
      std::string l = argv[++i];
      for (size_t p = 0; p < l.size();) {
        const size_t e = std::min(l.find(',', p), l.size());
        comps.push_back({std::atoi(l.substr(p, e - p).c_str()), 1.0});
        p = e + 1;
      }
    }
  }
  const std::string bdir = bench::basis_dir();
  auto atoms = bench::read_xyz(mol.find('/') != std::string::npos
                                   ? mol
                                   : std::string(KINT_BENCH_DIR) + "/molecules/" + mol + ".xyz");
  Basis ao = bench::load_basis(bdir + "/" + bname + ".json", atoms);
  std::vector<std::array<double, 4>> pts;
  std::vector<int> patom;
  {
    FILE *fp = std::fopen(gname.c_str(), "rb");
    if (!fp)
      throw std::runtime_error("cannot open " + gname);
    std::array<double, 4> p;
    int a;
    while (std::fread(p.data(), sizeof(double), 4, fp) == 4 &&
           std::fread(&a, sizeof(int), 1, fp) == 1) {
      pts.push_back(p);
      patom.push_back(a);
    }
    std::fclose(fp);
  }
  const auto grid = MolecularGrid::from_points(atoms, pts, patom);
  const xc::Functional f(comps);
  if (stats) {
    for (int cp : {128, 256, 512, 1024, 2048, 4096, 8192}) {
      XCOptions so = o;
      so.chunk_points = cp;
      XCPlan p(ao, grid, f, so);
      std::printf("chunk_points %5d: %5d chunks, %6.0f functions mean, %d max\n", cp, p.nchunks(),
                  p.mean_chunk_functions(), p.max_chunk_functions());
    }
  }
  int nelec = 0;
  for (auto &a : atoms)
    nelec += a.Z;
  const int n = ao.nbf(), nocc = nelec / 2;
  std::mt19937 rng(7);
  std::normal_distribution<double> gauss(0, 1.0 / std::sqrt(double(n)));
  std::vector<double> C(size_t(n) * nocc), Dh(size_t(n) * n, 0.0);
  for (auto &c : C)
    c = gauss(rng);
  for (int k = 0; k < nocc; ++k)
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        Dh[i + size_t(n) * j] += 2.0 * C[i + size_t(n) * k] * C[j + size_t(n) * k];
  std::vector<Matrix> D{Matrix("D", n, n)}, V, L;
  if (use_factors) {
    std::vector<double> l(C);
    for (auto &x : l)
      x *= std::sqrt(2.0);
    L.push_back(Matrix("L", n, nocc));
    Kokkos::deep_copy(L[0],
                      Kokkos::View<const double **, Kokkos::LayoutLeft, Kokkos::HostSpace,
                                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>(l.data(), n, nocc));
    o.factors = XCOptions::Factors::Always;
  }
  Kokkos::deep_copy(D[0], Kokkos::View<const double **, Kokkos::LayoutLeft, Kokkos::HostSpace,
                                       Kokkos::MemoryTraits<Kokkos::Unmanaged>>(Dh.data(), n, n));
  Kokkos::Timer t;
  XCPlan plan(ao, grid, f, o);
  ExecSpace().fence();
  std::printf("%s/%s: %d functions, %d points, %d chunks (%.0f functions mean), plan %.3f s\n",
              mol.c_str(), bname.c_str(), n, grid.npoints(), plan.nchunks(),
              plan.mean_chunk_functions(), t.seconds());
  double E = plan.vxc(D, V, L);
  for (int r = 0; r < reps; ++r) {
    ExecSpace().fence();
    t.reset();
    E = plan.vxc(D, V, L);
    ExecSpace().fence();
    std::printf("vxc %.1f ms  E_xc %.12f electrons %.8f\n", t.seconds() * 1e3, E,
                plan.last_electrons());
  }
  for (int r = 0; r < reps; ++r) {
    ExecSpace().fence();
    t.reset();
    E = plan.energy(D);
    ExecSpace().fence();
    std::printf("energy %.1f ms  E_xc %.12f\n", t.seconds() * 1e3, E);
  }
  if (grad)
    for (int r = 0; r < reps; ++r) {
      ExecSpace().fence();
      t.reset();
      const auto g = plan.gradient(D);
      ExecSpace().fence();
      std::printf("gradient %.1f ms  E_xc %.12f\n", t.seconds() * 1e3, g.energy);
    }
}

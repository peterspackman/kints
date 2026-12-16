// The XC gradient's parts against finite differences of the XC energy.
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstdio>
#include <kint/xc.h>
#include <random>
#include <vector>

using namespace kint;

namespace {

struct GradMol {
  std::vector<Atom> atoms = {{8, {0.0, 0.0, 0.22}},
                             {1, {0.0, 1.43, -0.89}},
                             {1, {0.1, -1.43, -0.79}},
                             {6, {2.9, 0.4, 1.3}}};
  // shells of every atom, and the atom of each basis function
  std::vector<Shell> shells(std::vector<int> *fn_atom, bool pure) const {
    std::vector<Shell> s;
    for (size_t a = 0; a < atoms.size(); ++a) {
      const auto r = atoms[a].r;
      const size_t n0 = s.size();
      if (atoms[a].Z == 1) {
        s.push_back(Shell{0, r, {13.0, 1.96, 0.444}, {0.0197, 0.138, 0.478}});
        s.push_back(Shell{0, r, {0.122}, {0.3}});
        s.push_back(Shell{1, r, {0.8}, {1.0}});
      } else {
        s.push_back(
            Shell{0, r, {2266.0, 340.0, 77.0, 21.0, 6.6}, {0.0053, 0.039, 0.17, 0.47, 0.43}});
        s.push_back(Shell{0, r, {0.85, 0.27}, {0.5, 0.6}});
        s.push_back(Shell{1, r, {17.7, 3.86, 1.05}, {0.043, 0.23, 0.51}});
        s.push_back(Shell{1, r, {0.27}, {0.6}});
        s.push_back(Shell{2, r, {1.2}, {1.0}});
        s.push_back(Shell{3, r, {0.9}, {1.0}});
        if (atoms[a].Z == 6)
          s.push_back(Shell{4, r, {0.8}, {1.0}});
      }
      if (fn_atom)
        for (size_t k = n0; k < s.size(); ++k) {
          const int l = s[k].l;
          const int n = pure ? 2 * l + 1 : (l + 1) * (l + 2) / 2;
          fn_atom->insert(fn_atom->end(), n, int(a));
        }
    }
    return s;
  }
};

} // namespace

TEST_CASE("XC gradient against finite differences", "[xc][gradient]") {
  const bool pure = GENERATE(true, false);
  const bool pol = GENERATE(false, true);
  GradMol mol;
  std::vector<int> fn_atom;
  const auto sh0 = mol.shells(&fn_atom, pure);
  const int n = Basis(sh0, pure).nbf();

  // grid: COSX level 2 points with their atoms, moved with them below
  auto cg = MolecularGrid::cosx(mol.atoms, 2);
  std::vector<std::array<double, 4>> pts0(cg.npoints());
  std::vector<int> patom(cg.npoints());
  {
    auto hp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, cg.device().points);
    auto ho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, cg.device().batch_offset);
    auto ha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, cg.device().batch_atom);
    for (int b = 0; b < cg.nbatches(); ++b)
      for (int g = ho(b); g < ho(b + 1); ++g) {
        pts0[g] = {hp(g, 0), hp(g, 1), hp(g, 2), hp(g, 3)};
        patom[g] = ha(b);
      }
  }

  // spin densities from random orbitals
  const int ns = pol ? 2 : 1;
  std::mt19937 rng(5);
  std::normal_distribution<double> gauss(0, 0.2);
  std::vector<Matrix> D(ns);
  for (int s = 0; s < ns; ++s) {
    const int no = s == 0 ? 7 : 5;
    std::vector<double> C(size_t(n) * no), Dh(size_t(n) * n, 0.0);
    for (auto &c : C)
      c = gauss(rng);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
        for (int k = 0; k < no; ++k)
          Dh[i + size_t(n) * j] += (pol ? 1.0 : 2.0) * C[i + size_t(n) * k] * C[j + size_t(n) * k];
    D[s] = Matrix("D", n, n);
    Kokkos::deep_copy(D[s], Kokkos::View<const double **, Kokkos::LayoutLeft, Kokkos::HostSpace,
                                         Kokkos::MemoryTraits<Kokkos::Unmanaged>>(Dh.data(), n, n));
  }

  struct Case {
    const char *name;
    std::vector<xc::Component> c;
    bool vv10{false};
  };
  for (const auto &fc : {Case{"svwn5", {{1, 1.0}, {7, 1.0}}}, Case{"pbe", {{101, 1.0}, {130, 1.0}}},
                         Case{"b3lyp", {{402, 1.0}}}, Case{"tpss", {{202, 1.0}, {231, 1.0}}},
                         Case{"r2scan", {{497, 1.0}, {498, 1.0}}},
                         Case{"m062x", {{450, 1.0}, {236, 1.0}}}, Case{"wb97x", {{464, 1.0}}},
                         Case{"cam-b3lyp", {{433, 1.0}}}, Case{"wb97x-v", {{466, 1.0}}, true},
                         Case{"wb97m-v", {{531, 1.0}}, true}, Case{"vv10", {}, true}}) {
    INFO(fc.name << " pure " << pure << " pol " << pol);
    xc::Functional f(fc.c);
    if (fc.vv10)
      f.set_nonlocal(xc::nonlocal_of(466));
    XCOptions o;
    o.chunk_points = 900;
    o.basis_threshold = 1e-14;
    // E with atom a's functions and points moved by h along k
    auto energy = [&](int a, int k, double h) {
      auto sh = sh0;
      std::vector<int> fa;
      mol.shells(&fa, pure);
      size_t f0 = 0;
      for (auto &s : sh) {
        if (fa[f0] == a)
          s.center[k] += h;
        f0 += pure ? 2 * s.l + 1 : (s.l + 1) * (s.l + 2) / 2;
      }
      auto pts = pts0;
      for (size_t g = 0; g < pts.size(); ++g)
        if (patom[g] == a)
          pts[g][k] += h;
      XCPlan plan(Basis(sh, pure), MolecularGrid::from_points(mol.atoms, pts, patom), f, o);
      std::vector<Matrix> V;
      return plan.vxc(D, V);
    };
    XCPlan plan(Basis(sh0, pure), MolecularGrid::from_points(mol.atoms, pts0, patom), f, o);
    REQUIRE(plan.nchunks() > 1);
    const auto g = plan.gradient(D);
    std::vector<Matrix> V;
    const double E = plan.vxc(D, V);
    CHECK(std::abs(g.energy - E) <= 1e-12 * std::abs(E));

    const int na = int(mol.atoms.size());
    std::vector<double> grad(3 * na, 0.0);
    for (int mu = 0; mu < n; ++mu)
      for (int k = 0; k < 3; ++k)
        grad[3 * fn_atom[mu] + k] -= 2.0 * g.function_terms[3 * mu + k];
    for (size_t p = 0; p < pts0.size(); ++p)
      for (int k = 0; k < 3; ++k)
        grad[3 * patom[p] + k] += 2.0 * g.point_terms[3 * p + k];
    // moving everything together leaves E unchanged
    double tsum[3] = {0, 0, 0}, gmax = 0;
    for (int a = 0; a < na; ++a)
      for (int k = 0; k < 3; ++k) {
        tsum[k] += grad[3 * a + k];
        gmax = std::max(gmax, std::abs(grad[3 * a + k]));
      }
    double worst = 0;
    const double h = 1e-4;
    for (int a = 0; a < na; ++a)
      for (int k = 0; k < 3; ++k) {
        const double fd = (energy(a, k, h) - energy(a, k, -h)) / (2 * h);
        worst = std::max(worst, std::abs(fd - grad[3 * a + k]));
      }
    std::printf("%-6s pure %d pol %d: |dE/dR| max %.3e, fd error %.2e, translation %.1e\n", fc.name,
                pure, pol, gmax, worst,
                std::max({std::abs(tsum[0]), std::abs(tsum[1]), std::abs(tsum[2])}));
    CHECK(worst <= 1e-7 * std::max(1.0, gmax));
    for (double t : tsum)
      CHECK(std::abs(t) <= 1e-10 * std::max(1.0, gmax));
    // the energy density is dE/dw: along a random change of the weights
    {
      std::uniform_real_distribution<double> uni(-1.0, 1.0);
      std::vector<double> dw(pts0.size());
      double an = 0;
      for (size_t p = 0; p < pts0.size(); ++p) {
        dw[p] = uni(rng) * pts0[p][3];
        an += dw[p] * g.energy_density[p];
      }
      auto energy_w = [&](double t) {
        auto pts = pts0;
        for (size_t p = 0; p < pts.size(); ++p)
          pts[p][3] += t * dw[p];
        XCPlan pw(Basis(sh0, pure), MolecularGrid::from_points(mol.atoms, pts, patom), f, o);
        std::vector<Matrix> Vw;
        return pw.vxc(D, Vw);
      };
      const double hw = 1e-4;
      const double fd = (energy_w(hw) - energy_w(-hw)) / (2 * hw);
      CHECK(std::abs(fd - an) <= 1e-8 * std::max(1.0, std::abs(an)));
    }
    // a local functional's energy density integrates to E
    if (!fc.vv10) {
      double es = 0;
      for (size_t p = 0; p < pts0.size(); ++p)
        es += pts0[p][3] * g.energy_density[p];
      CHECK(std::abs(es - E) <= 1e-10 * std::abs(E));
    }
  }
}

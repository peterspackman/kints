#include "host/common.h"
#include <algorithm>
#include <kint/grid.h>
#include <kint/xc.h>

// kint::host::XC: the XC energy and potential on a caller's grid.
namespace kint::host {

using namespace detail;

namespace {
std::vector<kint::xc::Component> components(const std::vector<std::pair<int, double>> &c) {
  std::vector<kint::xc::Component> out;
  for (const auto &[id, f] : c)
    out.push_back({id, f});
  return out;
}
} // namespace

struct XC::Impl {
  kint::Basis ao;
  kint::MolecularGrid grid;
  std::unique_ptr<kint::XCPlan> plan;
  mutable std::vector<kint::Matrix> D, V, L;
  // Copies the host densities (n x n each) into D.
  void upload(const std::vector<const double *> &Dh) const {
    const int n = ao.nbf(), ns = int(Dh.size());
    D.resize(ns);
    for (int s = 0; s < ns; ++s) {
      if (D[s].extent(0) != size_t(n))
        D[s] = kint::Matrix(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::D"), n, n);
      Kokkos::deep_copy(D[s], ConstHostMatrix(Dh[s], n, n));
    }
  }
};

bool XC::supported(const std::vector<std::pair<int, double>> &c) {
  for (const auto &[id, f] : c)
    if (!kint::xc::supported(id))
      return false;
  return true;
}

XC::XC(const std::vector<Shell> &ao, bool pure, const std::vector<Atom> &atoms,
       const std::vector<std::array<double, 4>> &points, const std::vector<int> &point_atom,
       const std::vector<std::pair<int, double>> &comps, Settings settings)
    : m_impl(std::make_unique<Impl>()) {
  initialize();
  auto &im = *m_impl;
  im.ao = to_basis(ao, pure);
  std::vector<kint::Atom> ka;
  for (const auto &a : atoms)
    ka.push_back({a.Z, a.r});
  im.grid = kint::MolecularGrid::from_points(ka, points, point_atom);
  kint::XCOptions o;
  o.basis_threshold = settings.basis_threshold;
  o.chunk_points = settings.chunk_points;
  o.precision = settings.fp32_density ? kint::XCOptions::Precision::FP32
                : settings.mixed      ? kint::XCOptions::Precision::Mixed
                                      : kint::XCOptions::Precision::FP64;
  o.workspace_limit = settings.workspace_limit;
  kint::xc::Functional f(components(comps));
  if (settings.vv10_b > 0)
    f.set_nonlocal({settings.vv10_b, settings.vv10_C});
  im.plan = std::make_unique<kint::XCPlan>(im.ao, im.grid, f, o);
}

XC::~XC() = default;

int XC::nbf() const { return m_impl->ao.nbf(); }

double XC::vxc(const std::vector<const double *> &D, const std::vector<double *> &V) const {
  return vxc(D, V, {});
}

double XC::vxc(const std::vector<const double *> &D, const std::vector<double *> &V,
               const std::vector<std::pair<const double *, int>> &L) const {
  auto &im = *m_impl;
  const int nl = int(L.size());
  im.L.resize(nl);
  for (int s = 0; s < nl; ++s) {
    const int n = im.ao.nbf(), r = L[s].second;
    if (im.L[s].extent(0) != size_t(n) || im.L[s].extent(1) != size_t(r))
      im.L[s] =
          kint::Matrix(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::L"), n, r);
    if (r > 0)
      Kokkos::deep_copy(im.L[s], ConstHostMatrix(L[s].first, n, r));
  }
  const int n = im.ao.nbf(), ns = int(D.size());
  im.upload(D);
  const double E = im.plan->vxc(im.D, im.V, im.L);
  for (int s = 0; s < ns; ++s)
    Kokkos::deep_copy(HostMatrix(V[s], n, n), im.V[s]);
  return E;
}

double XC::energy_fp64(const std::vector<const double *> &D) const {
  auto &im = *m_impl;
  im.upload(D);
  struct Restore {
    kint::XCPlan &plan;
    kint::XCOptions::Precision p;
    ~Restore() { plan.set_precision(p); }
  } restore{*im.plan, im.plan->precision()};
  im.plan->set_precision(kint::XCOptions::Precision::FP64);
  return im.plan->vxc(im.D, im.V);
}

double XC::gradient(const std::vector<const double *> &D, double *function_terms,
                    double *point_terms, double *energy_density) const {
  auto &im = *m_impl;
  im.upload(D);
  const auto g = im.plan->gradient(im.D);
  std::copy(g.function_terms.begin(), g.function_terms.end(), function_terms);
  std::copy(g.point_terms.begin(), g.point_terms.end(), point_terms);
  std::copy(g.energy_density.begin(), g.energy_density.end(), energy_density);
  return g.energy;
}

double XC::electrons() const { return m_impl->plan->last_electrons(); }

} // namespace kint::host

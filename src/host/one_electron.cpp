#include "host/common.h"
#include "host/md_integrals.h"
#include <cstdlib>
#include <kint/integrals.h>

// kint::host::initialize and the one-electron integrals.
namespace kint::host {

using namespace detail;

bool fp64_weak() { return kint::device_fp64_weak; }

void initialize() {
  if (!Kokkos::is_initialized() && !Kokkos::is_finalized()) {
    Kokkos::initialize();
    std::atexit([] { Kokkos::finalize(); });
  }
}

struct OneElectron::Impl {
  kint::IntegralPlan plan;
  void download(const kint::Matrix &d, double *x) const {
    const int n = plan.basis().nbf();
    Kokkos::deep_copy(HostMatrix(x, n, n), d);
  }
};

OneElectron::OneElectron(const std::vector<Shell> &ao, bool pure) {
  initialize();
  m_impl = std::make_unique<Impl>(Impl{kint::IntegralPlan(to_basis(ao, pure))});
}
OneElectron::~OneElectron() = default;
int OneElectron::nbf() const { return m_impl->plan.basis().nbf(); }
void OneElectron::overlap(double *S) const { m_impl->download(m_impl->plan.overlap(), S); }
void OneElectron::kinetic(double *T) const { m_impl->download(m_impl->plan.kinetic(), T); }
void OneElectron::nuclear(const std::vector<std::array<double, 4>> &charges, double *V) const {
  std::vector<kint::PointCharge> q;
  for (const auto &c : charges)
    q.push_back({c[0], {c[1], c[2], c[3]}});
  m_impl->download(m_impl->plan.nuclear(q), V);
}
void OneElectron::multipole(int order, const std::array<double, 3> &origin, double *M) const {
  const auto d = m_impl->plan.multipole(order, origin);
  Kokkos::deep_copy(Kokkos::View<double ***, Kokkos::LayoutLeft, Kokkos::HostSpace,
                                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>(M, d.extent(0),
                                                                          d.extent(1), d.extent(2)),
                    d);
}
void OneElectron::ecp(const std::vector<EcpCentre> &centres, double *U) const {
  m_impl->download(m_impl->plan.ecp(centres), U);
}

namespace {
void download_tensor3(const kint::Tensor3 &d, double *out) {
  Kokkos::deep_copy(
      Kokkos::View<double ***, Kokkos::LayoutLeft, Kokkos::HostSpace,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>(out, d.extent(0), d.extent(1),
                                                            d.extent(2)),
      d);
}
std::vector<kint::PointCharge> to_charges(const std::vector<std::array<double, 4>> &charges) {
  std::vector<kint::PointCharge> q;
  q.reserve(charges.size());
  for (const auto &c : charges)
    q.push_back({c[0], {c[1], c[2], c[3]}});
  return q;
}
} // namespace

void OneElectron::overlap_nabla(double *out) const {
  download_tensor3(m_impl->plan.overlap_nabla(), out);
}
void OneElectron::kinetic_nabla(double *out) const {
  download_tensor3(m_impl->plan.kinetic_nabla(), out);
}
void OneElectron::nuclear_nabla(const std::vector<std::array<double, 4>> &charges,
                                double *out) const {
  download_tensor3(m_impl->plan.nuclear_nabla(to_charges(charges)), out);
}
void OneElectron::multipole_nabla(int order, const std::array<double, 3> &origin,
                                  double *out) const {
  download_tensor3(m_impl->plan.multipole_nabla(order, origin), out);
}
void OneElectron::one_electron_hessian(const double *P, const double *Q,
                                       const std::vector<std::array<double, 4>> &charges,
                                       const std::vector<int> &shell_atom,
                                       const std::vector<int> &charge_atom, int natom, double *H,
                                       bool include_st) const {
  const int n = nbf();
  const auto Pd = in_matrix(P, n, n);
  const auto Qd = include_st ? in_matrix(Q, n, n) : kint::Matrix();
  const auto Hd = m_impl->plan.one_electron_hessian(Pd, Qd, to_charges(charges), shell_atom,
                                                    charge_atom, natom, include_st);
  Kokkos::deep_copy(HostMatrix(H, 3 * natom, 3 * natom), Hd);
}
void OneElectron::point_charge_potentials(const std::vector<const double *> &D,
                                          const std::vector<std::array<double, 3>> &points,
                                          double *V) const {
  const int n = nbf(), nd = int(D.size()), npts = int(points.size());
  std::vector<kint::Matrix> Dm;
  Dm.reserve(nd);
  for (const double *p : D)
    Dm.push_back(in_matrix(p, n, n));
  const auto Vd = m_impl->plan.point_charge_potentials(Dm, points);
  Kokkos::deep_copy(HostMatrix(V, npts, nd), Vd);
}
void OneElectron::point_charge_matrices(const double *Q, int nv,
                                        const std::vector<std::array<double, 3>> &points,
                                        double *out) const {
  const int npts = int(points.size());
  const auto Qd = in_matrix(Q, npts, nv);
  download_tensor3(m_impl->plan.point_charge_matrices(Qd, points), out);
}
void OneElectron::coulomb_2c(const std::vector<Shell> &basis, bool pure, double *M, double omega) {
  initialize();
  const auto bs = to_basis(basis, pure);
  const auto Md = kint::IntegralPlan::coulomb_2c(bs, omega);
  const int n = bs.nbf();
  Kokkos::deep_copy(HostMatrix(M, n, n), Md);
}
void OneElectron::coulomb_2c_nabla(const std::vector<Shell> &basis, bool pure, double *out,
                                   double omega) {
  initialize();
  md_coulomb_2c_nabla(basis, pure, out, omega);
}
void OneElectron::coulomb_2c_hessian(const std::vector<Shell> &basis, bool pure, const double *M,
                                     const std::vector<int> &shell_atom, int natom, double *H,
                                     double omega) {
  initialize();
  md_coulomb_2c_hessian(basis, pure, M, shell_atom, natom, H, omega);
}
void OneElectron::point_charge_potential_derivatives(
    const double *D, const std::vector<std::array<double, 3>> &points,
    const std::vector<int> &shell_atom, const std::vector<int> &owner, int natom, double *G) const {
  const int n = nbf(), npts = int(points.size());
  const auto Gd = m_impl->plan.point_charge_potential_derivatives(in_matrix(D, n, n), points,
                                                                  shell_atom, owner, natom);
  Kokkos::deep_copy(HostMatrix(G, 3 * natom, npts), Gd);
}
void OneElectron::point_charge_derivative_matrices(
    const std::vector<std::array<double, 4>> &charges, const std::vector<int> &shell_atom,
    const std::vector<int> &owner, int natom, double *out) const {
  download_tensor3(
      m_impl->plan.point_charge_derivative_matrices(to_charges(charges), shell_atom, owner, natom),
      out);
}

} // namespace kint::host

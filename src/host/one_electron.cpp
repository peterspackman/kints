#include "host/common.h"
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

} // namespace kint::host

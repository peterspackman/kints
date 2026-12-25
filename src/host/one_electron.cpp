#include "host/common.h"
#include "host/md_integrals.h"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <exception>
#include <kint/integrals.h>
#include <mutex>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdexcept>

// kint::host::initialize, host parallel_for, and the one-electron integrals.
namespace kint::host {

using namespace detail;

namespace {
thread_local int tl_parallel_depth = 0;
std::once_flag g_init_flag;
} // namespace

bool fp64_weak() { return kint::device_fp64_weak; }

bool is_initialized() { return Kokkos::is_initialized(); }

void initialize(int nthreads) {
  if (tl_parallel_depth > 0
#ifdef _OPENMP
      || omp_in_parallel()
#endif
  ) {
    throw std::runtime_error("kint::host::initialize called inside a parallel region");
  }
  if (Kokkos::is_initialized() || Kokkos::is_finalized())
    return;
  std::call_once(g_init_flag, [nthreads]() {
    if (!Kokkos::is_initialized() && !Kokkos::is_finalized()) {
      Kokkos::InitializationSettings settings;
      if (nthreads > 0) {
        settings.set_num_threads(nthreads);
#ifdef _OPENMP
        omp_set_num_threads(nthreads);
#endif
      }
      Kokkos::initialize(settings);
#ifdef _OPENMP
      const int actual = std::max(1, Kokkos::DefaultHostExecutionSpace().concurrency());
      omp_set_num_threads(actual);
#endif
      std::atexit([] {
        if (Kokkos::is_initialized() && !Kokkos::is_finalized())
          Kokkos::finalize();
      });
    }
  });
}

int concurrency() {
  if (!Kokkos::is_initialized())
    initialize();
  return std::max(1, Kokkos::DefaultHostExecutionSpace().concurrency());
}

int thread_id() {
#ifdef KOKKOS_ENABLE_OPENMP
  if constexpr (std::is_same_v<Kokkos::DefaultHostExecutionSpace, Kokkos::OpenMP>) {
    return omp_get_thread_num();
  }
#endif
  return 0;
}

bool in_parallel() {
  if (tl_parallel_depth > 0)
    return true;
#ifdef _OPENMP
  return omp_in_parallel() != 0;
#else
  return false;
#endif
}

void parallel_for(size_t n, void (*fn)(size_t, void *), void *ctx, int max_threads) {
  if (n == 0)
    return;
  if (in_parallel()) {
    ++tl_parallel_depth;
    struct DepthGuard {
      ~DepthGuard() { --tl_parallel_depth; }
    } guard;
    for (size_t i = 0; i < n; ++i)
      fn(i, ctx);
    return;
  }
  initialize();
  const int conc = std::max(1, Kokkos::DefaultHostExecutionSpace().concurrency());
  const int eff_threads = (max_threads > 0) ? std::min(conc, max_threads) : conc;
  if (n == 1 || eff_threads <= 1) {
    ++tl_parallel_depth;
    struct DepthGuard {
      ~DepthGuard() { --tl_parallel_depth; }
    } guard;
    for (size_t i = 0; i < n; ++i)
      fn(i, ctx);
    return;
  }

  std::exception_ptr first_exc;
  std::mutex exc_mtx;
  std::atomic<bool> failed{false};

  auto run_item = [&](const size_t i) {
    if (failed.load(std::memory_order_relaxed))
      return;
    ++tl_parallel_depth;
    struct DepthGuard {
      ~DepthGuard() { --tl_parallel_depth; }
    } guard;
    try {
      fn(i, ctx);
    } catch (...) {
      std::lock_guard<std::mutex> lock(exc_mtx);
      if (!first_exc) {
        first_exc = std::current_exception();
        failed.store(true, std::memory_order_relaxed);
      }
    }
  };

#ifdef _OPENMP
  if (eff_threads < conc) {
#pragma omp parallel for schedule(dynamic) num_threads(eff_threads)
    for (size_t i = 0; i < n; ++i)
      run_item(i);
  } else
#endif
  {
    using HostDynPolicy =
        Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace, Kokkos::Schedule<Kokkos::Dynamic>>;
    Kokkos::parallel_for("kint::host::parallel_for", HostDynPolicy(0, n), run_item);
    Kokkos::fence();
  }
  if (first_exc)
    std::rethrow_exception(first_exc);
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

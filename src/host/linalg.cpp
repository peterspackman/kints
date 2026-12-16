#include "host/common.h"
#include <kint/linalg.h>
#include <stdexcept>

// kint::host::Eigensolver and Products, on the backend.
namespace kint::host {

using namespace detail;

struct Eigensolver::Impl {
  int nbf{0}, nmo{0};
  kint::Matrix X, F, FX, Fp;
  Kokkos::View<double *, MemSpace> w;
};

Eigensolver::Eigensolver() : m_impl(std::make_unique<Impl>()) { initialize(); }

Eigensolver::~Eigensolver() = default;

int Eigensolver::nbf() const { return m_impl->nbf; }
int Eigensolver::nmo() const { return m_impl->nmo; }

void Eigensolver::set_transform(const double *X, int nbf, int nmo) {
  auto &m = *m_impl;
  const auto alloc = [](const std::string &name) {
    return Kokkos::view_alloc(Kokkos::WithoutInitializing, name);
  };
  if (m.nbf != nbf || m.nmo != nmo) {
    m.X = kint::Matrix(alloc("kint::eig::X"), nbf, nmo);
    m.F = kint::Matrix(alloc("kint::eig::F"), nbf, nbf);
    m.FX = kint::Matrix(alloc("kint::eig::FX"), nbf, nmo);
    m.Fp = kint::Matrix(alloc("kint::eig::Fp"), nmo, nmo);
    m.w = Kokkos::View<double *, MemSpace>(alloc("kint::eig::w"), nmo);
    m.nbf = nbf;
    m.nmo = nmo;
  }
  Kokkos::deep_copy(m.X, ConstHostMatrix(X, nbf, nmo));
}

void Eigensolver::solve(const double *F, double *C, double *e) {
  auto &m = *m_impl;
  if (m.nbf == 0)
    throw std::logic_error("kint::host::Eigensolver::solve: no transform set");
  using linalg::Op;
  constexpr auto prec = linalg::Precision::FP64Emulated;
  const int n = m.nbf, k = m.nmo;
  Kokkos::deep_copy(m.F, ConstHostMatrix(F, n, n));
  linalg::gemm(Op::N, Op::N, n, k, n, 1.0, m.F.data(), n, m.X.data(), n, 0.0, m.FX.data(), n, prec);
  linalg::gemm(Op::T, Op::N, k, k, n, 1.0, m.X.data(), n, m.FX.data(), n, 0.0, m.Fp.data(), k,
               prec);
  if (const int info = linalg::syevd(k, m.Fp.data(), k, m.w.data()); info != 0)
    throw std::runtime_error("kint::host::Eigensolver::solve: syevd info " + std::to_string(info));
  linalg::gemm(Op::N, Op::N, n, k, k, 1.0, m.X.data(), n, m.Fp.data(), k, 0.0, m.FX.data(), n,
               prec);
  Kokkos::deep_copy(HostMatrix(C, n, k), m.FX);
  Kokkos::deep_copy(
      Kokkos::View<double *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(e, k),
      m.w);
}

struct Products::Impl {
  kint::Matrix A, B, C, T;
};

Products::Products() : m_impl(std::make_unique<Impl>()) { initialize(); }

Products::~Products() = default;

void Products::triple(const double *A, const double *B, const double *C, int n, double *out) {
  auto &m = *m_impl;
  using linalg::Op;
  constexpr auto prec = linalg::Precision::FP64Emulated;
  if (m.A.extent(0) != size_t(n)) {
    m.A = kint::Matrix("kint::host::Products::A", n, n);
    m.B = kint::Matrix("kint::host::Products::B", n, n);
    m.C = kint::Matrix("kint::host::Products::C", n, n);
    m.T = kint::Matrix("kint::host::Products::T", n, n);
  }
  Kokkos::deep_copy(m.A, ConstHostMatrix(A, n, n));
  Kokkos::deep_copy(m.B, ConstHostMatrix(B, n, n));
  Kokkos::deep_copy(m.C, ConstHostMatrix(C, n, n));
  linalg::gemm(Op::N, Op::N, n, n, n, 1.0, m.B.data(), n, m.C.data(), n, 0.0, m.T.data(), n, prec);
  linalg::gemm(Op::N, Op::N, n, n, n, 1.0, m.A.data(), n, m.T.data(), n, 0.0, m.B.data(), n, prec);
  Kokkos::deep_copy(HostMatrix(out, n, n), m.B);
}

void Products::spd_solve(const double *A, int n, const double *B, int m, double *X) {
  kint::Matrix L("kint::host::Products::spd", n, n), R("kint::host::Products::rhs", n, m);
  Kokkos::deep_copy(L, ConstHostMatrix(A, n, n));
  Kokkos::deep_copy(R, ConstHostMatrix(B, n, m));
  if (linalg::potrf_lower(n, L.data(), n) != 0)
    throw std::runtime_error("kint::host::Products::spd_solve: matrix not positive definite");
  linalg::trsm_lower(linalg::Side::Left, linalg::Op::N, n, m, 1.0, L.data(), n, R.data(), n);
  linalg::trsm_lower(linalg::Side::Left, linalg::Op::T, n, m, 1.0, L.data(), n, R.data(), n);
  Kokkos::deep_copy(HostMatrix(X, n, m), R);
}

void Products::eigh(const double *A, int n, double *w, double *V) {
  kint::Matrix M("kint::host::Products::eigh", n, n);
  Kokkos::View<double *, MemSpace> wd("kint::host::Products::w", n);
  Kokkos::deep_copy(M, ConstHostMatrix(A, n, n));
  if (const int info = linalg::syevd(n, M.data(), n, wd.data()); info != 0)
    throw std::runtime_error("kint::host::Products::eigh: syevd info " + std::to_string(info));
  Kokkos::deep_copy(HostMatrix(V, n, n), M);
  Kokkos::deep_copy(
      Kokkos::View<double *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(w, n), wd);
}

} // namespace kint::host

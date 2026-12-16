#pragma once
// Shared by the host facade's sources (kint/host.h).
#include <Kokkos_Core.hpp>
#include <kint/basis.h>
#include <kint/host.h>
#include <type_traits>
#include <vector>

namespace kint::host::detail {

inline kint::Basis to_basis(const std::vector<Shell> &shells, bool pure) {
  std::vector<kint::Shell> out;
  out.reserve(shells.size());
  for (const auto &s : shells)
    out.push_back({s.l, s.center, s.exponents, s.coefficients});
  return kint::Basis(std::move(out), pure);
}

using HostMatrix = Kokkos::View<double **, Kokkos::LayoutLeft, Kokkos::HostSpace,
                                Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
using ConstHostMatrix = Kokkos::View<const double **, Kokkos::LayoutLeft, Kokkos::HostSpace,
                                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

// A host n x m array (column-major) as a Matrix: the array itself on host
// backends, a device copy otherwise.
inline kint::Matrix in_matrix(const double *p, int n, int m) {
  if constexpr (std::is_same_v<MemSpace, Kokkos::HostSpace>) {
    return kint::Matrix(const_cast<double *>(p), n, m);
  } else {
    kint::Matrix d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::in"), n, m);
    Kokkos::deep_copy(d, ConstHostMatrix(p, n, m));
    return d;
  }
}
inline kint::Tensor3 in_tensor(const double *p, int n0, int n1, int n2) {
  if constexpr (std::is_same_v<MemSpace, Kokkos::HostSpace>) {
    return kint::Tensor3(const_cast<double *>(p), n0, n1, n2);
  } else {
    kint::Tensor3 d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::host::in"), n0, n1, n2);
    Kokkos::deep_copy(d, Kokkos::View<const double ***, Kokkos::LayoutLeft, Kokkos::HostSpace,
                                      Kokkos::MemoryTraits<Kokkos::Unmanaged>>(p, n0, n1, n2));
    return d;
  }
}

} // namespace kint::host::detail

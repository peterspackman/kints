#pragma once
#include "core/env.h"
#include "integrals/integral_plan.h"
#include "integrals/kernels_1e.h"
#include <cstdlib>
#if !KINT_DEVICE
#include "integrals/kernels_coulomb_simd.h"
#endif

namespace kint::detail {

template <int LA, int LB, int OP>
void launch_one_electron(const Basis &ao, PairList pairs,
                         Kokkos::View<const double *[4], MemSpace> charges, const BoysTable &boys,
                         Matrix out, const ExecSpace &space) {
  auto run = [&](auto A) {
    OneElectronKernel<LA, LB, OneE(OP), decltype(A)::value> k{
        ao.device(),
        pairs,
        charges,
        boys.data.data(),
        OneE(OP) == OneE::Nuclear ? RysTable::instance().data.data() : nullptr,
        out,
        ao.pure()};
    Kokkos::parallel_for("kint::one_electron", Range<>(space, 0, pairs.extent(0)), k);
  };
#if !KINT_DEVICE
  if constexpr (OneE(OP) == OneE::Nuclear) {
    if (host_simd()) {
      NuclearSimdKernel<LA, LB> k{ao.device(), pairs, charges, boys.data.data(), out, ao.pure()};
      Kokkos::parallel_for("kint::nuclear_simd",
                           Range<Kokkos::Schedule<Kokkos::Dynamic>>(0, pairs.extent(0)), k);
      return;
    }
  }
#endif
  if constexpr (OneE(OP) == OneE::Nuclear)
    dispatch_potential<LA, LB>(potential_algo_runtime(LA, LB), run);
  else
    run(std::integral_constant<PotAlgo, PotAlgo::MD>{});
}

template <int LA, int LB>
void launch_multipole(const Basis &ao, PairList pairs, const double origin[3], int ncomp,
                      Tensor3 out, const ExecSpace &space) {
#if !KINT_DEVICE
  (void)space;
  {
    int order = 0;
    while ((order + 1) * (order + 2) * (order + 3) / 6 < ncomp)
      ++order;
    MultipolePairKernel<LA, LB> k{ao.device(), pairs,    out, {origin[0], origin[1], origin[2]},
                                  order,       ao.pure()};
    Kokkos::parallel_for("kint::multipole_pair",
                         Range<Kokkos::Schedule<Kokkos::Dynamic>>(0, pairs.extent(0)), k);
    return;
  }
#endif
  MultipoleKernel<LA, LB> k{ao.device(), pairs,    out, {origin[0], origin[1], origin[2]},
                            ncomp,       ao.pure()};
  Kokkos::parallel_for("kint::multipole",
                       Range<Kokkos::IndexType<int64_t>>(space, 0, int64_t(pairs.extent(0)) * ncomp),
                       k);
}

} // namespace kint::detail

#define KINT_INSTANTIATE_MULTIPOLE(LA, LB)                                                         \
  template void launch_multipole<LA, LB>(const Basis &, PairList, const double[3], int, Tensor3,   \
                                         const ExecSpace &);

#define KINT_INSTANTIATE_ONE_ELECTRON(LA, LB, OP)                                                  \
  template void launch_one_electron<LA, LB, OP>(const Basis &, PairList,                           \
                                                Kokkos::View<const double *[4], MemSpace>,         \
                                                const BoysTable &, Matrix, const ExecSpace &);

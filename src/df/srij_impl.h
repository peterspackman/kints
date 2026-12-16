#pragma once
// The split-RI-J launchers, included only by the generated per-class TUs.
#include "df/kernels_srij.h"

namespace kint::detail {

template <int LAB, int LC>
void launch_srij_forward(const PrimPairs &pp, const double *X, const SrijGroup &grp, int rows,
                         const AuxPrims &aux, int nk, const BoysTable &boys, double *Ypart,
                         int64_t ybase, bool aux_pure) {
  if (grp.npp == 0 || nk == 0)
    return;
  const int64_t chunk = (grp.npp + rows - 1) / rows;
  const int64_t nchunk = (grp.npp + chunk - 1) / chunk;
  SrijForwardKernel<LAB, LC> k{pp,  X,  grp.pp_base,      grp.x_base, grp.npp, chunk,
                               aux, nk, boys.data.data(), Ypart,      ybase,   aux_pure};
  Kokkos::parallel_for("kint::srij::forward", Range<Kokkos::IndexType<int64_t>>(0, nchunk * nk), k);
}

template <int LAB, int LC>
void launch_srij_backward(const PrimPairs &pp, double *U, const SrijGroup &grp, const AuxPrims &aux,
                          int nk, int rows, const BoysTable &boys, const double *T, double *Upart,
                          bool aux_pure) {
  if (grp.npp == 0 || nk == 0)
    return;
  const int kchunk = (nk + rows - 1) / rows;
  rows = (nk + kchunk - 1) / kchunk;
  SrijBackwardKernel<LAB, LC> k{pp,     U,    grp.pp_base,      grp.x_base, grp.npp, aux,     nk,
                                kchunk, rows, boys.data.data(), T,          Upart,   aux_pure};
  Kokkos::parallel_for("kint::srij::backward", Range<Kokkos::IndexType<int64_t>>(0, grp.npp * rows),
                       k);
  if (rows > 1) {
    constexpr int NH = nherm(LAB);
    const int64_t n = grp.npp * NH, xb = grp.x_base;
    Kokkos::parallel_for(
        "kint::srij::backward_sum", Range<Kokkos::IndexType<int64_t>>(0, n),
        KOKKOS_LAMBDA(int64_t i) {
          double s = 0.0;
          for (int r = 0; r < rows; ++r)
            s += Upart[int64_t(r) * n + i];
          U[xb + i] += s;
        });
  }
}

template <int LA, int LB>
void launch_srij_density(const Basis &ao, PairList pairs,
                         Kokkos::View<const int64_t *, MemSpace> offsets,
                         Kokkos::View<const int64_t *, MemSpace> pp_first, const PrimPairs &pp,
                         const SrijGroup &grp, Kokkos::View<const double *, MemSpace> in,
                         double *X) {
  SrijDensityKernel<LA, LB> k{ao.device(), pairs, offsets,     pp_first,   pp,
                              in,          X,     grp.pp_base, grp.x_base, ao.pure()};
  Kokkos::parallel_for("kint::srij::density", Range<>(0, pairs.extent(0)), k);
}

template <int LA, int LB>
void launch_srij_assemble(const Basis &ao, PairList pairs,
                          Kokkos::View<const int64_t *, MemSpace> offsets,
                          Kokkos::View<const int64_t *, MemSpace> pp_first, const PrimPairs &pp,
                          const SrijGroup &grp, const double *X,
                          Kokkos::View<double *, MemSpace> Jp) {
  SrijAssembleKernel<LA, LB> k{ao.device(), pairs,       offsets,    pp_first, pp,
                               X,           grp.pp_base, grp.x_base, Jp,       ao.pure()};
  Kokkos::parallel_for("kint::srij::assemble", Range<>(0, pairs.extent(0)), k);
}

template <int LC>
void launch_srij_gather(const AuxPrims &aux, int nshell, const double *Ypart, int64_t ybase,
                        int nrows, int nk, Kokkos::View<double *, MemSpace> g, bool aux_pure) {
  Kokkos::parallel_for("kint::srij::gather", Range<>(0, nshell),
                       SrijGatherKernel<LC>{aux, Ypart, ybase, nrows, nk, g, aux_pure});
}

template <int LC>
void launch_srij_scatter(const AuxPrims &aux, int nk, Kokkos::View<const double *, MemSpace> d,
                         double *T, bool aux_pure) {
  Kokkos::parallel_for("kint::srij::scatter", Range<>(0, nk),
                       SrijScatterKernel<LC>{aux, d, T, aux_pure});
}

} // namespace kint::detail

#define KINT_INSTANTIATE_SRIJ_AUX(LC)                                                              \
  template void launch_srij_gather<LC>(const AuxPrims &, int, const double *, int64_t, int, int,   \
                                       Kokkos::View<double *, MemSpace>, bool);                    \
  template void launch_srij_scatter<LC>(const AuxPrims &, int,                                     \
                                        Kokkos::View<const double *, MemSpace>, double *, bool);
#define KINT_INSTANTIATE_SRIJ_CORE(LAB, LC)                                                        \
  template void launch_srij_forward<LAB, LC>(const PrimPairs &, const double *, const SrijGroup &, \
                                             int, const AuxPrims &, int, const BoysTable &,        \
                                             double *, int64_t, bool);                             \
  template void launch_srij_backward<LAB, LC>(const PrimPairs &, double *, const SrijGroup &,      \
                                              const AuxPrims &, int, int, const BoysTable &,       \
                                              const double *, double *, bool);
#define KINT_INSTANTIATE_SRIJ_PAIRS(LA, LB)                                                        \
  template void launch_srij_density<LA, LB>(                                                       \
      const Basis &, PairList, Kokkos::View<const int64_t *, MemSpace>,                            \
      Kokkos::View<const int64_t *, MemSpace>, const PrimPairs &, const SrijGroup &,               \
      Kokkos::View<const double *, MemSpace>, double *);                                           \
  template void launch_srij_assemble<LA, LB>(                                                      \
      const Basis &, PairList, Kokkos::View<const int64_t *, MemSpace>,                            \
      Kokkos::View<const int64_t *, MemSpace>, const PrimPairs &, const SrijGroup &,               \
      const double *, Kokkos::View<double *, MemSpace>);

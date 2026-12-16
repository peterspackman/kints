#pragma once
// Split-RI-J: the Coulomb contractions of density fitting,
//   g_P = sum_ab (P|ab) D_ab   and   J_ab = sum_P (ab|P) d_P,
// evaluated directly in Hermite space; nothing of size npf x naux is stored.
#include "integrals/integral_plan.h"
#include <kint/core/boys.h>
#include <kint/core/indexing.h>
#include <memory>

namespace kint::detail {

// Primitive pairs of the screened shell pairs, grouped by la + lb:
// pp(i) = (p, Px, Py, Pz, K_ab) with K_ab = c_a c_b exp(-ab/p |A-B|^2).
using PrimPairs = Kokkos::View<double *[5], MemSpace>;
// Aux primitives of one l: (gamma, Cx, Cy, Cz, coefficient), the first aux
// function of their shell, and the offset of their Hermite vector.
struct AuxPrims {
  Kokkos::View<double *[5], MemSpace> prim;
  Kokkos::View<int *, MemSpace> first_bf;
  Kokkos::View<int64_t *, MemSpace> herm;
  // shells of this l: their first primitive in `prim`, and count
  Kokkos::View<int *, MemSpace> shell_first, shell_nprim;
};

// Launchers, explicitly instantiated in generated TUs (bodies in srij_impl.h).
struct SrijGroup {
  int64_t pp_base{0}, npp{0}, x_base{0};
};
template <int LAB, int LC>
void launch_srij_forward(const PrimPairs &pp, const double *X, const SrijGroup &grp, int rows,
                         const AuxPrims &aux, int nk, const BoysTable &boys, double *Ypart,
                         int64_t ybase, bool aux_pure);
template <int LAB, int LC>
void launch_srij_backward(const PrimPairs &pp, double *U, const SrijGroup &grp, const AuxPrims &aux,
                          int nk, int rows, const BoysTable &boys, const double *T, double *Upart,
                          bool aux_pure);
template <int LA, int LB>
void launch_srij_density(const Basis &ao, PairList pairs,
                         Kokkos::View<const int64_t *, MemSpace> offsets,
                         Kokkos::View<const int64_t *, MemSpace> pp_first, const PrimPairs &pp,
                         const SrijGroup &grp, Kokkos::View<const double *, MemSpace> in,
                         double *X);
template <int LA, int LB>
void launch_srij_assemble(const Basis &ao, PairList pairs,
                          Kokkos::View<const int64_t *, MemSpace> offsets,
                          Kokkos::View<const int64_t *, MemSpace> pp_first, const PrimPairs &pp,
                          const SrijGroup &grp, const double *X,
                          Kokkos::View<double *, MemSpace> Jp);
// g from Ypart over the aux shells of l = LC; T from d over its primitives.
template <int LC>
void launch_srij_gather(const AuxPrims &aux, int nshell, const double *Ypart, int64_t ybase,
                        int nrows, int nk, Kokkos::View<double *, MemSpace> g, bool aux_pure);
template <int LC>
void launch_srij_scatter(const AuxPrims &aux, int nk, Kokkos::View<const double *, MemSpace> d,
                         double *T, bool aux_pure);

class SplitRIJ {
public:
  // cp: the screened shell pairs (with packed offsets) of the AO basis.
  SplitRIJ(const Basis &ao, const Basis &aux, const ClassPairs &cp);
  ~SplitRIJ();
  // Dp: the packed pair density (off-diagonal pairs doubled), g: naux.
  void forward(Kokkos::View<const double *, MemSpace> Dp, Kokkos::View<double *, MemSpace> g);
  // d: naux fitted coefficients, Jp: packed pair J.
  void backward(Kokkos::View<const double *, MemSpace> d, Kokkos::View<double *, MemSpace> Jp);
  size_t bytes() const;
  int64_t nprim_pairs() const;

  struct Impl;

private:
  std::unique_ptr<Impl> m_impl;
};

} // namespace kint::detail

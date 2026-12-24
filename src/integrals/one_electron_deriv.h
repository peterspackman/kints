#pragma once
// Launch arguments and per-class declarations for 1e derivative matrices
// (overlap/kinetic/nuclear nabla, multipole nabla), 1e skeleton Hessians, and
// batched point-charge potential / derivative kernels.
#include "integrals/integral_plan.h"

namespace kint::detail {

struct OneElectronNablaLaunch {
  Basis::Device bs;
  Kokkos::View<const double *[4], MemSpace> charges; // q, x, y, z (for Nuclear)
  const double *rys_table;
  Tensor3 out; // [nbf, nbf, 3]
  int op;      // 0: Overlap, 1: Kinetic, 2: Nuclear
  bool pure;
};

struct MultipoleNablaLaunch {
  Basis::Device bs;
  Tensor3 out; // [nbf, nbf, ncomp * 3]
  double origin[3];
  int order; // 1 (dipole, 3*3=9) or 2 (quadrupole, 6*3=18)
  bool pure;
};

struct OneElectronHessLaunch {
  Basis::Device bs;
  Kokkos::View<const int *, MemSpace> shell_atom;
  Kokkos::View<const double *[4], MemSpace> charges; // q, x, y, z (nuclear: +Z_C)
  Kokkos::View<const int *, MemSpace> charge_atom;   // -1 for fixed point charges
  const double *rys_table;
  const double *P; // symmetric [n, n]
  const double *Q; // symmetric [n, n] (may be null if !include_st)
  Matrix H;        // [3*natom, 3*natom]
  int n;
  bool pure;
  bool include_st;
};

struct PointChargePotLaunch {
  Basis::Device bs;
  Kokkos::View<const double *[3], MemSpace> points;
  const double *rys_table;
  Kokkos::View<const double *, MemSpace> D_all; // [nd * n * n] stacked column-major
  Matrix V;                                     // [npts, nd]
  int n, nd;
  bool pure;
};

struct PointChargeMatsLaunch {
  Basis::Device bs;
  Kokkos::View<const double *[3], MemSpace> points;
  const double *rys_table;
  Matrix Q;    // [npts, nv]
  Tensor3 out; // [nbf, nbf, nv]
  int nv;
  bool pure;
};

struct PointChargePotDerivLaunch {
  Basis::Device bs;
  Kokkos::View<const int *, MemSpace> shell_atom;
  Kokkos::View<const double *[3], MemSpace> points;
  Kokkos::View<const int *, MemSpace> owner; // [npts], -1 if fixed
  const double *rys_table;
  const double *D; // symmetric [n, n]
  Matrix G;        // [3*natom, npts]
  int n;
  bool pure;
};

struct PointChargeDerivMatsLaunch {
  Basis::Device bs;
  Kokkos::View<const int *, MemSpace> shell_atom;
  Kokkos::View<const double *[4], MemSpace> charges; // w, x, y, z (+w/|r-s|)
  Kokkos::View<const int *, MemSpace> owner;         // [nq], -1 if fixed
  const double *rys_table;
  Tensor3 out; // [nbf, nbf, 3*natom]
  bool pure;
};

template <int LA, int LB>
void launch_one_electron_nabla(const OneElectronNablaLaunch &g, PairList pairs,
                               const ExecSpace &space = ExecSpace());

template <int LA, int LB>
void launch_multipole_nabla(const MultipoleNablaLaunch &g, PairList pairs,
                            const ExecSpace &space = ExecSpace());

template <int LA, int LB>
void launch_one_electron_hess(const OneElectronHessLaunch &g, PairList pairs);

template <int LA, int LB>
void launch_point_charge_pot(const PointChargePotLaunch &g, PairList pairs);

template <int LA, int LB>
void launch_point_charge_mats(const PointChargeMatsLaunch &g, PairList pairs);

template <int LA, int LB>
void launch_point_charge_pot_deriv(const PointChargePotDerivLaunch &g, PairList pairs);

template <int LA, int LB>
void launch_point_charge_deriv_mats(const PointChargeDerivMatsLaunch &g, PairList pairs);

} // namespace kint::detail

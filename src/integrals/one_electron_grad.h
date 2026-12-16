#pragma once
// The one-electron gradient's per-class launch (kernels_1e_grad.h, method
// there; instantiated in generated TUs).
#include "core/grad_reduce.h"
#include "integrals/integral_plan.h"

namespace kint::detail {

// Gradient of E = sum_ab P_ab (T_ab + V_ab) - sum_ab W_ab S_ab (sums over all
// functions, P and W symmetric) with respect to every shell centre and every
// point charge, V = -sum_C q_C 1/|r - C|.
//
// One shell pair (sa, sb) of class (LA, LB) per call. With
// d/dA_x phi_a = 2 alpha phi_{a+1x} - a_x phi_{a-1x}, the 1D factors of the
// shifted functions give every derivative: overlap and kinetic from Hermite
// coefficients raised by one on the bra (two more on the ket for the kinetic
// operator), their B derivative by translational invariance; the potential
// from Rys 1D integrals raised by one on both sides, each charge's own
// derivative by invariance.
struct OneElectronGradLaunch {
  Basis::Device bs;
  Kokkos::View<const double *[4], MemSpace> charges; // q, x, y, z
  const double *rys_table;
  const double *W, *P; // [n][n] column-major
  int n;
  bool pure;
  double *grad; // per thread [nshell + ncharge][3]
  int ncol;     // nshell + ncharge
  int nshell;
};

// Device teams: pairs per team.
inline constexpr int one_electron_grad_team = 32;

// One class's pairs; device builds: rows of part from pair_row0 (per pair,
// side and chunk of the charges) and block_row0 (per block of pairs and
// charge), the charges in nchunk chunks.
struct OneElectronGradClass {
  PairList pairs;
  GradRows part;
  int pair_row0{0}, block_row0{0}, nchunk{1};
};

// Host builds: into g.grad's per-thread slabs; device builds: into c.part.
template <int LA, int LB>
void launch_one_electron_grad(const OneElectronGradLaunch &g, const OneElectronGradClass &c);

} // namespace kint::detail

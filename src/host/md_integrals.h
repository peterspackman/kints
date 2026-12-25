#pragma once
// Host-side runtime-L McMurchie-Davidson integral engine for 2c/3c derivatives
// and Hessians, plus packed/direct 4c ERIs (used by DF Hessians, MP2, CCSD,
// THC, and mixed-basis initial guesses without nvcc template bloat).
#include <kint/host.h>
#include <vector>

namespace kint::host::detail {

void md_coulomb_2c_nabla(const std::vector<Shell> &aux, bool pure, double *out, double omega);

void md_coulomb_2c_hessian(const std::vector<Shell> &aux, bool pure, const double *M,
                           const std::vector<int> &shell_atom, int natom, double *H, double omega);

void md_coulomb_3c_rij_deriv(const std::vector<Shell> &ao, bool ao_pure,
                             const std::vector<Shell> &aux, bool aux_pure, const double *D,
                             const double *d, const std::vector<int> &ao_atom,
                             const std::vector<int> &aux_atom, int natom, double *G_out,
                             double *F_out, double omega);

void md_coulomb_3c_rik_half_deriv(const std::vector<Shell> &ao, bool ao_pure,
                                  const std::vector<Shell> &aux, bool aux_pure, const double *C,
                                  int nocc, int atom_A, const std::vector<int> &ao_atom,
                                  const std::vector<int> &aux_atom, double *B_out, double omega);

void md_coulomb_3c_hessian(const std::vector<Shell> &ao, bool ao_pure,
                           const std::vector<Shell> &aux, bool aux_pure, const double *G,
                           const double *D_sep, const double *d_sep,
                           const std::vector<int> &ao_atom, const std::vector<int> &aux_atom,
                           int natom, double *H, double omega);

void md_schwarz(const std::vector<Shell> &ao, bool pure, double *S, double omega);

void md_four_center_packed(const std::vector<Shell> &ao, bool pure, double *A, double threshold,
                           double omega);

void md_four_center_tensor(const std::vector<Shell> &ao, bool pure, double *T, double threshold,
                           double omega);

void md_ao_direct_half_transform(const std::vector<Shell> &ao, bool pure, const double *C, int nblk,
                                 double *H, double threshold, double omega);

void md_mixed_basis_jk(const std::vector<Shell> &ao, bool ao_pure, const std::vector<Shell> &D_bs,
                       bool D_pure, const double *D, bool with_coulomb, double *G, double threshold,
                       double omega);

void md_general_k(const std::vector<Shell> &ao, bool pure, const double *D, double *K,
                  double threshold, double omega);

void md_jk_grad_matrices(const std::vector<Shell> &ao, bool pure, const double *D_j,
                         const std::vector<const double *> &D_k, double *J_out,
                         const std::vector<double *> &K_out, double threshold, double omega);

void md_jk_derivative_fock(const std::vector<Shell> &ao, bool pure, const double *Pt,
                           const double *Pa, const double *Pb, double jf, double kf,
                           const std::vector<int> &shell_atom, int natom, double *F_a, double *F_b,
                           double threshold, double omega);

void md_jk_hessian(const std::vector<Shell> &ao, bool pure, const double *Pt, const double *Pa,
                   const double *Pb, double jf, double kf, const std::vector<int> &shell_atom,
                   int natom, double *H, double threshold, double omega);

} // namespace kint::host::detail

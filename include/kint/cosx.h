#pragma once
// Seminumerical (chain-of-spheres) exchange. Electron 1 is integrated on a
// molecular grid, electron 2 analytically:
//   X = sqrt(w) phi,  F = X D_q,  G_gv = sum_l A_vl(g) F_gl,  K = sym(X^T G)
// with A_vl(g) the potential of the pair (v l) at grid point g and
// D_q = S_num^-1 S D (overlap fitting, Izsak & Neese 2011).
#include <kint/basis.h>
#include <kint/grid.h>
#include <memory>
#include <vector>

namespace kint {

struct COSXOptions {
  // The screen's error in K: the (shell pair, grid batch) items skipped have
  // rigorous bounds on their contributions to K summing to at most
  // `tolerance` in the Frobenius norm, per build (so |dE| <= |D|_F tolerance
  // for tr(D K)); 0 skips nothing. A build spends the tolerance on the items
  // of smallest bound, so it holds whatever the grid and its batching. The
  // bounds are worst cases: the error measured is typically 1e-4 to 1e-3 of
  // them.
  double tolerance{1e-6};
  bool overlap_fit{true};
  // Arithmetic of the potential integrals and of G = V F. The GEMMs
  // F = X D and K = X^T G are fp64 either way: in fp32 they would carry
  // ~5e-8 relative into K, 1e-5 Eh for a 70-atom exchange energy.
  enum class Precision { FP32, FP64 } precision{Precision::FP32};
  // With FP32: the GEMMs F = X D and K = X^T G in fp32 too (each chunk's K
  // summed in fp64), ~1e-7 relative in K: for iterative solvers that
  // converge to well above that, such as a CPHF.
  bool fp32_products{false};
  // Device memory for the per-chunk X, F, G (points per chunk follow).
  size_t workspace_limit{size_t(1) << 30};
};

class COSXPlan {
public:
  COSXPlan(const Basis &ao, const MolecularGrid &grid, COSXOptions opts = {});
  ~COSXPlan();
  COSXPlan(COSXPlan &&) noexcept;
  COSXPlan &operator=(COSXPlan &&) noexcept;

  // K_mn = sum_lk D_lk (ml|nk) for a symmetric D (density or density change:
  // incremental = true, which screens alike; a caller summing n incremental
  // builds has their errors add up, to at most n tolerance). omega > 0: the
  // long-range operator erf(omega r12) / r12 in place of 1 / r12 (the
  // Coulomb screening bounds it).
  void K(const Matrix &D, Matrix &K, bool incremental = false, double omega = 0.0) const;
  // K of several symmetric densities (full builds), each integral applied
  // to all of them on device backends under FP32 with fp32_products (else
  // one K after another). The screen is the single build's, on the largest
  // F of the densities.
  void K(const std::vector<Matrix> &D, std::vector<Matrix> &K, double omega = 0.0) const;
  // The sweep itself for any D: K'_mn = sum_g X_gm G_gn with F = X D,
  // neither fitted nor symmetrised (K above is sym(K'[D_q])). Screened as K.
  void K_sweep(const Matrix &D, Matrix &K, double omega = 0.0) const;

  // Gradient of sum_s tr(D_s K[D_s]) for symmetric densities D_s, with the
  // grid's points moving with their atoms (partition weights included) and
  // the overlap fit's S_num^-1 S differentiated: per shell centre, then per
  // grid atom, [nshell + natom, 3].
  // A shell pair is skipped on a batch when its charge bound times the
  // largest |F| of each of its shells there is below threshold. omega > 0:
  // the long-range operator, as for K.
  Matrix gradient(const std::vector<Matrix> &D, double threshold = 1e-11, double omega = 0.0) const;

  // The grid terms of the second derivatives of the COSX exchange energy
  // E = sum_g w e(g), e = u.A v + phi^T B phi at each point (u = D phi,
  // v = D Q^T phi with Q = S_num^-1 S from the overlap fit, else 1; A the
  // potential integrals there), for D = C_o C_o^T, with the points moving
  // with their atoms, and the coefficients' derivatives that a CPHF needs:
  //   H [3 natom][3 natom]: sum_g of the second derivatives of w e;
  //   F [nbf][3 no 3 natom], per coordinate X the columns 3 no X onwards:
  //     [d(K' C_o)/dX | (K'^X D) C_o | (K'^X D)^T Q C_o] with the K' of the
  //     grid sum, at fixed Q in the last two, where the first takes the
  //     derivative Q^X C_o (QxCo [nbf][no 3 natom], empty without the fit);
  //   e: e(g) at each grid point.
  // B is the overlap fit's symmetric correction to the integrand (zero
  // without it). shell_atom: the atom of each shell, as the grid's atoms.
  // A shell pair is skipped on a batch when its charge bound times the
  // largest magnitude of the vectors it meets on each of its shells is
  // below threshold. fp32: the integrals and their derivatives in fp32
  // (their contractions in fp64). Device backends only.
  struct HessianTerms {
    Matrix H, F;
    Kokkos::View<double *, MemSpace> e;
  };
  HessianTerms hessian_terms(const Matrix &Co, const Matrix &B, const Matrix &QxCo,
                             const std::vector<int> &shell_atom, double threshold = 1e-11,
                             double omega = 0.0, bool fp32 = false) const;

  // d S_num / dX Y for each nuclear coordinate X = 3 A + d (nbf x nc
  // column blocks, X-major), S_num = sum_g w_g phi(r_g) phi(r_g)^T the
  // grid's overlap: the basis functions moving with their atoms, the points
  // with theirs and the partition weights differentiated. Device backends
  // only.
  Matrix overlap_derivatives(const Matrix &Y, const std::vector<int> &shell_atom) const;

  int nshell_pairs() const;
  int chunk_points() const;
  struct Timings {
    double collocation{0}, fock_f{0}, screen{0}, esp{0}, contract{0}, total{0};
    double pairs_evaluated{0}; // fraction of (pair, batch) evaluated
  };
  // Stage timings of the last K call when profiling is on (KINT_PROFILE).
  const Timings &last_timings() const;

private:
  void k_build(const Matrix &D, Matrix &K, double omega, bool sweep) const;
  struct Impl;
  std::unique_ptr<Impl> m_impl;
};

} // namespace kint

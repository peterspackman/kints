#pragma once
// Density-fitted Coulomb and exchange.
//   (mn|ls) ~ sum_P B_mn,P B_ls,P,  B = (mn|Q) L^-T,  (P|Q) = L L^T
// J never stores the three-centre integrals (split-RI-J). K uses the fitted
// tensor B over the screened shell pairs when it fits in memory, else it
// recomputes the integrals each call, batched over occupied orbitals.
#include <kint/basis.h>
#include <kint/linalg.h>
#include <memory>

namespace kint {

struct DFOptions {
  // Shell pairs whose estimated sqrt((ab|ab)) * max_P sqrt((P|P)) falls
  // below this are dropped.
  double pair_threshold{1e-12};
  // Aux functions unpacked per K batch (0 = as many as the workspace allows).
  int k_batch{0};
  // The plan allocates one workspace up front, sized for K with this many
  // occupied orbitals (0 = nbf / 2) and capped by workspace_limit. Calls
  // allocate nothing; larger K calls run in more, smaller batches.
  int max_occupied{0};
  size_t workspace_limit{size_t(2) << 30};
  // The fit GEMM (B = A L^-T): Auto uses the vendor's fp64 emulation on
  // devices with weak fp64, native fp64 elsewhere.
  enum class FitMethod { Auto, FP64, VendorEmulated } fit_method{FitMethod::Auto};
  // K's GEMMs: native fp64, the vendor's emulation, or kint's Ozaki-II with
  // k_moduli moduli (16 ~ native fp64 accuracy). Auto picks Ozaki only on
  // devices with weak fp64 and for builds large enough to amortise it.
  enum class KMethod { Auto, FP64, VendorEmulated, Ozaki } k_method{KMethod::Auto};
  int k_moduli{16};
  // K from the stored B (npf x naux doubles), or direct: per batch of
  // occupied orbitals, W = (mn|P) C fitted along P and K += W W^T, holding
  // nbf x nocc_batch x naux doubles. Auto stores B when it and K's
  // workspace fit in tensor_limit bytes (0 = half the memory free at the
  // first K).
  enum class KStorage { Auto, Stored, Direct } k_storage{KStorage::Auto};
  size_t tensor_limit{0};
  // omega > 0: the plan fits the long-range operator erf(omega r12) / r12,
  // three-centre integrals and metric alike (K only).
  double omega{0.0};
  // Added to the metric's diagonal before factorising, relative to its
  // largest diagonal, in the basis ridge_scale[P] phi_P when that is given
  // (a caller's own normalisation of the aux functions). The long-range
  // metric is near-singular for JK-fitting bases and wants a ridge (1e-7) to
  // factorise smoothly in the geometry.
  double metric_ridge{0.0};
  std::vector<double> ridge_scale;
};

class DFPlan {
public:
  DFPlan(const Basis &ao, const Basis &aux, DFOptions opts = {});
  ~DFPlan();
  DFPlan(DFPlan &&) noexcept;
  DFPlan &operator=(DFPlan &&) noexcept;

  // J[D] for a symmetric density D (nbf x nbf).
  void J(const Matrix &D, Matrix &J) const;
  // K = sum_i (mi|in) for occupied coefficients C (nbf x nocc), i.e. K[C C^T].
  // With B stored, the first call computes and fits it (an npf naux^2
  // triangular solve); direct, every call fits nbf nocc naux^2.
  void K(const Matrix &C, Matrix &K) const;

  int64_t npair_functions() const;
  int nshell_pairs() const;
  size_t workspace_bytes() const;
  bool k_direct() const; // after the first K
  struct Timings {
    double integrals{0}, metric{0}, fit{0}; // fit: at the first K, else 0
  };
  const Timings &setup_timings() const;
  // Diagonal shift the aux metric needed to factorise (0 if none).
  double metric_shift() const;

  struct Impl;

private:
  std::unique_ptr<Impl> m_impl;
};

} // namespace kint

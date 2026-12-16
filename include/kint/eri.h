#pragma once
// Four-centre electron repulsion integrals (ab|cd) over unique shell quartets,
// Schwarz-screened, contracted on the fly into Coulomb and exchange matrices.
// On host backends the kernels run W shell quartets at once in SIMD lanes;
// on device backends tensor() throws.
#include <kint/basis.h>
#include <memory>
#include <vector>

namespace kint {

using Tensor4 = Kokkos::View<double ****, Kokkos::LayoutLeft, MemSpace>;

class ERIPlan {
public:
  // Primitive pairs below exp(-ab/(a+b) |AB|^2) < 1e-15 and shell pairs with
  // a Schwarz bound below schwarz_floor are dropped once, here. omega > 0:
  // every integral (and bound) of the plan is of the long-range operator
  // erf(omega r12) / r12 in place of 1 / r12.
  explicit ERIPlan(const Basis &ao, double schwarz_floor = 1e-15, double omega = 0.0);
  ~ERIPlan();
  ERIPlan(ERIPlan &&) noexcept;
  ERIPlan &operator=(ERIPlan &&) noexcept;

  const Basis &basis() const;

  // Every (ab|cd) as [nbf, nbf, nbf, nbf]: for testing on small bases (host
  // backends only).
  Tensor4 tensor() const;

  // J_ab = sum_cd (ab|cd) D_cd and K_ab = sum_cd (ac|bd) D_cd for a symmetric
  // D, skipping quartets with Q_ab Q_cd max|D| < threshold (Q_ab =
  // max |(ab|ab)|^1/2 over the pair's functions). An empty J or K is not
  // computed.
  void jk(const Matrix &D, Matrix J, Matrix K, double threshold = 1e-12) const;
  // The same for several densities at once, each integral contracted with
  // every D[s] into J[s] and K[s]; J or K empty: not computed, else one per D.
  void jk(const std::vector<Matrix> &D, const std::vector<Matrix> &J, const std::vector<Matrix> &K,
          double threshold = 1e-12) const;

  // dE/dR for the centre R of every shell, as [nshell, 3], for
  //   E = jf/2 sum (ab|cd) DJ_ab DJ_cd - kf/2 sum_s sum (ab|cd) DK^s_ac DK^s_bd
  // (sums over all a, b, c, d; at most two DK), skipping quartets with
  // Q_ab Q_cd max(|jf| max|DJ|^2, |kf| max|DK|^2) < threshold. With energy,
  // E as well (on host backends at the cost of a J/K build).
  Matrix jk_gradient(const Matrix &DJ, const std::vector<Matrix> &DK, double jf, double kf,
                     double threshold = 1e-12, double *energy = nullptr) const;

  // Device gradients: quartets whose bound (as for their threshold) is
  // below fp32_below in fp32, the rest in fp64; 0 (the default): all fp64.
  // Host backends ignore it.
  void set_gradient_fp32(double fp32_below);
  // The same for device J and K (bound Q_ab Q_cd max|D|).
  void set_jk_fp32(double fp32_below);

  // max_ab Q_ab over shell pairs, and the number of shell pairs kept.
  double max_schwarz() const;
  size_t npairs() const;

  struct Impl;

private:
  std::unique_ptr<Impl> m_impl;
};

} // namespace kint

#pragma once
// Batched, device-resident integral matrices. A plan does the host-side work
// once per geometry (class-sorted shell-pair lists, device upload); each call
// is then a handful of kernel launches with no per-shell host work.
#include <array>
#include <kint/basis.h>
#include <kint/ecp.h>
#include <memory>

namespace kint {

class IntegralPlan {
public:
  explicit IntegralPlan(const Basis &ao);
  ~IntegralPlan();
  IntegralPlan(IntegralPlan &&) noexcept;
  IntegralPlan &operator=(IntegralPlan &&) noexcept;

  const Basis &basis() const;

  Matrix overlap() const;
  Matrix kinetic() const;
  // -sum_C q_C <a| 1/|r - R_C| |b>
  Matrix nuclear(const std::vector<PointCharge> &charges) const;
  // <a| (x-Ox)^i (y-Oy)^j (z-Oz)^k |b> for every i+j+k <= order (at most 4),
  // as [nbf, nbf, ncomp]: components by degree, then Cartesian order (xx, xy,
  // xz, yy, yz, zz, ...); component 0 is the overlap.
  Tensor3 multipole(int order, const std::array<double, 3> &origin) const;
  void multipole(int order, const std::array<double, 3> &origin, Tensor3 out) const;
  // <a| U |b> summed over the ECP centres.
  Matrix ecp(const std::vector<EcpCentre> &centres) const;

  // Gradient of E = sum_ab P_ab (T_ab + V_ab) - sum_ab W_ab S_ab, V the
  // nuclear attraction of `charges` (as nuclear()), for P and W symmetric:
  // per shell centre then per charge, [nshell + ncharges, 3].
  Matrix one_electron_gradient(const Matrix &W, const Matrix &P,
                               const std::vector<PointCharge> &charges) const;

  // The two- and three-centre integrals and their gradients take omega > 0
  // for the long-range operator erf(omega r12) / r12 in place of 1 / r12.

  // (P|Q) over an auxiliary basis.
  static Matrix coulomb_2c(const Basis &aux, double omega = 0.0);
  // sum_PQ G_PQ d(P|Q)/dR for the centre R of every aux shell, as
  // [aux.nshells(), 3].
  // Device backends: quartets with Q_P Q_Q max|G| below fp32_below in fp32.
  static Matrix coulomb_2c_gradient(const Basis &aux, const Matrix &G, double fp32_below = 0.0,
                                    double omega = 0.0);
  // (ab|P) as an [nbf, nbf, naux] column-major tensor.
  Tensor3 coulomb_3c(const Basis &aux, double omega = 0.0) const;
  // The same into caller storage of that shape (every element is written).
  void coulomb_3c(const Basis &aux, Tensor3 out, double omega = 0.0) const;

  // sum_abP G_abP d(ab|P)/dR for the centre R of every shell, as
  // [nshell + aux.nshells(), 3] (AO shells first), G as [nbf, nbf, naux].
  // Device backends: quartets with Q_ab Q_P max|G| below fp32_below in fp32.
  Matrix coulomb_3c_gradient(const Basis &aux, const Tensor3 &G, double fp32_below = 0.0,
                             double omega = 0.0) const;

  struct Impl;

private:
  std::unique_ptr<Impl> m_impl;
};

} // namespace kint

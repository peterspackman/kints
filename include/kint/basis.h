#pragma once
// Basis description. kint applies no normalisation of its own: a shell's
// functions are
//   cartesian: sum_i c_i x^a y^b z^c exp(-e_i r^2)
//   pure:      sum_i c_i (r^l Y_lm) exp(-e_i r^2),  m = -l..l
// relative to the shell centre, with the caller's coefficients c_i. Shells
// with several contractions over one exponent set are separate shells here;
// plans detect the shared primitives.
#include <array>
#include <kint/core/config.h>
#include <vector>

namespace kint {

struct Shell {
  int l{0};
  std::array<double, 3> center{0, 0, 0};
  std::vector<double> exponents;
  std::vector<double> coefficients;
};

class Basis {
public:
  Basis() = default;
  Basis(std::vector<Shell> shells, bool pure);

  bool pure() const { return m_pure; }
  int nshells() const { return int(m_shells.size()); }
  int nbf() const { return m_nbf; }
  int max_l() const { return m_max_l; }
  const std::vector<Shell> &shells() const { return m_shells; }
  const std::vector<int> &first_bf() const { return m_first_bf; }

  // Device-resident SoA mirror, built on construction.
  struct Device {
    Kokkos::View<int *, MemSpace> l, nprim, first_prim, first_bf;
    Kokkos::View<double *[3], MemSpace> center;
    Kokkos::View<double *, MemSpace> exponent, coefficient;
  };
  const Device &device() const { return m_dev; }

private:
  std::vector<Shell> m_shells;
  std::vector<int> m_first_bf;
  bool m_pure{true};
  int m_nbf{0};
  int m_max_l{0};
  Device m_dev;
};

struct PointCharge {
  double q;
  std::array<double, 3> r;
};

} // namespace kint

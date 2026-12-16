#pragma once
// Effective core potentials. About each centre C,
//
//   U(r) = U_L(r) + sum_{l<L} sum_m |lm> U_l(r) <lm|,
//   U_l(r) = sum_k d_k r^(n_k - 2) exp(-zeta_k r^2),
//
// with the local channel L the highest angular momentum on the centre and
// the channels below it given as U_l - U_L.
#include <array>
#include <vector>

namespace kint {

struct EcpTerm {
  int n{2}; // r^(n-2); 0..2 in the local channel
  double zeta{0.0};
  double coeff{0.0};
};

struct EcpCentre {
  std::array<double, 3> origin{0, 0, 0};
  std::vector<EcpTerm> local;                  // U_L
  std::vector<std::vector<EcpTerm>> semilocal; // U_l - U_L, l = 0..L-1
};

} // namespace kint

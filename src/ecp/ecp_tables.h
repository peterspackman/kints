#pragma once
// Host-side tables for the ECP integrals: real harmonics, their monomial
// integrals over the unit sphere, Gauss-Legendre nodes, and the per-shell
// angular factors of the semilocal (type 2) term.
#include <vector>

namespace kint::detail::ecp {

// Gauss-Legendre order of each radial window, and how far (in units of
// sqrt(1/p)) the window reaches past the extreme peak positions of the
// integrand: its edges are at least exp(-window_drop) below the peak.
inline constexpr int nradial = 48;
inline constexpr double window_drop = 44.0;

inline constexpr int nmono(int d) { return (d + 1) * (d + 2) / 2; }
inline constexpr int mono_offset(int d) { return d * (d + 1) * (d + 2) / 6; }
inline constexpr int cart_idx(int i, int j, int k) {
  const int l = i + j + k;
  return ((l - i) * (l - i + 1)) / 2 + (l - i - j);
}
inline constexpr int mono_index(int i, int j, int k) {
  return mono_offset(i + j + k) + cart_idx(i, j, k);
}

struct Tables {
  Tables(int max_shell_l, int max_semilocal_l);
  int max_shell_l, max_semilocal_l, max_lambda, nm;
  // Y[l]: (2l+1) x nmono(l), row-major; real harmonics orthonormal on the sphere
  std::vector<std::vector<double>> Y;
  // S[l]: (2l+1) x nm, row-major; S(m, monomial M) = int r^M Y_lm dOmega
  std::vector<std::vector<double>> S;
  std::vector<double> leg_x, leg_w;
  std::vector<std::vector<double>> binom;
};

// T[(mono_index(ijk) * (Lam+1) + lambda) * (2l+1) + m], Lam = dmax + l:
//   sum_mu Y_{lambda mu}(dir) int x^i y^j z^k Y_{lambda mu} Y_{l m} dOmega
std::vector<double> direction_table(const Tables &tab, const double dir[3], int l, int dmax);

// Angular factor of a shell of angular momentum ls whose centre sits at `a`
// relative to the ECP centre, for channel l: ncart(ls) rows, row-major, of
// (2l+1)(ls+1)(ls+l+1) columns indexed (m * (ls+1) + n) * (ls+l+1) + lambda.
std::vector<double> shell_angular(const Tables &tab, const std::vector<double> &T, int dmax, int ls,
                                  int l, const double a[3]);

} // namespace kint::detail::ecp

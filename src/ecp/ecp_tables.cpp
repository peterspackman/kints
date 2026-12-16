#include "ecp/ecp_tables.h"
#include <algorithm>
#include <cmath>
#include <numbers>

namespace kint::detail::ecp {

namespace {

// 4 pi (a-1)!!(b-1)!!(c-1)!!/(a+b+c+1)!! for even a, b, c; zero otherwise.
double sphere_monomial_integral(int a, int b, int c) {
  if ((a | b | c) & 1)
    return 0.0;
  double v = 4.0 * std::numbers::pi;
  int na = a - 1, nb = b - 1, nc = c - 1, den = a + b + c + 1;
  // each numerator factor paired with a denominator factor to stay in range
  while (na > 0 || nb > 0 || nc > 0 || den > 1) {
    double f = 1.0;
    if (na > 0) {
      f *= na;
      na -= 2;
    } else if (nb > 0) {
      f *= nb;
      nb -= 2;
    } else if (nc > 0) {
      f *= nc;
      nc -= 2;
    }
    if (den > 1) {
      f /= den;
      den -= 2;
    }
    v *= f;
  }
  return v;
}

using Poly = std::vector<double>; // homogeneous, Cartesian order of its degree

template <typename F> void for_each_cart(int l, F &&f) {
  int idx = 0;
  for (int i = l; i >= 0; --i)
    for (int j = l - i; j >= 0; --j)
      f(idx++, i, j, l - i - j);
}

Poly poly_mul(const Poly &p, int dp, const Poly &q, int dq) {
  Poly r(nmono(dp + dq), 0.0);
  for_each_cart(dp, [&](int a, int i1, int j1, int k1) {
    if (p[a] == 0.0)
      return;
    for_each_cart(dq, [&](int b, int i2, int j2, int k2) {
      r[cart_idx(i1 + i2, j1 + j2, k1 + k2)] += p[a] * q[b];
    });
  });
  return r;
}

double poly_sphere_norm2(const Poly &p, int d) {
  double s = 0.0;
  for_each_cart(d, [&](int a, int i1, int j1, int k1) {
    if (p[a] == 0.0)
      return;
    for_each_cart(d, [&](int b, int i2, int j2, int k2) {
      s += p[a] * p[b] * sphere_monomial_integral(i1 + i2, j1 + j2, k1 + k2);
    });
  });
  return s;
}

double binomial(int n, int k) {
  if (k < 0 || k > n)
    return 0.0;
  double r = 1.0;
  for (int i = 1; i <= k; ++i)
    r = r * (n - k + i) / i;
  return r;
}

// Real harmonic polynomials of degree l, orthonormal on the unit sphere, rows
// m = -l..l: Re/Im (x+iy)^|m| times d^|m| P_l(z), homogenised with r^2.
std::vector<double> real_harmonics(int l) {
  const int nc = nmono(l);
  std::vector<double> Y((2 * l + 1) * nc, 0.0);
  std::vector<double> P(l + 1, 0.0);
  for (int k = 0; 2 * k <= l; ++k)
    P[l - 2 * k] =
        std::pow(-1.0, k) * binomial(l, k) * binomial(2 * l - 2 * k, l) / std::pow(2.0, l);
  Poly r2(nmono(2), 0.0);
  r2[cart_idx(2, 0, 0)] = r2[cart_idx(0, 2, 0)] = r2[cart_idx(0, 0, 2)] = 1.0;
  for (int m = -l; m <= l; ++m) {
    const int am = std::abs(m), dq = l - am;
    std::vector<double> Q(dq + 1, 0.0);
    for (int c = 0; c <= dq; ++c) {
      double f = 1.0;
      for (int t = 0; t < am; ++t)
        f *= (c + am - t);
      Q[c] = P[c + am] * f;
    }
    Poly H(nmono(dq), 0.0);
    for (int c = 0; c <= dq; ++c) {
      if (Q[c] == 0.0 || ((dq - c) & 1))
        continue;
      Poly term(nmono(c), 0.0);
      term[cart_idx(0, 0, c)] = Q[c];
      int dt = c;
      for (int k = 0; k < (dq - c) / 2; ++k, dt += 2)
        term = poly_mul(term, dt, r2, 2);
      for (size_t i = 0; i < H.size(); ++i)
        H[i] += term[i];
    }
    Poly phi(nmono(am), 0.0);
    for (int s = 0; s <= am; ++s) {
      const double b = binomial(am, s);
      if (m >= 0 && s % 2 == 0)
        phi[cart_idx(am - s, s, 0)] = b * ((s / 2) % 2 ? -1.0 : 1.0);
      if (m < 0 && s % 2 == 1)
        phi[cart_idx(am - s, s, 0)] = b * (((s - 1) / 2) % 2 ? -1.0 : 1.0);
    }
    const Poly y = poly_mul(phi, am, H, dq);
    const double inv = 1.0 / std::sqrt(poly_sphere_norm2(y, l));
    for (int i = 0; i < nc; ++i)
      Y[(m + l) * nc + i] = y[i] * inv;
  }
  return Y;
}

void gauss_legendre(int n, std::vector<double> &x, std::vector<double> &w) {
  x.resize(n);
  w.resize(n);
  auto legendre = [n](double z, double &p, double &dp) {
    double p1 = 1.0, p2 = 0.0;
    for (int j = 1; j <= n; ++j) {
      const double p3 = p2;
      p2 = p1;
      p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
    }
    p = p1;
    dp = n * (z * p1 - p2) / (z * z - 1.0);
  };
  for (int i = 0; i < (n + 1) / 2; ++i) {
    double z = std::cos(std::numbers::pi * (i + 0.75) / (n + 0.5)), p, dp;
    for (int it = 0; it < 100; ++it) {
      legendre(z, p, dp);
      const double z1 = z;
      z = z1 - p / dp;
      if (std::abs(z - z1) < 1e-16)
        break;
    }
    legendre(z, p, dp);
    x[i] = -z;
    x[n - 1 - i] = z;
    w[i] = w[n - 1 - i] = 2.0 / ((1.0 - z * z) * dp * dp);
  }
}

} // namespace

Tables::Tables(int max_shell_l_, int max_semilocal_l_)
    : max_shell_l(max_shell_l_), max_semilocal_l(max_semilocal_l_) {
  max_lambda = max_shell_l + std::max(max_semilocal_l, 0);
  const int max_degree = max_shell_l + max_lambda;
  nm = mono_offset(max_degree + 1);
  Y.resize(max_lambda + 1);
  for (int l = 0; l <= max_lambda; ++l)
    Y[l] = real_harmonics(l);
  S.resize(std::max(max_semilocal_l, 0) + 1);
  for (int l = 0; l <= max_semilocal_l; ++l) {
    S[l].assign((2 * l + 1) * nm, 0.0);
    for (int d = l; d <= max_degree; d += 2)
      for_each_cart(d, [&](int, int i, int j, int k) {
        const int col = mono_index(i, j, k);
        for (int m = 0; m < 2 * l + 1; ++m) {
          double s = 0.0;
          for_each_cart(l, [&](int b, int i2, int j2, int k2) {
            const double y = Y[l][m * nmono(l) + b];
            if (y != 0.0)
              s += y * sphere_monomial_integral(i + i2, j + j2, k + k2);
          });
          S[l][m * nm + col] = s;
        }
      });
  }
  gauss_legendre(nradial, leg_x, leg_w);
  binom.resize(max_shell_l + 1);
  for (int n = 0; n <= max_shell_l; ++n)
    for (int k = 0; k <= n; ++k)
      binom[n].push_back(binomial(n, k));
}

std::vector<double> direction_table(const Tables &tab, const double dir[3], int l, int dmax) {
  const int Lam = dmax + l, nml = 2 * l + 1;
  const int nm = mono_offset(dmax + 1);
  std::vector<double> T(size_t(nm) * (Lam + 1) * nml, 0.0);
  // a[lambda][p] = sum_mu Y_{lambda mu}(dir) Y_{lambda mu, p}
  std::vector<std::vector<double>> a(Lam + 1);
  for (int lam = 0; lam <= Lam; ++lam) {
    const int nc = nmono(lam);
    std::vector<double> mono(nc);
    for_each_cart(lam, [&](int idx, int i, int j, int k) {
      mono[idx] = std::pow(dir[0], i) * std::pow(dir[1], j) * std::pow(dir[2], k);
    });
    a[lam].assign(nc, 0.0);
    for (int mu = 0; mu < 2 * lam + 1; ++mu) {
      double y = 0.0;
      for (int p = 0; p < nc; ++p)
        y += tab.Y[lam][mu * nc + p] * mono[p];
      for (int p = 0; p < nc; ++p)
        a[lam][p] += y * tab.Y[lam][mu * nc + p];
    }
  }
  const auto &S = tab.S[l];
  for (int n = 0; n <= dmax; ++n)
    for_each_cart(n, [&](int, int i, int j, int k) {
      const int row = mono_index(i, j, k);
      for (int lam = (n + l) & 1; lam <= n + l; lam += 2) {
        double *t = &T[(size_t(row) * (Lam + 1) + lam) * nml];
        for_each_cart(lam, [&](int p, int pi, int pj, int pk) {
          const double ap = a[lam][p];
          if (ap == 0.0)
            return;
          const int col = mono_index(i + pi, j + pj, k + pk);
          for (int m = 0; m < nml; ++m)
            t[m] += ap * S[m * tab.nm + col];
        });
      }
    });
  return T;
}

std::vector<double> shell_angular(const Tables &tab, const std::vector<double> &T, int dmax, int ls,
                                  int l, const double a[3]) {
  const int Lam = dmax + l, nml = 2 * l + 1, nN = ls + 1, nL = ls + l + 1;
  const int ncol = nml * nN * nL;
  std::vector<double> G(size_t(nmono(ls)) * ncol, 0.0);
  std::vector<double> pa[3];
  for (int d = 0; d < 3; ++d) {
    pa[d].resize(ls + 1);
    pa[d][0] = 1.0;
    for (int e = 1; e <= ls; ++e)
      pa[d][e] = pa[d][e - 1] * (-a[d]);
  }
  for_each_cart(ls, [&](int ca, int ax, int ay, int az) {
    for (int i = 0; i <= ax; ++i) {
      const double ci = tab.binom[ax][i] * pa[0][ax - i];
      if (ci == 0.0)
        continue;
      for (int j = 0; j <= ay; ++j) {
        const double cj = ci * tab.binom[ay][j] * pa[1][ay - j];
        if (cj == 0.0)
          continue;
        for (int k = 0; k <= az; ++k) {
          const double c = cj * tab.binom[az][k] * pa[2][az - k];
          if (c == 0.0)
            continue;
          const int n = i + j + k, row = mono_index(i, j, k);
          for (int lam = (n + l) & 1; lam <= n + l; lam += 2) {
            const double *t = &T[(size_t(row) * (Lam + 1) + lam) * nml];
            for (int m = 0; m < nml; ++m)
              G[size_t(ca) * ncol + (m * nN + n) * nL + lam] += c * t[m];
          }
        }
      }
    }
  });
  return G;
}

} // namespace kint::detail::ecp

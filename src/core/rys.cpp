#include <algorithm>
#include <cmath>
#include <kint/core/rys.h>
#include <limits>
#include <numeric>
#include <vector>

namespace kint {

namespace {

using LD = long double;
const LD pi_l = 3.141592653589793238462643383279502884L;

// Eigenvalues (ascending) and the first component of each eigenvector of
// the symmetric tridiagonal matrix with diagonal a and off-diagonal b
// (b[k] couples k - 1 and k), by cyclic Jacobi rotations on the dense form.
void tridiagonal_eigen(const std::vector<LD> &a, const std::vector<LD> &b, std::vector<LD> &val,
                       std::vector<LD> &first) {
  const int n = int(a.size());
  std::vector<LD> A(n * n, 0.0L), V(n * n, 0.0L);
  for (int i = 0; i < n; ++i) {
    A[i * n + i] = a[i];
    V[i * n + i] = 1.0L;
    if (i > 0)
      A[i * n + i - 1] = A[(i - 1) * n + i] = b[i];
  }
  // until the off-diagonal part is at the rounding level of the matrix
  const LD eps = std::numeric_limits<LD>::epsilon();
  for (int sweep = 0; sweep < 100; ++sweep) {
    LD off = 0, diag = 0;
    for (int p = 0; p < n; ++p) {
      diag += A[p * n + p] * A[p * n + p];
      for (int q = p + 1; q < n; ++q)
        off += A[p * n + q] * A[p * n + q];
    }
    if (off <= eps * eps * diag)
      break;
    for (int p = 0; p < n; ++p)
      for (int q = p + 1; q < n; ++q) {
        const LD apq = A[p * n + q];
        if (std::fabs(apq) < 1e-300L)
          continue;
        const LD theta = (A[q * n + q] - A[p * n + p]) / (2 * apq);
        const LD t =
            (theta >= 0 ? 1.0L : -1.0L) / (std::fabs(theta) + std::sqrt(theta * theta + 1));
        const LD c = 1 / std::sqrt(t * t + 1), s = t * c;
        for (int k = 0; k < n; ++k) {
          const LD akp = A[k * n + p], akq = A[k * n + q];
          A[k * n + p] = c * akp - s * akq;
          A[k * n + q] = s * akp + c * akq;
        }
        for (int k = 0; k < n; ++k) {
          const LD apk = A[p * n + k], aqk = A[q * n + k];
          A[p * n + k] = c * apk - s * aqk;
          A[q * n + k] = s * apk + c * aqk;
        }
        for (int k = 0; k < n; ++k) {
          const LD vkp = V[k * n + p], vkq = V[k * n + q];
          V[k * n + p] = c * vkp - s * vkq;
          V[k * n + q] = s * vkp + c * vkq;
        }
      }
  }
  std::vector<int> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  std::sort(idx.begin(), idx.end(), [&](int i, int j) { return A[i * n + i] < A[j * n + j]; });
  val.resize(n);
  first.resize(n);
  for (int i = 0; i < n; ++i) {
    val[i] = A[idx[i] * n + idx[i]];
    first[i] = V[0 * n + idx[i]];
  }
}

// Gauss-Legendre nodes and weights on [0, 1].
void gauss_legendre(int n, std::vector<LD> &t, std::vector<LD> &w) {
  t.resize(n);
  w.resize(n);
  Kokkos::parallel_for("kint::rys::legendre",
                       Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, n),
                       [&](const int i) {
                         LD z = std::cos(pi_l * (i + 0.75L) / (n + 0.5L)), dp = 0;
                         for (int it = 0; it < 100; ++it) {
                           LD p0 = 1, p1 = z;
                           for (int k = 2; k <= n; ++k) {
                             const LD p2 = ((2 * k - 1) * z * p1 - (k - 1) * p0) / k;
                             p0 = p1;
                             p1 = p2;
                           }
                           dp = n * (z * p1 - p0) / (z * z - 1);
                           const LD dz = p1 / dp;
                           z -= dz;
                           if (std::fabs(dz) <= 4 * std::numeric_limits<LD>::epsilon())
                             break;
                         }
                         t[i] = (1 + z) / 2;
                         w[i] = 1 / ((1 - z * z) * dp * dp);
                       });
}

struct Stieltjes {
  std::vector<LD> t, wt;
  Stieltjes() { gauss_legendre(400, t, wt); }

  // Roots u and weights w of the N-point Rys rule at x: Gauss rule of the
  // measure exp(-x t^2) dt on [0, 1] in u = t^2.
  void roots(int n, LD x, std::vector<LD> &u, std::vector<LD> &w) const {
    const int m = int(t.size());
    std::vector<LD> uu(m), om(m), p(m, 1.0L), pm(m, 0.0L), pn(m);
    for (int j = 0; j < m; ++j) {
      uu[j] = t[j] * t[j];
      om[j] = wt[j] * std::exp(-x * uu[j]);
    }
    std::vector<LD> a(n), b(n, 0.0L);
    LD nrm_prev = 1;
    for (int k = 0; k < n; ++k) {
      LD nrm = 0, num = 0;
      for (int j = 0; j < m; ++j) {
        nrm += om[j] * p[j] * p[j];
        num += om[j] * uu[j] * p[j] * p[j];
      }
      a[k] = num / nrm;
      const LD beta = k == 0 ? nrm : nrm / nrm_prev;
      b[k] = beta;
      for (int j = 0; j < m; ++j)
        pn[j] = (uu[j] - a[k]) * p[j] - (k > 0 ? beta : 0.0L) * pm[j];
      pm.swap(p);
      p.swap(pn);
      nrm_prev = nrm;
    }
    std::vector<LD> off(n, 0.0L), first;
    for (int k = 1; k < n; ++k)
      off[k] = std::sqrt(b[k]);
    tridiagonal_eigen(a, off, u, first);
    w.resize(n);
    for (int i = 0; i < n; ++i)
      w[i] = b[0] * first[i] * first[i];
  }
};

// Positive nodes s_i (ascending) of the 2N-point Gauss-Hermite rule for
// exp(-s^2) on the real line, and their weights.
void gauss_hermite_half(int n, std::vector<LD> &s, std::vector<LD> &W) {
  const int m = 2 * n;
  std::vector<LD> a(m, 0.0L), off(m, 0.0L), val, first;
  for (int k = 1; k < m; ++k)
    off[k] = std::sqrt(LD(k) / 2);
  tridiagonal_eigen(a, off, val, first);
  s.resize(n);
  W.resize(n);
  for (int i = 0; i < n; ++i) {
    s[i] = val[n + i];
    W[i] = std::sqrt(pi_l) * first[n + i] * first[n + i];
  }
}

// Monomial coefficients in s in [-1, 1], highest power first, of the
// degree-D Chebyshev interpolant of f at the nodes s_j = cos(pi (j + 1/2) / (D + 1)).
std::vector<LD> chebyshev_monomials(const std::vector<LD> &f) {
  const int D = int(f.size()) - 1;
  std::vector<LD> c(D + 1, 0.0L);
  for (int k = 0; k <= D; ++k) {
    for (int j = 0; j <= D; ++j)
      c[k] += f[j] * std::cos(pi_l * k * (j + 0.5L) / (D + 1));
    c[k] *= LD(2) / (D + 1);
  }
  c[0] /= 2;
  std::vector<LD> mono(D + 1, 0.0L), T0(D + 1, 0.0L), T1(D + 1, 0.0L), T2(D + 1);
  T0[0] = 1;
  T1[1 % (D + 1)] = D > 0 ? 1 : 0;
  for (int k = 0; k <= D; ++k) {
    const std::vector<LD> &Tk = k == 0 ? T0 : T1;
    for (int p = 0; p <= D; ++p)
      mono[p] += c[k] * Tk[p];
    if (k >= 1) {
      for (int p = 0; p <= D; ++p)
        T2[p] = (p > 0 ? 2 * T1[p - 1] : 0.0L) - T0[p];
      T0 = T1;
      T1 = T2;
    }
  }
  std::reverse(mono.begin(), mono.end());
  return mono;
}

template <typename T> std::vector<T> build(int D, const Stieltjes &st) {
  constexpr int nint = RysTable::nint, nmax = RysTable::max_roots;
  std::vector<T> out(RysTable::offset(nmax + 1, D));
  // every (root count, interval) is independent
  Kokkos::parallel_for(
      "kint::rys::create",
      Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace, Kokkos::Schedule<Kokkos::Dynamic>>(
          0, nmax * nint),
      [&](const int task) {
        const int n = nmax - task / nint, i = task % nint, M = 2 * n;
        T *blk = out.data() + RysTable::offset(n, D);
        std::vector<std::vector<LD>> f(M, std::vector<LD>(D + 1));
        std::vector<LD> u, w;
        for (int j = 0; j <= D; ++j) {
          const LD s = std::cos(pi_l * (j + 0.5L) / (D + 1));
          st.roots(n, i + (s + 1) / 2, u, w);
          for (int r = 0; r < n; ++r) {
            f[r][j] = u[r];
            f[n + r][j] = w[r];
          }
        }
        for (int v = 0; v < M; ++v) {
          const auto mono = chebyshev_monomials(f[v]);
          for (int k = 0; k <= D; ++k)
            blk[(size_t(i) * (D + 1) + k) * M + v] = T(mono[k]);
        }
      });
  for (int n = 1; n <= nmax; ++n) {
    const int M = 2 * n;
    std::vector<LD> s, W;
    gauss_hermite_half(n, s, W);
    T *asym = out.data() + RysTable::offset(n, D) + size_t(nint) * (D + 1) * M;
    for (int r = 0; r < n; ++r) {
      asym[r] = T(s[r] * s[r]);
      asym[n + r] = T(W[r]);
    }
  }
  return out;
}

template <typename T>
Kokkos::View<const T *, MemSpace> upload(const std::vector<T> &h, const char *name) {
  Kokkos::View<T *, MemSpace> d(name, h.size());
  Kokkos::deep_copy(
      d, Kokkos::View<const T *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
             h.data(), h.size()));
  return d;
}

} // namespace

RysTable RysTable::create() {
  const Stieltjes st;
  RysTable t;
  t.data = upload(build<double>(deg_f64, st), "kint::rys_table");
  return t;
}

const RysTable &RysTable::instance() {
  static RysTable *t = [] {
    auto *p = new RysTable(create());
    Kokkos::push_finalize_hook([p] { p->data = {}; });
    return p;
  }();
  return *t;
}

const Kokkos::View<const float *, MemSpace> &RysTable::f32() {
  static auto *t = [] {
    auto *p = new Kokkos::View<const float *, MemSpace>(
        upload(build<float>(deg_f32, Stieltjes{}), "kint::rys_table_f32"));
    Kokkos::push_finalize_hook([p] { *p = {}; });
    return p;
  }();
  return *t;
}

} // namespace kint

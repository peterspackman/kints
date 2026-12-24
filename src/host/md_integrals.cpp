#include "host/md_integrals.h"
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <kint/core/config.h>
#include <kint/core/indexing.h>
#include <kint/generated/solid_harmonics.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdexcept>
#include <vector>

namespace kint::host::detail {

namespace {

inline int host_max_threads() {
#ifdef _OPENMP
  return std::max(1, omp_get_max_threads());
#else
  return 1;
#endif
}

inline int host_thread_id() {
#ifdef _OPENMP
  return omp_get_thread_num();
#else
  return 0;
#endif
}

constexpr double kTwoPi52 = 34.98683665524972497; // 2 * pi^(5/2)
constexpr double kSqrtPiOver2 = 0.88622692545275801364908374167057;

// Boys function F_m(x) for m = 0..M (M <= 24) to full fp64 precision.
void boys_host(int M, double x, double *F) {
  if (x < 1e-12) {
    for (int m = 0; m <= M; ++m)
      F[m] = 1.0 / (2 * m + 1) - x / (2 * m + 3) + 0.5 * x * x / (2 * m + 5);
    return;
  }
  if (x < 35.0) {
    const double ex = std::exp(-x);
    const double two_x = 2.0 * x;
    double denom = double(2 * M + 1);
    double term = 1.0 / denom;
    double sum = term;
    for (int k = 1; k < 200; ++k) {
      denom += 2.0;
      term *= two_x / denom;
      sum += term;
      if (term <= sum * 1e-17)
        break;
    }
    F[M] = ex * sum;
    for (int m = M - 1; m >= 0; --m)
      F[m] = (two_x * F[m + 1] + ex) / double(2 * m + 1);
    return;
  }
  const double inv_x = 1.0 / x;
  const double ex = std::exp(-x);
  F[0] = kSqrtPiOver2 * std::sqrt(inv_x);
  const double half_inv_x = 0.5 * inv_x;
  for (int m = 0; m < M; ++m)
    F[m + 1] = (double(2 * m + 1) * F[m] - ex) * half_inv_x;
}

// Compute R_{t,u,v}(P - Q) for t + u + v <= L into flat array R[(t*S + u)*S + v] with S = L + 1.
// omega > 0: erf(omega r)/r; omega < 0: erfc(|omega| r)/r; omega == 0: 1/r.
void hermite_r(int L, double alpha, double pref, double X, double Y, double Z, double omega,
               double *R, double *scratch) {
  const double r2 = X * X + Y * Y + Z * Z;
  double Fs[25];
  if (omega == 0.0) {
    boys_host(L, alpha * r2, Fs);
    const double m2a = -2.0 * alpha;
    double s = pref;
    for (int n = 0; n <= L; ++n, s *= m2a)
      Fs[n] *= s;
  } else if (omega > 0.0) {
    const double w2 = omega * omega;
    const double sw = w2 / (w2 + alpha);
    const double a_eff = alpha * sw;
    boys_host(L, a_eff * r2, Fs);
    const double m2a = -2.0 * a_eff;
    double s = pref * std::sqrt(sw);
    for (int n = 0; n <= L; ++n, s *= m2a)
      Fs[n] *= s;
  } else {
    double F_erf[25];
    const double w2 = omega * omega;
    const double sw = w2 / (w2 + alpha);
    const double a_eff = alpha * sw;
    boys_host(L, alpha * r2, Fs);
    boys_host(L, a_eff * r2, F_erf);
    const double m2a = -2.0 * alpha, m2ae = -2.0 * a_eff;
    double s1 = pref, s2 = pref * std::sqrt(sw);
    for (int n = 0; n <= L; ++n, s1 *= m2a, s2 *= m2ae)
      Fs[n] = s1 * Fs[n] - s2 * F_erf[n];
  }

  const int S = L + 1;
  const int S2 = S * S;
  double *cur = R;
  double *nxt = scratch;
  if (L & 1)
    std::swap(cur, nxt); // ensure final result lands in R
  cur[0] = Fs[L];
  for (int m = L - 1; m >= 0; --m) {
    const int dmax = L - m;
    nxt[0] = Fs[m];
    for (int deg = 1; deg <= dmax; ++deg) {
      for (int t = 0; t <= deg; ++t) {
        for (int u = 0; u <= deg - t; ++u) {
          const int v = deg - t - u;
          double val;
          if (t > 0) {
            val = X * cur[((t - 1) * S + u) * S + v];
            if (t > 1)
              val += (t - 1) * cur[((t - 2) * S + u) * S + v];
          } else if (u > 0) {
            val = Y * cur[(u - 1) * S + v];
            if (u > 1)
              val += (u - 1) * cur[(u - 2) * S + v];
          } else {
            val = Z * cur[v - 1];
            if (v > 1)
              val += (v - 1) * cur[v - 2];
          }
          nxt[(t * S + u) * S + v] = val;
        }
      }
    }
    std::swap(cur, nxt);
  }
  (void)S2;
}

// 1D Hermite expansion E[i][j][t] for 0 <= i <= la, 0 <= j <= lb, 0 <= t <= la + lb.
// Stored flat: E[((i * (lb + 1)) + j) * NT + t], NT = la + lb + 1.
void compute_e1d(int la, int lb, double inv2p, double pa, double pb, double *E) {
  const int NB = lb + 1, NT = la + lb + 1;
  std::memset(E, 0, size_t(la + 1) * NB * NT * sizeof(double));
  auto at = [&](int i, int j, int t) -> double & { return E[(i * NB + j) * NT + t]; };
  at(0, 0, 0) = 1.0;
  for (int i = 0; i < la; ++i) {
    for (int t = 0; t <= i + 1; ++t) {
      double v = pa * at(i, 0, t);
      if (t > 0)
        v += inv2p * at(i, 0, t - 1);
      if (t + 1 <= i)
        v += (t + 1) * at(i, 0, t + 1);
      at(i + 1, 0, t) = v;
    }
  }
  for (int j = 0; j < lb; ++j) {
    for (int i = 0; i <= la; ++i) {
      for (int t = 0; t <= i + j + 1; ++t) {
        double v = pb * at(i, j, t);
        if (t > 0)
          v += inv2p * at(i, j, t - 1);
        if (t + 1 <= i + j)
          v += (t + 1) * at(i, j, t + 1);
        at(i, j + 1, t) = v;
      }
    }
  }
}

// Single-centre 1D Hermite expansion E[i][t] for 0 <= i <= l, 0 <= t <= l.
// Stored flat: E[i * (l + 1) + t].
void compute_e1c(int l, double inv2g, double *E) {
  const int NT = l + 1;
  std::memset(E, 0, size_t(NT) * NT * sizeof(double));
  E[0] = 1.0;
  for (int i = 0; i < l; ++i) {
    for (int t = 0; t <= i + 1; ++t) {
      double v = 0.0;
      if (t > 0)
        v += inv2g * E[i * NT + (t - 1)];
      if (t + 1 <= i)
        v += (t + 1) * E[i * NT + (t + 1)];
      E[(i + 1) * NT + t] = v;
    }
  }
}

inline int nbf_sh(int l, bool pure) { return pure ? (2 * l + 1) : ((l + 1) * (l + 2) / 2); }
inline int ncart_sh(int l) { return (l + 1) * (l + 2) / 2; }

// Apply Cart -> Spherical transform to `in` (stride `s_in`) into `out` (stride `s_out`).
void sph_fwd(int l, bool pure, const double *in, int s_in, double *out, int s_out) {
  if (!pure) {
    const int nc = ncart_sh(l);
    for (int k = 0; k < nc; ++k)
      out[k * s_out] = in[k * s_in];
    return;
  }
  const int ns = 2 * l + 1;
  for (int m = 0; m < ns; ++m)
    out[m * s_out] = 0.0;
  const int t0 = generated::sph_term_offset[l], t1 = generated::sph_term_offset[l + 1];
  for (int k = t0; k < t1; ++k) {
    const auto &st = generated::sph_terms[k];
    out[st.m * s_out] += st.coeff * in[st.cart * s_in];
  }
}

// Transpose: Spherical -> Cart.
void sph_adj(int l, bool pure, const double *in, int s_in, double *out, int s_out) {
  const int nc = ncart_sh(l);
  if (!pure) {
    for (int k = 0; k < nc; ++k)
      out[k * s_out] = in[k * s_in];
    return;
  }
  for (int k = 0; k < nc; ++k)
    out[k * s_out] = 0.0;
  const int t0 = generated::sph_term_offset[l], t1 = generated::sph_term_offset[l + 1];
  for (int k = t0; k < t1; ++k) {
    const auto &st = generated::sph_terms[k];
    out[st.cart * s_out] += st.coeff * in[st.m * s_in];
  }
}

// Transform 2D Cartesian block [nca, ncb] (row-major: ca*ncb + cb) to [nfa, nfb] (row-major).
void transform_2d(int la, int lb, bool pa, bool pb, const double *cart, double *out) {
  const int nca = ncart_sh(la), ncb = ncart_sh(lb);
  const int nfa = nbf_sh(la, pa), nfb = nbf_sh(lb, pb);
  double tmp[28 * 28];
  for (int ca = 0; ca < nca; ++ca)
    sph_fwd(lb, pb, cart + ca * ncb, 1, tmp + ca * nfb, 1);
  for (int fb = 0; fb < nfb; ++fb)
    sph_fwd(la, pa, tmp + fb, nfb, out + fb, nfb);
}

// Adjoint transform [nfa, nfb] -> [nca, ncb] (both row-major).
void transform_2d_adj(int la, int lb, bool pa, bool pb, const double *in, double *cart) {
  const int nca = ncart_sh(la), ncb = ncart_sh(lb);
  const int nfa = nbf_sh(la, pa), nfb = nbf_sh(lb, pb);
  double tmp[28 * 28];
  for (int fa = 0; fa < nfa; ++fa)
    sph_adj(lb, pb, in + fa * nfb, 1, tmp + fa * ncb, 1);
  for (int cb = 0; cb < ncb; ++cb)
    sph_adj(la, pa, tmp + cb, ncb, cart + cb, ncb);
}

// Transform 3D Cartesian block [nca, ncb, ncc] (ca*(ncb*ncc) + cb*ncc + cc)
// into [nfa, nfb, nfc] (column-major in (fa, fb, fc): fc*(nfa*nfb) + fb*nfa + fa).
void transform_3d_colmajor(int la, int lb, int lc, bool p_ao, bool p_aux, const double *cart,
                           double *out) {
  const int nca = ncart_sh(la), ncb = ncart_sh(lb), ncc = ncart_sh(lc);
  const int nfa = nbf_sh(la, p_ao), nfb = nbf_sh(lb, p_ao), nfc = nbf_sh(lc, p_aux);
  double t1[15 * 15 * 28];
  for (int ca = 0; ca < nca; ++ca)
    for (int cb = 0; cb < ncb; ++cb)
      sph_fwd(lc, p_aux, cart + (ca * ncb + cb) * ncc, 1, t1 + (ca * ncb + cb) * nfc, 1);
  double t2[15 * 15 * 28];
  for (int ca = 0; ca < nca; ++ca)
    for (int fc = 0; fc < nfc; ++fc)
      sph_fwd(lb, p_ao, t1 + ca * ncb * nfc + fc, nfc, t2 + (fc * nca + ca) * nfb, 1);
  for (int fc = 0; fc < nfc; ++fc)
    for (int fb = 0; fb < nfb; ++fb)
      sph_fwd(la, p_ao, t2 + fc * nca * nfb + fb, nfb, out + (fc * nfb + fb) * nfa, 1);
}

// Transform 4D Cartesian block [nca, ncb, ncc, ncd] (row-major: ((ca*ncb+cb)*ncc+cc)*ncd+cd)
// into [nfa, nfb, nfc, nfd] (column-major: ((fd*nfc+fc)*nfb+fb)*nfa+fa).
void transform_4d_colmajor(int la, int lb, int lc, int ld, bool pa, bool pb, bool pc, bool pd,
                           const double *cart, double *out) {
  const int nca = ncart_sh(la), ncb = ncart_sh(lb), ncc = ncart_sh(lc), ncd = ncart_sh(ld);
  const int nfa = nbf_sh(la, pa), nfb = nbf_sh(lb, pb), nfc = nbf_sh(lc, pc), nfd = nbf_sh(ld, pd);
  std::vector<double> t1(size_t(nca) * ncb * ncc * nfd);
  for (int i = 0; i < nca * ncb * ncc; ++i)
    sph_fwd(ld, pd, cart + size_t(i) * ncd, 1, t1.data() + size_t(i) * nfd, 1);
  std::vector<double> t2(size_t(nca) * ncb * nfc * nfd);
  for (int i = 0; i < nca * ncb; ++i)
    for (int fd = 0; fd < nfd; ++fd)
      sph_fwd(lc, pc, t1.data() + size_t(i) * ncc * nfd + fd, nfd,
              t2.data() + (size_t(i) * nfd + fd) * nfc, 1);
  std::vector<double> t3(size_t(nca) * nfb * nfc * nfd);
  for (int ca = 0; ca < nca; ++ca)
    for (int cd = 0; cd < nfc * nfd; ++cd)
      sph_fwd(lb, pb, t2.data() + (size_t(ca) * ncb * nfc * nfd) + cd, nfc * nfd,
              t3.data() + (size_t(cd) * nca + ca) * nfb, 1);
  for (int fd = 0; fd < nfd; ++fd)
    for (int fc = 0; fc < nfc; ++fc) {
      const int cd = fd * nfc + fc;
      for (int fb = 0; fb < nfb; ++fb)
        sph_fwd(la, pa, t3.data() + (size_t(cd) * nca) * nfb + fb, nfb,
                out + ((size_t(fd) * nfc + fc) * nfb + fb) * nfa, 1);
    }
}

struct BasisMeta {
  std::vector<int> first_bf;
  int nbf{0};
  int nsh{0};
  BasisMeta(const std::vector<Shell> &shs, bool pure) : nsh(int(shs.size())) {
    first_bf.reserve(nsh);
    for (const auto &s : shs) {
      first_bf.push_back(nbf);
      nbf += nbf_sh(s.l, pure);
    }
  }
};

struct CartTable {
  CartPowers p[7][28];
  CartTable() {
    for (int l = 0; l <= 6; ++l)
      for (int k = 0; k < ncart_sh(l); ++k)
        p[l][k] = cart_powers(l, k);
  }
};
const CartTable &ctab() {
  static const CartTable t;
  return t;
}

// Precompute 1D derivative Hermite coefficients from E[0..la+2][0..lb+2][0..la+lb+2]:
// d/dA: 2*a*E[i+1,j] - i*E[i-1,j]
// d/dB: 2*b*E[i,j+1] - j*E[i,j-1]
// d2/dA2: 4*a^2*E[i+2,j] - 2*a*(2i+1)*E[i,j] + i(i-1)*E[i-2,j]
// d2/dB2: 4*b^2*E[i,j+2] - 2*b*(2j+1)*E[i,j] + j(j-1)*E[i,j-2]
// d2/dAdB: 4ab*E[i+1,j+1] - 2aj*E[i+1,j-1] - 2bi*E[i-1,j+1] + ij*E[i-1,j-1]
struct E1dDerivs {
  int la, lb, max_e_lb, NT_e0, NT;
  double E0[7 * 7 * 15]; // base E[0..la+ord][0..lb+ord][0..la+lb+2*ord]
  double EA1[5 * 5 * 13], EB1[5 * 5 * 13];
  double EA2[5 * 5 * 13], EB2[5 * 5 * 13], EAB[5 * 5 * 13];

  double e0(int i, int j, int t) const { return E0[(i * (max_e_lb + 1) + j) * NT_e0 + t]; }

  void build(int la_, int lb_, int order, double a, double b, double pa, double pb) {
    la = la_;
    lb = lb_;
    max_e_lb = lb + order;
    NT_e0 = la + lb + 2 * order + 1;
    NT = la + lb + order + 1;
    compute_e1d(la + order, lb + order, 0.5 / (a + b), pa, pb, E0);
    if (order >= 1) {
      for (int i = 0; i <= la; ++i)
        for (int j = 0; j <= lb; ++j)
          for (int t = 0; t < NT; ++t) {
            const int idx = (i * (lb + 1) + j) * NT + t;
            EA1[idx] = 2.0 * a * e0(i + 1, j, t) - (i > 0 ? i * e0(i - 1, j, t) : 0.0);
            EB1[idx] = 2.0 * b * e0(i, j + 1, t) - (j > 0 ? j * e0(i, j - 1, t) : 0.0);
          }
    }
    if (order >= 2) {
      for (int i = 0; i <= la; ++i)
        for (int j = 0; j <= lb; ++j)
          for (int t = 0; t < NT; ++t) {
            const int idx = (i * (lb + 1) + j) * NT + t;
            EA2[idx] = 4.0 * a * a * e0(i + 2, j, t) - 2.0 * a * (2 * i + 1) * e0(i, j, t) +
                       (i > 1 ? i * (i - 1) * e0(i - 2, j, t) : 0.0);
            EB2[idx] = 4.0 * b * b * e0(i, j + 2, t) - 2.0 * b * (2 * j + 1) * e0(i, j, t) +
                       (j > 1 ? j * (j - 1) * e0(i, j - 2, t) : 0.0);
            EAB[idx] = 4.0 * a * b * e0(i + 1, j + 1, t) -
                       (j > 0 ? 2.0 * a * j * e0(i + 1, j - 1, t) : 0.0) -
                       (i > 0 ? 2.0 * b * i * e0(i - 1, j + 1, t) : 0.0) +
                       (i > 0 && j > 0 ? i * j * e0(i - 1, j - 1, t) : 0.0);
          }
    }
  }
};

// Contract R[tx, ty, tz] with single-centre ket Q (angular momentum lc, E1c[k][t'])
// into W[(t * SB + u) * SB + v] for a given ket Cartesian component (kx, ky, kz),
// with optional extra shift (sx, sy, sz) in R (for 2c derivatives).
// More efficiently: contract ALL ket components (cc = 0..ncc-1) at once using 1D separation:
//   W[t][u][v][cc] = sum_{t',u',v'} (-1)^{t'+u'+v'} Ec[kx][t'] Ec[ky][u'] Ec[kz][v'] *
//                    R[t+t'][u+u'][v+v']
// Returns flat W[((t * SB + u) * SB + v) * ncc + cc] with SB = lb_max + 1.
void contract_ket_1c(int lb_max, int lc, const double *Ec, const double *R, int SR, double *W) {
  const int SB = lb_max + 1;
  const int NC = lc + 1;
  const int ncc = ncart_sh(lc);
  // Step 1: contract v' (z) -> T1[tx][ty][v][kz], tx <= lb_max + lc, ty <= lb_max + lc - tx, v <= lb_max
  const int SXY = lb_max + lc + 1;
  double T1[17 * 17 * 11 * 7]; // max: (10+6+1)=17, v<=10, kz<=6 -> wait: let's size dynamically!
  (void)T1;
  std::vector<double> tz(size_t(SXY) * SXY * SB * NC, 0.0);
  for (int tx = 0; tx < SXY; ++tx) {
    for (int ty = 0; ty <= lb_max + lc - tx; ++ty) {
      for (int v = 0; v <= lb_max; ++v) {
        const int vmax = std::min(lc, lb_max + lc - tx - ty - v);
        double *dst = &tz[((size_t(tx) * SXY + ty) * SB + v) * NC];
        for (int kz = 0; kz <= lc; ++kz) {
          double s = 0.0;
          const int vp_hi = std::min(kz, vmax);
          for (int vp = (kz & 1); vp <= vp_hi; vp += 2) {
            const double c = (vp & 1) ? -Ec[kz * NC + vp] : Ec[kz * NC + vp];
            s += c * R[(tx * SR + ty) * SR + (v + vp)];
          }
          dst[kz] = s;
        }
      }
    }
  }
  // Step 2: contract u' (y) -> T2[tx][u][v][ky_kz], for ky + kz <= lc
  const int nkyz = (lc + 1) * (lc + 2) / 2;
  std::vector<double> ty_buf(size_t(SXY) * SB * SB * nkyz, 0.0);
  // Map (ky, kz) -> linear index in 0..nkyz-1: ky*(lc+1) - ky*(ky-1)/2 + kz
  auto yz_idx = [&](int ky, int kz) { return ky * (2 * lc + 3 - ky) / 2 + kz; };
  for (int tx = 0; tx < SXY; ++tx) {
    for (int u = 0; u <= lb_max; ++u) {
      for (int v = 0; v <= lb_max - u; ++v) {
        double *dst = &ty_buf[((size_t(tx) * SB + u) * SB + v) * nkyz];
        for (int ky = 0; ky <= lc; ++ky) {
          const int up_hi = std::min(ky, lb_max + lc - tx - u - v);
          for (int up = (ky & 1); up <= up_hi; up += 2) {
            const double cy = (up & 1) ? -Ec[ky * NC + up] : Ec[ky * NC + up];
            const double *src = &tz[((size_t(tx) * SXY + (u + up)) * SB + v) * NC];
            for (int kz = 0; kz <= lc - ky; ++kz)
              dst[yz_idx(ky, kz)] += cy * src[kz];
          }
        }
      }
    }
  }
  // Step 3: contract t' (x) -> W[(t*SB + u)*SB + v][cc]
  std::memset(W, 0, size_t(SB) * SB * SB * ncc * sizeof(double));
  const auto &cp = ctab().p[lc];
  for (int t = 0; t <= lb_max; ++t) {
    for (int u = 0; u <= lb_max - t; ++u) {
      for (int v = 0; v <= lb_max - t - u; ++v) {
        double *dst = &W[((size_t(t) * SB + u) * SB + v) * ncc];
        for (int cc = 0; cc < ncc; ++cc) {
          const int kx = cp[cc].x, ky = cp[cc].y, kz = cp[cc].z;
          const int yzi = yz_idx(ky, kz);
          double s = 0.0;
          for (int tp = (kx & 1); tp <= kx; tp += 2) {
            const double cx = (tp & 1) ? -Ec[kx * NC + tp] : Ec[kx * NC + tp];
            s += cx * ty_buf[((size_t(t + tp) * SB + u) * SB + v) * nkyz + yzi];
          }
          dst[cc] = s;
        }
      }
    }
  }
}

// Contract bra 1D Hermite arrays (ex, ey, ez) with W[t, u, v, cc] -> out[ca, cb, cc] (+=).
// ex[ax, bx, t], ey[ay, by, u], ez[az, bz, v], each with stride NT = ex_nt, NB = lb + 1.
void contract_bra_3c(int la, int lb, int lb_max, int ncc, const double *ex, const double *ey,
                     const double *ez, int ex_nt, int ex_nb, const double *W, double *out) {
  const int SB = lb_max + 1;
  const int nca = ncart_sh(la), ncb = ncart_sh(lb);
  const auto &cpa = ctab().p[la];
  const auto &cpb = ctab().p[lb];
  // Step 1: contract v with ez[az, bz, v] -> Az[t][u][az_bz][cc]
  // Only need (az, bz) in [0..la] x [0..lb]
  const int nab_1d = (la + 1) * (lb + 1);
  std::vector<double> tz(size_t(SB) * SB * nab_1d * ncc, 0.0);
  for (int t = 0; t <= lb_max; ++t) {
    for (int u = 0; u <= lb_max - t; ++u) {
      for (int az = 0; az <= la; ++az) {
        for (int bz = 0; bz <= lb; ++bz) {
          const int ab = az * (lb + 1) + bz;
          const double *ez_row = &ez[(az * ex_nb + bz) * ex_nt];
          const int vmax = std::min(lb_max - t - u, ex_nt - 1);
          double *dst = &tz[((size_t(t) * SB + u) * nab_1d + ab) * ncc];
          for (int v = 0; v <= vmax; ++v) {
            const double c = ez_row[v];
            if (c == 0.0)
              continue;
            const double *w = &W[((size_t(t) * SB + u) * SB + v) * ncc];
            for (int cc = 0; cc < ncc; ++cc)
              dst[cc] += c * w[cc];
          }
        }
      }
    }
  }
  // Step 2: contract u with ey[ay, by, u] for pairs with ay+az<=la, by+bz<=lb -> Ay[t][ayz][byz][cc]
  const int nyz_a = (la + 1) * (la + 2) / 2;
  const int nyz_b = (lb + 1) * (lb + 2) / 2;
  auto yz_a = [&](int y, int z) { return y * (2 * la + 3 - y) / 2 + z; };
  auto yz_b = [&](int y, int z) { return y * (2 * lb + 3 - y) / 2 + z; };
  std::vector<double> ty(size_t(SB) * nyz_a * nyz_b * ncc, 0.0);
  for (int t = 0; t <= lb_max; ++t) {
    const int umax = std::min(lb_max - t, ex_nt - 1);
    for (int ay = 0; ay <= la; ++ay) {
      for (int by = 0; by <= lb; ++by) {
        const double *ey_row = &ey[(ay * ex_nb + by) * ex_nt];
        for (int u = 0; u <= umax; ++u) {
          const double c = ey_row[u];
          if (c == 0.0)
            continue;
          for (int az = 0; az <= la - ay; ++az) {
            const int ya = yz_a(ay, az);
            for (int bz = 0; bz <= lb - by; ++bz) {
              const int yb = yz_b(by, bz);
              const int ab = az * (lb + 1) + bz;
              const double *src = &tz[((size_t(t) * SB + u) * nab_1d + ab) * ncc];
              double *dst = &ty[((size_t(t) * nyz_a + ya) * nyz_b + yb) * ncc];
              for (int cc = 0; cc < ncc; ++cc)
                dst[cc] += c * src[cc];
            }
          }
        }
      }
    }
  }
  // Step 3: contract t with ex[ax, bx, t] -> out[(ca * ncb + cb) * ncc + cc]
  const int tmax = std::min(lb_max, ex_nt - 1);
  for (int ca = 0; ca < nca; ++ca) {
    const int ax = cpa[ca].x, ay = cpa[ca].y, az = cpa[ca].z;
    const int ya = yz_a(ay, az);
    for (int cb = 0; cb < ncb; ++cb) {
      const int bx = cpb[cb].x, by = cpb[cb].y, bz = cpb[cb].z;
      const int yb = yz_b(by, bz);
      const double *ex_row = &ex[(ax * ex_nb + bx) * ex_nt];
      double *dst = &out[(ca * ncb + cb) * ncc];
      for (int t = 0; t <= tmax; ++t) {
        const double c = ex_row[t];
        if (c == 0.0)
          continue;
        const double *src = &ty[((size_t(t) * nyz_a + ya) * nyz_b + yb) * ncc];
        for (int cc = 0; cc < ncc; ++cc)
          dst[cc] += c * src[cc];
      }
    }
  }
}

// Compute 4c shell quartet (sa sb | sc sd) into column-major out[nfa, nfb, nfc, nfd]
// (index ((fd*nfc + fc)*nfb + fb)*nfa + fa).
void eval_eri_quartet(const Shell &sa, const Shell &sb, const Shell &sc, const Shell &sd, bool pa,
                      bool pb, bool pc, bool pd, double omega, double *out) {
  const int la = sa.l, lb = sb.l, lc = sc.l, ld = sd.l;
  const int lab = la + lb, lcd = lc + ld, L = lab + lcd;
  const int nca = ncart_sh(la), ncb = ncart_sh(lb), ncc = ncart_sh(lc), ncd = ncart_sh(ld);
  const int ncd_tot = ncc * ncd;
  const int SB = lab + 1, SR = L + 1;
  const int nfa = nbf_sh(la, pa), nfb = nbf_sh(lb, pb), nfc = nbf_sh(lc, pc), nfd = nbf_sh(ld, pd);

  double AB2 = 0.0, CD2 = 0.0;
  for (int d = 0; d < 3; ++d) {
    const double dab = sa.center[d] - sb.center[d];
    const double dcd = sc.center[d] - sd.center[d];
    AB2 += dab * dab;
    CD2 += dcd * dcd;
  }

  struct PrimPair {
    double p, pref, P[3], PA[3], PB[3];
    double Ex[5 * 5 * 9], Ey[5 * 5 * 9], Ez[5 * 5 * 9];
  };
  std::vector<PrimPair> bra, ket;
  for (size_t i = 0; i < sa.exponents.size(); ++i)
    for (size_t j = 0; j < sb.exponents.size(); ++j) {
      const double a = sa.exponents[i], b = sb.exponents[j], p = a + b, ip = 1.0 / p;
      const double mu = a * b * ip * AB2;
      if (mu > 42.0)
        continue;
      const double K = sa.coefficients[i] * sb.coefficients[j] * std::exp(-mu);
      if (std::abs(K) < 1e-18)
        continue;
      PrimPair pp;
      pp.p = p;
      pp.pref = kTwoPi52 * ip * K;
      for (int d = 0; d < 3; ++d) {
        pp.P[d] = (a * sa.center[d] + b * sb.center[d]) * ip;
        pp.PA[d] = pp.P[d] - sa.center[d];
        pp.PB[d] = pp.P[d] - sb.center[d];
      }
      compute_e1d(la, lb, 0.5 * ip, pp.PA[0], pp.PB[0], pp.Ex);
      compute_e1d(la, lb, 0.5 * ip, pp.PA[1], pp.PB[1], pp.Ey);
      compute_e1d(la, lb, 0.5 * ip, pp.PA[2], pp.PB[2], pp.Ez);
      bra.push_back(pp);
    }
  for (size_t i = 0; i < sc.exponents.size(); ++i)
    for (size_t j = 0; j < sd.exponents.size(); ++j) {
      const double c = sc.exponents[i], d_ = sd.exponents[j], q = c + d_, iq = 1.0 / q;
      const double mu = c * d_ * iq * CD2;
      if (mu > 42.0)
        continue;
      const double K = sc.coefficients[i] * sd.coefficients[j] * std::exp(-mu);
      if (std::abs(K) < 1e-18)
        continue;
      PrimPair pp;
      pp.p = q;
      pp.pref = iq * K;
      for (int d = 0; d < 3; ++d) {
        pp.P[d] = (c * sc.center[d] + d_ * sd.center[d]) * iq;
        pp.PA[d] = pp.P[d] - sc.center[d];
        pp.PB[d] = pp.P[d] - sd.center[d];
      }
      compute_e1d(lc, ld, 0.5 * iq, pp.PA[0], pp.PB[0], pp.Ex);
      compute_e1d(lc, ld, 0.5 * iq, pp.PA[1], pp.PB[1], pp.Ey);
      compute_e1d(lc, ld, 0.5 * iq, pp.PA[2], pp.PB[2], pp.Ez);
      // Absorb (-1)^{t'} into ket E arrays once per ket primitive pair!
      const int NT = lcd + 1;
      for (int k = 0; k < (lc + 1) * (ld + 1); ++k)
        for (int t = 1; t < NT; t += 2) {
          pp.Ex[k * NT + t] = -pp.Ex[k * NT + t];
          pp.Ey[k * NT + t] = -pp.Ey[k * NT + t];
          pp.Ez[k * NT + t] = -pp.Ez[k * NT + t];
        }
      ket.push_back(pp);
    }
  if (bra.empty() || ket.empty()) {
    std::memset(out, 0, size_t(nfa) * nfb * nfc * nfd * sizeof(double));
    return;
  }

  std::vector<double> cart(size_t(nca) * ncb * ncd_tot, 0.0);
  std::vector<double> R(size_t(SR) * SR * SR), Rscr(size_t(SR) * SR * SR);
  std::vector<double> W(size_t(SB) * SB * SB * ncd_tot);
  const int ncd_1d = (lc + 1) * (ld + 1);
  const int nyz_c = (lc + 1) * (lc + 2) / 2;
  const int nyz_d = (ld + 1) * (ld + 2) / 2;
  auto yz_c = [&](int y, int z) { return y * (2 * lc + 3 - y) / 2 + z; };
  auto yz_d = [&](int y, int z) { return y * (2 * ld + 3 - y) / 2 + z; };
  const int SXY = lab + lcd + 1;
  std::vector<double> kz_buf(size_t(SXY) * SXY * SB * ncd_1d);
  std::vector<double> ky_buf(size_t(SXY) * SB * SB * nyz_c * nyz_d);
  const auto &cpc = ctab().p[lc];
  const auto &cpd = ctab().p[ld];
  const int NT_ket = lcd + 1;

  for (const auto &bp : bra) {
    std::fill(W.begin(), W.end(), 0.0);
    for (const auto &kp : ket) {
      const double alpha = bp.p * kp.p / (bp.p + kp.p);
      const double pref = bp.pref * kp.pref / std::sqrt(bp.p + kp.p);
      hermite_r(L, alpha, pref, bp.P[0] - kp.P[0], bp.P[1] - kp.P[1], bp.P[2] - kp.P[2], omega,
                R.data(), Rscr.data());
      // Step 1 (z): contract v' -> kz_buf[tx][ty][v][cz* (ld+1) + dz]
      std::fill(kz_buf.begin(), kz_buf.end(), 0.0);
      for (int tx = 0; tx <= L; ++tx) {
        for (int ty = 0; ty <= L - tx; ++ty) {
          for (int v = 0; v <= lab; ++v) {
            const int vp_hi = std::min(lcd, L - tx - ty - v);
            if (vp_hi < 0)
              continue;
            double *dst = &kz_buf[((size_t(tx) * SXY + ty) * SB + v) * ncd_1d];
            for (int cz = 0; cz <= lc; ++cz)
              for (int dz = 0; dz <= ld; ++dz) {
                const int cdz = cz * (ld + 1) + dz;
                const double *ez_row = &kp.Ez[cdz * NT_ket];
                const int vm = std::min(cz + dz, vp_hi);
                double s = 0.0;
                for (int vp = 0; vp <= vm; ++vp)
                  s += ez_row[vp] * R[(tx * SR + ty) * SR + (v + vp)];
                dst[cdz] = s;
              }
          }
        }
      }
      // Step 2 (y): contract u' -> ky_buf[tx][u][v][yc][yd]
      std::fill(ky_buf.begin(), ky_buf.end(), 0.0);
      for (int tx = 0; tx <= L; ++tx) {
        for (int u = 0; u <= lab; ++u) {
          for (int v = 0; v <= lab - u; ++v) {
            const int up_hi = std::min(lcd, L - tx - u - v);
            for (int cy = 0; cy <= lc; ++cy)
              for (int dy = 0; dy <= ld; ++dy) {
                const double *ey_row = &kp.Ey[(cy * (ld + 1) + dy) * NT_ket];
                const int um = std::min(cy + dy, up_hi);
                for (int up = 0; up <= um; ++up) {
                  const double w_y = ey_row[up];
                  if (w_y == 0.0)
                    continue;
                  const double *src = &kz_buf[((size_t(tx) * SXY + (u + up)) * SB + v) * ncd_1d];
                  for (int cz = 0; cz <= lc - cy; ++cz) {
                    const int yc = yz_c(cy, cz);
                    for (int dz = 0; dz <= ld - dy; ++dz) {
                      const int yd = yz_d(dy, dz);
                      ky_buf[(((size_t(tx) * SB + u) * SB + v) * nyz_c + yc) * nyz_d + yd] +=
                          w_y * src[cz * (ld + 1) + dz];
                    }
                  }
                }
              }
          }
        }
      }
      // Step 3 (x): contract t' -> W[t][u][v][cc * ncd + cd]
      for (int t = 0; t <= lab; ++t) {
        for (int u = 0; u <= lab - t; ++u) {
          for (int v = 0; v <= lab - t - u; ++v) {
            double *dst = &W[((size_t(t) * SB + u) * SB + v) * ncd_tot];
            for (int cc = 0; cc < ncc; ++cc) {
              const int cx = cpc[cc].x, yc = yz_c(cpc[cc].y, cpc[cc].z);
              for (int cd = 0; cd < ncd; ++cd) {
                const int dx = cpd[cd].x, yd = yz_d(cpd[cd].y, cpd[cd].z);
                const double *ex_row = &kp.Ex[(cx * (ld + 1) + dx) * NT_ket];
                const int tm = cx + dx;
                double s = 0.0;
                for (int tp = 0; tp <= tm; ++tp)
                  s += ex_row[tp] *
                       ky_buf[(((size_t(t + tp) * SB + u) * SB + v) * nyz_c + yc) * nyz_d + yd];
                dst[cc * ncd + cd] += s;
              }
            }
          }
        }
      }
    }
    // Contract bra E_ab with W[t, u, v, cc*ncd + cd] -> cart[ca, cb, cc, cd]
    contract_bra_3c(la, lb, lab, ncd_tot, bp.Ex, bp.Ey, bp.Ez, lab + 1, lb + 1, W.data(),
                    cart.data());
  }

  transform_4d_colmajor(la, lb, lc, ld, pa, pb, pc, pd, cart.data(), out);
}

void add_hess_3x3(double *H, int n3, int A, int B, const double blk[3][3], bool transp) {
  for (int x = 0; x < 3; ++x)
    for (int y = 0; y < 3; ++y)
      H[(3 * B + y) * n3 + (3 * A + x)] += transp ? blk[y][x] : blk[x][y];
}

void add_op_centre_hess_host(double *H, int n3, int M, int N, int C, const double MM[3][3],
                             const double NN[3][3], const double MN[3][3]) {
  add_hess_3x3(H, n3, M, M, MM, false);
  add_hess_3x3(H, n3, N, N, NN, false);
  add_hess_3x3(H, n3, M, N, MN, false);
  add_hess_3x3(H, n3, N, M, MN, true);
  if (C >= 0) {
    double MC[3][3], NC[3][3], CC[3][3];
    for (int x = 0; x < 3; ++x)
      for (int y = 0; y < 3; ++y) {
        MC[x][y] = -(MM[x][y] + MN[x][y]);
        NC[x][y] = -(NN[x][y] + MN[y][x]);
        CC[x][y] = MM[x][y] + NN[x][y] + MN[x][y] + MN[y][x];
      }
    add_hess_3x3(H, n3, M, C, MC, false);
    add_hess_3x3(H, n3, C, M, MC, true);
    add_hess_3x3(H, n3, N, C, NC, false);
    add_hess_3x3(H, n3, C, N, NC, true);
    add_hess_3x3(H, n3, C, C, CC, false);
  }
}

using HostDynPolicy =
    Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace, Kokkos::Schedule<Kokkos::Dynamic>>;

} // namespace

// ---------------------------------------------------------------------------
// 1. Two-centre Coulomb nabla: out(p, q, d) = (nabla_d P | Q) = -d/dR_{P,d} (P|Q)
// ---------------------------------------------------------------------------
void md_coulomb_2c_nabla(const std::vector<Shell> &aux, bool pure, double *out, double omega) {
  const BasisMeta bm(aux, pure);
  const int n = bm.nbf, nsh = bm.nsh;
  const size_t nn = size_t(n) * n;
  std::memset(out, 0, 3 * nn * sizeof(double));
  if (nsh == 0)
    return;

  Kokkos::parallel_for(
      "kint::md::2c_nabla", HostDynPolicy(0, nsh), [&](const int sp) {
        const auto &P = aux[sp];
        const int lp = P.l, ncp = ncart_sh(lp), nfp = nbf_sh(lp, pure);
        const int fp0 = bm.first_bf[sp];
        double Ep[7 * 7], Eq[7 * 7];
        for (int sq = 0; sq < nsh; ++sq) {
          const auto &Q = aux[sq];
          const double X = P.center[0] - Q.center[0];
          const double Y = P.center[1] - Q.center[1];
          const double Z = P.center[2] - Q.center[2];
          const int lq = Q.l, ncq = ncart_sh(lq), nfq = nbf_sh(lq, pure);
          const int fq0 = bm.first_bf[sq];
          const int L = lp + lq + 1;
          const int SR = L + 1;
          std::vector<double> R(size_t(SR) * SR * SR), Rscr(size_t(SR) * SR * SR);
          std::vector<double> W(size_t(lp + 2) * (lp + 2) * (lp + 2) * ncq);
          double cart[3][28 * 28] = {};
          const auto &cpp = ctab().p[lp];
          for (size_t ip = 0; ip < P.exponents.size(); ++ip) {
            const double a = P.exponents[ip], ca = P.coefficients[ip];
            compute_e1c(lp, 0.5 / a, Ep);
            for (size_t iq = 0; iq < Q.exponents.size(); ++iq) {
              const double b = Q.exponents[iq], cb = Q.coefficients[iq];
              const double alpha = a * b / (a + b);
              const double pref = kTwoPi52 * ca * cb / (a * b * std::sqrt(a + b));
              hermite_r(L, alpha, pref, X, Y, Z, omega, R.data(), Rscr.data());
              compute_e1c(lq, 0.5 / b, Eq);
              contract_ket_1c(lp + 1, lq, Eq, R.data(), SR, W.data());
              const int SB = lp + 2;
              const int NP = lp + 1;
              for (int cp = 0; cp < ncp; ++cp) {
                const int px = cpp[cp].x, py = cpp[cp].y, pz = cpp[cp].z;
                for (int tx = (px & 1); tx <= px; tx += 2) {
                  const double ex = Ep[px * NP + tx];
                  for (int ty = (py & 1); ty <= py; ty += 2) {
                    const double exy = ex * Ep[py * NP + ty];
                    for (int tz = (pz & 1); tz <= pz; tz += 2) {
                      const double exyz = exy * Ep[pz * NP + tz];
                      const double *wx = &W[((size_t(tx + 1) * SB + ty) * SB + tz) * ncq];
                      const double *wy = &W[((size_t(tx) * SB + (ty + 1)) * SB + tz) * ncq];
                      const double *wz = &W[((size_t(tx) * SB + ty) * SB + (tz + 1)) * ncq];
                      for (int cq = 0; cq < ncq; ++cq) {
                        // int2c2e_ip1 = (nabla P | Q) = - d/dR_P (P | Q)
                        cart[0][cp * ncq + cq] -= exyz * wx[cq];
                        cart[1][cp * ncq + cq] -= exyz * wy[cq];
                        cart[2][cp * ncq + cq] -= exyz * wz[cq];
                      }
                    }
                  }
                }
              }
            }
          }
          double blk[28 * 28];
          for (int d = 0; d < 3; ++d) {
            transform_2d(lp, lq, pure, pure, cart[d], blk);
            for (int j = 0; j < nfq; ++j)
              for (int i = 0; i < nfp; ++i)
                out[size_t(d) * nn + size_t(fq0 + j) * n + (fp0 + i)] = blk[i * nfq + j];
          }
        }
      });
  Kokkos::fence();
}

// ---------------------------------------------------------------------------
// 2. Two-centre Coulomb Hessian: H = sum_{P,Q} M_{PQ} d^2(P|Q)/(dX dY)
// ---------------------------------------------------------------------------
void md_coulomb_2c_hessian(const std::vector<Shell> &aux, bool pure, const double *M,
                           const std::vector<int> &shell_atom, int natom, double *H, double omega) {
  const BasisMeta bm(aux, pure);
  const int n = bm.nbf, nsh = bm.nsh, n3 = 3 * natom;
  std::memset(H, 0, size_t(n3) * n3 * sizeof(double));
  if (nsh == 0 || natom == 0)
    return;

  struct Pair {
    int p, q;
  };
  std::vector<Pair> pairs;
  for (int p = 0; p < nsh; ++p)
    for (int q = 0; q < p; ++q)
      if (shell_atom[p] != shell_atom[q])
        pairs.push_back({p, q});

  const int nthr = host_max_threads();
  std::vector<std::vector<double>> H_loc(nthr, std::vector<double>(size_t(n3) * n3, 0.0));

  Kokkos::parallel_for(
      "kint::md::2c_hess", HostDynPolicy(0, pairs.size()), [&](const size_t idx) {
        const int tid = host_thread_id();
        double *Ht = H_loc[tid].data();
        const int sp = pairs[idx].p, sq = pairs[idx].q;
        const int A = shell_atom[sp], B = shell_atom[sq];
        const auto &P = aux[sp], &Q = aux[sq];
        const int lp = P.l, lq = Q.l;
        const int ncp = ncart_sh(lp), ncq = ncart_sh(lq);
        const int nfp = nbf_sh(lp, pure), nfq = nbf_sh(lq, pure);
        const int fp0 = bm.first_bf[sp], fq0 = bm.first_bf[sq];

        // Symmetric M block (sp, sq) -> Cartesian, factor 2 for both (P, Q) and (Q, P)
        double m_sph[28 * 28], m_cart[28 * 28];
        for (int i = 0; i < nfp; ++i)
          for (int j = 0; j < nfq; ++j)
            m_sph[i * nfq + j] =
                M[size_t(fq0 + j) * n + (fp0 + i)] + M[size_t(fp0 + i) * n + (fq0 + j)];
        transform_2d_adj(lp, lq, pure, pure, m_sph, m_cart);

        const double X = P.center[0] - Q.center[0];
        const double Y = P.center[1] - Q.center[1];
        const double Z = P.center[2] - Q.center[2];
        const int L = lp + lq + 2, SR = L + 1, SB = lp + 3, NP = lp + 1;
        std::vector<double> R(size_t(SR) * SR * SR), Rscr(size_t(SR) * SR * SR);
        std::vector<double> W(size_t(SB) * SB * SB * ncq);
        double Ep[7 * 7], Eq[7 * 7];
        const auto &cpp = ctab().p[lp];
        constexpr int dx[6] = {2, 1, 1, 0, 0, 0};
        constexpr int dy[6] = {0, 1, 0, 2, 1, 0};
        constexpr int dz[6] = {0, 0, 1, 0, 1, 2};
        double s6[6] = {};
        for (size_t ip = 0; ip < P.exponents.size(); ++ip) {
          const double a = P.exponents[ip], ca = P.coefficients[ip];
          compute_e1c(lp, 0.5 / a, Ep);
          for (size_t iq = 0; iq < Q.exponents.size(); ++iq) {
            const double b = Q.exponents[iq], cb = Q.coefficients[iq];
            const double alpha = a * b / (a + b);
            const double pref = kTwoPi52 * ca * cb / (a * b * std::sqrt(a + b));
            hermite_r(L, alpha, pref, X, Y, Z, omega, R.data(), Rscr.data());
            compute_e1c(lq, 0.5 / b, Eq);
            contract_ket_1c(lp + 2, lq, Eq, R.data(), SR, W.data());
            for (int cp = 0; cp < ncp; ++cp) {
              const int px = cpp[cp].x, py = cpp[cp].y, pz = cpp[cp].z;
              for (int tx = (px & 1); tx <= px; tx += 2) {
                const double ex = Ep[px * NP + tx];
                for (int ty = (py & 1); ty <= py; ty += 2) {
                  const double exy = ex * Ep[py * NP + ty];
                  for (int tz = (pz & 1); tz <= pz; tz += 2) {
                    const double exyz = exy * Ep[pz * NP + tz];
                    for (int k = 0; k < 6; ++k) {
                      const double *w =
                          &W[((size_t(tx + dx[k]) * SB + (ty + dy[k])) * SB + (tz + dz[k])) * ncq];
                      double acc = 0.0;
                      for (int cq = 0; cq < ncq; ++cq)
                        acc += m_cart[cp * ncq + cq] * w[cq];
                      s6[k] += exyz * acc;
                    }
                  }
                }
              }
            }
          }
        }
        const double S[3][3] = {{s6[0], s6[1], s6[2]},
                                {s6[1], s6[3], s6[4]},
                                {s6[2], s6[4], s6[5]}};
        double negS[3][3];
        for (int x = 0; x < 3; ++x)
          for (int y = 0; y < 3; ++y)
            negS[x][y] = -S[x][y];
        add_hess_3x3(Ht, n3, A, A, S, false);
        add_hess_3x3(Ht, n3, B, B, S, false);
        add_hess_3x3(Ht, n3, A, B, negS, false);
        add_hess_3x3(Ht, n3, B, A, negS, true);
      });
  Kokkos::fence();
  for (int t = 0; t < nthr; ++t)
    for (size_t i = 0; i < size_t(n3) * n3; ++i)
      H[i] += H_loc[t][i];
}

// ---------------------------------------------------------------------------
// 3. Three-centre RI-J derivative terms:
//    G_out(P, 3*A+x) = sum_{ab} D_{ab} d(ab|P)/dR_{A,x}   [naux, 3*natom]
//    F_out(a, b, 3*A+x) = 2 sum_P d_P d(ab|P)/dR_{A,x}    [nbf, nbf, 3*natom]
// ---------------------------------------------------------------------------
void md_coulomb_3c_rij_deriv(const std::vector<Shell> &ao, bool ao_pure,
                             const std::vector<Shell> &aux, bool aux_pure, const double *D,
                             const double *d, const std::vector<int> &ao_atom,
                             const std::vector<int> &aux_atom, int natom, double *G_out,
                             double *F_out, double omega) {
  const BasisMeta bm_ao(ao, ao_pure), bm_aux(aux, aux_pure);
  const int n = bm_ao.nbf, naux = bm_aux.nbf, n3 = 3 * natom;
  const int nsh_ao = bm_ao.nsh, nsh_aux = bm_aux.nsh;
  if (G_out)
    std::memset(G_out, 0, size_t(naux) * n3 * sizeof(double));
  if (F_out)
    std::memset(F_out, 0, size_t(n) * n * n3 * sizeof(double));
  if (nsh_ao == 0 || nsh_aux == 0 || natom == 0)
    return;

  struct Pair {
    int a, b;
  };
  std::vector<Pair> pairs;
  for (int a = 0; a < nsh_ao; ++a)
    for (int b = 0; b <= a; ++b)
      pairs.push_back({a, b});

  const int nthr = host_max_threads();
  std::vector<std::vector<double>> G_loc;
  if (G_out)
    G_loc.assign(nthr, std::vector<double>(size_t(naux) * n3, 0.0));

  // Precompute Cartesian-transformed aux vector d_cart per aux shell if F_out requested.
  std::vector<std::array<double, 28>> d_aux_cart;
  if (F_out) {
    d_aux_cart.resize(nsh_aux);
    for (int r = 0; r < nsh_aux; ++r) {
      const int lr = aux[r].l, f0 = bm_aux.first_bf[r];
      sph_adj(lr, aux_pure, d + f0, 1, d_aux_cart[r].data(), 1);
    }
  }

  Kokkos::parallel_for(
      "kint::md::3c_rij_deriv", HostDynPolicy(0, pairs.size()), [&](const size_t ip) {
        const int tid = host_thread_id();
        const int sa = pairs[ip].a, sb = pairs[ip].b;
        const int A = ao_atom[sa], B = ao_atom[sb];
        const auto &shA = ao[sa], &shB = ao[sb];
        const int la = shA.l, lb = shB.l, lab1 = la + lb + 1;
        const int nca = ncart_sh(la), ncb = ncart_sh(lb);
        const int nfa = nbf_sh(la, ao_pure), nfb = nbf_sh(lb, ao_pure);
        const int fa0 = bm_ao.first_bf[sa], fb0 = bm_ao.first_bf[sb];
        const double deg = (sa == sb) ? 1.0 : 2.0;

        double AB2 = 0.0;
        for (int k = 0; k < 3; ++k) {
          const double t = shA.center[k] - shB.center[k];
          AB2 += t * t;
        }
        struct BP {
          double p, pref, P[3];
          E1dDerivs ex, ey, ez;
        };
        std::vector<BP> bprims;
        for (size_t i = 0; i < shA.exponents.size(); ++i)
          for (size_t j = 0; j < shB.exponents.size(); ++j) {
            const double a = shA.exponents[i], b = shB.exponents[j], p = a + b, inv_p = 1.0 / p;
            const double mu = a * b * inv_p * AB2;
            if (mu > 42.0)
              continue;
            const double K = shA.coefficients[i] * shB.coefficients[j] * std::exp(-mu);
            if (std::abs(K) < 1e-18)
              continue;
            BP bp;
            bp.p = p;
            bp.pref = kTwoPi52 * inv_p * K;
            for (int k = 0; k < 3; ++k)
              bp.P[k] = (a * shA.center[k] + b * shB.center[k]) * inv_p;
            bp.ex.build(la, lb, 1, a, b, bp.P[0] - shA.center[0], bp.P[0] - shB.center[0]);
            bp.ey.build(la, lb, 1, a, b, bp.P[1] - shA.center[1], bp.P[1] - shB.center[1]);
            bp.ez.build(la, lb, 1, a, b, bp.P[2] - shA.center[2], bp.P[2] - shB.center[2]);
            bprims.push_back(bp);
          }
        if (bprims.empty())
          return;

        double D_cart[15 * 15] = {};
        if (G_out) {
          double D_sph[15 * 15];
          for (int i = 0; i < nfa; ++i)
            for (int j = 0; j < nfb; ++j)
              D_sph[i * nfb + j] = deg * D[size_t(fb0 + j) * n + (fa0 + i)];
          transform_2d_adj(la, lb, ao_pure, ao_pure, D_sph, D_cart);
        }

        // Per-pair F_out accumulators (disjoint (fa0, fb0) blocks across pairs -> no races!)
        std::vector<double> F_cart_pair;
        if (F_out)
          F_cart_pair.assign(size_t(n3) * nca * ncb, 0.0);

        const int SB = lab1 + 1;
        double Ec[7 * 7];
        for (int sr = 0; sr < nsh_aux; ++sr) {
          const int C = aux_atom[sr];
          if (A == B && B == C)
            continue;
          const auto &shC = aux[sr];
          const int lc = shC.l, ncc = ncart_sh(lc), nfc = nbf_sh(lc, aux_pure);
          const int fc0 = bm_aux.first_bf[sr];
          const int L = lab1 + lc, SR = L + 1;
          std::vector<double> R(size_t(SR) * SR * SR), Rscr(size_t(SR) * SR * SR);
          std::vector<double> W(size_t(SB) * SB * SB * ncc), W1(W.size());
          std::vector<double> dA[3], dB[3];
          for (int k = 0; k < 3; ++k) {
            dA[k].assign(size_t(nca) * ncb * ncc, 0.0);
            dB[k].assign(size_t(nca) * ncb * ncc, 0.0);
          }
          for (const auto &bp : bprims) {
            std::fill(W.begin(), W.end(), 0.0);
            const double X = bp.P[0] - shC.center[0];
            const double Y = bp.P[1] - shC.center[1];
            const double Z = bp.P[2] - shC.center[2];
            for (size_t ic = 0; ic < shC.exponents.size(); ++ic) {
              const double g = shC.exponents[ic], cg = shC.coefficients[ic];
              const double alpha = bp.p * g / (bp.p + g);
              const double pref = bp.pref * cg / (g * std::sqrt(bp.p + g));
              hermite_r(L, alpha, pref, X, Y, Z, omega, R.data(), Rscr.data());
              compute_e1c(lc, 0.5 / g, Ec);
              contract_ket_1c(lab1, lc, Ec, R.data(), SR, W1.data());
              for (size_t k = 0; k < W.size(); ++k)
                W[k] += W1[k];
            }
            // Extract E0 on [0..la][0..lb][0..lab1] with stride lb+1, NT=lab1+1
            double ex0[5 * 5 * 13], ey0[5 * 5 * 13], ez0[5 * 5 * 13];
            const int NT = bp.ex.NT;
            for (int i = 0; i <= la; ++i)
              for (int j = 0; j <= lb; ++j)
                for (int t = 0; t < NT; ++t) {
                  const int idx = (i * (lb + 1) + j) * NT + t;
                  ex0[idx] = bp.ex.e0(i, j, t);
                  ey0[idx] = bp.ey.e0(i, j, t);
                  ez0[idx] = bp.ez.e0(i, j, t);
                }
            contract_bra_3c(la, lb, lab1, ncc, bp.ex.EA1, ey0, ez0, NT, lb + 1, W.data(),
                            dA[0].data());
            contract_bra_3c(la, lb, lab1, ncc, ex0, bp.ey.EA1, ez0, NT, lb + 1, W.data(),
                            dA[1].data());
            contract_bra_3c(la, lb, lab1, ncc, ex0, ey0, bp.ez.EA1, NT, lb + 1, W.data(),
                            dA[2].data());
            contract_bra_3c(la, lb, lab1, ncc, bp.ex.EB1, ey0, ez0, NT, lb + 1, W.data(),
                            dB[0].data());
            contract_bra_3c(la, lb, lab1, ncc, ex0, bp.ey.EB1, ez0, NT, lb + 1, W.data(),
                            dB[1].data());
            contract_bra_3c(la, lb, lab1, ncc, ex0, ey0, bp.ez.EB1, NT, lb + 1, W.data(),
                            dB[2].data());
          }

          if (G_out) {
            double *Gt = G_loc[tid].data();
            for (int x = 0; x < 3; ++x) {
              double gA_c[28] = {}, gB_c[28] = {};
              for (int ab = 0; ab < nca * ncb; ++ab) {
                const double dv = D_cart[ab];
                const double *pa = &dA[x][size_t(ab) * ncc];
                const double *pb = &dB[x][size_t(ab) * ncc];
                for (int cc = 0; cc < ncc; ++cc) {
                  gA_c[cc] += dv * pa[cc];
                  gB_c[cc] += dv * pb[cc];
                }
              }
              double gA_s[28], gB_s[28];
              sph_fwd(lc, aux_pure, gA_c, 1, gA_s, 1);
              sph_fwd(lc, aux_pure, gB_c, 1, gB_s, 1);
              for (int r = 0; r < nfc; ++r) {
                Gt[size_t(3 * A + x) * naux + (fc0 + r)] += gA_s[r];
                Gt[size_t(3 * B + x) * naux + (fc0 + r)] += gB_s[r];
                Gt[size_t(3 * C + x) * naux + (fc0 + r)] -= gA_s[r] + gB_s[r];
              }
            }
          }
          if (F_out) {
            const double *dc = d_aux_cart[sr].data();
            for (int x = 0; x < 3; ++x) {
              double *fA = &F_cart_pair[size_t(3 * A + x) * nca * ncb];
              double *fB = &F_cart_pair[size_t(3 * B + x) * nca * ncb];
              double *fC = &F_cart_pair[size_t(3 * C + x) * nca * ncb];
              for (int ab = 0; ab < nca * ncb; ++ab) {
                const double *pa = &dA[x][size_t(ab) * ncc];
                const double *pb = &dB[x][size_t(ab) * ncc];
                double va = 0.0, vb = 0.0;
                for (int cc = 0; cc < ncc; ++cc) {
                  va += dc[cc] * pa[cc];
                  vb += dc[cc] * pb[cc];
                }
                fA[ab] += 2.0 * va;
                fB[ab] += 2.0 * vb;
                fC[ab] -= 2.0 * (va + vb);
              }
            }
          }
        }
        if (F_out) {
          const size_t nn = size_t(n) * n;
          double blk[15 * 15];
          for (int X = 0; X < n3; ++X) {
            const double *fc = &F_cart_pair[size_t(X) * nca * ncb];
            bool nz = false;
            for (int ab = 0; ab < nca * ncb; ++ab)
              if (fc[ab] != 0.0) {
                nz = true;
                break;
              }
            if (!nz)
              continue;
            transform_2d(la, lb, ao_pure, ao_pure, fc, blk);
            double *outX = F_out + size_t(X) * nn;
            for (int i = 0; i < nfa; ++i)
              for (int j = 0; j < nfb; ++j) {
                const double v = blk[i * nfb + j];
                outX[size_t(fb0 + j) * n + (fa0 + i)] = v;
                if (sa != sb)
                  outX[size_t(fa0 + i) * n + (fb0 + j)] = v;
              }
          }
        }
      });
  Kokkos::fence();
  if (G_out) {
    for (int t = 0; t < nthr; ++t)
      for (size_t i = 0; i < size_t(naux) * n3; ++i)
        G_out[i] += G_loc[t][i];
  }
}

// ---------------------------------------------------------------------------
// 4. Three-centre RI-K half-transform derivative for atom A:
//    B_out(mu, i + nocc * P, x) = sum_nu (d/dR_{A,x} (mu nu | P)) C(nu, i)
//    [nbf, nocc * naux, 3] column-major.
// ---------------------------------------------------------------------------
void md_coulomb_3c_rik_half_deriv(const std::vector<Shell> &ao, bool ao_pure,
                                  const std::vector<Shell> &aux, bool aux_pure, const double *C,
                                  int nocc, int atom_A, const std::vector<int> &ao_atom,
                                  const std::vector<int> &aux_atom, double *B_out, double omega) {
  const BasisMeta bm_ao(ao, ao_pure), bm_aux(aux, aux_pure);
  const int n = bm_ao.nbf, naux = bm_aux.nbf;
  const int nsh_ao = bm_ao.nsh, nsh_aux = bm_aux.nsh;
  const size_t slice = size_t(n) * nocc * naux;
  std::memset(B_out, 0, 3 * slice * sizeof(double));
  if (nsh_ao == 0 || nsh_aux == 0 || nocc == 0)
    return;

  struct Pair {
    int a, b;
  };
  std::vector<Pair> pairs;
  for (int a = 0; a < nsh_ao; ++a)
    for (int b = 0; b <= a; ++b)
      pairs.push_back({a, b});

  // Parallelize over aux shells sr -> each aux shell owns disjoint columns [fc0*nocc .. (fc0+nfc)*nocc)
  Kokkos::parallel_for(
      "kint::md::3c_rik_half_deriv", HostDynPolicy(0, nsh_aux), [&](const int sr) {
        const auto &shC = aux[sr];
        const int lc = shC.l, ncc = ncart_sh(lc), nfc = nbf_sh(lc, aux_pure);
        const int fc0 = bm_aux.first_bf[sr];
        const bool onC = (aux_atom[sr] == atom_A);
        double Ec[7 * 7];
        for (const auto &pr : pairs) {
          const int sa = pr.a, sb = pr.b;
          const bool onA = (ao_atom[sa] == atom_A), onB = (ao_atom[sb] == atom_A);
          if (onA == onC && onB == onC)
            continue; // all on A or none on A
          const auto &shA = ao[sa], &shB = ao[sb];
          const int la = shA.l, lb = shB.l, lab1 = la + lb + 1;
          const int nca = ncart_sh(la), ncb = ncart_sh(lb);
          const int nfa = nbf_sh(la, ao_pure), nfb = nbf_sh(lb, ao_pure);
          const int fa0 = bm_ao.first_bf[sa], fb0 = bm_ao.first_bf[sb];
          double AB2 = 0.0;
          for (int k = 0; k < 3; ++k) {
            const double t = shA.center[k] - shB.center[k];
            AB2 += t * t;
          }
          const int L = lab1 + lc, SR = L + 1, SB = lab1 + 1;
          std::vector<double> R(size_t(SR) * SR * SR), Rscr(size_t(SR) * SR * SR);
          std::vector<double> W(size_t(SB) * SB * SB * ncc), W1(W.size());
          std::vector<double> dTot[3];
          for (int k = 0; k < 3; ++k)
            dTot[k].assign(size_t(nca) * ncb * ncc, 0.0);

          // Coefficient of d/dA and d/dB in d/dR_A:
          // d/dR_A = (onA ? 1 : 0) d/dA + (onB ? 1 : 0) d/dB + (onC ? -1 : 0) (d/dA + d/dB)
          const double cA = (onA ? 1.0 : 0.0) - (onC ? 1.0 : 0.0);
          const double cB = (onB ? 1.0 : 0.0) - (onC ? 1.0 : 0.0);

          for (size_t i = 0; i < shA.exponents.size(); ++i)
            for (size_t j = 0; j < shB.exponents.size(); ++j) {
              const double a = shA.exponents[i], b = shB.exponents[j], p = a + b, inv_p = 1.0 / p;
              const double mu = a * b * inv_p * AB2;
              if (mu > 42.0)
                continue;
              const double K = shA.coefficients[i] * shB.coefficients[j] * std::exp(-mu);
              if (std::abs(K) < 1e-18)
                continue;
              const double pref_ab = kTwoPi52 * inv_p * K;
              double P[3];
              for (int k = 0; k < 3; ++k)
                P[k] = (a * shA.center[k] + b * shB.center[k]) * inv_p;
              std::fill(W.begin(), W.end(), 0.0);
              const double X = P[0] - shC.center[0];
              const double Y = P[1] - shC.center[1];
              const double Z = P[2] - shC.center[2];
              for (size_t ic = 0; ic < shC.exponents.size(); ++ic) {
                const double g = shC.exponents[ic], cg = shC.coefficients[ic];
                const double alpha = p * g / (p + g);
                const double pref = pref_ab * cg / (g * std::sqrt(p + g));
                hermite_r(L, alpha, pref, X, Y, Z, omega, R.data(), Rscr.data());
                compute_e1c(lc, 0.5 / g, Ec);
                contract_ket_1c(lab1, lc, Ec, R.data(), SR, W1.data());
                for (size_t k = 0; k < W.size(); ++k)
                  W[k] += W1[k];
              }
              E1dDerivs ex, ey, ez;
              ex.build(la, lb, 1, a, b, P[0] - shA.center[0], P[0] - shB.center[0]);
              ey.build(la, lb, 1, a, b, P[1] - shA.center[1], P[1] - shB.center[1]);
              ez.build(la, lb, 1, a, b, P[2] - shA.center[2], P[2] - shB.center[2]);
              const int NT = ex.NT;
              double ex0[5 * 5 * 13], ey0[5 * 5 * 13], ez0[5 * 5 * 13];
              double edx[5 * 5 * 13], edy[5 * 5 * 13], edz[5 * 5 * 13];
              for (int ii = 0; ii <= la; ++ii)
                for (int jj = 0; jj <= lb; ++jj)
                  for (int t = 0; t < NT; ++t) {
                    const int idx = (ii * (lb + 1) + jj) * NT + t;
                    ex0[idx] = ex.e0(ii, jj, t);
                    ey0[idx] = ey.e0(ii, jj, t);
                    ez0[idx] = ez.e0(ii, jj, t);
                    edx[idx] = cA * ex.EA1[idx] + cB * ex.EB1[idx];
                    edy[idx] = cA * ey.EA1[idx] + cB * ey.EB1[idx];
                    edz[idx] = cA * ez.EA1[idx] + cB * ez.EB1[idx];
                  }
              contract_bra_3c(la, lb, lab1, ncc, edx, ey0, ez0, NT, lb + 1, W.data(),
                              dTot[0].data());
              contract_bra_3c(la, lb, lab1, ncc, ex0, edy, ez0, NT, lb + 1, W.data(),
                              dTot[1].data());
              contract_bra_3c(la, lb, lab1, ncc, ex0, ey0, edz, NT, lb + 1, W.data(),
                              dTot[2].data());
            }

          // Transform and contract into B_out
          double blk[15 * 15 * 28];
          for (int x = 0; x < 3; ++x) {
            transform_3d_colmajor(la, lb, lc, ao_pure, aux_pure, dTot[x].data(), blk);
            double *Bx = B_out + size_t(x) * slice;
            for (int r = 0; r < nfc; ++r) {
              const double *J = blk + size_t(r) * nfa * nfb; // [nfa, nfb] col-major
              const size_t col0 = size_t(nocc) * (fc0 + r);
              // B_x(fa0 + ia, col0 + io) += sum_ib J(ia, ib) * C(fb0 + ib, io)
              for (int io = 0; io < nocc; ++io) {
                double *dst_a = Bx + (col0 + io) * n + fa0;
                const double *c_b = C + size_t(io) * n + fb0;
                for (int ib = 0; ib < nfb; ++ib) {
                  const double cb = c_b[ib];
                  const double *Jcol = J + ib * nfa;
                  for (int ia = 0; ia < nfa; ++ia)
                    dst_a[ia] += Jcol[ia] * cb;
                }
                if (sa != sb) {
                  double *dst_b = Bx + (col0 + io) * n + fb0;
                  const double *c_a = C + size_t(io) * n + fa0;
                  for (int ib = 0; ib < nfb; ++ib) {
                    double acc = 0.0;
                    const double *Jcol = J + ib * nfa;
                    for (int ia = 0; ia < nfa; ++ia)
                      acc += Jcol[ia] * c_a[ia];
                    dst_b[ib] += acc;
                  }
                }
              }
            }
          }
        }
      });
  Kokkos::fence();
}

// ---------------------------------------------------------------------------
// 5. Three-centre Coulomb Hessian: H = sum_{ab,P} W(a,b,P) d^2(ab|P)/(dX dY)
//    Either general G [nbf, nbf, naux] or separable D_sep [nbf, nbf] * d_sep [naux].
// ---------------------------------------------------------------------------
void md_coulomb_3c_hessian(const std::vector<Shell> &ao, bool ao_pure,
                           const std::vector<Shell> &aux, bool aux_pure, const double *G,
                           const double *D_sep, const double *d_sep,
                           const std::vector<int> &ao_atom, const std::vector<int> &aux_atom,
                           int natom, double *H, double omega) {
  const BasisMeta bm_ao(ao, ao_pure), bm_aux(aux, aux_pure);
  const int n = bm_ao.nbf, n3 = 3 * natom;
  const int nsh_ao = bm_ao.nsh, nsh_aux = bm_aux.nsh;
  std::memset(H, 0, size_t(n3) * n3 * sizeof(double));
  if (nsh_ao == 0 || nsh_aux == 0 || natom == 0)
    return;

  struct Pair {
    int a, b;
  };
  std::vector<Pair> pairs;
  for (int a = 0; a < nsh_ao; ++a)
    for (int b = 0; b <= a; ++b)
      pairs.push_back({a, b});

  std::vector<std::array<double, 28>> d_aux_cart;
  if (D_sep && d_sep) {
    d_aux_cart.resize(nsh_aux);
    for (int r = 0; r < nsh_aux; ++r)
      sph_adj(aux[r].l, aux_pure, d_sep + bm_aux.first_bf[r], 1, d_aux_cart[r].data(), 1);
  }

  const int nthr = host_max_threads();
  std::vector<std::vector<double>> H_loc(nthr, std::vector<double>(size_t(n3) * n3, 0.0));

  Kokkos::parallel_for(
      "kint::md::3c_hess", HostDynPolicy(0, pairs.size()), [&](const size_t ip) {
        const int tid = host_thread_id();
        double *Ht = H_loc[tid].data();
        const int sa = pairs[ip].a, sb = pairs[ip].b;
        const int A = ao_atom[sa], B = ao_atom[sb];
        const auto &shA = ao[sa], &shB = ao[sb];
        const int la = shA.l, lb = shB.l, lab2 = la + lb + 2;
        const int nca = ncart_sh(la), ncb = ncart_sh(lb);
        const int nfa = nbf_sh(la, ao_pure), nfb = nbf_sh(lb, ao_pure);
        const int fa0 = bm_ao.first_bf[sa], fb0 = bm_ao.first_bf[sb];
        const double deg = (sa == sb) ? 1.0 : 2.0;

        double AB2 = 0.0;
        for (int k = 0; k < 3; ++k) {
          const double t = shA.center[k] - shB.center[k];
          AB2 += t * t;
        }
        struct BP {
          double p, pref, P[3];
          E1dDerivs ex, ey, ez;
        };
        std::vector<BP> bprims;
        for (size_t i = 0; i < shA.exponents.size(); ++i)
          for (size_t j = 0; j < shB.exponents.size(); ++j) {
            const double a = shA.exponents[i], b = shB.exponents[j], p = a + b, inv_p = 1.0 / p;
            const double mu = a * b * inv_p * AB2;
            if (mu > 42.0)
              continue;
            const double K = shA.coefficients[i] * shB.coefficients[j] * std::exp(-mu);
            if (std::abs(K) < 1e-18)
              continue;
            BP bp;
            bp.p = p;
            bp.pref = kTwoPi52 * inv_p * K;
            for (int k = 0; k < 3; ++k)
              bp.P[k] = (a * shA.center[k] + b * shB.center[k]) * inv_p;
            bp.ex.build(la, lb, 2, a, b, bp.P[0] - shA.center[0], bp.P[0] - shB.center[0]);
            bp.ey.build(la, lb, 2, a, b, bp.P[1] - shA.center[1], bp.P[1] - shB.center[1]);
            bp.ez.build(la, lb, 2, a, b, bp.P[2] - shA.center[2], bp.P[2] - shB.center[2]);
            bprims.push_back(bp);
          }
        if (bprims.empty())
          return;

        double D_cart[15 * 15] = {};
        if (D_sep) {
          double D_sph[15 * 15];
          for (int i = 0; i < nfa; ++i)
            for (int j = 0; j < nfb; ++j)
              D_sph[i * nfb + j] = deg * D_sep[size_t(fb0 + j) * n + (fa0 + i)];
          transform_2d_adj(la, lb, ao_pure, ao_pure, D_sph, D_cart);
        }

        const int SB = lab2 + 1;
        const size_t nn = size_t(n) * n;
        double Ec[7 * 7];
        for (int sr = 0; sr < nsh_aux; ++sr) {
          const int C = aux_atom[sr];
          if (A == B && B == C)
            continue;
          const auto &shC = aux[sr];
          const int lc = shC.l, ncc = ncart_sh(lc), nfc = nbf_sh(lc, aux_pure);
          const int fc0 = bm_aux.first_bf[sr];

          // Build Cartesian weights W_cart[ca*ncb + cb][cc]
          std::vector<double> W_cart(size_t(nca) * ncb * ncc, 0.0);
          if (D_sep && d_sep) {
            const double *dc = d_aux_cart[sr].data();
            for (int ab = 0; ab < nca * ncb; ++ab)
              for (int cc = 0; cc < ncc; ++cc)
                W_cart[size_t(ab) * ncc + cc] = D_cart[ab] * dc[cc];
          } else {
            // Adjoint transform G(fa0.., fb0.., fc0..) from [nfa, nfb, nfc] -> [nca, ncb, ncc]
            std::vector<double> t1(size_t(nca) * ncb * nfc);
            double gs[15 * 15], gc[15 * 15];
            for (int r = 0; r < nfc; ++r) {
              const double *Gr = G + size_t(fc0 + r) * nn;
              for (int i = 0; i < nfa; ++i)
                for (int j = 0; j < nfb; ++j)
                  gs[i * nfb + j] =
                      (sa == sb)
                          ? Gr[size_t(fb0 + j) * n + (fa0 + i)]
                          : (Gr[size_t(fb0 + j) * n + (fa0 + i)] +
                             Gr[size_t(fa0 + i) * n + (fb0 + j)]);
              transform_2d_adj(la, lb, ao_pure, ao_pure, gs, gc);
              for (int ab = 0; ab < nca * ncb; ++ab)
                t1[size_t(ab) * nfc + r] = gc[ab];
            }
            for (int ab = 0; ab < nca * ncb; ++ab)
              sph_adj(lc, aux_pure, t1.data() + size_t(ab) * nfc, 1,
                      W_cart.data() + size_t(ab) * ncc, 1);
          }

          const int L = lab2 + lc, SR = L + 1;
          std::vector<double> R(size_t(SR) * SR * SR), Rscr(size_t(SR) * SR * SR);
          std::vector<double> W(size_t(SB) * SB * SB * ncc), W1(W.size());
          // Contract W_cart with all 2nd-derivative bra Hermite combinations -> AA(6), BB(6), AB(9)
          double AA[3][3] = {}, BB[3][3] = {}, AB[3][3] = {};
          std::vector<double> tmp_c(size_t(nca) * ncb * ncc);

          auto eval_dot = [&](const double *ex, const double *ey, const double *ez, int NT) {
            std::fill(tmp_c.begin(), tmp_c.end(), 0.0);
            contract_bra_3c(la, lb, lab2, ncc, ex, ey, ez, NT, lb + 1, W.data(), tmp_c.data());
            double s = 0.0;
            for (size_t k = 0; k < tmp_c.size(); ++k)
              s += W_cart[k] * tmp_c[k];
            return s;
          };

          for (const auto &bp : bprims) {
            std::fill(W.begin(), W.end(), 0.0);
            const double X = bp.P[0] - shC.center[0];
            const double Y = bp.P[1] - shC.center[1];
            const double Z = bp.P[2] - shC.center[2];
            for (size_t ic = 0; ic < shC.exponents.size(); ++ic) {
              const double g = shC.exponents[ic], cg = shC.coefficients[ic];
              const double alpha = bp.p * g / (bp.p + g);
              const double pref = bp.pref * cg / (g * std::sqrt(bp.p + g));
              hermite_r(L, alpha, pref, X, Y, Z, omega, R.data(), Rscr.data());
              compute_e1c(lc, 0.5 / g, Ec);
              contract_ket_1c(lab2, lc, Ec, R.data(), SR, W1.data());
              for (size_t k = 0; k < W.size(); ++k)
                W[k] += W1[k];
            }
            const int NT = bp.ex.NT;
            double e0[3][5 * 5 * 13];
            for (int i = 0; i <= la; ++i)
              for (int j = 0; j <= lb; ++j)
                for (int t = 0; t < NT; ++t) {
                  const int idx = (i * (lb + 1) + j) * NT + t;
                  e0[0][idx] = bp.ex.e0(i, j, t);
                  e0[1][idx] = bp.ey.e0(i, j, t);
                  e0[2][idx] = bp.ez.e0(i, j, t);
                }
            const double *a1[3] = {bp.ex.EA1, bp.ey.EA1, bp.ez.EA1};
            const double *b1[3] = {bp.ex.EB1, bp.ey.EB1, bp.ez.EB1};
            const double *a2[3] = {bp.ex.EA2, bp.ey.EA2, bp.ez.EA2};
            const double *b2[3] = {bp.ex.EB2, bp.ey.EB2, bp.ez.EB2};
            const double *ab[3] = {bp.ex.EAB, bp.ey.EAB, bp.ez.EAB};
            // AA (symmetric 3x3), BB (symmetric 3x3), AB (general 3x3)
            for (int x = 0; x < 3; ++x) {
              const double *ax[3] = {e0[0], e0[1], e0[2]};
              ax[x] = a2[x];
              AA[x][x] += eval_dot(ax[0], ax[1], ax[2], NT);
              const double *bx[3] = {e0[0], e0[1], e0[2]};
              bx[x] = b2[x];
              BB[x][x] += eval_dot(bx[0], bx[1], bx[2], NT);
              const double *abx[3] = {e0[0], e0[1], e0[2]};
              abx[x] = ab[x];
              AB[x][x] += eval_dot(abx[0], abx[1], abx[2], NT);
              for (int y = x + 1; y < 3; ++y) {
                const double *axy[3] = {e0[0], e0[1], e0[2]};
                axy[x] = a1[x];
                axy[y] = a1[y];
                const double vaa = eval_dot(axy[0], axy[1], axy[2], NT);
                AA[x][y] += vaa;
                AA[y][x] += vaa;

                const double *bxy[3] = {e0[0], e0[1], e0[2]};
                bxy[x] = b1[x];
                bxy[y] = b1[y];
                const double vbb = eval_dot(bxy[0], bxy[1], bxy[2], NT);
                BB[x][y] += vbb;
                BB[y][x] += vbb;

                const double *abxy[3] = {e0[0], e0[1], e0[2]};
                abxy[x] = a1[x];
                abxy[y] = b1[y];
                AB[x][y] += eval_dot(abxy[0], abxy[1], abxy[2], NT);

                const double *abyx[3] = {e0[0], e0[1], e0[2]};
                abyx[y] = a1[y];
                abyx[x] = b1[x];
                AB[y][x] += eval_dot(abyx[0], abyx[1], abyx[2], NT);
              }
            }
          }
          add_op_centre_hess_host(Ht, n3, A, B, C, AA, BB, AB);
        }
      });
  Kokkos::fence();
  for (int t = 0; t < nthr; ++t)
    for (size_t i = 0; i < size_t(n3) * n3; ++i)
      H[i] += H_loc[t][i];
}

// ---------------------------------------------------------------------------
// 6. Schwarz matrix S(p, q) = max_{i in p, j in q} sqrt(|(ij|ij)|)
// ---------------------------------------------------------------------------
void md_schwarz(const std::vector<Shell> &ao, bool pure, double *S, double omega) {
  const int nsh = int(ao.size());
  std::memset(S, 0, size_t(nsh) * nsh * sizeof(double));
  struct Pair {
    int p, q;
  };
  std::vector<Pair> pairs;
  for (int p = 0; p < nsh; ++p)
    for (int q = 0; q <= p; ++q)
      pairs.push_back({p, q});
  Kokkos::parallel_for(
      "kint::md::schwarz", HostDynPolicy(0, pairs.size()), [&](const size_t idx) {
        const int p = pairs[idx].p, q = pairs[idx].q;
        const int np = nbf_sh(ao[p].l, pure), nq = nbf_sh(ao[q].l, pure);
        std::vector<double> buf(size_t(np) * nq * np * nq);
        eval_eri_quartet(ao[p], ao[q], ao[p], ao[q], pure, pure, pure, pure, omega, buf.data());
        double mx = 0.0;
        const int npq = np * nq;
        for (int k = 0; k < npq; ++k)
          mx = std::max(mx, std::abs(buf[size_t(k) * npq + k]));
        const double val = std::sqrt(mx);
        S[size_t(q) * nsh + p] = val;
        S[size_t(p) * nsh + q] = val;
      });
  Kokkos::fence();
}

// ---------------------------------------------------------------------------
// 7. Packed 4c ERIs A(P, Q) = (mu nu | lam sig), P = b*(b+1)/2 + a (a <= b)
// ---------------------------------------------------------------------------
void md_four_center_packed(const std::vector<Shell> &ao, bool pure, double *A, double threshold,
                           double omega) {
  const BasisMeta bm(ao, pure);
  const int n = bm.nbf, nsh = bm.nsh;
  const size_t npair = size_t(n) * (n + 1) / 2;
  std::memset(A, 0, npair * npair * sizeof(double));
  if (nsh == 0)
    return;

  std::vector<double> Qmat(size_t(nsh) * nsh);
  md_schwarz(ao, pure, Qmat.data(), omega);
  struct Pair {
    int p, q;
    double Q;
  };
  std::vector<Pair> pairs;
  for (int p = 0; p < nsh; ++p)
    for (int q = 0; q <= p; ++q) {
      const double qp = Qmat[size_t(q) * nsh + p];
      if (qp >= threshold)
        pairs.push_back({p, q, qp});
    }
  auto pack = [](size_t a, size_t b) {
    return (a <= b) ? (b * (b + 1) / 2 + a) : (a * (a + 1) / 2 + b);
  };
  Kokkos::parallel_for(
      "kint::md::4c_packed", HostDynPolicy(0, pairs.size()), [&](const size_t ij) {
        const int p = pairs[ij].p, q = pairs[ij].q;
        const double Qij = pairs[ij].Q;
        const int np = nbf_sh(ao[p].l, pure), nq = nbf_sh(ao[q].l, pure);
        const int fp = bm.first_bf[p], fq = bm.first_bf[q];
        std::vector<double> buf;
        for (size_t kl = 0; kl <= ij; ++kl) {
          if (Qij * pairs[kl].Q < threshold)
            continue;
          const int r = pairs[kl].p, s = pairs[kl].q;
          const int nr = nbf_sh(ao[r].l, pure), ns = nbf_sh(ao[s].l, pure);
          const int fr = bm.first_bf[r], fs = bm.first_bf[s];
          buf.resize(size_t(np) * nq * nr * ns);
          eval_eri_quartet(ao[p], ao[q], ao[r], ao[s], pure, pure, pure, pure, omega, buf.data());
          size_t idx = 0;
          for (int i3 = 0; i3 < ns; ++i3)
            for (int i2 = 0; i2 < nr; ++i2) {
              const size_t Qidx = pack(fr + i2, fs + i3);
              for (int i1 = 0; i1 < nq; ++i1)
                for (int i0 = 0; i0 < np; ++i0, ++idx) {
                  const double v = buf[idx];
                  if (std::abs(v) > threshold) {
                    const size_t Pidx = pack(fp + i0, fq + i1);
                    A[Qidx * npair + Pidx] = v;
                    A[Pidx * npair + Qidx] = v;
                  }
                }
            }
        }
      });
  Kokkos::fence();
}

// ---------------------------------------------------------------------------
// 8. Full 4c tensor T(i0, i1, i2, i3) [n, n, n, n] column-major
// ---------------------------------------------------------------------------
void md_four_center_tensor(const std::vector<Shell> &ao, bool pure, double *T, double threshold,
                           double omega) {
  const BasisMeta bm(ao, pure);
  const size_t n = size_t(bm.nbf);
  const int nsh = bm.nsh;
  std::memset(T, 0, n * n * n * n * sizeof(double));
  if (nsh == 0)
    return;

  std::vector<double> Qmat(size_t(nsh) * nsh);
  md_schwarz(ao, pure, Qmat.data(), omega);
  struct Pair {
    int p, q;
    double Q;
  };
  std::vector<Pair> pairs;
  for (int p = 0; p < nsh; ++p)
    for (int q = 0; q <= p; ++q) {
      const double qp = Qmat[size_t(q) * nsh + p];
      if (qp >= threshold)
        pairs.push_back({p, q, qp});
    }
  auto put = [&](size_t a, size_t b, size_t c, size_t d, double v) {
    T[((d * n + c) * n + b) * n + a] = v;
  };
  Kokkos::parallel_for(
      "kint::md::4c_tensor", HostDynPolicy(0, pairs.size()), [&](const size_t ij) {
        const int p = pairs[ij].p, q = pairs[ij].q;
        const double Qij = pairs[ij].Q;
        const int np = nbf_sh(ao[p].l, pure), nq = nbf_sh(ao[q].l, pure);
        const int fp = bm.first_bf[p], fq = bm.first_bf[q];
        std::vector<double> buf;
        for (size_t kl = 0; kl <= ij; ++kl) {
          if (Qij * pairs[kl].Q < threshold)
            continue;
          const int r = pairs[kl].p, s = pairs[kl].q;
          const int nr = nbf_sh(ao[r].l, pure), ns = nbf_sh(ao[s].l, pure);
          const int fr = bm.first_bf[r], fs = bm.first_bf[s];
          buf.resize(size_t(np) * nq * nr * ns);
          eval_eri_quartet(ao[p], ao[q], ao[r], ao[s], pure, pure, pure, pure, omega, buf.data());
          size_t idx = 0;
          for (int i3 = 0; i3 < ns; ++i3)
            for (int i2 = 0; i2 < nr; ++i2)
              for (int i1 = 0; i1 < nq; ++i1)
                for (int i0 = 0; i0 < np; ++i0, ++idx) {
                  const double v = buf[idx];
                  if (std::abs(v) <= threshold)
                    continue;
                  const size_t a = fp + i0, b = fq + i1, c = fr + i2, d = fs + i3;
                  put(a, b, c, d, v);
                  put(b, a, c, d, v);
                  put(a, b, d, c, v);
                  put(b, a, d, c, v);
                  put(c, d, a, b, v);
                  put(d, c, a, b, v);
                  put(c, d, b, a, v);
                  put(d, c, b, a, v);
                }
        }
      });
  Kokkos::fence();
}

// ---------------------------------------------------------------------------
// 9. AO-direct first-quarter MO transform: H(i, nu, rho, sig) = sum_mu C(mu, i) (mu nu | rho sig)
//    [nblk, n, n, n] column-major.
// ---------------------------------------------------------------------------
void md_ao_direct_half_transform(const std::vector<Shell> &ao, bool pure, const double *C, int nblk,
                                 double *H, double threshold, double omega) {
  const BasisMeta bm(ao, pure);
  const size_t n = size_t(bm.nbf), nb = size_t(nblk);
  const int nsh = bm.nsh;
  const size_t htot = nb * n * n * n;
  std::memset(H, 0, htot * sizeof(double));
  if (nsh == 0 || nblk == 0)
    return;

  std::vector<double> Qmat(size_t(nsh) * nsh);
  md_schwarz(ao, pure, Qmat.data(), omega);
  struct Pair {
    int p, q;
    double Q;
  };
  std::vector<Pair> pairs;
  for (int p = 0; p < nsh; ++p)
    for (int q = 0; q <= p; ++q) {
      const double qp = Qmat[size_t(q) * nsh + p];
      if (qp >= threshold)
        pairs.push_back({p, q, qp});
    }

  const int nthr = host_max_threads();
  std::vector<std::vector<double>> H_loc(nthr, std::vector<double>(htot, 0.0));

  Kokkos::parallel_for(
      "kint::md::4c_half", HostDynPolicy(0, pairs.size()), [&](const size_t ij) {
        const int tid = host_thread_id();
        double *Ht = H_loc[tid].data();
        const int p = pairs[ij].p, q = pairs[ij].q;
        const double Qij = pairs[ij].Q;
        const int np = nbf_sh(ao[p].l, pure), nq = nbf_sh(ao[q].l, pure);
        const int fp = bm.first_bf[p], fq = bm.first_bf[q];
        const bool pq = (p != q);
        std::vector<double> buf;
        auto add = [&](size_t bn, size_t cn, size_t dn, size_t a, double val) {
          double *dst = Ht + ((dn * n + cn) * n + bn) * nb;
          for (size_t i = 0; i < nb; ++i)
            dst[i] += C[i * n + a] * val;
        };
        for (size_t kl = 0; kl <= ij; ++kl) {
          if (Qij * pairs[kl].Q < threshold)
            continue;
          const int r = pairs[kl].p, s = pairs[kl].q;
          const int nr = nbf_sh(ao[r].l, pure), ns = nbf_sh(ao[s].l, pure);
          const int fr = bm.first_bf[r], fs = bm.first_bf[s];
          const bool rs = (r != s);
          const bool braket = !(p == r && q == s);
          buf.resize(size_t(np) * nq * nr * ns);
          eval_eri_quartet(ao[p], ao[q], ao[r], ao[s], pure, pure, pure, pure, omega, buf.data());
          size_t idx = 0;
          for (int i3 = 0; i3 < ns; ++i3) {
            const size_t sig = fs + i3;
            for (int i2 = 0; i2 < nr; ++i2) {
              const size_t rho = fr + i2;
              for (int i1 = 0; i1 < nq; ++i1) {
                const size_t nu = fq + i1;
                for (int i0 = 0; i0 < np; ++i0, ++idx) {
                  const size_t mu = fp + i0;
                  const double val = buf[idx];
                  add(nu, rho, sig, mu, val);
                  if (pq)
                    add(mu, rho, sig, nu, val);
                  if (rs)
                    add(nu, sig, rho, mu, val);
                  if (pq && rs)
                    add(mu, sig, rho, nu, val);
                  if (braket) {
                    add(sig, mu, nu, rho, val);
                    if (rs)
                      add(rho, mu, nu, sig, val);
                    if (pq)
                      add(sig, nu, mu, rho, val);
                    if (pq && rs)
                      add(rho, nu, mu, sig, val);
                  }
                }
              }
            }
          }
        }
      });
  Kokkos::fence();
  for (int t = 0; t < nthr; ++t)
    for (size_t i = 0; i < htot; ++i)
      H[i] += H_loc[t][i];
}

// ---------------------------------------------------------------------------
// 10. Mixed-basis JK: G(p, q) = (with_coulomb ? 2 sum_{rs} (pq|rs) D_{rs} : 0)
//                                - sum_{rs} (pr|qs) D_{rs}
// ---------------------------------------------------------------------------
void md_mixed_basis_jk(const std::vector<Shell> &ao, bool ao_pure, const std::vector<Shell> &D_bs,
                       bool D_pure, const double *D, bool with_coulomb, double *G, double threshold,
                       double omega) {
  const BasisMeta bm_ao(ao, ao_pure), bm_D(D_bs, D_pure);
  const int n = bm_ao.nbf, nd = bm_D.nbf;
  const int nsh = bm_ao.nsh, nsh_d = bm_D.nsh;
  std::memset(G, 0, size_t(n) * n * sizeof(double));
  if (nsh == 0 || nsh_d == 0)
    return;

  std::vector<double> Dnorm(size_t(nsh_d) * nsh_d, 0.0);
  double Dmax = 0.0;
  for (int r = 0; r < nsh_d; ++r)
    for (int s = 0; s < nsh_d; ++s) {
      const int nr = nbf_sh(D_bs[r].l, D_pure), ns = nbf_sh(D_bs[s].l, D_pure);
      const int fr = bm_D.first_bf[r], fs = bm_D.first_bf[s];
      double mx = 0.0;
      for (int j = 0; j < ns; ++j)
        for (int i = 0; i < nr; ++i)
          mx = std::max(mx, std::abs(D[size_t(fs + j) * nd + (fr + i)]));
      Dnorm[size_t(s) * nsh_d + r] = mx;
      Dmax = std::max(Dmax, mx);
    }

  std::vector<double> Q12(size_t(nsh) * nsh), Q34(size_t(nsh_d) * nsh_d);
  md_schwarz(ao, ao_pure, Q12.data(), omega);
  md_schwarz(D_bs, D_pure, Q34.data(), omega);
  std::vector<double> Q13(size_t(nsh) * nsh_d, 0.0);
  Kokkos::parallel_for(
      "kint::md::mixed_q13", HostDynPolicy(0, size_t(nsh) * nsh_d), [&](const size_t idx) {
        const int p = int(idx / nsh_d), r = int(idx % nsh_d);
        const int np = nbf_sh(ao[p].l, ao_pure), nr = nbf_sh(D_bs[r].l, D_pure);
        std::vector<double> buf(size_t(np) * nr * np * nr);
        eval_eri_quartet(ao[p], D_bs[r], ao[p], D_bs[r], ao_pure, D_pure, ao_pure, D_pure, omega,
                         buf.data());
        double mx = 0.0;
        const int npr = np * nr;
        for (int k = 0; k < npr; ++k)
          mx = std::max(mx, std::abs(buf[size_t(k) * npr + k]));
        Q13[idx] = std::sqrt(mx);
      });
  Kokkos::fence();

  struct Pair {
    int p, q;
  };
  std::vector<Pair> pairs;
  for (int p = 0; p < nsh; ++p)
    for (int q = 0; q <= p; ++q)
      pairs.push_back({p, q});

  Kokkos::parallel_for(
      "kint::md::mixed_jk", HostDynPolicy(0, pairs.size()), [&](const size_t ij) {
        const int p = pairs[ij].p, q = pairs[ij].q;
        const int np = nbf_sh(ao[p].l, ao_pure), nq = nbf_sh(ao[q].l, ao_pure);
        const int fp = bm_ao.first_bf[p], fq = bm_ao.first_bf[q];
        const double q12 = Q12[size_t(q) * nsh + p];
        std::vector<double> Fblk(size_t(np) * nq, 0.0), buf;
        for (int r = 0; r < nsh_d; ++r) {
          const int nr = nbf_sh(D_bs[r].l, D_pure), fr = bm_D.first_bf[r];
          for (int s = 0; s < nsh_d; ++s) {
            const double dn = Dnorm[size_t(s) * nsh_d + r];
            if (dn < threshold)
              continue;
            const int ns = nbf_sh(D_bs[s].l, D_pure), fs = bm_D.first_bf[s];
            if (with_coulomb && r >= s && q12 * Q34[size_t(s) * nsh_d + r] * dn >= threshold) {
              const double deg = (r == s) ? 2.0 : 4.0;
              buf.resize(size_t(np) * nq * nr * ns);
              eval_eri_quartet(ao[p], ao[q], D_bs[r], D_bs[s], ao_pure, ao_pure, D_pure, D_pure,
                               omega, buf.data());
              size_t idx = 0;
              for (int i3 = 0; i3 < ns; ++i3)
                for (int i2 = 0; i2 < nr; ++i2) {
                  const double w = deg * D[size_t(fs + i3) * nd + (fr + i2)];
                  for (int i1 = 0; i1 < nq; ++i1)
                    for (int i0 = 0; i0 < np; ++i0, ++idx)
                      Fblk[i1 * np + i0] += w * buf[idx];
                }
            }
            if (Q13[size_t(p) * nsh_d + r] * Q13[size_t(q) * nsh_d + s] * dn >= threshold) {
              buf.resize(size_t(np) * nr * nq * ns);
              eval_eri_quartet(ao[p], D_bs[r], ao[q], D_bs[s], ao_pure, D_pure, ao_pure, D_pure,
                               omega, buf.data());
              size_t idx = 0;
              for (int i3 = 0; i3 < ns; ++i3)
                for (int i1 = 0; i1 < nq; ++i1)
                  for (int i2 = 0; i2 < nr; ++i2) {
                    const double dval = D[size_t(fs + i3) * nd + (fr + i2)];
                    for (int i0 = 0; i0 < np; ++i0, ++idx)
                      Fblk[i1 * np + i0] -= dval * buf[idx];
                  }
            }
          }
        }
        // Write symmetric block (disjoint across pairs)
        if (p == q) {
          for (int i = 0; i < np; ++i)
            for (int j = 0; j < nq; ++j)
              G[size_t(fq + j) * n + (fp + i)] = 0.5 * (Fblk[j * np + i] + Fblk[i * np + j]);
        } else {
          for (int i = 0; i < np; ++i)
            for (int j = 0; j < nq; ++j) {
              const double v = Fblk[j * np + i];
              G[size_t(fq + j) * n + (fp + i)] = v;
              G[size_t(fp + i) * n + (fq + j)] = v;
            }
        }
      });
  Kokkos::fence();
}

} // namespace kint::host::detail

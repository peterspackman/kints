#pragma once
#include "core/env.h"

// Kernels of XCPlan::hessian_terms (LDA K = 0, GGA K = 1 or meta-GGA K = 2;
// restricted, or POL: unrestricted), on a block of n points of
// one chunk with its nf functions, its local atoms (those of its functions
// and the points' parents) and their coordinates X = 3 A + a. Collocation
// X[q n + g + ldx f] (Collocation<DERIV>'s stacked layout), Yo = X C_o
// [q n + g + ldy o] for q < NY (1 or 4); per coordinate arrays are
// arr[g + n (k + K X)] for K components k per point.
//
// Unrestricted, C_o holds the alpha orbitals' columns then the beta ones'
// (orbital o of spin o >= na), each spin's density P^s = C^s C^s^T; every
// term is the restricted one per spin with P^s in place of P = 2 C_o C_o^T,
// (v_rho^s, V^s = 2 vs_ss grad rho^s + vs_ab grad rho^s') in place of
// (v_rho, 2 vs grad rho), and the spin kernel over (rho_a, rho_b, sigma_aa,
// sigma_ab, sigma_bb, tau_a, tau_b). Per point quantities: rho, tau, vrho
// and vtau [NS g + s], grad[3 (NS g + s) + d], sigma and vsigma [NG g + c].
namespace kint::detail::xc {

// Per point components: KD of the density's first derivatives D1 and their
// response coefficients (rho, grad rho, tau); KC of the potential's
// coefficients c0, cu (vr, grad, tau); KR of R and the rows' B ([phi; grad
// phi] rows); KL of the kernel terms; KP of the pair terms' rows.
// Unrestricted, D1, cX, c0 and cu carry the components per spin (k + KD s),
// and the kernel terms MU rows of the density variables then 3 per spin.
template <int K, bool POL = false> struct HessShape {
  static constexpr int NS = POL ? 2 : 1, NG = POL ? 3 : 1;
  static constexpr int KD = K == 0 ? 1 : K == 1 ? 4 : 5, KC = KD, KR = K == 0 ? 1 : 4,
                       KP = K == 2 ? 4 : 1;
  // the kernel's variables: (rho, sigma, tau) or (rho_s, sigma_c, tau_s)
  static constexpr int MU = POL ? (K == 0 ? 2 : K == 1 ? 5 : 7) : K + 1;
  static constexpr int KL = K == 0 ? MU : MU + 3 * NS;
  static constexpr int NH = MU * (MU + 1) / 2;
  // the occupation factor of P = occ C C^T
  static constexpr double occ = POL ? 1.0 : 2.0;
};

// spin of orbital o
template <bool POL> KINT_FN int spin_of(int o, int na) { return POL && o >= na ? 1 : 0; }

// V^s_d = 2 vs_ss grad_s + vs_ab grad_s' (restricted 2 vs grad)
template <bool POL>
KINT_FN double spin_V(const double *grad, const double *vsigma, int g, int s, int d) {
  if constexpr (POL) {
    const double *gr = grad + 6 * size_t(g);
    return 2.0 * vsigma[3 * size_t(g) + 2 * s] * gr[3 * s + d] +
           vsigma[3 * size_t(g) + 1] * gr[3 * (1 - s) + d];
  } else {
    return 2.0 * vsigma[g] * grad[3 * size_t(g) + d];
  }
}

// The density variables' first derivatives u from D1 (d: D1 at point g,
// stride n, spin s at k + KD s): restricted (rho, sigma, tau), unrestricted
// (rho_a, rho_b, sigma_aa, sigma_ab, sigma_bb, tau_a, tau_b)
template <int K, bool POL>
KINT_FN void density_vars(const double *d, int n, const double *gr, double *u) {
  constexpr int KD = HessShape<K, POL>::KD;
  if constexpr (!POL) {
    u[0] = d[0];
    if constexpr (K >= 1) {
      double s1 = 0;
      for (int i = 0; i < 3; ++i)
        s1 += 2.0 * gr[i] * d[size_t(1 + i) * n];
      u[1] = s1;
    }
    if constexpr (K == 2)
      u[2] = d[size_t(4) * n];
  } else {
    u[0] = d[0];
    u[1] = d[size_t(KD) * n];
    if constexpr (K >= 1) {
      double aa = 0, ab = 0, bb = 0;
      for (int i = 0; i < 3; ++i) {
        const double ga = d[size_t(1 + i) * n], gb = d[size_t(KD + 1 + i) * n];
        aa += 2.0 * gr[i] * ga;
        ab += gr[i] * gb + gr[3 + i] * ga;
        bb += 2.0 * gr[3 + i] * gb;
      }
      u[2] = aa;
      u[3] = ab;
      u[4] = bb;
    }
    if constexpr (K == 2) {
      u[5] = d[size_t(4) * n];
      u[6] = d[size_t(KD + 4) * n];
    }
  }
}

// v = H u for the packed upper triangle h of the kernel
template <int MU> KINT_FN void kernel_times(const double *h, const double *u, double *v) {
  for (int a = 0; a < MU; ++a)
    v[a] = 0.0;
  for (int a = 0, q = 0; a < MU; ++a)
    for (int b = a; b < MU; ++b, ++q) {
      v[a] += h[q] * u[b];
      if (b != a)
        v[b] += h[q] * u[a];
    }
}

KINT_FN constexpr int sym3(int i, int j) {
  return i <= j ? (i == 0 ? j : i == 1 ? 2 + j : 5) : (j == 0 ? i : j == 1 ? 2 + i : 5);
}
// the collocation component of d_i d_j d_k phi
KINT_FN constexpr int third_comp(int i, int j, int k) {
  int c[3] = {0, 0, 0};
  ++c[i];
  ++c[j];
  ++c[k];
  constexpr int A3[10][3] = {{3, 0, 0}, {2, 1, 0}, {2, 0, 1}, {1, 2, 0}, {1, 1, 1},
                             {1, 0, 2}, {0, 3, 0}, {0, 2, 1}, {0, 1, 2}, {0, 0, 3}};
  for (int h = 0; h < 10; ++h)
    if (A3[h][0] == c[0] && A3[h][1] == c[1] && A3[h][2] == c[2])
      return 10 + h;
  return -1;
}

// rho = occ sum_o Yo_0^2, grad rho = 2 occ sum_o Yo_0 Yo_d and tau = occ/2
// sum_o sum_d Yo_d^2, per spin
template <int K, bool POL = false> struct HessGround {
  const double *Yo;
  int ldy, n, no, na;
  double *rho, *sigma, *grad, *tau;
  KINT_FN void operator()(const int g) const {
    constexpr int NS = HessShape<K, POL>::NS;
    constexpr double occ = HessShape<K, POL>::occ;
    double r[NS] = {}, gr[NS][3] = {}, t[NS] = {};
#pragma unroll
    for (int s = 0; s < NS; ++s) {
      const int o0 = s == 0 ? 0 : na, o1 = POL && s == 0 ? na : no;
      for (int o = o0; o < o1; ++o) {
        const double *y = Yo + g + size_t(ldy) * o;
        r[s] += y[0] * y[0];
        if constexpr (K >= 1)
#pragma unroll
          for (int d = 0; d < 3; ++d) {
            const double yd = y[size_t(1 + d) * n];
            gr[s][d] += y[0] * yd;
            if constexpr (K == 2)
              t[s] += yd * yd;
          }
      }
    }
#pragma unroll
    for (int s = 0; s < NS; ++s) {
      rho[NS * g + s] = occ * r[s];
      if constexpr (K >= 1)
        for (int d = 0; d < 3; ++d)
          grad[3 * (NS * g + s) + d] = 2.0 * occ * gr[s][d];
      if constexpr (K == 2)
        tau[NS * g + s] = 0.5 * occ * t[s];
    }
    if constexpr (K >= 1) {
      const double *G = grad + 3 * NS * size_t(g);
      auto dot = [&](int a, int b) {
        return G[3 * a] * G[3 * b] + G[3 * a + 1] * G[3 * b + 1] + G[3 * a + 2] * G[3 * b + 2];
      };
      if constexpr (POL) {
        sigma[3 * g] = dot(0, 0);
        sigma[3 * g + 1] = dot(0, 1);
        sigma[3 * g + 2] = dot(1, 1);
      } else {
        sigma[g] = dot(0, 0);
      }
    }
  }
};

// The ground state's potential coefficients c0 (weighted) and cu (not), per
// spin [(q + KC s) n + g]: 1/2 v_rho^s, V^s_d (and 1/2 v_tau); the weight ws
// (0 where the density is below the threshold) and the integrand e = exc rho
// at the grid's own index.
template <int K, bool POL = false> struct HessCoef {
  const double *pts; // block's first
  const double *rho, *grad, *exc, *vrho, *vsigma, *vtau;
  const int *source; // block's first
  int n;
  double thr;
  double *c0, *cu, *ws, *e;
  KINT_FN void operator()(const int g) const {
    constexpr int NS = HessShape<K, POL>::NS, KC = HessShape<K, POL>::KC;
    const double w = pts[4 * g + 3];
    const double rt = POL ? rho[NS * g] + rho[NS * g + NS - 1] : rho[g];
    const bool live = rt >= thr && w != 0.0;
    const double wl = live ? w : 0.0;
    ws[g] = wl;
    if (e)
      e[source[g]] = live ? exc[g] * rt : 0.0;
    for (int s = 0; s < NS; ++s) {
      double *u = cu + size_t(KC) * s * n, *c = c0 + size_t(KC) * s * n;
      const double vr = live ? vrho[NS * g + s] : 0.0;
      u[g] = 0.5 * vr;
      c[g] = 0.5 * wl * vr;
      if constexpr (K >= 1)
        for (int d = 0; d < 3; ++d) {
          const double V = live ? spin_V<POL>(grad, vsigma, g, s, d) : 0.0;
          u[size_t(1 + d) * n + g] = V;
          c[size_t(1 + d) * n + g] = wl * V;
        }
      if constexpr (K == 2) {
        const double vt = live ? vtau[NS * g + s] : 0.0;
        u[size_t(4) * n + g] = 0.5 * vt;
        c[size_t(4) * n + g] = 0.5 * wl * vt;
      }
    }
  }
};

// psi[g + n (o + no (NP A + q))] = sum_(mu on A) X_c(q)(g, mu) C_o(mu, o):
// q < 3 the gradient's component q, q >= 3 the second derivative q - 3.
struct HessAtomPsi {
  const double *X, *C; // C: the chunk's rows of C_o, nf x no
  const int *afn_off, *afn;
  int ldx, n, nf, no, np_; // np_: components per atom (3 or 9)
  double *psi;
  KINT_FN void operator()(const int g, const int j) const {
    const int o = j % no, aq = j / no;
    const int A = aq / np_, q = aq % np_;
    const int c = q < 3 ? 1 + q : 4 + (q - 3);
    double s = 0;
    for (int k = afn_off[A]; k < afn_off[A + 1]; ++k) {
      const int f = afn[k];
      s += X[size_t(c) * n + g + size_t(ldx) * f] * C[f + size_t(nf) * o];
    }
    psi[g + size_t(n) * j] = s;
  }
};

// rho^X = -2 occ sum_o psi_a Yo_0, grad_i rho^X = -2 occ sum_o (psi_ia Yo_0
// + psi_a Yo_i) and tau^X = -occ sum_o sum_i psi_ia Yo_i, the basis moving and
// the points fixed: D1[g + n (c + KD X)] (c = 0 rho, 1-3 grad, 4 tau).
// (Unrestricted per spin: D1[g + n (c + KD (s + NS X))].)
template <int K, bool POL = false> struct HessFirst {
  const double *psi, *Yo;
  int ldy, n, no, na, np_;
  double *D1;
  KINT_FN void operator()(const int g, const int X) const {
    constexpr int KD = HessShape<K, POL>::KD, NS = HessShape<K, POL>::NS;
    constexpr double occ = HessShape<K, POL>::occ;
    const int A = X / 3, a = X % 3;
    const double *pa = psi + g + size_t(n) * no * (np_ * A + a);
    double r[NS] = {}, gi[NS][3] = {}, t[NS] = {};
#pragma unroll
    for (int s = 0; s < NS; ++s) {
      const int o0 = s == 0 ? 0 : na, o1 = POL && s == 0 ? na : no;
      for (int o = o0; o < o1; ++o) {
        const double y0 = Yo[g + size_t(ldy) * o], p = pa[size_t(n) * o];
        r[s] += p * y0;
        if constexpr (K >= 1)
#pragma unroll
          for (int i = 0; i < 3; ++i) {
            const double pia =
                psi[g + size_t(n) * (o + size_t(no) * (np_ * A + 3 + sym3(i, a)))];
            const double yi = Yo[g + size_t(1 + i) * n + size_t(ldy) * o];
            gi[s][i] += pia * y0 + p * yi;
            if constexpr (K == 2)
              t[s] += pia * yi;
          }
      }
    }
#pragma unroll
    for (int s = 0; s < NS; ++s) {
      double *d = D1 + g + size_t(n) * KD * (s + NS * X);
      d[0] = -2.0 * occ * r[s];
      if constexpr (K >= 1)
        for (int i = 0; i < 3; ++i)
          d[size_t(1 + i) * n] = -2.0 * occ * gi[s][i];
      if constexpr (K == 2)
        d[size_t(4) * n] = -occ * t[s];
    }
  }
};

// arr[g + n (k + K (3 P + a))] -= sum_A arr[g + n (k + K (3 A + a))]: the
// point moving with its parent P (local index pl[g])
struct HessLocalProject {
  double *arr;
  const int *pl;
  int n, K, nA;
  KINT_FN void operator()(const int g, const int k) const {
    const int P = pl[g];
    for (int a = 0; a < 3; ++a) {
      double s = 0;
      for (int A = 0; A < nA; ++A)
        s += arr[g + size_t(n) * (k + size_t(K) * (3 * A + a))];
      arr[g + size_t(n) * (k + size_t(K) * (3 * P + a))] -= s;
    }
  }
};

// The kernel response's coefficients to the first derivatives D1 (as
// ResponseCoefficients): cX[g + n (q + KD X)], q as c0's
template <int K, bool POL = false> struct HessRespCoef {
  const double *D1, *ws, *grad, *vsigma, *v2;
  int n;
  double *cX;
  KINT_FN void operator()(const int g, const int X) const {
    using Sh = HessShape<K, POL>;
    constexpr int KD = Sh::KD, NS = Sh::NS, MU = Sh::MU;
    const double *d = D1 + g + size_t(n) * KD * NS * X;
    const double *gr = grad + 3 * NS * size_t(g);
    double u[MU], v1[MU];
    density_vars<K, POL>(d, n, gr, u);
    kernel_times<MU>(v2 + size_t(Sh::NH) * g, u, v1);
    const double w = ws[g];
    double *c = cX + g + size_t(n) * KD * NS * X;
    if constexpr (!POL) {
      c[0] = 0.5 * w * v1[0];
      if constexpr (K >= 1)
        for (int i = 0; i < 3; ++i)
          c[size_t(1 + i) * n] =
              w * (2.0 * v1[1] * gr[i] + 2.0 * vsigma[g] * d[size_t(1 + i) * n]);
      if constexpr (K == 2)
        c[size_t(4) * n] = 0.5 * w * v1[2];
    } else {
      // dV^s_i = 2 (dvs_ss grad_s + vs_ss g1_s) + dvs_ab grad_s' + vs_ab g1_s'
      const double *vs = vsigma + 3 * size_t(g);
      for (int s = 0; s < 2; ++s) {
        double *cs = c + size_t(n) * KD * s;
        cs[0] = 0.5 * w * v1[s];
        if constexpr (K >= 1)
          for (int i = 0; i < 3; ++i) {
            const double g1s = d[size_t(KD * s + 1 + i) * n],
                         g1o = d[size_t(KD * (1 - s) + 1 + i) * n];
            cs[size_t(1 + i) * n] =
                w * (2.0 * (v1[2 + 2 * s] * gr[3 * s + i] + vs[2 * s] * g1s) +
                     v1[3] * gr[3 * (1 - s) + i] + vs[1] * g1o);
          }
        if constexpr (K == 2)
          cs[size_t(4) * n] = 0.5 * w * v1[5 + s];
      }
    }
  }
};

// dV/dX C_o's per point vectors (points fixed), R[g + n (q + KC (o + no X))]:
// the kernel response (cX) and the potential's own basis derivative (c0)
template <int K, bool POL = false> struct HessFockR {
  const double *cX, *c0_, *psi, *Yo;
  int ldy, n, no, na, np_;
  double *R;
  KINT_FN void operator()(const int g, const int j) const {
    constexpr int KD = HessShape<K, POL>::KD, KR = HessShape<K, POL>::KR,
                  NS = HessShape<K, POL>::NS;
    const int o = j % no, X = j / no;
    const int A = X / 3, a = X % 3, s = spin_of<POL>(o, na);
    auto psiq = [&](int q) { return psi[g + size_t(n) * (o + size_t(no) * (np_ * A + q))]; };
    const double *c = cX + g + size_t(n) * KD * (s + NS * X);
    const double *c0 = c0_ + size_t(n) * KD * s;
    const double y0 = Yo[g + size_t(ldy) * o], pa = psiq(a);
    double r0 = 2.0 * c[0] * y0 - 2.0 * c0[g] * pa;
    double *out = R + g + size_t(n) * KR * (o + size_t(no) * X);
    if constexpr (K >= 1)
      for (int d = 0; d < 3; ++d) {
        const double cd = c[size_t(1 + d) * n], c0d = c0[size_t(1 + d) * n + g];
        const double yd = Yo[g + size_t(1 + d) * n + size_t(ldy) * o], pda = psiq(3 + sym3(d, a));
        r0 += cd * yd - c0d * pda;
        double rd = cd * y0 - c0d * pa;
        // tau: 1/2 w v_tau sum_d d_d phi^T d_d phi C_o
        if constexpr (K == 2)
          rd += c[size_t(4) * n] * yd - c0[size_t(4) * n + g] * pda;
        out[size_t(1 + d) * n] = rd;
      }
    out[0] = r0;
  }
};

// The rows term's right-hand sides: B[g + n (o + no q)]: q = 0
// sum_q c0_q Yo_q + c0_0 Yo_0, q = d c0_d Yo_0 (+ c0_tau Yo_d)
template <int K, bool POL = false> struct HessRowsRHS {
  const double *c0_, *Yo;
  int ldy, n, no, na;
  double *B;
  KINT_FN void operator()(const int g, const int o) const {
    const double *c0 = c0_ + size_t(n) * HessShape<K, POL>::KC * spin_of<POL>(o, na);
    const double y0 = Yo[g + size_t(ldy) * o];
    double b0 = 2.0 * c0[g] * y0;
    if constexpr (K >= 1)
      for (int d = 0; d < 3; ++d) {
        const double yd = Yo[g + size_t(1 + d) * n + size_t(ldy) * o];
        b0 += c0[size_t(1 + d) * n + g] * yd;
        double bd = c0[size_t(1 + d) * n + g] * y0;
        if constexpr (K == 2)
          bd += c0[size_t(4) * n + g] * yd;
        B[g + size_t(n) * (o + size_t(no) * (1 + d))] = bd;
      }
    B[g + size_t(n) * o] = b0;
  }
};

// The rows of each function's atom, per parent segment: Z_a = sum_g
// [d_a phi B_0 + sum_d d_da phi B_d] over the segment's points, -Z_a at the
// function's atom and +Z_a at the parent (local); a thread per (o, f).
template <int K> struct HessRows {
  const double *X, *B;
  const int *fatom, *seg_off, *seg_pl;
  int ldx, n, nf, no, nseg;
  double *Fl; // Fl[f + nf (o + no X)]
  KINT_FN void operator()(const int o, const int f) const {
    const int A = fatom[f];
    const double *x = X + size_t(ldx) * f;
    const double *b0 = B + size_t(n) * o;
    for (int s = 0; s < nseg; ++s) {
      const int P = seg_pl[s];
      if (P == A)
        continue;
      double z[3] = {0, 0, 0};
      for (int g = seg_off[s]; g < seg_off[s + 1]; ++g) {
        const double bq0 = b0[g];
        for (int a = 0; a < 3; ++a)
          z[a] += x[size_t(1 + a) * n + g] * bq0;
        if constexpr (K >= 1)
          for (int d = 0; d < 3; ++d) {
            const double bd = b0[size_t(n) * no * (1 + d) + g];
            for (int a = 0; a < 3; ++a)
              z[a] += x[size_t(4 + sym3(d, a)) * n + g] * bd;
          }
      }
      for (int a = 0; a < 3; ++a) {
        Fl[f + size_t(nf) * (o + size_t(no) * (3 * A + a))] -= z[a];
        Fl[f + size_t(nf) * (o + size_t(no) * (3 * P + a))] += z[a];
      }
    }
  }
};

// Q[g + n (f + nf o)] = sum_q X_q(g, f) R0_q(g, o), R0 the ground state's
// dV C_o vectors from the unweighted coefficients, for the weights'
// derivatives; a thread per (g, f) over the orbitals
template <int K, bool POL = false> struct HessWeightQ {
  const double *X, *cu_, *Yo, *ws;
  int ldx, ldy, n, nf, no, na;
  double *Q;
  KINT_FN void operator()(const int g, const int f) const {
    constexpr int NS = HessShape<K, POL>::NS, KC = HessShape<K, POL>::KC;
    double *q = Q + g + size_t(n) * f;
    const size_t qs = size_t(n) * nf;
    if (ws[g] == 0.0) {
      for (int o = 0; o < no; ++o)
        q[qs * o] = 0.0;
      return;
    }
    const double *x = X + g + size_t(ldx) * f;
    for (int s = 0; s < NS; ++s) {
      const double *cu = cu_ + size_t(n) * KC * s;
      const double x0 = x[0], c0 = 2.0 * cu[g];
      const double ct = K == 2 ? cu[size_t(4) * n + g] : 0.0;
      double xc = 0, cd[3] = {0, 0, 0};
      if constexpr (K >= 1)
        for (int d = 0; d < 3; ++d) {
          cd[d] = cu[size_t(1 + d) * n + g];
          xc += x[size_t(1 + d) * n] * cd[d];
        }
      const int o0 = POL && s == 1 ? na : 0, o1 = POL && s == 0 ? na : no;
      for (int o = o0; o < o1; ++o) {
      const double *y = Yo + g + size_t(ldy) * o;
      double r0 = c0 * y[0], rt = 0;
      if constexpr (K >= 1)
        for (int d = 0; d < 3; ++d) {
          r0 += cd[d] * y[size_t(1 + d) * n];
          if constexpr (K == 2)
            rt += x[size_t(1 + d) * n] * y[size_t(1 + d) * n];
        }
      q[qs * o] = x0 * r0 + xc * y[0] + ct * rt;
      }
    }
  }
};

// The Hessian's kernel terms: L = [u; grad rho^X (per spin)] and R = [w H u;
// w dV^s from grad rho^X (restricted 2 w vs grad rho^X)], u the density
// variables' first derivatives (density_vars), stacked rows (KL n per
// coordinate), from the projected D1; and Fb = v . u for the weights' cross
// terms.
template <int K, bool POL = false> struct HessKernelLR {
  const double *D1, *ws, *grad, *vrho, *vsigma, *vtau, *v2;
  int n;
  double *L, *Rm, *Fb;
  KINT_FN void operator()(const int g, const int X) const {
    using Sh = HessShape<K, POL>;
    constexpr int KD = Sh::KD, KL = Sh::KL, NS = Sh::NS, MU = Sh::MU;
    const double *d = D1 + g + size_t(n) * KD * NS * X;
    const double *gr = grad + 3 * NS * size_t(g);
    const double w = ws[g];
    double u[MU], v1[MU];
    density_vars<K, POL>(d, n, gr, u);
    kernel_times<MU>(v2 + size_t(Sh::NH) * g, u, v1);
    double *l = L + g + size_t(n) * KL * X, *r = Rm + g + size_t(n) * KL * X;
    double fb = 0;
    for (int m = 0; m < MU; ++m) {
      l[size_t(m) * n] = u[m];
      r[size_t(m) * n] = w * v1[m];
    }
    if constexpr (!POL) {
      fb = vrho[g] * u[0];
      if constexpr (K >= 1) {
        fb += vsigma[g] * u[1];
        for (int i = 0; i < 3; ++i) {
          l[size_t(MU + i) * n] = d[size_t(1 + i) * n];
          r[size_t(MU + i) * n] = 2.0 * w * vsigma[g] * d[size_t(1 + i) * n];
        }
      }
      if constexpr (K == 2)
        fb += vtau[g] * u[2];
    } else {
      fb = vrho[2 * g] * u[0] + vrho[2 * g + 1] * u[1];
      if constexpr (K >= 1) {
        const double *vs = vsigma + 3 * size_t(g);
        fb += vs[0] * u[2] + vs[1] * u[3] + vs[2] * u[4];
        if constexpr (K == 2)
          fb += vtau[2 * g] * u[5] + vtau[2 * g + 1] * u[6];
        for (int s = 0; s < 2; ++s)
          for (int i = 0; i < 3; ++i) {
            const double g1s = d[size_t(KD * s + 1 + i) * n],
                         g1o = d[size_t(KD * (1 - s) + 1 + i) * n];
            l[size_t(MU + 3 * s + i) * n] = g1s;
            r[size_t(MU + 3 * s + i) * n] = w * (2.0 * vs[2 * s] * g1s + vs[1] * g1o);
          }
      }
    }
    Fb[g + size_t(n) * X] = w != 0.0 ? fb : 0.0;
  }
};

// Function-pair terms, alpha^T delta + delta^T beta with alpha = w vr psi_a +
// beta, delta = psi_a, beta = 2 w vs grad.psi_.a: their symmetric part,
// sym((alpha + beta)^T delta), as AD = alpha + beta and DB = delta per
// coordinate (n no rows); a meta-GGA's tau adds 1/2 sum_i (w vt psi_ia)^T
// psi_ib (rows n no (1 + i)): AD[g + n (o + no (p + KP X))]
// (Unrestricted: alpha, beta per spin with v_rho^s and V^s; the products
// take occ in place of 2.)
template <int K, bool POL = false> struct HessPairs {
  const double *psi, *ws, *grad, *vrho, *vsigma, *vtau;
  int n, no, na, np_;
  double *AD, *DB;
  KINT_FN void operator()(const int g, const int j) const {
    constexpr int NS = HessShape<K, POL>::NS;
    const int o = j % no, X = j / no;
    const int A = X / 3, a = X % 3, sp = spin_of<POL>(o, na);
    auto psiq = [&](int q) { return psi[g + size_t(n) * (o + size_t(no) * (np_ * A + q))]; };
    const double w = ws[g];
    const double pa = psiq(a);
    double b = 0;
    if constexpr (K >= 1) {
      double s = 0;
      for (int i = 0; i < 3; ++i)
        s += spin_V<POL>(grad, vsigma, g, sp, i) * psiq(3 + sym3(i, a));
      b = w * s;
    }
    constexpr int KP = HessShape<K, POL>::KP;
    const size_t i = size_t(n) * no * KP * X + g + size_t(n) * o;
    AD[i] = w * vrho[NS * g + sp] * pa + 2.0 * b;
    DB[i] = pa;
    if constexpr (K == 2) {
      const double hw = 0.5 * w * vtau[NS * g + sp];
      for (int k = 0; k < 3; ++k) {
        const double pk = psiq(3 + sym3(k, a));
        AD[i + size_t(n) * no * (1 + k)] = hw * pk;
        DB[i + size_t(n) * no * (1 + k)] = pk;
      }
    }
  }
};

// Both derivatives on one function: q[g + n (s + 6 A)] =
// 2 sum_(mu on A) [w vr d_ab phi Xt + 2 w vs sum_i grad_i (d_iab phi Xt +
// d_ab phi Xt_i) (+ 1/2 w vt sum_i d_iab phi Xt_i)], Xt = phi D, Xt_i =
// d_i phi D ([q n + g + ldt f])
// (Unrestricted: summed over the spins, Xt^s = [phi; grad phi] P^s at
// Xt + s ldt nf.)
template <int K, bool POL = false> struct HessSameFn {
  const double *X, *Xt, *ws, *grad, *vrho, *vsigma, *vtau;
  const int *afn_off, *afn;
  int ldx, ldt, n, nf;
  double *q;
  KINT_FN void operator()(const int g, const int j) const {
    constexpr int NS = HessShape<K, POL>::NS;
    const int s6 = j % 6, A = j / 6;
    constexpr int I[6] = {0, 0, 0, 1, 1, 2}, J[6] = {0, 1, 2, 1, 2, 2};
    const int a = I[s6], b = J[s6];
    const double w = ws[g];
    double v = 0;
    if (w != 0.0) {
      int c3[3] = {0, 0, 0};
      if constexpr (K >= 1)
        for (int i = 0; i < 3; ++i)
          c3[i] = third_comp(i, a, b);
      const int cab = 4 + sym3(a, b);
      for (int sp = 0; sp < NS; ++sp) {
      const double wvr = w * vrho[NS * g + sp], hwt = K == 2 ? 0.5 * w * vtau[NS * g + sp] : 0.0;
      double gw[3] = {0, 0, 0};
      if constexpr (K >= 1)
        for (int i = 0; i < 3; ++i)
          gw[i] = w * spin_V<POL>(grad, vsigma, g, sp, i);
      for (int k = afn_off[A]; k < afn_off[A + 1]; ++k) {
        const int f = afn[k];
        const double *x = X + g + size_t(ldx) * f,
                     *t = Xt + g + size_t(ldt) * f + size_t(ldt) * nf * sp;
        const double xab = x[size_t(cab) * n];
        double c = wvr * xab * t[0];
        if constexpr (K >= 1)
          for (int i = 0; i < 3; ++i) {
            const double x3 = x[size_t(c3[i]) * n], ti = t[size_t(1 + i) * n];
            c += gw[i] * (x3 * t[0] + xab * ti);
            if constexpr (K == 2)
              c += hwt * x3 * ti;
          }
        v += c;
      }
      }
    }
    q[g + size_t(n) * j] = 2.0 * v;
  }
};

} // namespace kint::detail::xc

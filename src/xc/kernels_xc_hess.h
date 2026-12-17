#pragma once
#include "core/env.h"

// Kernels of XCPlan::hessian_terms (restricted, LDA K = 0, GGA K = 1 or
// meta-GGA K = 2), on
// a block of n points of one chunk with its nf functions, its local atoms
// (those of its functions and the points' parents) and their coordinates
// X = 3 A + a. Collocation X[q n + g + ldx f] (Collocation<DERIV>'s stacked
// layout), Yo = X C_o [q n + g + ldy o] for q < NY (1 or 4); per coordinate
// arrays are arr[g + n (k + K X)] for K components k per point.
namespace kint::detail::xc {

// Per point components: KD of the density's first derivatives D1 and their
// response coefficients (rho, grad rho, tau); KC of the potential's
// coefficients c0, cu (vr, grad, tau); KR of R and the rows' B ([phi; grad
// phi] rows); KL of the kernel terms; KP of the pair terms' rows.
template <int K> struct HessShape {
  static constexpr int KD = K == 0 ? 1 : K == 1 ? 4 : 5, KC = KD, KR = K == 0 ? 1 : 4,
                       KL = K == 0 ? 1 : K == 1 ? 5 : 6, KP = K == 2 ? 4 : 1;
};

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

// rho = 2 sum_o Yo_0^2, grad rho = 4 sum_o Yo_0 Yo_d and tau = sum_o
// sum_d Yo_d^2 (D = 2 C_o C_o^T)
template <int K> struct HessGround {
  const double *Yo;
  int ldy, n, no;
  double *rho, *sigma, *grad, *tau; // grad[3 g + d]
  KINT_FN void operator()(const int g) const {
    double r = 0, gr[3] = {0, 0, 0}, t = 0;
    for (int o = 0; o < no; ++o) {
      const double *y = Yo + g + size_t(ldy) * o;
      r += y[0] * y[0];
      if constexpr (K >= 1)
        for (int d = 0; d < 3; ++d) {
          const double yd = y[size_t(1 + d) * n];
          gr[d] += y[0] * yd;
          if constexpr (K == 2)
            t += yd * yd;
        }
    }
    rho[g] = 2.0 * r;
    if constexpr (K == 2)
      tau[g] = t;
    if constexpr (K >= 1) {
      for (int d = 0; d < 3; ++d)
        grad[3 * g + d] = 4.0 * gr[d];
      sigma[g] = 16.0 * (gr[0] * gr[0] + gr[1] * gr[1] + gr[2] * gr[2]);
    }
  }
};

// The ground state's potential coefficients c0 (weighted) and cu (not), the
// weight ws (0 where the density is below the threshold) and the integrand
// e = exc rho at the grid's own index.
template <int K> struct HessCoef {
  const double *pts; // block's first
  const double *rho, *grad, *exc, *vrho, *vsigma, *vtau;
  const int *source; // block's first
  int n;
  double thr;
  double *c0, *cu, *ws, *e; // c0[q n + g]
  KINT_FN void operator()(const int g) const {
    const double w = pts[4 * g + 3];
    const bool live = rho[g] >= thr && w != 0.0;
    const double wl = live ? w : 0.0;
    ws[g] = wl;
    if (e)
      e[source[g]] = live ? exc[g] * rho[g] : 0.0;
    const double vr = live ? vrho[g] : 0.0;
    cu[g] = 0.5 * vr;
    c0[g] = 0.5 * wl * vr;
    if constexpr (K >= 1) {
      const double vs = live ? vsigma[g] : 0.0;
      for (int d = 0; d < 3; ++d) {
        cu[size_t(1 + d) * n + g] = 2.0 * vs * grad[3 * g + d];
        c0[size_t(1 + d) * n + g] = 2.0 * wl * vs * grad[3 * g + d];
      }
    }
    if constexpr (K == 2) {
      const double vt = live ? vtau[g] : 0.0;
      cu[size_t(4) * n + g] = 0.5 * vt;
      c0[size_t(4) * n + g] = 0.5 * wl * vt;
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

// rho^X = -4 sum_o psi_a Yo_0, grad_i rho^X = -4 sum_o (psi_ia Yo_0 +
// psi_a Yo_i) and tau^X = -2 sum_o sum_i psi_ia Yo_i, the basis moving and
// the points fixed: D1[g + n (c + KD X)] (c = 0 rho, 1-3 grad, 4 tau).
template <int K> struct HessFirst {
  const double *psi, *Yo;
  int ldy, n, no, np_;
  double *D1;
  KINT_FN void operator()(const int g, const int X) const {
    constexpr int KD = HessShape<K>::KD;
    const int A = X / 3, a = X % 3;
    const double *pa = psi + g + size_t(n) * no * (np_ * A + a);
    double r = 0, gi[3] = {0, 0, 0}, t = 0;
    for (int o = 0; o < no; ++o) {
      const double y0 = Yo[g + size_t(ldy) * o], p = pa[size_t(n) * o];
      r += p * y0;
      if constexpr (K >= 1)
        for (int i = 0; i < 3; ++i) {
          const double pia = psi[g + size_t(n) * (o + size_t(no) * (np_ * A + 3 + sym3(i, a)))];
          const double yi = Yo[g + size_t(1 + i) * n + size_t(ldy) * o];
          gi[i] += pia * y0 + p * yi;
          if constexpr (K == 2)
            t += pia * yi;
        }
    }
    double *d = D1 + g + size_t(n) * KD * X;
    d[0] = -4.0 * r;
    if constexpr (K >= 1)
      for (int i = 0; i < 3; ++i)
        d[size_t(1 + i) * n] = -4.0 * gi[i];
    if constexpr (K == 2)
      d[size_t(4) * n] = -2.0 * t;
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
template <int K> struct HessRespCoef {
  const double *D1, *ws, *grad, *vsigma, *v2;
  int n;
  double *cX;
  KINT_FN void operator()(const int g, const int X) const {
    constexpr int KD = HessShape<K>::KD, M = K + 1, NH = M * (M + 1) / 2;
    const double *d = D1 + g + size_t(n) * KD * X;
    double x[3] = {d[0], 0.0, K == 2 ? d[size_t(4) * n] : 0.0};
    if constexpr (K >= 1)
      for (int i = 0; i < 3; ++i)
        x[1] += 2.0 * grad[3 * g + i] * d[size_t(1 + i) * n];
    const double *h = v2 + size_t(NH) * g;
    double v1[3] = {0, 0, 0};
    for (int a = 0, q = 0; a < M; ++a)
      for (int b = a; b < M; ++b, ++q) {
        v1[a] += h[q] * x[b];
        if (b != a)
          v1[b] += h[q] * x[a];
      }
    const double w = ws[g];
    double *c = cX + g + size_t(n) * KD * X;
    c[0] = 0.5 * w * v1[0];
    if constexpr (K >= 1)
      for (int i = 0; i < 3; ++i)
        c[size_t(1 + i) * n] =
            w * (2.0 * v1[1] * grad[3 * g + i] + 2.0 * vsigma[g] * d[size_t(1 + i) * n]);
    if constexpr (K == 2)
      c[size_t(4) * n] = 0.5 * w * v1[2];
  }
};

// dV/dX C_o's per point vectors (points fixed), R[g + n (q + KC (o + no X))]:
// the kernel response (cX) and the potential's own basis derivative (c0)
template <int K> struct HessFockR {
  const double *cX, *c0, *psi, *Yo;
  int ldy, n, no, np_;
  double *R;
  KINT_FN void operator()(const int g, const int j) const {
    constexpr int KD = HessShape<K>::KD, KR = HessShape<K>::KR;
    const int o = j % no, X = j / no;
    const int A = X / 3, a = X % 3;
    auto psiq = [&](int q) { return psi[g + size_t(n) * (o + size_t(no) * (np_ * A + q))]; };
    const double *c = cX + g + size_t(n) * KD * X;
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
template <int K> struct HessRowsRHS {
  const double *c0, *Yo;
  int ldy, n, no;
  double *B;
  KINT_FN void operator()(const int g, const int o) const {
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
template <int K> struct HessWeightQ {
  const double *X, *cu, *Yo, *ws;
  int ldx, ldy, n, nf, no;
  double *Q;
  KINT_FN void operator()(const int g, const int f) const {
    double *q = Q + g + size_t(n) * f;
    const size_t qs = size_t(n) * nf;
    if (ws[g] == 0.0) {
      for (int o = 0; o < no; ++o)
        q[qs * o] = 0.0;
      return;
    }
    const double *x = X + g + size_t(ldx) * f;
    const double x0 = x[0], c0 = 2.0 * cu[g];
    const double ct = K == 2 ? cu[size_t(4) * n + g] : 0.0;
    double xc = 0, cd[3] = {0, 0, 0};
    if constexpr (K >= 1)
      for (int d = 0; d < 3; ++d) {
        cd[d] = cu[size_t(1 + d) * n + g];
        xc += x[size_t(1 + d) * n] * cd[d];
      }
    for (int o = 0; o < no; ++o) {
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
};

// The Hessian's kernel terms: L = [rho^X; sigma^X; (tau^X;) grad rho^X]
// and R = [w f (rho^X, sigma^X, tau^X) per variable; 2 w vs grad rho^X],
// stacked rows (KL n per coordinate), from the projected D1; and Fb =
// vr rho^X + vs sigma^X + vt tau^X for the weights' cross terms.
template <int K> struct HessKernelLR {
  const double *D1, *ws, *grad, *vrho, *vsigma, *vtau, *v2;
  int n;
  double *L, *Rm, *Fb;
  KINT_FN void operator()(const int g, const int X) const {
    constexpr int KD = HessShape<K>::KD, KL = HessShape<K>::KL, M = K + 1,
                  NH = M * (M + 1) / 2;
    const double *d = D1 + g + size_t(n) * KD * X;
    const double w = ws[g];
    const double *h = v2 + size_t(NH) * g;
    double *l = L + g + size_t(n) * KL * X, *r = Rm + g + size_t(n) * KL * X;
    const double r1 = d[0];
    l[0] = r1;
    if constexpr (K == 0) {
      r[0] = w * h[0] * r1;
      Fb[g + size_t(n) * X] = w != 0.0 ? vrho[g] * r1 : 0.0;
    } else if constexpr (K == 1) {
      double s1 = 0;
      for (int i = 0; i < 3; ++i)
        s1 += 2.0 * grad[3 * g + i] * d[size_t(1 + i) * n];
      l[n] = s1;
      r[0] = w * (h[0] * r1 + h[1] * s1);
      r[n] = w * (h[1] * r1 + h[2] * s1);
      for (int i = 0; i < 3; ++i) {
        l[size_t(2 + i) * n] = d[size_t(1 + i) * n];
        r[size_t(2 + i) * n] = 2.0 * w * vsigma[g] * d[size_t(1 + i) * n];
      }
      Fb[g + size_t(n) * X] = w != 0.0 ? vrho[g] * r1 + vsigma[g] * s1 : 0.0;
    } else {
      // h: rr, rs, rt, ss, st, tt
      double s1 = 0;
      for (int i = 0; i < 3; ++i)
        s1 += 2.0 * grad[3 * g + i] * d[size_t(1 + i) * n];
      const double t1 = d[size_t(4) * n];
      l[n] = s1;
      l[size_t(2) * n] = t1;
      r[0] = w * (h[0] * r1 + h[1] * s1 + h[2] * t1);
      r[n] = w * (h[1] * r1 + h[3] * s1 + h[4] * t1);
      r[size_t(2) * n] = w * (h[2] * r1 + h[4] * s1 + h[5] * t1);
      for (int i = 0; i < 3; ++i) {
        l[size_t(3 + i) * n] = d[size_t(1 + i) * n];
        r[size_t(3 + i) * n] = 2.0 * w * vsigma[g] * d[size_t(1 + i) * n];
      }
      Fb[g + size_t(n) * X] = w != 0.0 ? vrho[g] * r1 + vsigma[g] * s1 + vtau[g] * t1 : 0.0;
    }
  }
};

// Function-pair terms, alpha^T delta + delta^T beta with alpha = w vr psi_a +
// beta, delta = psi_a, beta = 2 w vs grad.psi_.a: their symmetric part,
// sym((alpha + beta)^T delta), as AD = alpha + beta and DB = delta per
// coordinate (n no rows); a meta-GGA's tau adds 1/2 sum_i (w vt psi_ia)^T
// psi_ib (rows n no (1 + i)): AD[g + n (o + no (p + KP X))]
template <int K> struct HessPairs {
  const double *psi, *ws, *grad, *vrho, *vsigma, *vtau;
  int n, no, np_;
  double *AD, *DB;
  KINT_FN void operator()(const int g, const int j) const {
    const int o = j % no, X = j / no;
    const int A = X / 3, a = X % 3;
    auto psiq = [&](int q) { return psi[g + size_t(n) * (o + size_t(no) * (np_ * A + q))]; };
    const double w = ws[g];
    const double pa = psiq(a);
    double b = 0;
    if constexpr (K >= 1) {
      double s = 0;
      for (int i = 0; i < 3; ++i)
        s += grad[3 * g + i] * psiq(3 + sym3(i, a));
      b = 2.0 * w * vsigma[g] * s;
    }
    constexpr int KP = HessShape<K>::KP;
    const size_t i = size_t(n) * no * KP * X + g + size_t(n) * o;
    AD[i] = w * vrho[g] * pa + 2.0 * b;
    DB[i] = pa;
    if constexpr (K == 2) {
      const double hw = 0.5 * w * vtau[g];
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
template <int K> struct HessSameFn {
  const double *X, *Xt, *ws, *grad, *vrho, *vsigma, *vtau;
  const int *afn_off, *afn;
  int ldx, ldt, n;
  double *q;
  KINT_FN void operator()(const int g, const int j) const {
    const int s = j % 6, A = j / 6;
    constexpr int I[6] = {0, 0, 0, 1, 1, 2}, J[6] = {0, 1, 2, 1, 2, 2};
    const int a = I[s], b = J[s];
    const double w = ws[g];
    double v = 0;
    if (w != 0.0) {
      const double wvr = w * vrho[g], hwt = K == 2 ? 0.5 * w * vtau[g] : 0.0;
      double gw[3] = {0, 0, 0};
      int c3[3] = {0, 0, 0};
      if constexpr (K >= 1)
        for (int i = 0; i < 3; ++i) {
          gw[i] = 2.0 * w * vsigma[g] * grad[3 * g + i];
          c3[i] = third_comp(i, a, b);
        }
      const int cab = 4 + sym3(a, b);
      for (int k = afn_off[A]; k < afn_off[A + 1]; ++k) {
        const int f = afn[k];
        const double *x = X + g + size_t(ldx) * f, *t = Xt + g + size_t(ldt) * f;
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
    q[g + size_t(n) * j] = 2.0 * v;
  }
};

} // namespace kint::detail::xc

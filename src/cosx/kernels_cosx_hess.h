#pragma once
#include <algorithm>
// The COSX exchange Hessian's grid kernels other than the integrals
// (cosx_hess_dev_impl.h): collocation to second derivatives, per-point
// products, the projection that moves the points with their atoms, and
// the partition weights' first derivatives. Every array of a chunk is
// point-fastest: an np x n matrix of the chunk's points, and arrays indexed
// by a coordinate c = 3 atom + direction hold one such matrix per c.
#include "cosx/kernels_cosx_grad_dev.h"
#include <kint/basis.h>
#include <kint/core/spherical.h>

namespace kint::detail {

// phi, its gradient and its second derivatives (xx, xy, xz, yy, yz, zz),
// unweighted: X[g + np f], Xd[d blk + g + np f], X2[k blk + g + np f].
struct CollocationHessKernel {
  Basis::Device bs;
  bool pure;
  Kokkos::View<const double *[4], Kokkos::LayoutRight, MemSpace> pts;
  int g0, np;
  size_t blk;
  double *X, *Xd, *X2;

  template <int L>
  KINT_FN void shell(int g, int s, const double *dd, double R, double dR, double d2R) const {
    constexpr int NC = ncart(L);
    double c[10][NC];
    for (int k = 0; k < NC; ++k) {
      const auto pw = cart_powers(L, k);
      const int e[3] = {pw.x, pw.y, pw.z};
      // per axis: x^n, n x^(n-1), n (n-1) x^(n-2)
      double m[3][3];
      for (int d = 0; d < 3; ++d) {
        double p0 = 1, p1 = 0, p2 = 0;
        for (int i = 0; i < e[d]; ++i) {
          p2 = p1;
          p1 = p0;
          p0 *= dd[d];
        }
        // p1 = x^(n-1), p2 = x^(n-2) when n >= 1, 2
        m[d][0] = p0;
        m[d][1] = e[d] >= 1 ? e[d] * p1 : 0.0;
        m[d][2] = e[d] >= 2 ? e[d] * (e[d] - 1) * p2 : 0.0;
      }
      const double mono = m[0][0] * m[1][0] * m[2][0];
      double dm[3], d2m[3][3];
      for (int d = 0; d < 3; ++d) {
        const int a = (d + 1) % 3, b = (d + 2) % 3;
        dm[d] = m[d][1] * m[a][0] * m[b][0];
        d2m[d][d] = m[d][2] * m[a][0] * m[b][0];
      }
      for (int d = 0; d < 3; ++d)
        for (int f = d + 1; f < 3; ++f) {
          const int o = 3 - d - f;
          d2m[d][f] = d2m[f][d] = m[d][1] * m[f][1] * m[o][0];
        }
      c[0][k] = mono * R;
      for (int d = 0; d < 3; ++d)
        c[1 + d][k] = dm[d] * R + mono * dd[d] * dR;
      int q = 4;
      for (int d = 0; d < 3; ++d)
        for (int f = d; f < 3; ++f, ++q)
          c[q][k] = d2m[d][f] * R + (dm[d] * dd[f] + dm[f] * dd[d]) * dR +
                    mono * ((d == f ? dR : 0.0) + dd[d] * dd[f] * d2R);
    }
    const size_t base = g + size_t(np) * bs.first_bf(s);
    for (int q = 0; q < 10; ++q) {
      double *o = (q == 0 ? X : q < 4 ? Xd + (q - 1) * blk : X2 + (q - 4) * blk) + base;
      to_shell_functions<L>(
          pure, [&](int k) { return c[q][k]; }, [&](int f, double v) { o[size_t(np) * f] = v; });
    }
  }

  KINT_FN void operator()(const int g, const int s) const {
    const int gp = g0 + g;
    const double dd[3] = {pts(gp, 0) - bs.center(s, 0), pts(gp, 1) - bs.center(s, 1),
                          pts(gp, 2) - bs.center(s, 2)};
    const double r2 = dd[0] * dd[0] + dd[1] * dd[1] + dd[2] * dd[2];
    // radial part R, and (dR/dr)/r and its like for the second derivative
    double R = 0, dR = 0, d2R = 0;
    const int p0 = bs.first_prim(s);
    for (int p = p0; p < p0 + bs.nprim(s); ++p) {
      const double a = bs.exponent(p), e = a * r2;
      if (e < 46.0) {
        const double t = bs.coefficient(p) * Kokkos::exp(-e);
        R += t;
        dR -= 2.0 * a * t;
        d2R += 4.0 * a * a * t;
      }
    }
    switch (bs.l(s)) {
    case 0:
      shell<0>(g, s, dd, R, dR, d2R);
      break;
    case 1:
      shell<1>(g, s, dd, R, dR, d2R);
      break;
    case 2:
      shell<2>(g, s, dd, R, dR, d2R);
      break;
    case 3:
      shell<3>(g, s, dd, R, dR, d2R);
      break;
    case 4:
      shell<4>(g, s, dd, R, dR, d2R);
      break;
    default:
      break;
    }
  }
};

// psik[c][j] = -sum over the atom's functions mu of d_a phi_mu C[mu, j],
// c = 3 atom + a: an np x no matrix per c.
struct AtomDerivCoefKernel {
  const double *Xd, *C;
  double *out;
  const int *abf_off, *abf; // the functions of each atom
  int np, nbf, no, n3;
  size_t blk;
  KINT_FN void operator()(const size_t i) const {
    const int g = int(i % np);
    const size_t r = i / np;
    const int j = int(r % no), c = int(r / no);
    const int A = c / 3, a = c % 3;
    double s = 0;
    for (int k = abf_off[A]; k < abf_off[A + 1]; ++k) {
      const int mu = abf[k];
      s -= Xd[a * blk + g + size_t(np) * mu] * C[mu + size_t(nbf) * j];
    }
    out[i] = s;
  }
};

// out[c][mu] (+)= sum_j G[j][mu] vec[c][j] at each point: G a W-row matrix
// per point and column j, vec no-row per point and column c.
struct PointProductKernel {
  const double *G, *vec;
  double *out;
  int np, W, no, nc;
  bool accumulate;
  static constexpr int JT = 8;
  KINT_FN void operator()(const size_t i) const {
    const int g = int(i % np), mu = int(i / np);
    const size_t gs = size_t(np) * W, vs = size_t(np) * no;
    for (int j0 = 0; j0 < no; j0 += JT) {
      double gj[JT];
      const int nj = Kokkos::min(int(JT), no - j0);
      for (int jj = 0; jj < JT; ++jj)
        gj[jj] = jj < nj ? G[(j0 + jj) * gs + g + size_t(np) * mu] : 0.0;
      for (int c = 0; c < nc; ++c) {
        const double *v = vec + c * vs + g + size_t(np) * j0;
        double s = 0;
        for (int jj = 0; jj < nj; ++jj)
          s += gj[jj] * v[size_t(np) * jj];
        double &o = out[c * gs + g + size_t(np) * mu];
        o = (j0 == 0 && !accumulate) ? s : o + s;
      }
    }
  }
};

// Per (chunk batch, function): the largest |d phi| (dm), max(|U|, |V|)
// (um) and |phi| (pm) over the batch's points.
struct HessBatchMaxKernel {
  const int *bo;
  int b0, g0, np, nbf;
  size_t blk;
  const double *X, *Xd, *U, *V;
  double *dm, *um, *pm;
  KINT_FN void operator()(const int bl, const int mu) const {
    const int s0 = bo[b0 + bl] - g0, e0 = bo[b0 + bl + 1] - g0;
    double d = 0, u = 0, p = 0;
    for (int g = s0; g < e0; ++g) {
      const size_t i = g + size_t(np) * mu;
      for (int a = 0; a < 3; ++a)
        d = Kokkos::fmax(d, Kokkos::fabs(Xd[a * blk + i]));
      u = Kokkos::fmax(u, Kokkos::fmax(Kokkos::fabs(U[i]), Kokkos::fabs(V[i])));
      p = Kokkos::fmax(p, Kokkos::fabs(X[i]));
    }
    const size_t o = size_t(bl) * nbf + mu;
    dm[o] = d;
    um[o] = u;
    pm[o] = p;
  }
};

// The largest magnitude each function meets on a batch: max |U|, |V|, the
// derivative vectors' bound max_A sum_(nu on A) max(|D|, |QD|)_(nu mu) dm_nu
// and the projector derivative's |C_o| zcol max |phi|; then per shell.
struct HessShellMaxKernel {
  Basis::Device bs;
  bool pure;
  const double *D, *QD, *Co, *zcol;
  const double *dm, *um, *pm;
  const int *abf_off, *abf;
  int nbf, no, natom, nshell;
  float *maxF; // [nb][nshell]
  KINT_FN double fmax_bf(int bl, int mu) const {
    const double *d = dm + size_t(bl) * nbf;
    double k = 0;
    for (int A = 0; A < natom; ++A) {
      double s1 = 0, s2 = 0;
      for (int q = abf_off[A]; q < abf_off[A + 1]; ++q) {
        const int nu = abf[q];
        s1 += Kokkos::fabs(D[nu + size_t(nbf) * mu]) * d[nu];
        s2 += Kokkos::fabs(QD[nu + size_t(nbf) * mu]) * d[nu];
      }
      k = Kokkos::fmax(k, Kokkos::fmax(s1, s2));
    }
    double phimax = 0;
    for (int nu = 0; nu < nbf; ++nu)
      phimax = Kokkos::fmax(phimax, pm[size_t(bl) * nbf + nu]);
    double z = 0;
    if (zcol)
      for (int j = 0; j < no; ++j)
        z += Kokkos::fabs(Co[mu + size_t(nbf) * j]) * zcol[j];
    return Kokkos::fmax(Kokkos::fmax(um[size_t(bl) * nbf + mu], k), z * phimax);
  }
  KINT_FN void operator()(const int bl, const int s) const {
    const int f0 = bs.first_bf(s), nf = nbf_shell(bs.l(s), pure);
    double m = 0;
    for (int f = f0; f < f0 + nf; ++f)
      m = Kokkos::fmax(m, fmax_bf(bl, f));
    maxF[size_t(bl) * nshell + s] = float(m);
  }
};

// Moves the points with their atoms: for each point, in every array indexed
// by a coordinate, the parent's coordinates less the sum over all atoms.
// arr[c][k] of np x K per c.
struct ProjectKernel {
  double *arr;
  const int *parent; // per chunk point
  int np, K, natom;
  KINT_FN void operator()(const size_t i) const {
    const int g = int(i % np), k = int(i / np);
    const int P = parent[g];
    const size_t cs = size_t(np) * K;
    for (int x = 0; x < 3; ++x) {
      double s = 0;
      for (int A = 0; A < natom; ++A)
        s += arr[(3 * A + x) * cs + g + size_t(np) * k];
      arr[(3 * P + x) * cs + g + size_t(np) * k] -= s;
    }
  }
};

// The integrand's first derivatives with the points fixed, per coordinate
// c = (A, a): the basis part -sum_(mu on A) d_a phi_mu H1_mu and the
// integrals' u.(dA/dX) v = u.TV_c - (A u).v^c, (A u).v^c = (C_o^T A u).chi^c.
struct HessEfKernel {
  const double *Xd, *H1, *U, *TV, *GUCo, *chik;
  const int *abf_off, *abf;
  double *Ef;
  int np, nbf, no;
  size_t blk;
  KINT_FN void operator()(const size_t i) const {
    const int g = int(i % np), c = int(i / np);
    const int A = c / 3, a = c % 3;
    double s = 0;
    for (int k = abf_off[A]; k < abf_off[A + 1]; ++k) {
      const int mu = abf[k];
      s -= Xd[a * blk + g + size_t(np) * mu] * H1[g + size_t(np) * mu];
    }
    const double *tv = TV + size_t(c) * np * nbf;
    for (int mu = 0; mu < nbf; ++mu)
      s += U[g + size_t(np) * mu] * tv[g + size_t(np) * mu];
    const double *ch = chik + size_t(c) * np * no;
    for (int j = 0; j < no; ++j)
      s -= GUCo[g + size_t(np) * j] * ch[g + size_t(np) * j];
    Ef[i] = s;
  }
};

// q[A][ab][g] = w sum_(mu on A) d_a d_b phi_mu H1_mu (the integrand's
// second derivative through one basis function twice), and
// t[(A, a)][b][g] = w sum_(mu on A) d_a phi_mu (B d_b phi)_mu.
struct HessBasisPairKernel {
  const double *X2, *H1, *Xd, *Bd;
  const int *abf_off, *abf;
  Kokkos::View<const double *[4], Kokkos::LayoutRight, MemSpace> pts;
  double *q, *t;
  int g0, np, natom;
  size_t blk;
  KINT_FN void operator()(const int g, const int A) const {
    const double w = pts(g0 + g, 3);
    double sq[6] = {}, st[9] = {};
    for (int k = abf_off[A]; k < abf_off[A + 1]; ++k) {
      const size_t i = g + size_t(np) * abf[k];
      const double h = H1[i];
      for (int ab = 0; ab < 6; ++ab)
        sq[ab] += X2[ab * blk + i] * h;
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
          st[3 * a + b] += Xd[a * blk + i] * Bd[b * blk + i];
    }
    for (int ab = 0; ab < 6; ++ab)
      q[(6 * A + ab) * size_t(np) + g] = w * sq[ab];
    for (int ab = 0; ab < 9; ++ab)
      t[(9 * A + ab) * size_t(np) + g] = w * st[ab];
  }
};

// Sums of per-point rows over each parent segment of the chunk:
// acc[P][r] += sum_(g in segment) v[r][g], segments [seg_off[s], seg_off[s+1])
// of parent seg_atom[s] (each parent at most once per chunk).
struct SegmentSumKernel {
  const double *v;
  double *acc;
  const int *seg_off, *seg_atom;
  int np, nrow;
  KINT_FN void operator()(const int s, const int r) const {
    double t = 0;
    for (int g = seg_off[s]; g < seg_off[s + 1]; ++g)
      t += v[size_t(r) * np + g];
    acc[size_t(seg_atom[s]) * nrow + r] += t;
  }
};

// The partition weights' first derivatives at each point of a chunk batch,
// the point moving with its atom: dW[c][g] (BeckeGradKernel with the energy
// density the weight, per point instead of summed). A team per batch: b0 +
// its rank, its points at g = point - g0; or with blist, batch blist[rank],
// its points from bdst[rank].
struct BeckeDerivKernel {
  BeckeGradKernel<double> bk;
  double *dW;
  int g0, np;
  const int *blist{nullptr}, *bdst{nullptr};
  using Team = Kokkos::TeamPolicy<ExecSpace>::member_type;
  static size_t scratch_bytes(int natom) { return BeckeGradKernel<double>::scratch_bytes(natom); }
  // threads per team: the atoms, in warps, at most 128
  static int team_size(int natom) { return std::clamp((natom + 31) / 32 * 32, 32, 128); }
  KINT_FN void operator()(const Team &team) const {
    const int natom = bk.natom;
    const int b = blist ? blist[team.league_rank()] : bk.b0 + team.league_rank();
    const int off = blist ? bdst[team.league_rank()] - bk.bo(b) : -g0;
    const int tid = team.team_rank(), nt = team.team_size();
    const int A = bk.batch_atom(b);
    typename BeckeGradKernel<double>::Scratch sm(team.team_scratch(0), 6 * size_t(natom) + 2);
    double *dist = sm.data(), *u = dist + 2 * natom, *Z = u + 3 * natom, *Zs = Z + natom;
    for (int gp = bk.bo(b); gp < bk.bo(b + 1); ++gp) {
      const int g = gp + off;
      const double ev = bk.pts(gp, 3);
      team.team_barrier();
      for (int C = tid; C < natom; C += nt) {
        double d[3];
        for (int k = 0; k < 3; ++k)
          d[k] = bk.pts(gp, k) - bk.atoms(C, k);
        const double dc = Kokkos::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        dist[C] = dc;
        dist[natom + C] = 0.0;
        for (int k = 0; k < 3; ++k)
          u[3 * C + k] = dc > 0 ? d[k] / dc : 0.0;
      }
      team.team_barrier();
      for (int C = tid; C < natom; C += nt) {
        double p = 1;
        for (int D = 0; D < natom; ++D)
          if (D != C) {
            double s, ds;
            bk.cell(dist, C, D, s, ds);
            p *= s;
          }
        Z[C] = p;
      }
      team.team_barrier();
      if (tid == 0) {
        double zo = 0;
        for (int C = 0; C < natom; ++C)
          if (C != A)
            zo += Z[C];
        Zs[0] = zo + Z[A];
        Zs[1] = zo;
      }
      team.team_barrier();
      const double zs = Zs[0], zo = Zs[1];
      const bool live = Z[A] > 0 && zs > 0 && ev != 0.0;
      // the cell atoms
      for (int Y = tid; Y < natom; Y += nt) {
        double t[3] = {};
        if (live)
          for (int X = 0; X < natom; ++X) {
            const double c1 = bk.coef(dist, Z, zs, zo, A, ev, Y, X);
            const double c2 = bk.coef(dist, Z, zs, zo, A, ev, X, Y);
            if (c1 == 0.0 && c2 == 0.0)
              continue;
            const double *pt = bk.pair(Y, X);
            const double ir = pt[0], m = bk.ddiff(dist, Y, X) * ir, cr = (c2 - c1) * ir;
            for (int k = 0; k < 3; ++k)
              t[k] += cr * (u[3 * Y + k] + m * pt[2 + k]);
          }
        for (int k = 0; k < 3; ++k)
          dW[(3 * Y + k) * size_t(np) + g] = t[k];
      }
      // the point itself, moving with its atom
      double tA[3] = {};
      if (live)
        for (int C = tid; C < natom; C += nt)
          for (int D = 0; D < natom; ++D) {
            const double c = bk.coef(dist, Z, zs, zo, A, ev, C, D);
            if (c == 0.0)
              continue;
            const double cr = c * bk.pair(C, D)[0];
            for (int k = 0; k < 3; ++k)
              tA[k] += cr * (u[3 * C + k] - u[3 * D + k]);
          }
      for (int k = 0; k < 3; ++k)
        team.team_reduce(Kokkos::Sum<double>(tA[k]));
      team.team_barrier();
      if (tid == 0)
        for (int k = 0; k < 3; ++k)
          dW[(3 * A + k) * size_t(np) + g] += tA[k];
    }
  }
};

// BeckeDerivKernel with a thread per point, for many points at once: points
// x, y, z, w (stride 4) on atoms patom[g], dW[(3 Y + k) np + g]; scr: 6 natom
// doubles per point.
struct BeckeDerivPointKernel {
  BeckeGradKernel<double> bk;
  const double *pts;
  const int *patom;
  int np;
  double *dW, *scr;
  KINT_FN void operator()(const int g) const {
    const int natom = bk.natom, A = patom[g];
    double *dist = scr + size_t(6) * natom * g, *u = dist + 2 * natom, *Z = u + 3 * natom;
    const double *p = pts + 4 * size_t(g);
    const double ev = p[3];
    for (int C = 0; C < natom; ++C) {
      double d[3];
      for (int k = 0; k < 3; ++k)
        d[k] = p[k] - bk.atoms(C, k);
      const double dc = Kokkos::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
      dist[C] = dc;
      dist[natom + C] = 0.0;
      for (int k = 0; k < 3; ++k)
        u[3 * C + k] = dc > 0 ? d[k] / dc : 0.0;
    }
    double zo = 0;
    for (int C = 0; C < natom; ++C) {
      double pr = 1;
      for (int D = 0; D < natom; ++D)
        if (D != C) {
          double sv, ds;
          bk.cell(dist, C, D, sv, ds);
          pr *= sv;
        }
      Z[C] = pr;
      if (C != A)
        zo += pr;
    }
    const double zs = zo + Z[A];
    const bool live = Z[A] > 0 && zs > 0 && ev != 0.0;
    double tA[3] = {0, 0, 0};
    for (int Y = 0; Y < natom; ++Y) {
      double t[3] = {0, 0, 0};
      if (live)
        for (int X = 0; X < natom; ++X) {
          const double c1 = bk.coef(dist, Z, zs, zo, A, ev, Y, X);
          const double c2 = bk.coef(dist, Z, zs, zo, A, ev, X, Y);
          if (c1 == 0.0 && c2 == 0.0)
            continue;
          const double *pt = bk.pair(Y, X);
          const double ir = pt[0], m = bk.ddiff(dist, Y, X) * ir, cr = (c2 - c1) * ir;
          for (int k = 0; k < 3; ++k)
            t[k] += cr * (u[3 * Y + k] + m * pt[2 + k]);
          // the point itself, moving with its atom: the (Y, X) term
          const double cp = c1 * ir;
          for (int k = 0; k < 3; ++k)
            tA[k] += cp * (u[3 * Y + k] - u[3 * X + k]);
        }
      for (int k = 0; k < 3; ++k)
        dW[(3 * Y + k) * size_t(np) + g] = t[k];
    }
    for (int k = 0; k < 3; ++k)
      dW[(3 * A + k) * size_t(np) + g] += tA[k];
  }
};

} // namespace kint::detail

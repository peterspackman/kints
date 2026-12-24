#pragma once
// COSX gradient on any backend (the device path; the host has its own
// SIMD kernel in kernels_cosx_grad.h). Everything is accumulated without
// atomics: kernels write partial rows that later kernels sum in a fixed
// order.
#include "core/grad_reduce.h"
#include "cosx/cosx_data.h"
#include "cosx/kernels_collocation.h"

namespace kint::detail {
// six sums reduced over a team at once
struct Six {
  double v[6];
  KINT_FN Six &operator+=(const Six &o) {
    for (int i = 0; i < 6; ++i)
      v[i] += o.v[i];
    return *this;
  }
};
// the same in float, each sum carried as hi + lo (compensated: TwoSum on
// the hi parts, the rounding errors gathered in lo)
struct SixF {
  float hi[6], lo[6];
  KINT_FN SixF &operator+=(const SixF &o) {
    for (int i = 0; i < 6; ++i) {
      const float s = hi[i] + o.hi[i], bb = s - hi[i];
      const float e = (hi[i] - (s - bb)) + (o.hi[i] - bb);
      const float l = lo[i] + o.lo[i] + e, t = s + l;
      lo[i] = l - (t - s);
      hi[i] = t;
    }
    return *this;
  }
};
} // namespace kint::detail

template <> struct Kokkos::reduction_identity<kint::detail::Six> {
  KOKKOS_FORCEINLINE_FUNCTION static kint::detail::Six sum() { return {}; }
};
template <> struct Kokkos::reduction_identity<kint::detail::SixF> {
  KOKKOS_FORCEINLINE_FUNCTION static kint::detail::SixF sum() { return {}; }
};

namespace kint::detail {

// sqrt(w) phi and sqrt(w) grad phi at the chunk's points: X[g + ld f] and
// Xd[d * blk + g + ld f].
struct CollocationGradKernel {
  Basis::Device bs;
  bool pure;
  Kokkos::View<const double *[4], Kokkos::LayoutRight, MemSpace> pts;
  int g0, ld;
  size_t blk;
  double *X, *Xd;
  bool weighted{true};

  template <int L> KINT_FN void shell(int g, int s, const double *dd, double R, double dR) const {
    constexpr int NC = ncart(L);
    double p[3][L + 1];
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      p[d][0] = 1.0;
#pragma unroll
      for (int i = 1; i <= L; ++i)
        p[d][i] = p[d][i - 1] * dd[d];
    }
    double c[4][NC];
#pragma unroll
    for (int k = 0; k < NC; ++k) {
      const auto pw = cart_powers(L, k);
      const double px = p[0][pw.x], py = p[1][pw.y], pz = p[2][pw.z];
      const double mono = px * py * pz;
      c[0][k] = mono * R;
      const double mdR = mono * dR;
      c[1][k] = (pw.x > 0 ? double(pw.x) * p[0][pw.x - 1] * py * pz * R : 0.0) + mdR * dd[0];
      c[2][k] = (pw.y > 0 ? double(pw.y) * px * p[1][pw.y - 1] * pz * R : 0.0) + mdR * dd[1];
      c[3][k] = (pw.z > 0 ? double(pw.z) * px * py * p[2][pw.z - 1] * R : 0.0) + mdR * dd[2];
    }
    const size_t base = g + size_t(ld) * bs.first_bf(s);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      double *o = (q == 0 ? X : Xd + (q - 1) * blk) + base;
      to_shell_functions<L>(
          pure, [&](int k) { return c[q][k]; }, [&](int f, double v) { o[size_t(ld) * f] = v; });
    }
  }

  KINT_FN void operator()(const int g, const int s) const {
    const int gp = g0 + g;
    const double dd[3] = {pts(gp, 0) - bs.center(s, 0), pts(gp, 1) - bs.center(s, 1),
                          pts(gp, 2) - bs.center(s, 2)};
    const double r2 = dd[0] * dd[0] + dd[1] * dd[1] + dd[2] * dd[2];
    double R = 0, dR = 0; // radial part, and its r-derivative over r
    const int p0 = bs.first_prim(s);
    for (int p = p0; p < p0 + bs.nprim(s); ++p) {
      const double e = bs.exponent(p) * r2;
      if (e < 46.0) {
        const double t = bs.coefficient(p) * Kokkos::exp(-e);
        R += t;
        dR -= 2.0 * bs.exponent(p) * t;
      }
    }
    const int l = bs.l(s);
    if (R == 0.0 && dR == 0.0) {
      const int nf = nbf_shell(l, pure);
      const size_t base = g + size_t(ld) * bs.first_bf(s);
      for (int f = 0; f < nf; ++f) {
        const size_t o = base + size_t(ld) * f;
        X[o] = 0.0;
        Xd[o] = 0.0;
        Xd[blk + o] = 0.0;
        Xd[2 * blk + o] = 0.0;
      }
      return;
    }
    if (weighted) {
      const double sw = Kokkos::sqrt(Kokkos::fabs(pts(gp, 3)));
      R *= sw;
      dR *= sw;
    }
    switch (l) {
    case 0:
      shell<0>(g, s, dd, R, dR);
      break;
    case 1:
      shell<1>(g, s, dd, R, dR);
      break;
    case 2:
      shell<2>(g, s, dd, R, dR);
      break;
    case 3:
      shell<3>(g, s, dd, R, dR);
      break;
    case 4:
      shell<4>(g, s, dd, R, dR);
      break;
    default:
      break;
    }
  }
};

// Per pair of atoms (C, D), for BeckeGradKernel: 1/R_CD, the size
// adjustment a_CD and the unit vector (C - D)/R_CD, row C * natom + D.
template <typename Real> struct BeckePairTable {
  Kokkos::View<const double *[4], MemSpace> atoms;
  Real *tab; // [natom * natom][5]
  int natom;
  KINT_FN void operator()(const int w) const {
    const int C = w / natom, D = w % natom;
    Real *o = tab + 5 * size_t(w);
    if (C == D) {
      for (int i = 0; i < 5; ++i)
        o[i] = Real(0);
      return;
    }
    double d[3], r2 = 0.0;
    for (int k = 0; k < 3; ++k) {
      d[k] = atoms(C, k) - atoms(D, k);
      r2 += d[k] * d[k];
    }
    const double R = Kokkos::sqrt(r2), chi = atoms(C, 3) / atoms(D, 3);
    double a = 0.0;
    if (Kokkos::fabs(chi - 1.0) > 1e-14) {
      const double uu = (chi - 1.0) / (chi + 1.0);
      a = Kokkos::fmin(0.5, Kokkos::fmax(-0.5, uu / (uu * uu - 1.0)));
    }
    o[0] = Real(1.0 / R);
    o[1] = Real(a);
    for (int k = 0; k < 3; ++k)
      o[2 + k] = Real(d[k] / R);
  }
};

// Real: the cell functions, their products and the coefficients (float
// on the mixed-precision path); distances to the point and the sums are
// double.
template <typename Real> struct BeckeGradKernel {
  static constexpr int TEAM = 128, OWN = 4;        // atoms per thread per tile
  Kokkos::View<const double *[4], MemSpace> atoms; // x, y, z, sqrt(Bragg)
  Kokkos::View<const double *[4], Kokkos::LayoutRight, MemSpace> pts;
  Kokkos::View<const int *, MemSpace> bo, batch_atom;
  Kokkos::View<const double *, MemSpace> e; // energy density times weight, per point
  Kokkos::View<double ***, Kokkos::LayoutRight, MemSpace> rows; // [nb][natom][3]
  const Real *tab;                                              // BeckePairTable
  int natom, b0;
  using Team = Kokkos::TeamPolicy<ExecSpace>::member_type;
  using Scratch = Kokkos::View<Real *, typename ExecSpace::scratch_memory_space,
                               Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  static size_t scratch_bytes(int natom) { return Scratch::shmem_size(6 * size_t(natom) + 2); }

  // r_C - r_D from the distances' hi and lo parts (lo follows hi by natom)
  KINT_FN Real ddiff(const Real *dist, int C, int D) const {
    return (dist[C] - dist[D]) + (dist[natom + C] - dist[natom + D]);
  }
  KINT_FN const Real *pair(int C, int D) const { return tab + 5 * (size_t(C) * natom + D); }
  // the cell function s(C, D) and ds/dmu
  KINT_FN void cell(const Real *dist, int C, int D, Real &s, Real &ds) const {
    const Real *t = pair(C, D);
    const Real mu = ddiff(dist, C, D) * t[0], a = t[1];
    // x -> (3 - x^2) x / 2 three times, carried as p = 1 - x and q = 1 + x
    // (p' = p^2 (3 - p) / 2, q' = q^2 (3 - q) / 2, 1 - x^2 = p q): no
    // cancellation as x nears +-1
    Real pp = (Real(1) - mu) * (Real(1) - a * (Real(1) + mu)),
         qq = (Real(1) + mu) * (Real(1) + a * (Real(1) - mu)), df = Real(1);
    for (int k = 0; k < 3; ++k) {
      df *= Real(1.5) * pp * qq;
      pp = Real(0.5) * pp * pp * (Real(3) - pp);
      qq = Real(0.5) * qq * qq * (Real(3) - qq);
    }
    s = Real(0.5) * pp;
    ds = Real(-0.5) * df * (Real(1) - Real(2) * a * mu);
  }
  // the coefficient of the (C, D) term at a point, 0 when it vanishes
  // Zo: the sum of Z over every atom but A, so that 1/Z_A - 1/Zs = Zo/(Z_A Zs)
  // without cancelling
  KINT_FN Real coef(const Real *dist, const Real *Z, Real Zs, Real Zo, int A, Real ev, int C,
                    int D) const {
    if (C == D || (C != A && Z[C] < Real(1e-18) * Zs))
      return Real(0);
    Real s, ds;
    cell(dist, C, D, s, ds);
    if (ds == Real(0))
      return Real(0);
    Real excl;
    if (C == A) {
      if (s > Real(1e-30))
        return ev * (Zo / Zs) * (ds / s);
      if (Z[A] <= Real(0))
        return Real(0);
      excl = Real(1);
      for (int E = 0; E < natom; ++E)
        if (E != D && E != C) {
          Real se, dse;
          cell(dist, C, E, se, dse);
          excl *= se;
        }
      return ev * (Zo / Zs) * (excl / Z[A]) * ds;
    }
    if (s > Real(1e-30))
      return -ev * (Z[C] / Zs) * (ds / s);
    excl = Real(1);
    for (int E = 0; E < natom; ++E)
      if (E != D && E != C) {
        Real se, dse;
        cell(dist, C, E, se, dse);
        excl *= se;
      }
    return -ev * (excl / Zs) * ds;
  }

  KINT_FN void operator()(const Team &team) const {
    const int bl = team.league_rank(), b = b0 + bl;
    const int tid = team.team_rank(), nt = team.team_size();
    const int A = batch_atom(b);
    Scratch sm(team.team_scratch(0), 6 * size_t(natom) + 2);
    Real *dist = sm.data(), *u = dist + 2 * natom, *Z = u + 3 * natom, *Zs = Z + natom;
    double accA[3] = {};
    for (int Y0 = 0; Y0 < natom; Y0 += OWN * nt) {
      double acc[3 * OWN] = {};
      for (int g = bo(b); g < bo(b + 1); ++g) {
        const Real ev = Real(e(g));
        if (ev == Real(0))
          continue;
        team.team_barrier();
        for (int C = tid; C < natom; C += nt) {
          double d[3];
          for (int k = 0; k < 3; ++k)
            d[k] = pts(g, k) - atoms(C, k);
          const double dc = Kokkos::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
          dist[C] = Real(dc);
          dist[natom + C] = Real(dc - double(dist[C]));
          for (int k = 0; k < 3; ++k)
            u[3 * C + k] = Real(dc > 0 ? d[k] / dc : 0.0);
        }
        team.team_barrier();
        for (int C = tid; C < natom; C += nt) {
          Real p = Real(1);
          for (int D = 0; D < natom; ++D)
            if (D != C) {
              Real s, ds;
              cell(dist, C, D, s, ds);
              p *= s;
            }
          Z[C] = p;
        }
        team.team_barrier();
        if (tid == 0) {
          Real zo = 0;
          for (int C = 0; C < natom; ++C)
            if (C != A)
              zo += Z[C];
          Zs[0] = zo + Z[A];
          Zs[1] = zo;
        }
        team.team_barrier();
        const Real zs = Zs[0], zo = Zs[1];
        if (Z[A] <= Real(0) || zs <= Real(0))
          continue;
        // the point's own atom: every (C, D), split over the team by C
        if (Y0 == 0)
          for (int C = tid; C < natom; C += nt) {
            Real t[3] = {};
            for (int D = 0; D < natom; ++D) {
              const Real c = coef(dist, Z, zs, zo, A, ev, C, D);
              if (c == Real(0))
                continue;
              const Real cr = c * pair(C, D)[0];
              for (int k = 0; k < 3; ++k)
                t[k] += cr * (u[3 * C + k] - u[3 * D + k]);
            }
            for (int k = 0; k < 3; ++k)
              accA[k] += double(t[k]);
          }
        // the cell atoms: Y as C (over D = X), and Y as D (over C = X)
        for (int o = 0; o < OWN; ++o) {
          const int Y = Y0 + o * nt + tid;
          if (Y >= natom)
            break;
          Real t[3] = {};
          for (int X = 0; X < natom; ++X) {
            const Real c1 = coef(dist, Z, zs, zo, A, ev, Y, X);
            const Real c2 = coef(dist, Z, zs, zo, A, ev, X, Y);
            if (c1 == Real(0) && c2 == Real(0))
              continue;
            const Real *pt = pair(Y, X);
            const Real ir = pt[0], m = ddiff(dist, Y, X) * ir, cr = (c2 - c1) * ir;
            for (int k = 0; k < 3; ++k)
              t[k] += cr * (u[3 * Y + k] + m * pt[2 + k]);
          }
          for (int k = 0; k < 3; ++k)
            acc[3 * o + k] += double(t[k]);
        }
      }
      for (int o = 0; o < OWN; ++o) {
        const int Y = Y0 + o * nt + tid;
        if (Y < natom)
          for (int k = 0; k < 3; ++k)
            rows(bl, Y, k) = acc[3 * o + k];
      }
    }
    for (int k = 0; k < 3; ++k)
      team.team_reduce(Kokkos::Sum<double>(accA[k]));
    team.team_barrier();
    if (tid == 0)
      for (int k = 0; k < 3; ++k)
        rows(bl, A, k) += accA[k];
  }
};

} // namespace kint::detail

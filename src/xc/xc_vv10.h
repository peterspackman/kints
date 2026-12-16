#pragma once
// VV10 nonlocal correlation on a grid (xc.h NonLocal): from the total density
// and its gradient's square at every point, the energy per electron and the
// potentials d(E)/d(rho) and d(E)/d(sigma) per unit weight.
#include <kint/core/config.h>

namespace kint::detail::xc {

inline constexpr double vv10_rho_cut = 1e-8;

// Per point: x, y, z, w rho, omega0, kappa; a point below the density cut
// has w rho = 0 (no pair term) and omega0 = kappa = 1 (no division by 0).
struct VV10Prep {
  const double *pts; // x, y, z, w per point
  const double *rho, *sigma;
  double C, kappa_f;
  double *q;

  KOKKOS_INLINE_FUNCTION void operator()(const int g) const {
    double *o = q + 6 * size_t(g);
    o[0] = pts[4 * size_t(g)];
    o[1] = pts[4 * size_t(g) + 1];
    o[2] = pts[4 * size_t(g) + 2];
    const double r = rho[g];
    if (r < vv10_rho_cut) {
      o[3] = 0.0;
      o[4] = 1.0;
      o[5] = 1.0;
      return;
    }
    const double s = sigma[g] / (r * r);
    o[3] = pts[4 * size_t(g) + 3] * r;
    o[4] = Kokkos::sqrt(C * s * s + (4.0 * Kokkos::numbers::pi / 3.0) * r);
    o[5] = kappa_f * Kokkos::pow(r, 1.0 / 6.0);
  }
};

// The pair sums of every active point i over every point j (fixed order, j = i
// included), in Real; a team of TEAM points i, j in tiles of TILE through
// scratch:
//   F_i = sum_j T,  U_i = sum_j T (1/g_i + 1/(g_i + g_j)),  W_i = U terms r^2,
//   T = w_j rho_j / (g_i g_j (g_i + g_j)),
// then the energy per electron and potentials (see xc.h NonLocal). With GRAD,
// also per point the explicit derivative of E in its position, halved (the
// form of XCGradient::point_terms),
//   1.5 a_i sum_j a_j (dPhi/dg_i omega0_i + dPhi/dg_j omega0_j) / 1.5 (r_i - r_j),
// a = w rho, and F_i / 2, by which E's derivative in w_i (rho_i (beta + F_i))
// exceeds rho_i exc_i.
template <typename Real, bool GRAD = false> struct VV10Pairs {
  static constexpr int TEAM = device_build ? 128 : 1, TILE = device_build ? 128 : 256;
  using Policy = Kokkos::TeamPolicy<ExecSpace>;
  using Member = Policy::member_type;

  const double *q, *rho, *sigma;
  int n;
  double C, beta;
  double *exc, *vrho, *vsigma;
  double *gpos = nullptr, *fhalf = nullptr;

  KOKKOS_INLINE_FUNCTION static constexpr size_t scratch() { return 6 * TILE * sizeof(Real); }

  KOKKOS_INLINE_FUNCTION void operator()(const Member &team) const {
    Real *s = static_cast<Real *>(team.team_scratch(0).get_shmem(scratch()));
    Real *sx = s, *sy = s + TILE, *sz = s + 2 * TILE, *sw = s + 3 * TILE, *so = s + 4 * TILE,
         *sk = s + 5 * TILE;
    const int i = team.league_rank() * TEAM + team.team_rank();
    const bool on = i < n && q[6 * size_t(i) + 3] != 0.0;
    Real xi = 0, yi = 0, zi = 0, oi = 1, ki = 1;
    if (i < n) {
      const double *qi = q + 6 * size_t(i);
      xi = Real(qi[0]);
      yi = Real(qi[1]);
      zi = Real(qi[2]);
      oi = Real(qi[4]);
      ki = Real(qi[5]);
    }
    double F = 0, U = 0, W = 0, G[3] = {0, 0, 0};
    for (int t0 = 0; t0 < n; t0 += TILE) {
      const int nt = n - t0 < TILE ? n - t0 : int(TILE);
      team.team_barrier();
      for (int j = team.team_rank(); j < nt; j += team.team_size()) {
        const double *qj = q + 6 * size_t(t0 + j);
        sx[j] = Real(qj[0]);
        sy[j] = Real(qj[1]);
        sz[j] = Real(qj[2]);
        sw[j] = Real(qj[3]);
        so[j] = Real(qj[4]);
        sk[j] = Real(qj[5]);
      }
      team.team_barrier();
      if (!on)
        continue;
      Real f = 0, u = 0, w = 0, gx = 0, gy = 0, gz = 0;
      for (int j = 0; j < nt; ++j) {
        const Real dx = xi - sx[j], dy = yi - sy[j], dz = zi - sz[j];
        const Real r2 = dx * dx + dy * dy + dz * dz;
        const Real gi = r2 * oi + ki, gj = r2 * so[j] + sk[j], gt = gi + gj;
        const Real inv = Real(1) / (gi * gj * gt);
        const Real T = sw[j] * inv;
        f += T;
        // T (1/g_i + 1/g_t) = T g_j (g_t + g_i) inv
        const Real tu = T * gj * (gt + gi) * inv;
        u += tu;
        w += tu * r2;
        if constexpr (GRAD) {
          // a_j (omega0_i (1/g_i + 1/g_t) + omega0_j (1/g_j + 1/g_t)) / (g_i g_j g_t)
          const Real c = T * inv * (oi * gj * (gt + gi) + so[j] * gi * (gt + gj));
          gx += c * dx;
          gy += c * dy;
          gz += c * dz;
        }
      }
      F += double(f);
      U += double(u);
      W += double(w);
      if constexpr (GRAD) {
        G[0] += double(gx);
        G[1] += double(gy);
        G[2] += double(gz);
      }
    }
    if (i >= n)
      return;
    if (!on) {
      exc[i] = vrho[i] = vsigma[i] = 0.0;
      if constexpr (GRAD) {
        gpos[3 * size_t(i)] = gpos[3 * size_t(i) + 1] = gpos[3 * size_t(i) + 2] = 0.0;
        fhalf[i] = 0.0;
      }
      return;
    }
    Kokkos::single(Kokkos::PerThread(team), [&] {
      const double r = rho[i], sg = sigma[i], o0 = q[6 * size_t(i) + 4], k0 = q[6 * size_t(i) + 5];
      const double s2 = C * (sg / (r * r)) * (sg / (r * r));
      // rho d(omega0)/d(rho), rho d(omega0)/d(sigma), rho d(kappa)/d(rho)
      const double do_dr = (0.5 * (4.0 * Kokkos::numbers::pi / 3.0) * r - 2.0 * s2) / o0;
      const double do_ds = C * sg / (r * r * r * o0);
      const double dk_dr = k0 / 6.0;
      const double Fm = -1.5 * F;
      exc[i] = beta + 0.5 * Fm;
      vrho[i] = beta + Fm + 1.5 * (U * dk_dr + W * do_dr);
      vsigma[i] = 1.5 * W * do_ds;
      if constexpr (GRAD) {
        const double a = 1.5 * q[6 * size_t(i) + 3];
        for (int k = 0; k < 3; ++k)
          gpos[3 * size_t(i) + k] = a * G[k];
        fhalf[i] = 0.5 * Fm;
      }
    });
  }
};

} // namespace kint::detail::xc

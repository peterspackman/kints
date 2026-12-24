#include "grid/becke_hessian.h"
#include "grid/kernels_becke_hess.h"
#include "core/env.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>
#if !KINT_DEVICE && defined(_OPENMP)
#include <omp.h>
#endif

namespace kint::detail {

void add_becke_weight_hessian(const MolecularGrid &grid, const double *e, const int *eidx,
                              Matrix H) {
  const auto &gd = grid.device();
  const int natom = int(gd.atoms.extent(0)), n3 = 3 * natom, nbatch = grid.nbatches();
  if (natom < 2 || nbatch == 0)
    return;
  using DV = Kokkos::View<double *, MemSpace>;
  using IV = Kokkos::View<int *, MemSpace>;
  DV tab("kint::becke_hess_pairs", 5 * size_t(natom) * natom);
  Kokkos::parallel_for("kint::becke_hess_pairs", Range<>(0, natom * natom),
                       BeckePairTable<double>{gd.atoms, tab.data(), natom});

  // tasks: runs of batches of one atom, as many as ~512 MB of per-task
  // matrices allow
  auto bo_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, gd.batch_offset);
  auto ba_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, gd.batch_atom);
  const size_t per_task = sizeof(double) * (size_t(n3) * n3 + BeckeHessKernel::work(natom));
  const int target = int(std::clamp<size_t>((size_t(512) << 20) / per_task, 1, size_t(nbatch)));
  const int run = (nbatch + target - 1) / target;
  std::vector<int> tb0, tb1, ta;
  for (int b = 0; b < nbatch;) {
    int c = b + 1;
    while (c < nbatch && c - b < run && ba_h(c) == ba_h(b))
      ++c;
    tb0.push_back(b);
    tb1.push_back(c);
    ta.push_back(ba_h(b));
    b = c;
  }
  const int ntask = int(ta.size());
  auto upload = [](const std::vector<int> &v, const char *name) {
    IV d(name, std::max<size_t>(v.size(), 1));
    Kokkos::deep_copy(Kokkos::subview(d, std::make_pair(size_t(0), v.size())),
                      Kokkos::View<const int *, Kokkos::HostSpace>(v.data(), v.size()));
    return d;
  };
  const IV d_b0 = upload(tb0, "kint::becke_hess_b0"), d_b1 = upload(tb1, "kint::becke_hess_b1"),
           d_a = upload(ta, "kint::becke_hess_atom");

  // the tasks run in groups so the per-task matrices stay within budget
  DV Ht("kint::becke_hess_H", size_t(target) * n3 * n3),
      GL("kint::becke_hess_work", size_t(target) * BeckeHessKernel::work(natom)),
      rc("kint::becke_hess_rc", size_t(target) * 6 * n3), ss("kint::becke_hess_s", size_t(target) * 9);
  const int team =
      device_build ? std::clamp((natom * (natom - 1) / 2 + 31) / 32 * 32, 32, 256) : 1;
  const bool prof = profiling();
  Kokkos::Timer timer;
  double tk = 0, tr = 0;
  auto lap = [&](double &acc) {
    if (prof) {
      Kokkos::fence();
      acc += timer.seconds();
      timer.reset();
    }
  };
  for (int t0 = 0; t0 < ntask; t0 += target) {
    double prior = 0; // the work queued before
    lap(prior);
    const int nt = std::min(target, ntask - t0);
    BeckeHessKernel k{gd.points, gd.atoms,          gd.batch_offset.data(), tab.data(),
                      d_b0.data() + t0, d_b1.data() + t0, d_a.data() + t0, e, eidx, natom,
                      Ht.data(), GL.data()};
    Kokkos::parallel_for("kint::becke_hess",
                         Kokkos::TeamPolicy<ExecSpace>(nt, team).set_scratch_size(
                             0, Kokkos::PerTeam(BeckeHessKernel::scratch_bytes(natom))),
                         k);
    lap(tk);
    // per task: r[x][j] = sum_E H(3E + x, j), c[i][y] = sum_E H(i, 3E + y)
    // and s[x][y] = sum_EF H(3E + x, 3F + y)
    const double *h = Ht.data();
    double *r = rc.data(), *s = ss.data();
    Kokkos::parallel_for(
        "kint::becke_hess_rc", Range<>(0, size_t(nt) * 6 * n3), KOKKOS_LAMBDA(const size_t i) {
          const int t = int(i / (6 * size_t(n3))), q = int(i % (6 * size_t(n3)));
          const double *ht = h + size_t(t) * n3 * n3;
          double v = 0.0;
          if (q < 3 * n3) { // r[x][j]
            const int x = q / n3, j = q % n3;
            for (int E = 0; E < natom; ++E)
              v += ht[3 * E + x + size_t(n3) * j];
          } else { // c[i][y]
            const int y = (q - 3 * n3) / n3, ii = (q - 3 * n3) % n3;
            for (int E = 0; E < natom; ++E)
              v += ht[ii + size_t(n3) * (3 * E + y)];
          }
          r[i] = v;
        });
    Kokkos::parallel_for(
        "kint::becke_hess_s", Range<>(0, size_t(nt) * 9), KOKKOS_LAMBDA(const size_t i) {
          const int t = int(i / 9), x = int(i % 9) / 3, y = int(i % 3);
          const double *rt = r + size_t(t) * 6 * n3 + size_t(x) * n3;
          double v = 0.0;
          for (int F = 0; F < natom; ++F)
            v += rt[3 * F + y];
          s[i] = v;
        });
    // the points move with their atom A: T H T^T, T = I - [rows of A take
    // minus every atom's same component], summed over the tasks
    const int *at = d_a.data() + t0;
    auto Hout = H;
    Kokkos::parallel_for(
        "kint::becke_hess_out", Range<>(0, size_t(n3) * n3), KOKKOS_LAMBDA(const size_t q) {
          const int i = int(q % n3), j = int(q / n3), I = i / 3, x = i % 3, J = j / 3, y = j % 3;
          double v = 0.0;
          for (int t = 0; t < nt; ++t) {
            const int A = at[t];
            double hv = h[size_t(t) * n3 * n3 + q];
            const double *rt = r + size_t(t) * 6 * n3;
            if (I == A)
              hv -= rt[size_t(x) * n3 + j];
            if (J == A)
              hv -= rt[3 * size_t(n3) + size_t(y) * n3 + i];
            if (I == A && J == A)
              hv += s[size_t(t) * 9 + 3 * x + y];
            v += hv;
          }
          Hout(i, j) += v;
        });
    lap(tr);
  }
  if (prof)
    std::printf("becke hessian: %d tasks, team %d, kernel %.1f ms, reduce %.1f ms\n", ntask, team,
                tk * 1e3, tr * 1e3);
}

} // namespace kint::detail

namespace kint {

Matrix MolecularGrid::becke_weight_gradient(const Kokkos::View<const double *, MemSpace> &e,
                                            bool source_order) const {
  const auto &gd = m_dev;
  const int natom = int(gd.atoms.extent(0));
  const int nbatch = m_nbatches, npts = m_npoints;
  Matrix out("kint::grid::becke_weight_gradient", natom, 3);
  if (natom < 2 || npts == 0 || nbatch == 0)
    return out;
  if (int(e.extent(0)) < npts)
    throw std::invalid_argument(
        "kint::MolecularGrid::becke_weight_gradient: e shorter than npoints");

  using DV = Kokkos::View<double *, MemSpace>;
  using IV = Kokkos::View<int *, MemSpace>;
  DV ew(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::grid::becke_ew"), npts);
  const auto pts = gd.points;
  if (source_order && !m_source.empty()) {
    IV src(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::grid::becke_src"), npts);
    Kokkos::deep_copy(src, Kokkos::View<const int *, Kokkos::HostSpace>(m_source.data(), npts));
    Kokkos::parallel_for(
        "kint::grid::becke_ew_src", Range<>(0, npts),
        KOKKOS_LAMBDA(const int g) { ew(g) = pts(g, 3) * e(src(g)); });
  } else {
    Kokkos::parallel_for(
        "kint::grid::becke_ew", Range<>(0, npts),
        KOKKOS_LAMBDA(const int g) { ew(g) = pts(g, 3) * e(g); });
  }

  DV tab("kint::grid::becke_pairs", 5 * size_t(natom) * natom);
  Kokkos::parallel_for("kint::grid::becke_pairs", Range<>(0, natom * natom),
                       detail::BeckePairTable<double>{gd.atoms, tab.data(), natom});

#if KINT_DEVICE
  using Rows = Kokkos::View<double ***, Kokkos::LayoutRight, MemSpace>;
  using Team = Kokkos::TeamPolicy<ExecSpace>;
  using BK = detail::BeckeGradKernel<double>;
  const int nbl = std::min(nbatch, 4096);
  Rows wr("kint::grid::becke_weight_rows", nbl, natom, 3);
  for (int b0 = 0; b0 < nbatch; b0 += nbl) {
    const int nb = std::min(nbl, nbatch - b0);
    Kokkos::parallel_for(
        "kint::grid::becke_grad",
        Team(nb, BK::TEAM).set_scratch_size(0, Kokkos::PerTeam(BK::scratch_bytes(natom))),
        BK{gd.atoms, gd.points, gd.batch_offset, gd.batch_atom, ew, wr, tab.data(), natom, b0});
    Kokkos::parallel_for(
        "kint::grid::becke_grad_sum", Range<>(0, 3 * natom), KOKKOS_LAMBDA(const int i) {
          const int a = i / 3, d = i % 3;
          double v = 0.0;
          for (int bl = 0; bl < nb; ++bl)
            v += wr(bl, a, d);
          out(a, d) += v;
        });
  }
#else
  ExecSpace().fence();
  const double *pts_p = gd.points.data();
  const double *ew_p = ew.data();
  const double *tab_p = tab.data();
  const int *bo_p = gd.batch_offset.data();
  const int *ba_p = gd.batch_atom.data();
  const auto atoms_v = gd.atoms;
  auto eval_cell = [&](const double *dist, int C, int D, double &s, double &ds) {
    const double *t = tab_p + 5 * (size_t(C) * natom + D);
    const double mu = (dist[C] - dist[D]) * t[0], a = t[1];
    double pp = (1.0 - mu) * (1.0 - a * (1.0 + mu));
    double qq = (1.0 + mu) * (1.0 + a * (1.0 - mu));
    double df = 1.0;
    for (int k = 0; k < 3; ++k) {
      df *= 1.5 * pp * qq;
      pp = 0.5 * pp * pp * (3.0 - pp);
      qq = 0.5 * qq * qq * (3.0 - qq);
    }
    s = 0.5 * pp;
    ds = -0.5 * df * (1.0 - 2.0 * a * mu);
  };
#ifdef _OPENMP
  const int nt = omp_get_max_threads();
#else
  const int nt = 1;
#endif
  std::vector<std::vector<double>> tg(nt, std::vector<double>(3 * size_t(natom), 0.0));
#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
#endif
  {
#ifdef _OPENMP
    const int tid = omp_get_thread_num();
#else
    const int tid = 0;
#endif
    double *go = tg[tid].data();
    std::vector<double> dist(natom), u(3 * size_t(natom)), Z(natom),
        S(size_t(natom) * natom), DS(size_t(natom) * natom);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
    for (int b = 0; b < nbatch; ++b) {
      const int A = ba_p[b];
      for (int g = bo_p[b]; g < bo_p[b + 1]; ++g) {
        const double ev = ew_p[g];
        if (ev == 0.0)
          continue;
        const double *r = pts_p + 4 * size_t(g);
        for (int C = 0; C < natom; ++C) {
          const double dx = r[0] - atoms_v(C, 0), dy = r[1] - atoms_v(C, 1),
                       dz = r[2] - atoms_v(C, 2);
          const double dc = std::sqrt(dx * dx + dy * dy + dz * dz);
          dist[C] = dc;
          const double idc = dc > 0.0 ? 1.0 / dc : 0.0;
          u[3 * C] = dx * idc;
          u[3 * C + 1] = dy * idc;
          u[3 * C + 2] = dz * idc;
        }
        double zo = 0.0;
        for (int C = 0; C < natom; ++C) {
          double p = 1.0;
          double *sc = S.data() + size_t(C) * natom;
          double *dsc = DS.data() + size_t(C) * natom;
          for (int D = 0; D < natom; ++D) {
            if (D == C) {
              sc[D] = 1.0;
              dsc[D] = 0.0;
            } else {
              double s, ds;
              eval_cell(dist.data(), C, D, s, ds);
              sc[D] = s;
              dsc[D] = ds;
              p *= s;
            }
          }
          Z[C] = p;
          if (C != A)
            zo += p;
        }
        const double zs = zo + Z[A];
        if (Z[A] <= 0.0 || zs <= 0.0)
          continue;
        for (int C = 0; C < natom; ++C) {
          if (C != A && Z[C] < 1e-18 * zs)
            continue;
          const double f = C == A ? zo / (Z[A] * zs) : -1.0 / zs;
          const double *sc = S.data() + size_t(C) * natom;
          const double *dsc = DS.data() + size_t(C) * natom;
          for (int D = 0; D < natom; ++D) {
            if (D == C || dsc[D] == 0.0)
              continue;
            double excl;
            if (sc[D] > 1e-30)
              excl = Z[C] / sc[D];
            else {
              excl = 1.0;
              for (int E = 0; E < natom; ++E)
                if (E != D && E != C)
                  excl *= sc[E];
            }
            const double c = ev * f * excl * dsc[D];
            if (c == 0.0)
              continue;
            const double *pt = tab_p + 5 * (size_t(C) * natom + D);
            const double ir = pt[0], mu = (dist[C] - dist[D]) * ir, cr = c * ir;
            for (int k = 0; k < 3; ++k) {
              go[3 * A + k] += cr * (u[3 * C + k] - u[3 * D + k]);
              go[3 * C + k] += cr * (-u[3 * C + k] - mu * pt[2 + k]);
              go[3 * D + k] += cr * (u[3 * D + k] + mu * pt[2 + k]);
            }
          }
        }
      }
    }
  }
  for (int tid = 0; tid < nt; ++tid)
    for (int a = 0; a < natom; ++a)
      for (int k = 0; k < 3; ++k)
        out(a, k) += tg[tid][3 * a + k];
#endif
  return out;
}

} // namespace kint

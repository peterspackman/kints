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

namespace kint::detail {

// Becke cell function s(C, D) without derivative (3 cubic steps in p = 1 - x).
KINT_FN double becke_cell_s(const double *tab, int natom, const double *dist, int C, int D) {
  const double *t = tab + 5 * (size_t(C) * natom + D);
  const double mu = (dist[C] - dist[D]) * t[0];
  if (mu >= 1.0)
    return 0.0;
  if (mu <= -1.0)
    return 1.0;
  const double a = t[1];
  double pp = (1.0 - mu) * (1.0 - a * (1.0 + mu));
#pragma unroll
  for (int k = 0; k < 3; ++k)
    pp = 0.5 * pp * pp * (3.0 - pp);
  return 0.5 * pp;
}

// (ds/dmu) / s at (mu, a); returns 0 when s <= 0 or ds == 0.
KINT_FN double becke_cell_dls(double mu, double a) {
  if (mu >= 1.0 || mu <= -1.0)
    return 0.0;
  double pp = (1.0 - mu) * (1.0 - a * (1.0 + mu));
  double qq = (1.0 + mu) * (1.0 + a * (1.0 - mu));
  double df = 1.0;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    df *= 1.5 * pp * qq;
    pp = 0.5 * pp * pp * (3.0 - pp);
    qq = 0.5 * qq * qq * (3.0 - qq);
  }
  return (pp > 0.0 && df != 0.0) ? (-df * (1.0 - 2.0 * a * mu) / pp) : 0.0;
}

#if KINT_DEVICE
// One thread per point within a batch team, with nearest-7 early-exit
// screening of cell products and live-cell-only gradient accumulation in
// team-shared memory (natom <= 512).
struct BeckeGradPointKernel {
  static constexpr int TEAM = 64, MAX_LOCAL = 128, NNEAR = 7;
  Kokkos::View<const double *[4], MemSpace> atoms;
  Kokkos::View<const double *[4], Kokkos::LayoutRight, MemSpace> pts;
  Kokkos::View<const int *, MemSpace> bo, batch_atom;
  Kokkos::View<const double *, MemSpace> ew;
  Kokkos::View<double ***, Kokkos::LayoutRight, MemSpace> rows; // [nbl][natom][3]
  const double *tab;
  double *work_d; // used only when natom > MAX_LOCAL: [nbl * TEAM][2 * natom]
  int *work_i;    // used only when natom > MAX_LOCAL: [nbl * TEAM][natom]
  int natom, b0;
  using Team = Kokkos::TeamPolicy<ExecSpace>::member_type;
  using Scratch = Kokkos::View<double *, typename ExecSpace::scratch_memory_space,
                               Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  static size_t scratch_bytes(int natom) { return Scratch::shmem_size(6 * size_t(natom)); }

  KINT_FN void operator()(const Team &team) const {
    const int bl = team.league_rank(), b = b0 + bl;
    const int tid = team.team_rank(), nt = team.team_size();
    const int A = batch_atom(b);
    Scratch sm(team.team_scratch(0), 6 * size_t(natom));
    double *s_atoms = sm.data();          // [natom][3]
    double *s_grad = s_atoms + 3 * natom; // [natom][3]
    for (int i = tid; i < 3 * natom; i += nt) {
      s_atoms[i] = atoms(i / 3, i % 3);
      s_grad[i] = 0.0;
    }
    team.team_barrier();

    double local_dist[MAX_LOCAL], local_lz[MAX_LOCAL];
    int local_li[MAX_LOCAL];
    double *dist =
        natom <= MAX_LOCAL ? local_dist : work_d + (size_t(bl) * TEAM + tid) * (2 * size_t(natom));
    double *lz = natom <= MAX_LOCAL ? local_lz : dist + natom;
    int *li = natom <= MAX_LOCAL ? local_li : work_i + (size_t(bl) * TEAM + tid) * size_t(natom);

    double accA[3] = {0.0, 0.0, 0.0};
    const int g0 = bo(b), g1 = bo(b + 1);
    const int nnear = natom < NNEAR ? natom : NNEAR;
    for (int g = g0 + tid; g < g1; g += nt) {
      const double ev = ew(g);
      if (ev == 0.0)
        continue;
      const double rx = pts(g, 0), ry = pts(g, 1), rz = pts(g, 2);
      int near[NNEAR];
      int nfound = 0;
      for (int C = 0; C < natom; ++C) {
        const double dx = rx - s_atoms[3 * C];
        const double dy = ry - s_atoms[3 * C + 1];
        const double dz = rz - s_atoms[3 * C + 2];
        const double dc = Kokkos::sqrt(dx * dx + dy * dy + dz * dz);
        dist[C] = dc;
        if (nfound < nnear || dc < dist[near[nnear - 1]]) {
          int k = nfound < nnear ? nfound++ : nnear - 1;
          while (k > 0 && dist[near[k - 1]] > dc) {
            near[k] = near[k - 1];
            --k;
          }
          near[k] = C;
        }
      }

      // Parent cell P_A (screened nearest-first, exact early-out only at 0)
      double pA = 1.0;
      for (int k = 0; k < nnear; ++k) {
        const int D = near[k];
        if (D != A) {
          pA *= becke_cell_s(tab, natom, dist, A, D);
          if (pA == 0.0)
            break;
        }
      }
      if (pA > 0.0) {
        for (int D = 0; D < natom; ++D) {
          if (D == A)
            continue;
          bool in_near = false;
          for (int k = 0; k < nnear; ++k)
            in_near |= (near[k] == D);
          if (in_near)
            continue;
          pA *= becke_cell_s(tab, natom, dist, A, D);
          if (pA == 0.0)
            break;
        }
      }
      if (pA <= 0.0)
        continue;

      double pmax = pA, zo = 0.0;
      int nl = 0;
      auto visit = [&](int C) {
        const double skip = 1e-18 * pmax;
        double p = 1.0;
        for (int k = 0; k < nnear; ++k) {
          const int D = near[k];
          if (D == C)
            continue;
          p *= becke_cell_s(tab, natom, dist, C, D);
          if (p < skip)
            return;
        }
        for (int D = 0; D < natom; ++D) {
          if (D == C)
            continue;
          bool in_near = false;
          for (int k = 0; k < nnear; ++k)
            in_near |= (near[k] == D);
          if (in_near)
            continue;
          p *= becke_cell_s(tab, natom, dist, C, D);
          if (p < skip)
            return;
        }
        if (p >= skip && p > 0.0) {
          zo += p;
          if (p > pmax)
            pmax = p;
          li[nl] = C;
          lz[nl] = p;
          ++nl;
        }
      };
      for (int k = 0; k < nnear; ++k)
        if (near[k] != A)
          visit(near[k]);
      for (int C = 0; C < natom; ++C) {
        if (C == A)
          continue;
        bool in_near = false;
        for (int k = 0; k < nnear; ++k)
          in_near |= (near[k] == C);
        if (!in_near)
          visit(C);
      }
      if (nl == 0 || zo <= 0.0)
        continue;
      const double zs = pA + zo;
      const double invZ = 1.0 / zs;

      // Accumulate over live cells: index -1 => parent A, 0..nl-1 => li[l]
      for (int l = -1; l < nl; ++l) {
        int C;
        double fC;
        if (l < 0) {
          C = A;
          fC = ev * (zo * invZ);
        } else {
          if (lz[l] < 1e-18 * zs)
            continue;
          C = li[l];
          fC = -ev * (lz[l] * invZ);
        }
        const double dC = dist[C];
        const double idC = dC > 0.0 ? 1.0 / dC : 0.0;
        const double uCx = (rx - s_atoms[3 * C]) * idC;
        const double uCy = (ry - s_atoms[3 * C + 1]) * idC;
        const double uCz = (rz - s_atoms[3 * C + 2]) * idC;
        double accC0 = 0.0, accC1 = 0.0, accC2 = 0.0;
        const double *row_tab = tab + 5 * size_t(C) * natom;
        for (int D = 0; D < natom; ++D) {
          if (D == C)
            continue;
          const double *pt = row_tab + 5 * size_t(D);
          const double ir = pt[0];
          const double mu = (dC - dist[D]) * ir;
          const double dls = becke_cell_dls(mu, pt[1]);
          if (dls == 0.0)
            continue;
          const double cr = fC * dls * ir;
          const double dD = dist[D];
          const double idD = dD > 0.0 ? 1.0 / dD : 0.0;
          const double uDx = (rx - s_atoms[3 * D]) * idD;
          const double uDy = (ry - s_atoms[3 * D + 1]) * idD;
          const double uDz = (rz - s_atoms[3 * D + 2]) * idD;
          accA[0] += cr * (uCx - uDx);
          accA[1] += cr * (uCy - uDy);
          accA[2] += cr * (uCz - uDz);
          const double mx = mu * pt[2], my = mu * pt[3], mz = mu * pt[4];
          accC0 += cr * (-uCx - mx);
          accC1 += cr * (-uCy - my);
          accC2 += cr * (-uCz - mz);
          Kokkos::atomic_add(&s_grad[3 * D + 0], cr * (uDx + mx));
          Kokkos::atomic_add(&s_grad[3 * D + 1], cr * (uDy + my));
          Kokkos::atomic_add(&s_grad[3 * D + 2], cr * (uDz + mz));
        }
        if (C == A) {
          accA[0] += accC0;
          accA[1] += accC1;
          accA[2] += accC2;
        } else {
          Kokkos::atomic_add(&s_grad[3 * C + 0], accC0);
          Kokkos::atomic_add(&s_grad[3 * C + 1], accC1);
          Kokkos::atomic_add(&s_grad[3 * C + 2], accC2);
        }
      }
    }
    Kokkos::atomic_add(&s_grad[3 * A + 0], accA[0]);
    Kokkos::atomic_add(&s_grad[3 * A + 1], accA[1]);
    Kokkos::atomic_add(&s_grad[3 * A + 2], accA[2]);
    team.team_barrier();
    for (int i = tid; i < 3 * natom; i += nt)
      rows(bl, i / 3, i % 3) = s_grad[i];
  }
};
#endif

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
  if (natom <= 512) {
    using PK = detail::BeckeGradPointKernel;
    int nbl = std::min(nbatch, 4096);
    DV work_d;
    IV work_i;
    if (natom > PK::MAX_LOCAL) {
      const size_t per_bl = size_t(PK::TEAM) * (2 * size_t(natom) * sizeof(double) + size_t(natom) * sizeof(int));
      nbl = std::max(1, std::min(nbl, int((size_t(64) << 20) / std::max<size_t>(per_bl, 1))));
      work_d = DV(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::grid::becke_work_d"),
                  size_t(nbl) * PK::TEAM * 2 * size_t(natom));
      work_i = IV(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::grid::becke_work_i"),
                  size_t(nbl) * PK::TEAM * size_t(natom));
    }
    Rows wr(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::grid::becke_weight_rows"), nbl,
            natom, 3);
    for (int b0 = 0; b0 < nbatch; b0 += nbl) {
      const int nb = std::min(nbl, nbatch - b0);
      Kokkos::parallel_for(
          "kint::grid::becke_grad",
          Team(nb, PK::TEAM).set_scratch_size(0, Kokkos::PerTeam(PK::scratch_bytes(natom))),
          PK{gd.atoms, gd.points, gd.batch_offset, gd.batch_atom, ew, wr, tab.data(),
             work_d.data(), work_i.data(), natom, b0});
      Kokkos::parallel_for(
          "kint::grid::becke_grad_sum", Range<>(0, 3 * natom), KOKKOS_LAMBDA(const int i) {
            const int a = i / 3, d = i % 3;
            double v = 0.0;
            for (int bl = 0; bl < nb; ++bl)
              v += wr(bl, a, d);
            out(a, d) += v;
          });
    }
  } else {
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
  }
#else
  ExecSpace().fence();
  const double *pts_p = gd.points.data();
  const double *ew_p = ew.data();
  const double *tab_p = tab.data();
  const int *bo_p = gd.batch_offset.data();
  const int *ba_p = gd.batch_atom.data();
  std::vector<double> ax(natom), ay(natom), az(natom);
  for (int C = 0; C < natom; ++C) {
    ax[C] = gd.atoms(C, 0);
    ay[C] = gd.atoms(C, 1);
    az[C] = gd.atoms(C, 2);
  }
#ifdef _OPENMP
  const int nt = std::max(1, Kokkos::DefaultHostExecutionSpace().concurrency());
#else
  const int nt = 1;
#endif
  std::vector<std::vector<double>> tg(nt, std::vector<double>(3 * size_t(natom), 0.0));
  constexpr int NNEAR = 7;
  const int nnear = std::min(natom, NNEAR);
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
    std::vector<double> dist(natom), lz(natom);
    std::vector<int> li(natom);
    int near[NNEAR];
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
    for (int b = 0; b < nbatch; ++b) {
      const int A = ba_p[b];
      double accA0 = 0.0, accA1 = 0.0, accA2 = 0.0;
      for (int g = bo_p[b]; g < bo_p[b + 1]; ++g) {
        const double ev = ew_p[g];
        if (ev == 0.0)
          continue;
        const double *r = pts_p + 4 * size_t(g);
        const double rx = r[0], ry = r[1], rz = r[2];
        int nfound = 0;
        for (int C = 0; C < natom; ++C) {
          const double dx = rx - ax[C], dy = ry - ay[C], dz = rz - az[C];
          const double dc = std::sqrt(dx * dx + dy * dy + dz * dz);
          dist[C] = dc;
          if (nfound < nnear || dc < dist[near[nnear - 1]]) {
            int k = nfound < nnear ? nfound++ : nnear - 1;
            while (k > 0 && dist[near[k - 1]] > dc) {
              near[k] = near[k - 1];
              --k;
            }
            near[k] = C;
          }
        }
        double pA = 1.0;
        for (int k = 0; k < nnear; ++k) {
          const int D = near[k];
          if (D != A) {
            pA *= detail::becke_cell_s(tab_p, natom, dist.data(), A, D);
            if (pA == 0.0)
              break;
          }
        }
        if (pA > 0.0) {
          for (int D = 0; D < natom; ++D) {
            if (D == A)
              continue;
            bool in_near = false;
            for (int k = 0; k < nnear; ++k)
              in_near |= (near[k] == D);
            if (in_near)
              continue;
            pA *= detail::becke_cell_s(tab_p, natom, dist.data(), A, D);
            if (pA == 0.0)
              break;
          }
        }
        if (pA <= 0.0)
          continue;

        double pmax = pA, zo = 0.0;
        int nl = 0;
        auto visit = [&](int C) {
          const double skip = 1e-18 * pmax;
          double p = 1.0;
          for (int k = 0; k < nnear; ++k) {
            const int D = near[k];
            if (D == C)
              continue;
            p *= detail::becke_cell_s(tab_p, natom, dist.data(), C, D);
            if (p < skip)
              return;
          }
          for (int D = 0; D < natom; ++D) {
            if (D == C)
              continue;
            bool in_near = false;
            for (int k = 0; k < nnear; ++k)
              in_near |= (near[k] == D);
            if (in_near)
              continue;
            p *= detail::becke_cell_s(tab_p, natom, dist.data(), C, D);
            if (p < skip)
              return;
          }
          if (p >= skip && p > 0.0) {
            zo += p;
            if (p > pmax)
              pmax = p;
            li[nl] = C;
            lz[nl] = p;
            ++nl;
          }
        };
        for (int k = 0; k < nnear; ++k)
          if (near[k] != A)
            visit(near[k]);
        for (int C = 0; C < natom; ++C) {
          if (C == A)
            continue;
          bool in_near = false;
          for (int k = 0; k < nnear; ++k)
            in_near |= (near[k] == C);
          if (!in_near)
            visit(C);
        }
        if (nl == 0 || zo <= 0.0)
          continue;
        const double zs = pA + zo;
        const double invZ = 1.0 / zs;
        for (int l = -1; l < nl; ++l) {
          int C;
          double fC;
          if (l < 0) {
            C = A;
            fC = ev * (zo * invZ);
          } else {
            if (lz[l] < 1e-18 * zs)
              continue;
            C = li[l];
            fC = -ev * (lz[l] * invZ);
          }
          const double dC = dist[C];
          const double idC = dC > 0.0 ? 1.0 / dC : 0.0;
          const double uCx = (rx - ax[C]) * idC;
          const double uCy = (ry - ay[C]) * idC;
          const double uCz = (rz - az[C]) * idC;
          double accC0 = 0.0, accC1 = 0.0, accC2 = 0.0;
          const double *row_tab = tab_p + 5 * size_t(C) * natom;
          for (int D = 0; D < natom; ++D) {
            if (D == C)
              continue;
            const double *pt = row_tab + 5 * size_t(D);
            const double ir = pt[0];
            const double mu = (dC - dist[D]) * ir;
            const double dls = detail::becke_cell_dls(mu, pt[1]);
            if (dls == 0.0)
              continue;
            const double cr = fC * dls * ir;
            const double dD = dist[D];
            const double idD = dD > 0.0 ? 1.0 / dD : 0.0;
            const double uDx = (rx - ax[D]) * idD;
            const double uDy = (ry - ay[D]) * idD;
            const double uDz = (rz - az[D]) * idD;
            accA0 += cr * (uCx - uDx);
            accA1 += cr * (uCy - uDy);
            accA2 += cr * (uCz - uDz);
            const double mx = mu * pt[2], my = mu * pt[3], mz = mu * pt[4];
            accC0 += cr * (-uCx - mx);
            accC1 += cr * (-uCy - my);
            accC2 += cr * (-uCz - mz);
            go[3 * D + 0] += cr * (uDx + mx);
            go[3 * D + 1] += cr * (uDy + my);
            go[3 * D + 2] += cr * (uDz + mz);
          }
          go[3 * C + 0] += accC0;
          go[3 * C + 1] += accC1;
          go[3 * C + 2] += accC2;
        }
      }
      go[3 * A + 0] += accA0;
      go[3 * A + 1] += accA1;
      go[3 * A + 2] += accA2;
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

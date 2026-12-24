#include "grid/becke_hessian.h"
#include "grid/kernels_becke_hess.h"
#include "core/env.h"
#include <algorithm>
#include <cstdio>
#include <vector>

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

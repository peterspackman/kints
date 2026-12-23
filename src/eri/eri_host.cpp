#include "core/dispatch.h"
#include "core/env.h"
#include "eri/eri_plan.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <kint/core/spherical.h>
#include <stdexcept>

// The four-centre integrals on host backends: the SIMD kernels of
// kernels_4c.h, every class pair's bra pairs in one dynamic host launch.
namespace kint {

using detail::EriClass;

namespace {

// The kernel for a class pair, energy or gradient.
detail::EriRun kernel(bool grad, int la, int lb, int lc, int ld) {
  using detail::eri_class_index;
  detail::EriRun f = nullptr;
  detail::dispatch_class<detail::eri_max_l + 1>(la, lb, [&](auto LA, auto LB) {
    detail::dispatch_class<detail::eri_max_l + 1>(lc, ld, [&](auto LC, auto LD) {
      if constexpr (eri_class_index(LA(), LB()) >= eri_class_index(LC(), LD()))
        f = grad ? &detail::eri_grad_run<LA(), LB(), LC(), LD()>
                 : &detail::eri_run<LA(), LB(), LC(), LD()>;
      else
        throw std::logic_error("kint::eri: bra class below ket class");
    });
  });
  return f;
}

// A class pair to run: its kernel and arguments.
struct Job {
  detail::EriRun run;
  detail::EriLaunch a;
};

// Every bra pair of every job in one host launch, the costliest first: one
// launch per class pair leaves most threads idle on small systems.
void run_jobs(const std::vector<Job> &jobs) {
  struct Task {
    int job, i;
    double cost;
  };
  std::vector<Task> tasks;
  for (int j = 0; j < int(jobs.size()); ++j) {
    const auto &a = jobs[j].a;
    // primitive quartets times the class's Cartesian block
    const int lt = a.bra.la + a.bra.lb + a.ket.la + a.ket.lb;
    const double w = double(ncart(a.bra.la) * ncart(a.bra.lb) * ncart(a.ket.la) * ncart(a.ket.lb)) +
                     double(lt + 1) * (lt + 2) * (lt + 3) / 6.0;
    double kp = 0.0;
    for (int y = 0; y < a.ket.nsub; ++y)
      kp += double(a.ket.subs[y].n) * a.ket.subs[y].np;
    for (int i = 0; i < a.bra.npos; ++i) {
      const double nbp = a.bra.prim_off[i + 1] - a.bra.prim_off[i];
      const double nk = a.same_class ? kp * (i + 1) / a.bra.npos : kp;
      tasks.push_back({j, i, nbp * nk * w});
    }
  }
  std::stable_sort(tasks.begin(), tasks.end(),
                   [](const Task &x, const Task &y) { return x.cost > y.cost; });
  Kokkos::parallel_for(
      "kint::eri",
      Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace, Kokkos::Schedule<Kokkos::Dynamic>>(
          0, tasks.size()),
      [&](const int t) {
        const auto &job = jobs[tasks[t].job];
        job.run(job.a, tasks[t].i);
      });
  Kokkos::fence();
}

void launch(const detail::EriLaunch &a, int la, int lb, int lc, int ld) {
  run_jobs({{kernel(false, la, lb, lc, ld), a}});
}

} // namespace

namespace detail {

void eri_schwarz(const ERIPlan::Impl &im, const EriClass &c, double *Q) {
  auto a = im.base(c, c);
  a.mode = EriMode::Schwarz;
  a.Q = Q;
  launch(a, c.la, c.lb, c.la, c.lb);
}

void eri_prepare(ERIPlan::Impl &) {}
void eri_upload(ERIPlan::Impl &) {}

Matrix eri_jk_gradient(const ERIPlan::Impl &im, const Matrix &DJ, const std::vector<Matrix> &DK,
                       double jf, double kf, double cut, double, double *) {
  const int nsh = im.ao.nshells();
  const int nt = Kokkos::DefaultHostExecutionSpace::impl_max_hardware_threads();
  std::vector<double> buf(size_t(nt) * nsh * 3, 0.0);
  std::vector<Job> jobs;
  if (cut >= 0.0)
    im.each_quartet_class([&](const EriClass &bra, const EriClass &ket) {
      auto a = im.base(bra, ket);
      a.mode = detail::EriMode::Gradient;
      a.threshold = cut;
      a.D = DJ.data();
      a.ndk = int(DK.size());
      for (int s = 0; s < a.ndk; ++s)
        a.DK[s] = DK[s].data();
      a.jf = jf;
      a.kf = kf;
      a.nshell = nsh;
      a.grad = buf.data();
      jobs.push_back({kernel(true, bra.la, bra.lb, ket.la, ket.lb), a});
    });
  run_jobs(jobs);
  Matrix out("kint::eri::gradient", nsh, 3);
  for (int t = 0; t < nt; ++t)
    for (int s = 0; s < nsh; ++s)
      for (int d = 0; d < 3; ++d)
        out(s, d) += buf[(size_t(t) * nsh + s) * 3 + d];
  return out;
}

} // namespace detail

Tensor4 ERIPlan::tensor() const {
  const auto &im = *m_impl;
  const int n = im.ao.nbf();
  Tensor4 out("kint::eri", n, n, n, n);
  std::vector<Job> jobs;
  im.each_quartet_class([&](const EriClass &bra, const EriClass &ket) {
    auto a = im.base(bra, ket);
    a.mode = detail::EriMode::Tensor;
    a.threshold = 0.0;
    a.out = out.data();
    jobs.push_back({kernel(false, bra.la, bra.lb, ket.la, ket.lb), a});
  });
  run_jobs(jobs);
  return out;
}

void ERIPlan::jk(const std::vector<Matrix> &Dv, const std::vector<Matrix> &Jv,
                 const std::vector<Matrix> &Kv, double threshold) const {
  const auto &im = *m_impl;
  const int n = im.ao.nbf();
  const int nd = int(Dv.size());
  if ((!Jv.empty() && int(Jv.size()) != nd) || (!Kv.empty() && int(Kv.size()) != nd))
    throw std::invalid_argument("kint::ERIPlan::jk: one J and K per density");
  std::vector<const double *> Dp;
  double dmax = 0.0;
  const int nsh = im.ao.nshells();
  const auto &first = im.ao.first_bf();
  const auto &shells = im.ao.shells();
  const bool pure = im.ao.pure();
  std::vector<int> sh_nf(nsh);
  for (int s = 0; s < nsh; ++s)
    sh_nf[s] = nbf_shell(shells[s].l, pure);
  std::vector<double> dsh(size_t(nsh) * nsh, 0.0);
  for (const auto &D : Dv) {
    if (D.extent(0) != size_t(n) || D.extent(1) != size_t(n))
      throw std::invalid_argument("kint::ERIPlan::jk: D shape");
    Dp.push_back(D.data());
    const double *dp = D.data();
    for (int sb = 0; sb < nsh; ++sb) {
      const int fb = first[sb], nfb = sh_nf[sb];
      for (int sa = 0; sa < nsh; ++sa) {
        const int fa = first[sa], nfa = sh_nf[sa];
        double m = dsh[size_t(sa) * nsh + sb];
        for (int j = 0; j < nfb; ++j)
          for (int i = 0; i < nfa; ++i)
            m = std::max(m, std::abs(dp[(fa + i) + size_t(n) * (fb + j)]));
        dsh[size_t(sa) * nsh + sb] = m;
        dmax = std::max(dmax, m);
      }
    }
  }
  const int nt = Kokkos::DefaultHostExecutionSpace::impl_max_hardware_threads();
  const size_t slab = size_t(nd) * n * n;
  Kokkos::View<double *, Kokkos::HostSpace> Jt, Kt;
  auto alloc_zero = [&](Kokkos::View<double *, Kokkos::HostSpace> &v) {
    v = Kokkos::View<double *, Kokkos::HostSpace>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::eri::jk_buf"), nt * slab);
    Kokkos::parallel_for("kint::eri::zero",
                         Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, nt),
                         [&](const int t) { std::fill_n(v.data() + t * slab, slab, 0.0); });
  };
  if (!Jv.empty())
    alloc_zero(Jt);
  if (!Kv.empty())
    alloc_zero(Kt);
  const bool profile = detail::profiling();
  std::vector<Job> jobs;
  if (dmax > 0.0)
    im.each_quartet_class([&](const EriClass &bra, const EriClass &ket) {
      auto a = im.base(bra, ket);
      a.mode = detail::EriMode::JK;
      a.threshold = threshold / dmax;
      a.Ds = Dp.data();
      a.dsh = dsh.data();
      a.thr_raw = threshold;
      a.nshell = nsh;
      a.nd = nd;
      a.J = Jt.extent(0) ? Jt.data() : nullptr;
      a.K = Kt.extent(0) ? Kt.data() : nullptr;
      jobs.push_back({kernel(false, bra.la, bra.lb, ket.la, ket.lb), a});
      if (profile) {
        const auto t0 = std::chrono::steady_clock::now();
        run_jobs({jobs.back()});
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count();
        // the kernel's work: chunks of W kets, and primitive quartets in them
        constexpr int W = detail::eri_lanes;
        double nchunk = 0, nprim = 0;
        const double cut0 = threshold / dmax;
        for (int i = 0; i < bra.npos(); ++i) {
          const int nbp = bra.prim_off[i + 1] - bra.prim_off[i];
          for (size_t y = 0; y < ket.subs.size(); ++y) {
            if (&bra == &ket && int(y) > bra.sub_of[i])
              break;
            const auto &sub = ket.subs[y];
            int n = (&bra == &ket && int(y) == bra.sub_of[i]) ? i - sub.off + 1 : sub.n;
            int m = 0;
            while (m < n && ket.Q[sub.off + m] >= cut0 / bra.Q[i])
              ++m;
            const int c = (m + W - 1) / W;
            nchunk += c;
            nprim += double(c) * nbp * sub.np;
          }
        }
        std::printf("eri (%d%d|%d%d) %8.3f ms  chunks %9.0f  primq %10.0f  ns/chunk %7.1f  "
                    "ns/primq %6.1f\n",
                    bra.la, bra.lb, ket.la, ket.lb, ms, nchunk, nprim, ms * 1e6 / nchunk,
                    ms * 1e6 / nprim);
      }
    });
  if (!profile)
    run_jobs(jobs);
  // reduce the thread copies and symmetrise
  auto reduce = [&](Kokkos::View<double *, Kokkos::HostSpace> &T, const std::vector<Matrix> &M,
                    double scale) {
    if (T.extent(0) == 0)
      return;
    double *Tp = T.data();
    Kokkos::parallel_for("kint::eri::reduce",
                         Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, nd * n),
                         [&](const int sj) {
                           const size_t col = size_t(sj) * n;
                           for (int t = 1; t < nt; ++t)
                             for (int i = 0; i < n; ++i)
                               Tp[col + i] += Tp[t * slab + col + i];
                         });
    for (int s = 0; s < nd; ++s) {
      const double *Ts = Tp + size_t(s) * n * n;
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
          M[s](i, j) = scale * (Ts[i + size_t(n) * j] + Ts[j + size_t(n) * i]);
    }
  };
  reduce(Jt, Jv, 0.25);
  reduce(Kt, Kv, 0.125);
}

} // namespace kint

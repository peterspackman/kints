#include "core/env.h"
#include "core/gpu_schedule.h"
#include "eri/eri_plan.h"
#include "integrals/integral_plan.h"
#include <algorithm>
#include <kint/core/indexing.h>
#include <stdexcept>
#include <string>

// The two- and three-centre Coulomb gradients on device backends, by the
// four-centre gradient kernels with the aux shells as (P s0| pairs
// (kernels_4c_dev.h).
namespace kint {

namespace {
// quartets kept when Q Q max|G| >= this
constexpr double df_grad_threshold = 1e-14;
} // namespace

Matrix IntegralPlan::coulomb_2c_gradient(const Basis &aux, const Matrix &G, double fp32_below,
                                         double omega) {
  if (aux.max_l() > max_l_aux)
    throw std::runtime_error("kint: aux angular momentum beyond compiled range");
  const int na = aux.nbf();
  if (G.extent(0) != size_t(na) || G.extent(1) != size_t(na))
    throw std::invalid_argument("kint::coulomb_2c_gradient: G shape");
  return detail::df_gradient_device(nullptr, *detail::df_gradient_pairs(aux, true), G.data(),
                                    df_grad_threshold, fp32_below, omega * omega);
}

Matrix IntegralPlan::coulomb_3c_gradient(const Basis &aux, const Tensor3 &G, double fp32_below,
                                         double omega) const {
  if (aux.max_l() > max_l_aux)
    throw std::runtime_error("kint: aux angular momentum beyond compiled range");
  const auto &im = *m_impl;
  const int n = im.ao.nbf();
  if (G.extent(0) != size_t(n) || G.extent(1) != size_t(n) || G.extent(2) != size_t(aux.nbf()))
    throw std::invalid_argument("kint::coulomb_3c_gradient: G shape");
  if (!im.grad_pairs)
    im.grad_pairs = detail::df_gradient_pairs(im.ao, false);
  if (!im.grad_aux || !detail::df_gradient_pairs_of(*im.grad_aux, aux))
    im.grad_aux = detail::df_gradient_pairs(aux, true);
  return detail::df_gradient_device(im.grad_pairs.get(), *im.grad_aux, G.data(), df_grad_threshold,
                                    fp32_below, omega * omega);
}

namespace detail {

std::shared_ptr<const ERIPlan::Impl> df_gradient_pairs(const Basis &b, bool aux) {
  return aux ? std::make_shared<const ERIPlan::Impl>(b, 0.0, true)
             : std::make_shared<const ERIPlan::Impl>(b, 1e-15, false);
}

bool df_gradient_pairs_of(const ERIPlan::Impl &p, const Basis &b) {
  const auto &x = p.ao.shells(), &y = b.shells();
  if (p.ao.pure() != b.pure() || x.size() != y.size())
    return false;
  for (size_t i = 0; i < x.size(); ++i)
    if (x[i].l != y[i].l || x[i].center != y[i].center || x[i].exponents != y[i].exponents ||
        x[i].coefficients != y[i].coefficients)
      return false;
  return true;
}

Matrix df_gradient_device(const ERIPlan::Impl *ao, const ERIPlan::Impl &kim, const double *G,
                          double threshold, double fp32, double omega2) {
  using Impl = ERIPlan::Impl;
  const bool three = ao != nullptr;
  Laps laps;
  auto lap = [&](std::string what) { laps.lap(std::move(what)); };
  // kets (P s0|; bras the AO pairs, or (P s0| again
  const Basis &aux = kim.ao;
  const Impl &bim = three ? *ao : kim;
  const int nbsh = bim.ao.nshells(), nksh = aux.nshells();
  const int ng = three ? bim.ao.nbf() : aux.nbf();
  const size_t gsize = three ? size_t(ng) * ng * aux.nbf() : size_t(ng) * ng;
  double gmax = 0.0;
  Kokkos::parallel_reduce(
      "kint::df_grad::gmax", Range<>(0, gsize),
      KOKKOS_LAMBDA(const size_t i, double &v) { v = Kokkos::fmax(v, Kokkos::fabs(G[i])); },
      Kokkos::Max<double>(gmax));
  Matrix out("kint::df_gradient", three ? nbsh + nksh : nksh, 3);
  if (gmax == 0.0)
    return out;
  const double cut = threshold / (2.0 * gmax), cut32 = fp32 / (2.0 * gmax);
  const bool use_f32 = cut32 > cut;
  // Cache E tables directly on kim.dev and bim.dev (both mutable) so repeated
  // calls pay zero E-table rebuild overhead.
  if (!kim.dev_etab_ready || (use_f32 && !kim.dev_etab_f32)) {
    for (auto &c : kim.dev)
      eri_make_tables(c, aux.pure(), false, use_f32);
    kim.dev_etab_ready = true;
    if (use_f32)
      kim.dev_etab_f32 = true;
  }
  if (three && (!bim.dev_etab_ready || (use_f32 && !bim.dev_etab_f32))) {
    for (auto &c : bim.dev)
      eri_make_tables(c, bim.ao.pure(), bim.pure_b(), use_f32);
    bim.dev_etab_ready = true;
    if (use_f32)
      bim.dev_etab_f32 = true;
  }
  const auto &kdev = kim.dev;
  const auto &bdev = three ? bim.dev : kdev;
  lap("setup");
  // per bra pair: d/dX, d/dA + d/dB, energy
  std::vector<int> off(bdev.size() + 1, 0);
  for (size_t c = 0; c < bdev.size(); ++c)
    off[c + 1] = off[c] + bdev[c].npairs;
  Kokkos::View<double *[8], Kokkos::LayoutRight, MemSpace> acc("kint::df_grad::acc",
                                                               std::max(1, off.back()));
  // ThreeC: the aux centres, minus d/dA + d/dB of every quartet; a launch
  // takes at most cap quartets
  constexpr int64_t cap = int64_t(1) << 21;
  Kokkos::View<double *[3], Kokkos::LayoutRight, MemSpace> aux_acc("kint::df_grad::aux", nksh);
  int most_ket = 0, most_bra = 0;
  for (const auto &c : kdev)
    most_ket = std::max(most_ket, c.npairs);
  for (const auto &c : bdev)
    most_bra = std::max(most_bra, c.npairs);
  const int chunk_max = three ? int(std::max<int64_t>(1, cap / std::max(1, most_ket))) : most_bra;

  const auto &streams = gpu_streams();
  const bool prof = laps.on();
  const int ns = prof ? 1 : int(streams.size());
  struct DfItem {
    size_t x, y;
    int p0, nb;
  };
  std::vector<DfItem> items;
  std::vector<GpuTask> tasks;
  for (size_t x = 0; x < bdev.size(); ++x)
    for (size_t y = 0; y < kdev.size(); ++y) {
      const auto &bra = bdev[x], &ket = kdev[y];
      if (!bra.npairs || !ket.npairs)
        continue;
      const double nq = estimate_quartets(bra.profile, ket.profile, cut, 0.0, 1.0);
      if (nq <= 0.0)
        continue;
      const double lcost = double(nherm(bra.la + bra.lb)) * double(nherm(ket.la)) *
                           double(ncart(bra.la) * ncart(bra.lb)) * bra.profile.avg_prim *
                           ket.profile.avg_prim;
      for (int p0 = 0; p0 < bra.npairs; p0 += chunk_max) {
        const int nb = std::min(chunk_max, bra.npairs - p0);
        const double frac = double(nb) / double(bra.npairs);
        tasks.push_back({int(items.size()), nq * frac * lcost, 0});
        items.push_back({x, y, p0, nb});
      }
    }
  const auto sched = schedule_lpt(std::move(tasks), ns);
  const int nused = std::min<int>(ns, int(sched.size()));
  std::vector<Kokkos::View<double *, MemSpace>> kt_v(std::max(1, nused));
  std::vector<Kokkos::View<double *[8], Kokkos::LayoutRight, MemSpace>> rows_v(std::max(1, nused));
  for (int s = 0; s < nused; ++s) {
    kt_v[s] = Kokkos::View<double *, MemSpace>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("kint::df_grad::kt")),
        three ? size_t(std::min(chunk_max, most_bra)) * most_ket * 3 : 1);
    rows_v[s] = Kokkos::View<double *[8], Kokkos::LayoutRight, MemSpace>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("kint::df_grad::rows")),
        size_t(std::max(1, std::min(chunk_max, most_bra))) * eri_dev_max_seg);
  }
  ExecSpace().fence();
  for (const auto &t : sched) {
    const auto &it = items[t.id];
    const auto &bra = bdev[it.x], &ket = kdev[it.y];
    const int p0 = it.p0, nb = it.nb;
    const auto &sp = prof ? ExecSpace() : streams[t.stream];
    auto kt = kt_v[prof ? 0 : t.stream];
    auto rows = rows_v[prof ? 0 : t.stream];
    auto a = bim.dev_args(bra, kim, ket);
    a.omega2 = omega2;
    a.bsa += p0;
    a.bsb += p0;
    a.bpo += p0;
    a.bQ += p0;
    a.nbra = nb;
    a.mode = EriDevMode::Gradient;
    a.gamma_src = three ? EriGamma::ThreeC : EriGamma::TwoC;
    a.cut = cut;
    a.G = G;
    a.ng = ng;
    a.kt = three ? kt.data() : nullptr;
    a.ket_deg0 = aux.pure() ? ket.la : 0;
    a.rows = rows;
    a.space = sp;
    lap("");
    const int o = off[it.x] + p0;
    int nseg_last = 0;
    auto run_part = [&](double lo, double hi, bool f) {
      if (estimate_quartets(bra.profile, ket.profile, lo, hi, 1.0) <= 0.0)
        return;
      a.cut = lo;
      a.cut_hi = hi;
      const int nseg = eri_launch_dev(a, bra.la, bra.lb, ket.la, ket.lb, f);
      nseg_last = nseg;
      Kokkos::parallel_for(
          "kint::df_grad::sum", Range<>(sp, 0, 7 * nb), KOKKOS_LAMBDA(const int i) {
            const int p = i / 7, d = i % 7;
            double v = 0.0;
            for (int sg = 0; sg < nseg; ++sg)
              v += rows(p * nseg + sg, d);
            if (v != 0.0)
              Kokkos::atomic_add(&acc(o + p, d), v);
          });
    };
    run_part(use_f32 ? cut32 : cut, 0.0, false);
    if (use_f32)
      run_part(cut, cut32, true);
    if (prof)
      lap("(" + std::to_string(bra.la) + std::to_string(bra.lb) + "|" + std::to_string(ket.la) +
          ") " + std::to_string(nb) + " x " + std::to_string(ket.npairs) + " seg " +
          std::to_string(nseg_last));
    if (!three)
      continue;
    // per ket, over the bra pairs its quartets were kept with (a prefix);
    // all 3 Cartesian components fused into a single pass over ktp.
    const double *bQ = a.bQ, *kQ = a.kQ;
    const int *ksa = a.ksa;
    const int nket = ket.npairs;
    const double *ktp = kt.data();
    Kokkos::parallel_for(
        "kint::df_grad::aux_sum", Teams<64>(sp, nket, 64),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type &team) {
          const int q = team.league_rank();
          int lo = 0, hi = nb;
          while (lo < hi) {
            const int m = (lo + hi) / 2;
            if (kQ[q] >= cut / bQ[m])
              lo = m + 1;
            else
              hi = m;
          }
          double s0 = 0.0, s1 = 0.0, s2 = 0.0;
          for (int ip = team.team_rank(); ip < lo; ip += team.team_size()) {
            const double *p = ktp + (size_t(ip) * nket + q) * 3;
            s0 += p[0];
            s1 += p[1];
            s2 += p[2];
          }
          team.team_reduce(Kokkos::Sum<double>(s0));
          team.team_reduce(Kokkos::Sum<double>(s1));
          team.team_reduce(Kokkos::Sum<double>(s2));
          if (team.team_rank() == 0) {
            const int sh = ksa[q];
            if (s0 != 0.0)
              Kokkos::atomic_add(&aux_acc(sh, 0), -s0);
            if (s1 != 0.0)
              Kokkos::atomic_add(&aux_acc(sh, 1), -s1);
            if (s2 != 0.0)
              Kokkos::atomic_add(&aux_acc(sh, 2), -s2);
          }
        });
  }
  if (!prof)
    fence_streams(streams, nused);
  lap("");
  if (laps.on()) {
    const auto &l = laps.laps();
    double other = 0.0;
    for (size_t i = 1; i < l.size(); ++i)
      if (l[i].second.empty())
        other += l[i].first;
    std::fprintf(stderr, "df_gradient: setup %.2f, sums %.2f ms, ", l[0].first, other);
    laps.print("kernels", 1, 12);
  }
  // to the shells, in pair order
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, acc);
  auto ha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, aux_acc);
  Kokkos::View<double **, Kokkos::LayoutLeft, Kokkos::HostSpace> g("kint::df_gradient_h",
                                                                   out.extent(0), 3);
  for (size_t c = 0; c < bdev.size(); ++c) {
    if (!bdev[c].npairs)
      continue;
    auto sa = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, bdev[c].sa);
    auto sb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, bdev[c].sb);
    for (int p = 0; p < bdev[c].npairs; ++p) {
      const int r = off[c] + p;
      for (int d = 0; d < 3; ++d) {
        g(sa(p), d) += h(r, d);
        g(sb(p), d) += h(r, 3 + d) - h(r, d);
      }
    }
  }
  if (three)
    for (int s = 0; s < nksh; ++s)
      for (int d = 0; d < 3; ++d)
        g(nbsh + s, d) += ha(s, d);
  Kokkos::deep_copy(out, g);
  return out;
}

} // namespace detail

} // namespace kint

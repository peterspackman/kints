#include "core/dispatch.h"
#include "core/env.h"
#include "core/kernels_common.h"
#include "cosx/cosx_bound.h"
#include "cosx/cosx_plan.h"
#include "cosx/kernels_collocation.h"
#include "cosx/kernels_cosx_hess.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <kint/linalg.h>
#include <kint/ozaki.h>
#include <stdexcept>
#include <tuple>

namespace kint {

using detail::CosxPairs;

namespace {

// max_f sum_c |T_fc| over a shell's functions f = sum_c T_fc c(r) in its
// Cartesian monomials c: on the unit sphere every monomial is at most 1 in
// size, so |f(r)| <= angular_factor * |r|^l.
template <int L> double angular_factor(bool pure) {
  constexpr int NC = ncart(L);
  // transform_pair<L, 0> scales by the s function's factor too
  double s = 0.0;
  {
    const double one = 1.0;
    detail::transform_pair<0, 0>(pure, &one,
                                 [&](int, int, double v) { s = std::sqrt(std::abs(v)); });
  }
  std::vector<double> sum(size_t(nbf_shell(L, pure)), 0.0);
  for (int c = 0; c < NC; ++c) {
    double e[NC] = {};
    e[c] = 1.0;
    detail::transform_pair<L, 0>(pure, e, [&](int f, int, double v) { sum[f] += std::abs(v) / s; });
  }
  return *std::max_element(sum.begin(), sum.end());
}

// The envelope of a shell pair's products. A primitive pair's product is
// e^(-mu R^2) e^(-p |r - P|^2) |r - A|^la |r - B|^lb in size (times the
// coefficients and angular factors), and with s = |r - P|,
// |r - A| <= s + |P - A| and |r - B| <= s + |P - B|, so the powers are at
// most a polynomial sum_k c_k s^k (c_k >= 0), and
//   s^k e^(-p s^2) <= (k / (2 p (1 - theta) e))^(k/2) e^(-theta p s^2).
// Every |chi_a chi_b|(r) is then bounded by a sum of s Gaussians, one per
// primitive pair, of exponents q = theta p >= qmin and centres P within
// `spread` of `centre`. The potential of each is (2 pi / q) n F_0(q |P - C|^2),
// which falls with the distance, so at a distance d from `centre`
//   |V_ab(C)| <= M F_0(qmin max(0, d - spread)^2),  M = sum 2 pi n / q,
// near, inside or far from the pair alike (an erf-attenuated operator is
// smaller still). Of the two theta, the small one is tighter at the pair,
// the large one away from it.
constexpr double envelope_theta[2] = {0.5, 0.9};

// The pair's charge bound (gradient screening),
//   charge = sum_i |2 pi / p_i c_a c_b exp(-mu_i R^2)| max_ab |E_ab,000|,
// bounds the Boys factor by 1 (max |E| taken as 1 for one-centre pairs, whose
// monopole can vanish by symmetry while the potential does not), and the
// envelope above (K screening).
struct PairBound {
  double charge{0};
  double M[2]{0, 0}, qmin[2]{0, 0}, spread{0};
  std::array<double, 3> centre{0, 0, 0};
  bool any{false};
  std::vector<std::array<double, 7>> prims; // p, prefactor, P, a, b
};

template <int LA, int LB> PairBound pair_bound(const Shell &sa, const Shell &sb, bool pure) {
  constexpr int NCA = ncart(LA), NCB = ncart(LB);
  PairBound out;
  const auto &A = sa.center, &B = sb.center;
  const double AB2 =
      (A[0] - B[0]) * (A[0] - B[0]) + (A[1] - B[1]) * (A[1] - B[1]) + (A[2] - B[2]) * (A[2] - B[2]);
  const bool one_centre = AB2 == 0.0;
  const double ang = angular_factor<LA>(pure) * angular_factor<LB>(pure);
  struct Env {
    double n[2], p;
    std::array<double, 3> P;
  };
  std::vector<Env> env;
  for (size_t i = 0; i < sa.exponents.size(); ++i)
    for (size_t j = 0; j < sb.exponents.size(); ++j) {
      const double a = sa.exponents[i], b = sb.exponents[j], p = a + b;
      const double cc = sa.coefficients[i] * sb.coefficients[j];
      const double pref = std::abs(2.0 * detail::pi / p * cc) * std::exp(-a * b / p * AB2);
      if (pref < 1e-18)
        continue;
      std::array<double, 3> P;
      HermiteE1D<LA, LB, double> E[3];
      for (int d = 0; d < 3; ++d) {
        P[d] = (a * A[d] + b * B[d]) / p;
        E[d].compute(0.5 / p, P[d] - A[d], P[d] - B[d]);
      }
      double emax = 1.0;
      if (!one_centre) {
        double e000[NCA * NCB];
        for (int ia = 0; ia < NCA; ++ia)
          for (int ib = 0; ib < NCB; ++ib) {
            const auto ii = cart_powers(LA, ia), jj = cart_powers(LB, ib);
            e000[ia * NCB + ib] = E[0](ii.x, jj.x, 0) * E[1](ii.y, jj.y, 0) * E[2](ii.z, jj.z, 0);
          }
        emax = 0.0;
        detail::transform_pair<LA, LB>(
            pure, e000, [&](int, int, double v) { emax = std::max(emax, std::abs(v)); });
      }
      out.any = true;
      out.charge += pref * emax;
      out.prims.push_back(
          {p, 2.0 * detail::pi / p * cc * std::exp(-a * b / p * AB2), P[0], P[1], P[2], a, b});
      // (s + |PA|)^la (s + |PB|)^lb = sum_k c_k s^k
      const double pa = b / p * std::sqrt(AB2), pb = a / p * std::sqrt(AB2);
      double c[LA + LB + 1] = {};
      c[0] = 1.0;
      int deg = 0;
      for (int f = 0; f < LA + LB; ++f) {
        const double t = f < LA ? pa : pb;
        for (int k = deg + 1; k > 0; --k)
          c[k] = c[k] * t + c[k - 1];
        c[0] *= t;
        ++deg;
      }
      Env e{{0.0, 0.0}, p, P};
      for (int v = 0; v < 2; ++v) {
        const double th = envelope_theta[v];
        double poly = c[0];
        for (int k = 1; k <= LA + LB; ++k)
          poly += c[k] * std::pow(k / (2.0 * p * (1.0 - th) * std::exp(1.0)), 0.5 * k);
        e.n[v] = std::abs(cc) * ang * std::exp(-a * b / p * AB2) * poly;
      }
      env.push_back(e);
    }
  if (env.empty())
    return out;
  // centre: the most diffuse primitive pair's
  double pmin = env[0].p;
  out.centre = env[0].P;
  for (const auto &e : env)
    if (e.p < pmin) {
      pmin = e.p;
      out.centre = e.P;
    }
  for (int v = 0; v < 2; ++v)
    out.qmin[v] = envelope_theta[v] * pmin;
  for (const auto &e : env) {
    for (int v = 0; v < 2; ++v)
      out.M[v] += 2.0 * detail::pi * e.n[v] / (envelope_theta[v] * e.p);
    const double dx = e.P[0] - out.centre[0], dy = e.P[1] - out.centre[1],
                 dz = e.P[2] - out.centre[2];
    out.spread = std::max(out.spread, std::sqrt(dx * dx + dy * dy + dz * dz));
  }
  return out;
}
PairBound pair_bound(const Shell &sa, const Shell &sb, bool pure) {
  PairBound r;
  detail::dispatch_l<max_l_ao + 1>(sa.l, [&](auto LA) {
    detail::dispatch_l<max_l_ao + 1>(sb.l, [&](auto LB) {
      if constexpr (LA() >= LB())
        r = pair_bound<LA(), LB()>(sa, sb, pure);
    });
  });
  return r;
}

} // namespace

namespace detail {

double cosx_envelope_bound(const Shell &a, const Shell &b, bool pure,
                           const std::array<double, 3> &C) {
  const auto pb = a.l >= b.l ? pair_bound(a, b, pure) : pair_bound(b, a, pure);
  if (!pb.any)
    return 0.0;
  const double dx = pb.centre[0] - C[0], dy = pb.centre[1] - C[1], dz = pb.centre[2] - C[2];
  const double d = std::max(0.0, std::sqrt(dx * dx + dy * dy + dz * dz) - pb.spread);
  double v = 1e300;
  for (int t = 0; t < 2; ++t) {
    const double x = pb.qmin[t] * d * d;
    v = std::min(
        v, pb.M[t] * (x < 1e-12 ? 1.0 : 0.5 * std::sqrt(detail::pi / x) * std::erf(std::sqrt(x))));
  }
  return v;
}

double cosx_max_row_sum(const Matrix &S) {
  const int n = int(S.extent(0));
  double rmax = 0.0;
  Kokkos::parallel_reduce(
      "kint::cosx::row_sums", Range<>(0, n),
      KOKKOS_LAMBDA(const int i, double &m) {
        double s = 0.0;
        for (int j = 0; j < n; ++j)
          s += Kokkos::fabs(S(i, j));
        m = Kokkos::fmax(m, s);
      },
      Kokkos::Max<double>(rmax));
  return rmax;
}

void cosx_to_float(const double *x, float *y, size_t n) {
  Kokkos::parallel_for(
      "kint::cosx::to_float", Range<>(0, n), KOKKOS_LAMBDA(const size_t i) { y[i] = float(x[i]); });
}

void cosx_to_double(const float *x, double *y, size_t n) {
  Kokkos::parallel_for(
      "kint::cosx::to_double", Range<>(0, n),
      KOKKOS_LAMBDA(const size_t i) { y[i] = double(x[i]); });
}

namespace {
template <typename T> void sum_slabs(T *G, size_t slab, int ns) {
  Kokkos::parallel_for(
      "kint::cosx::sum_slabs", Range<>(0, slab), KOKKOS_LAMBDA(const size_t i) {
        T s = G[i];
        for (int k = 1; k < ns; ++k)
          s += G[i + k * slab];
        G[i] = s;
      });
}
} // namespace

void cosx_sum_slabs(double *G, size_t slab, int ns) { sum_slabs(G, slab, ns); }

void cosx_histogram(const CosxClassData &cd, const double *sphere, int b0, int nb, int nshell,
                    const float *nF, double *hist) {
  // each thread's items into its own row of bins, the rows then summed in
  // order, a bin per thread
  using Policy = Kokkos::TeamPolicy<ExecSpace>;
  constexpr int T = device_build ? 128 : 1;
  using Rows =
      Kokkos::View<double **, Kokkos::LayoutRight, typename ExecSpace::scratch_memory_space,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  Kokkos::parallel_for(
      "kint::cosx::histogram",
      Policy(nb, T).set_scratch_size(0, Kokkos::PerTeam(Rows::shmem_size(T, COSX_NBIN))),
      KOKKOS_LAMBDA(const Policy::member_type &t) {
        const int bl = t.league_rank(), r = t.team_rank(), nt = t.team_size();
        const double *sd = sphere + 5 * size_t(b0 + bl);
        const float sph[4] = {float(sd[0]), float(sd[1]), float(sd[2]), float(sd[3])};
        const float *n = nF + size_t(bl) * nshell;
        Rows rows(t.team_scratch(0), nt, COSX_NBIN);
        for (int k = 0; k < COSX_NBIN; ++k)
          rows(r, k) = 0.0;
        for (int ip = r; ip < cd.npairs; ip += nt) {
          const int a = cd.pa[ip], b = cd.pb[ip];
          const float v =
              cosx_item_bound(cd.screen + COSX_SCREEN * size_t(ip), sph, n[a], n[b], a == b);
          rows(r, cosx_bin(v)) += double(v);
        }
        t.team_barrier();
        double *h = hist + size_t(bl) * COSX_NBIN;
        for (int k = r; k < COSX_NBIN; k += nt) {
          double s = 0.0;
          for (int q = 0; q < nt; ++q)
            s += rows(q, k);
          h[k] += s;
        }
      });
}

void cosx_select(const double *hist, int nb, double budget, double *q, double *carry, int *sel) {
  // q[k]: sum over batches of the square of their bins' sums up to k
  Kokkos::parallel_for(
      "kint::cosx::bins", Range<>(0, COSX_NBIN), KOKKOS_LAMBDA(const int k) {
        double s = 0.0;
        for (int b = 0; b < nb; ++b) {
          double t = 0.0;
          for (int j = 0; j <= k; ++j)
            t += hist[size_t(b) * COSX_NBIN + j];
          s += t * t;
        }
        q[k] = s;
      });
  // the most bins, from the smallest, within the budget (with what earlier
  // chunks left of theirs)
  Kokkos::parallel_for(
      "kint::cosx::select", Range<>(0, 1), KOKKOS_LAMBDA(const int) {
        const double avail = budget + *carry;
        int i = -1;
        while (avail > 0.0 && i + 1 < COSX_NBIN && q[i + 1] <= avail)
          ++i;
        *sel = i;
        *carry = avail - (i >= 0 ? q[i] : 0.0);
      });
}
void cosx_sum_slabs(float *G, size_t slab, int ns) { sum_slabs(G, slab, ns); }

} // namespace detail

void COSXPlan::Impl::collocate(int g0, int np, double *X) const {
#if !KINT_DEVICE
  using K = detail::CollocationSimdKernel;
  const int nt = (np + K::TILE - 1) / K::TILE;
  K k{ao.device(), ao.pure(), grid.device().points, g0, np, nt, np, X};
  Kokkos::parallel_for("kint::cosx::collocation", Range<>(0, ao.nshells() * nt), k);
#else
  detail::CollocationKernel k{ao.device(), ao.pure(), grid.device().points, g0, np, np, X};
  Kokkos::parallel_for(
      "kint::cosx::collocation",
      Kokkos::MDRangePolicy<ExecSpace,
                            Kokkos::Rank<2, Kokkos::Iterate::Left, Kokkos::Iterate::Left>>(
          {0, 0}, {np, ao.nshells()}),
      k);
#endif
}

void COSXPlan::Impl::esp_chunk(int b0, int nb, int g0, int chunk_ld, const void *Fv, void *G,
                               const detail::CosxScreen &sc, bool f32, double omega2,
                               const detail::CosxMulti &multi) const {
  const auto &gd = grid.device();
  detail::CosxEspLaunch L{};
  L.gd = {gd.points.data(), gd.batch_offset.data(), gd.batch_sphere.data()};
  L.first_bf = ao.device().first_bf.data();
  L.centers = centers.data();
  L.boys_f32 = boys.data_f32.data();
  L.boys_f64 = boys.data.data();
  L.rys_f32 = f32 ? RysTable::f32().data() : nullptr;
  L.rys_f64 = rys.data.data();
  L.maxF = sc.maxF;
  L.nF = sc.nF;
  L.sel = sc.sel;
  L.F = Fv;
  L.G = G;
  L.nbf = ao.nbf();
  L.nshell = ao.nshells();
  L.b0 = b0;
  L.nb = nb;
  L.g0 = g0;
  L.ld = chunk_ld;
  L.nslab = multi.nslab > 0 ? multi.nslab : nslab;
  L.max_batch = grid.max_batch_size();
  L.slab = multi.nd > 1 ? multi.slab : size_t(chunk_ld) * ao.nbf();
  L.ldf = multi.ldf;
  L.fp = multi.fp;
  L.product = sc.product;
  L.thr = sc.thr;
  L.omega2 = omega2;
  L.pure = ao.pure();
  for (size_t c = 0; c < classes.size(); ++c) {
    const auto [la, lb] = classes[c];
    const auto &cp = pairs[c];
    L.cd = {cp.pa.data(),   cp.pb.data(),    cp.prim_off.data(),  cp.screen.data(),
            cp.prim.data(), cp.primf.data(), int(cp.pa.extent(0))};
    const size_t nbatch = size_t(grid.nbatches());
    L.order = multi.nd > 1 || multi.in_order ? ident.data() : order.data() + c * nbatch;
    L.work = work.data() + c * nbatch * nslab;
    if (L.nslab != nslab)
      L.work = nullptr;
    L.algo = detail::potential_algo_runtime(la, lb);
    Kokkos::Timer ct;
    auto launch = [&](const detail::CosxEspLaunch &La) {
      detail::dispatch_l<max_l_ao + 1>(la, [&](auto LA) {
        detail::dispatch_l<LA() + 1>(lb, [&](auto LB) {
          if (f32)
            detail::launch_cosx_esp<LA(), LB(), float>(La);
          else
            detail::launch_cosx_esp<LA(), LB(), double>(La);
        });
      });
    };
    L.nd = multi.nd;
    L.fstride = multi.fstride;
    L.gstride = multi.gstride;
    launch(L);
    if (profile && std::getenv("KINT_PROFILE_CLASSES")) {
      ExecSpace().fence();
      std::printf("  esp (%d%d) pairs %6d  %8.3f ms\n", la, lb, int(cp.pa.extent(0)),
                  ct.seconds() * 1e3);
    }
  }
}

COSXPlan::COSXPlan(const Basis &ao, const MolecularGrid &grid, COSXOptions opts)
    : m_impl(std::make_unique<Impl>()) {
  auto &im = *m_impl;
  im.ao = ao;
  im.grid = grid;
  im.opts = opts;
  im.boys = BoysTable::instance();
  im.rys = RysTable::instance();
  im.profile = detail::profiling();
  if (ao.max_l() > max_l_ao)
    throw std::invalid_argument("kint::COSXPlan: angular momentum beyond max_l_ao");

  Kokkos::Timer setup;
  // Shell pairs by class (la >= lb, larger-l shell first), sorted by first shell.
  const auto &sh = ao.shells();
  const int nl = ao.max_l() + 1;
  const int nsh_tot = ao.nshells();
  const bool ao_pure = ao.pure();
  struct Rec {
    int a, b;
    PairBound pb;
  };
  std::vector<std::vector<Rec>> per_row(nsh_tot);
  Kokkos::parallel_for(
      "kint::cosx::pair_bounds",
      Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace, Kokkos::Schedule<Kokkos::Dynamic>>(
          0, nsh_tot),
      [&](const int i) {
        auto &row = per_row[i];
        row.reserve(i + 1);
        for (int j = 0; j <= i; ++j) {
          int a = i, b = j;
          if (sh[a].l < sh[b].l)
            std::swap(a, b);
          auto pb = pair_bound(sh[a], sh[b], ao_pure);
          if (!pb.any)
            continue;
          row.push_back({a, b, std::move(pb)});
        }
      });
  std::vector<std::vector<Rec>> buckets(nl * nl);
  for (int i = 0; i < nsh_tot; ++i)
    for (auto &r : per_row[i])
      buckets[sh[r.a].l * nl + sh[r.b].l].push_back(std::move(r));
  for (int la = 0; la < nl; ++la)
    for (int lb = 0; lb <= la; ++lb) {
      auto &bk = buckets[la * nl + lb];
      if (bk.empty())
        continue;
      std::stable_sort(bk.begin(), bk.end(), [](const Rec &x, const Rec &y) {
        return x.a != y.a ? x.a < y.a : x.b < y.b;
      });
      const size_t n = bk.size();
      size_t nprim = 0;
      for (auto &r : bk)
        nprim += r.pb.prims.size();
      CosxPairs cp;
      cp.pa = decltype(cp.pa)(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::cosx::pa"), n);
      cp.pb = decltype(cp.pb)(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::cosx::pb"), n);
      cp.prim_off = decltype(cp.prim_off)(
          Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::cosx::prim_off"), n + 1);
      cp.prim = decltype(cp.prim)(
          Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::cosx::prim"), nprim);
      auto hpo = Kokkos::create_mirror_view(cp.prim_off);
      auto hpr = Kokkos::create_mirror_view(cp.prim);
      hpo(0) = 0;
      for (size_t k = 0, q = 0; k < n; ++k) {
        const auto &A = sh[bk[k].a].center, &B = sh[bk[k].b].center;
        for (auto &pr : bk[k].pb.prims) {
          for (int c = 0; c < 5; ++c)
            hpr(q, c) = pr[c];
          for (int d = 0; d < 3; ++d) {
            hpr(q, 5 + d) = pr[2 + d] - A[d];
            hpr(q, 8 + d) = pr[2 + d] - B[d];
          }
          ++q;
        }
        hpo(k + 1) = int(q);
      }
      Kokkos::deep_copy(cp.prim_off, hpo);
      Kokkos::deep_copy(cp.prim, hpr);
      cp.ab =
          decltype(cp.ab)(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::cosx::ab"), nprim);
      {
        auto h = Kokkos::create_mirror_view(cp.ab);
        size_t q = 0;
        for (size_t k = 0; k < n; ++k)
          for (auto &pr : bk[k].pb.prims) {
            h(q, 0) = pr[5];
            h(q, 1) = pr[6];
            ++q;
          }
        Kokkos::deep_copy(cp.ab, h);
      }
      cp.primf = decltype(cp.primf)(
          Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::cosx::primf"), nprim);
      auto hpf = Kokkos::create_mirror_view(cp.primf);
      for (size_t k = 0, q = 0; k < n; ++k) {
        const auto &A = sh[bk[k].a].center, &B = sh[bk[k].b].center;
        for (auto &pr : bk[k].pb.prims) {
          hpf(q, 0) = float(pr[0]);
          hpf(q, 1) = float(pr[1]);
          for (int d = 0; d < 3; ++d) {
            const float hi = float(pr[2 + d]);
            hpf(q, 2 + d) = hi;
            hpf(q, 5 + d) = float(pr[2 + d] - double(hi));
            hpf(q, 8 + d) = float(pr[2 + d] - A[d]);
            hpf(q, 11 + d) = float(pr[2 + d] - B[d]);
          }
          hpf(q, 14) = float(0.5 / pr[0]);
          // the gradient's lowered-shell exponent: of B when lb < la
          hpf(q, 15) = float(lb < la ? pr[6] : pr[5]);
          ++q;
        }
      }
      Kokkos::deep_copy(cp.primf, hpf);
      auto hpa = Kokkos::create_mirror_view(cp.pa);
      auto hpb = Kokkos::create_mirror_view(cp.pb);
      cp.screen = decltype(cp.screen)(
          Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::cosx::screen"), n);
      auto hs = Kokkos::create_mirror_view(cp.screen);
      // the factor of each item's bound on |dK|_F: sqrt(nfa nfb) for the
      // functions' sums, the shells' F norms entering once each when a != b
      const double nf = std::sqrt(double(nbf_shell(la, ao.pure())) * nbf_shell(lb, ao.pure()));
      for (size_t k = 0; k < n; ++k) {
        hpa(k) = bk[k].a;
        hpb(k) = bk[k].b;
        const auto &pb = bk[k].pb;
        // float rounding of the bound is covered by a relative margin
        hs(k, 0) = float(pb.charge);
        hs(k, 1) = float(pb.M[0] * nf * (1.0 + 1e-5));
        hs(k, 2) = float(pb.qmin[0] * (1.0 - 1e-5));
        hs(k, 3) = float(pb.spread * (1.0 + 1e-5) + 1e-6);
        for (int d = 0; d < 3; ++d)
          hs(k, 4 + d) = float(pb.centre[d]);
        hs(k, 7) = float(pb.M[1] * nf * (1.0 + 1e-5));
        hs(k, 8) = float(pb.qmin[1] * (1.0 - 1e-5));
        for (int c = 9; c < detail::COSX_SCREEN; ++c)
          hs(k, c) = 0.0f;
      }
      Kokkos::deep_copy(cp.pa, hpa);
      Kokkos::deep_copy(cp.pb, hpb);
      Kokkos::deep_copy(cp.screen, hs);
      im.classes.push_back({la, lb});
      im.pairs.push_back(cp);
      im.npairs += int(n);
    }

  im.centers = decltype(im.centers)("kint::cosx::centers", ao.nshells());
  {
    auto h = Kokkos::create_mirror_view(im.centers);
    for (int i = 0; i < ao.nshells(); ++i)
      for (int d = 0; d < 3; ++d)
        h(i, d) = sh[i].center[d];
    Kokkos::deep_copy(im.centers, h);
  }

  // Chunks of whole batches, sized so X, F and G fit the workspace.
  const int nbf = ao.nbf(), nsh = ao.nshells();
  {
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, grid.device().batch_offset);
    im.batch_offset_host.assign(h.data(), h.data() + h.size());
  }
  // G slabs: teams that split one batch's pair list write separate slabs,
  // summed afterwards, so no update is ever shared between threads. Enough
  // slabs to fill the device, as far as the workspace allows.
  const size_t fixed = 3 * Workspace::bytes_for<double>(size_t(nbf) * nbf) + (1 << 20);
  const size_t avail = opts.workspace_limit > fixed ? opts.workspace_limit - fixed : 0;
  int nslab = 1;
  if constexpr (device_build) {
    // beyond two, zeroing and summing the slabs costs more than it gains
    const long want = ExecSpace().concurrency();
    nslab = int(std::clamp<long>((want + grid.npoints() - 1) / std::max(1, grid.npoints()), 1, 2));
    // at least the whole grid per chunk, else fewer slabs
    while (nslab > 1 && size_t(grid.npoints()) * nbf * (16 + 8 * size_t(nslab)) > avail)
      --nslab;
  }
  im.nslab = nslab;
  const int target = int(std::clamp<size_t>(avail / ((16 + 8 * size_t(nslab)) * size_t(nbf)),
                                            size_t(grid.max_batch_size()), size_t(grid.npoints())));
  im.chunk_batch.push_back(0);
  int maxpts = 0;
  for (int b = 0; b < grid.nbatches();) {
    const int s = im.batch_offset_host[b];
    int e = b + 1;
    while (e < grid.nbatches() && im.batch_offset_host[e + 1] - s <= target)
      ++e;
    maxpts = std::max(maxpts, im.batch_offset_host[e] - s);
    im.max_chunk_batches = std::max(im.max_chunk_batches, e - b);
    im.chunk_batch.push_back(e);
    b = e;
  }
  im.chunk_pts = maxpts;
  im.ws = Workspace((2 + nslab) * Workspace::bytes_for<double>(size_t(maxpts) * nbf) +
                    2 * Workspace::bytes_for<double>(size_t(nbf) * nbf) +
                    2 * Workspace::bytes_for<float>(size_t(nbf) * nbf) +
                    Workspace::bytes_for<float>(size_t(im.max_chunk_batches) * nsh) +
                    Workspace::bytes_for<double>(size_t(im.max_chunk_batches) * detail::COSX_NBIN) +
                    Workspace::bytes_for<double>(detail::COSX_NBIN) +
                    Workspace::bytes_for<double>(1) + Workspace::bytes_for<int>(1) + 4096);
  {
    const size_t nbatch = size_t(grid.nbatches()), ncls = im.classes.size();
    im.order_host.resize(ncls * nbatch);
    for (size_t c = 0; c < ncls; ++c)
      for (size_t b = 0; b < nbatch; ++b)
        im.order_host[c * nbatch + b] = int(b);
    im.order = Kokkos::View<int *, MemSpace>("kint::cosx::order", ncls * nbatch);
    im.work = Kokkos::View<int *, MemSpace>("kint::cosx::work", ncls * nbatch * nslab);
    Kokkos::deep_copy(
        im.order,
        Kokkos::View<const int *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
            im.order_host.data(), im.order_host.size()));
  }

  if (im.profile) {
    ExecSpace().fence();
    std::printf("COSX plan: pairs and layout %.1f ms\n", setup.seconds() * 1e3);
    setup.reset();
  }
  {
    // S_num = X^T X over the grid: |X|_2^2 is its largest eigenvalue, at
    // most its largest absolute row sum; with the overlap fit, Q = S_num^-1 S.
    Matrix Snum("kint::cosx::Snum", nbf, nbf);
    Workspace::Frame f(im.ws);
    auto X = im.ws.take<double>(size_t(maxpts) * nbf);
#if !KINT_DEVICE
    for (size_t c = 0; c + 1 < im.chunk_batch.size(); ++c) {
      const int g0 = im.batch_offset_host[im.chunk_batch[c]];
      const int np = im.batch_offset_host[im.chunk_batch[c + 1]] - g0;
      im.collocate(g0, np, X.data());
      linalg::syrk_lower(linalg::Op::T, nbf, np, 1.0, X.data(), np, c == 0 ? 0.0 : 1.0, Snum.data(),
                         nbf);
    }
    Kokkos::parallel_for("kint::cosx::sym_snum", Range<>(0, nbf), [=](const int j) {
      for (int i = 0; i < j; ++i)
        Snum(i, j) = Snum(j, i);
    });
#else
    for (size_t c = 0; c + 1 < im.chunk_batch.size(); ++c) {
      const int g0 = im.batch_offset_host[im.chunk_batch[c]];
      const int np = im.batch_offset_host[im.chunk_batch[c + 1]] - g0;
      im.collocate(g0, np, X.data());
      linalg::gemm(linalg::Op::T, linalg::Op::N, nbf, nbf, np, 1.0, X.data(), np, X.data(), np,
                   c == 0 ? 0.0 : 1.0, Snum.data(), nbf,
                   device_fp64_weak ? linalg::Precision::FP64Emulated : linalg::Precision::FP64);
    }
#endif
    im.xnorm = std::sqrt(detail::cosx_max_row_sum(Snum)) * (1.0 + 1e-12);
    if (opts.overlap_fit)
      im.Lsn = Snum;
    if (im.profile) {
      ExecSpace().fence();
      std::printf("COSX plan: numerical overlap %.1f ms\n", setup.seconds() * 1e3);
      setup.reset();
    }
  }
  if (opts.overlap_fit) {
    // factorised in place: Lsn is S_num's Cholesky factor
    Matrix Snum = im.Lsn;
    im.Q = IntegralPlan(ao).overlap();
    if (linalg::potrf_lower(nbf, Snum.data(), nbf) != 0)
      throw std::runtime_error("kint::COSXPlan: numerical overlap not positive definite");
    linalg::trsm_lower(linalg::Side::Left, linalg::Op::N, nbf, nbf, 1.0, Snum.data(), nbf,
                       im.Q.data(), nbf);
    linalg::trsm_lower(linalg::Side::Left, linalg::Op::T, nbf, nbf, 1.0, Snum.data(), nbf,
                       im.Q.data(), nbf);
    if (im.profile) {
      ExecSpace().fence();
      std::printf("COSX plan: overlap fit %.1f ms\n", setup.seconds() * 1e3);
    }
  }
}

COSXPlan::~COSXPlan() = default;
COSXPlan::COSXPlan(COSXPlan &&) noexcept = default;
COSXPlan &COSXPlan::operator=(COSXPlan &&) noexcept = default;
int COSXPlan::nshell_pairs() const { return m_impl->npairs; }
int COSXPlan::chunk_points() const { return m_impl->chunk_pts; }
const COSXPlan::Timings &COSXPlan::last_timings() const { return m_impl->t; }

namespace detail {
// Kt (+)= the chunk's fp32 K
struct CosxAddChunk {
  double *kt;
  const float *kf;
  bool first;
  KINT_FN void operator()(const size_t i) const { kt[i] = (first ? 0.0 : kt[i]) + double(kf[i]); }
};
// K = sym(Kt), or Kt itself for the sweep
struct CosxFinishK {
  Matrix K;
  const double *kt;
  int nbf;
  bool sweep;
  KINT_FN void operator()(const int i, const int j) const {
    K(i, j) = sweep ? kt[i + size_t(nbf) * j]
                    : 0.5 * (kt[i + size_t(nbf) * j] + kt[j + size_t(nbf) * i]);
  }
};
} // namespace detail

void COSXPlan::K(const Matrix &D, Matrix &K, bool incremental, double omega) const {
  // incremental builds screen alike
  (void)incremental;
  k_build(D, K, omega, false);
}

void COSXPlan::K_sweep(const Matrix &D, Matrix &K, double omega) const {
  k_build(D, K, omega, true);
}

void COSXPlan::k_build(const Matrix &D, Matrix &K, double omega, bool sweep) const {
  const auto &im = *m_impl;
  const int nbf = im.ao.nbf(), nsh = im.ao.nshells();
  if (K.extent(0) != size_t(nbf))
    K = Matrix("kint::K", nbf, nbf);
  Workspace &ws = im.ws;
  Workspace::Frame frame(ws);
  auto Dq = ws.take<double>(size_t(nbf) * nbf);
  auto Kt = ws.take<double>(size_t(nbf) * nbf);
  const bool f32 = im.opts.precision == COSXOptions::Precision::FP32;
  // F = X Dq and K = X^T G are fp64 GEMMs in either mode; fp32 mode converts
  // F to fp32 for the integrals and their G back into F's buffer.
  auto X = ws.take<double>(size_t(im.chunk_pts) * nbf);
  auto F = ws.take<double>(size_t(im.chunk_pts) * nbf);
  auto G = ws.take<double>(f32 ? 0 : size_t(im.chunk_pts) * nbf * im.nslab);
  auto Gf = ws.take<float>(f32 ? size_t(im.chunk_pts) * nbf * im.nslab : 0);
  auto Ff = ws.take<float>(f32 ? size_t(im.chunk_pts) * nbf : 0);
  // fp32 products: X and F in fp32 in F's buffer (unused in fp64), D_q and
  // the chunk's K in fp32 alongside
  const bool g32 = f32 && im.opts.fp32_products;
  auto Dqf = ws.take<float>(g32 ? size_t(nbf) * nbf : 0);
  auto Ktf = ws.take<float>(g32 ? size_t(nbf) * nbf : 0);
  float *Xf = g32 ? reinterpret_cast<float *>(F.data()) : nullptr;
  float *Fg = g32 ? Xf + size_t(im.chunk_pts) * nbf : Ff.data();
  const size_t mcb = size_t(im.max_chunk_batches);
  auto nF = ws.take<float>(mcb * nsh);
  auto hist = ws.take<double>(mcb * detail::COSX_NBIN);
  auto tot = ws.take<double>(detail::COSX_NBIN);
  auto carry = ws.take<double>(1);
  auto sel = ws.take<int>(1);
  Kokkos::deep_copy(carry, 0.0);
  const bool prof = im.profile;
  im.t = Timings{};
  Kokkos::Timer total, timer;
  auto lap = [&](double &acc) {
    if (prof) {
      ExecSpace().fence();
      acc += timer.seconds();
      timer.reset();
    }
  };
  if (im.Q.extent(0) && !sweep)
    linalg::gemm(linalg::Op::N, linalg::Op::N, nbf, nbf, nbf, 1.0, im.Q.data(), nbf, D.data(),
                 int(D.stride(1)), 0.0, Dq.data(), nbf);
  else
    Kokkos::deep_copy(
        Dq, Kokkos::View<const double *, MemSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                D.data(), size_t(nbf) * nbf));
  Kokkos::deep_copy(im.work, 0);
  if (g32)
    detail::cosx_to_float(Dq.data(), Dqf.data(), size_t(nbf) * nbf);
  const double npts = im.grid.npoints();
  // fp64-accurate either way; emulated where native fp64 is slow
  const auto gemm_prec =
      device_fp64_weak ? linalg::Precision::FP64Emulated : linalg::Precision::FP64;
  for (size_t c = 0; c + 1 < im.chunk_batch.size(); ++c) {
    const int b0 = im.chunk_batch[c], b1 = im.chunk_batch[c + 1];
    const int g0 = im.batch_offset_host[b0], np = im.batch_offset_host[b1] - g0;
    im.collocate(g0, np, X.data());
    lap(im.t.collocation);
    if (g32) {
      detail::cosx_to_float(X.data(), Xf, size_t(np) * nbf);
      linalg::gemm(linalg::Op::N, linalg::Op::N, np, nbf, nbf, 1.0f, Xf, np, Dqf.data(), nbf,
                   0.0f, Fg, np);
    } else {
      linalg::gemm(linalg::Op::N, linalg::Op::N, np, nbf, nbf, 1.0, X.data(), np, Dq.data(), nbf,
                   0.0, F.data(), np, gemm_prec);
      if (f32)
        detail::cosx_to_float(F.data(), Ff.data(), size_t(np) * nbf);
    }
    lap(im.t.fock_f);
    // the screen: the chunk's share of the tolerance (and what earlier
    // chunks left) spent on the items of smallest bound
    auto shell_norm = [&](auto *Fp) {
      using T = std::remove_const_t<std::remove_pointer_t<decltype(Fp)>>;
      detail::BatchShellNormKernel<T> mk{
          im.ao.device(), im.ao.pure(), im.grid.device().batch_offset, b0, g0, np, nsh, Fp,
          nF.data()};
      Kokkos::parallel_for(
          "kint::cosx::normF",
          Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>({0, 0}, {b1 - b0, nsh}), mk);
    };
    if (f32)
      shell_norm(static_cast<const float *>(Fg));
    else
      shell_norm(F.data());
    const auto &gd = im.grid.device();
    Kokkos::deep_copy(
        Kokkos::subview(hist, std::make_pair(size_t(0), size_t(b1 - b0) * detail::COSX_NBIN)), 0.0);
    for (const auto &cp : im.pairs)
      detail::cosx_histogram({cp.pa.data(), cp.pb.data(), cp.prim_off.data(), cp.screen.data(),
                              cp.prim.data(), cp.primf.data(), int(cp.pa.extent(0))},
                             gd.batch_sphere.data(), b0, b1 - b0, nsh, nF.data(), hist.data());
    // in squared |dG|_F units: (tolerance / |X|_2)^2 over the grid
    const double tg = im.opts.tolerance / im.xnorm;
    detail::cosx_select(hist.data(), b1 - b0, tg * tg * np / npts, tot.data(), carry.data(),
                        sel.data());
    detail::CosxScreen sc;
    sc.nF = nF.data();
    sc.sel = sel.data();
    const size_t slab = size_t(np) * nbf;
    auto zero_and_run = [&](auto Gv, const void *Fp) {
      using T = typename decltype(Gv)::value_type;
      Kokkos::deep_copy(Kokkos::subview(Gv, std::make_pair(size_t(0), slab * im.nslab)), T(0));
      lap(im.t.screen);
      im.esp_chunk(b0, b1 - b0, g0, np, Fp, Gv.data(), sc, f32, omega * omega);
      if (im.nslab > 1)
        detail::cosx_sum_slabs(Gv.data(), slab, im.nslab);
    };
    if (f32)
      zero_and_run(Gf, Fg);
    else
      zero_and_run(G, F.data());
    lap(im.t.esp);
    if (g32) {
      linalg::gemm(linalg::Op::T, linalg::Op::N, nbf, nbf, np, 1.0f, Xf, np, Gf.data(), np, 0.0f,
                   Ktf.data(), nbf);
      Kokkos::parallel_for("kint::cosx::add_chunk", Range<>(0, size_t(nbf) * nbf),
                           detail::CosxAddChunk{Kt.data(), Ktf.data(), c == 0});
    } else {
      if (f32)
        detail::cosx_to_double(Gf.data(), F.data(), slab);
      linalg::gemm(linalg::Op::T, linalg::Op::N, nbf, nbf, np, 1.0, X.data(), np,
                   f32 ? F.data() : G.data(), np, c == 0 ? 0.0 : 1.0, Kt.data(), nbf, gemm_prec);
    }
    lap(im.t.contract);
  }
  Kokkos::parallel_for("kint::cosx::symmetrise",
                       Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>({0, 0}, {nbf, nbf}),
                       detail::CosxFinishK{K, Kt.data(), nbf, sweep});
  im.reorder_batches();
  if (prof) {
    ExecSpace().fence();
    im.t.total = total.seconds();
    std::printf("COSX K %8.1f ms: collocation %.1f, F %.1f, screen %.1f, integrals %.1f, "
                "contract %.1f (%d points, %zu chunks)\n",
                im.t.total * 1e3, im.t.collocation * 1e3, im.t.fock_f * 1e3, im.t.screen * 1e3,
                im.t.esp * 1e3, im.t.contract * 1e3, im.grid.npoints(), im.chunk_batch.size() - 1);
  }
}

void COSXPlan::K(const std::vector<Matrix> &D, std::vector<Matrix> &K, double omega) const {
  const auto &im = *m_impl;
  const int nbf = im.ao.nbf(), nsh = im.ao.nshells(), nd = int(D.size());
  K.resize(nd);
  for (auto &k : K)
    if (k.extent(0) != size_t(nbf) || k.extent(1) != size_t(nbf))
      k = Matrix("kint::K", nbf, nbf);
  const bool batched = device_build && nd > 1 &&
                       im.opts.precision == COSXOptions::Precision::FP32 && im.opts.fp32_products;
  if (!batched) {
    for (int d = 0; d < nd; ++d)
      this->K(D[d], K[d], false, omega);
    return;
  }
  const int nbatch = im.grid.nbatches();
  im.ensure_ident();
  if (im.bws.capacity() == 0)
    im.bws = Workspace(im.opts.workspace_limit);
  Workspace &ws = im.bws;
  const size_t nn = size_t(nbf) * nbf;
  const int nslab = im.nslab;
  // densities per pass and points per chunk: the per-density matrices
  // (D, D_q, K in fp64, D_q and K in fp32) and per point X, X in fp32 and
  // F and G slabs in fp32 for each density
  const int max_batch = im.grid.max_batch_size();
  int ng = std::min(nd, 32);
  auto per_point = [&](int g) { return size_t(nbf) * (12 + 4 * size_t(g) * (1 + nslab)); };
  auto fixed = [&](int g) {
    return 3 * Workspace::bytes_for<double>(nn * g) + 2 * Workspace::bytes_for<float>(nn * g) +
           (size_t(8) << 20);
  };
  while (ng > 1 && fixed(ng) + per_point(ng) * size_t(4 * max_batch) > ws.capacity())
    ng /= 2;
  const size_t room = ws.capacity() > fixed(ng) ? ws.capacity() - fixed(ng) : 0;
  const int target = int(std::max<size_t>(max_batch, room / per_point(ng)));
  const auto gemm_prec =
      device_fp64_weak ? linalg::Precision::FP64Emulated : linalg::Precision::FP64;
  const double npts = im.grid.npoints();
  double tp[3] = {};
  int nchunk = 0;
  Kokkos::Timer pt;
  for (int d0 = 0; d0 < nd; d0 += ng) {
    const int g = std::min(ng, nd - d0);
    Workspace::Frame frame(ws);
    auto Dall = ws.take<double>(nn * g);
    auto Dq = ws.take<double>(nn * g);
    auto Kt = ws.take<double>(nn * g);
    auto Dqf = ws.take<float>(nn * g);
    auto Ktf = ws.take<float>(nn * g);
    for (int d = 0; d < g; ++d)
      Kokkos::deep_copy(
          Kokkos::View<double *, MemSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
              Dall.data() + nn * d, nn),
          Kokkos::View<const double *, MemSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
              D[d0 + d].data(), nn));
    if (im.Q.extent(0))
      linalg::gemm(linalg::Op::N, linalg::Op::N, nbf, nbf * g, nbf, 1.0, im.Q.data(), nbf,
                   Dall.data(), nbf, 0.0, Dq.data(), nbf, gemm_prec);
    else
      Kokkos::deep_copy(Dq, Dall);
    detail::cosx_to_float(Dq.data(), Dqf.data(), nn * g);
    Kokkos::deep_copy(Kt, 0.0);
    auto carry = ws.take<double>(1);
    Kokkos::deep_copy(carry, 0.0);
    for (int b0 = 0; b0 < nbatch;) {
      const int g0 = im.batch_offset_host[b0];
      int b1 = b0 + 1;
      while (b1 < nbatch && im.batch_offset_host[b1 + 1] - g0 <= target)
        ++b1;
      const int np = im.batch_offset_host[b1] - g0, nb = b1 - b0;
      Workspace::Frame cf(ws);
      auto X = ws.take<double>(size_t(np) * nbf);
      auto Xf = ws.take<float>(size_t(np) * nbf);
      const size_t slab1 = size_t(np) * nbf, slab = slab1 * g;
      auto Ff = ws.take<float>(slab);
      auto Gf = ws.take<float>(slab * nslab);
      auto nFd = ws.take<float>(size_t(nb) * nsh * g);
      auto nF = ws.take<float>(size_t(nb) * nsh);
      auto hist = ws.take<double>(size_t(nb) * detail::COSX_NBIN);
      auto tot = ws.take<double>(detail::COSX_NBIN);
      auto sel = ws.take<int>(1);
      im.collocate(g0, np, X.data());
      detail::cosx_to_float(X.data(), Xf.data(), slab1);
      linalg::gemm(linalg::Op::N, linalg::Op::N, np, nbf * g, nbf, 1.0f, Xf.data(), np,
                   Dqf.data(), nbf, 0.0f, Ff.data(), np);
      // the screen on the largest F of the densities
      for (int d = 0; d < g; ++d) {
        detail::BatchShellNormKernel<float> mk{im.ao.device(), im.ao.pure(),
                                               im.grid.device().batch_offset, b0, g0, np, nsh,
                                               Ff.data() + slab1 * d,
                                               nFd.data() + size_t(nb) * nsh * d};
        Kokkos::parallel_for("kint::cosx::normF",
                             Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>({0, 0}, {nb, nsh}),
                             mk);
      }
      {
        const float *a = nFd.data();
        float *m = nF.data();
        const size_t n1 = size_t(nb) * nsh;
        Kokkos::parallel_for(
            "kint::cosx::normF_max", Range<>(0, n1), KOKKOS_LAMBDA(const size_t i) {
              float v = a[i];
              for (int d = 1; d < g; ++d)
                v = Kokkos::fmax(v, a[i + n1 * d]);
              m[i] = v;
            });
      }
      const auto &gd = im.grid.device();
      Kokkos::deep_copy(hist, 0.0);
      for (const auto &cp : im.pairs)
        detail::cosx_histogram({cp.pa.data(), cp.pb.data(), cp.prim_off.data(), cp.screen.data(),
                                cp.prim.data(), cp.primf.data(), int(cp.pa.extent(0))},
                               gd.batch_sphere.data(), b0, nb, nsh, nF.data(), hist.data());
      const double tg = im.opts.tolerance / im.xnorm;
      detail::cosx_select(hist.data(), nb, tg * tg * np / npts, tot.data(), carry.data(),
                          sel.data());
      detail::CosxScreen sc;
      sc.nF = nF.data();
      sc.sel = sel.data();
      if (im.profile)
        Kokkos::fence(), tp[0] += pt.seconds(), pt.reset();
      Kokkos::deep_copy(Gf, 0.0f);
      detail::CosxMulti m;
      m.nd = g;
      m.ldf = np;
      m.fstride = slab1;
      m.gstride = slab1;
      m.slab = slab;
      im.esp_chunk(b0, nb, g0, np, Ff.data(), Gf.data(), sc, true, omega * omega, m);
      if (im.profile)
        Kokkos::fence(), tp[1] += pt.seconds(), pt.reset();
      ++nchunk;
      if (nslab > 1)
        detail::cosx_sum_slabs(Gf.data(), slab, nslab);
      linalg::gemm(linalg::Op::T, linalg::Op::N, nbf, nbf * g, np, 1.0f, Xf.data(), np, Gf.data(),
                   np, 0.0f, Ktf.data(), nbf);
      double *kt = Kt.data();
      const float *kf = Ktf.data();
      Kokkos::parallel_for(
          "kint::cosx::add_chunk", Range<>(0, nn * g),
          KOKKOS_LAMBDA(const size_t i) { kt[i] += double(kf[i]); });
      if (im.profile)
        Kokkos::fence(), tp[2] += pt.seconds(), pt.reset();
      b0 = b1;
    }
    for (int d = 0; d < g; ++d) {
      auto Kd = K[d0 + d];
      const double *kt = Kt.data() + nn * d;
      Kokkos::parallel_for(
          "kint::cosx::symmetrise",
          Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>({0, 0}, {nbf, nbf}),
          KOKKOS_LAMBDA(const int i, const int j) {
            Kd(i, j) = 0.5 * (kt[i + size_t(nbf) * j] + kt[j + size_t(nbf) * i]);
          });
    }
  }
  if (im.profile)
    std::printf("COSX K x%d (%d at a time, %d chunks): F and screen %.1f, integrals %.1f, "
                "contract %.1f ms\n",
                nd, ng, nchunk, 1e3 * tp[0], 1e3 * tp[1], 1e3 * tp[2]);
}

namespace {
struct Iota {
  Kokkos::View<int *, MemSpace> v;
  KINT_FN void operator()(const int i) const { v(i) = i; }
};
} // namespace

void COSXPlan::Impl::ensure_ident() const {
  const int nbatch = grid.nbatches();
  if (ident.extent(0) != size_t(nbatch)) {
    ident = Kokkos::View<int *, MemSpace>("kint::cosx::ident", nbatch);
    Kokkos::parallel_for("kint::cosx::iota", Range<>(0, nbatch), Iota{ident});
  }
}

void COSXPlan::Impl::reorder_batches() const {
  const size_t nbatch = size_t(grid.nbatches());
  auto w = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, work);
  double total = 0;
  std::vector<int> load(nbatch);
  for (size_t c = 0; c < classes.size(); ++c) {
    for (size_t b = 0; b < nbatch; ++b) {
      int sum = 0;
      for (int s = 0; s < nslab; ++s)
        sum += w((c * nbatch + b) * nslab + s);
      load[b] = sum;
      total += sum;
    }
    int *ord = order_host.data() + c * nbatch;
    for (size_t k = 0; k + 1 < chunk_batch.size(); ++k)
      std::stable_sort(ord + chunk_batch[k], ord + chunk_batch[k + 1],
                       [&](int x, int y) { return load[x] > load[y]; });
  }
  t.pairs_evaluated = total / (double(npairs) * double(nbatch));
  Kokkos::deep_copy(
      order, Kokkos::View<const int *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                 order_host.data(), order_host.size()));
}

Matrix COSXPlan::overlap_derivatives(const Matrix &Y, const std::vector<int> &shell_atom_h) const {
  using linalg::Op;
  using DV = Kokkos::View<double *, MemSpace>;
  using IV = Kokkos::View<int *, MemSpace>;
  const auto &im = *m_impl;
  const int nbf = im.ao.nbf(), nsh = im.ao.nshells();
  const auto &gd = im.grid.device();
  const int natom = int(gd.atoms.extent(0)), n3 = 3 * natom;
  const int nc = int(Y.extent(1));
  if (int(shell_atom_h.size()) != nsh)
    throw std::invalid_argument("kint::COSXPlan::overlap_derivatives: one atom per shell");
  if (int(Y.extent(0)) != nbf)
    throw std::invalid_argument("kint::COSXPlan::overlap_derivatives: Y has nbf rows");
  Kokkos::Timer timer;
  const bool pure = im.ao.pure();
  const auto bs = im.ao.device();
  auto upload_i = [](const std::vector<int> &h, const char *name) {
    IV d(name, std::max<size_t>(h.size(), 1));
    if (!h.empty())
      Kokkos::deep_copy(Kokkos::subview(d, std::make_pair(size_t(0), h.size())),
                        Kokkos::View<const int *, Kokkos::HostSpace,
                                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h.data(), h.size()));
    return d;
  };
  std::vector<int> abf_off(natom + 1, 0), abf, bf_atom(nbf);
  {
    std::vector<std::vector<int>> per(natom);
    for (int s = 0; s < nsh; ++s)
      for (int f = 0; f < nbf_shell(im.ao.shells()[s].l, pure); ++f) {
        per[shell_atom_h[s]].push_back(im.ao.first_bf()[s] + f);
        bf_atom[im.ao.first_bf()[s] + f] = shell_atom_h[s];
      }
    for (int A = 0; A < natom; ++A) {
      abf.insert(abf.end(), per[A].begin(), per[A].end());
      abf_off[A + 1] = int(abf.size());
    }
  }
  const IV d_abf_off = upload_i(abf_off, "kint::cosx::sx_abf_off"),
           d_abf = upload_i(abf, "kint::cosx::sx_abf"),
           d_bf_atom = upload_i(bf_atom, "kint::cosx::sx_bf_atom");
  using Policy = Range<>;
  using MD2L =
      Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Left, Kokkos::Iterate::Left>>;
  Kokkos::View<double *, MemSpace> becke_tab;
  if (natom > 1) {
    becke_tab = DV("kint::cosx::sx_becke_pairs", 5 * size_t(natom) * natom);
    Kokkos::parallel_for("kint::cosx::sx_becke_pairs", Policy(0, natom * natom),
                         detail::BeckePairTable<double>{gd.atoms, becke_tab.data(), natom});
  }
  const size_t ncx = size_t(nc) * n3;
  Matrix F("kint::cosx::sx_F", nbf, ncx);
  if (nc == 0 || nbf == 0)
    return F;

  // chunks of whole batches
  const int nbatch = im.grid.nbatches(), maxb = im.grid.max_batch_size();
  const size_t nn = size_t(nbf);
  const size_t per_point = sizeof(double) * (4 * nn + 2 * size_t(nc) + ncx + n3);
  const size_t budget =
      std::clamp<size_t>(linalg::free_bytes() / 4, size_t(1) << 29, size_t(4) << 30);
  const int target = int(std::clamp<size_t>(budget / per_point, size_t(maxb),
                                            size_t(im.grid.npoints())));
  const auto *bo = im.batch_offset_host.data();
  std::vector<int> batch_atom_h(nbatch);
  {
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, gd.batch_atom);
    for (int b = 0; b < nbatch; ++b)
      batch_atom_h[b] = h(b);
  }
  int npmax = 0;
  std::vector<int> chunk{0};
  for (int b = 0; b < nbatch;) {
    int e = b + 1;
    while (e < nbatch && bo[e + 1] - bo[b] <= target)
      ++e;
    npmax = std::max(npmax, bo[e] - bo[b]);
    chunk.push_back(e);
    b = e;
  }
  const size_t P1 = size_t(npmax);
  auto dv = [](const char *name, size_t n) { return DV(name, std::max<size_t>(n, 1)); };
  DV X = dv("sx_X", P1 * nn), Xd = dv("sx_Xd", 3 * P1 * nn),
     phiY = dv("sx_phiY", P1 * nc), wphiY = dv("sx_wphiY", P1 * nc), R = dv("sx_R", P1 * ncx),
     dW = dv("sx_dW", P1 * n3), bscr = dv("sx_becke_scratch", natom > 1 ? P1 * 6 * natom : 0);
  // per segment of one parent: (d_a phi)^T w phi Y, a = x, y, z
  DV M = dv("sx_M", 3 * nn * nc);

  for (size_t ci = 0; ci + 1 < chunk.size(); ++ci) {
    const int b0 = chunk[ci], b1 = chunk[ci + 1];
    const int g0 = bo[b0], np = bo[b1] - g0;
    const size_t blk = size_t(np) * nbf, cnp = size_t(np) * nc;
    std::vector<int> parent(np), seg_off{0}, seg_atom;
    for (int b = b0; b < b1; ++b) {
      for (int g = bo[b]; g < bo[b + 1]; ++g)
        parent[g - g0] = batch_atom_h[b];
      if (seg_atom.empty() || seg_atom.back() != batch_atom_h[b]) {
        if (!seg_atom.empty())
          seg_off.push_back(bo[b] - g0);
        seg_atom.push_back(batch_atom_h[b]);
      }
    }
    seg_off.push_back(np);
    const IV d_parent = upload_i(parent, "kint::cosx::sx_parent");
    const auto pts = gd.points;

    Kokkos::parallel_for("kint::cosx::sx_collocation", MD2L({0, 0}, {np, nsh}),
                         detail::CollocationGradKernel{bs, pure, pts, g0, np, blk, X.data(),
                                                       Xd.data(), false});
    linalg::gemm(Op::N, Op::N, np, nc, nbf, 1.0, X.data(), np, Y.data(), nbf, 0.0, phiY.data(),
                 np);
    {
      const double *p = phiY.data();
      double *wp = wphiY.data();
      Kokkos::parallel_for(
          "kint::cosx::sx_wphiY", Policy(0, cnp),
          KOKKOS_LAMBDA(const size_t i) { wp[i] = pts(g0 + int(i % np), 3) * p[i]; });
    }
    // -sum_(mu on A) d_a phi_mu Y_mu per coordinate (A, a), the points moving
    Kokkos::parallel_for("kint::cosx::sx_yk", Policy(0, size_t(np) * ncx),
                         detail::AtomDerivCoefKernel{Xd.data(), Y.data(), R.data(),
                                                     d_abf_off.data(), d_abf.data(), np, nbf, nc,
                                                     n3, blk});
    Kokkos::parallel_for("kint::cosx::sx_project", Policy(0, cnp),
                         detail::ProjectKernel{R.data(), d_parent.data(), np, nc, natom});
    if (natom > 1) {
      detail::BeckeGradKernel<double> bk{gd.atoms, gd.points, gd.batch_offset, gd.batch_atom,
                                         {},       {},        becke_tab.data(), natom, b0};
      Kokkos::parallel_for("kint::cosx::sx_becke", Policy(0, np),
                           detail::BeckeDerivPointKernel{bk, gd.points.data() + 4 * size_t(g0),
                                                         d_parent.data(), np, dW.data(),
                                                         bscr.data()});
    } else {
      Kokkos::deep_copy(Kokkos::subview(dW, std::make_pair(size_t(0), size_t(np) * n3)), 0.0);
    }
    // R_X = w Yk_X + dW_X phi Y, then F += phi^T R
    {
      double *r = R.data();
      const double *p = phiY.data(), *dw = dW.data();
      Kokkos::parallel_for(
          "kint::cosx::sx_R", Policy(0, size_t(np) * ncx), KOKKOS_LAMBDA(const size_t i) {
            const int g = int(i % np);
            const size_t rc = i / np;
            const int j = int(rc % nc), Xc = int(rc / nc);
            r[i] = pts(g0 + g, 3) * r[i] + dw[g + size_t(np) * Xc] * p[g + size_t(np) * j];
          });
    }
    linalg::gemm(Op::T, Op::N, nbf, int(ncx), np, 1.0, X.data(), np, R.data(), np, 1.0, F.data(),
                 nbf, device_fp64_weak ? linalg::Precision::FP64Emulated : linalg::Precision::FP64);
    // the rows of each function's atom: -(d_a phi)^T w phi Y, its sum over
    // the parent's points taken off the parent
    for (size_t s = 0; s + 1 < seg_off.size(); ++s) {
      const int q0 = seg_off[s], nq = seg_off[s + 1] - q0, P = seg_atom[s];
      linalg::gemm_strided_batched(Op::T, Op::N, nbf, nc, nq, 1.0, Xd.data() + q0, np,
                                   (long long)blk, wphiY.data() + q0, np, 0, 0.0, M.data(), nbf,
                                   (long long)(nn * nc), 3);
      const double *m = M.data();
      double *f = F.data();
      const int *ba = d_bf_atom.data();
      Kokkos::parallel_for(
          "kint::cosx::sx_rows", Policy(0, 3 * nn * nc), KOKKOS_LAMBDA(const size_t i) {
            const int mu = int(i % nbf);
            const size_t r = i / nbf;
            const int j = int(r % nc), a = int(r / nc);
            const int A = ba[mu];
            if (A == P)
              return;
            const double v = m[i];
            f[mu + nn * ((3 * size_t(A) + a) * nc + j)] -= v;
            f[mu + nn * ((3 * size_t(P) + a) * nc + j)] += v;
          });
    }
  }
  if (im.profile) {
    Kokkos::fence();
    std::printf("COSX overlap derivatives %.1f ms (%d columns, %zu chunks)\n",
                1e3 * timer.seconds(), nc, chunk.size() - 1);
  }
  return F;
}

} // namespace kint

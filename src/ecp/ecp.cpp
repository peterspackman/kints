// ECP integrals. The local (type 1) term is analytic: a three-centre
// overlap (r^0), Boys functions (r^-1) or G_m(T) = int_0^1 (1-v^2)^m
// exp(-T(1-v^2)) dv (r^-2), through Hermite expansions. The semilocal (type 2)
// term is half-numerical (Flores-Moreno et al., J. Comput. Chem. 27, 1009
// (2006)): angular parts exact from tables built on the host, radial
// integrals
//   int r^(N+n) exp(-zeta r^2 - a(r-|A|)^2 - b(r-|B|)^2) i~_la(2a|A|r) i~_lb(2b|B|r) dr
// by fixed-order Gauss-Legendre on a window around the integrand's peak,
// per primitive triple. One team per shell pair; angular momenta are run-time
// values throughout.
#include "core/dispatch.h"
#include "core/env.h"
#include "ecp/ecp_data.h"
#include "integrals/integral_plan.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <kint/ecp.h>
#include <kint/integrals.h>
#include <limits>
#include <stdexcept>

namespace kint {

namespace detail {
namespace {
template <typename T>
Kokkos::View<const T *, MemSpace> upload(const std::vector<T> &v, const char *name) {
  Kokkos::View<T *, MemSpace> d(name, v.size());
  Kokkos::deep_copy(
      d, Kokkos::View<const T *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(v.data(), v.size()));
  return d;
}

} // namespace
} // namespace detail

Matrix IntegralPlan::ecp(const std::vector<EcpCentre> &centres) const {
  using namespace detail::ecp;
  Kokkos::Timer prep;
  const Basis &ao = m_impl->ao;
  const int n = ao.nbf(), ns = ao.nshells(), nc = int(centres.size());
  Matrix out("kint::ecp", n, n);
  if (nc == 0)
    return out;
  const auto &shells = ao.shells();

  int max_L = 0;
  for (const auto &c : centres) {
    max_L = std::max(max_L, int(c.semilocal.size()));
    for (const auto &t : c.local)
      if (t.n < 0 || t.n > 2)
        throw std::runtime_error("kint::ecp: local terms need r^(n-2) with n in 0..2");
    for (const auto &ch : c.semilocal)
      for (const auto &t : ch)
        if (t.n < 0)
          throw std::runtime_error("kint::ecp: negative r exponent");
  }
  const int nsl = std::max(max_L, 1), nslot = max_L + 2;
  const int lmax = ao.max_l();
  if (max_L - 1 > detail::max_sl)
    throw std::runtime_error("kint::ecp: semilocal channel beyond compiled range");
  const Tables tab(lmax, max_L - 1);

  // terms, per centre: slot 0 local, slot l+1 semilocal l
  std::vector<int> chan_off(size_t(nc) * nslot + 1, 0), nchan(nc), tn;
  std::vector<double> tz, tc;
  for (int c = 0; c < nc; ++c) {
    const auto &C = centres[c];
    nchan[c] = int(C.semilocal.size()) + 1;
    for (int s = 0; s < nslot; ++s) {
      chan_off[c * nslot + s] = int(tn.size());
      const std::vector<EcpTerm> *ch =
          s == 0 ? &C.local : (s - 1 < int(C.semilocal.size()) ? &C.semilocal[s - 1] : nullptr);
      if (ch)
        for (const auto &t : *ch)
          if (t.coeff != 0.0) {
            tn.push_back(t.n);
            tz.push_back(t.zeta);
            tc.push_back(t.coeff);
          }
    }
  }
  chan_off[size_t(nc) * nslot] = int(tn.size());

  // Shells whose reach to a centre can matter, and their angular tables.
  std::vector<int64_t> ang_off(size_t(nc) * ns * nsl, -1);
  std::vector<double> ang;
  std::vector<std::vector<int>> active(nc);
  for (int c = 0; c < nc; ++c) {
    const auto &C = centres[c];
    double zmin = std::numeric_limits<double>::max(), dmax_coeff = 0.0;
    for (int s = 0; s < nslot; ++s)
      for (int k = chan_off[c * nslot + s]; k < chan_off[c * nslot + s + 1]; ++k) {
        zmin = std::min(zmin, tz[k]);
        dmax_coeff = std::max(dmax_coeff, std::abs(tc[k]));
      }
    if (dmax_coeff == 0.0)
      continue;
    const double zh = 0.5 * zmin;
    std::vector<double> bound(ns);
    double max_bound = -1e300;
    for (int s = 0; s < ns; ++s) {
      const auto &sh = shells[s];
      double d2 = 0.0;
      for (int k = 0; k < 3; ++k)
        d2 += (sh.center[k] - C.origin[k]) * (sh.center[k] - C.origin[k]);
      double b = -1e300;
      for (size_t i = 0; i < sh.exponents.size(); ++i) {
        const double a = sh.exponents[i];
        b = std::max(b, std::log(std::abs(sh.coefficients[i]) + 1e-300) - a * zh * d2 / (a + zh));
      }
      bound[s] = b + sh.l * std::log(2.0 + std::sqrt(d2));
      max_bound = std::max(max_bound, bound[s]);
    }
    const double log_thr = std::log(1e-20) - std::log(dmax_coeff) - std::log(1e4);
    const int L = int(C.semilocal.size());
    std::vector<std::pair<std::array<double, 3>, std::vector<std::vector<double>>>> dir_cache;
    for (int s = 0; s < ns; ++s) {
      if (bound[s] + max_bound < log_thr)
        continue;
      active[c].push_back(s);
      if (L == 0)
        continue;
      const auto &sh = shells[s];
      const double rel[3] = {sh.center[0] - C.origin[0], sh.center[1] - C.origin[1],
                             sh.center[2] - C.origin[2]};
      const double d = std::sqrt(rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2]);
      double dir[3] = {0, 0, 1};
      if (d > 0.0)
        for (int k = 0; k < 3; ++k)
          dir[k] = rel[k] / d;
      auto itc = std::find_if(dir_cache.begin(), dir_cache.end(),
                              [&](const auto &e) { return e.first == sh.center; });
      if (itc == dir_cache.end()) {
        std::vector<std::vector<double>> tabs(L);
        for (int l = 0; l < L; ++l)
          if (chan_off[c * nslot + l + 1] != chan_off[c * nslot + l + 2])
            tabs[l] = direction_table(tab, dir, l, lmax);
        dir_cache.emplace_back(sh.center, std::move(tabs));
        itc = dir_cache.end() - 1;
      }
      for (int l = 0; l < L; ++l) {
        if (itc->second[l].empty())
          continue;
        const auto G = shell_angular(tab, itc->second[l], lmax, sh.l, l, rel);
        ang_off[(size_t(c) * ns + s) * nsl + l] = int64_t(ang.size());
        ang.insert(ang.end(), G.begin(), G.end());
      }
    }
  }

  // Shell pairs with every centre both shells reach, the shell of higher l
  // first, sorted by class.
  std::vector<std::pair<int64_t, int>> pc;
  auto key = [&](int s1, int s2) {
    if (shells[s1].l < shells[s2].l || (shells[s1].l == shells[s2].l && s1 < s2))
      std::swap(s1, s2);
    const int cls = shells[s1].l * (detail::max_sl + 1 + lmax) + shells[s2].l;
    return (int64_t(cls) * ns + s1) * ns + s2;
  };
  for (int c = 0; c < nc; ++c)
    for (size_t i = 0; i < active[c].size(); ++i)
      for (size_t j = 0; j <= i; ++j)
        pc.push_back({key(active[c][i], active[c][j]), c});
  std::sort(pc.begin(), pc.end());
  std::vector<int> pairs_h, off_h{0}, cen_h, ipair_h;
  for (size_t k = 0; k < pc.size(); ++k) {
    if (k == 0 || pc[k].first != pc[k - 1].first) {
      if (k > 0)
        off_h.push_back(int(cen_h.size()));
      const int64_t sp = pc[k].first % (int64_t(ns) * ns);
      pairs_h.push_back(int(sp / ns));
      pairs_h.push_back(int(sp % ns));
    }
    cen_h.push_back(pc[k].second);
    ipair_h.push_back(int(pairs_h.size() / 2 - 1));
  }
  off_h.push_back(int(cen_h.size()));
  const int npair = int(pairs_h.size() / 2);
  if (npair == 0)
    return out;
  // Chunks of pairs of one class whose semilocal blocks fit the buffer.
  struct Chunk {
    int la, lb, p0, np;
  };
  std::vector<Chunk> chunks;
  const int64_t buf_limit = int64_t(1) << 24; // doubles
  int64_t nbuf = 0;
  for (int i = 0; i < npair;) {
    const int la = shells[pairs_h[2 * i]].l, lb = shells[pairs_h[2 * i + 1]].l;
    const int64_t per_item = int64_t(nsl) * ncart(la) * ncart(lb);
    int j = i;
    while (j < npair && shells[pairs_h[2 * j]].l == la && shells[pairs_h[2 * j + 1]].l == lb &&
           (j == i || (off_h[j + 1] - off_h[i]) * per_item <= buf_limit))
      ++j;
    chunks.push_back({la, lb, i, j - i});
    nbuf = std::max(nbuf, (off_h[j] - off_h[i]) * per_item);
    i = j;
  }

  Kokkos::View<int *[2], MemSpace> pairs("kint::ecp::pairs", npair);
  {
    auto h = Kokkos::create_mirror_view(pairs);
    for (int i = 0; i < npair; ++i) {
      h(i, 0) = pairs_h[2 * i];
      h(i, 1) = pairs_h[2 * i + 1];
    }
    Kokkos::deep_copy(pairs, h);
  }
  Kokkos::View<double *[3], MemSpace> origin("kint::ecp::origin", nc);
  {
    auto h = Kokkos::create_mirror_view(origin);
    for (int c = 0; c < nc; ++c)
      for (int k = 0; k < 3; ++k)
        h(c, k) = centres[c].origin[k];
    Kokkos::deep_copy(origin, h);
  }
  if (ang.empty())
    ang.push_back(0.0);
  if (tn.empty()) {
    tn.push_back(0);
    tz.push_back(0.0);
    tc.push_back(0.0);
  }
  detail::EcpData d{ao.device(),
                    pairs,
                    detail::upload(off_h, "kint::ecp::off"),
                    detail::upload(cen_h, "kint::ecp::centre"),
                    detail::upload(ipair_h, "kint::ecp::item_pair"),
                    origin,
                    detail::upload(nchan, "kint::ecp::nchan"),
                    detail::upload(chan_off, "kint::ecp::chan"),
                    detail::upload(tn, "kint::ecp::n"),
                    detail::upload(tz, "kint::ecp::zeta"),
                    detail::upload(tc, "kint::ecp::coeff"),
                    detail::upload(ang_off, "kint::ecp::ang_off"),
                    detail::upload(ang, "kint::ecp::ang"),
                    detail::upload(tab.leg_x, "kint::ecp::leg_x"),
                    detail::upload(tab.leg_w, "kint::ecp::leg_w"),
                    Kokkos::View<double *, MemSpace>("kint::ecp::buf", nbuf),
                    nslot,
                    nsl,
                    ns,
                    {}};
  std::vector<double> inv_k(detail::bessel_terms + 1, 0.0), inv_df;
  for (int k = 1; k <= detail::bessel_terms; ++k)
    inv_k[k] = 1.0 / k;
  for (int j = 0; j < detail::bessel_terms + max_l_ao + detail::max_sl + 2; ++j)
    inv_df.push_back(j == 0 ? 1.0 : inv_df.back() / (2 * j + 1));
  const auto inv_k_d = detail::upload(inv_k, "kint::ecp::inv_k");
  const auto inv_df_d = detail::upload(inv_df, "kint::ecp::inv_df");
  d.bessel = {inv_k_d.data(), inv_df_d.data()};
  const bool profile = detail::profiling();
  if (profile) {
    Kokkos::fence();
    std::printf("ecp: host prep %.3f s, %d pairs, %zu pair-centre items\n", prep.seconds(), npair,
                cen_h.size());
  }
  Kokkos::Timer kt;
  double t_semi = 0.0;
  for (const auto &ch : chunks)
    detail::dispatch_class<max_l_ao + 1>(ch.la, ch.lb, [&](auto LA, auto LB) {
      const int i0 = off_h[ch.p0], ni = off_h[ch.p0 + ch.np] - i0;
      if (max_L > 0) {
        Kokkos::Timer ct;
        detail::launch_ecp_semilocal<LA(), LB()>(d, i0, ni);
        if (profile) {
          Kokkos::fence();
          t_semi += ct.seconds();
        }
      }
      detail::launch_ecp_local<LA(), LB()>(d, m_impl->boys.data.data(), out, ao.pure(), max_L > 0,
                                           ch.p0, ch.np, i0, ni);
    });
  if (profile)
    std::printf("ecp: semilocal %.3f s in %zu chunks\n", t_semi, chunks.size());
  Kokkos::fence();
  if (profile)
    std::printf("ecp: total kernels %.3f s\n", kt.seconds());
  return out;
}

} // namespace kint

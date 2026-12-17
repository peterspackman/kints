// The XC kernel (second derivatives of n eps) against libxc's fxc, point by
// point, at well-conditioned densities: total densities 1e-4 to 10,
// polarisations within +-0.9, reduced gradients up to ~3 and tau above the
// von Weizsaecker bound.
#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstdio>
#include <kint/xc.h>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <xc.h>

using namespace kint;

namespace {

struct Case {
  std::string name;
  std::vector<std::pair<int, double>> terms;
};

const std::vector<Case> &cases() {
  static const std::vector<Case> c = {
      {"svwn5", {{1, 1.0}, {7, 1.0}}},
      {"lda_c_pw", {{12, 1.0}}},
      {"pbe", {{101, 1.0}, {130, 1.0}}},
      {"b88 lyp", {{106, 1.0}, {131, 1.0}}},
      {"b3lyp", {{402, 1.0}}},
      {"pbeh", {{406, 1.0}}},
      {"bp86", {{106, 1.0}, {132, 1.0}}},
      {"pw91", {{109, 1.0}, {134, 1.0}}},
      {"b97", {{407, 1.0}}},
      {"cam-b3lyp", {{433, 1.0}}},
      {"wb97x", {{464, 1.0}}},
      {"tpss", {{202, 1.0}, {231, 1.0}}},
      {"r2scan", {{497, 1.0}, {498, 1.0}}},
      {"m062x", {{450, 1.0}, {236, 1.0}}},
      {"wb97m-v", {{531, 1.0}}},
  };
  return c;
}

// libxc's fxc of the sum, rearranged into kint's packed Hessian per point.
std::vector<double> libxc_kernel(const std::vector<std::pair<int, double>> &terms, bool pol,
                                 xc::Family fam, int n, const std::vector<double> &rho,
                                 const std::vector<double> &sigma, const std::vector<double> &tau) {
  const int ns = pol ? 2 : 1, ng = pol ? 3 : 1;
  const int m = fam == xc::Family::MGGA ? 2 * ns + ng : fam == xc::Family::GGA ? ns + ng : ns;
  const int nh = m * (m + 1) / 2;
  std::vector<double> out(size_t(nh) * n, 0.0);
  const int r2 = pol ? 3 : 1, rs = pol ? 6 : 1, rt = pol ? 4 : 1, s2 = pol ? 6 : 1,
            st = pol ? 6 : 1, t2 = pol ? 3 : 1, sl = pol ? 6 : 1, l2 = pol ? 3 : 1;
  std::vector<double> v2rho2(r2 * n), v2rhosigma(rs * n), v2rholapl(rt * n), v2rhotau(rt * n),
      v2sigma2(s2 * n), v2sigmalapl(sl * n), v2sigmatau(st * n), v2lapl2(l2 * n),
      v2lapltau(rt * n), v2tau2(t2 * n), lapl(ns * n, 0.0);
  // index of the k-th input in kint's order: rho_s = s, sigma_k = ns + k,
  // tau_s = ns + ng + s
  auto at = [&](int i, int j) {
    if (i > j)
      std::swap(i, j);
    return i * m - i * (i - 1) / 2 + (j - i);
  };
  for (auto [id, f] : terms) {
    xc_func_type func;
    if (xc_func_init(&func, id, pol ? XC_POLARIZED : XC_UNPOLARIZED) != 0)
      throw std::runtime_error("libxc: no functional " + std::to_string(id));
    const int family = func.info->family;
    std::fill(v2rhosigma.begin(), v2rhosigma.end(), 0.0);
    std::fill(v2sigma2.begin(), v2sigma2.end(), 0.0);
    std::fill(v2rhotau.begin(), v2rhotau.end(), 0.0);
    std::fill(v2sigmatau.begin(), v2sigmatau.end(), 0.0);
    std::fill(v2tau2.begin(), v2tau2.end(), 0.0);
    if (family == XC_FAMILY_LDA)
      xc_lda_fxc(&func, n, rho.data(), v2rho2.data());
    else if (family == XC_FAMILY_MGGA || family == XC_FAMILY_HYB_MGGA)
      xc_mgga_fxc(&func, n, rho.data(), sigma.data(), lapl.data(), tau.data(), v2rho2.data(),
                  v2rhosigma.data(), v2rholapl.data(), v2rhotau.data(), v2sigma2.data(),
                  v2sigmalapl.data(), v2sigmatau.data(), v2lapl2.data(), v2lapltau.data(),
                  v2tau2.data());
    else
      xc_gga_fxc(&func, n, rho.data(), sigma.data(), v2rho2.data(), v2rhosigma.data(),
                 v2sigma2.data());
    xc_func_end(&func);
    const bool gga = fam != xc::Family::LDA && family != XC_FAMILY_LDA;
    const bool mgga = fam == xc::Family::MGGA &&
                      (family == XC_FAMILY_MGGA || family == XC_FAMILY_HYB_MGGA);
    for (int p = 0; p < n; ++p) {
      double *h = out.data() + size_t(nh) * p;
      for (int a = 0; a < ns; ++a)
        for (int b = a; b < ns; ++b)
          h[at(a, b)] += f * v2rho2[r2 * p + a + b];
      if (gga) {
        for (int a = 0; a < ns; ++a)
          for (int k = 0; k < ng; ++k)
            h[at(a, ns + k)] += f * v2rhosigma[rs * p + ng * a + k];
        for (int k = 0, q = 0; k < ng; ++k)
          for (int l = k; l < ng; ++l, ++q)
            h[at(ns + k, ns + l)] += f * v2sigma2[s2 * p + q];
      }
      if (mgga) {
        for (int a = 0; a < ns; ++a)
          for (int t = 0; t < ns; ++t)
            h[at(a, ns + ng + t)] += f * v2rhotau[rt * p + ns * a + t];
        for (int k = 0; k < ng; ++k)
          for (int t = 0; t < ns; ++t)
            h[at(ns + k, ns + ng + t)] += f * v2sigmatau[st * p + ns * k + t];
        for (int t = 0; t < ns; ++t)
          for (int u = t; u < ns; ++u)
            h[at(ns + ng + t, ns + ng + u)] += f * v2tau2[t2 * p + t + u];
      }
    }
  }
  return out;
}

template <typename T> Kokkos::View<T *, MemSpace> to_device(const std::vector<T> &v) {
  Kokkos::View<T *, MemSpace> d("d", std::max<size_t>(v.size(), 1));
  Kokkos::deep_copy(
      Kokkos::subview(d, std::make_pair(size_t(0), v.size())),
      Kokkos::View<const T *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
          v.data(), v.size()));
  return d;
}

} // namespace

TEST_CASE("XC kernel against libxc", "[xc][kernel]") {
  const bool pol = GENERATE(false, true);
  const int n = 2000;
  const int ns = pol ? 2 : 1, ng = pol ? 3 : 1;
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  std::vector<double> rho(ns * n), sigma(ng * n), tau(ns * n);
  for (int p = 0; p < n; ++p) {
    const double nt = std::pow(10.0, -4.0 + 5.0 * u(rng));
    const double z = pol ? 1.8 * u(rng) - 0.9 : 0.0;
    double r[2] = {0.5 * nt * (1 + z), 0.5 * nt * (1 - z)}, g[2];
    for (int s = 0; s < 2; ++s) {
      // reduced gradient s = |grad n| / (2 (3 pi^2)^(1/3) n^(4/3)) up to ~3
      const double red = 3.0 * u(rng);
      g[s] = red * 2.0 * std::cbrt(3.0 * M_PI * M_PI) * std::pow(2.0 * r[s], 4.0 / 3.0) / 2.0;
    }
    const double cosang = 2.0 * u(rng) - 1.0;
    if (pol) {
      rho[2 * p] = r[0];
      rho[2 * p + 1] = r[1];
      sigma[3 * p] = g[0] * g[0];
      sigma[3 * p + 1] = cosang * g[0] * g[1];
      sigma[3 * p + 2] = g[1] * g[1];
      for (int s = 0; s < 2; ++s)
        tau[2 * p + s] = g[s] * g[s] / (8.0 * r[s]) * (1.0 + 3.0 * u(rng)) +
                         0.3 * std::pow(r[s], 5.0 / 3.0) * u(rng);
    } else {
      rho[p] = nt;
      const double gt = g[0] + g[1];
      sigma[p] = gt * gt;
      tau[p] = gt * gt / (8.0 * nt) * (1.0 + 3.0 * u(rng)) + 0.3 * std::pow(nt, 5.0 / 3.0) * u(rng);
    }
  }
  for (const auto &c : cases()) {
    INFO(c.name << (pol ? " polarized" : " unpolarized"));
    std::vector<xc::Component> comps;
    for (auto [id, f] : c.terms)
      comps.push_back({id, f});
    xc::Functional f(comps);
    const int nh = f.kernel_size(pol);
    const auto ref = libxc_kernel(c.terms, pol, f.family(), n, rho, sigma, tau);
    auto drho = to_device(rho), dsig = to_device(sigma), dtau = to_device(tau);
    Kokkos::View<double *, MemSpace> dv2("v2", size_t(nh) * n);
    f.kernel(n, pol, drho.data(), dsig.data(), dtau.data(), dv2.data());
    std::vector<double> v2(size_t(nh) * n);
    Kokkos::deep_copy(Kokkos::View<double *, Kokkos::HostSpace,
                                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>(v2.data(), v2.size()),
                      dv2);
    // relative to the largest entry of the point's Hessian scaled by its
    // inputs (d2/dx_i dx_j x_i x_j), so entries of very different units compare
    const int m = int(std::lround((std::sqrt(8.0 * nh + 1) - 1) / 2));
    double worst = 0;
    int at = -1;
    for (int p = 0; p < n; ++p) {
      double x[7];
      for (int s = 0; s < ns; ++s)
        x[s] = rho[ns * p + s];
      for (int k = 0; k < ng && m > ns; ++k)
        x[ns + k] = std::sqrt(sigma[ng * p] * sigma[ng * p + ng - 1]) + 1e-300;
      for (int s = 0; s < ns && m > ns + ng; ++s)
        x[ns + ng + s] = tau[ns * p + s];
      double scale = 0;
      for (int i = 0, k = 0; i < m; ++i)
        for (int j = i; j < m; ++j, ++k)
          scale = std::max(scale, std::abs(ref[size_t(nh) * p + k]) * x[i] * x[j]);
      for (int i = 0, k = 0; i < m; ++i)
        for (int j = i; j < m; ++j, ++k) {
          const double d = std::abs(v2[size_t(nh) * p + k] - ref[size_t(nh) * p + k]) * x[i] * x[j];
          if (d > worst * scale) {
            worst = d / scale;
            at = p;
          }
        }
    }
    if (worst > 1e-9) {
      std::printf("%s %s: worst rel %.2e at point %d\n", c.name.c_str(), pol ? "pol" : "unpol",
                  worst, at);
      for (int k = 0; k < nh; ++k)
        std::printf("  %2d %.12e (libxc %.12e)\n", k, v2[size_t(nh) * at + k],
                    ref[size_t(nh) * at + k]);
    }
    CHECK(worst < 1e-9);
  }
}

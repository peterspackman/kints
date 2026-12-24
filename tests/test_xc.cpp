// XC functionals against libxc point by point, and the XC energy and
// potential of a density on a grid against a direct host quadrature with
// libxc.
#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstdio>
#include <kint/core/spherical.h>
#include <kint/xc.h>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <xc.h>

using namespace kint;

namespace {

// libxc reference of a weighted sum of functionals; gga and mgga say which
// inputs the sum reads (set by families()).
struct LibxcSum {
  std::vector<std::pair<int, double>> terms;
  bool gga{false}, mgga{false};
  void families() {
    gga = mgga = false;
    for (auto [id, f] : terms) {
      xc_func_type func;
      // a Catch2 assertion here sends nvcc's front end into a loop
      if (xc_func_init(&func, id, XC_UNPOLARIZED) != 0)
        throw std::runtime_error("libxc: no functional " + std::to_string(id));
      const int fam = func.info->family;
      xc_func_end(&func);
      if (fam == XC_FAMILY_MGGA || fam == XC_FAMILY_HYB_MGGA)
        mgga = true;
      if (fam != XC_FAMILY_LDA)
        gga = true;
    }
  }
  void evaluate(bool pol, int n, const double *rho, const double *sigma, const double *tau,
                double *exc, double *vrho, double *vsigma, double *vtau) const {
    const int ns = pol ? 2 : 1, ng = pol ? 3 : 1;
    std::fill(exc, exc + n, 0.0);
    std::fill(vrho, vrho + size_t(ns) * n, 0.0);
    if (gga)
      std::fill(vsigma, vsigma + size_t(ng) * n, 0.0);
    if (mgga)
      std::fill(vtau, vtau + size_t(ns) * n, 0.0);
    std::vector<double> e(n), vr(size_t(ns) * n), vs(size_t(ng) * n), vt(size_t(ns) * n),
        lapl(size_t(ns) * n, 0.0), vl(size_t(ns) * n);
    for (auto [id, f] : terms) {
      xc_func_type func;
      if (xc_func_init(&func, id, pol ? XC_POLARIZED : XC_UNPOLARIZED) != 0)
        throw std::runtime_error("libxc: no functional " + std::to_string(id));
      std::fill(vs.begin(), vs.end(), 0.0);
      std::fill(vt.begin(), vt.end(), 0.0);
      switch (func.info->family) {
      case XC_FAMILY_LDA:
        xc_lda_exc_vxc(&func, n, rho, e.data(), vr.data());
        break;
      case XC_FAMILY_MGGA:
      case XC_FAMILY_HYB_MGGA:
        xc_mgga_exc_vxc(&func, n, rho, sigma, lapl.data(), tau, e.data(), vr.data(), vs.data(),
                        vl.data(), vt.data());
        break;
      default:
        xc_gga_exc_vxc(&func, n, rho, sigma, e.data(), vr.data(), vs.data());
        break;
      }
      xc_func_end(&func);
      for (int i = 0; i < n; ++i)
        exc[i] += f * e[i];
      for (size_t i = 0; i < size_t(ns) * n; ++i)
        vrho[i] += f * vr[i];
      if (gga)
        for (size_t i = 0; i < size_t(ng) * n; ++i)
          vsigma[i] += f * vs[i];
      if (mgga)
        for (size_t i = 0; i < size_t(ns) * n; ++i)
          vtau[i] += f * vt[i];
    }
  }
};

template <typename T> Kokkos::View<T *, MemSpace> to_device(const std::vector<T> &v) {
  Kokkos::View<T *, MemSpace> d("d", std::max<size_t>(v.size(), 1));
  Kokkos::deep_copy(
      Kokkos::subview(d, std::make_pair(size_t(0), v.size())),
      Kokkos::View<const T *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
          v.data(), v.size()));
  return d;
}
template <typename T> std::vector<T> to_host(const Kokkos::View<T *, MemSpace> &d, size_t n) {
  std::vector<T> v(n);
  Kokkos::deep_copy(
      Kokkos::View<T *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(v.data(), n),
      Kokkos::subview(d, std::make_pair(size_t(0), n)));
  return v;
}

// Densities from 1e-9 to 1e3 (log-uniform), reduced gradients up to ~6,
// polarisations over [-1, 1], plus the edges libxc screens: densities at and
// below its thresholds, zero gradients, one spin empty.
void sample_points(bool pol, int n, std::vector<double> &rho, std::vector<double> &sigma,
                   std::vector<double> &tau) {
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> u(0, 1);
  const int ns = pol ? 2 : 1;
  rho.assign(size_t(ns) * n, 0.0);
  sigma.assign(size_t(pol ? 3 : 1) * n, 0.0);
  for (int i = 0; i < n; ++i) {
    double r = std::pow(10.0, -9.0 + 12.0 * u(rng));
    const int edge = i % 17;
    if (edge == 1)
      r = 1e-16;
    if (edge == 2)
      r = 3e-15;
    // grad n = s 2 (3 pi^2)^(1/3) n^(4/3) with s the reduced gradient
    auto grad = [&](double nn) {
      const double s = 6.0 * u(rng) * u(rng);
      const double g = s * 2.0 * std::cbrt(3.0 * M_PI * M_PI) * std::pow(nn, 4.0 / 3.0);
      double v[3] = {u(rng) - 0.5, u(rng) - 0.5, u(rng) - 0.5};
      const double nv = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
      return std::array<double, 3>{g * v[0] / nv, g * v[1] / nv, g * v[2] / nv};
    };
    if (!pol) {
      rho[i] = r;
      auto g = grad(r);
      sigma[i] = edge == 3 ? 0.0 : g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
    } else {
      double z = 2.0 * u(rng) - 1.0;
      if (edge == 4)
        z = 1.0;
      if (edge == 5)
        z = -1.0;
      if (edge == 6)
        z = 1.0 - 1e-15;
      if (edge == 7)
        z = 0.0;
      const double ra = 0.5 * r * (1 + z), rb = 0.5 * r * (1 - z);
      rho[2 * i] = ra;
      rho[2 * i + 1] = rb;
      auto ga = grad(std::max(ra, 1e-30)), gb = grad(std::max(rb, 1e-30));
      if (edge == 3)
        ga = gb = {0, 0, 0};
      sigma[3 * i] = ga[0] * ga[0] + ga[1] * ga[1] + ga[2] * ga[2];
      sigma[3 * i + 1] = ga[0] * gb[0] + ga[1] * gb[1] + ga[2] * gb[2];
      sigma[3 * i + 2] = gb[0] * gb[0] + gb[1] * gb[1] + gb[2] * gb[2];
    }
  }
  // tau_s from the von Weizsaecker bound tau_W = sigma_ss / (8 rho_s) up:
  // tau_W itself, tau_W + tau_unif (SCAN's alpha = 1, the uniform gas) and
  // tau_W (1 + 3u) + 2 v tau_unif, tau_unif = 3/10 (6 pi^2)^(2/3) rho_s^(5/3).
  // Unpolarized tau is the sum of the two equal spin parts.
  std::mt19937 trng(13);
  const double cf = 0.3 * std::pow(6.0 * M_PI * M_PI, 2.0 / 3.0);
  tau.assign(size_t(ns) * n, 0.0);
  for (int i = 0; i < n; ++i) {
    const double a = u(trng), b = u(trng), c = u(trng);
    for (int s = 0; s < ns; ++s) {
      const double rs = pol ? rho[2 * i + s] : rho[i] / 2;
      const double ss = pol ? sigma[3 * i + 2 * s] : sigma[i] / 4;
      if (rs <= 0)
        continue;
      const double tw = ss / (8 * rs), tu = cf * std::pow(rs, 5.0 / 3.0);
      double t;
      switch (i % 5) {
      case 0:
        t = tw;
        break;
      case 1:
        t = tw + tu * (1 + 1e-3 * (a - 0.5));
        break;
      default:
        t = tw * (1 + 3 * b) + 2 * c * tu;
        break;
      }
      tau[size_t(ns) * i + s] += pol ? t : 2 * t;
    }
  }
}

// libxc's rounding noise at each point and output: the largest change of
// its result when its inputs are scaled by 1 +- d, d from 1 ulp to 1e-13
// with a random sign per input, as first differences at d <= 4 ulp and as
// second differences f(1 + d) + f(1 - d) - 2 f (free of the first-order
// change) above. Where libxc's expressions cancel (series with large
// alternating coefficients; Stoll's opposite-spin part at |z| -> 1, a
// difference of nearly equal PW energies; branch points such as tau = tau_W)
// this exceeds the tolerances, and agreement is only defined up to it.
struct Outputs {
  std::vector<double> e, vr, vs, vt;
  Outputs(bool pol, int n)
      : e(n), vr(size_t(pol ? 2 : 1) * n), vs(size_t(pol ? 3 : 1) * n),
        vt(size_t(pol ? 2 : 1) * n) {}
};
Outputs libxc_noise(const LibxcSum &ref, bool pol, int n, const std::vector<double> &rho,
                    const std::vector<double> &sigma, const std::vector<double> &tau) {
  Outputs noise(pol, n), f0(pol, n), fp(pol, n), fm(pol, n);
  const double eps = 2.220446049250313e-16;
  // each term's noise, weighted, as the terms round independently
  for (auto [id, w] : ref.terms) {
    LibxcSum one{{{id, 1.0}}, ref.gga, ref.mgga};
    one.evaluate(pol, n, rho.data(), sigma.data(), tau.data(), f0.e.data(), f0.vr.data(),
                 f0.vs.data(), f0.vt.data());
    Outputs nt(pol, n);
    std::mt19937 rng(17);
    std::uniform_int_distribution<int> coin(0, 1);
    for (const double d : {eps, eps, 2 * eps, 2 * eps, 4 * eps, 4 * eps, 16 * eps, 64 * eps,
                           256 * eps, 1e-14, 1e-13, 1e-13}) {
      std::vector<double> r[2] = {rho, rho}, sg[2] = {sigma, sigma}, t[2] = {tau, tau};
      for (auto *v : {&r[0], &sg[0], &t[0]})
        for (auto &x : *v)
          x *= 1 + (coin(rng) ? d : -d);
      for (size_t k = 0; k < rho.size(); ++k)
        r[1][k] = 2 * rho[k] - r[0][k];
      for (size_t k = 0; k < sigma.size(); ++k)
        sg[1][k] = 2 * sigma[k] - sg[0][k];
      for (size_t k = 0; k < tau.size(); ++k)
        t[1][k] = 2 * tau[k] - t[0][k];
      one.evaluate(pol, n, r[0].data(), sg[0].data(), t[0].data(), fp.e.data(), fp.vr.data(),
                   fp.vs.data(), fp.vt.data());
      one.evaluate(pol, n, r[1].data(), sg[1].data(), t[1].data(), fm.e.data(), fm.vr.data(),
                   fm.vs.data(), fm.vt.data());
      for (auto m : {&Outputs::e, &Outputs::vr, &Outputs::vs, &Outputs::vt}) {
        const auto &a = fp.*m, &b = fm.*m, &c = f0.*m;
        auto &out = nt.*m;
        for (size_t k = 0; k < out.size(); ++k) {
          double x = std::abs(a[k] + b[k] - 2 * c[k]) / 2;
          if (d <= 4 * eps)
            x = std::max({x, std::abs(a[k] - c[k]), std::abs(b[k] - c[k])});
          out[k] = std::max(out[k], x);
        }
      }
    }
    for (auto m : {&Outputs::e, &Outputs::vr, &Outputs::vs, &Outputs::vt})
      for (size_t k = 0; k < (noise.*m).size(); ++k)
        (noise.*m)[k] += std::abs(w) * (nt.*m)[k];
  }
  return noise;
}

struct Named {
  std::string name;
  std::vector<std::pair<int, double>> terms;
  // Near full polarisation, libxc forms this functional's derivatives with
  // respect to the nearly empty spin from differences of nearly equal
  // energies (Stoll's opposite-spin part f(rs, z) - f_par of B97 and M06,
  // TPSS correlation's spin-resolved maxima of PBE), which round to
  // relative errors of order one in libxc itself; those outputs are only
  // required to be finite there.
  bool minority_ill_conditioned{false};
};

const std::vector<Named> &functionals() {
  static const std::vector<Named> f = {
      {"lda_x", {{1, 1.0}}},
      {"lda_c_vwn", {{7, 1.0}}},
      {"lda_c_vwn_rpa", {{8, 1.0}}},
      {"lda_c_vwn_3", {{30, 1.0}}},
      {"gga_x_pbe", {{101, 1.0}}},
      {"gga_x_b88", {{106, 1.0}}},
      {"gga_c_pbe", {{130, 1.0}}},
      {"gga_c_lyp", {{131, 1.0}}},
      {"svwn5", {{1, 1.0}, {7, 1.0}}},
      {"pbe0 (weighted)", {{101, 0.75}, {130, 1.0}}},
      {"b3lyp", {{402, 1.0}}},
      {"b3lyp5", {{475, 1.0}}},
      {"pbeh", {{406, 1.0}}},
      {"lda_c_pw", {{12, 1.0}}},
      {"gga_x_pw91", {{109, 1.0}}},
      {"gga_c_pw91", {{134, 1.0}}},
      {"gga_c_p86", {{132, 1.0}}},
      {"hyb_gga_xc_b97", {{407, 1.0}}, true},
      {"b3pw91", {{401, 1.0}}},
      {"bp86", {{106, 1.0}, {132, 1.0}}},
      {"mgga_x_tpss", {{202, 1.0}}},
      {"mgga_c_tpss", {{231, 1.0}}, true},
      {"mgga_x_r2scan", {{497, 1.0}}},
      {"mgga_c_r2scan", {{498, 1.0}}},
      {"hyb_mgga_x_m06_2x", {{450, 1.0}}},
      {"mgga_c_m06_2x", {{236, 1.0}}, true},
      {"tpss", {{202, 1.0}, {231, 1.0}}, true},
      {"r2scan", {{497, 1.0}, {498, 1.0}}},
      {"m062x", {{450, 1.0}, {236, 1.0}}, true},
      {"r2scan x + pbe c + slater (mixed families)", {{497, 0.5}, {130, 1.0}, {1, 0.5}}},
      {"gga_x_ityh", {{529, 1.0}}},
      {"cam-b3lyp", {{433, 1.0}}},
      {"wb97", {{463, 1.0}}, true},
      {"wb97x", {{464, 1.0}}, true},
      {"wb97x-v", {{466, 1.0}}, true},
      {"wb97m-v", {{531, 1.0}}, true},
      {"wb97x-d", {{471, 1.0}}, true},
      {"wb97x-d3", {{399, 1.0}}, true},
  };
  return f;
}

std::vector<xc::Component> comps(const std::vector<std::pair<int, double>> &t) {
  std::vector<xc::Component> c;
  for (auto [id, f] : t)
    c.push_back({id, f});
  return c;
}

} // namespace

TEST_CASE("XC functionals against libxc", "[xc]") {
  const bool pol = GENERATE(false, true);
  for (const auto &fn : functionals()) {
    INFO(fn.name << (pol ? " polarized" : " unpolarized"));
    const int n = 4000;
    std::vector<double> rho, sigma, tau;
    sample_points(pol, n, rho, sigma, tau);
    const int ns = pol ? 2 : 1, ng = pol ? 3 : 1;
    LibxcSum ref{fn.terms};
    ref.families();
    Outputs f0(pol, n);
    auto &e0 = f0.e, &vr0 = f0.vr, &vs0 = f0.vs, &vt0 = f0.vt;
    ref.evaluate(pol, n, rho.data(), sigma.data(), tau.data(), e0.data(), vr0.data(), vs0.data(),
                 vt0.data());
    const Outputs noise = libxc_noise(ref, pol, n, rho, sigma, tau);

    xc::Functional f(comps(fn.terms));
    CHECK(f.family() == (ref.mgga  ? xc::Family::MGGA
                         : ref.gga ? xc::Family::GGA
                                   : xc::Family::LDA));
    auto drho = to_device(rho), dsig = to_device(sigma), dtau = to_device(tau);
    Kokkos::View<double *, MemSpace> de("e", n), dvr("vr", ns * n), dvs("vs", ng * n),
        dvt("vt", ns * n);
    f.evaluate(n, pol, drho.data(), dsig.data(), dtau.data(), de.data(), dvr.data(), dvs.data(),
               dvt.data());
    auto e1 = to_host(de, n), vr1 = to_host(dvr, ns * n), vs1 = to_host(dvs, ng * n),
         vt1 = to_host(dvt, ns * n);

    // Relative to the size of each output at its point (exc: at least the
    // size of n^(1/3), Slater exchange's scale, as exc itself can cancel to
    // ~0). Points near full polarisation (a spin density below 1e-6 of the
    // total) or below 1e-7 total density are ill-conditioned in libxc's own
    // expressions (1 + z formed from (n_a - n_b) / n, differences of VWN
    // fits) and are held to 1e-9; vsigma and vtau, which grow as n^(-4/3)
    // and n^(-2/3), to 1e-10. A difference beyond that but within 4 times
    // libxc's own rounding noise at the point (libxc_noise) is counted and
    // reported, not failed.
    std::string summary;
    auto check = [&](const char *what, const std::vector<double> &a, const std::vector<double> &b,
                     const std::vector<double> &nz, int per, double tol, bool exc) {
      double worst = 0, worst_edge = 0, worst_noisy = 0;
      int at = -1, at_edge = -1, noisy = 0, skipped = 0, nonfinite = 0;
      for (int i = 0; i < n; ++i) {
        double nt = 0, nmin = 1e300;
        for (int s = 0; s < ns; ++s) {
          nt += rho[size_t(ns) * i + s];
          nmin = std::min(nmin, rho[size_t(ns) * i + s]);
        }
        const bool edge = nt < 1e-7 || (pol && nmin < 1e-6 * nt);
        const int minority = rho[size_t(ns) * i] < rho[size_t(ns) * i + ns - 1] ? 0 : 1;
        const bool skip_minority = fn.minority_ill_conditioned && pol && nmin < 1e-6 * nt;
        const double t = edge ? 1e-9 : tol;
        double scale = exc ? std::cbrt(nt) : 0.0;
        for (int q = 0; q < per; ++q)
          scale = std::max(scale, std::abs(b[size_t(per) * i + q]));
        for (int k = 0; k < per; ++k) {
          const size_t j = size_t(per) * i + k;
          // the spins component k depends on: vsigma (aa, ab, bb), else (a, b)
          const bool of_minority = per == 3 ? (k == 1 || k == 2 * minority) : k == minority;
          if (!exc && skip_minority && of_minority) {
            ++skipped;
            if (!std::isfinite(a[j]))
              ++nonfinite;
            continue;
          }
          const double diff = std::abs(a[j] - b[j]);
          const double err = diff / std::max(scale, 1e-300);
          if (err > t && diff <= 4 * nz[j]) {
            ++noisy;
            worst_noisy = std::max(worst_noisy, err);
            continue;
          }
          if (edge) {
            if (err > worst_edge) {
              worst_edge = err;
              at_edge = i;
            }
          } else if (err > worst) {
            worst = err;
            at = i;
          }
        }
      }
      if (skipped)
        std::printf("%s %s %s: %d values of a nearly empty spin required finite only\n",
                    fn.name.c_str(), pol ? "pol" : "unpol", what, skipped);
      CHECK(nonfinite == 0);
      if (noisy)
        std::printf("%s %s %s: %d values beyond the tolerance within libxc's rounding noise "
                    "(largest rel %.2e)\n",
                    fn.name.c_str(), pol ? "pol" : "unpol", what, noisy, worst_noisy);
      auto report = [&](const char *kind, double w, int i) {
        std::printf("%s %s %s worst%s rel %.2e at point %d: rho", fn.name.c_str(),
                    pol ? "pol" : "unpol", what, kind, w, i);
        for (int s = 0; s < ns; ++s)
          std::printf(" %.17g", rho[size_t(ns) * i + s]);
        std::printf(" sigma");
        for (int s = 0; s < ng; ++s)
          std::printf(" %.17g", sigma[size_t(ng) * i + s]);
        if (ref.mgga) {
          std::printf(" tau");
          for (int s = 0; s < ns; ++s)
            std::printf(" %.17g", tau[size_t(ns) * i + s]);
        }
        std::printf(" value");
        for (int k = 0; k < per; ++k)
          std::printf(" %.10e (libxc %.10e)", a[size_t(per) * i + k], b[size_t(per) * i + k]);
        std::printf("\n");
      };
      if (worst > tol && at >= 0)
        report("", worst, at);
      if (worst_edge > 1e-9 && at_edge >= 0)
        report(" edge", worst_edge, at_edge);
      CHECK(worst <= tol);
      CHECK(worst_edge <= 1e-9);
      char buf[64];
      std::snprintf(buf, sizeof buf, " %s %.1e/%.1e", what, worst, worst_edge);
      summary += buf;
    };
    check("exc", e1, e0, noise.e, 1, 1e-12, true);
    check("vrho", vr1, vr0, noise.vr, ns, 1e-12, false);
    if (ref.gga)
      check("vsigma", vs1, vs0, noise.vs, ng, 1e-10, false);
    if (ref.mgga)
      check("vtau", vt1, vt0, noise.vt, ns, 1e-10, false);
    // worst relative errors, normal/edge points
    std::printf("%-22s %-5s%s\n", fn.name.substr(0, 22).c_str(), pol ? "pol" : "unpol",
                summary.c_str());
  }
}

namespace {

// A water-like molecule plus a carbon, with s to f functions.
struct TestMol {
  std::vector<Atom> atoms = {{8, {0.0, 0.0, 0.22}},
                             {1, {0.0, 1.43, -0.89}},
                             {1, {0.0, -1.43, -0.89}},
                             {6, {2.9, 0.4, 1.3}}};
  std::vector<Shell> shells() const {
    std::vector<Shell> s;
    for (const auto &a : atoms) {
      const auto r = a.r;
      if (a.Z == 1) {
        s.push_back(Shell{0, r, {13.0, 1.96, 0.444}, {0.0197, 0.138, 0.478}});
        s.push_back(Shell{0, r, {0.122}, {0.3}});
        s.push_back(Shell{1, r, {0.8}, {1.0}});
      } else {
        s.push_back(
            Shell{0, r, {2266.0, 340.0, 77.0, 21.0, 6.6}, {0.0053, 0.039, 0.17, 0.47, 0.43}});
        s.push_back(Shell{0, r, {0.85, 0.27}, {0.5, 0.6}});
        s.push_back(Shell{1, r, {17.7, 3.86, 1.05}, {0.043, 0.23, 0.51}});
        s.push_back(Shell{1, r, {0.27}, {0.6}});
        s.push_back(Shell{2, r, {1.2}, {1.0}});
      }
    }
    s.push_back(Shell{3, atoms[0].r, {1.1}, {1.0}});
    s.push_back(Shell{4, atoms[3].r, {0.9}, {1.0}});
    return s;
  }
};

// phi and grad phi of every function at a point (host reference).
void basis_at(const std::vector<Shell> &sh, bool pure, const double *p, std::vector<double> &v,
              std::vector<double> &gx, std::vector<double> &gy, std::vector<double> &gz) {
  v.clear();
  gx.clear();
  gy.clear();
  gz.clear();
  for (const auto &s : sh) {
    const double d[3] = {p[0] - s.center[0], p[1] - s.center[1], p[2] - s.center[2]};
    const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    double R = 0, dR = 0;
    for (size_t k = 0; k < s.exponents.size(); ++k) {
      const double t = s.coefficients[k] * std::exp(-s.exponents[k] * r2);
      R += t;
      dR -= 2 * s.exponents[k] * t;
    }
    const int nc = ncart(s.l);
    std::vector<double> c[4];
    for (auto &x : c)
      x.resize(nc);
    for (int k = 0; k < nc; ++k) {
      const auto pw = cart_powers(s.l, k);
      const int e[3] = {pw.x, pw.y, pw.z};
      const double mono = std::pow(d[0], e[0]) * std::pow(d[1], e[1]) * std::pow(d[2], e[2]);
      c[0][k] = mono * R;
      for (int q = 0; q < 3; ++q) {
        double dm = e[q] == 0 ? 0.0 : e[q] * std::pow(d[q], e[q] - 1);
        for (int o = 0; o < 3; ++o)
          if (o != q)
            dm *= std::pow(d[o], e[o]);
        c[1 + q][k] = dm * R + mono * d[q] * dR;
      }
    }
    std::vector<double> *out[4] = {&v, &gx, &gy, &gz};
    for (int q = 0; q < 4; ++q) {
      const size_t base = out[q]->size();
      out[q]->resize(base + nbf_shell(s.l, pure));
      auto put = [&](int f, double x) { (*out[q])[base + f] = x; };
      auto get = [&](int k) { return c[q][k]; };
      switch (s.l) {
      case 0:
        to_shell_functions<0>(pure, get, put);
        break;
      case 1:
        to_shell_functions<1>(pure, get, put);
        break;
      case 2:
        to_shell_functions<2>(pure, get, put);
        break;
      case 3:
        to_shell_functions<3>(pure, get, put);
        break;
      case 4:
        to_shell_functions<4>(pure, get, put);
        break;
      }
    }
  }
}

} // namespace

TEST_CASE("XC energy and potential against a host quadrature", "[xc]") {
  const bool pure = GENERATE(true, false);
  const bool pol = GENERATE(false, true);
  TestMol mol;
  const auto sh = mol.shells();
  Basis ao(sh, pure);
  const int n = ao.nbf();

  // a grid made elsewhere: COSX level 2 points, passed in with their atoms
  auto cg = MolecularGrid::cosx(mol.atoms, 2);
  std::vector<std::array<double, 4>> pts(cg.npoints());
  std::vector<int> patom(cg.npoints());
  {
    auto hp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, cg.device().points);
    auto ho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, cg.device().batch_offset);
    auto ha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, cg.device().batch_atom);
    for (int b = 0; b < cg.nbatches(); ++b)
      for (int g = ho(b); g < ho(b + 1); ++g) {
        pts[g] = {hp(g, 0), hp(g, 1), hp(g, 2), hp(g, 3)};
        patom[g] = ha(b);
      }
  }
  auto grid = MolecularGrid::from_points(mol.atoms, pts, patom);
  const int ng = int(pts.size());

  // spin densities D_s = C_s C_s^T
  const int ns = pol ? 2 : 1;
  std::mt19937 rng(11);
  std::normal_distribution<double> gauss(0, 0.25);
  std::vector<std::vector<double>> Dh(ns, std::vector<double>(size_t(n) * n)), Ch(ns);
  for (int s = 0; s < ns; ++s) {
    const int no = s == 0 ? 6 : 4;
    auto &C = Ch[s];
    C.resize(size_t(n) * no);
    for (auto &c : C)
      c = gauss(rng);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        double v = 0;
        for (int k = 0; k < no; ++k)
          v += C[i + size_t(n) * k] * C[j + size_t(n) * k];
        Dh[s][i + size_t(n) * j] = (pol ? 1.0 : 2.0) * v;
      }
  }

  for (const auto &fn : functionals()) {
    if (fn.name != "svwn5" && fn.name != "gga_x_pbe" && fn.name != "b3lyp" && fn.name != "pbeh" &&
        fn.name != "tpss" && fn.name != "r2scan" && fn.name != "m062x" && fn.name != "wb97x" &&
        fn.name != "cam-b3lyp")
      continue;
    INFO(fn.name << " pure " << pure << " pol " << pol);
    // host reference
    LibxcSum ref{fn.terms};
    ref.families();
    const bool gga = ref.gga, mgga = ref.mgga;
    std::vector<double> rho(size_t(ns) * ng), sig(size_t(pol ? 3 : 1) * ng),
        grad(size_t(ns) * 3 * ng), tau(size_t(ns) * ng);
    std::vector<std::vector<double>> phi(ng), dphi[3];
    for (auto &d : dphi)
      d.resize(ng);
    for (int g = 0; g < ng; ++g) {
      basis_at(sh, pure, pts[g].data(), phi[g], dphi[0][g], dphi[1][g], dphi[2][g]);
      for (int s = 0; s < ns; ++s) {
        double r = 0, gr[3] = {0, 0, 0}, ta = 0;
        for (int i = 0; i < n; ++i) {
          double t = 0, dt[3] = {0, 0, 0};
          for (int j = 0; j < n; ++j) {
            t += Dh[s][i + size_t(n) * j] * phi[g][j];
            for (int d = 0; d < 3; ++d)
              dt[d] += Dh[s][i + size_t(n) * j] * dphi[d][g][j];
          }
          r += phi[g][i] * t;
          for (int d = 0; d < 3; ++d) {
            gr[d] += 2 * dphi[d][g][i] * t;
            ta += 0.5 * dphi[d][g][i] * dt[d];
          }
        }
        rho[size_t(ns) * g + s] = r;
        tau[size_t(ns) * g + s] = ta;
        for (int d = 0; d < 3; ++d)
          grad[(size_t(g) * ns + s) * 3 + d] = gr[d];
      }
      auto gd = [&](int a, int b) {
        const double *x = &grad[(size_t(g) * ns + a) * 3], *y = &grad[(size_t(g) * ns + b) * 3];
        return x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
      };
      if (pol) {
        sig[3 * g] = gd(0, 0);
        sig[3 * g + 1] = gd(0, 1);
        sig[3 * g + 2] = gd(1, 1);
      } else {
        sig[g] = gd(0, 0);
      }
    }
    std::vector<double> e(ng), vr(size_t(ns) * ng), vs(size_t(pol ? 3 : 1) * ng),
        vt(size_t(ns) * ng);
    ref.evaluate(pol, ng, rho.data(), sig.data(), tau.data(), e.data(), vr.data(), vs.data(),
                 vt.data());
    double Eref = 0;
    std::vector<std::vector<double>> Vref(ns, std::vector<double>(size_t(n) * n, 0.0));
    for (int g = 0; g < ng; ++g) {
      const double w = pts[g][3];
      double nt = 0;
      for (int s = 0; s < ns; ++s)
        nt += rho[size_t(ns) * g + s];
      Eref += w * nt * e[g];
      for (int s = 0; s < ns; ++s) {
        double c[3] = {0, 0, 0};
        if (gga)
          for (int d = 0; d < 3; ++d) {
            if (pol)
              c[d] = 2 * vs[3 * g + 2 * s] * grad[(size_t(g) * ns + s) * 3 + d] +
                     vs[3 * g + 1] * grad[(size_t(g) * ns + 1 - s) * 3 + d];
            else
              c[d] = 2 * vs[g] * grad[size_t(g) * 3 + d];
          }
        const double v = vr[size_t(ns) * g + s];
        const double t = mgga ? 0.5 * vt[size_t(ns) * g + s] : 0.0;
        for (int i = 0; i < n; ++i)
          for (int j = 0; j < n; ++j) {
            double x = v * phi[g][i] * phi[g][j];
            for (int d = 0; d < 3; ++d)
              x += c[d] * (dphi[d][g][i] * phi[g][j] + phi[g][i] * dphi[d][g][j]) +
                   t * dphi[d][g][i] * dphi[d][g][j];
            Vref[s][i + size_t(n) * j] += w * x;
          }
      }
    }

    xc::Functional f(comps(fn.terms));
    std::vector<Matrix> D(ns);
    for (int s = 0; s < ns; ++s) {
      D[s] = Matrix("D", n, n);
      Kokkos::deep_copy(D[s],
                        Kokkos::View<const double **, Kokkos::LayoutLeft, Kokkos::HostSpace,
                                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>(Dh[s].data(), n, n));
    }
    // factors D_s = L_s L_s^T, and a scaled copy that does not reproduce D
    auto factors = [&](double scale) {
      std::vector<Matrix> L(ns);
      for (int s = 0; s < ns; ++s) {
        const int no = int(Ch[s].size() / n);
        std::vector<double> l(Ch[s]);
        for (auto &x : l)
          x *= scale * (pol ? 1.0 : std::sqrt(2.0));
        L[s] = Matrix("L", n, no);
        Kokkos::deep_copy(L[s],
                          Kokkos::View<const double **, Kokkos::LayoutLeft, Kokkos::HostSpace,
                                       Kokkos::MemoryTraits<Kokkos::Unmanaged>>(l.data(), n, no));
      }
      return L;
    };
    auto run = [&](XCOptions o, double &E, std::vector<std::vector<double>> &Vh,
                   const std::vector<Matrix> &L = {}, bool used = false) {
      o.chunk_points = 700; // several chunks
      XCPlan plan(ao, grid, f, o);
      std::vector<Matrix> V;
      E = plan.vxc(D, V, L);
      Vh.assign(ns, std::vector<double>(size_t(n) * n));
      for (int s = 0; s < ns; ++s)
        Kokkos::deep_copy(Kokkos::View<double **, Kokkos::LayoutLeft, Kokkos::HostSpace,
                                       Kokkos::MemoryTraits<Kokkos::Unmanaged>>(Vh[s].data(), n, n),
                          V[s]);
      REQUIRE(plan.nchunks() > 1);
      CHECK(plan.last_used_factors() == used);
    };
    auto verr = [&](const std::vector<std::vector<double>> &A) {
      double e = 0, m = 0;
      for (int s = 0; s < ns; ++s)
        for (size_t k = 0; k < size_t(n) * n; ++k) {
          e = std::max(e, std::abs(A[s][k] - Vref[s][k]));
          m = std::max(m, std::abs(Vref[s][k]));
        }
      return e / m;
    };
    XCOptions o;
    o.basis_threshold = 1e-16;
    double E;
    std::vector<std::vector<double>> Vh;
    run(o, E, Vh);
    std::printf("%-16s pure %d pol %d: E %.12f ref %.12f (%.1e), V rel %.1e\n", fn.name.c_str(),
                pure, pol, E, Eref, std::abs(E - Eref), verr(Vh));
    CHECK(std::abs(E - Eref) <= 1e-11 * std::abs(Eref));
    CHECK(verr(Vh) <= 1e-11);
    // the density from its factors; and factors that do not reproduce D,
    // which must be ignored
    for (const double scale : {1.0, 1.1}) {
      XCOptions of = o;
      of.factors = XCOptions::Factors::Always;
      run(of, E, Vh, factors(scale), scale == 1.0);
      std::printf("%-16s   factors x%.1f: dE %.1e, V rel %.1e\n", fn.name.c_str(), scale,
                  std::abs(E - Eref), verr(Vh));
      CHECK(std::abs(E - Eref) <= 1e-11 * std::abs(Eref));
      CHECK(verr(Vh) <= 1e-11);
    }
    // default screening and mixed precision
    o = XCOptions{};
    run(o, E, Vh);
    std::printf("%-16s   screened 1e-12: dE %.1e, V rel %.1e\n", fn.name.c_str(),
                std::abs(E - Eref), verr(Vh));
    CHECK(std::abs(E - Eref) <= 1e-9 * std::abs(Eref));
    CHECK(verr(Vh) <= 1e-9);
    o.precision = XCOptions::Precision::Mixed;
    run(o, E, Vh);
    std::printf("%-16s   mixed: dE %.1e, V rel %.1e\n", fn.name.c_str(), std::abs(E - Eref),
                verr(Vh));
    CHECK(std::abs(E - Eref) <= 1e-9 * std::abs(Eref));
    CHECK(verr(Vh) <= 1e-5);
    // the density's product in fp32 too, then the same plan in fp64
    o.precision = XCOptions::Precision::FP32;
    run(o, E, Vh);
    std::printf("%-16s   fp32: dE %.1e, V rel %.1e\n", fn.name.c_str(), std::abs(E - Eref),
                verr(Vh));
    CHECK(std::abs(E - Eref) <= 1e-6 * std::abs(Eref));
    CHECK(verr(Vh) <= 1e-5);
    {
      XCOptions of = o;
      of.chunk_points = 700;
      XCPlan plan(ao, grid, f, of);
      std::vector<Matrix> V;
      plan.set_precision(XCOptions::Precision::FP64);
      CHECK(std::abs(plan.vxc(D, V) - Eref) <= 1e-9 * std::abs(Eref));
      CHECK(std::abs(plan.energy(D) - Eref) <= 1e-9 * std::abs(Eref));
      XCPlan plan64(ao, grid, f, XCOptions{});
      CHECK_THROWS(plan64.set_precision(XCOptions::Precision::FP32));
    }
  }
}

TEST_CASE("VV10 energy against a host double sum and its potential by finite differences", "[xc]") {
  const bool pol = GENERATE(false, true);
  TestMol mol;
  const auto sh = mol.shells();
  Basis ao(sh, true);
  const int n = ao.nbf();
  auto grid = MolecularGrid::cosx(mol.atoms, 1);
  const int ng = grid.npoints();
  std::vector<std::array<double, 4>> pts(ng);
  {
    auto hp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, grid.device().points);
    for (int g = 0; g < ng; ++g)
      pts[g] = {hp(g, 0), hp(g, 1), hp(g, 2), hp(g, 3)};
  }
  const int ns = pol ? 2 : 1;
  std::mt19937 rng(5);
  std::normal_distribution<double> gauss(0, 0.25);
  auto random_density = [&](int no) {
    std::vector<double> C(size_t(n) * no), D(size_t(n) * n);
    for (auto &c : C)
      c = gauss(rng);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        double v = 0;
        for (int k = 0; k < no; ++k)
          v += C[i + size_t(n) * k] * C[j + size_t(n) * k];
        D[i + size_t(n) * j] = v;
      }
    return D;
  };
  std::vector<std::vector<double>> Dh(ns), dD(ns);
  for (int s = 0; s < ns; ++s) {
    Dh[s] = random_density(s == 0 ? 6 : 4);
    dD[s] = random_density(3);
  }
  auto to_dev = [&](const std::vector<double> &h) {
    Matrix M("D", n, n);
    Kokkos::deep_copy(M, Kokkos::View<const double **, Kokkos::LayoutLeft, Kokkos::HostSpace,
                                      Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h.data(), n, n));
    return M;
  };
  const xc::NonLocal nl = xc::nonlocal_of(466);
  xc::Functional f(std::vector<xc::Component>{});
  f.set_nonlocal(nl);
  REQUIRE(f.family() == xc::Family::GGA);

  // host reference: total rho and sigma per point, then the double sum
  std::vector<double> rho(ng), sig(ng);
  {
    std::vector<double> phi, dx, dy, dz;
    for (int g = 0; g < ng; ++g) {
      basis_at(sh, true, pts[g].data(), phi, dx, dy, dz);
      double r = 0, gr[3] = {0, 0, 0};
      for (int s = 0; s < ns; ++s)
        for (int i = 0; i < n; ++i)
          for (int j = 0; j < n; ++j) {
            const double d = Dh[s][i + size_t(n) * j];
            r += d * phi[i] * phi[j];
            gr[0] += 2 * d * dx[i] * phi[j];
            gr[1] += 2 * d * dy[i] * phi[j];
            gr[2] += 2 * d * dz[i] * phi[j];
          }
      rho[g] = r;
      sig[g] = gr[0] * gr[0] + gr[1] * gr[1] + gr[2] * gr[2];
    }
  }
  const double pi = 3.14159265358979323846;
  const double beta = std::pow(3.0 / (nl.b * nl.b), 0.75) / 32.0;
  double Eref = 0;
  {
    std::vector<double> om(ng), ka(ng);
    for (int g = 0; g < ng; ++g) {
      const double x = sig[g] / (rho[g] * rho[g]);
      om[g] = std::sqrt(nl.C * x * x + 4 * pi / 3 * rho[g]);
      ka[g] = nl.b * 1.5 * pi * std::pow(rho[g] / (9 * pi), 1.0 / 6.0);
    }
    for (int i = 0; i < ng; ++i) {
      if (rho[i] < 1e-8)
        continue;
      double s = 0;
      for (int j = 0; j < ng; ++j) {
        if (rho[j] < 1e-8)
          continue;
        const double dx = pts[i][0] - pts[j][0], dy = pts[i][1] - pts[j][1],
                     dz = pts[i][2] - pts[j][2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        const double gi = om[i] * r2 + ka[i], gj = om[j] * r2 + ka[j];
        s += pts[j][3] * rho[j] * (-1.5 / (gi * gj * (gi + gj)));
      }
      Eref += pts[i][3] * rho[i] * (beta + 0.5 * s);
    }
  }

  std::vector<std::vector<double>> V64;
  for (const bool mixed : {false, true}) {
    XCOptions o;
    o.chunk_points = 700;
    if (mixed)
      o.precision = XCOptions::Precision::Mixed;
    XCPlan plan(ao, grid, f, o);
    std::vector<Matrix> D(ns), V;
    for (int s = 0; s < ns; ++s)
      D[s] = to_dev(Dh[s]);
    const double E = plan.vxc(D, V);
    std::vector<std::vector<double>> Vh(ns, std::vector<double>(size_t(n) * n));
    for (int s = 0; s < ns; ++s)
      Kokkos::deep_copy(Kokkos::View<double **, Kokkos::LayoutLeft, Kokkos::HostSpace,
                                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>(Vh[s].data(), n, n),
                        V[s]);
    if (mixed) {
      // fp32 pair sums: against the fp64 energy and potential
      double e = 0, m = 0;
      for (int s = 0; s < ns; ++s)
        for (size_t k = 0; k < size_t(n) * n; ++k) {
          e = std::max(e, std::abs(Vh[s][k] - V64[s][k]));
          m = std::max(m, std::abs(V64[s][k]));
        }
      std::printf("VV10 pol %d mixed: E %.12f ref %.12f (%.1e), V rel %.1e\n", pol, E, Eref,
                  std::abs(E - Eref), e / m);
      CHECK(std::abs(E - Eref) <= 1e-7 * std::abs(Eref));
      CHECK(e <= 1e-6 * m);
      continue;
    }
    V64 = Vh;
    // dE along dD against tr(V dD), central differences
    const double h = 1e-4;
    auto energy_at = [&](double t) {
      std::vector<Matrix> Dt(ns), Vt;
      for (int s = 0; s < ns; ++s) {
        std::vector<double> x(Dh[s]);
        for (size_t k = 0; k < x.size(); ++k)
          x[k] += t * dD[s][k];
        Dt[s] = to_dev(x);
      }
      return plan.vxc(Dt, Vt);
    };
    const double fd = (energy_at(h) - energy_at(-h)) / (2 * h);
    double an = 0;
    for (int s = 0; s < ns; ++s)
      for (size_t k = 0; k < size_t(n) * n; ++k)
        an += Vh[s][k] * dD[s][k];
    std::printf("VV10 pol %d: %d points, E %.12f ref %.12f (%.1e), dE fd %.10e "
                "tr(V dD) %.10e (%.1e)\n",
                pol, ng, E, Eref, std::abs(E - Eref), fd, an, std::abs(fd - an));
    CHECK(std::abs(E - Eref) <= 1e-12 * std::abs(Eref));
    CHECK(std::abs(fd - an) <= 1e-6 * std::abs(an));
    if (pol) {
      // VV10 is of the total density: both spins see the same potential
      double m = 0, v = 0;
      for (size_t k = 0; k < size_t(n) * n; ++k) {
        m = std::max(m, std::abs(Vh[0][k] - Vh[1][k]));
        v = std::max(v, std::abs(Vh[0][k]));
      }
      CHECK(m <= 1e-13 * v);
    }
  }
}

TEST_CASE("Becke weight gradient", "[xc][grid]") {
  const std::vector<Atom> atoms = {
      {8, {0.0, 0.0, 0.2}},
      {1, {0.0, 1.43, -0.9}},
      {6, {1.8, -0.7, 0.3}},
      {1, {-1.2, -0.9, -0.4}},
  };
  const int natom = int(atoms.size());
  GridOptions gopt;
  gopt.partition_cutoff = 0.0;
  const MolecularGrid grid = MolecularGrid::cosx(atoms, 1, gopt);
  const int npts = grid.npoints();
  auto pts_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, grid.device().points);
  auto ba_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, grid.device().batch_atom);
  auto bo_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, grid.device().batch_offset);
  std::vector<int> patom(npts);
  for (int b = 0; b < grid.nbatches(); ++b)
    for (int g = bo_h(b); g < bo_h(b + 1); ++g)
      patom[g] = ba_h(b);

  // Smooth test integrand e(r - r_A) held fixed in the parent atom's frame
  std::vector<double> e_host(npts);
  for (int g = 0; g < npts; ++g) {
    const int A = patom[g];
    const double dx = pts_h(g, 0) - atoms[A].r[0];
    const double dy = pts_h(g, 1) - atoms[A].r[1];
    const double dz = pts_h(g, 2) - atoms[A].r[2];
    const double r2 = dx * dx + dy * dy + dz * dz;
    e_host[g] = std::exp(-0.5 * r2) * (1.0 + 0.3 * dx - 0.2 * dy + 0.1 * dz);
  }
  Kokkos::View<double *, MemSpace> e_dev("test_becke_e", npts);
  Kokkos::deep_copy(e_dev, Kokkos::View<const double *, Kokkos::HostSpace>(e_host.data(), npts));

  const auto G_mat = grid.becke_weight_gradient(e_dev, false);
  auto G = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, G_mat);

  // Translational invariance: sum_A G(A, d) = 0
  for (int d = 0; d < 3; ++d) {
    double s = 0.0;
    for (int a = 0; a < natom; ++a)
      s += G(a, d);
    CHECK(std::abs(s) < 1e-13);
  }

  // Central finite differences against MolecularGrid::cosx at displaced geometries
  const double h = 1e-5;
  auto eval_E = [&](const std::vector<Atom> &at) {
    const MolecularGrid gd = MolecularGrid::cosx(at, 1, gopt);
    auto ph = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, gd.device().points);
    auto bah = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, gd.device().batch_atom);
    auto boh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, gd.device().batch_offset);
    double sum = 0.0;
    for (int b = 0; b < gd.nbatches(); ++b) {
      const int A = bah(b);
      for (int g = boh(b); g < boh(b + 1); ++g) {
        const double dx = ph(g, 0) - at[A].r[0];
        const double dy = ph(g, 1) - at[A].r[1];
        const double dz = ph(g, 2) - at[A].r[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        const double ev = std::exp(-0.5 * r2) * (1.0 + 0.3 * dx - 0.2 * dy + 0.1 * dz);
        sum += ph(g, 3) * ev;
      }
    }
    return sum;
  };
  double max_err = 0.0;
  for (int a = 0; a < natom; ++a) {
    for (int d = 0; d < 3; ++d) {
      auto ap = atoms, am = atoms;
      ap[a].r[d] += h;
      am[a].r[d] -= h;
      const double fd = (eval_E(ap) - eval_E(am)) / (2.0 * h);
      max_err = std::max(max_err, std::abs(G(a, d) - fd));
    }
  }
  std::printf("becke_weight_gradient: max |analytic - fd| %.2e\n", max_err);
  CHECK(max_err < 1e-8);

  // Also test from_points + source_order = true with permuted input order
  std::vector<std::array<double, 4>> pts_in(npts);
  std::vector<int> atom_in(npts);
  std::vector<double> e_in(npts);
  for (int g = 0; g < npts; ++g) {
    const int dst = npts - 1 - g;
    for (int k = 0; k < 4; ++k)
      pts_in[dst][k] = pts_h(g, k);
    atom_in[dst] = patom[g];
    e_in[dst] = e_host[g];
  }
  const MolecularGrid grid2 = MolecularGrid::from_points(atoms, pts_in, atom_in);
  Kokkos::View<double *, MemSpace> e2_dev("test_becke_e2", npts);
  Kokkos::deep_copy(e2_dev, Kokkos::View<const double *, Kokkos::HostSpace>(e_in.data(), npts));
  auto G2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                grid2.becke_weight_gradient(e2_dev, true));
  double perm_err = 0.0;
  for (int a = 0; a < natom; ++a)
    for (int d = 0; d < 3; ++d)
      perm_err = std::max(perm_err, std::abs(G2(a, d) - G(a, d)));
  CHECK(perm_err < 1e-13);
}

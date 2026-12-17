#include <stdexcept>
#include "core/dispatch.h"
#include "cosx/cosx_plan.h"
#include "cosx/kernels_collocation.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <kint/linalg.h>
#include <memory>

// The COSX gradient on host backends (the per-class SIMD kernels of
// kernels_cosx_grad.h).
namespace kint {

namespace {

using HostExec = Kokkos::DefaultHostExecutionSpace;

// sqrt(w) phi and sqrt(w) grad phi at the chunk's points, point-fastest
// [nbf][np], the gradient as three such blocks.
void collocate_gradient(const Basis &ao, const double *pts, int g0, int np, double *X, double *Xd) {
  const auto &sh = ao.shells();
  const auto &first = ao.first_bf();
  const bool pure = ao.pure();
  const size_t blk = size_t(np) * ao.nbf();
  Kokkos::parallel_for(
      "kint::cosx::collocate_gradient", Kokkos::RangePolicy<HostExec>(0, np), [&](const int g) {
        const double *pt = pts + 4 * size_t(g0 + g);
        const double sw = std::sqrt(std::fabs(pt[3]));
        for (int s = 0; s < ao.nshells(); ++s) {
          const auto &S = sh[s];
          const double dx = pt[0] - S.center[0], dy = pt[1] - S.center[1], dz = pt[2] - S.center[2];
          const double r2 = dx * dx + dy * dy + dz * dz;
          double R = 0, dR = 0; // radial part and its derivative over r, times 1/r
          for (size_t p = 0; p < S.exponents.size(); ++p) {
            const double e = S.exponents[p] * r2;
            if (e < 46.0) {
              const double t = S.coefficients[p] * std::exp(-e);
              R += t;
              dR -= 2.0 * S.exponents[p] * t;
            }
          }
          R *= sw;
          dR *= sw;
          detail::dispatch_l<max_l_ao + 1>(S.l, [&](auto LC) {
            constexpr int L = LC();
            constexpr int NC = ncart(L);
            double c[4][NC];
            const double dd[3] = {dx, dy, dz};
            for (int k = 0; k < NC; ++k) {
              const auto pw = cart_powers(L, k);
              const int e[3] = {pw.x, pw.y, pw.z};
              double mono = 1, m[3][2]; // per axis: x^n and n x^(n-1)
              for (int d = 0; d < 3; ++d) {
                double xn = 1, xn1 = 0;
                for (int i = 0; i < e[d]; ++i) {
                  xn1 = xn;
                  xn *= dd[d];
                }
                m[d][0] = xn;
                m[d][1] = e[d] * xn1;
                mono *= xn;
              }
              c[0][k] = mono * R;
              for (int d = 0; d < 3; ++d) {
                const int e1 = (d + 1) % 3, e2 = (d + 2) % 3;
                c[1 + d][k] = m[d][1] * m[e1][0] * m[e2][0] * R + mono * dd[d] * dR;
              }
            }
            const size_t base = g + size_t(np) * first[s];
            for (int q = 0; q < 4; ++q) {
              double *o = (q == 0 ? X : Xd + (q - 1) * blk) + base;
              to_shell_functions<L>(
                  pure, [&](int k) { return c[q][k]; },
                  [&](int f, double v) { o[size_t(np) * f] = v; });
            }
          });
        }
      });
}

// Becke cell functions s(C, D), their mu derivatives, at a point; the
// gradient of ln w for the point's weight w = w_atom P_A / sum_C P_C, the
// point moving with its atom A, added to out[3 X] times e.
void becke_log_weight_gradient(const double *atoms, int n, const double *r, int A, double e,
                               std::vector<double> &scratch, double *out) {
  scratch.resize(size_t(n) * (2 * n + 5));
  double *dist = scratch.data(), *u = dist + n, *Z = u + 3 * n, *S = Z + n, *DS = S + size_t(n) * n;
  for (int C = 0; C < n; ++C) {
    const double d[3] = {r[0] - atoms[4 * C], r[1] - atoms[4 * C + 1], r[2] - atoms[4 * C + 2]};
    const double dc = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    dist[C] = dc;
    for (int k = 0; k < 3; ++k)
      u[3 * C + k] = dc > 0 ? d[k] / dc : 0.0;
  }
  auto Rcd = [&](int C, int D) {
    const double x = atoms[4 * C] - atoms[4 * D], y = atoms[4 * C + 1] - atoms[4 * D + 1],
                 z = atoms[4 * C + 2] - atoms[4 * D + 2];
    return std::sqrt(x * x + y * y + z * z);
  };
  double Zs = 0;
  for (int C = 0; C < n; ++C) {
    double p = 1.0;
    for (int D = 0; D < n; ++D) {
      double s = 1.0, ds = 0.0;
      if (D != C) {
        const double mu = (dist[C] - dist[D]) / Rcd(C, D);
        const double chi = atoms[4 * C + 3] / atoms[4 * D + 3];
        double a = 0.0;
        if (std::fabs(chi - 1.0) > 1e-14) {
          const double uu = (chi - 1.0) / (chi + 1.0);
          a = std::fmin(0.5, std::fmax(-0.5, uu / (uu * uu - 1.0)));
        }
        double x = mu + a * (1.0 - mu * mu), df = 1.0;
        for (int k = 0; k < 3; ++k) {
          df *= 1.5 * (1.0 - x * x);
          x = 0.5 * (3.0 - x * x) * x;
        }
        s = 0.5 * (1.0 - x);
        ds = -0.5 * df * (1.0 - 2.0 * a * mu);
      }
      S[size_t(C) * n + D] = s;
      DS[size_t(C) * n + D] = ds;
      p *= s;
    }
    Z[C] = p;
    Zs += p;
  }
  if (Z[A] <= 0.0 || Zs <= 0.0)
    return;
  for (int C = 0; C < n; ++C) {
    if (C != A && Z[C] < 1e-18 * Zs)
      continue;
    // d ln w = d ln Z_A - d ln sum_C Z_C
    const double f = (C == A ? 1.0 / Z[A] : 0.0) - 1.0 / Zs;
    const double *sc = S + size_t(C) * n, *dsc = DS + size_t(C) * n;
    for (int D = 0; D < n; ++D) {
      if (D == C || dsc[D] == 0.0)
        continue;
      double excl;
      if (sc[D] > 1e-30)
        excl = Z[C] / sc[D];
      else {
        excl = 1.0;
        for (int E = 0; E < n; ++E)
          if (E != D)
            excl *= sc[E];
      }
      const double c = e * f * excl * dsc[D];
      if (c == 0.0)
        continue;
      const double R = Rcd(C, D), mu = (dist[C] - dist[D]) / R;
      for (int k = 0; k < 3; ++k) {
        const double eCD = (atoms[4 * C + k] - atoms[4 * D + k]) / R;
        out[3 * A + k] += c * (u[3 * C + k] - u[3 * D + k]) / R;
        out[3 * C + k] += c * (-u[3 * C + k] - mu * eCD) / R;
        out[3 * D + k] += c * (u[3 * D + k] + mu * eCD) / R;
      }
    }
  }
}

} // namespace

Matrix COSXPlan::gradient(const std::vector<Matrix> &Ds, double threshold, double omega) const {
  const auto &im = *m_impl;
  const int nbf = im.ao.nbf(), nsh = im.ao.nshells();
  const auto &gd = im.grid.device();
  const int natom = int(gd.atoms.extent(0)), ncol = nsh + natom;
  const int nt = HostExec::impl_max_hardware_threads();
  std::vector<double> buf(size_t(nt) * ncol * 3, 0.0);
  const int cp = im.chunk_pts;
  using HV = Kokkos::View<double *, Kokkos::HostSpace>;
  HV X("X", size_t(cp) * nbf), Xd("Xd", 3 * size_t(cp) * nbf), F("F", size_t(cp) * nbf),
      Fu("Fu", size_t(cp) * nbf), G("G", size_t(cp) * nbf), Gu("Gu", size_t(cp) * nbf),
      Y("Y", size_t(cp) * nbf);
  Kokkos::View<float *, Kokkos::HostSpace> mF("maxF", size_t(im.max_chunk_batches) * nsh),
      mFu("maxFu", size_t(im.max_chunk_batches) * nsh);
  const int npts = im.grid.npoints();
  std::vector<double> ew(npts, 0.0); // energy density times weight
  Matrix M("kint::cosx::M", nbf, nbf), Dq("kint::cosx::Dq", nbf, nbf);
  std::vector<int> bf_shell(nbf);
  for (int s = 0; s < nsh; ++s)
    for (int f = 0; f < nbf_shell(im.ao.shells()[s].l, im.ao.pure()); ++f)
      bf_shell[im.ao.first_bf()[s] + f] = s;
  std::vector<int> batch_atom(im.grid.nbatches());
  {
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, gd.batch_atom);
    for (size_t b = 0; b < batch_atom.size(); ++b)
      batch_atom[b] = h(b);
  }
  const double *pts = gd.points.data();
  const bool fit = im.Q.extent(0) > 0;
  const auto *bo = im.batch_offset_host.data();
  double tc = 0, tf = 0, ti = 0, tb = 0, tp = 0, tw = 0;
  Kokkos::Timer timer;
  auto lap = [&](double &t) {
    if (im.profile) {
      Kokkos::fence();
      t += timer.seconds();
      timer.reset();
    }
  };

  // sign * sum over the chunk's points and functions of Xd * Z: to the
  // functions' shells, minus their sum to each point's atom.
  auto basis_term = [&](int b0, int b1, int g0, int np, const double *Z, double sign) {
    const size_t blk = size_t(np) * nbf;
    Kokkos::parallel_for(
        "kint::cosx::grad_basis",
        Kokkos::RangePolicy<HostExec, Kokkos::Schedule<Kokkos::Dynamic>>(b0, b1), [&](const int b) {
          double *out = buf.data() + size_t(HostExec::impl_hardware_thread_id()) * ncol * 3;
          double par[3] = {0, 0, 0};
          for (int mu = 0; mu < nbf; ++mu) {
            double t[3] = {0, 0, 0};
            for (int g = bo[b] - g0; g < bo[b + 1] - g0; ++g) {
              const size_t i = g + size_t(np) * mu;
              for (int d = 0; d < 3; ++d)
                t[d] += Xd[d * blk + i] * Z[i];
            }
            for (int d = 0; d < 3; ++d) {
              out[3 * bf_shell[mu] + d] += sign * t[d];
              par[d] -= sign * t[d];
            }
          }
          for (int d = 0; d < 3; ++d)
            out[3 * (nsh + batch_atom[b]) + d] += par[d];
        });
  };

  auto chunks = [&](auto &&body) {
    for (size_t c = 0; c + 1 < im.chunk_batch.size(); ++c) {
      const int b0 = im.chunk_batch[c], b1 = im.chunk_batch[c + 1];
      const int g0 = bo[b0], np = bo[b1] - g0;
      collocate_gradient(im.ao, pts, g0, np, X.data(), Xd.data());
      lap(tc);
      body(b0, b1, g0, np);
    }
  };

  for (const auto &D : Ds) {
    if (fit)
      linalg::gemm(linalg::Op::N, linalg::Op::N, nbf, nbf, nbf, 1.0, im.Q.data(), nbf, D.data(),
                   nbf, 0.0, Dq.data(), nbf);
    else
      Kokkos::deep_copy(Dq, D);
    Kokkos::deep_copy(M, 0.0);
    chunks([&](int b0, int b1, int g0, int np) {
      const size_t n = size_t(np) * nbf;
      linalg::gemm(linalg::Op::N, linalg::Op::N, np, nbf, nbf, 1.0, X.data(), np, Dq.data(), nbf,
                   0.0, F.data(), np);
      linalg::gemm(linalg::Op::N, linalg::Op::N, np, nbf, nbf, 1.0, X.data(), np, D.data(), nbf,
                   0.0, Fu.data(), np);
      for (auto [Fp, mp] : {std::pair{F.data(), mF.data()}, std::pair{Fu.data(), mFu.data()}}) {
        detail::BatchShellMaxKernel<double> mk{
            im.ao.device(), im.ao.pure(), gd.batch_offset, b0, g0, np, nsh, Fp, mp};
        Kokkos::parallel_for(
            "kint::cosx::grad_maxF",
            Kokkos::MDRangePolicy<HostExec, Kokkos::Rank<2>>({0, 0}, {b1 - b0, nsh}), mk);
      }
      for (size_t i = 0; i < size_t(b1 - b0) * nsh; ++i)
        mF(i) = std::max(mF(i), mFu(i));
      std::fill_n(G.data(), n, 0.0);
      std::fill_n(Gu.data(), n, 0.0);
      lap(tf);
      detail::CosxGradLaunch L{};
      L.pts = pts;
      L.bo = gd.batch_offset.data();
      L.batch_atom = gd.batch_atom.data();
      L.first_bf = im.ao.device().first_bf.data();
      L.boys = im.boys.data.data();
      L.F = F.data();
      L.Fu = Fu.data();
      L.G = G.data();
      L.Gu = Gu.data();
      L.maxF = mF.data();
      L.nshell = nsh;
      L.b0 = b0;
      L.nb = b1 - b0;
      L.g0 = g0;
      L.ld = np;
      L.thr = threshold;
      L.omega2 = omega * omega;
      L.grad = buf.data();
      L.ncol = ncol;
      L.pure = im.ao.pure();
      // every class on a batch in turn, while its rows of F, Fu, G and Gu
      // are in cache
      std::vector<std::unique_ptr<detail::CosxGradClass>> cls;
      for (size_t c = 0; c < im.classes.size(); ++c) {
        const auto [la, lb] = im.classes[c];
        const auto &cpr = im.pairs[c];
        L.cd = {cpr.pa.data(),   cpr.pb.data(),    cpr.prim_off.data(),  cpr.screen.data(),
                cpr.prim.data(), cpr.primf.data(), int(cpr.pa.extent(0))};
        L.ab = cpr.ab.data();
        detail::dispatch_l<max_l_ao + 1>(la, [&](auto LA) {
          detail::dispatch_l<LA() + 1>(
              lb, [&](auto LB) { cls.push_back(detail::make_cosx_grad<LA(), LB()>(L)); });
        });
      }
      Kokkos::parallel_for(
          "kint::cosx::grad",
          Kokkos::RangePolicy<HostExec, Kokkos::Schedule<Kokkos::Dynamic>>(0, b1 - b0),
          [&](const int bl) {
            for (const auto &c : cls)
              (*c)(bl);
          });
      lap(ti);
      // energy density: sum_mu F Gu = w v . A u
      Kokkos::parallel_for("kint::cosx::grad_ew", Kokkos::RangePolicy<HostExec>(0, np),
                           [&](const int g) {
                             double t = 0;
                             for (int mu = 0; mu < nbf; ++mu)
                               t += F(g + size_t(np) * mu) * Gu(g + size_t(np) * mu);
                             ew[g0 + g] += t;
                           });
      // basis functions: -Xd . (G D + Gu Dq^T)
      linalg::gemm(linalg::Op::N, linalg::Op::N, np, nbf, nbf, 1.0, G.data(), np, D.data(), nbf,
                   0.0, Y.data(), np);
      linalg::gemm(linalg::Op::N, linalg::Op::T, np, nbf, nbf, 1.0, Gu.data(), np, Dq.data(), nbf,
                   1.0, Y.data(), np);
      basis_term(b0, b1, g0, np, Y.data(), -1.0);
      // projector: M = X^T Gu D
      if (fit) {
        linalg::gemm(linalg::Op::N, linalg::Op::N, np, nbf, nbf, 1.0, Gu.data(), np, D.data(), nbf,
                     0.0, Y.data(), np);
        linalg::gemm(linalg::Op::T, linalg::Op::N, nbf, nbf, np, 1.0, X.data(), np, Y.data(), np,
                     1.0, M.data(), nbf);
      }
      lap(tb);
    });
    if (!fit)
      continue;
    // dQ = S_num^-1 (dS - dS_num Q): N1 = S_num^-1 M against dS, N2 = N1 Q^T
    // against -dS_num.
    Matrix N1("kint::cosx::N1", nbf, nbf), N2("kint::cosx::N2", nbf, nbf);
    Kokkos::deep_copy(N1, M);
    linalg::trsm_lower(linalg::Side::Left, linalg::Op::N, nbf, nbf, 1.0, im.Lsn.data(), nbf,
                       N1.data(), nbf);
    linalg::trsm_lower(linalg::Side::Left, linalg::Op::T, nbf, nbf, 1.0, im.Lsn.data(), nbf,
                       N1.data(), nbf);
    linalg::gemm(linalg::Op::N, linalg::Op::T, nbf, nbf, nbf, 1.0, N1.data(), nbf, im.Q.data(), nbf,
                 0.0, N2.data(), nbf);
    Matrix W("kint::cosx::W", nbf, nbf), Pz("kint::cosx::P0", nbf, nbf),
        N2s("kint::cosx::N2s", nbf, nbf);
    for (int j = 0; j < nbf; ++j)
      for (int i = 0; i < nbf; ++i) {
        W(i, j) = -0.5 * (N1(i, j) + N1(j, i));
        N2s(i, j) = N2(i, j) + N2(j, i);
      }
    {
      const Matrix gS = IntegralPlan(im.ao).one_electron_gradient(W, Pz, {});
      for (int s = 0; s < nsh; ++s)
        for (int d = 0; d < 3; ++d)
          buf[3 * s + d] += gS(s, d);
    }
    // numerical overlap: Xd . (X N2s), and -(1/2) X . (X N2s) per point
    chunks([&](int b0, int b1, int g0, int np) {
      linalg::gemm(linalg::Op::N, linalg::Op::N, np, nbf, nbf, 1.0, X.data(), np, N2s.data(), nbf,
                   0.0, Y.data(), np);
      basis_term(b0, b1, g0, np, Y.data(), 1.0);
      Kokkos::parallel_for("kint::cosx::grad_ew2", Kokkos::RangePolicy<HostExec>(0, np),
                           [&](const int g) {
                             double t = 0;
                             for (int mu = 0; mu < nbf; ++mu)
                               t += X(g + size_t(np) * mu) * Y(g + size_t(np) * mu);
                             ew[g0 + g] -= 0.5 * t;
                           });
      lap(tp);
    });
  }

  // partition weights
  if (natom > 1) {
    std::vector<double> atoms(4 * size_t(natom));
    {
      auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, gd.atoms);
      for (int a = 0; a < natom; ++a)
        for (int c = 0; c < 4; ++c)
          atoms[4 * a + c] = h(a, c);
    }
    Kokkos::parallel_for(
        "kint::cosx::grad_weights",
        Kokkos::RangePolicy<HostExec, Kokkos::Schedule<Kokkos::Dynamic>>(0, im.grid.nbatches()),
        [&](const int b) {
          thread_local std::vector<double> scratch;
          double *out =
              buf.data() + size_t(HostExec::impl_hardware_thread_id()) * ncol * 3 + 3 * size_t(nsh);
          for (int g = bo[b]; g < bo[b + 1]; ++g)
            if (ew[g] != 0.0)
              becke_log_weight_gradient(atoms.data(), natom, pts + 4 * size_t(g), batch_atom[b],
                                        ew[g], scratch, out);
        });
  }
  lap(tw);
  if (im.profile)
    std::printf("COSX gradient: collocation %.1f, F %.1f, integrals %.1f, basis terms %.1f, "
                "projector %.1f, weights %.1f ms\n",
                tc * 1e3, tf * 1e3, ti * 1e3, tb * 1e3, tp * 1e3, tw * 1e3);
  Matrix out("kint::cosx::gradient", ncol, 3);
  for (int t = 0; t < nt; ++t)
    for (int s = 0; s < ncol; ++s)
      for (int d = 0; d < 3; ++d)
        out(s, d) += buf[(size_t(t) * ncol + s) * 3 + d];
  return out;
}

} // namespace kint

namespace kint {
Matrix COSXPlan::overlap_derivatives(const Matrix &, const std::vector<int> &) const {
  throw std::runtime_error("kint::COSXPlan::overlap_derivatives: device backends only");
}

COSXPlan::HessianTerms COSXPlan::hessian_terms(const Matrix &, const Matrix &, const Matrix &,
                                               const std::vector<int> &, double, double,
                                               bool) const {
  throw std::runtime_error("kint::COSXPlan::hessian_terms: device backends only");
}
} // namespace kint

#include "core/dispatch.h"
#include "cosx/cosx_plan.h"
#include "cosx/kernels_cosx_grad_dev.h"
#include <algorithm>
#include <cstdio>
#include <functional>
#include <kint/linalg.h>
#include <kint/ozaki.h>
#include <tuple>

// The COSX gradient on device backends (kernels_cosx_grad_dev.h and the
// per-class derivative-integral kernels of cosx_grad_dev_impl.h).
namespace kint {

Matrix COSXPlan::gradient(const std::vector<Matrix> &Ds, double threshold, double omega) const {
  using linalg::Op;
  const auto &im = *m_impl;
  const int nbf = im.ao.nbf(), nsh = im.ao.nshells();
  const auto &gd = im.grid.device();
  const int natom = int(gd.atoms.extent(0)), ncol = nsh + natom;
  const int nbatch = im.grid.nbatches(), npts = im.grid.npoints();
  const int cp = im.chunk_pts, mcb = im.max_chunk_batches;
  const size_t cn = size_t(cp) * nbf;
  using DV = Kokkos::View<double *, MemSpace>;
  using Rows = Kokkos::View<double ***, Kokkos::LayoutRight, MemSpace>;
  const bool fit = im.Q.extent(0) > 0;
  DV X("kint::cosx::X", cn), Xd("kint::cosx::Xd", 3 * cn),
      Fboth("kint::cosx::Fboth", fit ? 2 * cn : cn),
      Gboth("kint::cosx::Gboth", (fit ? 2 : 1) * cn * im.nslab),
      Y("kint::cosx::Y", cn), ew("kint::cosx::ew", npts);
  Kokkos::View<float *, MemSpace> mF("kint::cosx::maxF", size_t(mcb) * nsh),
      mFu("kint::cosx::maxFu", fit ? size_t(mcb) * nsh : 0);
  // fp32 mode: the potential and derivative integrals in float
  const bool f32 = im.opts.precision == COSXOptions::Precision::FP32;
  Kokkos::View<float *, MemSpace> Ffboth("kint::cosx::Ffboth", f32 ? (fit ? 2 * cn : cn) : 0),
      Gfboth("kint::cosx::Gfboth", f32 ? (fit ? 2 : 1) * cn * im.nslab : 0);
  // per (chunk batch, segment of a class's pairs): its shells, then its
  // atom; summed after each chunk. Enough segments for ~1000 teams.
  auto nseg_of = [](int nb) { return std::clamp((1024 + nb - 1) / nb, 1, 64); };
  int nrow = 0;
  for (size_t c = 0; c + 1 < im.chunk_batch.size(); ++c) {
    const int nb = im.chunk_batch[c + 1] - im.chunk_batch[c];
    nrow = std::max(nrow, nb * nseg_of(nb));
  }
  Rows rows("kint::cosx::grad_rows", nrow, nsh + 1, 3);
  Kokkos::View<double *[3], Kokkos::LayoutRight, MemSpace> gs("kint::cosx::gs", nsh),
      gb("kint::cosx::gb", nbatch), ga("kint::cosx::ga", natom);
  Matrix M("kint::cosx::M", nbf, nbf), Mg("kint::cosx::Mg", nbf, nbf),
      Dboth("kint::cosx::Dboth", nbf, fit ? 2 * nbf : nbf);
  if (fit)
    im.ensure_ident();
  const auto *bo = im.batch_offset_host.data();
  const auto bs = im.ao.device();
  const bool pure = im.ao.pure();
  using Policy = Range<>;
  using Team = Kokkos::TeamPolicy<ExecSpace>;
  double tc = 0, tf = 0, te = 0, ti = 0, tb = 0, tp = 0, tw = 0;
  Kokkos::Timer timer;
  auto lap = [&](double &t) {
    if (im.profile) {
      Kokkos::fence();
      t += timer.seconds();
      timer.reset();
    }
  };

  // sign * sum over the chunk's points and functions of Xd * Z: to the
  // functions' shells, minus their sum to each batch's atom. Coalesced along g.
  auto basis_term = [&](int nb, int b0, int g0, int np, const DV &Z, double sign) {
    const int nseg = nseg_of(nb);
    const auto off = gd.batch_offset;
    const size_t blk = size_t(np) * nbf;
    const auto Xdv = Xd;
    const auto r = rows;
#if defined(KOKKOS_ENABLE_CUDA)
    Kokkos::parallel_for(
        "kint::cosx::grad_basis_dev", Team(nb * nseg, 32),
        KOKKOS_LAMBDA(const Team::member_type &t) {
          const int row = t.league_rank(), bl = row / nseg, seg = row % nseg;
          const int tid = t.team_rank();
          const int p0 = off(b0 + bl) - g0, p1 = off(b0 + bl + 1) - g0;
          double par0 = 0.0, par1 = 0.0, par2 = 0.0;
          for (int s = seg; s < nsh; s += nseg) {
            const int f0 = bs.first_bf(s), nf = nbf_shell(bs.l(s), pure);
            double v0 = 0.0, v1 = 0.0, v2 = 0.0;
            for (int mu = f0; mu < f0 + nf; ++mu) {
              const size_t col = size_t(np) * mu;
              for (int g = p0 + tid; g < p1; g += 32) {
                const double zv = Z(g + col);
                v0 += Xdv(g + col) * zv;
                v1 += Xdv(blk + g + col) * zv;
                v2 += Xdv(2 * blk + g + col) * zv;
              }
            }
#ifdef __CUDA_ARCH__
#pragma unroll
            for (int d_off = 16; d_off > 0; d_off >>= 1) {
              v0 += __shfl_down_sync(0xffffffffu, v0, d_off);
              v1 += __shfl_down_sync(0xffffffffu, v1, d_off);
              v2 += __shfl_down_sync(0xffffffffu, v2, d_off);
            }
#endif
            if (tid == 0) {
              r(row, s, 0) += sign * v0;
              r(row, s, 1) += sign * v1;
              r(row, s, 2) += sign * v2;
              par0 -= sign * v0;
              par1 -= sign * v1;
              par2 -= sign * v2;
            }
          }
          if (tid == 0) {
            r(row, nsh, 0) += par0;
            r(row, nsh, 1) += par1;
            r(row, nsh, 2) += par2;
          }
        });
#else
    Kokkos::parallel_for(
        "kint::cosx::grad_basis_dev", Team(nb, Kokkos::AUTO),
        KOKKOS_LAMBDA(const Team::member_type &t) {
          const int bl = t.league_rank(), p0 = off(b0 + bl) - g0, p1 = off(b0 + bl + 1) - g0;
          const int row = bl * nseg;
          double par[3] = {0, 0, 0};
          for (int s = t.team_rank(); s < nsh; s += t.team_size()) {
            const int f0 = bs.first_bf(s), nf = nbf_shell(bs.l(s), pure);
            double v[3] = {0, 0, 0};
            for (int mu = f0; mu < f0 + nf; ++mu)
              for (int g = p0; g < p1; ++g) {
                const size_t i = g + size_t(np) * mu;
                for (int d = 0; d < 3; ++d)
                  v[d] += Xdv(d * blk + i) * Z(i);
              }
            for (int d = 0; d < 3; ++d) {
              r(row, s, d) += sign * v[d];
              par[d] -= sign * v[d];
            }
          }
          for (int d = 0; d < 3; ++d)
            t.team_reduce(Kokkos::Sum<double>(par[d]));
          t.team_barrier();
          if (t.team_rank() == 0)
            for (int d = 0; d < 3; ++d)
              r(row, nsh, d) += par[d];
        });
#endif
  };
  // the chunk's rows to the shells and batches, then cleared
  auto flush = [&](int nb, int b0) {
    const auto r = rows;
    const int nseg = nseg_of(nb), nr = nb * nseg;
    const auto gsv = gs, gbv = gb;
    Kokkos::parallel_for(
        "kint::cosx::grad_flush_shells", Policy(0, 3 * nsh), KOKKOS_LAMBDA(const int i) {
          const int s = i / 3, d = i % 3;
          double v = 0;
          for (int i = 0; i < nr; ++i)
            v += r(i, s, d);
          gsv(s, d) += v;
        });
    Kokkos::parallel_for(
        "kint::cosx::grad_flush_batches", Policy(0, 3 * nb), KOKKOS_LAMBDA(const int i) {
          double v = 0;
          for (int sg = 0; sg < nseg; ++sg)
            v += r((i / 3) * nseg + sg, nsh, i % 3);
          gbv(b0 + i / 3, i % 3) += v;
        });
    Kokkos::deep_copy(Kokkos::subview(rows, Kokkos::make_pair(0, nr), Kokkos::ALL, Kokkos::ALL),
                      0.0);
  };
  auto chunks = [&](auto &&body, bool reuse_collocation = false) {
    for (size_t c = 0; c + 1 < im.chunk_batch.size(); ++c) {
      const int b0 = im.chunk_batch[c], b1 = im.chunk_batch[c + 1];
      const int g0 = bo[b0], np = bo[b1] - g0;
      if (!reuse_collocation) {
        detail::CollocationGradKernel k{bs,       pure,     gd.points, g0, np, size_t(np) * nbf,
                                        X.data(), Xd.data()};
        Kokkos::parallel_for(
            "kint::cosx::collocation_gradient",
            Kokkos::MDRangePolicy<ExecSpace,
                                  Kokkos::Rank<2, Kokkos::Iterate::Left, Kokkos::Iterate::Left>>(
                {0, 0}, {np, nsh}),
            k);
        lap(tc);
      }
      body(b0, b1, g0, np);
      flush(b1 - b0, b0);
    }
  };

  // fp64-accurate products: vendor fp64 emulation when available on weak-fp64
  // devices, else Ozaki-II for large products.
  const bool use_vendor_emul = device_fp64_weak && linalg::has_fp64_emulation();
  const bool use_ozaki = device_fp64_weak && !use_vendor_emul;
  const size_t obytes =
      use_ozaki ? std::max({ozaki::operand_bytes(cp, nbf, 16), ozaki::operand_bytes(nbf, cp, 16),
                            ozaki::operand_bytes(nbf, nbf, 16)})
                : 0;
  Workspace ows(use_ozaki ? 2 * obytes + std::max(ozaki::gemm_bytes(cp, nbf, 16),
                                                  ozaki::gemm_bytes(nbf, nbf, 16))
                          : 0);
  auto mm = [&](Op ta, Op tb, int m, int n, int k, double alpha, const double *A, int lda,
                const double *B, int ldb, double beta, double *C, int ldc) {
    if (use_vendor_emul)
      linalg::gemm(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                   linalg::Precision::FP64Emulated);
    else if (use_ozaki && 2.0 * m * double(n) * k > 1e9)
      ozaki::gemm(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, 16, &ows);
    else
      linalg::gemm(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
  };
  for (const auto &D : Ds) {
    // Dboth = [Dq, D] when fit, else [D]
    if (fit) {
      mm(Op::N, Op::N, nbf, nbf, nbf, 1.0, im.Q.data(), nbf, D.data(), nbf, 0.0, Dboth.data(), nbf);
      Kokkos::deep_copy(
          Kokkos::subview(Dboth, Kokkos::ALL, Kokkos::make_pair(nbf, 2 * nbf)), D);
    } else {
      Kokkos::deep_copy(Dboth, D);
    }
    Kokkos::deep_copy(Mg, 0.0);
    chunks([&](int b0, int b1, int g0, int np) {
      const int nb = b1 - b0;
      const size_t n = size_t(np) * nbf;
      const size_t gstride = n * im.nslab;
      const int nvec = fit ? 2 : 1;
      // Single batched GEMM: [F, Fu] = X * [Dq, D]
      mm(Op::N, Op::N, np, nvec * nbf, nbf, 1.0, X.data(), np, Dboth.data(), nbf, 0.0,
         Fboth.data(), np);
      const double *Fp = Fboth.data(), *Fup = Fboth.data() + (fit ? n : 0);
      {
        detail::BatchShellMaxKernel<double> mk{bs, pure, gd.batch_offset, b0, g0, np, nsh, Fp,
                                               mF.data()};
        Kokkos::parallel_for("kint::cosx::grad_maxF",
                             Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>({0, 0}, {nb, nsh}),
                             mk);
      }
      if (fit) {
        detail::BatchShellMaxKernel<double> mk{bs, pure, gd.batch_offset, b0, g0, np, nsh, Fup,
                                               mFu.data()};
        Kokkos::parallel_for("kint::cosx::grad_maxFu",
                             Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>({0, 0}, {nb, nsh}),
                             mk);
        const auto a = mF, b = mFu;
        Kokkos::parallel_for(
            "kint::cosx::grad_maxF2", Policy(0, nb * nsh),
            KOKKOS_LAMBDA(const int i) { a(i) = Kokkos::fmax(a(i), b(i)); });
      }
      lap(tf);
      // G = A F and Gu = A Fu in one dual-RHS potential-integral pass
      if (f32)
        detail::cosx_to_float(Fboth.data(), Ffboth.data(), size_t(nvec) * n);
      detail::CosxMulti multi;
      multi.nd = nvec;
      multi.fstride = n;
      multi.gstride = gstride;
      multi.slab = n;
      if (f32) {
        Kokkos::deep_copy(
            Kokkos::subview(Gfboth, Kokkos::make_pair(size_t(0), size_t(nvec) * gstride)), 0.0f);
        im.esp_chunk(b0, nb, g0, np, Ffboth.data(), Gfboth.data(), {mF.data(), threshold}, true,
                     omega * omega, multi);
        for (int v = 0; v < nvec; ++v) {
          float *gvf = Gfboth.data() + size_t(v) * gstride;
          if (im.nslab > 1)
            detail::cosx_sum_slabs(gvf, n, im.nslab);
          detail::cosx_to_double(gvf, Gboth.data() + size_t(v) * gstride, n);
        }
      } else {
        Kokkos::deep_copy(
            Kokkos::subview(Gboth, Kokkos::make_pair(size_t(0), size_t(nvec) * gstride)), 0.0);
        im.esp_chunk(b0, nb, g0, np, Fboth.data(), Gboth.data(), {mF.data(), threshold}, false,
                     omega * omega, multi);
        if (im.nslab > 1)
          for (int v = 0; v < nvec; ++v)
            detail::cosx_sum_slabs(Gboth.data() + size_t(v) * gstride, n, im.nslab);
      }
      const double *Gp = Gboth.data(), *Gup = Gboth.data() + (fit ? gstride : 0);
      lap(te);
      detail::CosxGradDevArgs L{};
      L.pts = gd.points;
      L.bo = gd.batch_offset;
      L.first_bf = bs.first_bf.data();
      L.boys = im.boys.data.data();
      L.F = Fp;
      L.Fu = Fup;
      L.f32 = f32;
      L.Ff = f32 ? Ffboth.data() : nullptr;
      L.Fuf = f32 ? (Ffboth.data() + (fit ? n : 0)) : nullptr;
      L.boys_f32 = im.boys.data_f32.data();
      L.maxF = mF.data();
      L.nshell = nsh;
      L.b0 = b0;
      L.nb = nb;
      L.nseg = nseg_of(nb);
      L.team = std::min(1024, (im.grid.max_batch_size() + 31) / 32 * 32);
      L.g0 = g0;
      L.ld = np;
      L.thr = threshold;
      L.omega2 = omega * omega;
      L.rows = rows;
      const bool prof_cls = im.profile && std::getenv("KINT_PROFILE_CLASSES");
      for (size_t c = 0; c < im.classes.size(); ++c) {
        const auto [la, lb] = im.classes[c];
        const auto &cpr = im.pairs[c];
        L.cd = {cpr.pa.data(),   cpr.pb.data(),    cpr.prim_off.data(),  cpr.screen.data(),
                cpr.prim.data(), cpr.primf.data(), int(cpr.pa.extent(0))};
        L.ab = cpr.ab.data();
        Kokkos::Timer ct;
        detail::dispatch_l<max_l_ao + 1>(la, [&](auto LA) {
          detail::dispatch_l<LA() + 1>(
              lb, [&](auto LB) { detail::launch_cosx_grad_dev<LA(), LB()>(L, pure); });
        });
        if (prof_cls) {
          ExecSpace().fence();
          std::printf("  grad_dev (%d%d) pairs %6d  %8.3f ms\n", la, lb, int(cpr.pa.extent(0)),
                      ct.seconds() * 1e3);
        }
      }
      lap(ti);
      // energy density: sum_mu F Gu = w v . A u
      {
        const auto e = ew;
        Kokkos::parallel_for(
            "kint::cosx::grad_ew", Policy(0, np), KOKKOS_LAMBDA(const int g) {
              double t = 0;
              for (int mu = 0; mu < nbf; ++mu)
                t += Fp[g + size_t(np) * mu] * Gup[g + size_t(np) * mu];
              e(g0 + g) += t;
            });
      }
      // basis functions: -Xd . (G D + Gu Dq^T)
      mm(Op::N, Op::N, np, nbf, nbf, 1.0, Gp, np, D.data(), nbf, 0.0, Y.data(), np);
      mm(Op::N, Op::T, np, nbf, nbf, 1.0, Gup, np, Dboth.data(), nbf, 1.0, Y.data(), np);
      basis_term(nb, b0, g0, np, Y, -1.0);
      // projector: Mg = sum_c X^T Gu, then M = Mg * D once after chunks
      if (fit)
        mm(Op::T, Op::N, nbf, nbf, np, 1.0, X.data(), np, Gup, np, 1.0, Mg.data(), nbf);
      lap(tb);
    });
    if (!fit)
      continue;
    mm(Op::N, Op::N, nbf, nbf, nbf, 1.0, Mg.data(), nbf, D.data(), nbf, 0.0, M.data(), nbf);
    // dQ = S_num^-1 (dS - dS_num Q): N1 = S_num^-1 M against dS, N2 = N1 Q^T
    // against -dS_num.
    Matrix N1("kint::cosx::N1", nbf, nbf), N2("kint::cosx::N2", nbf, nbf);
    Kokkos::deep_copy(N1, M);
    linalg::trsm_lower(linalg::Side::Left, Op::N, nbf, nbf, 1.0, im.Lsn.data(), nbf, N1.data(),
                       nbf);
    linalg::trsm_lower(linalg::Side::Left, Op::T, nbf, nbf, 1.0, im.Lsn.data(), nbf, N1.data(),
                       nbf);
    mm(Op::N, Op::T, nbf, nbf, nbf, 1.0, N1.data(), nbf, im.Q.data(), nbf, 0.0, N2.data(), nbf);
    Matrix W("kint::cosx::W", nbf, nbf), Pz("kint::cosx::P0", nbf, nbf),
        N2s("kint::cosx::N2s", nbf, nbf);
    Kokkos::parallel_for(
        "kint::cosx::grad_wn",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>({0, 0}, {nbf, nbf}),
        KOKKOS_LAMBDA(const int i, const int j) {
          W(i, j) = -0.5 * (N1(i, j) + N1(j, i));
          N2s(i, j) = N2(i, j) + N2(j, i);
        });
    {
      const Matrix gS = IntegralPlan(im.ao).one_electron_gradient(W, Pz, {});
      const auto gsv = gs;
      Kokkos::parallel_for(
          "kint::cosx::grad_overlap", Policy(0, 3 * nsh),
          KOKKOS_LAMBDA(const int i) { gsv(i / 3, i % 3) += gS(i / 3, i % 3); });
    }
    // numerical overlap: Xd . (X N2s), and -(1/2) X . (X N2s) per point
    chunks(
        [&](int b0, int b1, int g0, int np) {
          mm(Op::N, Op::N, np, nbf, nbf, 1.0, X.data(), np, N2s.data(), nbf, 0.0, Y.data(), np);
          basis_term(b1 - b0, b0, g0, np, Y, 1.0);
          const auto x = X, y = Y, e = ew;
          Kokkos::parallel_for(
              "kint::cosx::grad_ew2", Policy(0, np), KOKKOS_LAMBDA(const int g) {
                double t = 0;
                for (int mu = 0; mu < nbf; ++mu)
                  t += x(g + size_t(np) * mu) * y(g + size_t(np) * mu);
                e(g0 + g) -= 0.5 * t;
              });
          lap(tp);
        },
        im.chunk_batch.size() == 2);
  }
  // partition weights, a launch of batches at a time
  if (natom > 1) {
    const int nbl = std::min(nbatch, 4096);
    Rows wr("kint::cosx::weight_rows", nbl, natom, 3);
    auto weights = [&](auto real) {
      using Real = decltype(real);
      using BK = detail::BeckeGradKernel<Real>;
      Kokkos::View<Real *, MemSpace> tab("kint::cosx::becke_pairs", 5 * size_t(natom) * natom);
      Kokkos::parallel_for("kint::cosx::becke_pairs", Policy(0, natom * natom),
                           detail::BeckePairTable<Real>{gd.atoms, tab.data(), natom});
      return [=](int b0, int nb) {
        Kokkos::parallel_for(
            "kint::cosx::grad_weights",
            Team(nb, BK::TEAM).set_scratch_size(0, Kokkos::PerTeam(BK::scratch_bytes(natom))),
            BK{gd.atoms, gd.points, gd.batch_offset, gd.batch_atom, ew, wr, tab.data(), natom, b0});
      };
    };
    // fp32 mode: the cell functions in float
    std::function<void(int, int)> run;
    if (f32)
      run = weights(0.0f);
    else
      run = weights(0.0);
    for (int b0 = 0; b0 < nbatch; b0 += nbl) {
      const int nb = std::min(nbl, nbatch - b0);
      run(b0, nb);
      const auto gav = ga;
      Kokkos::parallel_for(
          "kint::cosx::grad_weights_sum", Policy(0, 3 * natom), KOKKOS_LAMBDA(const int i) {
            double v = 0;
            for (int bl = 0; bl < nb; ++bl)
              v += wr(bl, i / 3, i % 3);
            gav(i / 3, i % 3) += v;
          });
    }
  }
  lap(tw);
  if (im.profile)
    std::printf("COSX gradient: collocation %.1f, F %.1f, potentials %.1f, derivative "
                "integrals %.1f, basis terms %.1f, projector %.1f, weights %.1f ms\n",
                tc * 1e3, tf * 1e3, te * 1e3, ti * 1e3, tb * 1e3, tp * 1e3, tw * 1e3);
  // the batches' atoms, in batch order
  auto hs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, gs);
  auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, gb);
  auto ha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, ga);
  auto hat = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, gd.batch_atom);
  Kokkos::View<double **, Kokkos::LayoutLeft, Kokkos::HostSpace> h("kint::cosx::gradient_h", ncol,
                                                                   3);
  for (int s = 0; s < nsh; ++s)
    for (int d = 0; d < 3; ++d)
      h(s, d) = hs(s, d);
  for (int b = 0; b < nbatch; ++b)
    for (int d = 0; d < 3; ++d)
      h(nsh + hat(b), d) += hb(b, d);
  for (int a = 0; a < natom; ++a)
    for (int d = 0; d < 3; ++d)
      h(nsh + a, d) += ha(a, d);
  Matrix out("kint::cosx::gradient", ncol, 3);
  Kokkos::deep_copy(out, h);
  return out;
}

} // namespace kint

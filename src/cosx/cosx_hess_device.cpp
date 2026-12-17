#include "core/dispatch.h"
#include "cosx/cosx_plan.h"
#include "cosx/kernels_cosx_hess.h"
#include "grid/becke_hessian.h"
#include <algorithm>
#include <cstdio>
#include <kint/core/spherical.h>
#include <kint/linalg.h>
#include <stdexcept>

// The COSX exchange Hessian's grid terms on device backends. The grid is
// taken in chunks of whole batches; within one, every array is point-fastest
// (see kernels_cosx_hess.h) and the derivatives with the points moving with
// their atoms come from projecting the per-point vectors indexed by a
// coordinate (ProjectKernel) before they are summed over the points, the
// terms that are not products of such vectors summed per parent atom.
namespace kint {

namespace {
using DV = Kokkos::View<double *, MemSpace>;
using IV = Kokkos::View<int *, MemSpace>;

IV upload(const std::vector<int> &h, const char *name) {
  IV d(name, std::max<size_t>(h.size(), 1));
  if (!h.empty())
    Kokkos::deep_copy(Kokkos::subview(d, std::make_pair(size_t(0), h.size())),
                      Kokkos::View<const int *, Kokkos::HostSpace,
                                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h.data(), h.size()));
  return d;
}
} // namespace

COSXPlan::HessianTerms COSXPlan::hessian_terms(const Matrix &Co, const Matrix &Bm,
                                               const Matrix &QxCo,
                                               const std::vector<int> &shell_atom_h,
                                               double threshold, double omega,
                                               bool fp32) const {
  using linalg::Op;
  const auto &im = *m_impl;
  const int nbf = im.ao.nbf(), nsh = im.ao.nshells();
  const auto &gd = im.grid.device();
  const int natom = int(gd.atoms.extent(0)), n3 = 3 * natom;
  const int no = int(Co.extent(1));
  const bool fit = im.Q.extent(0) > 0;
  const bool hasx = fit && QxCo.extent(0) > 0;
  if (int(shell_atom_h.size()) != nsh)
    throw std::invalid_argument("kint::COSXPlan::hessian_terms: one atom per shell");
  if (int(Co.extent(0)) != nbf || int(Bm.extent(0)) != nbf || int(Bm.extent(1)) != nbf)
    throw std::invalid_argument("kint::COSXPlan::hessian_terms: matrix sizes");
  if (hasx && (int(QxCo.extent(0)) != nbf || QxCo.extent(1) != size_t(no) * n3))
    throw std::invalid_argument("kint::COSXPlan::hessian_terms: QxCo is [nbf][no 3 natom]");
  im.ensure_ident();
  const bool pure = im.ao.pure();
  const auto bs = im.ao.device();

  // the functions of each atom, and per class the pairs with a shell on each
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
  const IV d_abf_off = upload(abf_off, "kint::cosx::hess_abf_off"),
           d_abf = upload(abf, "kint::cosx::hess_abf"),
           d_bf_atom = upload(bf_atom, "kint::cosx::hess_bf_atom"),
           d_shell_atom = upload(shell_atom_h, "kint::cosx::hess_shell_atom");
  std::vector<IV> c_off(im.classes.size()), c_pairs(im.classes.size());
  for (size_t c = 0; c < im.classes.size(); ++c) {
    const auto &cp = im.pairs[c];
    auto pa = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, cp.pa);
    auto pb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, cp.pb);
    std::vector<std::vector<int>> per(natom);
    for (size_t i = 0; i < pa.extent(0); ++i) {
      const int A = shell_atom_h[pa(i)], B = shell_atom_h[pb(i)];
      per[A].push_back(int(i));
      if (B != A)
        per[B].push_back(int(i));
    }
    std::vector<int> off(natom + 1, 0), lst;
    for (int A = 0; A < natom; ++A) {
      lst.insert(lst.end(), per[A].begin(), per[A].end());
      off[A + 1] = int(lst.size());
    }
    c_off[c] = upload(off, "kint::cosx::hess_pair_off");
    c_pairs[c] = upload(lst, "kint::cosx::hess_pairs");
  }

  auto mm = [&](Op ta, Op tb, int m, int n, int k, double alpha, const double *A, int lda,
                const double *B, int ldb, double beta, double *C, int ldc) {
    if (m > 0 && n > 0 && k > 0)
      linalg::gemm(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                   device_fp64_weak ? linalg::Precision::FP64Emulated : linalg::Precision::FP64);
  };
  // native: thin products over many points, which emulation does not speed up
  auto mm64 = [&](Op ta, Op tb, int m, int n, int k, double alpha, const double *A, int lda,
                  const double *B, int ldb, double beta, double *C, int ldc) {
    if (m > 0 && n > 0 && k > 0)
      linalg::gemm(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
  };
  auto bmm = [&](Op ta, Op tb, int m, int n, int k, double alpha, const double *A, int lda,
                 long long sa, const double *B, int ldb, long long sb, double beta, double *C,
                 int ldc, long long sc, int batch) {
    if (m > 0 && n > 0 && k > 0)
      linalg::gemm_strided_batched(ta, tb, m, n, k, alpha, A, lda, sa, B, ldb, sb, beta, C, ldc,
                                   sc, batch);
  };
  using Policy = Range<>;
  using MD2 = Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>;
  using MD2L =
      Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Left, Kokkos::Iterate::Left>>;
  using Team = Kokkos::TeamPolicy<ExecSpace>;

  // D = C_o C_o^T, Q D, Q C_o
  Matrix D("kint::cosx::hess_D", nbf, nbf), QD("kint::cosx::hess_QD", nbf, nbf),
      QCo("kint::cosx::hess_QCo", nbf, no);
  mm(Op::N, Op::T, nbf, nbf, no, 1.0, Co.data(), nbf, Co.data(), nbf, 0.0, D.data(), nbf);
  if (fit) {
    mm(Op::N, Op::N, nbf, nbf, nbf, 1.0, im.Q.data(), nbf, D.data(), nbf, 0.0, QD.data(), nbf);
    mm(Op::N, Op::N, nbf, no, nbf, 1.0, im.Q.data(), nbf, Co.data(), nbf, 0.0, QCo.data(), nbf);
  } else {
    Kokkos::deep_copy(QD, D);
    Kokkos::deep_copy(QCo, Co);
  }
  // max over X of the column sums of |Q^X C_o|, for the screen
  DV zcol("kint::cosx::hess_zcol", std::max(no, 1));
  if (hasx) {
    const double *qx = QxCo.data();
    const auto z = zcol;
    Kokkos::parallel_for(
        "kint::cosx::hess_zcol", Policy(0, no), KOKKOS_LAMBDA(const int j) {
          double m = 0;
          for (int X = 0; X < n3; ++X) {
            double s = 0;
            for (int mu = 0; mu < nbf; ++mu)
              s += Kokkos::fabs(qx[mu + size_t(nbf) * (size_t(X) * no + j)]);
            m = Kokkos::fmax(m, s);
          }
          z(j) = m;
        });
  }
  Kokkos::View<double *, MemSpace> becke_tab;
  if (natom > 1) {
    becke_tab = DV("kint::cosx::hess_becke_pairs", 5 * size_t(natom) * natom);
    Kokkos::parallel_for("kint::cosx::hess_becke_pairs", Policy(0, natom * natom),
                         detail::BeckePairTable<double>{gd.atoms, becke_tab.data(), natom});
  }

  // outputs and accumulators
  HessianTerms out;
  const size_t fcol = size_t(3) * no;
  out.F = Matrix("kint::cosx::hess_F", nbf, fcol * n3);
  out.H = Matrix("kint::cosx::hess_H", n3, n3);
  out.e = DV("kint::cosx::hess_e", im.grid.npoints());
  Matrix Hs("kint::cosx::hess_Hs", n3, n3), Hr("kint::cosx::hess_Hr", n3, n3),
      G2("kint::cosx::hess_G2", 3 * nbf, 3 * nbf);
  DV S2("kint::cosx::hess_S2", size_t(natom) * natom * 6),
      S3("kint::cosx::hess_S3", size_t(natom) * natom * 9);

  // chunks: whole batches, as many points as the per-point arrays allow
  const int nbatch = im.grid.nbatches(), maxb = im.grid.max_batch_size();
  const size_t nn = size_t(nbf), nnox = size_t(no) * n3;
  const size_t per_point = sizeof(double) * (19 * nn + 8 * size_t(no) + (hasx ? 7 : 5) * nnox +
                                             nn * no + size_t(no) * no + 2 * nn * n3 + 2 * n3 +
                                             15 * size_t(natom)) +
                           sizeof(int) +
                           (fp32 ? sizeof(float) * (nn * n3 + nn + nnox + size_t(no)) : 0);
  const size_t budget =
      std::clamp<size_t>(linalg::free_bytes() / 2, size_t(1) << 30, size_t(8) << 30);
  const int target = int(std::clamp<size_t>(budget / per_point, size_t(maxb),
                                            size_t(im.grid.npoints())));
  const auto *bo = im.batch_offset_host.data();
  std::vector<int> batch_atom_h(nbatch);
  {
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, gd.batch_atom);
    for (int b = 0; b < nbatch; ++b)
      batch_atom_h[b] = h(b);
  }
  int npmax = 0, nbmax = 0;
  std::vector<int> chunk{0};
  for (int b = 0; b < nbatch;) {
    int e = b + 1;
    while (e < nbatch && bo[e + 1] - bo[b] <= target)
      ++e;
    npmax = std::max(npmax, bo[e] - bo[b]);
    nbmax = std::max(nbmax, e - b);
    chunk.push_back(e);
    b = e;
  }
  const size_t P1 = size_t(npmax);
  auto dv = [](const char *name, size_t n) { return DV(name, std::max<size_t>(n, 1)); };
  DV X = dv("hess_X", P1 * nn), Xd = dv("hess_Xd", 3 * P1 * nn), X2 = dv("hess_X2", 6 * P1 * nn),
     U = dv("hess_U", P1 * nn), V = dv("hess_V", P1 * nn), PB = dv("hess_PB", P1 * nn),
     H1 = dv("hess_H1", P1 * nn), GU = dv("hess_GU", P1 * nn), GV = dv("hess_GV", P1 * nn),
     Bd = dv("hess_Bd", 3 * P1 * nn);
  DV psi = dv("hess_psi", P1 * no), chi = dv("hess_chi", P1 * no), GUCo = dv("hess_GUCo", P1 * no),
     GVCo = dv("hess_GVCo", P1 * no), wpsi = dv("hess_wpsi", P1 * no),
     wchi = dv("hess_wchi", P1 * no), wGVCo = dv("hess_wGVCo", P1 * no),
     wGUCo = dv("hess_wGUCo", P1 * no);
  DV xi = dv("hess_xi", hasx ? P1 * nnox : 0), psik = dv("hess_psik", P1 * nnox),
     chik = dv("hess_chik", P1 * nnox), GVkCo = dv("hess_GVkCo", P1 * nnox),
     TVCo = dv("hess_TVCo", P1 * nnox), TUCo = dv("hess_TUCo", P1 * nnox),
     GXCo = dv("hess_GXCo", hasx ? P1 * nnox : 0);
  DV GC = dv("hess_GC", P1 * nn * no), MG = dv("hess_MG", P1 * no * no),
     TV = dv("hess_TV", P1 * nn * n3), TU = dv("hess_TU", P1 * nn * n3);
  DV Ef = dv("hess_Ef", P1 * n3), dW = dv("hess_dW", P1 * n3), q = dv("hess_q", P1 * natom * 6),
     tt = dv("hess_t", P1 * natom * 9);
  DV dm = dv("hess_dm", size_t(nbmax) * nn), um = dv("hess_um", size_t(nbmax) * nn),
     pm = dv("hess_pm", size_t(nbmax) * nn);
  Kokkos::View<float *, MemSpace> mF("hess_maxF", size_t(nbmax) * nsh);
  // fp32 integrals: A C_o from an fp32 C_o into an fp32 GC
  using FV = Kokkos::View<float *, MemSpace>;
  // and C_o^T in fp32 (rows padded to JT) for the products against C_o
  const int ldt = (no + 15) / 16 * 16;
  FV Cof("hess_Cof", fp32 ? size_t(nbf) * no : 1), GCf("hess_GCf", fp32 ? P1 * nn * no : 1),
      CoTf("hess_CoTf", fp32 ? size_t(ldt) * nbf : 1);
  if (fp32) {
    const double *c = Co.data();
    float *cf = Cof.data(), *ct = CoTf.data();
    Kokkos::parallel_for(
        "kint::cosx::hess_cof", Policy(0, size_t(nbf) * no), KOKKOS_LAMBDA(const size_t i) {
          cf[i] = float(c[i]);
          ct[i / nbf + size_t(ldt) * (i % nbf)] = float(c[i]);
        });
  }
  // out_x = A_x C_o (np x no) for nx A's (np x nbf) blk apart: in fp32 with
  // fp32 integrals, whose A are only fp32-accurate
  auto co_product = [&](const auto *A, const DV &o, int np, int nx) {
    using TA = std::remove_cv_t<std::remove_pointer_t<decltype(A)>>;
    using K = detail::CoProductKernel<TA>;
    Kokkos::parallel_for("kint::cosx::hess_co_product", Policy(0, K::size(np, no, nx)),
                         K{A, CoTf.data(), o.data(), np, nbf, no, ldt, nx});
  };
  DV R0 = dv("hess_R0", 6 * nn * no);
  DV bscr = dv("hess_becke_scratch", natom > 1 ? P1 * 6 * natom : 0);
  // the Fock derivatives' products, one GEMM each over every coordinate:
  // FA[mu + nbf (j + no X)] and FB[mu + nbf (X + n3 j)]
  DV FA = dv("hess_FA", fp32 ? 1 : nn * no * n3), FB = dv("hess_FB", fp32 ? 1 : nn * no * n3);
  // with fp32 integrals the products' integral-derived factors are only
  // fp32-accurate, and the products run in fp32 on copies of both factors
  FV FAf("hess_FAf", fp32 ? nn * no * n3 : 1), FBf("hess_FBf", fp32 ? nn * no * n3 : 1),
      Taf("hess_Taf", fp32 ? P1 * nn * n3 : 1), Saf("hess_Saf", fp32 ? P1 * nn : 1),
      Sbf("hess_Sbf", fp32 ? P1 * nnox : 1), Swf("hess_Swf", fp32 ? P1 * no : 1);
  auto to_float = [](const DV &x, FV &y, size_t n) {
    const double *xs = x.data();
    float *ys = y.data();
    Kokkos::parallel_for(
        "kint::cosx::hess_to_float", Policy(0, n),
        KOKKOS_LAMBDA(const size_t i) { ys[i] = float(xs[i]); });
  };
  auto smm = [&](Op ta, Op tb, int m, int n, int k, float alpha, const float *A, int lda,
                 const float *B, int ldb, float beta, float *C, int ldc) {
    if (m > 0 && n > 0 && k > 0)
      linalg::gemm(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
  };
  // the second derivatives' rows: about a thousand teams per class launch,
  // as far as ~512 MB of rows allow
  const size_t rowsz = size_t(n3) * n3;
  constexpr int NW = 4; // warps per second-derivative team, a row each
  const int nseg = std::clamp(
      int(std::min<size_t>(1024 / std::max(nbmax, 1),
                           (size_t(512) << 20) /
                               (sizeof(double) * NW * rowsz * std::max(nbmax, 1)))),
      1, 64);
  DV rows = dv("hess_rows", size_t(nbmax) * nseg * NW * rowsz);
  const int team = std::min(256, (maxb + 31) / 32 * 32);

  double tphase[12] = {};
  Kokkos::Timer timer;
  auto lap = [&](int i) {
    if (im.profile) {
      Kokkos::fence();
      tphase[i] += timer.seconds();
      timer.reset();
    }
  };

  for (size_t ci = 0; ci + 1 < chunk.size(); ++ci) {
    const int b0 = chunk[ci], b1 = chunk[ci + 1], nb = b1 - b0;
    const int g0 = bo[b0], np = bo[b1] - g0;
    const size_t blk = size_t(np) * nbf, onp = size_t(np) * no, xnp = size_t(np) * nnox;
    // parents per point, and the chunk's segments of one parent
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
    const int nsegp = int(seg_atom.size());
    const IV d_parent = upload(parent, "kint::cosx::hess_parent"),
             d_seg_off = upload(seg_off, "kint::cosx::hess_seg_off"),
             d_seg_atom = upload(seg_atom, "kint::cosx::hess_seg_atom");
    const auto pts = gd.points;

    // basis to second derivatives; u, v, phi B, psi, chi, xi
    Kokkos::parallel_for("kint::cosx::hess_collocation", MD2L({0, 0}, {np, nsh}),
                         detail::CollocationHessKernel{bs, pure, pts, g0, np, blk, X.data(),
                                                       Xd.data(), X2.data()});
    mm(Op::N, Op::N, np, nbf, nbf, 1.0, X.data(), np, D.data(), nbf, 0.0, U.data(), np);
    mm(Op::N, Op::N, np, nbf, nbf, 1.0, X.data(), np, QD.data(), nbf, 0.0, V.data(), np);
    mm(Op::N, Op::N, np, nbf, nbf, 1.0, X.data(), np, Bm.data(), nbf, 0.0, PB.data(), np);
    mm(Op::N, Op::N, np, no, nbf, 1.0, X.data(), np, Co.data(), nbf, 0.0, psi.data(), np);
    mm(Op::N, Op::N, np, no, nbf, 1.0, X.data(), np, QCo.data(), nbf, 0.0, chi.data(), np);
    if (hasx)
      mm(Op::N, Op::N, np, no * n3, nbf, 1.0, X.data(), np, QxCo.data(), nbf, 0.0, xi.data(), np);
    Kokkos::parallel_for("kint::cosx::hess_psik", Policy(0, xnp),
                         detail::AtomDerivCoefKernel{Xd.data(), Co.data(), psik.data(),
                                                     d_abf_off.data(), d_abf.data(), np, nbf, no,
                                                     n3, blk});
    Kokkos::parallel_for("kint::cosx::hess_chik", Policy(0, xnp),
                         detail::AtomDerivCoefKernel{Xd.data(), QCo.data(), chik.data(),
                                                     d_abf_off.data(), d_abf.data(), np, nbf, no,
                                                     n3, blk});
    // the screen
    Kokkos::parallel_for("kint::cosx::hess_bfmax", MD2({0, 0}, {nb, nbf}),
                         detail::HessBatchMaxKernel{gd.batch_offset.data(), b0, g0, np, nbf, blk,
                                                    X.data(), Xd.data(), U.data(), V.data(),
                                                    dm.data(), um.data(), pm.data()});
    Kokkos::parallel_for("kint::cosx::hess_shellmax", MD2({0, 0}, {nb, nsh}),
                         detail::HessShellMaxKernel{bs, pure, D.data(), QD.data(), Co.data(),
                                                    hasx ? zcol.data() : nullptr, dm.data(),
                                                    um.data(), pm.data(), d_abf_off.data(),
                                                    d_abf.data(), nbf, no, natom, nsh, mF.data()});
    lap(0);

    // A C_o at every point, then C_o^T A C_o
    if (fp32)
      Kokkos::deep_copy(Kokkos::subview(GCf, std::make_pair(size_t(0), blk * no)), 0.0f);
    else
      Kokkos::deep_copy(Kokkos::subview(GC, std::make_pair(size_t(0), blk * no)), 0.0);
    {
      detail::CosxScreen sc;
      sc.maxF = mF.data();
      sc.thr = threshold;
      sc.product = true;
      detail::CosxMulti m;
      m.nd = no;
      m.ldf = 1;
      m.fp = 0;
      m.fstride = size_t(nbf);
      m.gstride = blk;
      m.slab = blk * no;
      m.nslab = 1;
      m.in_order = true;
      if (fp32) {
        im.esp_chunk(b0, nb, g0, np, Cof.data(), GCf.data(), sc, true, omega * omega, m);
        const float *gf = GCf.data();
        double *g = GC.data();
        Kokkos::parallel_for(
            "kint::cosx::hess_gcf", Policy(0, blk * no),
            KOKKOS_LAMBDA(const size_t i) { g[i] = double(gf[i]); });
      } else {
        im.esp_chunk(b0, nb, g0, np, Co.data(), GC.data(), sc, false, omega * omega, m);
      }
    }
    if (fp32)
      co_product(GCf.data(), MG, np, no);
    else
      bmm(Op::N, Op::N, np, no, nbf, 1.0, GC.data(), np, (long long)blk, Co.data(), nbf, 0, 0.0,
          MG.data(), np, (long long)onp, no);
    lap(1);
    // A u, A v, their C_o^T, and A u^c, A v^c (TU, TV), C_o^T A v^c
    auto product = [&](const DV &G, int W, const DV &vec, int nc, DV &o, bool acc) {
      auto run = [&](auto *g, auto ct) {
        using K = detail::PointProductKernel<std::remove_cv_t<std::remove_pointer_t<decltype(g)>>,
                                             decltype(ct)::value>;
        Kokkos::parallel_for("kint::cosx::hess_product", Policy(0, K::size(np, W, nc)),
                             K{g, vec.data(), o.data(), np, W, no, nc, acc});
      };
      // with fp32 integrals A C_o is itself only fp32-accurate: its products
      // in fp32
      const bool f = fp32 && G.data() == GC.data();
      if (nc == 1) {
        if (f)
          run(GCf.data(), std::integral_constant<int, 1>{});
        else
          run(G.data(), std::integral_constant<int, 1>{});
      } else {
        if (f)
          run(GCf.data(), std::integral_constant<int, 8>{});
        else
          run(G.data(), std::integral_constant<int, 8>{});
      }
    };
    product(GC, nbf, psi, 1, GU, false);
    product(GC, nbf, chi, 1, GV, false);
    product(MG, no, psi, 1, GUCo, false);
    product(MG, no, chi, 1, GVCo, false);
    product(GC, nbf, psik, n3, TU, false);
    product(GC, nbf, chik, n3, TV, false);
    product(MG, no, chik, n3, GVkCo, false);
    lap(2);

    // the integrals' derivatives: (dA/dX) v and u into TV, TU; the second
    // derivatives against u v^T into rows
    detail::CosxHessIntArgs L{};
    L.ab = nullptr;
    L.pts = gd.points.data();
    L.bo = gd.batch_offset.data();
    L.batch_atom = gd.batch_atom.data();
    L.first_bf = bs.first_bf.data();
    L.shell_atom = d_shell_atom.data();
    L.boys = im.boys.data.data();
    L.boys_f32 = im.boys.data_f32.data();
    L.f32 = fp32;
    L.maxF = mF.data();
    L.nshell = nsh;
    L.b0 = b0;
    L.nb = nb;
    L.g0 = g0;
    L.np = np;
    L.nbf = nbf;
    L.natom = natom;
    L.team = team;
    L.thr = threshold;
    L.omega2 = omega * omega;
    L.U = U.data();
    L.V = V.data();
    L.TV = TV.data();
    L.TU = TU.data();
    L.nseg = nseg;
    L.rows = rows.data();
    for (size_t c = 0; c < im.classes.size(); ++c) {
      const auto [la, lb] = im.classes[c];
      const auto &cpr = im.pairs[c];
      L.cd = {cpr.pa.data(),   cpr.pb.data(),    cpr.prim_off.data(),  cpr.screen.data(),
              cpr.prim.data(), cpr.primf.data(), int(cpr.pa.extent(0))};
      L.ab = cpr.ab.data();
      L.atom_off = c_off[c].data();
      L.atom_pairs = c_pairs[c].data();
      detail::dispatch_l<max_l_ao + 1>(la, [&](auto LA) {
        detail::dispatch_l<LA() + 1>(lb, [&](auto LB) {
          if (pure)
            detail::launch_cosx_hess_deriv<LA(), LB(), true>(L);
          else
            detail::launch_cosx_hess_deriv<LA(), LB(), false>(L);
        });
      });
    }
    lap(3);
    for (size_t c = 0; c < im.classes.size(); ++c) {
      const auto [la, lb] = im.classes[c];
      const auto &cpr = im.pairs[c];
      L.cd = {cpr.pa.data(),   cpr.pb.data(),    cpr.prim_off.data(),  cpr.screen.data(),
              cpr.prim.data(), cpr.primf.data(), int(cpr.pa.extent(0))};
      L.ab = cpr.ab.data();
      detail::dispatch_l<max_l_ao + 1>(la, [&](auto LA) {
        detail::dispatch_l<LA() + 1>(lb, [&](auto LB) {
          if (pure)
            detail::launch_cosx_hess_second<LA(), LB(), true>(L);
          else
            detail::launch_cosx_hess_second<LA(), LB(), false>(L);
        });
      });
    }
    {
      const int nr = nb * nseg * NW;
      const double *r = rows.data();
      double *h = Hr.data();
      Kokkos::parallel_for(
          "kint::cosx::hess_rows", Policy(0, rowsz), KOKKOS_LAMBDA(const size_t i) {
            double s = 0;
            for (int k = 0; k < nr; ++k)
              s += r[size_t(k) * rowsz + i];
            h[i] += s;
          });
      Kokkos::deep_copy(Kokkos::subview(rows, std::make_pair(size_t(0), size_t(nr) * rowsz)), 0.0);
    }
    lap(4);

    // H1 = (A v) D + (A u) (Q D)^T + 2 phi B; e = u.A v + phi.B phi; the
    // first derivatives Ef; the basis pairs' terms per parent
    Kokkos::deep_copy(Kokkos::subview(H1, std::make_pair(size_t(0), blk)),
                      Kokkos::subview(PB, std::make_pair(size_t(0), blk)));
    mm(Op::N, Op::N, np, nbf, nbf, 1.0, GV.data(), np, D.data(), nbf, 2.0, H1.data(), np);
    mm(Op::N, Op::T, np, nbf, nbf, 1.0, GU.data(), np, QD.data(), nbf, 1.0, H1.data(), np);
    {
      const double *u = U.data(), *gv = GV.data(), *x = X.data(), *pb = PB.data();
      double *ev = out.e.data();
      Kokkos::parallel_for(
          "kint::cosx::hess_e", Policy(0, np), KOKKOS_LAMBDA(const int g) {
            double s = 0;
            for (int mu = 0; mu < nbf; ++mu) {
              const size_t i = g + size_t(np) * mu;
              s += u[i] * gv[i] + x[i] * pb[i];
            }
            ev[g0 + g] = s;
          });
    }
    Kokkos::parallel_for("kint::cosx::hess_ef", Policy(0, size_t(np) * n3),
                         detail::HessEfKernel{Xd.data(), H1.data(), U.data(), TV.data(),
                                              GUCo.data(), chik.data(), d_abf_off.data(),
                                              d_abf.data(), Ef.data(), np, nbf, no, blk});
    for (int a = 0; a < 3; ++a)
      mm(Op::N, Op::N, np, nbf, nbf, 1.0, Xd.data() + a * blk, np, Bm.data(), nbf, 0.0,
         Bd.data() + a * blk, np);
    Kokkos::parallel_for("kint::cosx::hess_basis_pairs", MD2({0, 0}, {np, natom}),
                         detail::HessBasisPairKernel{X2.data(), H1.data(), Xd.data(), Bd.data(),
                                                     d_abf_off.data(), d_abf.data(), pts, q.data(),
                                                     tt.data(), g0, np, natom, blk});
    Kokkos::parallel_for("kint::cosx::hess_seg_q", MD2({0, 0}, {nsegp, 6 * natom}),
                         detail::SegmentSumKernel{q.data(), S2.data(), d_seg_off.data(),
                                                  d_seg_atom.data(), np, 6 * natom});
    Kokkos::parallel_for("kint::cosx::hess_seg_t", MD2({0, 0}, {nsegp, 9 * natom}),
                         detail::SegmentSumKernel{tt.data(), S3.data(), d_seg_off.data(),
                                                  d_seg_atom.data(), np, 9 * natom});
    {
      // w d phi (in X2, done with) against d phi
      double *wx = X2.data();
      const double *xd = Xd.data();
      Kokkos::parallel_for(
          "kint::cosx::hess_wdphi", Policy(0, 3 * blk), KOKKOS_LAMBDA(const size_t i) {
            wx[i] = pts(g0 + int(i % np), 3) * xd[i];
          });
      mm(Op::T, Op::N, 3 * nbf, 3 * nbf, np, 1.0, Xd.data(), np, X2.data(), np, 1.0, G2.data(),
         3 * nbf);
    }
    if (fp32) {
      co_product(TV.data(), TVCo, np, n3);
      co_product(TU.data(), TUCo, np, n3);
    } else {
      bmm(Op::N, Op::N, np, no, nbf, 1.0, TV.data(), np, (long long)blk, Co.data(), nbf, 0, 0.0,
          TVCo.data(), np, (long long)onp, n3);
      bmm(Op::N, Op::N, np, no, nbf, 1.0, TU.data(), np, (long long)blk, Co.data(), nbf, 0, 0.0,
          TUCo.data(), np, (long long)onp, n3);
    }
    lap(5);

    // the partition weights' derivatives, the points moving
    // (a thread per point)
    if (natom > 1) {
      detail::BeckeGradKernel<double> bk{gd.atoms, gd.points, gd.batch_offset, gd.batch_atom,
                                         {},       {},        becke_tab.data(), natom, b0};
      Kokkos::parallel_for("kint::cosx::hess_becke", Policy(0, np),
                           detail::BeckeDerivPointKernel{bk, gd.points.data() + 4 * size_t(g0),
                                                         d_parent.data(), np, dW.data(),
                                                         bscr.data()});
    } else {
      Kokkos::deep_copy(Kokkos::subview(dW, std::make_pair(size_t(0), size_t(np) * n3)), 0.0);
    }
    // the points move with their atoms
    auto project = [&](const DV &a, int K) {
      Kokkos::parallel_for("kint::cosx::hess_project", Policy(0, size_t(np) * K),
                           detail::ProjectKernel{a.data(), d_parent.data(), np, K, natom});
    };
    project(psik, no);
    project(chik, no);
    project(TV, nbf);
    project(TU, nbf);
    project(TVCo, no);
    project(TUCo, no);
    project(GVkCo, no);
    project(Ef, 1);
    {
      double *a = psik.data(), *b = chik.data();
      Kokkos::parallel_for(
          "kint::cosx::hess_wscale", Policy(0, xnp), KOKKOS_LAMBDA(const size_t i) {
            const double w = pts(g0 + int(i % np), 3);
            a[i] *= w;
            b[i] *= w;
          });
    }
    // the products' second derivatives, and the weights' cross terms
    {
      const int K = int(onp);
      mm64(Op::T, Op::N, n3, n3, K, 1.0, psik.data(), K, TVCo.data(), K, 1.0, Hs.data(), n3);
      mm64(Op::T, Op::N, n3, n3, K, 1.0, chik.data(), K, TUCo.data(), K, 1.0, Hs.data(), n3);
      mm64(Op::T, Op::N, n3, n3, K, -1.0, psik.data(), K, GVkCo.data(), K, 1.0, Hs.data(), n3);
      mm64(Op::T, Op::N, n3, n3, np, 1.0, dW.data(), np, Ef.data(), np, 1.0, Hs.data(), n3);
    }
    lap(6);

    // Fock derivatives
    if (hasx) {
      product(MG, no, xi, n3, GXCo, false);
      product(GC, nbf, xi, n3, TV, true);
    }
    {
      const double *ps = psi.data(), *ch = chi.data(), *gvc = GVCo.data(), *guc = GUCo.data();
      double *a = wpsi.data(), *b = wchi.data(), *c = wGVCo.data(), *d = wGUCo.data();
      Kokkos::parallel_for(
          "kint::cosx::hess_wsmall", Policy(0, onp), KOKKOS_LAMBDA(const size_t i) {
            const double w = pts(g0 + int(i % np), 3);
            a[i] = 0.5 * w * ps[i];
            b[i] = w * ch[i];
            c[i] = w * gvc[i];
            d[i] = w * guc[i];
          });
      double *tvc = TVCo.data(), *tuc = TUCo.data(), *pk = psik.data(), *ck = chik.data();
      const double *gx = GXCo.data(), *dw = dW.data();
      Kokkos::parallel_for(
          "kint::cosx::hess_fock_rhs", Policy(0, xnp), KOKKOS_LAMBDA(const size_t i) {
            const int g = int(i % np);
            const size_t r = i / np;
            const int j = int(r % no), cc = int(r / no);
            const double w = pts(g0 + g, 3), dwv = dw[size_t(cc) * np + g];
            const size_t gj = g + size_t(np) * j;
            tvc[i] = 0.5 * (w * tvc[i] + gvc[gj] * dwv + (hasx ? w * gx[i] : 0.0));
            tuc[i] = w * tuc[i] + guc[gj] * dwv;
            pk[i] = 0.5 * (pk[i] + ps[gj] * dwv);
            ck[i] = ck[i] + ch[gj] * dwv;
          });
    }
    {
      double *F = out.F.data();
      const size_t mid = size_t(nbf) * no;
      lap(7);
      // part k of F (orbital columns k no..): FA, plus FB when with_b
      auto scatter = [&](int k, bool with_b) {
        const double *fa = FA.data(), *fb = FB.data();
        const float *faf = FAf.data(), *fbf = FBf.data();
        const bool f = fp32;
        Kokkos::parallel_for(
            "kint::cosx::hess_fock_scatter", Policy(0, size_t(nbf) * no * n3),
            KOKKOS_LAMBDA(const size_t i) {
              const int mu = int(i % nbf), j = int((i / nbf) % no), Xc = int(i / mid);
              const size_t ib = mu + size_t(nbf) * (Xc + size_t(n3) * j);
              double v = f ? double(faf[i]) : fa[i];
              if (with_b)
                v += f ? double(fbf[ib]) : fb[ib];
              F[mu + size_t(nbf) * (size_t(Xc) * fcol + size_t(k) * no + j)] += v;
            });
      };
      const int nx = no * n3, nfx = nbf * n3;
      if (fp32) {
        float *fa = FAf.data(), *fb = FBf.data(), *ta = Taf.data(), *sa = Saf.data(),
              *sb = Sbf.data(), *sw = Swf.data();
        to_float(X, Saf, blk);
        to_float(TVCo, Sbf, xnp);
        smm(Op::T, Op::N, nbf, nx, np, 1.0f, sa, np, sb, np, 0.0f, fa, nbf);
        to_float(GV, Saf, blk);
        to_float(psik, Sbf, xnp);
        smm(Op::T, Op::N, nbf, nx, np, 1.0f, sa, np, sb, np, 1.0f, fa, nbf);
        to_float(TV, Taf, blk * n3);
        to_float(wpsi, Swf, onp);
        smm(Op::T, Op::N, nfx, no, np, 1.0f, ta, np, sw, np, 0.0f, fb, nfx);
        scatter(0, true);
        to_float(X, Saf, blk);
        to_float(TUCo, Sbf, xnp);
        smm(Op::T, Op::N, nbf, nx, np, 1.0f, sa, np, sb, np, 0.0f, fa, nbf);
        scatter(1, false);
        to_float(GU, Saf, blk);
        to_float(chik, Sbf, xnp);
        smm(Op::T, Op::N, nbf, nx, np, 1.0f, sa, np, sb, np, 0.0f, fa, nbf);
        to_float(TU, Taf, blk * n3);
        to_float(wchi, Swf, onp);
        smm(Op::T, Op::N, nfx, no, np, 1.0f, ta, np, sw, np, 0.0f, fb, nfx);
        scatter(2, true);
      } else {
        mm(Op::T, Op::N, nbf, nx, np, 1.0, X.data(), np, TVCo.data(), np, 0.0, FA.data(), nbf);
        mm(Op::T, Op::N, nbf, nx, np, 1.0, GV.data(), np, psik.data(), np, 1.0, FA.data(), nbf);
        mm(Op::T, Op::N, nfx, no, np, 1.0, TV.data(), np, wpsi.data(), np, 0.0, FB.data(), nfx);
        scatter(0, true);
        mm(Op::T, Op::N, nbf, nx, np, 1.0, X.data(), np, TUCo.data(), np, 0.0, FA.data(), nbf);
        scatter(1, false);
        mm(Op::T, Op::N, nbf, nx, np, 1.0, GU.data(), np, chik.data(), np, 0.0, FA.data(), nbf);
        mm(Op::T, Op::N, nfx, no, np, 1.0, TU.data(), np, wchi.data(), np, 0.0, FB.data(), nfx);
        scatter(2, true);
      }
      lap(8);
      // the basis functions differentiated themselves: rows of each atom's
      // functions, and for each parent all rows (the points moving)
      for (int a = 0; a < 3; ++a) {
        mm(Op::T, Op::N, nbf, no, np, -0.5, Xd.data() + a * blk, np, wGVCo.data(), np, 0.0,
           R0.data() + a * mid, nbf);
        mm(Op::T, Op::N, nbf, no, np, -1.0, Xd.data() + a * blk, np, wGUCo.data(), np, 0.0,
           R0.data() + (3 + a) * mid, nbf);
      }
      {
        const double *r0 = R0.data();
        const int *ba = d_bf_atom.data();
        Kokkos::parallel_for(
            "kint::cosx::hess_rows_of_atoms", Policy(0, 3 * mid), KOKKOS_LAMBDA(const size_t i) {
              const int mu = int(i % nbf), j = int((i / nbf) % no), a = int(i / mid);
              double *Fx = F + size_t(3 * ba[mu] + a) * nbf * fcol;
              Fx[mu + size_t(nbf) * j] += r0[a * mid + mu + size_t(nbf) * j];
              Fx[mu + size_t(nbf) * (no + j)] += r0[(3 + a) * mid + mu + size_t(nbf) * j];
            });
      }
      lap(9);
      for (int s = 0; s < nsegp; ++s) {
        const int s0 = seg_off[s], len = seg_off[s + 1] - s0, P = seg_atom[s];
        for (int a = 0; a < 3; ++a) {
          double *Fx = F + size_t(3 * P + a) * nbf * fcol;
          mm(Op::T, Op::N, nbf, no, len, 0.5, Xd.data() + a * blk + s0, np, wGVCo.data() + s0, np,
             1.0, Fx, nbf);
          mm(Op::T, Op::N, nbf, no, len, 1.0, Xd.data() + a * blk + s0, np, wGUCo.data() + s0, np,
             1.0, Fx + mid, nbf);
        }
      }
    }
    lap(10);
  }

  // H: the rows' and products' sums, then the per-parent terms on the host
  {
    const double *hr = Hr.data(), *hs = Hs.data();
    auto H = out.H;
    Kokkos::parallel_for(
        "kint::cosx::hess_H", MD2({0, 0}, {n3, n3}), KOKKOS_LAMBDA(const int i, const int j) {
          H(i, j) = hr[i + size_t(n3) * j] + hs[i + size_t(n3) * j] + hs[j + size_t(n3) * i];
        });
  }
  Matrix T1("kint::cosx::hess_T1", n3, n3);
  {
    const double *g2 = G2.data(), *b = Bm.data();
    const int *off = d_abf_off.data(), *fl = d_abf.data();
    Kokkos::parallel_for(
        "kint::cosx::hess_T1", MD2({0, 0}, {n3, n3}), KOKKOS_LAMBDA(const int x, const int y) {
          const int A = x / 3, a = x % 3, C = y / 3, c = y % 3;
          const size_t ld = 3 * size_t(nbf);
          double s = 0;
          for (int i = off[A]; i < off[A + 1]; ++i)
            for (int k = off[C]; k < off[C + 1]; ++k) {
              const int mu = fl[i], nu = fl[k];
              s += b[mu + size_t(nbf) * nu] * g2[(a * nbf + mu) + ld * (c * nbf + nu)];
            }
          T1(x, y) = s;
        });
  }
  auto Hh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, out.H);
  auto T1h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, T1);
  auto S2h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, S2);
  auto S3h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, S3);
  constexpr int sym3[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
  auto s3 = [&](int P, int A, int a, int b) {
    return S3h((size_t(P) * natom + A) * 9 + 3 * a + b);
  };
  for (int P = 0; P < natom; ++P)
    for (int A = 0; A < natom; ++A)
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) {
          // one basis function twice: (E_A - E_P) m (E_A - E_P)^T
          const double m = S2h((size_t(P) * natom + A) * 6 + sym3[a][b]);
          Hh(3 * A + a, 3 * A + b) += m;
          Hh(3 * P + a, 3 * A + b) -= m;
          Hh(3 * A + a, 3 * P + b) -= m;
          Hh(3 * P + a, 3 * P + b) += m;
        }
  // B's cross term 2 sum_g w d'_X^T B d'_Y with the moving points' d'
  for (int A = 0; A < natom; ++A)
    for (int a = 0; a < 3; ++a)
      for (int C = 0; C < natom; ++C)
        for (int b = 0; b < 3; ++b) {
          double v = T1h(3 * A + a, 3 * C + b) - s3(C, A, a, b) - s3(A, C, b, a);
          if (A == C)
            for (int A2 = 0; A2 < natom; ++A2)
              v += s3(A, A2, a, b);
          Hh(3 * A + a, 3 * C + b) += 2.0 * v;
        }
  Kokkos::deep_copy(out.H, Hh);
  // the partition weights' second derivatives
  timer.reset();
  detail::add_becke_weight_hessian(im.grid, out.e.data(), nullptr, out.H);
  lap(11);
  if (im.profile)
    std::printf("COSX Hessian: setup %.1f, A C_o %.1f, products %.1f, derivative products %.1f, "
                "second derivatives %.1f, basis terms %.1f, weights and projection %.1f, Fock "
                "%.1f, weights' second derivatives %.1f ms (%zu chunks)\n",
                tphase[0] * 1e3, tphase[1] * 1e3, tphase[2] * 1e3, tphase[3] * 1e3,
                tphase[4] * 1e3, tphase[5] * 1e3, tphase[6] * 1e3,
                (tphase[7] + tphase[8] + tphase[9] + tphase[10]) * 1e3, tphase[11] * 1e3,
                chunk.size() - 1);
  if (im.profile)
    std::printf("  Fock: right-hand sides %.1f, products %.1f, atoms' rows %.1f, parents' rows "
                "%.1f ms\n",
                tphase[7] * 1e3, tphase[8] * 1e3, tphase[9] * 1e3, tphase[10] * 1e3);
  return out;
}

} // namespace kint

namespace kint {

Matrix COSXPlan::overlap_derivatives(const Matrix &Y, const std::vector<int> &shell_atom_h) const {
  using linalg::Op;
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
  const IV d_abf_off = upload(abf_off, "kint::cosx::sx_abf_off"),
           d_abf = upload(abf, "kint::cosx::sx_abf"),
           d_bf_atom = upload(bf_atom, "kint::cosx::sx_bf_atom");
  using Policy = Range<>;
  using MD2L =
      Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Left, Kokkos::Iterate::Left>>;
  using Team = Kokkos::TeamPolicy<ExecSpace>;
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
  const size_t per_point = sizeof(double) * (10 * nn + 2 * size_t(nc) + ncx + n3);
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
  DV X = dv("sx_X", P1 * nn), Xd = dv("sx_Xd", 3 * P1 * nn), X2 = dv("sx_X2", 6 * P1 * nn),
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
    const IV d_parent = upload(parent, "kint::cosx::sx_parent");
    const auto pts = gd.points;

    Kokkos::parallel_for("kint::cosx::sx_collocation", MD2L({0, 0}, {np, nsh}),
                         detail::CollocationHessKernel{bs, pure, pts, g0, np, blk, X.data(),
                                                       Xd.data(), X2.data()});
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

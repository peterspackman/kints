// The XC energy's nuclear Hessian terms (LDA, GGA, meta-GGA; unrestricted
// LDA and GGA) and the XC potential's
// nuclear derivatives (contracted with C_o), on the plan's chunks, taken in
// blocks of whole grid batches. Per block the derivatives with the basis
// functions moving are formed per point and local coordinate (the chunk's
// atoms), the points moving with their parents by projection (the
// translational invariance of each point's integrand), and the partition
// weights' derivatives from the Becke kernel; the second-order weight term,
// which needs only the integrand, is left to the grid's owner.
#include "cosx/kernels_cosx_hess.h"
#include "xc/kernels_xc.h"
#include "xc/kernels_xc_hess.h"
#include "grid/becke_hessian.h"
#include "xc/xc_impl.h"
#include <algorithm>
#include <cstdio>
#include <kint/linalg.h>
#include <stdexcept>

namespace kint {

namespace {
using DV = Kokkos::View<double *, MemSpace>;
using IV = Kokkos::View<int *, MemSpace>;

template <typename T> Kokkos::View<T *, MemSpace> upload(const std::vector<T> &h, const char *name) {
  Kokkos::View<T *, MemSpace> d(name, std::max<size_t>(h.size(), 1));
  if (!h.empty())
    Kokkos::deep_copy(
        Kokkos::subview(d, std::make_pair(size_t(0), h.size())),
        Kokkos::View<const T *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
            h.data(), h.size()));
  return d;
}

using Rect = Kokkos::MDRangePolicy<ExecSpace,
                                   Kokkos::Rank<2, Kokkos::Iterate::Left, Kokkos::Iterate::Left>>;
Rect rect(int a, int b) { return Rect({0, 0}, {a, b}); }

struct GatherRows {
  Matrix C;
  const int *fm;
  int nf;
  double *out;
  KINT_FN void operator()(const int i, const int j) const { out[i + size_t(nf) * j] = C(fm[i], j); }
};
// Sq[(A nA + P) 6 + s] += sum over the segments of parent P != A of q
struct SameFnSum {
  const double *q;
  const int *so, *sp;
  int nseg, n, nA;
  double *Sq;
  KINT_FN void operator()(const int j) const {
    const int A = j / 6, s = j % 6;
    for (int k = 0; k < nseg; ++k) {
      const int P = sp[k];
      if (P == A)
        continue;
      double t = 0;
      for (int g = so[k]; g < so[k + 1]; ++g)
        t += q[g + size_t(n) * j];
      Sq[(size_t(A) * nA + P) * 6 + s] += t;
    }
  }
};
struct FockOut {
  Matrix F;
  const double *fw, *fl;
  const int *fm, *la;
  int nf, no, n3, n3l, j0; // j0: 0 for the weights' part, no n3 for the local
  KINT_FN void operator()(const int i, const int jj) const {
    const int j = jj + j0;
    if (j < no * n3) {
      F(fm[i], j) += fw[i + size_t(nf) * j];
      return;
    }
    const int jl = j - no * n3;
    const int o = jl % no, Xl = jl / no;
    const int Xg = 3 * la[Xl / 3] + Xl % 3;
    F(fm[i], o + size_t(no) * Xg) += fl[i + size_t(nf) * jl];
  }
};
// the chunk's local Hessian with its one-function terms (Sq: their sums
// per atom and parent, the points moving), into H
struct HessOut {
  Matrix H;
  const double *hb, *sq;
  const int *la;
  int n3l, nA;
  KINT_FN void operator()(const int X, const int Y) const {
    const int I = X / 3, a = X % 3, J = Y / 3, b = Y % 3;
    const int s = detail::xc::sym3(a, b);
    // Hb's symmetric part: the pair terms are formed only up to it
    double v = 0.5 * (hb[X + size_t(n3l) * Y] + hb[Y + size_t(n3l) * X]);
    if (I == J) {
      for (int P = 0; P < nA; ++P)
        v += sq[(size_t(I) * nA + P) * 6 + s] + sq[(size_t(P) * nA + I) * 6 + s];
    } else {
      v -= sq[(size_t(I) * nA + J) * 6 + s] + sq[(size_t(J) * nA + I) * 6 + s];
    }
    H(3 * la[I] + a, 3 * la[J] + b) += v;
  }
};
// Cr (n3 x n3l) and its transpose into H, a global row (or column) each
struct CrossOut {
  Matrix H;
  const double *cr;
  const int *la;
  int n3, n3l;
  bool transpose;
  KINT_FN void operator()(const int Xg) const {
    for (int Yl = 0; Yl < n3l; ++Yl) {
      const int Yg = 3 * la[Yl / 3] + Yl % 3;
      if (transpose)
        H(Yg, Xg) += cr[Xg + size_t(n3) * Yl];
      else
        H(Xg, Yg) += cr[Xg + size_t(n3) * Yl];
    }
  }
};

template <int K, bool POL, typename Impl>
void hessian_impl(const Impl &im, const Matrix &Co, int na, const std::vector<int> &shell_atom,
                  double thr, bool want_h, bool want_f, XCHessianTerms &out) {
  using linalg::Op;
  constexpr int NQ = K == 0 ? 10 : 20; // collocation to the third derivative
  constexpr int NY = K == 0 ? 1 : 4;   // Yo's components
  constexpr int NP = K == 0 ? 3 : 9;   // psi per atom
  using Sh = detail::xc::HessShape<K, POL>;
  constexpr int KD = Sh::KD, KC = Sh::KC, KR = Sh::KR, KL = Sh::KL, KP = Sh::KP, NS = Sh::NS,
                NG = Sh::NG;
  // The Hessian's kernel and weight products are native fp64: their factors
  // carry the functional's kernel, whose range at low densities emulation
  // does not keep; their outputs are small.
  const auto prec = device_fp64_weak ? linalg::Precision::FP64Emulated : linalg::Precision::FP64;
  auto gemm_p = [&](linalg::Precision pr, Op ta, Op tb, int m, int n, int k, double alpha,
                    const double *A, int lda, const double *B, int ldb, double beta, double *C,
                    int ldc) {
    if (m > 0 && n > 0 && k > 0)
      linalg::gemm(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, pr);
  };
  auto gemm = [&](auto... a) { gemm_p(prec, a...); };
  auto gemm64 = [&](auto... a) { gemm_p(linalg::Precision::FP64, a...); };
  const int nbf = im.ao.nbf(), no = int(Co.extent(1));
  const auto &gd = im.grid.device();
  const int natom = int(gd.atoms.extent(0)), n3 = 3 * natom;
  const Basis::Device bs = im.ao.device();
  const bool pure = im.ao.pure();
  const int nh = im.func.kernel_size(POL);
  const detail::xc::Terms terms = detail::xc::terms_of(im.func.terms());

  // the atom of each function; grid batches on the host
  std::vector<int> bf_atom(nbf);
  {
    const auto &sh = im.ao.shells();
    for (int s = 0; s < im.ao.nshells(); ++s)
      for (int f = 0; f < nbf_shell(sh[s].l, pure); ++f)
        bf_atom[im.ao.first_bf()[s] + f] = shell_atom[s];
  }
  auto bo = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, gd.batch_offset);
  auto bat = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, gd.batch_atom);
  auto fmap_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, im.fmap);
  DV becke_tab;
  if (natom > 1) {
    becke_tab = DV("kint::xc::hess_becke_pairs", 5 * size_t(natom) * natom);
    Kokkos::parallel_for("kint::xc::hess_becke_pairs", Range<>(0, natom * natom),
                         detail::BeckePairTable<double>{gd.atoms, becke_tab.data(), natom});
  }
  const IV src = upload(im.source, "kint::xc::hess_source");

  out.H = Matrix("kint::xc::hess_H", n3, n3);
  out.F = Matrix("kint::xc::hess_F", nbf, size_t(no) * n3);
  out.e = DV("kint::xc::hess_e", std::max(im.npoints, 1));

  int maxA = 0;
  for (const auto &c : im.chunks) {
    std::vector<char> seen(natom, 0);
    int na = 0;
    for (int i = 0; i < c.nf; ++i)
      if (!seen[bf_atom[fmap_h(c.f0 + i)]]++)
        ++na;
    for (int k = 0; k < c.ncb; ++k)
      if (!seen[bat(im.chunk_batch[c.cb0 + k])]++)
        ++na;
    maxA = std::max(maxA, na);
  }
  const int mf = im.max_nf, m3 = 3 * maxA;
  // blocks: whole batches, at most pb points (or one batch): 2048, fewer
  // where the per-point buffers would pass 1 GiB
  const size_t per_point = size_t(NQ) * mf + size_t(NY) * (no + mf) + size_t(no) * NP * maxA +
                           size_t(KR) * no * m3 + size_t(mf) * no + size_t(2 * KP) * no * m3 +
                           size_t(2 * KL + 3 * KD * NS) * m3 + size_t(NY) * mf * (NS - 1);
  const int pb = std::max(
      int(std::clamp<size_t>((size_t(1) << 30) / (sizeof(double) * per_point), 512, 2048)),
      im.grid.max_batch_size());
  auto dv = [](const char *name, size_t n) { return DV(name, std::max<size_t>(n, 1)); };
  const size_t P = size_t(pb);
  DV Xc = dv("xch_X", NQ * P * mf), Col = dv("xch_C", size_t(mf) * no),
     Yo = dv("xch_Yo", NY * P * no), Xt = dv("xch_Xt", NS * NY * P * mf);
  DV rho = dv("xch_rho", NS * P), sigma = dv("xch_sigma", NG * P), tau = dv("xch_tau", P),
     grad = dv("xch_grad", 3 * NS * P), exc = dv("xch_exc", P), vrho = dv("xch_vrho", NS * P),
     vsigma = dv("xch_vsigma", NG * P), vtau = dv("xch_vtau", P), v2 = dv("xch_v2", nh * P),
     c0 = dv("xch_c0", NS * KC * P), cu = dv("xch_cu", NS * KC * P), ws = dv("xch_ws", P);
  DV psi = dv("xch_psi", P * no * NP * maxA), D1 = dv("xch_D1", P * NS * KD * m3),
     D1p = dv("xch_D1p", P * NS * KD * m3);
  // the partition weights' derivatives, per chunk: dW[X np + g]
  DV dW = dv("xch_dW", size_t(im.max_np) * n3),
     bscr = dv("xch_becke_scratch", natom > 1 ? size_t(im.max_np) * 6 * natom : 0);
  DV cX = want_f ? dv("xch_cX", P * NS * KD * m3) : DV(), R = want_f ? dv("xch_R", P * KR * no * m3) : DV(),
     Brow = want_f ? dv("xch_B", P * no * KR) : DV(),
     Q = want_f ? dv("xch_Q", size_t(mf) * no * P) : DV(),
     Fl = want_f ? dv("xch_Fl", size_t(mf) * no * m3) : DV(),
     Fw = want_f ? dv("xch_Fw", size_t(mf) * no * n3) : DV();
  DV Lm = want_h ? dv("xch_L", P * KL * m3) : DV(), Rm = want_h ? dv("xch_Rm", P * KL * m3) : DV(),
     Fb = want_h ? dv("xch_Fb", P * m3) : DV(), AD = want_h ? dv("xch_AD", P * KP * no * m3) : DV(),
     DB = want_h ? dv("xch_DB", P * KP * no * m3) : DV(), qf = want_h ? dv("xch_q", P * 6 * maxA) : DV(),
     Sq = want_h ? dv("xch_Sq", size_t(maxA) * maxA * 6) : DV(),
     Hb = want_h ? dv("xch_Hb", size_t(m3) * m3) : DV(), Cr = want_h ? dv("xch_Cr", size_t(n3) * m3) : DV();
  const Matrix C = Co;
  const bool profile = detail::profiling();
  double tp[10] = {};
  Kokkos::Timer timer;
  auto lap = [&](int i) {
    if (profile) {
      Kokkos::fence();
      tp[i] += timer.seconds();
      timer.reset();
    }
  };

  for (const auto &c : im.chunks) {
    const int nf = c.nf;
    // local atoms: the functions', then the parents'
    std::vector<int> loc(natom, -1), latom, fatom(nf);
    for (int i = 0; i < nf; ++i) {
      const int A = bf_atom[fmap_h(c.f0 + i)];
      if (loc[A] < 0) {
        loc[A] = int(latom.size());
        latom.push_back(A);
      }
      fatom[i] = loc[A];
    }
    for (int k = 0; k < c.ncb; ++k) {
      const int A = bat(im.chunk_batch[c.cb0 + k]);
      if (loc[A] < 0) {
        loc[A] = int(latom.size());
        latom.push_back(A);
      }
    }
    const int nA = int(latom.size()), n3l = 3 * nA;
    std::vector<int> afn_off(nA + 1, 0), afn;
    {
      std::vector<std::vector<int>> per(nA);
      for (int i = 0; i < nf; ++i)
        per[fatom[i]].push_back(i);
      for (int A = 0; A < nA; ++A) {
        afn.insert(afn.end(), per[A].begin(), per[A].end());
        afn_off[A + 1] = int(afn.size());
      }
    }
    const IV d_afn_off = upload(afn_off, "kint::xc::hess_afn_off"),
             d_afn = upload(afn, "kint::xc::hess_afn"), d_fatom = upload(fatom, "kint::xc::hess_fatom");
    const int *fm = im.fmap.data() + c.f0;
    Kokkos::parallel_for("kint::xc::hess_gather", rect(nf, no), GatherRows{C, fm, nf, Col.data()});
    if (want_f) {
      Kokkos::deep_copy(Kokkos::subview(Fl, std::make_pair(size_t(0), size_t(nf) * no * n3l)), 0.0);
      Kokkos::deep_copy(Kokkos::subview(Fw, std::make_pair(size_t(0), size_t(nf) * no * n3)), 0.0);
    }
    if (want_h) {
      Kokkos::deep_copy(Kokkos::subview(Hb, std::make_pair(size_t(0), size_t(n3l) * n3l)), 0.0);
      Kokkos::deep_copy(Kokkos::subview(Cr, std::make_pair(size_t(0), size_t(n3) * n3l)), 0.0);
      Kokkos::deep_copy(Kokkos::subview(Sq, std::make_pair(size_t(0), size_t(nA) * nA * 6)), 0.0);
    }

    // the weights' derivatives at the chunk's points, a thread each
    if (natom > 1) {
      std::vector<int> patom(c.np);
      for (int k = 0, q = 0; k < c.ncb; ++k) {
        const int b = im.chunk_batch[c.cb0 + k];
        for (int i = bo(b); i < bo(b + 1); ++i)
          patom[q++] = bat(b);
      }
      const IV d_patom = upload(patom, "kint::xc::hess_patom");
      detail::BeckeGradKernel<double> bk{gd.atoms, gd.points, gd.batch_offset, gd.batch_atom,
                                         {},       {},        becke_tab.data(), natom, 0};
      Kokkos::parallel_for("kint::xc::hess_becke", Range<>(0, c.np),
                           detail::BeckeDerivPointKernel{bk, im.pts.data() + 4 * size_t(c.g0),
                                                         d_patom.data(), c.np, dW.data(),
                                                         bscr.data()});
    }
    const int ldw = c.np; // dW's leading dimension
    lap(3);

    // the chunk's batches in point order, grouped into blocks
    int p = 0;
    for (int k0 = 0; k0 < c.ncb;) {
      int k1 = k0, n = 0;
      while (k1 < c.ncb) {
        const int b = im.chunk_batch[c.cb0 + k1], nb = bo(b + 1) - bo(b);
        if (n > 0 && n + nb > pb)
          break;
        n += nb;
        ++k1;
      }
      const int p0 = p;
      p += n;
      std::vector<int> pl(n), seg_off{0}, seg_pl;
      for (int k = k0, q = 0; k < k1; ++k) {
        const int b = im.chunk_batch[c.cb0 + k], nb = bo(b + 1) - bo(b), A = loc[bat(b)];
        for (int i = 0; i < nb; ++i)
          pl[q + i] = A;
        if (seg_pl.empty() || seg_pl.back() != A) {
          if (!seg_pl.empty())
            seg_off.push_back(q);
          seg_pl.push_back(A);
        }
        q += nb;
      }
      seg_off.push_back(n);
      k0 = k1;
      if (n == 0)
        continue;
      lap(0);
      const IV d_pl = upload(pl, "kint::xc::hess_pl");
      const double *cp = im.pts.data() + 4 * size_t(c.g0 + p0);
      // the third derivatives only for the Hessian's one-function terms
      const int nq = want_h ? NQ : K == 0 ? 4 : 10;
      const int ldx = nq * n, ldy = NY * n;

      // collocation, Yo = X C_o, the ground state
      auto collocate = [&](auto d) {
        Kokkos::parallel_for("kint::xc::hess_collocation", rect(n, c.nsh),
                             detail::xc::Collocation<decltype(d)::value, double>{
                                 bs, pure, cp, im.shell.data() + c.sh0, im.first.data() + c.sh0,
                                 ldx, size_t(n), Xc.data()});
      };
      if (want_h)
        collocate(std::integral_constant<int, K == 0 ? 2 : 3>{});
      else
        collocate(std::integral_constant<int, K == 0 ? 1 : 2>{});
      lap(0);
      gemm(Op::N, Op::N, ldy, no, nf, 1.0, Xc.data(), ldx, Col.data(), nf, 0.0, Yo.data(), ldy);
      // ldy rows of an ldx-row matrix: Yo's components are X's first NY
      Kokkos::parallel_for("kint::xc::hess_ground", Range<>(0, n),
                           detail::xc::HessGround<K, POL>{Yo.data(), ldy, n, no, na, rho.data(),
                                                          sigma.data(), grad.data(), tau.data()});
      detail::xc::evaluate_terms(terms, POL, im.func.family(), n, rho.data(), sigma.data(),
                                 tau.data(), exc.data(), vrho.data(), vsigma.data(), vtau.data());
      im.func.kernel(n, POL, rho.data(), sigma.data(), tau.data(), v2.data());
      Kokkos::parallel_for(
          "kint::xc::hess_coef", Range<>(0, n),
          detail::xc::HessCoef<K, POL>{cp, rho.data(), grad.data(), exc.data(), vrho.data(),
                                  vsigma.data(), vtau.data(), src.data() + c.g0 + p0, n, thr, c0.data(),
                                  cu.data(), ws.data(), want_h ? out.e.data() : nullptr});
      lap(1);
      Kokkos::parallel_for("kint::xc::hess_psi", rect(n, no * NP * nA),
                           detail::xc::HessAtomPsi{Xc.data(), Col.data(), d_afn_off.data(),
                                                   d_afn.data(), ldx, n, nf, no, NP, psi.data()});
      Kokkos::parallel_for("kint::xc::hess_first", rect(n, n3l),
                           detail::xc::HessFirst<K, POL>{psi.data(), Yo.data(), ldy, n, no, na, NP,
                                                         D1.data()});
      lap(2);
      const double *dWb = dW.data() + p0; // the block's rows of dW
      lap(3);
      if (want_f) {
        Kokkos::parallel_for("kint::xc::hess_respcoef", rect(n, n3l),
                             detail::xc::HessRespCoef<K, POL>{D1.data(), ws.data(), grad.data(),
                                                         vsigma.data(), v2.data(), n, cX.data()});
        Kokkos::parallel_for("kint::xc::hess_fock_r", rect(n, no * n3l),
                             detail::xc::HessFockR<K, POL>{cX.data(), c0.data(), psi.data(),
                                                           Yo.data(), ldy, n, no, na, NP, R.data()});
        Kokkos::parallel_for("kint::xc::hess_project_r", rect(n, KR * no),
                             detail::xc::HessLocalProject{R.data(), d_pl.data(), n, KR * no, nA});
        // [phi; grad phi]^T R
        gemm(Op::T, Op::N, nf, no * n3l, KR * n, 1.0, Xc.data(), ldx, R.data(), KR * n, 1.0,
             Fl.data(), nf);
        lap(4);
        // the rows of each function's atom, per parent segment
        Kokkos::parallel_for("kint::xc::hess_rows_rhs", rect(n, no),
                             detail::xc::HessRowsRHS<K, POL>{c0.data(), Yo.data(), ldy, n, no, na,
                                                             Brow.data()});
        {
          const IV d_so = upload(seg_off, "kint::xc::hess_seg_off"),
                   d_sp = upload(seg_pl, "kint::xc::hess_seg_pl");
          Kokkos::parallel_for("kint::xc::hess_rows", rect(no, nf),
                               detail::xc::HessRows<K>{Xc.data(), Brow.data(), d_fatom.data(),
                                                       d_so.data(), d_sp.data(), ldx, n, nf, no,
                                                       int(seg_pl.size()), Fl.data()});
        }
        lap(5);
        // the weights: sum_g dW_X(g) Q_g
        if (natom > 1) {
          Kokkos::parallel_for("kint::xc::hess_weight_q", rect(n, nf),
                               detail::xc::HessWeightQ<K, POL>{Xc.data(), cu.data(), Yo.data(),
                                                               ws.data(), ldx, ldy, n, nf, no, na,
                                                               Q.data()});
          gemm(Op::T, Op::N, nf * no, n3, n, 1.0, Q.data(), n, dWb, ldw, 1.0, Fw.data(), nf * no);
        }
      }

      lap(6);
      if (want_h) {
        const size_t nd1 = size_t(n) * KD * NS * n3l;
        Kokkos::deep_copy(Kokkos::subview(D1p, std::make_pair(size_t(0), nd1)),
                          Kokkos::subview(D1, std::make_pair(size_t(0), nd1)));
        Kokkos::parallel_for("kint::xc::hess_project_d1", rect(n, KD * NS),
                             detail::xc::HessLocalProject{D1p.data(), d_pl.data(), n, KD * NS, nA});
        Kokkos::parallel_for("kint::xc::hess_kernel_lr", rect(n, n3l),
                             detail::xc::HessKernelLR<K, POL>{D1p.data(), ws.data(), grad.data(),
                                                         vrho.data(), vsigma.data(), vtau.data(),
                                                         v2.data(), n, Lm.data(), Rm.data(),
                                                         Fb.data()});
        gemm64(Op::T, Op::N, n3l, n3l, KL * n, 1.0, Lm.data(), KL * n, Rm.data(), KL * n, 1.0,
             Hb.data(), n3l);
        Kokkos::parallel_for("kint::xc::hess_pairs", rect(n, no * n3l),
                             detail::xc::HessPairs<K, POL>{psi.data(), ws.data(), grad.data(),
                                                           vrho.data(), vsigma.data(), vtau.data(),
                                                           n, no, na, NP, AD.data(), DB.data()});
        const int nk = KP * no;
        Kokkos::parallel_for("kint::xc::hess_project_ad", rect(n, nk),
                             detail::xc::HessLocalProject{AD.data(), d_pl.data(), n, nk, nA});
        Kokkos::parallel_for("kint::xc::hess_project_db", rect(n, nk),
                             detail::xc::HessLocalProject{DB.data(), d_pl.data(), n, nk, nA});
        gemm(Op::T, Op::N, n3l, n3l, n * nk, 2.0 * Sh::occ, AD.data(), n * nk, DB.data(), n * nk,
             1.0, Hb.data(), n3l);
        lap(7);
        // both derivatives on one function: Xt^s = [phi; grad phi] P^s
        for (int sp = 0; sp < NS; ++sp) {
          const int o0 = sp == 0 ? 0 : na, os = POL ? (sp == 0 ? na : no - na) : no;
          gemm(Op::N, Op::T, ldy, nf, os, Sh::occ, Yo.data() + size_t(ldy) * o0, ldy,
               Col.data() + size_t(nf) * o0, nf, 0.0, Xt.data() + size_t(ldy) * nf * sp, ldy);
        }
        Kokkos::parallel_for("kint::xc::hess_samefn", rect(n, 6 * nA),
                             detail::xc::HessSameFn<K, POL>{Xc.data(), Xt.data(), ws.data(),
                                                       grad.data(), vrho.data(), vsigma.data(),
                                                       vtau.data(), d_afn_off.data(),
                                                       d_afn.data(), ldx, ldy, n, nf, qf.data()});
        {
          const IV d_so = upload(seg_off, "kint::xc::hess_seg_off"),
                   d_sp = upload(seg_pl, "kint::xc::hess_seg_pl");
          Kokkos::parallel_for("kint::xc::hess_samefn_sum", Range<>(0, 6 * nA),
                               SameFnSum{qf.data(), d_so.data(), d_sp.data(), int(seg_pl.size()), n,
                                         nA, Sq.data()});
        }
        // the weights' cross terms dW^T Fb
        if (natom > 1)
          gemm64(Op::T, Op::N, n3, n3l, n, 1.0, dWb, ldw, Fb.data(), n, 1.0, Cr.data(), n3);
      }
      lap(8);
    }

    // the chunk's sums into the outputs
    const IV d_latom = upload(latom, "kint::xc::hess_latom");
    const int *la = d_latom.data();
    if (want_f) {
      // the weights' part (every coordinate), then the local coordinates'
      Kokkos::parallel_for("kint::xc::hess_f_out", rect(nf, no * n3),
                           FockOut{out.F, Fw.data(), Fl.data(), fm, la, nf, no, n3, n3l, 0});
      Kokkos::parallel_for("kint::xc::hess_fl_out", rect(nf, no * n3l),
                           FockOut{out.F, Fw.data(), Fl.data(), fm, la, nf, no, n3, n3l, no * n3});
    }
    if (want_h) {
      Kokkos::parallel_for("kint::xc::hess_h_out", rect(n3l, n3l),
                           HessOut{out.H, Hb.data(), Sq.data(), la, n3l, nA});
      // Cr then its transpose: one kernel each, so no entry has two writers
      Kokkos::parallel_for("kint::xc::hess_cross_out", Range<>(0, n3),
                           CrossOut{out.H, Cr.data(), la, n3, n3l, false});
      Kokkos::parallel_for("kint::xc::hess_cross_out_t", Range<>(0, n3),
                           CrossOut{out.H, Cr.data(), la, n3, n3l, true});
    }
  }
  ExecSpace().fence();
  // the partition weights' second derivatives, e in the caller's order
  if (want_h) {
    const auto &si = im.grid.source_index();
    const IV gsrc = si.empty() ? IV() : upload(si, "kint::xc::hess_grid_source");
    detail::add_becke_weight_hessian(im.grid, out.e.data(), si.empty() ? nullptr : gsrc.data(),
                                     out.H);
  }
  lap(9);
  if (profile)
    std::printf("XC Hessian terms: %d points, %d chunks, blocks of %d; ", im.npoints,
                int(im.chunks.size()), pb);
  if (profile)
    std::printf("XC Hessian terms: setup %.1f, density %.1f, first derivatives %.1f, weights "
                "%.1f, Fock response %.1f, Fock rows %.1f, Fock weights %.1f, Hessian kernel and "
                "pairs %.1f, one function %.1f, weights' second derivatives and out %.1f ms\n",
                1e3 * tp[0], 1e3 * tp[1], 1e3 * tp[2], 1e3 * tp[3], 1e3 * tp[4], 1e3 * tp[5],
                1e3 * tp[6], 1e3 * tp[7], 1e3 * tp[8], 1e3 * tp[9]);
}

} // namespace

XCHessianTerms XCPlan::hessian_terms(const Matrix &Co, const std::vector<int> &shell_atom,
                                     double density_threshold, bool hessian, bool fock,
                                     int n_alpha) const {
  const auto &im = *m_impl;
  if (im.nl)
    throw std::invalid_argument("kint::XCPlan::hessian_terms: VV10 is not supported");
  if (int(shell_atom.size()) != im.ao.nshells())
    throw std::invalid_argument("kint::XCPlan::hessian_terms: one atom per shell");
  if (int(Co.extent(0)) != im.ao.nbf())
    throw std::invalid_argument("kint::XCPlan::hessian_terms: C_o is not nbf rows");
  const bool pol = n_alpha >= 0;
  if (pol && (im.mgga || n_alpha > int(Co.extent(1))))
    throw std::invalid_argument(
        im.mgga ? "kint::XCPlan::hessian_terms: unrestricted meta-GGAs are not supported"
                : "kint::XCPlan::hessian_terms: n_alpha exceeds C_o's columns");
  XCHessianTerms out;
  const auto &C = Co;
  const double thr = density_threshold;
  if (im.mgga)
    hessian_impl<2, false>(im, C, 0, shell_atom, thr, hessian, fock, out);
  else if (im.gga && pol)
    hessian_impl<1, true>(im, C, n_alpha, shell_atom, thr, hessian, fock, out);
  else if (im.gga)
    hessian_impl<1, false>(im, C, 0, shell_atom, thr, hessian, fock, out);
  else if (pol)
    hessian_impl<0, true>(im, C, n_alpha, shell_atom, thr, hessian, fock, out);
  else
    hessian_impl<0, false>(im, C, 0, shell_atom, thr, hessian, fock, out);
  return out;
}

} // namespace kint

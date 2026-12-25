#pragma once
// Shared implementation of XCPlan::hessian_terms, explicitly instantiated per
// functional family across xc_hessian.cpp (LDA), xc_hessian_gga.cpp (GGA) and
// xc_hessian_mgga.cpp (meta-GGA) so they compile in parallel.
#include "cosx/kernels_cosx_hess.h"
#include "grid/becke_hessian.h"
#include "xc/kernels_xc.h"
#include "xc/kernels_xc_hess.h"
#include "xc/xc_impl.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <kint/linalg.h>
#include <stdexcept>
#if !KINT_DEVICE && defined(_OPENMP)
#include <omp.h>
#endif

namespace kint::detail::xc_hess {

using DV = Kokkos::View<double *, MemSpace>;
using IV = Kokkos::View<int *, MemSpace>;

template <typename T>
inline Kokkos::View<T *, MemSpace> upload(const std::vector<T> &h, const char *name) {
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
inline Rect rect(int a, int b) { return Rect({0, 0}, {a, b}); }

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

// Shared non-templated helpers compiled once in xc_hessian.cpp so
// Collocation<1/2/3> and Becke derivative kernels are not instantiated 5x.
void launch_hess_collocation(int deriv, const Basis::Device &bs, bool pure, const double *cp,
                             const int *sh, const int *first, int n, int nsh, int ldx, double *X);
void launch_hess_becke_pairs(const MolecularGrid::Device &gd, double *becke_tab, int natom);
void launch_hess_becke_deriv(const MolecularGrid::Device &gd, const double *becke_tab, int natom,
                             const double *pts, const int *patom, int np, double *dW, double *bscr);

} // namespace kint::detail::xc_hess

namespace kint {

template <int K, bool POL>
void XCPlan::Impl::hessian_impl(const Matrix &Co, int na, const std::vector<int> &shell_atom,
                                double thr, bool want_h, bool want_f, XCHessianTerms &out) const {
  using namespace detail::xc_hess;
  const auto &im = *this;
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
    launch_hess_becke_pairs(gd, becke_tab.data(), natom);
  }
  const IV src = upload(im.source, "kint::xc::hess_source");

  out.H = Matrix("kint::xc::hess_H", n3, n3);
  out.F = Matrix("kint::xc::hess_F", nbf, size_t(no) * n3);
  out.e = DV("kint::xc::hess_e", std::max(im.npoints, 1));

  int maxA = 0;
  for (const auto &c : im.chunks) {
    std::vector<char> seen(natom, 0);
    int nloc = 0;
    for (int i = 0; i < c.nf; ++i)
      if (!seen[bf_atom[fmap_h(c.f0 + i)]]++)
        ++nloc;
    for (int k = 0; k < c.ncb; ++k)
      if (!seen[bat(im.chunk_batch[c.cb0 + k])]++)
        ++nloc;
    maxA = std::max(maxA, nloc);
  }
  const int mf = im.max_nf, m3 = 3 * maxA;
  // blocks: whole batches, at most pb points (or one batch): 2048, fewer
  // where the per-point buffers would pass 1 GiB (or im.max_np on host)
  const size_t per_point = size_t(NQ) * mf + size_t(NY) * (no + mf) + size_t(no) * NP * maxA +
                           size_t(KR) * no * m3 + size_t(mf) * no + size_t(2 * KP) * no * m3 +
                           size_t(2 * KL + 3 * KD * NS) * m3 + size_t(NY) * mf * (NS - 1);
  int pb = std::max(
      int(std::clamp<size_t>((size_t(1) << 30) / (sizeof(double) * per_point), 512, 2048)),
      im.grid.max_batch_size());
  if (im.max_np > 0 && pb > im.max_np)
    pb = im.max_np;
  auto dv = [](const char *name, size_t n) { return DV(name, std::max<size_t>(n, 1)); };
  const size_t P = size_t(pb);
  struct ScratchBufs {
    DV Xc, Col, Yo, Xt, rho, sigma, tau, grad, exc, vrho, vsigma, vtau, v2, c0, cu, ws, psi, D1,
        D1p, dW, bscr, cX, R, Brow, Q, Fl, Fw, Lm, Rm, Fb, AD, DB, qf, Sq, Hb, Cr;
  };
  auto make_bufs = [&]() {
    ScratchBufs b;
    b.Xc = dv("xch_X", NQ * P * mf);
    b.Col = dv("xch_C", size_t(mf) * no);
    b.Yo = dv("xch_Yo", NY * P * no);
    b.Xt = dv("xch_Xt", NS * NY * P * mf);
    b.rho = dv("xch_rho", NS * P);
    b.sigma = dv("xch_sigma", NG * P);
    b.tau = dv("xch_tau", NS * P);
    b.grad = dv("xch_grad", 3 * NS * P);
    b.exc = dv("xch_exc", P);
    b.vrho = dv("xch_vrho", NS * P);
    b.vsigma = dv("xch_vsigma", NG * P);
    b.vtau = dv("xch_vtau", NS * P);
    b.v2 = dv("xch_v2", nh * P);
    b.c0 = dv("xch_c0", NS * KC * P);
    b.cu = dv("xch_cu", NS * KC * P);
    b.ws = dv("xch_ws", P);
    b.psi = dv("xch_psi", P * no * NP * maxA);
    b.D1 = dv("xch_D1", P * NS * KD * m3);
    b.D1p = dv("xch_D1p", P * NS * KD * m3);
    b.dW = dv("xch_dW", size_t(im.max_np) * n3);
    b.bscr = dv("xch_becke_scratch", natom > 1 ? size_t(im.max_np) * 6 * natom : 0);
    if (want_f) {
      b.cX = dv("xch_cX", P * NS * KD * m3);
      b.R = dv("xch_R", P * KR * no * m3);
      b.Brow = dv("xch_B", P * no * KR);
      b.Q = dv("xch_Q", size_t(mf) * no * P);
      b.Fl = dv("xch_Fl", size_t(mf) * no * m3);
      b.Fw = dv("xch_Fw", size_t(mf) * no * n3);
    }
    if (want_h) {
      b.Lm = dv("xch_L", P * KL * m3);
      b.Rm = dv("xch_Rm", P * KL * m3);
      b.Fb = dv("xch_Fb", P * m3);
      b.AD = dv("xch_AD", P * KP * no * m3);
      b.DB = dv("xch_DB", P * KP * no * m3);
      b.qf = dv("xch_q", P * 6 * maxA);
      b.Sq = dv("xch_Sq", size_t(maxA) * maxA * 6);
      b.Hb = dv("xch_Hb", size_t(m3) * m3);
      b.Cr = dv("xch_Cr", size_t(n3) * m3);
    }
    return b;
  };
  const Matrix C = Co;
  const bool profile = detail::profiling();
  double tp[10] = {};
  Kokkos::Timer timer;
  auto lap = [&](int i, bool do_prof = true) {
    if (profile && do_prof) {
      Kokkos::fence();
      tp[i] += timer.seconds();
      timer.reset();
    }
  };

  auto process_chunk = [&](int ci, ScratchBufs &sb, Matrix &H_dst, Matrix &F_dst, bool serial) {
    const auto &c = im.chunks[ci];
    const int nf = c.nf;
    auto run_r = [&](const char *name, int count, auto fn) {
      if (serial) {
        for (int i = 0; i < count; ++i)
          fn(i);
      } else {
        Kokkos::parallel_for(name, Range<>(0, count), fn);
      }
    };
    auto run_2 = [&](const char *name, int a, int b, auto fn) {
      if (serial) {
        for (int j = 0; j < b; ++j)
          for (int i = 0; i < a; ++i)
            fn(i, j);
      } else {
        Kokkos::parallel_for(name, rect(a, b), fn);
      }
    };
    auto zero_buf = [&](DV &v, size_t cnt) {
      if (serial)
        std::memset(v.data(), 0, cnt * sizeof(double));
      else
        Kokkos::deep_copy(Kokkos::subview(v, std::make_pair(size_t(0), cnt)), 0.0);
    };
    auto copy_buf = [&](DV &dst, const DV &src_v, size_t cnt) {
      if (serial)
        std::memcpy(dst.data(), src_v.data(), cnt * sizeof(double));
      else
        Kokkos::deep_copy(Kokkos::subview(dst, std::make_pair(size_t(0), cnt)),
                          Kokkos::subview(src_v, std::make_pair(size_t(0), cnt)));
    };
    auto dev_ptr = [&](const std::vector<int> &v, IV &holder, const char *name) -> const int * {
      if constexpr (!device_build) {
        (void)holder;
        (void)name;
        return v.data();
      } else {
        holder = upload(v, name);
        return holder.data();
      }
    };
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
    IV h_afn_off, h_afn, h_fatom;
    const int *p_afn_off = dev_ptr(afn_off, h_afn_off, "kint::xc::hess_afn_off");
    const int *p_afn = dev_ptr(afn, h_afn, "kint::xc::hess_afn");
    const int *p_fatom = dev_ptr(fatom, h_fatom, "kint::xc::hess_fatom");
    const int *fm = im.fmap.data() + c.f0;
    run_2("kint::xc::hess_gather", nf, no, GatherRows{C, fm, nf, sb.Col.data()});
    if (want_f) {
      zero_buf(sb.Fl, size_t(nf) * no * n3l);
      zero_buf(sb.Fw, size_t(nf) * no * n3);
    }
    if (want_h) {
      zero_buf(sb.Hb, size_t(n3l) * n3l);
      zero_buf(sb.Cr, size_t(n3) * n3l);
      zero_buf(sb.Sq, size_t(nA) * nA * 6);
    }

    // the weights' derivatives at the chunk's points, a thread each
    if (natom > 1) {
      std::vector<int> patom(c.np);
      for (int k = 0, q = 0; k < c.ncb; ++k) {
        const int b = im.chunk_batch[c.cb0 + k];
        for (int i = bo(b); i < bo(b + 1); ++i)
          patom[q++] = bat(b);
      }
      IV h_patom;
      const int *p_patom = dev_ptr(patom, h_patom, "kint::xc::hess_patom");
      launch_hess_becke_deriv(gd, becke_tab.data(), natom, im.pts.data() + 4 * size_t(c.g0),
                              p_patom, c.np, sb.dW.data(), sb.bscr.data());
    }
    const int ldw = c.np; // dW's leading dimension
    lap(3, !serial);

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
      lap(0, !serial);
      IV h_pl, h_so, h_sp;
      const int *p_pl = dev_ptr(pl, h_pl, "kint::xc::hess_pl");
      const int *p_so = dev_ptr(seg_off, h_so, "kint::xc::hess_seg_off");
      const int *p_sp = dev_ptr(seg_pl, h_sp, "kint::xc::hess_seg_pl");
      const double *cp = im.pts.data() + 4 * size_t(c.g0 + p0);
      // the third derivatives only for the Hessian's one-function terms
      const int nq = want_h ? NQ : K == 0 ? 4 : 10;
      const int ldx = nq * n, ldy = NY * n;

      // collocation, Yo = X C_o, the ground state
      const int cderiv = want_h ? (K == 0 ? 2 : 3) : (K == 0 ? 1 : 2);
      launch_hess_collocation(cderiv, bs, pure, cp, im.shell.data() + c.sh0,
                              im.first.data() + c.sh0, n, c.nsh, ldx, sb.Xc.data());
      lap(0, !serial);
      gemm(Op::N, Op::N, ldy, no, nf, 1.0, sb.Xc.data(), ldx, sb.Col.data(), nf, 0.0, sb.Yo.data(),
           ldy);
      // ldy rows of an ldx-row matrix: Yo's components are X's first NY
      run_r("kint::xc::hess_ground", n,
            detail::xc::HessGround<K, POL>{sb.Yo.data(), ldy, n, no, na, sb.rho.data(),
                                           sb.sigma.data(), sb.grad.data(), sb.tau.data()});
      detail::xc::evaluate_terms(terms, POL, im.func.family(), n, sb.rho.data(), sb.sigma.data(),
                                 sb.tau.data(), sb.exc.data(), sb.vrho.data(), sb.vsigma.data(),
                                 sb.vtau.data());
      im.func.kernel(n, POL, sb.rho.data(), sb.sigma.data(), sb.tau.data(), sb.v2.data());
      run_r("kint::xc::hess_coef", n,
            detail::xc::HessCoef<K, POL>{cp, sb.rho.data(), sb.grad.data(), sb.exc.data(),
                                         sb.vrho.data(), sb.vsigma.data(), sb.vtau.data(),
                                         src.data() + c.g0 + p0, n, thr, sb.c0.data(), sb.cu.data(),
                                         sb.ws.data(), want_h ? out.e.data() : nullptr});
      lap(1, !serial);
      run_2("kint::xc::hess_psi", n, no * NP * nA,
            detail::xc::HessAtomPsi{sb.Xc.data(), sb.Col.data(), p_afn_off, p_afn, ldx, n, nf, no,
                                    NP, sb.psi.data()});
      run_2("kint::xc::hess_first", n, n3l,
            detail::xc::HessFirst<K, POL>{sb.psi.data(), sb.Yo.data(), ldy, n, no, na, NP,
                                          sb.D1.data()});
      lap(2, !serial);
      const double *dWb = sb.dW.data() + p0; // the block's rows of dW
      lap(3, !serial);
      if (want_f) {
        run_2("kint::xc::hess_respcoef", n, n3l,
              detail::xc::HessRespCoef<K, POL>{sb.D1.data(), sb.ws.data(), sb.grad.data(),
                                               sb.vsigma.data(), sb.v2.data(), n, sb.cX.data()});
        run_2("kint::xc::hess_fock_r", n, no * n3l,
              detail::xc::HessFockR<K, POL>{sb.cX.data(), sb.c0.data(), sb.psi.data(),
                                            sb.Yo.data(), ldy, n, no, na, NP, sb.R.data()});
        run_2("kint::xc::hess_project_r", n, KR * no,
              detail::xc::HessLocalProject{sb.R.data(), p_pl, n, KR * no, nA});
        // [phi; grad phi]^T R
        gemm(Op::T, Op::N, nf, no * n3l, KR * n, 1.0, sb.Xc.data(), ldx, sb.R.data(), KR * n, 1.0,
             sb.Fl.data(), nf);
        lap(4, !serial);
        // the rows of each function's atom, per parent segment
        run_2("kint::xc::hess_rows_rhs", n, no,
              detail::xc::HessRowsRHS<K, POL>{sb.c0.data(), sb.Yo.data(), ldy, n, no, na,
                                              sb.Brow.data()});
        run_2("kint::xc::hess_rows", no, nf,
              detail::xc::HessRows<K>{sb.Xc.data(), sb.Brow.data(), p_fatom, p_so, p_sp, ldx, n, nf,
                                      no, int(seg_pl.size()), sb.Fl.data()});
        lap(5, !serial);
        // the weights: sum_g dW_X(g) Q_g
        if (natom > 1) {
          run_2("kint::xc::hess_weight_q", n, nf,
                detail::xc::HessWeightQ<K, POL>{sb.Xc.data(), sb.cu.data(), sb.Yo.data(),
                                                sb.ws.data(), ldx, ldy, n, nf, no, na,
                                                sb.Q.data()});
          gemm(Op::T, Op::N, nf * no, n3, n, 1.0, sb.Q.data(), n, dWb, ldw, 1.0, sb.Fw.data(),
               nf * no);
        }
      }

      lap(6, !serial);
      if (want_h) {
        const size_t nd1 = size_t(n) * KD * NS * n3l;
        copy_buf(sb.D1p, sb.D1, nd1);
        run_2("kint::xc::hess_project_d1", n, KD * NS,
              detail::xc::HessLocalProject{sb.D1p.data(), p_pl, n, KD * NS, nA});
        run_2("kint::xc::hess_kernel_lr", n, n3l,
              detail::xc::HessKernelLR<K, POL>{sb.D1p.data(), sb.ws.data(), sb.grad.data(),
                                               sb.vrho.data(), sb.vsigma.data(), sb.vtau.data(),
                                               sb.v2.data(), n, sb.Lm.data(), sb.Rm.data(),
                                               sb.Fb.data()});
        gemm64(Op::T, Op::N, n3l, n3l, KL * n, 1.0, sb.Lm.data(), KL * n, sb.Rm.data(), KL * n, 1.0,
               sb.Hb.data(), n3l);
        run_2("kint::xc::hess_pairs", n, no * n3l,
              detail::xc::HessPairs<K, POL>{sb.psi.data(), sb.ws.data(), sb.grad.data(),
                                            sb.vrho.data(), sb.vsigma.data(), sb.vtau.data(), n, no,
                                            na, NP, sb.AD.data(), sb.DB.data()});
        const int nk = KP * no;
        run_2("kint::xc::hess_project_ad", n, nk,
              detail::xc::HessLocalProject{sb.AD.data(), p_pl, n, nk, nA});
        run_2("kint::xc::hess_project_db", n, nk,
              detail::xc::HessLocalProject{sb.DB.data(), p_pl, n, nk, nA});
        gemm(Op::T, Op::N, n3l, n3l, n * nk, 2.0 * Sh::occ, sb.AD.data(), n * nk, sb.DB.data(),
             n * nk, 1.0, sb.Hb.data(), n3l);
        lap(7, !serial);
        // both derivatives on one function: Xt^s = [phi; grad phi] P^s
        for (int sp = 0; sp < NS; ++sp) {
          const int o0 = sp == 0 ? 0 : na, os = POL ? (sp == 0 ? na : no - na) : no;
          gemm(Op::N, Op::T, ldy, nf, os, Sh::occ, sb.Yo.data() + size_t(ldy) * o0, ldy,
               sb.Col.data() + size_t(nf) * o0, nf, 0.0, sb.Xt.data() + size_t(ldy) * nf * sp, ldy);
        }
        run_2("kint::xc::hess_samefn", n, 6 * nA,
              detail::xc::HessSameFn<K, POL>{sb.Xc.data(), sb.Xt.data(), sb.ws.data(),
                                             sb.grad.data(), sb.vrho.data(), sb.vsigma.data(),
                                             sb.vtau.data(), p_afn_off, p_afn, ldx, ldy, n, nf,
                                             sb.qf.data()});
        run_r("kint::xc::hess_samefn_sum", 6 * nA,
              SameFnSum{sb.qf.data(), p_so, p_sp, int(seg_pl.size()), n, nA, sb.Sq.data()});
        // the weights' cross terms dW^T Fb
        if (natom > 1)
          gemm64(Op::T, Op::N, n3, n3l, n, 1.0, dWb, ldw, sb.Fb.data(), n, 1.0, sb.Cr.data(), n3);
      }
      lap(8, !serial);
    }

    // the chunk's sums into the outputs
    IV h_latom;
    const int *la = dev_ptr(latom, h_latom, "kint::xc::hess_latom");
    if (want_f) {
      run_2("kint::xc::hess_f_out", nf, no * n3,
            FockOut{F_dst, sb.Fw.data(), sb.Fl.data(), fm, la, nf, no, n3, n3l, 0});
      run_2("kint::xc::hess_fl_out", nf, no * n3l,
            FockOut{F_dst, sb.Fw.data(), sb.Fl.data(), fm, la, nf, no, n3, n3l, no * n3});
    }
    if (want_h) {
      run_2("kint::xc::hess_h_out", n3l, n3l,
            HessOut{H_dst, sb.Hb.data(), sb.Sq.data(), la, n3l, nA});
      run_r("kint::xc::hess_cross_out", n3, CrossOut{H_dst, sb.Cr.data(), la, n3, n3l, false});
      run_r("kint::xc::hess_cross_out_t", n3, CrossOut{H_dst, sb.Cr.data(), la, n3, n3l, true});
    }
  };

#if !KINT_DEVICE && defined(_OPENMP)
  bool did_hess_par = false;
  const int max_nt = std::max(1, Kokkos::DefaultHostExecutionSpace().concurrency());
  if (int(im.chunks.size()) >= 4 && max_nt > 1) {
    const size_t thr_elems =
        per_point * P + size_t(im.max_np) * (n3 + (natom > 1 ? 6 * natom : 0)) +
        (want_f ? size_t(mf) * no * (m3 + n3) + size_t(nbf) * no * n3 : size_t(0)) +
        (want_h ? size_t(m3) * m3 + size_t(n3) * m3 + size_t(maxA) * maxA * 6 + size_t(n3) * n3
                : size_t(0));
    const size_t thr_bytes = std::max<size_t>(1, thr_elems * sizeof(double));
    const int mem_cap = int((size_t(2) << 30) / thr_bytes);
    linalg::SingleThreadBlas st_blas;
    if (st_blas.active && mem_cap >= 2) {
      did_hess_par = true;
      const int nt = std::min({max_nt, int(im.chunks.size()), mem_cap});
      std::vector<ScratchBufs> bufs;
      std::vector<Matrix> Hts, Fts;
      bufs.reserve(nt);
      Hts.reserve(nt);
      Fts.reserve(nt);
      for (int t = 0; t < nt; ++t) {
        bufs.push_back(make_bufs());
        Hts.emplace_back("kint::xc::hess_Ht", want_h ? n3 : 0, want_h ? n3 : 0);
        Fts.emplace_back("kint::xc::hess_Ft", want_f ? nbf : 0, want_f ? size_t(no) * n3 : 0);
      }
      const int nchunks = int(im.chunks.size());
#pragma omp parallel num_threads(nt)
      {
        const int tid = omp_get_thread_num();
#pragma omp for schedule(dynamic, 2)
        for (int ci = 0; ci < nchunks; ++ci)
          process_chunk(ci, bufs[tid], Hts[tid], Fts[tid], true);
      }
      if (want_h) {
        for (int t = 0; t < nt; ++t)
          for (int j = 0; j < n3; ++j)
            for (int i = 0; i < n3; ++i)
              out.H(i, j) += Hts[t](i, j);
      }
      if (want_f) {
        const size_t ncols = size_t(no) * n3;
        Kokkos::parallel_for("kint::xc::hess_reduce_f", Range<>(0, ncols), [&](const size_t j) {
          for (int t = 0; t < nt; ++t)
            for (int i = 0; i < nbf; ++i)
              out.F(i, j) += Fts[t](i, j);
        });
      }
      lap(8);
    }
  }
  if (!did_hess_par)
#endif
  {
    auto sb = make_bufs();
    for (int ci = 0; ci < int(im.chunks.size()); ++ci)
      process_chunk(ci, sb, out.H, out.F, false);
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

} // namespace kint

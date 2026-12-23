#pragma once
// COSX shell-pair data and the launch arguments of its per-class kernels:
// the ESP stage (kernels_cosx.h, kernels_cosx_simd.h) and the gradient
// (kernels_cosx_grad.h on the host, cosx_grad_dev_impl.h on devices).
#include "integrals/potential_algo.h"
#include <kint/core/config.h>
#include <memory>

namespace kint::detail {

constexpr int COSX_SCREEN = 12;

// Per-class shell-pair data for the ESP stage, pairs sorted by first shell.
// Primitive pairs are flattened: pair ip owns prims [prim_off(ip), prim_off(ip+1)).
struct CosxPairs {
  Kokkos::View<int *, MemSpace> pa, pb;
  // screening only, so float (see pair_bound in cosx.cpp), COSX_SCREEN per
  // pair: the charge bound (gradients); then the envelope: M sqrt(nfa nfb)
  // and qmin of the first theta, spread, centre xyz, M sqrt(nfa nfb) and
  // qmin of the second
  Kokkos::View<float *[12], Kokkos::LayoutRight, MemSpace> screen;
  Kokkos::View<int *, MemSpace> prim_off;
  // p, 2 pi / p c_a c_b exp(-mu R^2), P xyz, P - A, P - B
  Kokkos::View<double *[11], Kokkos::LayoutRight, MemSpace> prim;
  // fp32 form: p, prefactor, P as hi + lo floats, P - A, P - B (16 floats)
  Kokkos::View<float *[16], Kokkos::LayoutRight, MemSpace> primf;
  // the primitives' exponents a and b (gradients)
  Kokkos::View<double *[2], Kokkos::LayoutRight, MemSpace> ab;
};

// A survivor in the team's pair list: the shells' first functions and the
// primitive range; 16-byte aligned so a thread reads it with one load.
struct alignas(16) PairEntry {
  int fa, fb, k0, k1;
};
struct alignas(16) Float4 {
  float x, y, z, w;
};

// Raw pointers to a class's pair data and the grid, so the kernel functor
// stays small (Kokkos passes large functors through local memory).
struct CosxClassData {
  const int *pa, *pb, *prim_off;
  const float *screen; // [n][COSX_SCREEN] row-major
  const double *prim;  // [nprim][11] row-major (fp64 path)
  const float *primf;  // [nprim][16] row-major (fp32 path)
  int npairs;
};
struct CosxGridData {
  const double *pts;    // [npts][4] row-major
  const int *bo;        // batch offsets
  const double *sphere; // [nb][5] row-major
};

// Everything one ESP launch needs; the kernels are instantiated in generated
// TUs, one per (LA, LB, precision), so they compile in parallel.
struct CosxEspLaunch {
  CosxClassData cd;
  CosxGridData gd;
  const int *first_bf;
  const double *centers;
  const float *boys_f32;
  const double *boys_f64;
  const float *rys_f32;
  const double *rys_f64;
  // the screen: K builds (sel non-null) keep the items above the chunk's
  // selected bin of their bound (cosx_item_bound) from the shells' F norms
  // nF; gradients keep a pair when its
  // charge bound times the shells' largest |F| (maxF) reaches thr
  const float *maxF;
  const float *nF;
  const int *sel;
  const void *F; // float or double, per the instantiation
  void *G;       // T, per the instantiation
  int nbf, nshell, b0, nb, g0, ld, nslab, max_batch;
  size_t slab;
  double thr;
  bool pure;
  double omega2; // erf(omega r) / r for omega2 = omega^2 > 0, else 1/r
  PotAlgo algo;
  const int *order; // this class's launch order, [nbatch]
  int *work;        // this class's per-(batch, segment) counts, [nbatch][nslab]
  // nd F columns sharing each integral (device, non-Rys classes; else 1):
  // F_d = F + d fstride with leading dimension ldf (0: the same F at every
  // point), G_d = G + d gstride with leading dimension ld
  int nd{1};
  int ldf{-1}; // -1: ld
  int fp{1};   // F's point stride: 0 for the same F at every point
  size_t fstride{0}, gstride{0};
  bool product{false}; // keep a pair when its charge bound times maxF of both shells reaches thr
};

// F columns per potential integral in a several-density K
#if KINT_DEVICE
constexpr int COSX_ND = 4;
#else
constexpr int COSX_ND = 1;
#endif

// The K screen's histogram: bin i holds the items whose bound b has
// 4^(i - 32) <= b < 4^(i - 31) (bin 0 also everything smaller, zero
// included; the last bin everything larger).
constexpr int COSX_NBIN = 32;
KOKKOS_INLINE_FUNCTION int cosx_bin(float b) {
  if (!(b > 0.0f))
    return 0;
  const int e = (Kokkos::ilogb(b) + 64) >> 1;
  return e < 0 ? 0 : e >= COSX_NBIN ? COSX_NBIN - 1 : e;
}

// The bound on the change in G over a batch of sphere sph (centre, radius)
// from skipping pair ip (screen row f) there: with V the pair's envelope
// bound on every |V_ab(C)| in the sphere, |dG_B|_F is at most
// V sqrt(nfa nfb) (|F_a|_B + |F_b|_B) (one term when a == b). The skipped
// items of a batch add up to at most the sum of theirs, and as
// dK = X^T dG over the whole grid, with batches' rows of dG orthogonal,
//   |dK|_F <= |X|_2 sqrt(sum_B |dG_B|_F^2).
KOKKOS_INLINE_FUNCTION float cosx_item_bound(const float *f, const float *sph, float nFa, float nFb,
                                             bool diag) {
  const float dx = f[4] - sph[0], dy = f[5] - sph[1], dz = f[6] - sph[2];
  // 1e-4 bohr covers the float rounding of the centres and the distance
  const float r2 = dx * dx + dy * dy + dz * dz;
  const float pad = sph[3] + f[3] + 1e-4f;
  float v;
  if (r2 <= pad * pad) {
    v = Kokkos::fmin(f[1], f[7]);
  } else {
    const float d = Kokkos::sqrt(r2) - pad;
    const float d2 = d * d;
    // F_0(x) = sqrt(pi / 4x) erf(sqrt x) <= min(1, 0.886227 / sqrt(x)),
    // rigorous for all x >= 0 (erf <= 1) and within 1% for x >= 3, avoiding
    // erf() and division on every (pair, batch) screening check.
    auto f0 = [](float x) {
      return x <= 0.7854f ? 1.0f : Kokkos::fmin(1.0f, 0.88632f * fast_rsqrt(x));
    };
    v = Kokkos::fmin(f[1] * f0(f[2] * d2), f[7] * f0(f[8] * d2));
  }
  return v * (diag ? nFa : nFa + nFb);
}

template <int LA, int LB, typename T, bool PURE> void run_cosx_esp(const CosxEspLaunch &a);

template <int LA, int LB, typename T> void launch_cosx_esp(const CosxEspLaunch &a) {
  if (a.pure)
    run_cosx_esp<LA, LB, T, true>(a);
  else
    run_cosx_esp<LA, LB, T, false>(a);
}

struct CosxGradLaunch {
  CosxClassData cd;
  const double *ab;  // [nprim][2]: the primitives' exponents
  const double *pts; // [npts][4]
  const int *bo;     // batch offsets
  const int *batch_atom;
  const int *first_bf;
  const double *boys;
  const double *F, *Fu; // [nbf][ld], point-fastest, rows from g0
  double *G, *Gu;
  // [chunk batch][nshell], max of |F| and |Fu|; a pair is skipped when its
  // charge bound times the two shells' maxima, which bounds every
  // contribution it makes, is below thr
  const float *maxF;
  int nshell, b0, nb, g0, ld;
  double thr;
  double omega2; // erf(omega r) / r for omega2 = omega^2 > 0, else 1/r
  double *grad;  // per thread [ncol][3]: shells, then atoms
  int ncol;
  bool pure;
};

// One class's integral stage, set up for a launch (its pairs' coefficient
// lists built), then run batch by batch: (*this)(bl) for the launch's batch
// b0 + bl. Batches touch disjoint rows of G and Gu, and each thread its own
// gradient slab, so distinct batches may run concurrently.
struct CosxGradClass {
  virtual ~CosxGradClass() = default;
  virtual void operator()(int bl) const = 0;
};

template <int LA, int LB, bool PURE>
std::unique_ptr<CosxGradClass> make_cosx_grad(const CosxGradLaunch &a);

template <int LA, int LB> std::unique_ptr<CosxGradClass> make_cosx_grad(const CosxGradLaunch &a) {
  return a.pure ? make_cosx_grad<LA, LB, true>(a) : make_cosx_grad<LA, LB, false>(a);
}

struct CosxGradDevArgs {
  CosxClassData cd;
  const double *ab; // [nprim][2]
  Kokkos::View<const double *[4], Kokkos::LayoutRight, MemSpace> pts;
  Kokkos::View<const int *, MemSpace> bo;
  const int *first_bf;
  const double *boys;
  const double *F, *Fu; // [nbf][ld] point-fastest, rows from g0
  // fp32 kernels: F, Fu and the Boys table in float (the primitives from
  // cd.primf)
  bool f32;
  const float *Ff, *Fuf, *boys_f32;
  const float *maxF;                      // [chunk batch][nshell]
  int nshell, b0, nb, nseg, g0, ld, team; // team: at least the largest batch
  double thr;
  double omega2; // erf(omega r) / r for omega2 = omega^2 > 0, else 1/r
  // per (chunk batch, segment) [nshell + 1][3]: the shells, then the batch's
  // atom; each row is owned by one team, the classes added in turn
  Kokkos::View<double ***, Kokkos::LayoutRight, MemSpace> rows;
};

// The COSX exchange Hessian's derivative-integral kernels of a class
// (cosx_hess_dev_impl.h), fp64, device backends.
struct CosxHessIntArgs {
  CosxClassData cd;
  const double *ab;  // [nprim][2]
  const double *pts; // the grid, [npts][4] row-major
  const int *bo, *batch_atom;
  const int *first_bf, *shell_atom;
  const double *boys;
  const float *boys_f32;
  bool f32; // the integrals in fp32
  const float *maxF; // [chunk batch][nshell]
  int nshell, b0, nb, g0, np, nbf, natom, team;
  double thr, omega2;
  const double *U, *V; // [nbf][np], the chunk's points
  // derivative products: this class's pairs with a shell on each atom (CSR)
  const int *atom_off, *atom_pairs;
  double *TV, *TU; // [3 natom][nbf][np]
  // second derivatives: a [3 natom]^2 row per (chunk batch, segment, warp)
  int nseg;
  double *rows;
};
template <int LA, int LB, bool PURE> void launch_cosx_hess_deriv(const CosxHessIntArgs &a);
template <int LA, int LB, bool PURE> void launch_cosx_hess_second(const CosxHessIntArgs &a);

// The COSX derivative-integral kernel of a class (cosx_grad_dev_impl.h),
// in the precision a.f32 selects; one explicit instance per class.
template <int LA, int LB, bool PURE> void launch_cosx_grad_dev(const CosxGradDevArgs &a);
template <int LA, int LB> void launch_cosx_grad_dev(const CosxGradDevArgs &a, bool pure) {
  if (pure)
    launch_cosx_grad_dev<LA, LB, true>(a);
  else
    launch_cosx_grad_dev<LA, LB, false>(a);
}

} // namespace kint::detail

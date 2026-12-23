#pragma once
// Shell-pair data for the four-centre kernels (host memory).
#include <kint/eri.h>
#include <vector>

namespace kint::detail {

// Per primitive pair: p, P (3), K/p, P - A (3), P - B (3), 1/(2p), a, b,
// with K = c_a c_b exp(-ab/p |AB|^2).
inline constexpr int eri_fields = 14;

// SIMD width of the host kernels (simd::W, without its header).
#if defined(__AVX512F__)
inline constexpr int eri_lanes = 8;
#elif defined(__AVX2__) || defined(__AVX__)
inline constexpr int eri_lanes = 4;
#else
inline constexpr int eri_lanes = 2;
#endif

// One pair class (la >= lb, pairs stored larger-l shell first). Positions
// are grouped into subclasses of equal primitive-pair count, each sorted by
// Schwarz bound, largest first; a subclass's pairs are also stored in chunks
// of W lanes, field by field ([nchunk][np][eri_fields][W], the last chunk
// padded with zero-weight copies of its last pair).
struct EriClass {
  struct Sub {
    int np, off, n;
    size_t chunk_off;
  };
  int la{0}, lb{0};
  std::vector<int> sa, sb, sub_of;
  std::vector<double> Q;
  std::vector<int> prim_off; // [npos + 1], rows of eri_fields in prim
  std::vector<double> prim;
  std::vector<Sub> subs;
  std::vector<double> chunk;
  int npos() const { return int(sa.size()); }
};

struct EriClassView {
  const int *sa, *sb, *sub_of, *prim_off;
  const double *Q, *prim, *chunk;
  const EriClass::Sub *subs;
  int nsub, npos, la, lb;
  static EriClassView of(const EriClass &c) {
    return {c.sa.data(),       c.sb.data(),   c.sub_of.data(),
            c.prim_off.data(), c.Q.data(),    c.prim.data(),
            c.chunk.data(),    c.subs.data(), int(c.subs.size()),
            c.npos(),          c.la,          c.lb};
  }
};

enum class EriMode { Tensor, JK, Schwarz, Gradient };

struct EriLaunch {
  EriClassView bra, ket;
  bool same_class, pure;
  const double *boys;
  double omega2; // erf(omega r) / r for omega2 = omega^2 > 0, else 1/r
  const int *first_bf;
  const double *centers; // [nshell][3]
  int nbf;
  EriMode mode;
  double threshold; // a quartet is kept when Q_ab Q_cd >= threshold
  // Tensor: out, [n]^4 column-major. JK: the nd densities Ds, and per-thread
  // J and K (either may be null), [nthreads][nd][n][n]. Schwarz: Q per bra
  // position.
  double *out;
  const double *D;
  const double *const *Ds;
  const double *dsh; // per-shell-pair max |D| across densities, [nshell][nshell]
  double thr_raw;    // raw density-weighted cutoff (0 disables shell-pair screen)
  int nd;
  double *J, *K;
  double *Q;
  // Gradient: E = jf/2 (ab|cd) DJ_ab DJ_cd - kf/2 sum_s (ab|cd) DK_ac DK_bd
  // over the ndk matrices DK (D the first), per-thread [nthreads][nshell][3]
  const double *DK[2];
  int ndk, nshell;
  double jf, kf;
  double *grad;
};

// One bra shell pair of a class pair against its kets, on the calling
// thread: the energy kernel (Tensor, JK, Schwarz) and the gradient.
using EriRun = void (*)(const EriLaunch &, int);
template <int LA, int LB, int LC, int LD> void eri_run(const EriLaunch &a, int i);
template <int LA, int LB, int LC, int LD> void eri_grad_run(const EriLaunch &a, int i);

} // namespace kint::detail

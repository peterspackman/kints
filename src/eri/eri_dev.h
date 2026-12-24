#pragma once
// Four-centre integrals on any backend (the device path; the host has its own
// SIMD kernels in kernels_4c*.h, over the same pair data and screening).
//
// McMurchie-Davidson per primitive quartet,
//   (ab|cd) = pref sum_t sum_tau E^ab_t (-1)^|tau| E^cd_tau R_(t+tau),
// arranged around the two-particle density Gamma of the shell quartet, in
// the shells' functions, with E[ab][t] tabulated per primitive pair once
// (EriTablesKernel):
//   Gb[t][cd] = sum_ab E^bra[ab][t] Gamma[ab][cd]                (per bra primitive)
//   Y[t][cd]  = sum_tau (-1)^|tau| E^ket[cd][tau] R_(t+tau)      (per ket primitive)
// so sum Gamma (ab|cd) = pref sum Gb.Y. Only the bra centres are
// differentiated: every ordered pair of shell pairs is visited, the ket
// centres' derivatives arriving when the ket is the bra. With X the bra
// centre of lower l (exponent x) and the 1D relation E^(i+1,j)_t =
// E^ij_(t-1)/2p + X_PX E^ij_t + (t+1) E^ij_(t+1),
//   d/dX_d = pref [2x (X_PX,d Gb.Y + sum t_d Gb[t] Y[t-e_d]) + (x/p) Gb.Y_(+e_d)
//            - Kb^d.Y],  Kb^d[t][cd] = sum_ab Ek^d[ab][t] Gamma[ab][cd],
// Ek^d the tabulated x_d E^(.., x-e_d) (X's power lowered, times it), and
//   d/dA_d + d/dB_d = pref Gb.Y_(+e_d).
// Each launch covers one ordered class pair; a team per (bra pair, segment of
// its screened kets) writes its own row, so nothing is accumulated
// concurrently.
//
// The same kernel takes Gamma from the coefficients of a three-centre sum,
// sum_abP G_abP (ab|P), with the aux shells as kets (P s0|, s0 a unit s
// function of exponent 0 on P's centre): the ket centre's derivative is then
// minus d/dA + d/dB of each quartet, written per quartet to its own slot
// and summed over the bra pairs afterwards. A two-centre sum
// sum_PQ G_PQ (P|Q) has (P s0| as bras too, every ordered pair visited.
#include "core/gpu_schedule.h"
#include <kint/core/indexing.h>
#include <kint/eri.h>
#include <memory>

namespace kint::detail {

// One pair class on the device, pairs by Schwarz bound, largest first.
struct EriDevClass {
  int la{0}, lb{0}, npairs{0}, nprim{0};
  SchwarzProfile profile;
  Kokkos::View<int *, MemSpace> sa, sb, prim_off;
  Kokkos::View<double *, MemSpace> Q;
  Kokkos::View<double *, MemSpace> prim; // [nprim][14], as eri_data.h
  // per primitive pair: E[ab][t], then (with a lowered X) Ek[d][ab][t]
  Kokkos::View<double *, MemSpace> etab;
  // the same in float (prim [nprim][18]: P as hi + lo in 1..3, 14..16)
  Kokkos::View<float *, MemSpace> prim_f, etab_f;
};

// The table's size per primitive pair of a class.
KINT_FN constexpr int eri_etab_size(int la, int lb) {
  const int lx = lb < la ? lb : la, nab = ncart(la) * ncart(lb);
  return nab * nherm(la + lb) + (lx > 0 ? 3 * nab * nherm(la + lb - 1) : 0);
}

enum class EriDevMode { Schwarz, Gradient };
// Gradient: Gamma from the J/K densities, or from the coefficients of a
// three-centre ([n][n][naux], column-major) or two-centre ([naux][naux]) sum
enum class EriGamma { JK, ThreeC, TwoC };

struct EriDevArgs {
  // bra and ket classes: pairs, Q, primitive rows and E tables
  const int *bsa, *bsb, *bpo, *ksa, *ksb, *kpo;
  const double *bQ, *bprim, *kQ, *kprim, *btab, *ktab;
  const float *bprim_f, *kprim_f, *btab_f, *ktab_f; // float kernels
  int nbra, nket, nseg;
  const int *first_bf, *kfirst_bf; // bra and ket bases' first functions
  const int *tuv;                  // (t, u, v) of each Hermite index, packed t | u << 6 | v << 12
  const double *boys;
  const float *boys_f32;
  bool pure, kpure; // bra and ket bases
  int nbf;
  EriDevMode mode;
  EriGamma gamma_src{EriGamma::JK};
  // a quartet is kept when cut <= Q_ab Q_cd, and (cut_hi > 0) below cut_hi
  double cut, cut_hi;
  // Gradient: the densities (column-major, n x n) and factors
  const double *DJ, *DK[2];
  const float *DJf, *DKf[2]; // float kernels
  int ndk;
  double jf, kf;
  // Gradient, ThreeC and TwoC: the coefficients, their leading dimension
  // (n, or naux for TwoC); ThreeC: per quartet d/dA + d/dB, [nbra][nket][3]
  const double *G;
  int ng;
  double *kt;
  // the ket's lowest Hermite degree with nonzero E: l for pure shells with a
  // unit s function (Hobson), else 0
  int ket_deg0;
  double omega2{0.0}; // erf(omega r) / r for omega2 = omega^2 > 0, else 1/r
  // Gradient: per team d/dX (3), d/dA + d/dB (3), energy; Schwarz: per bra
  // pair max (ab|ab) in rows(i, 0)
  Kokkos::View<double *[8], Kokkos::LayoutRight, MemSpace> rows;
  ExecSpace space{};
};

// The J-engine (kernels_4c_j_dev.h). Per ket primitive pair, the density in
// Hermite space rho_tau = deg sum_cd E^cd_tau D_cd (deg 2 for c != d shells);
// per bra primitive pair and ket segment, W_t of eri_dev.h's sum with rho in
// place of the ket's E and Gamma, atomically added into wacc; then
// J_ab = sum_t E^ab_t W_t per bra pair.
struct EriJArgs {
  const int *owner; // bra primitive pair -> bra pair
  const int *kpo;
  const double *bQ, *kQ, *bdmax, *dmax; // bdmax/dmax: per bra/ket pair deg max |D|
  double dmax_all;
  const double *bprim, *kprim, *brho, *rho;
  const float *bprim_f, *kprim_f, *brho_f, *rho_f;
  const int *tuv;
  const double *boys;
  const float *boys_f32;
  int nket, nseg;
  bool same;
  double cut, cut_hi; // pairs with Q_ab Q_cd max(bdmax, dmax) in [cut, cut_hi)
  double omega2;
  double *wacc;    // [bra prim][nherm(LAB)], accumulated across ket classes & segments
  double *kwacc;   // [ket prim][nherm(LCD)], updated symmetrically when !same or q < ip
  ExecSpace space; // the instance (stream) the launch runs on
};

template <int LAB, int LCD, typename Real> void eri_j_dev(const EriJArgs &a, int nbra_prim);

// Exchange (kernels_4c_k_dev.h), K_xy = sum_bd (xb|yd) D_bd for a symmetric
// D. Per class, the shells of its pairs (bsh, ksh) and for each the entries
// (pair, partner shell, whether the shell is the pair's first) at
// boff/koff; a team per owner block (x, y) writes K_xy and K_yx.
struct EriKArgs {
  const int *bsh, *boff, *bent, *ksh, *koff, *kent;
  int nshb, nshk;
  const int *bpo, *kpo, *lsh, *first_bf;
  const double *bQ, *kQ;
  const double *bprim, *kprim, *btab, *ktab;
  const float *bprim_f, *kprim_f, *btab_f, *ktab_f;
  int tsb, tsk; // E table sizes per primitive pair
  const int *tuv;
  const double *boys;
  const float *boys_f32;
  const double *D;
  const float *Df;
  const double *dsh;     // max |D| over each shell pair, [b nsh + d]
  const double *dsh_max; // max_d dsh[b, d] per shell b
  double dsh_all;        // global max |D|
  int nsh;
  double *K;
  int nbf;
  bool pure;
  double cut, cut_hi, omega2; // kets with Q Q max|D_bd| in [cut, cut_hi) (cut_hi 0: no top)
  ExecSpace space;            // the instance (stream) the launch runs on
  // the classes' most primitives of a pair and functions of a shell
  int bmaxprim, kmaxprim, nfx_max, nfy_max, nfd_max;
  int smax; // bytes of level-0 team scratch a launch may use
};

template <int LP, int LQ, typename Real> void eri_k_dev(const EriKArgs &a);

KINT_FN void hermite_tuv(int h, int &t, int &u, int &v) {
  int s = 0;
  while (nherm(s) <= h)
    ++s;
  const auto c = cart_powers(s, h - nherm(s - 1));
  t = c.x;
  u = c.y;
  v = c.z;
}

// Hermite indices the four-centre kernels reach: to l = 4 * 4 + 1.
inline constexpr int eri_tuv_count = nherm(17);

// Most segments per bra pair a launch uses.
inline constexpr int eri_dev_max_seg = 64;

// The shell pairs df_gradient_device takes, with their Schwarz bounds: AO
// pairs, or (aux) each shell with a unit s function; whether p was made
// from basis b.
std::shared_ptr<const ERIPlan::Impl> df_gradient_pairs(const Basis &b, bool aux);
bool df_gradient_pairs_of(const ERIPlan::Impl &p, const Basis &b);
// sum_abP G_abP d(ab|P)/dR (ao pairs given; G [n][n][naux], rows the AO then
// the aux shells) or sum_PQ G_PQ d(P|Q)/dR (ao null; G [naux][naux]) by the
// kernel above, quartets kept when Q Q max|Gamma| >= threshold.
Matrix df_gradient_device(const ERIPlan::Impl *ao, const ERIPlan::Impl &aux, const double *G,
                          double threshold, double fp32 = 0.0, double omega2 = 0.0);

// One ordered class pair: sets a.nseg (Gradient; Schwarz uses one) and
// launches, rows bra * nseg + seg. Returns nseg.
template <int LA, int LB, int LC, int LD, typename Real> int eri_grad_dev(EriDevArgs &a);
// A class's E tables, c.etab sized eri_etab_size(la, lb) per primitive pair;
// pure_b false when the B shells are unit s functions.
template <int LA, int LB> void eri_tables_dev(const EriDevClass &c, bool pure, bool pure_b);

// The same with the class chosen at run time (eri_device.cpp). Compiled:
// AO against AO, AO against (P s0|, (P s0| against (Q s0|; a class beyond
// KINT_DEV_MAX_L throws.
int eri_launch_dev(EriDevArgs &a, int la, int lb, int lc, int ld, bool f32 = false);
// A class's E tables, and with f32 the float copies of them and of its
// primitive rows (P as hi + lo, so differences of centres keep their digits).
void eri_make_tables(EriDevClass &c, bool pure, bool pure_b, bool f32);

// One ordered class pair over the quartets with Q_ab Q_cd >= a.cut: in
// double down to cut32, in float below it (all double when cut32 <= a.cut).
// After each launch done(nseg) takes its rows.
template <typename Done>
void eri_launch_mixed(EriDevArgs a, int la, int lb, int lc, int ld, double cut32, Done &&done) {
  const double cut = a.cut;
  const bool split = cut32 > cut;
  a.cut = split ? cut32 : cut;
  a.cut_hi = 0.0;
  done(eri_launch_dev(a, la, lb, lc, ld, false));
  if (split) {
    a.cut = cut;
    a.cut_hi = cut32;
    done(eri_launch_dev(a, la, lb, lc, ld, true));
  }
}

} // namespace kint::detail

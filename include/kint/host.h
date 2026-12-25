#pragma once
// Host-only interface to kint: plain shell data in, dense column-major
// matrices (host memory) out. Nothing here needs Kokkos or the device
// toolchain, so a caller links kint::host without compiling device code.
#include <array>
#include <cstddef>
#include <kint/ecp.h>
#include <memory>
#include <type_traits>
#include <vector>

namespace kint::host {

// Functions are sum_i c_i x^a y^b z^c exp(-e_i r^2) (Cartesian) or
// sum_i c_i r^l Y_lm exp(-e_i r^2) (pure, m = -l..l), with the caller's c_i
// and centres in bohr. Orders follow occ/libcint.
struct Shell {
  int l{0};
  std::array<double, 3> center{0, 0, 0};
  std::vector<double> exponents;
  std::vector<double> coefficients;
};

struct Atom {
  int Z{0};
  std::array<double, 3> r{0, 0, 0}; // bohr
};

// Starts the runtime with at most `nthreads` host threads (<= 0: runtime
// default); shut down at exit. Thread-safe via call_once; throws if called
// inside a parallel_for region. Every other entry point calls this.
void initialize(int nthreads = 0);
bool is_initialized();
// Number of host worker threads in the Kokkos host execution space.
int concurrency();
// Current host worker index in [0, concurrency()).
int thread_id();
// True while the calling thread is inside kint::host::parallel_for.
bool in_parallel();
// Dynamic host parallel_for over [0, n) using Kokkos's host execution space.
// max_threads > 0 caps concurrency for memory-bound loops. Nested calls run
// inline on the calling thread; the first exception is captured and rethrown.
void parallel_for(size_t n, void (*fn)(size_t, void *), void *ctx, int max_threads = 0);
template <typename F>
inline void parallel_for(size_t n, F &&f, int max_threads = 0) {
  using Fn = std::remove_reference_t<F>;
  parallel_for(
      n, [](size_t i, void *p) { (*static_cast<Fn *>(p))(i); },
      static_cast<void *>(std::addressof(f)), max_threads);
}

// Whether this build's device has an fp64 rate that is a small fraction of
// its fp32 rate (consumer GPUs), where fp32 integrals pay; false on host
// backends and on devices with full-rate fp64.
bool fp64_weak();

struct Options {
  // COSX exchange: grid level (1-3), shell-pair screening threshold,
  // fp32 integrals (fp64-accumulated), overlap-fitted (Neese) projector.
  int cosx_level{1};
  // bound on the Frobenius norm of COSX screening error in each K
  double cosx_tolerance{1e-6};
  bool cosx_fp32{true};
  bool cosx_overlap_fit{true};
  // Density fitting: shell-pair screening threshold, and the ridge added to
  // the long-range metric's diagonal relative to its largest (DFOptions).
  double df_pair_threshold{1e-12};
  double df_lr_ridge{1e-7};
  // Upper bound on each plan's device workspace.
  size_t workspace_limit{size_t(1) << 30};
};

class JK {
public:
  JK(const std::vector<Shell> &ao, bool pure, const std::vector<Atom> &atoms, Options opts = {});
  ~JK();
  JK(const JK &) = delete;
  JK &operator=(const JK &) = delete;

  int nbf() const;

  // Overlap matrix of the AO basis (nbf x nbf, column-major).
  void overlap(double *S) const;

  // Auxiliary basis for density fitting; J and K_df need it. ridge_scale:
  // the long-range metric's ridge is added in the basis ridge_scale[P] phi_P
  // (DFOptions).
  void set_aux(const std::vector<Shell> &aux, bool pure,
               const std::vector<double> &ridge_scale = {});
  bool has_aux() const;
  // Diagonal shift the aux metric needed to factorise (0 if none): see DFPlan.
  double aux_metric_shift() const;

  // All matrices are nbf x nbf, column-major, in host memory.
  // J[D]_mn = sum_ls (mn|ls) D_ls, by density fitting.
  void J(const double *D, double *J) const;
  // K[C C^T]_mn = sum_i (mi|in) for the nocc columns of C (nbf x nocc).
  // omega > 0: the long-range operator erf(omega r12) / r12, fitted in its
  // own metric (a plan kept for the last omega).
  void K_df(const double *C, int nocc, double *K, double omega = 0.0) const;
  // K[D]_mn = sum_ls (ml|ns) D_ls by COSX on the current grid level, for a
  // symmetric D. incremental: D is a density change (each build's screening
  // error is within cosx_tolerance, so n of them add to at most n times
  // that). omega > 0: the long-range operator erf(omega r12) / r12.
  void K_cosx(const double *D, double *K, bool incremental = false, double omega = 0.0) const;
  // The COSX sweep K'[D] (kint::COSXPlan::K_sweep): sum_g X_gm G_gn for
  // F = X D, without the overlap fit or the symmetrisation, for any D.
  void K_cosx_sweep(const double *D, double *K, double omega = 0.0) const;
  // K_cosx of each density (full builds) with fp32 or fp64 integrals,
  // whatever the options' precision: a CPHF response's, whose tolerance
  // fp32 integrals meet while its SCF needs fp64.
  void K_cosx_response(const std::vector<const double *> &D, const std::vector<double *> &K,
                       bool fp32, double omega = 0.0) const;
  // Gradient of sum_s tr(D_s K[D_s]) by COSX on the current grid level, for
  // symmetric densities D_s, per atom: grad[3 * A + d] (3 x natom,
  // column-major). The grid moves with the atoms and the overlap fit is
  // differentiated. A shell pair is skipped on a grid batch when its bound
  // there falls below threshold. omega as for K_cosx.
  void cosx_gradient(const std::vector<const double *> &D, double threshold, double *grad,
                     double omega = 0.0) const;
  // The COSX exchange Hessian's grid terms on the current level
  // (kint::COSXPlan::hessian_terms) for the no occupied columns Co (nbf x
  // no), the overlap fit's B (nbf x nbf) and Q^X C_o (QxCo, nbf x 3 natom
  // no, or null): H (3 natom x 3 natom), F (nbf x 3 no 3 natom) and the
  // integrand e per grid point (cosx_grid's order, or null); fp32: the
  // integrals in fp32. Device backends only.
  void cosx_hessian_terms(const double *Co, int no, const double *B, const double *QxCo,
                          double threshold, double omega, bool fp32, double *H, double *F,
                          double *e) const;
  // d S_num / dX Y on the current level's grid
  // (kint::COSXPlan::overlap_derivatives): Y nbf x nc, dSY nbf x nc 3 natom.
  // Device backends only.
  void cosx_overlap_derivatives(const double *Y, int nc, double *dSY) const;
  // The current level's COSX grid: x, y, z, w per point (4 x npoints,
  // column-major) and each point's atom.
  void cosx_grid(double *xyzw, int *atom) const;
  // Switches the COSX grid; plans are kept per level, so switching back is free.
  void set_cosx_level(int level);
  int cosx_level() const;
  int cosx_points() const;

private:
  struct Impl;
  std::unique_ptr<Impl> m_impl;
};

// One-electron operator matrices of an AO basis, nbf x nbf, column-major,
// host memory. The shell-pair plan is built once.
class OneElectron {
public:
  OneElectron(const std::vector<Shell> &ao, bool pure);
  ~OneElectron();
  OneElectron(const OneElectron &) = delete;
  OneElectron &operator=(const OneElectron &) = delete;

  int nbf() const;
  void overlap(double *S) const;
  void kinetic(double *T) const;
  // -sum_C q_C <a| 1/|r - R_C| |b> for charges (q, x, y, z)
  void nuclear(const std::vector<std::array<double, 4>> &charges, double *V) const;
  // <a| (x-Ox)^i (y-Oy)^j (z-Oz)^k |b>, every i+j+k <= order (at most 4):
  // nbf x nbf x ncomp, components by degree then Cartesian order, the first
  // the overlap. ncomp = (order+1)(order+2)(order+3)/6.
  void multipole(int order, const std::array<double, 3> &origin, double *M) const;
  // <a| U |b> summed over the ECP centres
  void ecp(const std::vector<EcpCentre> &centres, double *U) const;

  // Uncontracted 1e nabla matrices <nabla_d a | O | b> (nbf x nbf x 3, column-major).
  void overlap_nabla(double *out) const;
  void kinetic_nabla(double *out) const;
  void nuclear_nabla(const std::vector<std::array<double, 4>> &charges, double *out) const;
  // Multipole ket derivatives <a | (r - O)^c | nabla_d b>:
  // order = 1 -> nbf x nbf x 9 (3 dipole x 3 deriv), order = 2 -> nbf x nbf x 18 (6 quad x 3 deriv).
  void multipole_nabla(int order, const std::array<double, 3> &origin, double *out) const;

  // Skeleton 1e Hessian (3*natom x 3*natom, column-major). If include_st is false,
  // Q may be null and only -sum_k q_k <a|1/|r-R_k||b> is differentiated.
  void one_electron_hessian(const double *P, const double *Q,
                            const std::vector<std::array<double, 4>> &charges,
                            const std::vector<int> &shell_atom, const std::vector<int> &charge_atom,
                            int natom, double *H, bool include_st = true) const;

  // Batched point-charge potential V(k, d) = sum_ab D_d(a, b) <a| 1/|r - s_k| |b> (npts x nd).
  void point_charge_potentials(const std::vector<const double *> &D,
                               const std::vector<std::array<double, 3>> &points, double *V) const;
  // Batched point-charge matrices out(a, b, v) = sum_k Q(k, v) <a| 1/|r - s_k| |b> (nbf x nbf x nv).
  // Q is npts x nv column-major.
  void point_charge_matrices(const double *Q, int nv,
                             const std::vector<std::array<double, 3>> &points, double *out) const;
  // Two-centre Coulomb matrix (P|Q) for an arbitrary basis (up to l = 6), nbf x nbf column-major.
  static void coulomb_2c(const std::vector<Shell> &basis, bool pure, double *M, double omega = 0.0);
  // Two-centre Coulomb nabla (nabla_d P | Q), [nbf, nbf, 3] column-major (matches int2c2e_ip1).
  static void coulomb_2c_nabla(const std::vector<Shell> &basis, bool pure, double *out,
                               double omega = 0.0);
  // Two-centre Coulomb Hessian sum_{PQ} M_{PQ} d^2(P|Q)/(dX dY), [3*natom, 3*natom] column-major.
  static void coulomb_2c_hessian(const std::vector<Shell> &basis, bool pure, const double *M,
                                 const std::vector<int> &shell_atom, int natom, double *H,
                                 double omega = 0.0);
  // G(3*A + x, k) = d/dR_{A,x} sum_ab D(a, b) <a| 1/|r - s_k| |b> (3*natom x npts).
  void point_charge_potential_derivatives(const double *D,
                                          const std::vector<std::array<double, 3>> &points,
                                          const std::vector<int> &shell_atom,
                                          const std::vector<int> &owner, int natom,
                                          double *G) const;
  // out(a, b, 3*A + x) = d/dR_{A,x} sum_k w_k <a| 1/|r - s_k| |b> (nbf x nbf x 3*natom).
  void point_charge_derivative_matrices(const std::vector<std::array<double, 4>> &charges,
                                        const std::vector<int> &shell_atom,
                                        const std::vector<int> &owner, int natom,
                                        double *out) const;

private:
  struct Impl;
  std::unique_ptr<Impl> m_impl;
};

// F C = S C e through an orthonormaliser X (X^T S X = 1, nbf x nmo with
// nmo <= nbf when near-linear dependencies are dropped): C = X V with
// (X^T F X) V = V e. X stays on the device between solves.
class Eigensolver {
public:
  Eigensolver();
  ~Eigensolver();
  Eigensolver(const Eigensolver &) = delete;
  Eigensolver &operator=(const Eigensolver &) = delete;

  void set_transform(const double *X, int nbf, int nmo);
  int nbf() const;
  int nmo() const;
  // F: nbf x nbf, symmetric. C: nbf x nmo, e: nmo ascending, host memory.
  void solve(const double *F, double *C, double *e);

private:
  struct Impl;
  std::unique_ptr<Impl> m_impl;
};

// Dense products of host matrices on the device, buffers kept between calls.
class Products {
public:
  Products();
  ~Products();
  Products(const Products &) = delete;
  Products &operator=(const Products &) = delete;

  // out = A B C, all n x n column-major host matrices; out may alias none of
  // the inputs.
  void triple(const double *A, const double *B, const double *C, int n, double *out);
  // Eigenvalues w (ascending) and orthonormal eigenvectors V of the
  // symmetric n x n A (lower triangle read).
  void eigh(const double *A, int n, double *w, double *V);
  // X = A^-1 B for symmetric positive definite A (n x n) and B (n x m).
  void spd_solve(const double *A, int n, const double *B, int m, double *X);

private:
  struct Impl;
  std::unique_ptr<Impl> m_impl;
};

// Exact four-centre electron repulsion: Coulomb and exchange matrices, the
// gradients of the two-electron energies and the density-fitting gradients.
// Arrays are host memory throughout; device builds copy them across.
class TwoElectron {
public:
  static bool available();
  TwoElectron(const std::vector<Shell> &ao, bool pure);
  ~TwoElectron();
  TwoElectron(const TwoElectron &) = delete;
  TwoElectron &operator=(const TwoElectron &) = delete;

  int nbf() const;
  void overlap(double *S) const;
  // J_ab = sum_cd (ab|cd) D_cd and K_ab = sum_cd (ac|bd) D_cd for a symmetric
  // D (n x n); a null J or K is not computed. Quartets with
  // Q_ab Q_cd max|D| < threshold are skipped. omega > 0, here and in
  // jk_gradient: the long-range operator erf(omega r12) / r12 (a plan kept
  // for the last omega).
  void jk(const double *D, double *J, double *K, double threshold = 1e-12,
          double omega = 0.0) const;
  // The same for nd densities at once (each integral computed once): D[s]
  // into J[s] and K[s]; J or K empty: not computed, else nd of them.
  void jk(const std::vector<const double *> &D, const std::vector<double *> &J,
          const std::vector<double *> &K, double threshold = 1e-12, double omega = 0.0) const;
  // dE/dR for each shell's centre, nshell x 3 column-major, for
  //   E = jf/2 sum (ab|cd) DJ_ab DJ_cd - kf/2 sum_s sum (ab|cd) DK^s_ac DK^s_bd
  // over at most two DK.
  void jk_gradient(const double *DJ, const std::vector<const double *> &DK, double jf, double kf,
                   double *grad, double threshold = 1e-12, double omega = 0.0) const;
  // Device gradients (four-, three- and two-centre): quartets whose bound
  // (Schwarz times the largest coefficient, as for threshold) is below
  // fp32_below run in fp32, the rest in fp64; 0 (the default): all fp64.
  void set_gradient_fp32(double fp32_below);
  // The same for device J and K (bound Q_ab Q_cd max|D|). Their error enters
  // the energy directly, so this wants a smaller bound than the gradients.
  void set_jk_fp32(double fp32_below);

  // Gradient of sum_ab P_ab (T_ab + V_ab) - sum_ab W_ab S_ab, V the
  // attraction of the charges (q, x, y, z) as OneElectron::nuclear, for
  // symmetric P and W (n x n): per shell then per charge,
  // (nshell + ncharges) x 3 column-major.
  void one_electron_gradient(const double *W, const double *P,
                             const std::vector<std::array<double, 4>> &charges, double *grad) const;

  // Auxiliary basis for the density-fitting integrals; its shells are those
  // of `aux` in order, so a range of them is a range of aux functions.
  void set_aux(const std::vector<Shell> &aux, bool pure);
  int naux() const;
  int aux_nshells() const;
  // First aux function of each aux shell, and one past the last.
  std::vector<int> aux_offsets() const;
  // (ab|P) for the aux shells [s0, s1): n x n x (their functions).
  // omega > 0: erf(omega r)/r; omega < 0: erfc(|omega| r)/r; 0: 1/r.
  void coulomb_3c(int s0, int s1, double *out, double omega = 0.0) const;
  // RI-J 3c derivative terms:
  //   G_out(P, 3*A+x) = sum_{ab} D_{ab} d(ab|P)/dR_{A,x} [naux, 3*natom] (if non-null)
  //   F_out(a, b, 3*A+x) = 2 sum_P d_P d(ab|P)/dR_{A,x} [nbf, nbf, 3*natom] (if non-null)
  void coulomb_3c_rij_deriv(const double *D, const double *d, const std::vector<int> &ao_atom,
                            const std::vector<int> &aux_atom, int natom, double *G_out,
                            double *F_out, double omega = 0.0) const;
  // RI-K 3c half-transform derivative for atom_A:
  //   B_out(mu, i + nocc * P, x) = sum_nu (d/dR_{A,x} (mu nu | P)) C(nu, i), [nbf, nocc*naux, 3].
  void coulomb_3c_rik_half_deriv(const double *C, int nocc, int atom_A,
                                 const std::vector<int> &ao_atom, const std::vector<int> &aux_atom,
                                 double *B_out, double omega = 0.0) const;
  // 3c Coulomb skeleton Hessian: sum_{ab,P} G(a,b,P) d^2(ab|P)/(dX dY), [3*natom, 3*natom].
  void coulomb_3c_hessian(const double *G, const std::vector<int> &ao_atom,
                          const std::vector<int> &aux_atom, int natom, double *H,
                          double omega = 0.0) const;
  // Separable 3c Hessian with G(a, b, P) = D(a, b) * d(P) (no n^2*naux buffer).
  void coulomb_3c_hessian_separable(const double *D, const double *d,
                                    const std::vector<int> &ao_atom,
                                    const std::vector<int> &aux_atom, int natom, double *H,
                                    double omega = 0.0) const;
  // Schwarz matrix S(p, q) = max_{i in p, j in q} sqrt(|(ij|ij)|), [nsh, nsh] column-major.
  void schwarz(double *S, double omega = 0.0) const;
  // Packed symmetric 4c ERIs A(P, Q) = (mu nu | lam sig), [npair, npair], P = b*(b+1)/2 + a (a<=b).
  void four_center_packed(double *A, double threshold = 1e-12, double omega = 0.0) const;
  // Full 4c tensor T(a, b, c, d), [nbf, nbf, nbf, nbf] column-major.
  void four_center_tensor(double *T, double threshold = 1e-12, double omega = 0.0) const;
  // AO-direct first-quarter MO transform H(i, nu, rho, sig) = sum_mu C(mu, i) (mu nu | rho sig),
  // [nblk, nbf, nbf, nbf] column-major.
  void ao_direct_half_transform(const double *C, int nblk, double *H, double threshold = 1e-12,
                                double omega = 0.0) const;
  // Mixed-basis JK: G(p, q) = (with_coulomb ? 2 sum_{rs} (pq|rs) D_{rs} : 0) - sum_{rs} (pr|qs) D_{rs}.
  void mixed_basis_jk(const std::vector<Shell> &D_shells, bool D_pure, const double *D,
                      bool with_coulomb, double *G, double threshold = 1e-12,
                      double omega = 0.0) const;
  // Exchange matrix K(p, q) = sum_{rs} (pr|qs) D(r, s) for an arbitrary (non-symmetric) D.
  void general_k(const double *D, double *K, double threshold = 1e-12, double omega = 0.0) const;
  // Uncontracted 4c nuclear-derivative J/K matrices:
  //   J_out[x](a, b)    = sum_{cd} (d/dR_{a,x} a b | c d) D_j(c, d)  [n, n, 3] (if D_j & J_out non-null)
  //   K_out[m][x](a, c) = sum_{bd} (d/dR_{a,x} a b | c d) D_k[m](b, d) [n, n, 3] (non-symmetric D_k ok)
  void jk_grad_matrices(const double *D_j, const std::vector<const double *> &D_k, double *J_out,
                        const std::vector<double *> &K_out, double threshold = 1e-12,
                        double omega = 0.0) const;
  // Exact 4c skeleton Fock derivatives F^X [n, n, 3*natom] (F_b/Pb null for restricted).
  void jk_derivative_fock(const double *Pt, const double *Pa, const double *Pb, double jf,
                          double kf, const std::vector<int> &shell_atom, int natom, double *F_a,
                          double *F_b, double threshold = 1e-12, double omega = 0.0) const;
  // Exact 4c skeleton Hessian H [3*natom, 3*natom] (Pb null for restricted).
  void jk_hessian(const double *Pt, const double *Pa, const double *Pb, double jf, double kf,
                  const std::vector<int> &shell_atom, int natom, double *H,
                  double threshold = 1e-12, double omega = 0.0) const;
  // sum_abP G_abP d(ab|P)/dR over the aux shells [s0, s1), G as
  // n x n x (their functions): per AO shell then per aux shell of the range,
  // (nshell + s1 - s0) x 3 column-major.
  void coulomb_3c_gradient(const double *G, int s0, int s1, double *grad) const;
  // The same through occupied orbitals C (n x o), the integrals never leaving
  // the backend: T^P = C^T (..|P) C for the aux shells [s0, s1) into T
  // (o x o x their functions), and the gradient above with
  // G^P = C c^P C^T (c o x o x their functions).
  void coulomb_3c_mo(const double *C, int o, int s0, int s1, double *T) const;
  void coulomb_3c_mo_gradient(const double *C, int o, const double *c, int s0, int s1,
                              double *grad) const;
  // The density-fitted exchange-type gradient of occupied orbitals C (n x o),
  // dE/dR for E = sum_PQ sum_ij T^P_ij (V^-1)_PQ T^Q_ij with
  // T^P = C^T (..|P) C and V = (P|Q), every step on the backend:
  //   2 sum_P G^P d(..|P)/dR - sum_PQ (c c^T)_PQ dV_PQ/dR,
  // c = V^-1 T, G^P = C c^P C^T. Per AO shell then per aux shell,
  // (nshell + aux_nshells) x 3 column-major. The naux x naux product c c^T
  // is an Ozaki-scheme GEMM with ozaki_moduli moduli (16 ~ fp64 accuracy)
  // when that is > 0, native fp64 when 0, and when negative (the default)
  // Ozaki with 16 only on devices with weak fp64 and for products above
  // 2e10 flops. False (grad untouched) when V is not positive definite, for
  // the caller's own metric treatment.
  // omega > 0: the long-range operator erf(omega r12) / r12, integrals and
  // metric alike. metric_ridge times the largest diagonal of V is added to
  // its diagonal, held fixed in the derivative; in the basis
  // ridge_scale[P] phi_P when that is given (naux values), as DFOptions.
  bool df_exchange_gradient(const double *C, int o, double *grad, int ozaki_moduli = -1,
                            double omega = 0.0, double metric_ridge = 0.0,
                            const double *ridge_scale = nullptr) const;
  // The density-fitted Coulomb gradient of symmetric total density P (n x n),
  // dE_J/dR for E_J = 1/2 b^T V^-1 b with b_R = sum_ab (ab|R) P_ab and
  // V = (P|Q):
  //   sum_abR P_ab c_R d(ab|R)/dR - 1/2 sum_RS c_R c_S dV_RS/dR,  c = V^-1 b.
  // Per AO shell then per aux shell, (nshell + aux_nshells) x 3 column-major.
  // False (grad untouched) when V is not positive definite.
  bool df_coulomb_gradient(const double *P, double *grad) const;
  // sum_PQ G_PQ d(P|Q)/dR (G naux x naux), per aux shell, naux shells x 3.
  void coulomb_2c_gradient(const double *G, double *grad) const;
  // (P|Q) over the aux basis, naux x naux.
  void coulomb_2c(double *V) const;

private:
  struct Impl;
  std::unique_ptr<Impl> m_impl;
};

// Exchange-correlation energy and potential of a density functional on the
// caller's integration grid (kint::XCPlan). Functionals are given as libxc
// ids with weights; see kint/xc.h for the implemented set.
class XC {
public:
  struct Settings {
    // Basis functions below this magnitude over a chunk of points are left
    // out of it.
    double basis_threshold{1e-12};
    // Points per chunk (0: backend default — 8192 on device, 256 on host).
    int chunk_points{0};
    // The potential's GEMM, and VV10's pair sums, in fp32 (density,
    // functional and energy fp64).
    bool mixed{false};
    // The density's GEMM in fp32 as well (XCOptions::Precision::FP32): the
    // energy carries ~1e-7 relative error, for SCF iterations whose final
    // energy comes from energy_fp64.
    bool fp32_density{false};
    // VV10 nonlocal correlation (kint::xc::NonLocal; b = 0: none), added to
    // the components: with no components, the nonlocal term alone.
    double vv10_b{0.0}, vv10_C{0.0};
    // per atom, the Becke partition's size parameter (see
    // MolecularGrid::from_points), for the weights' nuclear derivatives
    std::vector<double> partition_size;
    size_t workspace_limit{size_t(1) << 30};
  };
  // Whether every (libxc id, weight) term is implemented.
  static bool supported(const std::vector<std::pair<int, double>> &components);
  // points: x, y, z, weight (bohr), each on atom point_atom[k].
  XC(const std::vector<Shell> &ao, bool pure, const std::vector<Atom> &atoms,
     const std::vector<std::array<double, 4>> &points, const std::vector<int> &point_atom,
     const std::vector<std::pair<int, double>> &components, Settings settings);
  ~XC();
  XC(const XC &) = delete;
  XC &operator=(const XC &) = delete;

  int nbf() const;
  // E_xc of one density (the total, unpolarized) or two (alpha and beta spin
  // densities), and V_xc for each into V; n x n column-major host arrays.
  double vxc(const std::vector<const double *> &D, const std::vector<double *> &V) const;
  // The same with a factor L_s of each density, D_s = L_s L_s^T: n x r_s
  // column-major, given as (pointer, r_s). Used (see XCPlan::vxc) when it
  // reproduces D_s.
  double vxc(const std::vector<const double *> &D, const std::vector<double *> &V,
             const std::vector<std::pair<const double *, int>> &L) const;
  // E_xc and its nuclear gradient's parts (kint::XCGradient) for the same
  // densities as vxc: function_terms 3 x n, point_terms 3 x npoints and
  // energy_density npoints, points in the constructor's order.
  double gradient(const std::vector<const double *> &D, double *function_terms, double *point_terms,
                  double *energy_density) const;
  // Nuclear gradient of the Becke partition weights on the plan's grid:
  //   grad[A + natom * d] = sum_g energy_density[g] dw_g / dR_{A, d}
  // (natom x 3 column-major host array; energy_density in constructor's point
  // order, e.g. from gradient()). Runs on the active backend (GPU/CPU).
  void becke_weight_gradient(const double *energy_density, double *grad) const;
  // E_xc of the same densities as vxc with its products in fp64 (no
  // potential).
  double energy_fp64(const std::vector<const double *> &D) const;
  // Electrons the grid integrates in the last density.
  double electrons() const;
  // The CPHF's XC response (XCPlan::set_response_orbitals and response;
  // n_alpha >= 0 unrestricted, alpha columns first): C_o n x nocc, then for
  // nd perturbations Cx and G n x nocc nd,
  // column-major host arrays, G_k = V1_k C_o. fp32: fp32 products.
  void set_response_orbitals(const double *Co, int nocc, bool fp32, int n_alpha = -1);
  void response(const double *Cx, int nd, double *G) const;
  // The XC Hessian terms (kint::XCPlan::hessian_terms) for D = 2 C_o C_o^T
  // (Co nbf x nocc), or with n_alpha >= 0 unrestricted, the
  // spin densities from the first n_alpha columns and the rest: H (3 natom
  // x 3 natom), or null; e (per point, the constructor's order), or null; F
  // (nbf x nocc 3 natom), or null.
  void hessian_terms(const double *Co, int nocc, double density_threshold, double *H, double *F,
                     double *e, int n_alpha = -1) const;

private:
  struct Impl;
  std::unique_ptr<Impl> m_impl;
};

} // namespace kint::host

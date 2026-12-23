#pragma once
// Density functional exchange-correlation: functionals evaluated on the
// device (libxc's definitions, ids and thresholds) and the XC energy and
// potential matrix of a density on a molecular grid.
//   rho_g = sum_mn phi_m(g) D_mn phi_n(g),   E_xc = sum_g w_g rho_g eps(g)
//   V_mn  = sum_g w_g [ vrho phi_m phi_n + 2 vsigma grad rho . grad(phi_m phi_n) ]
#include <kint/basis.h>
#include <kint/grid.h>
#include <memory>
#include <vector>

namespace kint {

namespace xc {

// A term of a functional: a libxc functional id, its weight, and for a term
// with a range-separation parameter, omega (0: the functional's own).
struct Component {
  int id{0};
  double factor{1.0};
  double omega{0.0};
};

// libxc's families: LDA (rho), GGA (rho, sigma), meta-GGA (rho, sigma, tau).
enum class Family { LDA, GGA, MGGA };

// VV10 nonlocal correlation (Vydrov and Van Voorhis 2010) of the total
// density, with its parameters b and C (b = 0: none):
//   E = sum_i w_i rho_i [beta + 1/2 sum_j w_j rho_j Phi(r_i, r_j)],
//   Phi = -3 / (2 g_i g_j (g_i + g_j)),  g = omega0 |r_i - r_j|^2 + kappa,
//   omega0 = sqrt(C (sigma / rho^2)^2 + 4 pi rho / 3),
//   kappa = b (3 pi / 2) (rho / (9 pi))^(1/6),  beta = (3 / b^2)^(3/4) / 32,
// over the points with rho >= 1e-8 (j = i included), on the plan's grid.
struct NonLocal {
  double b{0}, C{0};
};
// libxc's VV10 parameters of a functional that includes it: wB97X-V (466),
// wB97M-V (531), B97M-V (254), LC-VV10 (469) and VV10 (255); b = 0 for the
// others.
NonLocal nonlocal_of(int id);

// Whether kint implements the libxc functional `id` (primitive or a
// composite it expands): Slater exchange (1), VWN5 (7), VWN5_RPA (8),
// PW (12), VWN3 (30), PBE exchange (101), B88 (106), PW91 exchange (109),
// PBE correlation (130), LYP (131), P86 (132), PW91 correlation (134),
// B97 (407), TPSS exchange (202) and correlation (231), wB97M-V (531,
// without its VV10), M06-2X
// correlation (236) and hybrid exchange (450), r2SCAN exchange (497) and
// correlation (498), the short-range ITYH B88 exchange (529) and the
// range-separated wB97 (463), wB97X (464), wB97X-V (466, without its VV10),
// wB97X-D (471) and wB97X-D3 (399), and the composites B3PW91 (401),
// B3LYP (402), PBEH (406), B3LYP5 (475) and CAM-B3LYP (433).
bool supported(int id);
// Fraction of exact exchange of a hybrid (composite or primitive, such as
// B97 and M06-2X exchange); 0 for the others. For a range-separated hybrid,
// the short-range fraction alpha + beta (see range_separation).
double exact_exchange(int id);
// libxc's CAM parameters of a range-separated hybrid: exact exchange
// alpha K[1/r] + beta K[erfc(omega r)/r]; all 0 for the others.
struct RangeSeparation {
  double alpha{0.0}, beta{0.0}, omega{0.0};
};
RangeSeparation range_separation(int id);

class Functional {
public:
  Functional() = default;
  // Composites are expanded into weighted primitive terms; throws
  // std::invalid_argument for an unsupported id.
  explicit Functional(const std::vector<Component> &components);

  // The highest family of the terms: the inputs evaluate needs (at least GGA
  // with a nonlocal term).
  Family family() const { return m_family; }
  const std::vector<Component> &terms() const { return m_terms; }
  // A nonlocal term, which XCPlan adds; evaluate leaves it out. A functional
  // of no components and a nonlocal term is the nonlocal correlation alone.
  void set_nonlocal(NonLocal nl);
  const NonLocal &nonlocal() const { return m_nonlocal; }

  // libxc's xc_{lda,gga,mgga}_exc_vxc on MemSpace arrays of n points, in
  // libxc's layouts: unpolarized rho[n], sigma[n], tau[n] -> exc[n], vrho[n],
  // vsigma[n], vtau[n]; polarized rho[2n] (a, b per point), sigma[3n] (aa,
  // ab, bb), tau[2n] (a, b) -> exc[n], vrho[2n], vsigma[3n], vtau[2n]. tau is
  // libxc's kinetic energy density tau_s = 1/2 sum_i |grad psi_i,s|^2 (the
  // total over spins when unpolarized), vtau = d(n eps)/dtau. sigma and vsigma
  // are not accessed for LDA, nor tau and vtau below MGGA; no meta-GGA here
  // uses the laplacian.
  void evaluate(int n, bool polarized, const double *rho, const double *sigma, const double *tau,
                double *exc, double *vrho, double *vsigma, double *vtau) const;
  // The same for LDA and GGA functionals; throws std::logic_error for MGGA.
  void evaluate(int n, bool polarized, const double *rho, const double *sigma, double *exc,
                double *vrho, double *vsigma) const;
  // The XC kernel: second derivatives of n eps in the inputs of the
  // functional's family, kernel_size per point, the upper triangle row by
  // row over (rho, sigma, tau) unpolarized and (rho_a, rho_b, sigma_aa,
  // sigma_ab, sigma_bb, tau_a, tau_b) polarized (sigma and tau as the
  // family takes them). Inputs as evaluate; v2 on MemSpace.
  void kernel(int n, bool polarized, const double *rho, const double *sigma, const double *tau,
              double *v2) const;
  int kernel_size(bool polarized) const;

private:
  std::vector<Component> m_terms;
  Family m_family{Family::LDA};
  NonLocal m_nonlocal;
};

} // namespace xc

struct XCOptions {
  // Basis functions whose largest value over a chunk of grid points is below
  // this are left out of that chunk.
  double basis_threshold{1e-12};
  // Target points per chunk: the batches are grouped by recursive bisection
  // of space into chunks of about this many points, each evaluated with the
  // basis functions it needs as dense GEMMs. Devices need large GEMMs to run
  // near peak; on the host, GEMM rates hold up at small sizes and the fewer
  // functions of a small chunk win.
  int chunk_points{device_build ? 8192 : 256};
  // Arithmetic of the GEMMs rho = phi D phi and V = phi^T W. FP64 is fp64
  // accurate (emulated with integer tensor cores where native fp64 is slow).
  // Mixed forms V's product in fp32: V carries ~1e-7 relative error, which
  // moves the SCF solution and hence its energy only to second order; the
  // density, functional and energy stay fp64. FP32 forms the density's
  // product F = phi D in fp32 as well (functional, sums and energy fp64):
  // the energy then carries ~1e-7 relative error at a given density, for
  // SCF iterations whose final energy is evaluated in FP64.
  enum class Precision { FP64, Mixed, FP32 } precision{Precision::FP64};
  // Densities given with factors D = L L^T (XCPlan::vxc): Auto forms them
  // from Y = [phi; grad phi] L in the chunks where that is fewer flops than
  // F = phi D (for a meta-GGA, [phi; grad phi] D), except for an LDA or GGA
  // where fp64 GEMMs are emulated and the precision is not FP32 (skinny
  // products emulate poorly: the
  // factored GEMM is nq np x r x nf with r the occupied orbitals); Always
  // does so in every chunk where Y fits F's workspace.
  enum class Factors { Auto, Always } factors{Factors::Auto};
  // Device memory for a chunk's basis values and products.
  size_t workspace_limit{size_t(1) << 30};
};

// The XC energy's nuclear gradient in parts, for the caller to assign to
// atoms (dE/dR_A = -2 sum_{mu on A} function_terms(mu)
// + 2 sum_{g of A} point_terms(g) + sum_g energy_density(g) dw_g/dR_A, the
// last the partition weights' response, which the grid's owner computes).
struct XCGradient {
  double energy{0};
  // sum_g c(g, mu) per basis function: 3 nbf, x, y, z per function
  std::vector<double> function_terms;
  // sum_mu c(g, mu) per point, what moving it with its atom costs: 3 npoints
  std::vector<double> point_terms;
  // exc rho per point (unweighted): npoints
  std::vector<double> energy_density;
};

// The XC energy's nuclear Hessian and potential derivatives
// (XCPlan::hessian_terms), coordinates X = 3 A + d.
struct XCHessianTerms {
  // d2 E_xc / dX dY, the partition weights' second derivatives included
  Matrix H;
  // dV_xc/dX C_o: nbf x no column blocks, X-major
  Matrix F;
  // exc rho per point where the weight was kept, else 0 (the grid's caller
  // order), for the weights' second derivatives sum_g e_g d2 w_g / dX dY
  Kokkos::View<double *, MemSpace> e;
};

class XCPlan {
public:
  XCPlan(const Basis &ao, const MolecularGrid &grid, const xc::Functional &f, XCOptions opts = {});
  ~XCPlan();
  XCPlan(XCPlan &&) noexcept;
  XCPlan &operator=(XCPlan &&) noexcept;

  // E_xc and V_xc of symmetric densities: one D (the total density,
  // unpolarized) or two (the alpha and beta spin densities); V the same
  // count, nbf x nbf each (allocated if empty).
  double vxc(const std::vector<Matrix> &D, std::vector<Matrix> &V) const;
  // The same, given factors L_s (nbf x r_s) with D_s = L_s L_s^T, as SCF
  // densities have (r_s the occupied orbitals): then the density comes from
  // Y = [phi; grad phi] L, nq np nf r flops per chunk against np nf^2 for
  // F = phi D, wherever that is fewer. The factors are checked against D on
  // the device and ignored when they do not reproduce it.
  double vxc(const std::vector<Matrix> &D, std::vector<Matrix> &V,
             const std::vector<Matrix> &L) const;

  // E_xc alone (V's products skipped), for the same densities as vxc.
  double energy(const std::vector<Matrix> &D) const;

  // The precision of later calls (XCOptions::precision). The workspace is
  // sized at construction, so a plan made with FP64 stays FP64 (throws);
  // the others switch freely, e.g. to FP64 for a final energy.
  void set_precision(XCOptions::Precision p);
  XCOptions::Precision precision() const;

  // E_xc and its nuclear gradient's parts for the same densities as vxc
  // (LDA, GGA and meta-GGA). Point quantities are in the grid's caller order
  // (MolecularGrid::source_index).
  XCGradient gradient(const std::vector<Matrix> &D) const;

  // The XC potential's response in the occupied-orbital form of a closed-
  // shell CPHF. set_response_orbitals(C_o) (nbf x nocc) fixes the ground
  // state, D0 = 2 C_o C_o^T, and evaluates the functional's kernel at every
  // point, kept for later response calls. response(Cx, G): with
  // Cx = [Cx_0 ... Cx_{nd-1}] (nbf x nocc nd) the perturbed densities
  // D1_k = Cx_k C_o^T + C_o Cx_k^T, and G_k = V1_k C_o (G nbf x nocc nd,
  // allocated if not that shape), V1_k the change of V_xc to first order in
  // D1_k. A VV10 term's response is not included. Precision: of the
  // response calls, FP64 or else fp32 products (~1e-7 relative, for
  // iterative solvers), independent of the plan's.
  // n_alpha >= 0: unrestricted, the first n_alpha columns of C_o the alpha
  // orbitals and the rest the beta ones, D0^s = C^s C^s^T; each Cx_k has the
  // same columns, D1_k^s = Cx_k^s C^s^T + C^s Cx_k^s^T, and G_k's columns
  // are V1_k^s C^s.
  void set_response_orbitals(const Matrix &Co,
                             XCOptions::Precision precision = XCOptions::Precision::FP64,
                             int n_alpha = -1);
  void response(const Matrix &Cx, Matrix &G) const;

  // The XC energy's nuclear Hessian terms and the potential's nuclear
  // derivatives contracted with the occupied orbitals (XCHessianTerms), for
  // the closed-shell density D = 2 C_o C_o^T (LDA, GGA or meta-GGA): the basis
  // functions move with their atoms (shell_atom: each shell's), the grid's
  // points with theirs and the partition weights are differentiated to first
  // order. Points whose density is below density_threshold are dropped.
  // hessian, fock: which of H (and e) and F to form.
  // n_alpha >= 0: unrestricted, the first n_alpha columns of
  // C_o the alpha orbitals and the rest the beta ones, P^s = C^s C^s^T; F
  // then has n_alpha + n_beta columns per coordinate, alpha first.
  XCHessianTerms hessian_terms(const Matrix &Co, const std::vector<int> &shell_atom,
                               double density_threshold, bool hessian = true, bool fock = true,
                               int n_alpha = -1) const;

  int nchunks() const;
  // Largest and mean number of basis functions of a chunk.
  int max_chunk_functions() const;
  double mean_chunk_functions() const;
  // Electrons in the last vxc call's density (sum over spins).
  double last_electrons() const;
  // Whether the last vxc call formed the density from its factors.
  bool last_used_factors() const;
  struct Timings {
    // products: the GEMMs F = X D and V = X^T W
    double gather{0}, collocation{0}, products{0}, density{0}, functional{0}, potential{0},
        total{0};
  };
  // Stage timings of the last vxc call when profiling is on (KINT_PROFILE).
  const Timings &last_timings() const;

private:
  struct Impl;
  std::unique_ptr<Impl> m_impl;
};

} // namespace kint

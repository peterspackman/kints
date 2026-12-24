#pragma once
#include "core/env.h"
#include "xc/xc_eval.h"
#include <kint/core/workspace.h>
#include <kint/grid.h>
#include <kint/xc.h>
#include <vector>

// XCPlan's state, shared by its translation units.
namespace kint {

namespace detail::xc {
// The functional at n points, its family and spin picking the kernel.
void evaluate_terms(const Terms &t, bool pol, kint::xc::Family fam, int n, const double *rho,
                    const double *sigma, const double *tau, double *exc, double *vrho,
                    double *vsigma, double *vtau);
} // namespace detail::xc

struct XCPlan::Impl {
  Basis ao;
  xc::Functional func;
  XCOptions opts;
  bool gga{false}, mgga{false}; // density gradients; and tau
  int npoints{0};
  struct Chunk {
    int g0, np, sh0, nsh, f0, nf;
    int cb0, ncb; // its grid batches: chunk_batch[cb0, cb0 + ncb), in point order
  };
  MolecularGrid grid;
  std::vector<int> chunk_batch;
  std::vector<Chunk> chunks;
  int max_np{0}, max_nf{0}, max_nsh{0};
  Kokkos::View<double *, MemSpace> pts;             // x, y, z, w per point, chunk order
  Kokkos::View<int *, MemSpace> shell, first, fmap; // per chunk, concatenated
  Kokkos::View<double *, MemSpace> epoint, npoint;  // w rho exc, w rho
  // nonlocal term: total rho and sigma, the VV10 point data, and its energy
  // per electron and potentials, per point
  bool nl{false};
  Kokkos::View<double *, MemSpace> nl_rho, nl_sigma, nl_q, nl_exc, nl_vrho, nl_vsigma;
  // and for a gradient, the explicit point terms and F/2 per point
  mutable bool nl_grad{false};
  Kokkos::View<double *, MemSpace> nl_gpos, nl_fhalf;
  // vxc without the potential (XCPlan::energy)
  mutable bool energy_only{false};
  mutable Workspace ws, gws; // gws: the gradient's, sized on first use
  mutable std::vector<Workspace> host_ws; // per-thread chunk workspaces on host OpenMP
  mutable Timings t;
  mutable double electrons{0};
  mutable bool used_factors{false};
  std::vector<int> source; // the grid's (caller's) index of each point, chunk order
  // closed-shell response: the ground state's orbitals, and per point (chunk
  // order) grad rho0, vsigma and the kernel
  Matrix r_Co;
  int r_na{-1}; // unrestricted: the alpha columns of r_Co
  XCOptions::Precision r_prec{XCOptions::Precision::FP64};
  Kokkos::View<double *, MemSpace> r_grad, r_vsigma, r_v2;
  mutable Workspace rws;

  // workspace sized for FP64 only (no fp32 buffers)
  bool sized_fp64{true};
  template <int K, bool POL>
  void hessian_impl(const Matrix &Co, int na, const std::vector<int> &shell_atom, double thr,
                    bool want_h, bool want_f, XCHessianTerms &out) const;
  size_t chunk_bytes(int np, int nf, int ns) const {
    const int nq = gga ? 4 : 1, nqf = mgga ? 4 : 1;
    const size_t pf = size_t(np) * nf;
    size_t b = Workspace::bytes_for<double>(pf * nq) +                  // X
               2 * Workspace::bytes_for<double>(pf * nqf * ns) +        // F, W
               2 * Workspace::bytes_for<double>(size_t(nf) * nf * ns) + // D_loc, V_loc
               Workspace::bytes_for<double>(size_t(np) * (3 * ns + 3 + 1 + ns + 3 + 3 * ns)) +
               Workspace::bytes_for<double>(size_t(np) * 5 * ns); // potential coefficients
    if (opts.precision != XCOptions::Precision::FP64)
      b += Workspace::bytes_for<float>(pf * nqf * (1 + ns)) +
           Workspace::bytes_for<float>(size_t(nf) * nf * ns);
    return b + 4096;
  }
};

} // namespace kint

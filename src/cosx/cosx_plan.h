#pragma once
// COSXPlan's state, shared by the plan and K (cosx.cpp) and the host
// (cosx_grad_host.cpp) or device (cosx_grad_device.cpp) gradient.
#include "cosx/cosx_data.h"
#include <kint/core/boys.h>
#include <kint/core/rys.h>
#include <kint/core/workspace.h>
#include <kint/cosx.h>
#include <kint/integrals.h>
#include <vector>

namespace kint {

namespace detail {
// An ESP launch's screen (see CosxEspLaunch): the K build's bounds, or the
// gradient's maxF and thr.
struct CosxScreen {
  const float *maxF{nullptr};
  double thr{0.0};
  const float *nF{nullptr};
  const int *sel{nullptr};
  bool product{false}; // thr against the charge bound times both shells' maxF
};
// Several F columns per integral (CosxEspLaunch::nd), in batch order.
struct CosxMulti {
  int nd{1}, ldf{-1}, fp{1};
  int nslab{0};          // 0: the plan's
  bool in_order{false};  // batches in order (else the plan's launch order)
  size_t fstride{0}, gstride{0}, slab{0};
};
} // namespace detail

struct COSXPlan::Impl {
  Basis ao;
  MolecularGrid grid;
  COSXOptions opts;
  BoysTable boys;
  RysTable rys;
  std::vector<std::array<int, 2>> classes;
  std::vector<detail::CosxPairs> pairs;
  int npairs{0};
  std::vector<int> chunk_batch; // batch boundaries of each chunk
  std::vector<int> batch_offset_host;
  int chunk_pts{0}, max_chunk_batches{0}, nslab{1};
  Matrix Q;        // S_num^-1 S, or empty
  Matrix Lsn;      // Cholesky factor of S_num (lower), with Q
  double xnorm{0}; // a bound on |X|_2 over the grid (Gershgorin on S_num)
  mutable Workspace ws;
  mutable Timings t;
  bool profile{false};

  void collocate(int g0, int np, double *X) const;
  // Fv: the chunk's F, float when precision is FP32, else double
  void esp_chunk(int b0, int nb, int g0, int ld, const void *Fv, void *G,
                 const detail::CosxScreen &sc, bool f32, double omega2 = 0.0,
                 const detail::CosxMulti &multi = {}) const;
  // batch order for Multi launches (identity), and the workspace of the
  // several-density K
  mutable Kokkos::View<int *, MemSpace> ident;
  void ensure_ident() const;
  mutable Workspace bws;
  // Launch order of each class's batches, heaviest first by the previous
  // build's survivor counts (per chunk), and those counts.
  mutable Kokkos::View<int *, MemSpace> order, work;
  mutable std::vector<int> order_host;
  void reorder_batches() const;
  Kokkos::View<double *[3], Kokkos::LayoutRight, MemSpace> centers;
};

namespace detail {
// max_i sum_j |S_ij|
double cosx_max_row_sum(const Matrix &S);
// float <-> double copies on the device
void cosx_to_float(const double *x, float *y, size_t n);
void cosx_to_double(const float *x, double *y, size_t n);
// The K screen (see cosx_item_bound): the chunk batches' histograms of
// their items' bounds, a class at a time added to hist [nb][COSX_NBIN]; and
// the selection of the bins to skip: the most whose per-batch sums' squares
// add to within budget (squared |dG| units) plus the carry from earlier
// chunks (a device scalar; q: COSX_NBIN scratch).
void cosx_histogram(const CosxClassData &cd, const double *sphere, int b0, int nb, int nshell,
                    const float *nF, double *hist);
void cosx_select(const double *hist, int nb, double budget, double *q, double *carry, int *sel);
// G slab 0 += slabs 1..ns-1
void cosx_sum_slabs(double *G, size_t slab, int ns);
void cosx_sum_slabs(float *G, size_t slab, int ns);
} // namespace detail

} // namespace kint

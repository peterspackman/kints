#pragma once
// ECP integral data on the device and the per-class launchers
// (kernels_ecp.h, instantiated in generated TUs; method in ecp.cpp).
#include "ecp/ecp_tables.h"
#include <kint/basis.h>
#include <kint/core/config.h>
#include <kint/core/indexing.h>

namespace kint::detail {

using ecp::nradial;
using ecp::window_drop;

inline constexpr double four_pi_sq =
    16.0 * 3.141592653589793238462643383279502884 * 3.141592653589793238462643383279502884;
inline constexpr double screen_log = -46.051701859880914; // ln 1e-20

// Reciprocals for the Bessel series: 1/k and 1/(2j+1)!!.
inline constexpr int bessel_terms = 256;
struct BesselTab {
  const double *inv_k;  // [bessel_terms + 1]
  const double *inv_df; // [bessel_terms + max_l_ao + max_sl + 2]
};

// Highest semilocal channel the kernels are sized for.
inline constexpr int max_sl = 4;

struct EcpData {
  Basis::Device bs;
  Kokkos::View<const int *[2], MemSpace> pairs; // sorted by class; l(first) >= l(second)
  Kokkos::View<const int *, MemSpace> item_off, item_centre, item_pair;
  Kokkos::View<const double *[3], MemSpace> origin;
  Kokkos::View<const int *, MemSpace> nchan;    // L + 1 per centre
  Kokkos::View<const int *, MemSpace> chan_off; // [c * nslot + slot], slot 0 local, l+1 semilocal l
  Kokkos::View<const int *, MemSpace> term_n;
  Kokkos::View<const double *, MemSpace> term_zeta, term_coeff;
  Kokkos::View<const int64_t *, MemSpace> ang_off; // [(c * nshell + s) * nsl + l]
  Kokkos::View<const double *, MemSpace> ang;
  Kokkos::View<const double *, MemSpace> leg_x, leg_w;
  Kokkos::View<double *, MemSpace> buf; // semilocal blocks of a chunk, [l][item][NCA * NCB]
  int nslot, nsl, nshell;
  BesselTab bessel;
};

// Semilocal channels (when the centres have any) into d.buf, then the local
// channel plus those blocks into out, for the pairs [p0, p0 + np) of class
// (LA, LB), their pair-centre items [i0, i0 + ni).
template <int LA, int LB> void launch_ecp_semilocal(const EcpData &d, int i0, int ni);
template <int LA, int LB>
void launch_ecp_local(const EcpData &d, const double *boys, Matrix out, bool pure, bool semilocal,
                      int p0, int np, int i0, int ni);

} // namespace kint::detail

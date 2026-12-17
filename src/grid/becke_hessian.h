#pragma once
#include <kint/grid.h>

namespace kint::detail {

// H += sum_g e_g d2 w_g / dX dY over the grid's points (H: 3 natom square),
// the partition weights' second nuclear derivatives with the points moving
// with their atoms; e on the device, at point g e[eidx[g]] when eidx is set,
// else e[g]. Device backends only.
void add_becke_weight_hessian(const MolecularGrid &grid, const double *e, const int *eidx,
                              Matrix H);

} // namespace kint::detail

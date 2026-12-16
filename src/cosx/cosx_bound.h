#pragma once
// The COSX screen's envelope bound on a shell pair's potential integrals
// (pair_bound in cosx.cpp), for tests.
#include <array>
#include <kint/basis.h>

namespace kint::detail {
// A bound on max |V_ab(C)| = max |<a| 1/|r - C| |b>| over the functions of
// shells a and b, at the point C.
double cosx_envelope_bound(const Shell &a, const Shell &b, bool pure,
                           const std::array<double, 3> &C);
} // namespace kint::detail

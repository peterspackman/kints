#pragma once
#include <stdexcept>
#include <string>
#include <vector>

namespace kint::grid {
// Lebedev-Laikov grid with n points: x, y, z, w per point; weights sum to 1.
std::vector<double> lebedev(int n);
} // namespace kint::grid

#pragma once
// Deterministic sums of per-item partial gradients, without atomics: row i
// of part [nitem][3] belongs to column col[i], and out(c, d) gains the sum
// of column c's rows in increasing row order.
#include <kint/core/config.h>
#include <vector>

namespace kint::detail {

using GradRows = Kokkos::View<double *[3], Kokkos::LayoutRight, MemSpace>;

struct ColumnSum {
  Kokkos::View<int *, MemSpace> off, row;
  int ncol{0};
  static ColumnSum build(const std::vector<int> &col, int ncol);
  // out(c, d) += sum of the rows of c
  void apply(const GradRows &part, const Matrix &out) const;
};

} // namespace kint::detail

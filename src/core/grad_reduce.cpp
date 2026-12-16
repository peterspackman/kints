#include "core/grad_reduce.h"

namespace kint::detail {

ColumnSum ColumnSum::build(const std::vector<int> &col, int ncol) {
  ColumnSum cs;
  cs.ncol = ncol;
  std::vector<int> off(ncol + 1, 0), row(col.size());
  for (int c : col)
    ++off[c + 1];
  for (int c = 0; c < ncol; ++c)
    off[c + 1] += off[c];
  std::vector<int> pos(off.begin(), off.end() - 1);
  for (size_t i = 0; i < col.size(); ++i)
    row[pos[col[i]]++] = int(i);
  cs.off = Kokkos::View<int *, MemSpace>("kint::grad::col_off", ncol + 1);
  cs.row = Kokkos::View<int *, MemSpace>("kint::grad::col_row", row.size());
  Kokkos::deep_copy(
      cs.off, Kokkos::View<const int *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                  off.data(), off.size()));
  Kokkos::deep_copy(
      cs.row, Kokkos::View<const int *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                  row.data(), row.size()));
  return cs;
}

void ColumnSum::apply(const GradRows &part, const Matrix &out) const {
  const auto o = off, r = row;
  const auto p = part;
  const auto m = out;
  Kokkos::parallel_for(
      "kint::grad::column_sum", Range<>(0, 3 * ncol), KOKKOS_LAMBDA(const int t) {
        const int c = t / 3, d = t % 3;
        double s = 0.0;
        for (int k = o(c); k < o(c + 1); ++k)
          s += p(r(k), d);
        m(c, d) += s;
      });
}

} // namespace kint::detail

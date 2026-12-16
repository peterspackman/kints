#include <cmath>
#include <kint/core/boys.h>

namespace kint {

// F_m(x) = exp(-x) sum_k (2x)^k / ((2m+1)(2m+3)...(2m+2k+1)), summed in long
// double at the top order and recursed down; exact to well below 1e-16 over
// the tabulated range.
BoysTable BoysTable::create() {
  Kokkos::View<double *, MemSpace> d("kint::boys_table", nrow * ncol);
  auto h = Kokkos::create_mirror_view(d);
  for (int i = 0; i < nrow; ++i) {
    const long double x = (long double)i / inv_dx;
    const int mtop = ncol - 1;
    long double term = 1.0L / (2 * mtop + 1), sum = term;
    for (int k = 1; k < 2000; ++k) {
      term *= 2.0L * x / (2 * mtop + 2 * k + 1);
      sum += term;
      if (term < sum * 1e-22L)
        break;
    }
    const long double e = std::exp(-x);
    long double f = e * sum;
    h(i * ncol + mtop) = double(f);
    for (int m = mtop - 1; m >= 0; --m) {
      f = (2.0L * x * f + e) / (2 * m + 1);
      h(i * ncol + m) = double(f);
    }
  }
  Kokkos::deep_copy(d, h);
  Kokkos::View<float *, MemSpace> df("kint::boys_table_f32", size_t(max_m + 1) * nrow * 4);
  auto hf = Kokkos::create_mirror_view(df);
  for (int m = 0; m <= max_m; ++m)
    for (int i = 0; i < nrow; ++i)
      for (int k = 0; k < 4; ++k)
        hf((size_t(m) * nrow + i) * 4 + k) = float(h(i * ncol + m + k));
  Kokkos::deep_copy(df, hf);
  BoysTable t;
  t.data = d;
  t.data_f32 = df;
  return t;
}

const BoysTable &BoysTable::instance() {
  static BoysTable *t = [] {
    auto *p = new BoysTable(create());
    Kokkos::push_finalize_hook([p] {
      p->data = {};
      p->data_f32 = {};
    });
    return p;
  }();
  return *t;
}

} // namespace kint

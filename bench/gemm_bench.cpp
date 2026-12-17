// kint_gemm_bench: rates of the GEMM shapes the DF/COSX paths issue.
#include <cstdio>
#include <kint/linalg.h>
#include <kint/ozaki.h>
#include <random>

using namespace kint;

template <typename V> void fill(V v) {
  auto h = Kokkos::create_mirror_view(v);
  std::mt19937 rng(7);
  std::normal_distribution<double> g;
  for (size_t i = 0; i < h.extent(0); ++i)
    h(i) = typename V::value_type(g(rng) * std::exp(2.0 * g(rng)));
  Kokkos::deep_copy(v, h);
}

// Ozaki-II: (full prepare+multiply, multiply with prepared operands)
std::pair<double, double> run_ozaki(linalg::Op ta, linalg::Op tb, int m, int n, int k, int nmod,
                                    int reps) {
  Kokkos::View<double *, MemSpace> A("A", size_t(m) * k), B("B", size_t(k) * n),
      C("C", size_t(m) * n);
  fill(A);
  fill(B);
  const int lda = ta == linalg::Op::N ? m : k, ldb = tb == linalg::Op::N ? k : n;
  const double flops = 2.0 * m * n * double(k) * reps;
  ozaki::gemm(ta, tb, m, n, k, 1.0, A.data(), lda, B.data(), ldb, 0.0, C.data(), m, nmod);
  ExecSpace().fence();
  Kokkos::Timer t;
  for (int r = 0; r < reps; ++r)
    ozaki::gemm(ta, tb, m, n, k, 1.0, A.data(), lda, B.data(), ldb, 0.0, C.data(), m, nmod);
  ExecSpace().fence();
  const double full = flops / t.seconds() * 1e-12;
  const int bits = ozaki::bits_for(nmod, k);
  auto a = ozaki::prepare_left(ta, m, k, A.data(), lda, nmod, bits);
  auto b = ozaki::prepare_right(tb, k, n, B.data(), ldb, nmod, bits);
  ozaki::gemm(a, b, 1.0, 0.0, C.data(), m);
  ExecSpace().fence();
  t.reset();
  for (int r = 0; r < reps; ++r)
    ozaki::gemm(a, b, 1.0, 0.0, C.data(), m);
  ExecSpace().fence();
  return {full, flops / t.seconds() * 1e-12};
}

template <typename T>
double run(linalg::Op ta, linalg::Op tb, int m, int n, int k, linalg::Precision p, int reps) {
  Kokkos::View<T *, MemSpace> A("A", size_t(m) * k), B("B", size_t(k) * n), C("C", size_t(m) * n);
  fill(A);
  fill(B);
  const int lda = ta == linalg::Op::N ? m : k, ldb = tb == linalg::Op::N ? k : n;
  auto go = [&] {
    if constexpr (std::is_same_v<T, double>)
      linalg::gemm(ta, tb, m, n, k, 1.0, A.data(), lda, B.data(), ldb, 0.0, C.data(), m, p);
    else
      linalg::gemm(ta, tb, m, n, k, 1.0f, A.data(), lda, B.data(), ldb, 0.0f, C.data(), m);
  };
  go();
  ExecSpace().fence();
  Kokkos::Timer t;
  for (int r = 0; r < reps; ++r)
    go();
  ExecSpace().fence();
  return 2.0 * m * n * double(k) * reps / t.seconds() * 1e-12;
}

int main(int argc, char **argv) {
  Kokkos::ScopeGuard g(argc, argv);
  struct S {
    const char *name;
    linalg::Op ta, tb;
    int m, n, k;
  };
  using linalg::Op;
  const S shapes[] = {
      {"square 4096", Op::N, Op::N, 4096, 4096, 4096},
      {"DF fit: npf-chunk x naux x naux", Op::N, Op::T, 16384, 3225, 3225},
      {"K1: (nbf nb) x nocc x nbf", Op::N, Op::N, 650 * 200, 132, 650},
      {"K1': nocc x (nb nbf) x nbf", Op::T, Op::N, 132, 650 * 200, 650},
      {"K2: nbf x nbf x (nocc nb)", Op::N, Op::T, 650, 650, 132 * 200},
      // DF K as DFPlan runs it (paxlovid def2-tzvp: nbf 1277, nocc 132, 67 aux a batch)
      {"DF K X = C^T T", Op::T, Op::N, 132, 1277 * 67, 1277},
      {"DF K K = X^T X", Op::T, Op::N, 1277, 1277, 132 * 67},
      // XC density F = X D per chunk (paxlovid def2-tzvp: ~6060 points, 1253 functions)
      {"XC F = X D", Op::N, Op::N, 6062, 1253, 1253},
  };
  std::printf("%-36s %10s %10s %10s  (TFLOP/s)\n", "shape", "fp64", "emul64", "fp32");
  for (auto &s : shapes)
    std::printf("%-36s %10.2f %10.2f %10.2f\n", s.name,
                run<double>(s.ta, s.tb, s.m, s.n, s.k, linalg::Precision::FP64, 3),
                run<double>(s.ta, s.tb, s.m, s.n, s.k, linalg::Precision::FP64Emulated, 3),
                run<float>(s.ta, s.tb, s.m, s.n, s.k, linalg::Precision::FP64, 3));
  std::printf("\nOzaki-II (full / prepared operands), TFLOP/s-equivalent\n");
  for (auto &s : shapes)
    for (int nmod : {8, 10, 12, 14, 16}) {
      auto [f, p] = run_ozaki(s.ta, s.tb, s.m, s.n, s.k, nmod, 3);
      std::printf("%-36s nmod %2d (%2d bits) %8.2f %8.2f\n", s.name, nmod,
                  ozaki::bits_for(nmod, s.k), f, p);
    }
  std::printf("fp64 emulation available: %d\n", int(linalg::has_fp64_emulation()));
}

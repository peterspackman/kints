// cuBLAS / cuSOLVER backend, on the Kokkos default CUDA stream.
#include <cstdlib>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <kint/linalg.h>
#include <stdexcept>
#include <string>

namespace kint::linalg {

namespace {

void check(cublasStatus_t s, const char *what) {
  if (s != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string("kint cuBLAS: ") + what + " failed (" +
                             std::to_string(int(s)) + ")");
}

struct Handles {
  cublasHandle_t blas{}, blas_emul{};
  cusolverDnHandle_t solver{};
  bool emulation{false};
  Handles() {
    const cudaStream_t s = ExecSpace().cuda_stream();
    // cuBLAS takes the emulation's workspace from the stream-ordered pool,
    // which by default hands memory back at every synchronisation, so each
    // emulated GEMM would pay a fresh allocation: keep it instead.
    {
      int dev = 0;
      cudaMemPool_t pool;
      if (cudaGetDevice(&dev) == cudaSuccess &&
          cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess) {
        cuuint64_t keep = ~cuuint64_t(0);
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep);
      }
    }
    check(cublasCreate(&blas), "create");
    check(cublasSetStream(blas, s), "stream");
    check(cublasCreate(&blas_emul), "create");
    check(cublasSetStream(blas_emul, s), "stream");
    emulation =
        cublasSetMathMode(blas_emul, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH) == CUBLAS_STATUS_SUCCESS;
    if (emulation) {
      cublasSetEmulationStrategy(blas_emul, CUBLAS_EMULATION_STRATEGY_EAGER);
      // A fixed mantissa gives an error bound relative to |A||B|, the same
      // form as native fp64 GEMM. The default (dynamic) control sizes the
      // slices from the exponent spread of the data and on integral-derived
      // matrices ends up no faster than native fp64.
      int bits = 53;
      if (const char *e = std::getenv("KINT_EMUL_BITS"))
        bits = std::atoi(e);
      if (bits > 0) {
        cublasSetFixedPointEmulationMantissaControl(blas_emul,
                                                    CUDA_EMULATION_MANTISSA_CONTROL_FIXED);
        cublasSetFixedPointEmulationMaxMantissaBitCount(blas_emul, bits);
      }
    }
    cusolverDnCreate(&solver);
    cusolverDnSetStream(solver, s);
  }
};

Handles &handles() {
  static Handles h; // Kokkos must be initialised; finalize leaks it on purpose
  return h;
}

cublasOperation_t op(Op o) { return o == Op::N ? CUBLAS_OP_N : CUBLAS_OP_T; }

} // namespace

void gemm(Op ta, Op tb, int m, int n, int k, double alpha, const double *A, int lda,
          const double *B, int ldb, double beta, double *C, int ldc, Precision prec) {
  auto &h = handles();
  auto hd = (prec == Precision::FP64Emulated && h.emulation) ? h.blas_emul : h.blas;
  check(cublasDgemm(hd, op(ta), op(tb), m, n, k, &alpha, A, lda, B, ldb, &beta, C, ldc), "dgemm");
}
void gemm(Op ta, Op tb, int m, int n, int k, float alpha, const float *A, int lda, const float *B,
          int ldb, float beta, float *C, int ldc) {
  check(cublasSgemm(handles().blas, op(ta), op(tb), m, n, k, &alpha, A, lda, B, ldb, &beta, C, ldc),
        "sgemm");
}
void gemm_strided_batched(Op ta, Op tb, int m, int n, int k, double alpha, const double *A,
                          int lda, long long sa, const double *B, int ldb, long long sb,
                          double beta, double *C, int ldc, long long sc, int batch) {
  if (batch <= 0)
    return;
  check(cublasDgemmStridedBatched(handles().blas, op(ta), op(tb), m, n, k, &alpha, A, lda, sa, B,
                                  ldb, sb, &beta, C, ldc, sc, batch),
        "dgemm_strided_batched");
}
void gemv(Op ta, int m, int n, double alpha, const double *A, int lda, const double *x, double beta,
          double *y) {
  check(cublasDgemv(handles().blas, op(ta), m, n, &alpha, A, lda, x, 1, &beta, y, 1), "dgemv");
}
void syrk_lower(Op t, int n, int k, double alpha, const double *A, int lda, double beta, double *C,
                int ldc) {
  check(cublasDsyrk(handles().blas, CUBLAS_FILL_MODE_LOWER, op(t), n, k, &alpha, A, lda, &beta, C,
                    ldc),
        "dsyrk");
}
int potrf_lower(int n, double *A, int lda) {
  auto &h = handles();
  int lwork = 0;
  cusolverDnDpotrf_bufferSize(h.solver, CUBLAS_FILL_MODE_LOWER, n, A, lda, &lwork);
  Kokkos::View<double *, MemSpace> work("kint::potrf_work", lwork);
  Kokkos::View<int, MemSpace> info("kint::potrf_info");
  cusolverDnDpotrf(h.solver, CUBLAS_FILL_MODE_LOWER, n, A, lda, work.data(), lwork, info.data());
  auto hi = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, info);
  return hi();
}
int syevd(int n, double *A, int lda, double *w) {
  auto &h = handles();
  int lwork = 0;
  cusolverDnDsyevd_bufferSize(h.solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, A, lda,
                              w, &lwork);
  Kokkos::View<double *, MemSpace> work(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::syevd_work"), lwork);
  Kokkos::View<int, MemSpace> info("kint::syevd_info");
  cusolverDnDsyevd(h.solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, A, lda, w,
                   work.data(), lwork, info.data());
  auto hi = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, info);
  return hi();
}
void trsm_lower(Side side, Op o, int m, int n, double alpha, const double *L, int ldl, double *B,
                int ldb) {
  check(cublasDtrsm(handles().blas, side == Side::Left ? CUBLAS_SIDE_LEFT : CUBLAS_SIDE_RIGHT,
                    CUBLAS_FILL_MODE_LOWER, op(o), CUBLAS_DIAG_NON_UNIT, m, n, &alpha, L, ldl, B,
                    ldb),
        "dtrsm");
}
void gemm_i8(int m, int n, int k, const int8_t *A, int lda, const int8_t *B, int ldb, int32_t *C,
             int ldc) {
  const int32_t one = 1, zero = 0;
  check(cublasGemmEx(handles().blas, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, A, CUDA_R_8I, lda, B,
                     CUDA_R_8I, ldb, &zero, C, CUDA_R_32I, ldc, CUBLAS_COMPUTE_32I,
                     CUBLAS_GEMM_DEFAULT),
        "gemm_i8");
}
size_t cache_bytes() {
  static size_t b = [] {
    int dev = 0, v = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrL2CacheSize, dev);
    return size_t(v);
  }();
  return b;
}
bool has_fp64_emulation() { return handles().emulation; }
size_t free_bytes() {
  size_t f = 0, t = 0;
  cudaMemGetInfo(&f, &t);
  return f;
}
SingleThreadBlas::SingleThreadBlas() = default;
SingleThreadBlas::~SingleThreadBlas() = default;

} // namespace kint::linalg

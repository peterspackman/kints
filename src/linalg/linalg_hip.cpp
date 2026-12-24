// rocBLAS / rocSOLVER backend, on the Kokkos default HIP stream.
// MI250X has native fp64 matrix cores, so there is no emulation path.
#include <kint/linalg.h>
#include <rocblas/rocblas.h>
#include <rocsolver/rocsolver.h>
#include <stdexcept>
#include <string>

namespace kint::linalg {

namespace {

void check(rocblas_status s, const char *what) {
  if (s != rocblas_status_success)
    throw std::runtime_error(std::string("kint rocBLAS: ") + what + " failed (" +
                             std::to_string(int(s)) + ")");
}

rocblas_handle handle() {
  static rocblas_handle h = [] {
    rocblas_handle x;
    rocblas_create_handle(&x);
    rocblas_set_stream(x, ExecSpace().hip_stream());
    return x;
  }();
  return h;
}

rocblas_operation op(Op o) {
  return o == Op::N ? rocblas_operation_none : rocblas_operation_transpose;
}

} // namespace

void gemm(Op ta, Op tb, int m, int n, int k, double alpha, const double *A, int lda,
          const double *B, int ldb, double beta, double *C, int ldc, Precision) {
  check(rocblas_dgemm(handle(), op(ta), op(tb), m, n, k, &alpha, A, lda, B, ldb, &beta, C, ldc),
        "dgemm");
}
void gemm(Op ta, Op tb, int m, int n, int k, float alpha, const float *A, int lda, const float *B,
          int ldb, float beta, float *C, int ldc) {
  check(rocblas_sgemm(handle(), op(ta), op(tb), m, n, k, &alpha, A, lda, B, ldb, &beta, C, ldc),
        "sgemm");
}
void gemm_strided_batched(Op ta, Op tb, int m, int n, int k, double alpha, const double *A,
                          int lda, long long sa, const double *B, int ldb, long long sb,
                          double beta, double *C, int ldc, long long sc, int batch) {
  if (batch <= 0)
    return;
  check(rocblas_dgemm_strided_batched(handle(), op(ta), op(tb), m, n, k, &alpha, A, lda, sa, B,
                                      ldb, sb, &beta, C, ldc, sc, batch),
        "dgemm_strided_batched");
}
void gemv(Op ta, int m, int n, double alpha, const double *A, int lda, const double *x, double beta,
          double *y) {
  check(rocblas_dgemv(handle(), op(ta), m, n, &alpha, A, lda, x, 1, &beta, y, 1), "dgemv");
}
void syrk_lower(Op t, int n, int k, double alpha, const double *A, int lda, double beta, double *C,
                int ldc) {
  check(rocblas_dsyrk(handle(), rocblas_fill_lower, op(t), n, k, &alpha, A, lda, &beta, C, ldc),
        "dsyrk");
}
int potrf_lower(int n, double *A, int lda) {
  Kokkos::View<rocblas_int, MemSpace> info("kint::potrf_info");
  rocsolver_dpotrf(handle(), rocblas_fill_lower, n, A, lda, info.data());
  auto hi = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, info);
  return hi();
}
int syevd(int n, double *A, int lda, double *w) {
  Kokkos::View<double *, MemSpace> e(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::syevd_e"), n);
  Kokkos::View<rocblas_int, MemSpace> info("kint::syevd_info");
  rocsolver_dsyevd(handle(), rocblas_evect_original, rocblas_fill_lower, n, A, lda, w, e.data(),
                   info.data());
  auto hi = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, info);
  return hi();
}
void trsm_lower(Side side, Op o, int m, int n, double alpha, const double *L, int ldl, double *B,
                int ldb) {
  check(rocblas_dtrsm(handle(), side == Side::Left ? rocblas_side_left : rocblas_side_right,
                      rocblas_fill_lower, op(o), rocblas_diagonal_non_unit, m, n, &alpha, L, ldl, B,
                      ldb),
        "dtrsm");
}
void gemm_i8(int m, int n, int k, const int8_t *A, int lda, const int8_t *B, int ldb, int32_t *C,
             int ldc) {
  const int32_t one = 1, zero = 0;
  check(rocblas_gemm_ex(handle(), rocblas_operation_transpose, rocblas_operation_none, m, n, k,
                        &one, A, rocblas_datatype_i8_r, lda, B, rocblas_datatype_i8_r, ldb, &zero,
                        C, rocblas_datatype_i32_r, ldc, C, rocblas_datatype_i32_r, ldc,
                        rocblas_datatype_i32_r, rocblas_gemm_algo_standard, 0, 0),
        "gemm_i8");
}
size_t cache_bytes() {
  static size_t b = [] {
    int dev = 0, v = 0;
    (void)hipGetDevice(&dev);
    (void)hipDeviceGetAttribute(&v, hipDeviceAttributeL2CacheSize, dev);
    return size_t(v);
  }();
  return b;
}
bool has_fp64_emulation() { return false; }
size_t free_bytes() {
  size_t f = 0, t = 0;
  (void)hipMemGetInfo(&f, &t);
  return f;
}
SingleThreadBlas::SingleThreadBlas() = default;
SingleThreadBlas::~SingleThreadBlas() = default;

} // namespace kint::linalg

#pragma once
// Dense linear algebra on MemSpace pointers (column-major), ordered on the
// Kokkos default execution space instance. Backends: cuBLAS/cuSOLVER,
// rocBLAS/rocSOLVER, host BLAS/LAPACK.
#include <kint/core/config.h>

namespace kint::linalg {

enum class Op { N, T };

// How a double-precision GEMM is executed. Emulated uses the vendor's
// fixed-point (Ozaki-scheme) emulation where available and falls back to
// native fp64 otherwise.
enum class Precision { FP64, FP64Emulated };

void gemm(Op ta, Op tb, int m, int n, int k, double alpha, const double *A, int lda,
          const double *B, int ldb, double beta, double *C, int ldc,
          Precision prec = Precision::FP64);
void gemm(Op ta, Op tb, int m, int n, int k, float alpha, const float *A, int lda, const float *B,
          int ldb, float beta, float *C, int ldc);

// C_i = alpha op(A_i) op(B_i) + beta C_i for i < batch, A_i = A + i sa (and
// likewise B, C): a stride of 0 shares one matrix across the batch.
void gemm_strided_batched(Op ta, Op tb, int m, int n, int k, double alpha, const double *A,
                          int lda, long long sa, const double *B, int ldb, long long sb,
                          double beta, double *C, int ldc, long long sc, int batch);

// y = alpha op(A) x + beta y
void gemv(Op ta, int m, int n, double alpha, const double *A, int lda, const double *x, double beta,
          double *y);

// Lower triangle of symmetric rank-k update:
//   t == N: C := alpha A A^T + beta C   (A is n x k)
//   t == T: C := alpha A^T A + beta C   (A is k x n)
void syrk_lower(Op t, int n, int k, double alpha, const double *A, int lda, double beta, double *C,
                int ldc);

// In-place lower Cholesky factor of a symmetric positive definite matrix.
// Returns the LAPACK info (0 on success).
int potrf_lower(int n, double *A, int lda);

// Eigenvalues (ascending, into w) and eigenvectors (overwriting A) of a
// symmetric matrix, from its lower triangle. Returns the LAPACK info.
int syevd(int n, double *A, int lda, double *w);

// B := alpha * B * op(L)^-1 with L lower triangular (side = right) or
// B := alpha * op(L)^-1 * B (side = left).
enum class Side { Left, Right };
void trsm_lower(Side side, Op op, int m, int n, double alpha, const double *L, int ldl, double *B,
                int ldb);

// Exact integer GEMM: C[i + ldc j] = sum_l A[l + lda i] B[l + ldb j]
// (A stored k x m, i.e. C = A^T B), int8 inputs and int32 output.
// k, lda and ldb must be multiples of 4.
void gemm_i8(int m, int n, int k, const int8_t *A, int lda, const int8_t *B, int ldb, int32_t *C,
             int ldc);

// Last-level cache size of the device (bytes), for blocking.
size_t cache_bytes();

// Device memory currently free (bytes); host memory available on the
// host backends.
size_t free_bytes();

// True when Precision::FP64Emulated actually emulates on this device.
bool has_fp64_emulation();

// Temporarily sets the host BLAS thread count to 1 while in scope (no-op on
// device backends or if the host BLAS exposes no runtime thread control).
// `active` is true when host BLAS is confirmed single-threaded in scope.
struct SingleThreadBlas {
  int prev{0};
  bool active{false};
  SingleThreadBlas();
  ~SingleThreadBlas();
  SingleThreadBlas(const SingleThreadBlas &) = delete;
  SingleThreadBlas &operator=(const SingleThreadBlas &) = delete;
};

} // namespace kint::linalg

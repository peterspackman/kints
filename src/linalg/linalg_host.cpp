#include <cstdio>
#include <dlfcn.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif
// Host BLAS/LAPACK backend (Fortran ABI, any BLAS).
#include <kint/linalg.h>
#include <vector>

extern "C" {
void dgemm_(const char *, const char *, const int *, const int *, const int *, const double *,
            const double *, const int *, const double *, const int *, const double *, double *,
            const int *);
void sgemm_(const char *, const char *, const int *, const int *, const int *, const float *,
            const float *, const int *, const float *, const int *, const float *, float *,
            const int *);
void dgemv_(const char *, const int *, const int *, const double *, const double *, const int *,
            const double *, const int *, const double *, double *, const int *);
void dsyrk_(const char *, const char *, const int *, const int *, const double *, const double *,
            const int *, const double *, double *, const int *);
void dpotrf_(const char *, const int *, double *, const int *, int *);
void dsyevd_(const char *, const char *, const int *, double *, const int *, double *, double *,
             const int *, int *, const int *, int *);
void dtrsm_(const char *, const char *, const char *, const char *, const int *, const int *,
            const double *, const double *, const int *, double *, const int *);
}

namespace kint::linalg {

static const char *op(Op o) { return o == Op::N ? "N" : "T"; }

static inline void host_fence() {
#ifdef _OPENMP
  if (!omp_in_parallel())
#endif
    ExecSpace().fence();
}

void gemm(Op ta, Op tb, int m, int n, int k, double alpha, const double *A, int lda,
          const double *B, int ldb, double beta, double *C, int ldc, Precision) {
  host_fence();
  dgemm_(op(ta), op(tb), &m, &n, &k, &alpha, A, &lda, B, &ldb, &beta, C, &ldc);
}
void gemm(Op ta, Op tb, int m, int n, int k, float alpha, const float *A, int lda, const float *B,
          int ldb, float beta, float *C, int ldc) {
  host_fence();
  sgemm_(op(ta), op(tb), &m, &n, &k, &alpha, A, &lda, B, &ldb, &beta, C, &ldc);
}
void gemm_strided_batched(Op ta, Op tb, int m, int n, int k, double alpha, const double *A,
                          int lda, long long sa, const double *B, int ldb, long long sb,
                          double beta, double *C, int ldc, long long sc, int batch) {
  host_fence();
  for (int i = 0; i < batch; ++i)
    dgemm_(op(ta), op(tb), &m, &n, &k, &alpha, A + i * sa, &lda, B + i * sb, &ldb, &beta,
           C + i * sc, &ldc);
}
void gemv(Op ta, int m, int n, double alpha, const double *A, int lda, const double *x, double beta,
          double *y) {
  host_fence();
  const int one = 1;
  dgemv_(op(ta), &m, &n, &alpha, A, &lda, x, &one, &beta, y, &one);
}
void syrk_lower(Op t, int n, int k, double alpha, const double *A, int lda, double beta, double *C,
                int ldc) {
  host_fence();
  dsyrk_("L", op(t), &n, &k, &alpha, A, &lda, &beta, C, &ldc);
}
int potrf_lower(int n, double *A, int lda) {
  ExecSpace().fence();
  int info = 0;
  dpotrf_("L", &n, A, &lda, &info);
  return info;
}
int syevd(int n, double *A, int lda, double *w) {
  ExecSpace().fence();
  int info = 0, lwork = -1, liwork = -1, iq = 0;
  double wq = 0;
  dsyevd_("V", "L", &n, A, &lda, w, &wq, &lwork, &iq, &liwork, &info);
  if (info != 0)
    return info;
  lwork = int(wq);
  liwork = iq;
  std::vector<double> work(lwork);
  std::vector<int> iwork(liwork);
  dsyevd_("V", "L", &n, A, &lda, w, work.data(), &lwork, iwork.data(), &liwork, &info);
  return info;
}
void trsm_lower(Side side, Op o, int m, int n, double alpha, const double *L, int ldl, double *B,
                int ldb) {
  ExecSpace().fence();
  dtrsm_(side == Side::Left ? "L" : "R", "L", op(o), "N", &m, &n, &alpha, L, &ldl, B, &ldb);
}
void gemm_i8(int m, int n, int k, const int8_t *A, int lda, const int8_t *B, int ldb, int32_t *C,
             int ldc) {
  ExecSpace().fence();
  Kokkos::parallel_for("kint::gemm_i8",
                       Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>({0, 0}, {n, m}),
                       [=](int j, int i) {
                         int32_t s = 0;
                         for (int l = 0; l < k; ++l)
                           s += int32_t(A[l + size_t(lda) * i]) * int32_t(B[l + size_t(ldb) * j]);
                         C[i + size_t(ldc) * j] = s;
                       });
  ExecSpace().fence();
}
size_t cache_bytes() {
  static const size_t bytes = []() -> size_t {
    if (FILE *f = std::fopen("/sys/devices/system/cpu/cpu0/cache/index3/size", "r")) {
      unsigned long v = 0;
      char u = 0;
      const int n = std::fscanf(f, "%lu%c", &v, &u);
      std::fclose(f);
      if (n >= 1 && v > 0) {
        if (u == 'K' || u == 'k')
          return size_t(v) << 10;
        if (u == 'M' || u == 'm')
          return size_t(v) << 20;
        return size_t(v);
      }
    }
    return size_t(32) << 20;
  }();
  return bytes;
}
bool has_fp64_emulation() { return false; }
size_t free_bytes() { return size_t(sysconf(_SC_AVPHYS_PAGES)) * size_t(sysconf(_SC_PAGESIZE)); }

namespace {
struct BlasThreadAPI {
  int (*get_ob)() = nullptr;
  void (*set_ob)(int) = nullptr;
  int (*set_mkl)(int) = nullptr;
  BlasThreadAPI() {
    get_ob = reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT, "openblas_get_num_threads"));
    set_ob = reinterpret_cast<void (*)(int)>(dlsym(RTLD_DEFAULT, "openblas_set_num_threads"));
    set_mkl = reinterpret_cast<int (*)(int)>(dlsym(RTLD_DEFAULT, "MKL_Set_Num_Threads_Local"));
  }
};
const BlasThreadAPI &blas_thread_api() {
  static const BlasThreadAPI api;
  return api;
}
} // namespace

SingleThreadBlas::SingleThreadBlas() {
  const auto &api = blas_thread_api();
  if (api.get_ob && api.set_ob) {
    prev = api.get_ob();
    api.set_ob(1);
    active = true;
  } else if (api.set_mkl) {
    prev = api.set_mkl(1);
    active = true;
  }
}

SingleThreadBlas::~SingleThreadBlas() {
  if (!active)
    return;
  const auto &api = blas_thread_api();
  if (api.get_ob && api.set_ob)
    api.set_ob(prev);
  else if (api.set_mkl)
    api.set_mkl(prev);
}

} // namespace kint::linalg

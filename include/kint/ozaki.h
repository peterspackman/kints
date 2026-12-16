#pragma once
// Ozaki scheme II: fp64 matrix products from exact int8 products.
//
//   1. Scale rows of op(A) and columns of op(B) by powers of two and truncate
//      to integers of at most p bits: A' = trunc(diag(2^a) op(A)),
//      B' = trunc(op(B) diag(2^b)).
//   2. For pairwise-coprime moduli m_1..m_N <= 256 form symmetric int8
//      residues and the exact products C_l = (A' mod m_l)(B' mod m_l) (int32).
//   3. Reconstruct A'B' from its residues (Garner, symmetric mixed radix) and
//      unscale. Exact as long as |A'B'| < M/2, M = prod m_l, which fixes
//      p = floor((log2 M - 1 - log2 k) / 2).
//
// The error is that of the truncation alone, bounded by ~2^-p |op(A)||op(B)|
// elementwise, the same form as a native fp64 GEMM's bound when p >= 53.
// Operands can be prepared once and reused (e.g. a fixed DF tensor).
#include <kint/core/workspace.h>
#include <kint/linalg.h>

namespace kint::ozaki {

inline constexpr int max_moduli = 20;

// Bits kept per operand element for a given modulus count and inner size.
int bits_for(int nmoduli, int k);

// A prepared operand: int8 residues laid out [nmod][n_outer][kp] (each
// outer row contiguous over the padded inner index) plus power-of-two
// exponents per outer row.
struct Operand {
  int n{0};       // valid outer extent
  int n_outer{0}; // padded to a multiple of 4
  int k{0}, kp{0}, nmod{0}, bits{0};
  UView<int8_t> residues;
  Kokkos::View<int8_t *, MemSpace> owned; // backing store when not scratch
  Kokkos::View<int *, MemSpace> exponent; // scale 2^exponent applied
};

// Left operand: outer index = rows of op(A) (m), inner = k.
// With a workspace the residues are taken from it (valid until the caller's
// frame is released); otherwise the operand owns its storage.
Operand prepare_left(linalg::Op ta, int m, int k, const double *A, int lda, int nmod, int bits,
                     Workspace *ws = nullptr);
// Right operand: outer index = columns of op(B) (n), inner = k.
Operand prepare_right(linalg::Op tb, int k, int n, const double *B, int ldb, int nmod, int bits,
                      Workspace *ws = nullptr);
// Workspace bytes prepare_* takes for an operand.
size_t operand_bytes(int n_outer, int k, int nmod);
// Workspace bytes gemm takes for an m x n product.
size_t gemm_bytes(int m, int n, int nmod);

// C = alpha * A B + beta * C from prepared operands (same k, nmod, bits).
// Temporaries come from ws when given, else are allocated per call.
void gemm(const Operand &A, const Operand &B, double alpha, double beta, double *C, int ldc,
          Workspace *ws = nullptr);

// Convenience: prepares both operands and multiplies.
void gemm(linalg::Op ta, linalg::Op tb, int m, int n, int k, double alpha, const double *A, int lda,
          const double *B, int ldb, double beta, double *C, int ldc, int nmod,
          Workspace *ws = nullptr);

} // namespace kint::ozaki

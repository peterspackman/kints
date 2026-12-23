#include "core/dispatch.h"
#include <cmath>
#include <kint/ozaki.h>
#include <stdexcept>

namespace kint::ozaki {

namespace {

// Pairwise coprime: 256 = 2^8, 255 = 3*5*17, 253 = 11*23, 247 = 13*19, the
// rest prime and not factors of the earlier ones.
constexpr int moduli[max_moduli] = {256, 255, 253, 251, 247, 241, 239, 233, 229, 227,
                                    223, 211, 199, 197, 193, 191, 181, 179, 173, 167};

constexpr int inverse_mod(int a, int m) {
  a %= m;
  for (int x = 1; x < m; ++x)
    if ((a * x) % m == 1)
      return x;
  return 0;
}

template <int N> struct InvTable {
  uint8_t inv[N][N]{};
  constexpr InvTable() {
    for (int l = 0; l < N; ++l)
      for (int j = 0; j < l; ++j)
        inv[l][j] = uint8_t(inverse_mod(moduli[j], moduli[l]));
  }
};

// Compile-time modulus set, so every % is by a constant.
template <int N> struct Moduli {
  static constexpr int m(int l) { return moduli[l]; }
};

template <int M> KINT_FN int sym_mod(int32_t v) { // -> [-(M/2), M - 1 - M/2]
  int r = v % M;
  if (r < 0)
    r += M;
  return r > M - 1 - M / 2 ? r - M : r;
}

// |v| < 2^54: v mod M with 32-bit constant divisions only.
template <int M> KINT_FN int sym_mod_wide(int64_t v) {
  const bool neg = v < 0;
  const uint64_t a = neg ? uint64_t(-v) : uint64_t(v);
  const uint32_t hi = uint32_t(a >> 24), lo = uint32_t(a & 0xFFFFFF);
  constexpr uint32_t s24 = (uint32_t(1) << 24) % M;
  uint32_t r = ((hi % M) * s24 + lo) % M;
  int x = int(r);
  if (neg && x != 0)
    x = M - x;
  return x > M - 1 - M / 2 ? x - M : x;
}

template <int N, int L = 0, typename F> KINT_FN void static_for(F &&f) {
  if constexpr (L < N) {
    f(std::integral_constant<int, L>{});
    static_for<N, L + 1>(f);
  }
}

template <int M> struct Reduce {
  UView<int32_t> c32;
  UView<int8_t> r8;
  size_t offset;
  KINT_FN void operator()(size_t idx) const { r8(offset + idx) = int8_t(sym_mod<M>(c32(idx))); }
};

// Dispatch the 20 Reduce<M> kernels once rather than once per (N, q) pair.
void reduce_modulus(int q, const UView<int32_t> &c32, const UView<int8_t> &r8, size_t offset,
                    size_t mn) {
  detail::dispatch_l<max_moduli>(q, [&](auto Q) {
    Kokkos::parallel_for("kint::ozaki::reduce", Range<>(0, mn),
                         Reduce<moduli[Q()]>{c32, r8, offset});
  });
}

int pad4(int x) { return (x + 3) & ~3; }
// the padded inner extent: cuBLAS has no int8 GEMM for small k (64 fails)
int pad_k(int k) { return std::max(pad4(k), 128); }

template <int N>
void prepare_impl(bool transposed, int n_valid, int k, const double *A, int lda, int bits,
                  Operand &op) {
  auto res = op.residues;
  auto ex = op.exponent;
  const int no = op.n_outer, kp = op.kp;
  using Team = Kokkos::TeamPolicy<ExecSpace>::member_type;
  Kokkos::parallel_for(
      "kint::ozaki::prepare", Kokkos::TeamPolicy<ExecSpace>(no, Kokkos::AUTO),
      KOKKOS_LAMBDA(const Team &t) {
        const int i = t.league_rank();
        auto elem = [&](int l) -> double {
          return transposed ? A[l + size_t(lda) * i] : A[i + size_t(lda) * l];
        };
        double amax = 0;
        if (i < n_valid)
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(t, k),
              [&](int l, double &m) { m = Kokkos::fmax(m, Kokkos::fabs(elem(l))); },
              Kokkos::Max<double>(amax));
        // |a| 2^e < 2^bits
        const int e = amax > 0 ? bits - 1 - Kokkos::ilogb(amax) : 0;
        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, kp), [&](int l) {
          const int64_t v =
              (i < n_valid && l < k) ? int64_t(Kokkos::trunc(Kokkos::ldexp(elem(l), e))) : 0;
          static_for<N>([&](auto q) {
            res((size_t(q()) * no + i) * kp + l) = int8_t(sym_mod_wide<Moduli<N>::m(q())>(v));
          });
        });
        if (t.team_rank() == 0)
          ex(i) = e;
      });
}

template <int N>
void gemm_impl(const Operand &A, const Operand &B, double alpha, double beta, double *C, int ldc,
               Workspace &ws) {
  const int mp = A.n_outer, np = B.n_outer, kp = A.kp;
  const size_t mn = size_t(mp) * np;
  Workspace::Frame frame(ws);
  auto c32 = ws.take<int32_t>(mn);
  auto r8 = ws.take<int8_t>(size_t(N) * mn);
  for (int q = 0; q < N; ++q) {
    linalg::gemm_i8(mp, np, kp, A.residues.data() + size_t(q) * mp * kp, kp,
                    B.residues.data() + size_t(q) * np * kp, kp, c32.data(), mp);
    reduce_modulus(q, c32, r8, size_t(q) * mn, mn);
  }
  auto ea = A.exponent, eb = B.exponent;
  constexpr InvTable<N> inv_tbl{};
  Kokkos::parallel_for(
      "kint::ozaki::garner", Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>({0, 0}, {B.n, A.n}),
      KOKKOS_LAMBDA(int j, int i) {
        const size_t idx = i + size_t(mp) * j;
        int d[N];
        // symmetric mixed-radix digits: x = d0 + d1 m0 + d2 m0 m1 + ...
        static_for<N>([&](auto l) {
          constexpr int L = l();
          constexpr int M = Moduli<N>::m(L);
          int t = r8(L * mn + idx);
          for (int q = 0; q < L; ++q) {
            t = (t - d[q]) % M;
            if (t < 0)
              t += M;
            t = (t * int(inv_tbl.inv[L][q])) % M;
          }
          if constexpr (L > 0)
            t = t > M - 1 - M / 2 ? t - M : t;
          d[L] = t;
        });
        double x = d[N - 1];
        static_for<N - 1>([&](auto r) {
          constexpr int l = N - 2 - r();
          x = x * double(Moduli<N>::m(l)) + d[l];
        });
        const double v = alpha * Kokkos::ldexp(x, -(ea(i) + eb(j)));
        double *c = C + i + size_t(ldc) * j;
        *c = beta == 0.0 ? v : v + beta * *c;
      });
}

Operand prepare(bool transposed, int n_outer, int k, const double *A, int lda, int nmod, int bits,
                Workspace *ws) {
  if (nmod < 2 || nmod > max_moduli)
    throw std::invalid_argument("kint::ozaki: moduli count out of range");
  if (bits < 1 || bits > 53)
    throw std::invalid_argument("kint::ozaki: bits out of range");
  Operand op;
  op.n = n_outer;
  op.n_outer = pad4(n_outer);
  op.k = k;
  op.kp = pad_k(k);
  op.nmod = nmod;
  op.bits = bits;
  const size_t nres = size_t(nmod) * op.n_outer * op.kp;
  if (ws) {
    op.residues = ws->take<int8_t>(nres);
  } else {
    op.owned = Kokkos::View<int8_t *, MemSpace>(
        Kokkos::view_alloc("kint::ozaki::residues", Kokkos::WithoutInitializing), nres);
    op.residues = decltype(op.residues)(op.owned.data(), nres);
  }
  op.exponent = Kokkos::View<int *, MemSpace>("kint::ozaki::exponent", op.n_outer);
  detail::dispatch_l<max_moduli + 1>(nmod, [&](auto N) {
    if constexpr (N() >= 2)
      prepare_impl<N()>(transposed, n_outer, k, A, lda, bits, op);
  });
  return op;
}

} // namespace

int bits_for(int nmod, int k) {
  double log2M = 0;
  for (int l = 0; l < nmod; ++l)
    log2M += std::log2(double(moduli[l]));
  const int p = int(std::floor((log2M - 1.0 - std::log2(double(std::max(k, 1)))) / 2));
  return std::min(p, 53);
}

Operand prepare_left(linalg::Op ta, int m, int k, const double *A, int lda, int nmod, int bits,
                     Workspace *ws) {
  return prepare(ta == linalg::Op::T, m, k, A, lda, nmod, bits, ws);
}

Operand prepare_right(linalg::Op tb, int k, int n, const double *B, int ldb, int nmod, int bits,
                      Workspace *ws) {
  return prepare(tb == linalg::Op::N, n, k, B, ldb, nmod, bits, ws);
}

size_t operand_bytes(int n_outer, int k, int nmod) {
  return Workspace::bytes_for<int8_t>(size_t(nmod) * pad4(n_outer) * pad_k(k));
}

size_t gemm_bytes(int m, int n, int nmod) {
  const size_t mn = size_t(pad4(m)) * pad4(n);
  return Workspace::bytes_for<int32_t>(mn) + Workspace::bytes_for<int8_t>(nmod * mn);
}

void gemm(const Operand &A, const Operand &B, double alpha, double beta, double *C, int ldc,
          Workspace *ws) {
  if (A.kp != B.kp || A.nmod != B.nmod)
    throw std::invalid_argument("kint::ozaki: operands do not match");
  Workspace local;
  if (!ws) {
    local = Workspace(gemm_bytes(A.n, B.n, A.nmod));
    ws = &local;
  }
  detail::dispatch_l<max_moduli + 1>(A.nmod, [&](auto N) {
    if constexpr (N() >= 2)
      gemm_impl<N()>(A, B, alpha, beta, C, ldc, *ws);
  });
}

void gemm(linalg::Op ta, linalg::Op tb, int m, int n, int k, double alpha, const double *A, int lda,
          const double *B, int ldb, double beta, double *C, int ldc, int nmod, Workspace *ws) {
  const int bits = bits_for(nmod, k);
  Workspace local;
  if (!ws) {
    local =
        Workspace(operand_bytes(m, k, nmod) + operand_bytes(n, k, nmod) + gemm_bytes(m, n, nmod));
    ws = &local;
  }
  Workspace::Frame frame(*ws);
  auto a = prepare_left(ta, m, k, A, lda, nmod, bits, ws);
  auto b = prepare_right(tb, k, n, B, ldb, nmod, bits, ws);
  gemm(a, b, alpha, beta, C, ldc, ws);
}

} // namespace kint::ozaki

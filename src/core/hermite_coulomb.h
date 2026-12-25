#pragma once
// The Hermite Coulomb integrals R_tuv (the generated recursions of
// kint/generated/rints.h, the largest headers kint has; included only by
// the kernels that need them).
#include "core/kernels_common.h"
#include <kint/generated/rints.h>

namespace kint::detail {

// Fs[n] = (-2 alpha)^n F_n(alpha |PQ|^2), then R_tuv for t+u+v <= L.
// omega2 = omega^2 > 0: the long-range operator erf(omega r) / r, whose R are
// the Coulomb ones at exponent a = sw alpha times sqrt(sw),
// sw = omega^2 / (omega^2 + alpha).
template <int L, typename T, typename TT>
KINT_FN void hermite_coulomb(const TT *boys_table, T alpha, T X, T Y, T Z, T *R,
                             double omega2 = 0.0) {
  T c = T(1);
  if (omega2 > 0.0) {
    using Kokkos::sqrt;
    const T sw = T(omega2) / (T(omega2) + alpha);
    alpha = alpha * sw;
    c = sqrt(sw);
  }
  T Fs[L + 1];
  boys<L, T>(boys_table, alpha * (X * X + Y * Y + Z * Z), Fs);
  const T m2a = T(-2) * alpha;
  Fs[0] *= c;
  T s = m2a * c;
#pragma unroll
  for (int n = 1; n <= L; ++n, s *= m2a)
    Fs[n] *= s;
  if constexpr (is_lanes_v<T>) {
    // the raw vector type, not its wrapper struct: a recursion over
    // thousands of struct temporaries costs the compiler's scalar
    // replacement minutes at high L
    using V = decltype(X.v);
    generated::RInts<L, V>::compute(reinterpret_cast<const V *>(Fs), X.v, Y.v, Z.v,
                                    reinterpret_cast<V *>(R));
  } else {
    generated::RInts<L, T>::compute(Fs, X, Y, Z, R);
  }
}

} // namespace kint::detail

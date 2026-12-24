#pragma once
// Cartesian -> real solid harmonic (r^l Y_lm, m = -l..l) transforms.
#include <kint/core/indexing.h>
#include <kint/generated/solid_harmonics.h>

namespace kint {

KINT_FN constexpr int nbf_shell(int l, bool pure) { return pure ? nsph(l) : ncart(l); }

// Compile-time pure/Cartesian overloads avoid dead-branch warnings when
// callers size their buffers with compile-time nbf_shell(L, PURE).
template <int L, bool PURE, typename In, typename Out>
KINT_FN void to_shell_functions(In &&in, Out &&out) {
  if constexpr (PURE) {
    generated::SphTransform<L>::apply(in, out);
  } else {
#pragma unroll
    for (int k = 0; k < ncart(L); ++k)
      out(k, in(k));
  }
}

template <int L, bool PURE, typename In, typename Out>
KINT_FN void from_shell_functions(In &&in, Out &&out) {
  if constexpr (PURE) {
    generated::SphTransformT<L>::apply(in, out);
  } else {
#pragma unroll
    for (int k = 0; k < ncart(L); ++k)
      out(k, in(k));
  }
}

// out(i, value) for each output function i of the shell, from in(k) over its
// Cartesian components. Cartesian shells pass straight through.
template <int L, typename In, typename Out>
KINT_FN void to_shell_functions(bool pure, In &&in, Out &&out) {
  if (pure) {
    to_shell_functions<L, true>(in, out);
  } else {
    to_shell_functions<L, false>(in, out);
  }
}

// The transpose: out(k, value) for each Cartesian component k of the shell,
// from in(i) over its output functions.
template <int L, typename In, typename Out>
KINT_FN void from_shell_functions(bool pure, In &&in, Out &&out) {
  if (pure) {
    from_shell_functions<L, true>(in, out);
  } else {
    from_shell_functions<L, false>(in, out);
  }
}

} // namespace kint

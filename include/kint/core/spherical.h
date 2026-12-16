#pragma once
// Cartesian -> real solid harmonic (r^l Y_lm, m = -l..l) transforms.
#include <kint/core/indexing.h>
#include <kint/generated/solid_harmonics.h>

namespace kint {

KINT_FN constexpr int nbf_shell(int l, bool pure) { return pure ? nsph(l) : ncart(l); }

// out(i, value) for each output function i of the shell, from in(k) over its
// Cartesian components. Cartesian shells pass straight through.
template <int L, typename In, typename Out>
KINT_FN void to_shell_functions(bool pure, In &&in, Out &&out) {
  if (pure) {
    generated::SphTransform<L>::apply(in, out);
  } else {
#pragma unroll
    for (int k = 0; k < ncart(L); ++k)
      out(k, in(k));
  }
}

// The transpose: out(k, value) for each Cartesian component k of the shell,
// from in(i) over its output functions.
template <int L, typename In, typename Out>
KINT_FN void from_shell_functions(bool pure, In &&in, Out &&out) {
  if (pure) {
    generated::SphTransformT<L>::apply(in, out);
  } else {
#pragma unroll
    for (int k = 0; k < ncart(L); ++k)
      out(k, in(k));
  }
}

} // namespace kint

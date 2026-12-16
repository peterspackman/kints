#pragma once
// Cartesian and Hermite index conventions, shared with codegen/kintgen.py.
//   within degree s: x-power descending then y-power descending
//   cart_index(t,u,v)    = (s-t)(s-t+1)/2 + v
//   hermite_index(t,u,v) = s(s+1)(s+2)/6 + cart_index(t,u,v)
#include <kint/core/config.h>

namespace kint {

KINT_FN constexpr int ncart(int l) { return (l + 1) * (l + 2) / 2; }
KINT_FN constexpr int nsph(int l) { return 2 * l + 1; }
KINT_FN constexpr int nherm(int l) { return (l + 1) * (l + 2) * (l + 3) / 6; }
KINT_FN constexpr int cart_index(int t, int u, int v) {
  return (t + u + v - t) * (t + u + v - t + 1) / 2 + v;
}
KINT_FN constexpr int hermite_index(int t, int u, int v) {
  return nherm(t + u + v - 1) + cart_index(t, u, v);
}

// Powers of the k-th cartesian component of degree l.
struct CartPowers {
  int x, y, z;
};
KINT_FN constexpr CartPowers cart_powers(int l, int k) {
  int i = 0;
  for (int t = l; t >= 0; --t)
    for (int u = l - t; u >= 0; --u, ++i)
      if (i == k)
        return {t, u, l - t - u};
  return {0, 0, 0};
}

} // namespace kint

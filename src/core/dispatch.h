#pragma once
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace kint::detail {

template <int I> using Int = std::integral_constant<int, I>;

// Calls f(Int<l>{}) for the runtime l in [0, N).
template <int N, typename F> void dispatch_l(int l, F &&f) {
  bool hit = [&]<int... Is>(std::integer_sequence<int, Is...>) {
    return ((l == Is ? (f(Int<Is>{}), true) : false) || ...);
  }(std::make_integer_sequence<int, N>{});
  if (!hit)
    throw std::runtime_error("kint: angular momentum beyond compiled range");
}

// Calls f(Int<la>{}, Int<lb>{}) for the runtime class lb <= la < N.
template <int N, typename F> void dispatch_class(int la, int lb, F &&f) {
  dispatch_l<N>(la, [&](auto LA) { dispatch_l<LA() + 1>(lb, [&](auto LB) { f(LA, LB); }); });
}

} // namespace kint::detail

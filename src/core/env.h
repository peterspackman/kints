#pragma once
// Environment switches, read once: KINT_PROFILE (stage timings on stderr)
// and KINT_NO_SIMD (host builds: the scalar kernels instead of the SIMD ones,
// for testing).
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace kint::detail {

inline bool profiling() {
  static const bool on = std::getenv("KINT_PROFILE") != nullptr;
  return on;
}

inline bool host_simd() {
  static const bool on = std::getenv("KINT_NO_SIMD") == nullptr;
  return on;
}

// Timed laps, each closed by lap(name) after a fence; nothing when
// profiling is off.
class Laps {
public:
  Laps() : m_on(profiling()), m_t0(std::chrono::steady_clock::now()) {}
  bool on() const { return m_on; }
  void lap(std::string what) {
    if (!m_on)
      return;
    Kokkos::fence();
    const auto t1 = std::chrono::steady_clock::now();
    m_laps.push_back(
        {std::chrono::duration<double, std::milli>(t1 - m_t0).count(), std::move(what)});
    m_t0 = t1;
  }
  // Restarts the clock without a lap (time not to be counted).
  void skip() {
    if (!m_on)
      return;
    Kokkos::fence();
    m_t0 = std::chrono::steady_clock::now();
  }
  const std::vector<std::pair<double, std::string>> &laps() const { return m_laps; }
  // The total of the named laps from `first`, then the `top` slowest.
  void print(const char *title, size_t first = 0, size_t top = 15) const {
    if (!m_on)
      return;
    std::vector<std::pair<double, std::string>> l(m_laps.begin() + std::min(first, m_laps.size()),
                                                  m_laps.end());
    double total = 0.0;
    for (const auto &x : l)
      total += x.first;
    std::fprintf(stderr, "%s %.2f ms\n", title, total);
    std::sort(l.begin(), l.end(), [](auto &x, auto &y) { return x.first > y.first; });
    for (size_t i = 0; i < l.size() && i < top; ++i)
      std::fprintf(stderr, "  %7.2f ms %s\n", l[i].first, l[i].second.c_str());
  }

private:
  bool m_on;
  std::chrono::steady_clock::time_point m_t0;
  std::vector<std::pair<double, std::string>> m_laps;
};

} // namespace kint::detail

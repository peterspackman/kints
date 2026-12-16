#include "integrals/potential_algo.h"
#include <cstdlib>
#include <string>

namespace kint::detail {

PotAlgo potential_algo_runtime(int la, int lb) {
#ifdef KINT_ALGORITHM_SWEEP
  if (const char *e = std::getenv("KINT_POTENTIAL_ALGO")) {
    const std::string s = e;
    const PotAlgo a = s == "rys" ? PotAlgo::Rys : s == "os" ? PotAlgo::OS : PotAlgo::MD;
    if (potential_compiled(a, la, lb))
      return a;
  }
#endif
  return potential_algo(la, lb);
}

} // namespace kint::detail

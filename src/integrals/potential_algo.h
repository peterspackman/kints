#pragma once
// The potential-integral algorithm of each (la, lb) class (kernels_potential.h).
#include <kint/core/config.h>

namespace kint::detail {

enum class PotAlgo : int { MD = 0, Rys = 1, OS = 2 };

// Fastest per class on the paxlovid def2-QZVP COSX ESP stage, fp32, RTX 4080
// (bench/cosx_bench in a KINT_ALGORITHM_SWEEP build): Obara-Saika up to
// la + lb = 6 (McMurchie-Davidson ties it at 0 and 1 and is slower above;
// Rys is slower below 7), Rys from 7, where the Obara-Saika intermediates
// no longer fit in registers.
// Rys's roots cost more than the Obara-Saika recursion saves until higher
// angular momentum on a GPU; on the host's vector lanes the crossover is low.
KINT_FN constexpr PotAlgo potential_algo(int la, int lb) {
#if !KINT_DEVICE
  return la + lb >= 3 ? PotAlgo::Rys : PotAlgo::OS;
#else
  return la + lb >= 7 ? PotAlgo::Rys : PotAlgo::OS;
#endif
}

KINT_FN constexpr bool potential_compiled(PotAlgo a, int la, int lb) {
#ifdef KINT_ALGORITHM_SWEEP
  return true;
#else
  return a == potential_algo(la, lb);
#endif
}

// The algorithm to run for a class: potential_algo, or in sweep builds the
// one named by KINT_POTENTIAL_ALGO (md, rys, os) where it is compiled.
PotAlgo potential_algo_runtime(int la, int lb);

} // namespace kint::detail

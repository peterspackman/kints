#pragma once
// Builds libcint's atm/bas/env from kint shells, as an independent reference.
#include <kint/basis.h>
extern "C" {
#include <cint.h>
}
#include <vector>

namespace kint::test {

struct CintSystem {
  std::vector<int> atm, bas;
  std::vector<double> env;
  int natm{0}, nbas{0};
  std::vector<int> ao_shells, aux_shells; // libcint shell indices

  // One libcint "atom" per shell centre (charges only matter for nuclear).
  int add_centre(const std::array<double, 3> &r, int Z) {
    const int off = int(env.size());
    env.insert(env.end(), r.begin(), r.end());
    atm.insert(atm.end(), {Z, off, 1 /*point nucleus*/, 0, 0, 0});
    return natm++;
  }

  // libcint multiplies s and p by the Y_00 / Y_1m factor on the Cartesian
  // path; kint does not, so cartesian l <= 1 coefficients get it removed.
  void add_shell(const Shell &s, int atom, bool cart_ref) {
    double fac = 1.0;
    if (cart_ref && s.l == 0)
      fac = 1.0 / 0.282094791773878143;
    if (cart_ref && s.l == 1)
      fac = 1.0 / 0.488602511902919921;
    const int pe = int(env.size());
    env.insert(env.end(), s.exponents.begin(), s.exponents.end());
    const int pc = int(env.size());
    for (double c : s.coefficients)
      env.push_back(c * fac);
    bas.insert(bas.end(), {atom, s.l, int(s.exponents.size()), 1, 0, pe, pc, 0});
    ++nbas;
  }
};

} // namespace kint::test

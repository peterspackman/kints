#pragma once
// Benchmark-side input: basis sets in the Basis Set Exchange's JSON format
// and xyz molecules. Shells are pure with normalised contractions.
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <kint/basis.h>
#include <kint/grid.h>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <string>

namespace kint::bench {

using kint::Atom;

// Directory of <name>.json basis files: $KINT_BASIS_DIR, else
// $OCC_DATA_PATH/basis.
inline std::string basis_dir() {
  if (const char *d = std::getenv("KINT_BASIS_DIR"))
    return d;
  if (const char *d = std::getenv("OCC_DATA_PATH"))
    return std::string(d) + "/basis";
  throw std::runtime_error("set KINT_BASIS_DIR to a directory of BSE JSON basis files");
}

inline int element_number(const std::string &s) {
  static const char *el[] = {"H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne", "Na",
                             "Mg", "Al", "Si", "P",  "S",  "Cl", "Ar", "K",  "Ca", "Sc", "Ti",
                             "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As",
                             "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc", "Ru",
                             "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I",  "Xe"};
  for (int i = 0; i < 54; ++i)
    if (s == el[i])
      return i + 1;
  throw std::runtime_error("unknown element " + s);
}

inline std::vector<Atom> read_xyz(const std::string &path) {
  std::ifstream f(path);
  if (!f)
    throw std::runtime_error("cannot open " + path);
  int n;
  std::string line;
  f >> n;
  std::getline(f, line);
  std::getline(f, line);
  std::vector<Atom> atoms;
  for (int i = 0; i < n; ++i) {
    std::string sym;
    double x, y, z;
    f >> sym >> x >> y >> z;
    // KINT_ANG_PER_BOHR lets a comparison use another code's constant
    static const double b =
        1.0 / (std::getenv("KINT_ANG_PER_BOHR") ? std::atof(std::getenv("KINT_ANG_PER_BOHR"))
                                                : 0.52917721092);
    atoms.push_back({element_number(sym), {x * b, y * b, z * b}});
  }
  return atoms;
}

// sum_ij c_i c_j int r^{2l+2} exp(-(a_i+a_j) r^2) dr = 1 for r^l Y_lm shells
inline void normalise_pure(Shell &s) {
  const int l = s.l;
  double df = 1;
  for (int k = 2 * l + 1; k > 1; k -= 2)
    df *= k;
  auto radial = [&](double a) { // int_0^inf r^{2l+2} e^{-a r^2} dr
    return df / std::pow(2.0, l + 2) / std::pow(a, l + 1) * std::sqrt(M_PI / a);
  };
  for (size_t i = 0; i < s.exponents.size(); ++i)
    s.coefficients[i] /= std::sqrt(radial(2 * s.exponents[i]));
  double norm = 0;
  for (size_t i = 0; i < s.exponents.size(); ++i)
    for (size_t j = 0; j < s.exponents.size(); ++j)
      norm += s.coefficients[i] * s.coefficients[j] * radial(s.exponents[i] + s.exponents[j]);
  for (auto &c : s.coefficients)
    c /= std::sqrt(norm);
}

inline Basis load_basis(const std::string &path, const std::vector<Atom> &atoms) {
  std::ifstream f(path);
  if (!f)
    throw std::runtime_error("cannot open " + path);
  nlohmann::json j;
  f >> j;
  std::vector<Shell> shells;
  for (const auto &a : atoms) {
    const auto &el = j["elements"][std::to_string(a.Z)]["electron_shells"];
    for (const auto &sh : el) {
      std::vector<double> ex;
      for (const auto &e : sh["exponents"])
        ex.push_back(std::stod(e.get<std::string>()));
      const auto &ams = sh["angular_momentum"];
      const auto &cs = sh["coefficients"];
      for (size_t k = 0; k < cs.size(); ++k) {
        const int l = ams.size() == 1 ? ams[0].get<int>() : ams[k].get<int>();
        Shell s{l, a.r, {}, {}};
        for (size_t p = 0; p < ex.size(); ++p) {
          const double c = std::stod(cs[k][p].get<std::string>());
          if (c != 0.0) {
            s.exponents.push_back(ex[p]);
            s.coefficients.push_back(c);
          }
        }
        normalise_pure(s);
        shells.push_back(std::move(s));
      }
    }
  }
  return Basis(std::move(shells), true);
}

} // namespace kint::bench

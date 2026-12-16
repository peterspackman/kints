#include <kint/basis.h>
#include <kint/core/spherical.h>
#include <stdexcept>

namespace kint {

Basis::Basis(std::vector<Shell> shells, bool pure) : m_shells(std::move(shells)), m_pure(pure) {
  const int ns = nshells();
  int nprim = 0;
  for (const auto &s : m_shells) {
    if (s.exponents.size() != s.coefficients.size() || s.exponents.empty())
      throw std::invalid_argument("kint::Basis: exponent/coefficient mismatch");
    if (s.l < 0 || s.l > generated::sph_max_l)
      throw std::invalid_argument("kint::Basis: angular momentum out of range");
    m_first_bf.push_back(m_nbf);
    m_nbf += nbf_shell(s.l, pure);
    m_max_l = std::max(m_max_l, s.l);
    nprim += int(s.exponents.size());
  }

  m_dev.l = Kokkos::View<int *, MemSpace>("kint::basis::l", ns);
  m_dev.nprim = Kokkos::View<int *, MemSpace>("kint::basis::nprim", ns);
  m_dev.first_prim = Kokkos::View<int *, MemSpace>("kint::basis::first_prim", ns);
  m_dev.first_bf = Kokkos::View<int *, MemSpace>("kint::basis::first_bf", ns);
  m_dev.center = Kokkos::View<double *[3], MemSpace>("kint::basis::center", ns);
  m_dev.exponent = Kokkos::View<double *, MemSpace>("kint::basis::exponent", nprim);
  m_dev.coefficient = Kokkos::View<double *, MemSpace>("kint::basis::coefficient", nprim);

  auto l = Kokkos::create_mirror_view(m_dev.l);
  auto np = Kokkos::create_mirror_view(m_dev.nprim);
  auto fp = Kokkos::create_mirror_view(m_dev.first_prim);
  auto fb = Kokkos::create_mirror_view(m_dev.first_bf);
  auto c = Kokkos::create_mirror_view(m_dev.center);
  auto e = Kokkos::create_mirror_view(m_dev.exponent);
  auto k = Kokkos::create_mirror_view(m_dev.coefficient);
  int ip = 0;
  for (int i = 0; i < ns; ++i) {
    const auto &s = m_shells[i];
    l(i) = s.l;
    np(i) = int(s.exponents.size());
    fp(i) = ip;
    fb(i) = m_first_bf[i];
    for (int d = 0; d < 3; ++d)
      c(i, d) = s.center[d];
    for (size_t j = 0; j < s.exponents.size(); ++j, ++ip) {
      e(ip) = s.exponents[j];
      k(ip) = s.coefficients[j];
    }
  }
  Kokkos::deep_copy(m_dev.l, l);
  Kokkos::deep_copy(m_dev.nprim, np);
  Kokkos::deep_copy(m_dev.first_prim, fp);
  Kokkos::deep_copy(m_dev.first_bf, fb);
  Kokkos::deep_copy(m_dev.center, c);
  Kokkos::deep_copy(m_dev.exponent, e);
  Kokkos::deep_copy(m_dev.coefficient, k);
}

} // namespace kint

#include "core/dispatch.h"
#include "integrals/integral_plan.h"
#include <algorithm>
#include <stdexcept>

namespace kint {

ClassPairs ClassPairs::build(const Basis &b) {
  const auto &sh = b.shells();
  std::vector<std::vector<int>> buckets((b.max_l() + 1) * (b.max_l() + 1));
  for (int i = 0; i < b.nshells(); ++i)
    for (int j = 0; j <= i; ++j) {
      int s0 = i, s1 = j;
      if (sh[s0].l < sh[s1].l)
        std::swap(s0, s1);
      auto &bk = buckets[sh[s0].l * (b.max_l() + 1) + sh[s1].l];
      bk.push_back(s0);
      bk.push_back(s1);
    }
  ClassPairs cp;
  for (int la = 0; la <= b.max_l(); ++la)
    for (int lb = 0; lb <= la; ++lb) {
      const auto &bk = buckets[la * (b.max_l() + 1) + lb];
      if (bk.empty())
        continue;
      PairList d("kint::pairs", bk.size() / 2);
      auto h = Kokkos::create_mirror_view(d);
      for (size_t k = 0; k < bk.size() / 2; ++k) {
        h(k, 0) = bk[2 * k];
        h(k, 1) = bk[2 * k + 1];
      }
      Kokkos::deep_copy(d, h);
      cp.classes.push_back({la, lb});
      cp.pairs.push_back(d);
    }
  return cp;
}

std::vector<ShellList> shells_by_l(const Basis &b) {
  std::vector<std::vector<int>> by(b.max_l() + 1);
  for (int i = 0; i < b.nshells(); ++i)
    by[b.shells()[i].l].push_back(i);
  std::vector<ShellList> out;
  for (const auto &v : by) {
    ShellList d("kint::shells", v.size());
    auto h = Kokkos::create_mirror_view(d);
    for (size_t k = 0; k < v.size(); ++k)
      h(k) = v[k];
    Kokkos::deep_copy(d, h);
    out.push_back(d);
  }
  return out;
}

IntegralPlan::IntegralPlan(const Basis &ao) : m_impl(std::make_unique<Impl>()) {
  if (ao.max_l() > max_l_ao)
    throw std::runtime_error("kint: AO angular momentum beyond compiled range");
  m_impl->ao = ao;
  m_impl->boys = BoysTable::instance();
  m_impl->pairs = ClassPairs::build(ao);
}
IntegralPlan::~IntegralPlan() = default;
IntegralPlan::IntegralPlan(IntegralPlan &&) noexcept = default;
IntegralPlan &IntegralPlan::operator=(IntegralPlan &&) noexcept = default;
const Basis &IntegralPlan::basis() const { return m_impl->ao; }

namespace {

Matrix one_electron(int op, const IntegralPlan::Impl &im,
                    Kokkos::View<const double *[4], MemSpace> charges) {
  const int n = im.ao.nbf();
  Matrix out("kint::one_electron", n, n);
  for (size_t c = 0; c < im.pairs.classes.size(); ++c) {
    const auto [la, lb] = im.pairs.classes[c];
    detail::dispatch_class<max_l_ao + 1>(la, lb, [&](auto LA, auto LB) {
      if (op == 0)
        detail::launch_one_electron<LA(), LB(), 0>(im.ao, im.pairs.pairs[c], charges, im.boys, out);
      else if (op == 1)
        detail::launch_one_electron<LA(), LB(), 1>(im.ao, im.pairs.pairs[c], charges, im.boys, out);
      else
        detail::launch_one_electron<LA(), LB(), 2>(im.ao, im.pairs.pairs[c], charges, im.boys, out);
    });
  }
  Kokkos::fence();
  return out;
}

} // namespace

Matrix IntegralPlan::overlap() const { return one_electron(0, *m_impl, {}); }
Matrix IntegralPlan::kinetic() const { return one_electron(1, *m_impl, {}); }
Matrix IntegralPlan::nuclear(const std::vector<PointCharge> &charges) const {
  Kokkos::View<double *[4], MemSpace> d("kint::charges", charges.size());
  auto h = Kokkos::create_mirror_view(d);
  for (size_t i = 0; i < charges.size(); ++i) {
    h(i, 0) = charges[i].q;
    for (int k = 0; k < 3; ++k)
      h(i, k + 1) = charges[i].r[k];
  }
  Kokkos::deep_copy(d, h);
  return one_electron(2, *m_impl, d);
}

Tensor3 IntegralPlan::multipole(int order, const std::array<double, 3> &origin) const {
  if (order < 0 || order > 4)
    throw std::runtime_error("kint: multipole order must be 0..4");
  const int n = m_impl->ao.nbf(), ncomp = (order + 1) * (order + 2) * (order + 3) / 6;
  Tensor3 out("kint::multipole", n, n, ncomp);
  multipole(order, origin, out);
  return out;
}

void IntegralPlan::multipole(int order, const std::array<double, 3> &origin, Tensor3 out) const {
  if (order < 0 || order > 4)
    throw std::runtime_error("kint: multipole order must be 0..4");
  const auto &im = *m_impl;
  const int n = im.ao.nbf(), ncomp = (order + 1) * (order + 2) * (order + 3) / 6;
  if (out.extent(0) != size_t(n) || out.extent(1) != size_t(n) || out.extent(2) != size_t(ncomp))
    throw std::invalid_argument("kint::multipole: output shape");
  for (size_t c = 0; c < im.pairs.classes.size(); ++c) {
    const auto [la, lb] = im.pairs.classes[c];
    detail::dispatch_class<max_l_ao + 1>(la, lb, [&](auto LA, auto LB) {
      detail::launch_multipole<LA(), LB()>(im.ao, im.pairs.pairs[c], origin.data(), ncomp, out);
    });
  }
  Kokkos::fence();
}

Matrix IntegralPlan::coulomb_2c(const Basis &aux, double omega) {
  if (aux.max_l() > max_l_aux)
    throw std::runtime_error("kint: aux angular momentum beyond compiled range");
  const auto &boys = BoysTable::instance();
  const auto cp = ClassPairs::build(aux);
  Matrix out("kint::coulomb_2c", aux.nbf(), aux.nbf());
  for (size_t c = 0; c < cp.classes.size(); ++c) {
    const auto [lp, lq] = cp.classes[c];
    detail::dispatch_class<max_l_aux + 1>(lp, lq, [&](auto LP, auto LQ) {
      detail::launch_coulomb_2c<LP(), LQ()>(aux, cp.pairs[c], boys, out, omega * omega);
    });
  }
  Kokkos::fence();
  return out;
}

Tensor3 IntegralPlan::coulomb_3c(const Basis &aux, double omega) const {
  if (aux.max_l() > max_l_aux)
    throw std::runtime_error("kint: aux angular momentum beyond compiled range");
  Tensor3 out("kint::coulomb_3c", m_impl->ao.nbf(), m_impl->ao.nbf(), aux.nbf());
  coulomb_3c(aux, out, omega);
  return out;
}

void IntegralPlan::coulomb_3c(const Basis &aux, Tensor3 out, double omega) const {
  if (aux.max_l() > max_l_aux)
    throw std::runtime_error("kint: aux angular momentum beyond compiled range");
  const auto &im = *m_impl;
  if (out.extent(0) != size_t(im.ao.nbf()) || out.extent(1) != size_t(im.ao.nbf()) ||
      out.extent(2) != size_t(aux.nbf()))
    throw std::invalid_argument("kint::coulomb_3c: output shape");
  const auto by_l = shells_by_l(aux);
  for (int lc = 0; lc <= aux.max_l(); ++lc) {
    if (by_l[lc].extent(0) == 0)
      continue;
    detail::coulomb_3c(lc, im.ao, aux, im.pairs, by_l[lc], im.boys, {out, {}, 0, omega * omega});
  }
  Kokkos::fence();
}

namespace detail {

void coulomb_3c(int lc, const Basis &ao, const Basis &aux, const ClassPairs &cp,
                const ShellList &aux_shells, const BoysTable &boys, Out3c out) {
  for (size_t c = 0; c < cp.classes.size(); ++c) {
    const auto [la, lb] = cp.classes[c];
    const auto offsets = cp.offsets.empty()
                             ? Kokkos::View<const int64_t *, MemSpace>()
                             : Kokkos::View<const int64_t *, MemSpace>(cp.offsets[c]);
    dispatch_l<max_l_aux + 1>(lc, [&](auto LC) {
      dispatch_class<max_l_ao + 1>(la, lb, [&](auto LA, auto LB) {
        launch_coulomb_3c<LC(), LA(), LB()>(ao, aux, cp.pairs[c], offsets, aux_shells, boys, out);
      });
    });
  }
}

} // namespace detail

} // namespace kint

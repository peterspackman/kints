#include "core/dispatch.h"
#include "core/gpu_schedule.h"
#include "integrals/integral_plan.h"
#include <algorithm>
#include <kint/core/indexing.h>
#include <stdexcept>

namespace kint {

ClassPairs ClassPairs::build(const Basis &b, bool with_bra_prims) {
  const auto &sh = b.shells();
  const int nl = b.max_l() + 1;
  std::vector<std::vector<std::array<int, 3>>> buckets(nl * nl);
  for (int i = 0; i < b.nshells(); ++i)
    for (int j = 0; j <= i; ++j) {
      int s0 = i, s1 = j;
      if (sh[s0].l < sh[s1].l)
        std::swap(s0, s1);
      const int nsurv = with_bra_prims ? detail::count_surviving_prims(sh[s0], sh[s1]) : 0;
      buckets[sh[s0].l * nl + sh[s1].l].push_back({nsurv, s0, s1});
    }
  ClassPairs cp;
  for (int la = 0; la < nl; ++la)
    for (int lb = 0; lb <= la; ++lb) {
      auto &bk = buckets[la * nl + lb];
      if (bk.empty())
        continue;
      if (with_bra_prims)
        std::sort(bk.begin(), bk.end());
      const size_t n = bk.size();
      PairList d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::pairs"), n);
      auto h = Kokkos::create_mirror_view(d);
      for (size_t k = 0; k < n; ++k) {
        h(k, 0) = bk[k][1];
        h(k, 1) = bk[k][2];
      }
      Kokkos::deep_copy(d, h);
      cp.classes.push_back({la, lb});
      cp.pairs.push_back(d);
      if (with_bra_prims) {
        Kokkos::View<int *, MemSpace> poff;
        Kokkos::View<double *[12], MemSpace> pdata;
        detail::build_bra_prims_class(b, bk, poff, pdata);
        cp.prim_off.push_back(poff);
        cp.prim_data.push_back(pdata);
      }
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
  m_impl->pairs = ClassPairs::build(ao, device_build);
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
#if KINT_DEVICE
  const auto &streams = detail::gpu_streams();
  std::vector<detail::GpuTask> tasks;
  tasks.reserve(im.pairs.classes.size());
  for (size_t c = 0; c < im.pairs.classes.size(); ++c) {
    const auto [la, lb] = im.pairs.classes[c];
    const double cost = double(im.pairs.pairs[c].extent(0)) * ncart(la) * ncart(lb) * (la + lb + 1);
    tasks.push_back({int(c), cost, 0});
  }
  const auto sched = detail::schedule_lpt(std::move(tasks), int(streams.size()));
  ExecSpace().fence();
  for (const auto &t : sched) {
    const size_t c = size_t(t.id);
    const auto [la, lb] = im.pairs.classes[c];
    const auto &sp = streams[t.stream];
    detail::dispatch_class<max_l_ao + 1>(la, lb, [&](auto LA, auto LB) {
      if (op == 0)
        detail::launch_one_electron<LA(), LB(), 0>(im.ao, im.pairs.pairs[c], charges, im.boys, out,
                                                   sp);
      else if (op == 1)
        detail::launch_one_electron<LA(), LB(), 1>(im.ao, im.pairs.pairs[c], charges, im.boys, out,
                                                   sp);
      else
        detail::launch_one_electron<LA(), LB(), 2>(im.ao, im.pairs.pairs[c], charges, im.boys, out,
                                                   sp);
    });
  }
  detail::fence_streams(streams, int(sched.size()));
#else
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
#endif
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
#if KINT_DEVICE
  const auto &streams = detail::gpu_streams();
  std::vector<detail::GpuTask> tasks;
  tasks.reserve(im.pairs.classes.size());
  for (size_t c = 0; c < im.pairs.classes.size(); ++c) {
    const auto [la, lb] = im.pairs.classes[c];
    const double cost = double(im.pairs.pairs[c].extent(0)) * ncart(la) * ncart(lb) * (la + lb + 1);
    tasks.push_back({int(c), cost, 0});
  }
  const auto sched = detail::schedule_lpt(std::move(tasks), int(streams.size()));
  ExecSpace().fence();
  for (const auto &t : sched) {
    const size_t c = size_t(t.id);
    const auto [la, lb] = im.pairs.classes[c];
    detail::dispatch_class<max_l_ao + 1>(la, lb, [&](auto LA, auto LB) {
      detail::launch_multipole<LA(), LB()>(im.ao, im.pairs.pairs[c], origin.data(), ncomp, out,
                                           streams[t.stream]);
    });
  }
  detail::fence_streams(streams, int(sched.size()));
#else
  for (size_t c = 0; c < im.pairs.classes.size(); ++c) {
    const auto [la, lb] = im.pairs.classes[c];
    detail::dispatch_class<max_l_ao + 1>(la, lb, [&](auto LA, auto LB) {
      detail::launch_multipole<LA(), LB()>(im.ao, im.pairs.pairs[c], origin.data(), ncomp, out);
    });
  }
  Kokkos::fence();
#endif
}

Matrix IntegralPlan::coulomb_2c(const Basis &aux, double omega) {
  if (aux.max_l() > max_l_aux)
    throw std::runtime_error("kint: aux angular momentum beyond compiled range");
  const auto &boys = BoysTable::instance();
  const auto cp = ClassPairs::build(aux);
  Matrix out(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::coulomb_2c"), aux.nbf(),
             aux.nbf());
#if KINT_DEVICE
  const auto &streams = detail::gpu_streams();
  std::vector<detail::GpuTask> tasks;
  tasks.reserve(cp.classes.size());
  for (size_t c = 0; c < cp.classes.size(); ++c) {
    const auto [lp, lq] = cp.classes[c];
    const double cost = double(cp.pairs[c].extent(0)) * ncart(lp) * ncart(lq) * (lp + lq + 1);
    tasks.push_back({int(c), cost, 0});
  }
  const auto sched = detail::schedule_lpt(std::move(tasks), int(streams.size()));
  ExecSpace().fence();
  for (const auto &t : sched) {
    const size_t c = size_t(t.id);
    const auto [lp, lq] = cp.classes[c];
    detail::dispatch_class<max_l_aux + 1>(lp, lq, [&](auto LP, auto LQ) {
      detail::launch_coulomb_2c<LP(), LQ()>(aux, cp.pairs[c], boys, out, omega * omega,
                                            streams[t.stream]);
    });
  }
  detail::fence_streams(streams, int(sched.size()));
#else
  for (size_t c = 0; c < cp.classes.size(); ++c) {
    const auto [lp, lq] = cp.classes[c];
    detail::dispatch_class<max_l_aux + 1>(lp, lq, [&](auto LP, auto LQ) {
      detail::launch_coulomb_2c<LP(), LQ()>(aux, cp.pairs[c], boys, out, omega * omega);
    });
  }
  Kokkos::fence();
#endif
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
  detail::coulomb_3c_all(im.ao, aux, im.pairs, by_l, im.boys, {out, {}, 0, omega * omega, {}, {}, {}});
}

namespace detail {

void coulomb_3c(int lc, const Basis &ao, const Basis &aux, const ClassPairs &cp,
                const ShellList &aux_shells, const BoysTable &boys, Out3c out) {
  for (size_t c = 0; c < cp.classes.size(); ++c) {
    const auto [la, lb] = cp.classes[c];
    const auto offsets = cp.offsets.empty()
                             ? Kokkos::View<const int64_t *, MemSpace>()
                             : Kokkos::View<const int64_t *, MemSpace>(cp.offsets[c]);
    Out3c co = out;
    if (c < cp.prim_off.size()) {
      co.prim_off = cp.prim_off[c];
      co.prim_data = cp.prim_data[c];
    }
    dispatch_l<max_l_aux + 1>(lc, [&](auto LC) {
      dispatch_class<max_l_ao + 1>(la, lb, [&](auto LA, auto LB) {
        launch_coulomb_3c<LC(), LA(), LB()>(ao, aux, cp.pairs[c], offsets, aux_shells, boys, co);
      });
    });
  }
}

void coulomb_3c_all(const Basis &ao, const Basis &aux, const ClassPairs &cp,
                    const std::vector<ShellList> &by_l, const BoysTable &boys, Out3c out) {
#if KINT_DEVICE
  const auto &streams = gpu_streams();
  struct Item {
    int lc;
    size_t c;
  };
  std::vector<Item> items;
  std::vector<GpuTask> tasks;
  for (int lc = 0; lc < int(by_l.size()); ++lc) {
    const size_t naux_l = by_l[lc].extent(0);
    if (naux_l == 0)
      continue;
    for (size_t c = 0; c < cp.classes.size(); ++c) {
      const size_t npairs = cp.pairs[c].extent(0);
      if (npairs == 0)
        continue;
      const auto [la, lb] = cp.classes[c];
      const double avg_p = (c < cp.prim_data.size() && npairs > 0)
                               ? double(cp.prim_data[c].extent(0)) / double(npairs)
                               : 1.0;
      const double cost = double(npairs) * double(naux_l) * avg_p * ncart(la) * ncart(lb) *
                          ncart(lc) * (la + lb + lc + 1);
      tasks.push_back({int(items.size()), cost, 0});
      items.push_back({lc, c});
    }
  }
  const auto sched = schedule_lpt(std::move(tasks), int(streams.size()));
  ExecSpace().fence();
  for (const auto &t : sched) {
    const auto [lc, c] = items[t.id];
    const auto [la, lb] = cp.classes[c];
    const auto offsets = cp.offsets.empty()
                             ? Kokkos::View<const int64_t *, MemSpace>()
                             : Kokkos::View<const int64_t *, MemSpace>(cp.offsets[c]);
    Out3c co = out;
    co.space = streams[t.stream];
    if (c < cp.prim_off.size()) {
      co.prim_off = cp.prim_off[c];
      co.prim_data = cp.prim_data[c];
    }
    dispatch_l<max_l_aux + 1>(lc, [&](auto LC) {
      dispatch_class<max_l_ao + 1>(la, lb, [&](auto LA, auto LB) {
        launch_coulomb_3c<LC(), LA(), LB()>(ao, aux, cp.pairs[c], offsets, by_l[lc], boys, co);
      });
    });
  }
  fence_streams(streams, int(sched.size()));
#else
  for (int lc = 0; lc < int(by_l.size()); ++lc)
    if (by_l[lc].extent(0) > 0)
      coulomb_3c(lc, ao, aux, cp, by_l[lc], boys, out);
  Kokkos::fence();
#endif
}

} // namespace detail

} // namespace kint

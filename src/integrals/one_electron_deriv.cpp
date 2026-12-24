#include "integrals/one_electron_deriv.h"
#include "core/dispatch.h"
#include "core/gpu_schedule.h"
#include <kint/core/indexing.h>
#include <kint/core/rys.h>
#include <kint/integrals.h>
#include <stdexcept>

namespace kint {

namespace {

Kokkos::View<double *[4], MemSpace> upload_charges(const std::vector<PointCharge> &charges) {
  Kokkos::View<double *[4], MemSpace> q("kint::1e::charges", charges.size());
  auto h = Kokkos::create_mirror_view(q);
  for (size_t c = 0; c < charges.size(); ++c) {
    h(c, 0) = charges[c].q;
    for (int d = 0; d < 3; ++d)
      h(c, d + 1) = charges[c].r[d];
  }
  Kokkos::deep_copy(q, h);
  return q;
}

Kokkos::View<int *, MemSpace> upload_ints(const std::vector<int> &v, const char *name) {
  Kokkos::View<int *, MemSpace> d(name, v.size());
  auto h = Kokkos::create_mirror_view(d);
  for (size_t i = 0; i < v.size(); ++i)
    h(i) = v[i];
  Kokkos::deep_copy(d, h);
  return d;
}

Tensor3 run_nabla(const IntegralPlan::Impl &im, int op,
                  const std::vector<PointCharge> &charges) {
  const int n = im.ao.nbf();
  Tensor3 out("kint::1e::nabla", n, n, 3);
  const auto q = upload_charges(charges);
  detail::OneElectronNablaLaunch g{
      im.ao.device(), q, RysTable::instance().data.data(), out, op, im.ao.pure()};
#if KINT_DEVICE
  const auto &streams = detail::gpu_streams();
  std::vector<detail::GpuTask> tasks;
  tasks.reserve(im.pairs.classes.size());
  for (size_t c = 0; c < im.pairs.classes.size(); ++c) {
    const auto [la, lb] = im.pairs.classes[c];
    const double cost = double(im.pairs.pairs[c].extent(0)) * ncart(la) * ncart(lb) * (la + lb + 2);
    tasks.push_back({int(c), cost, 0});
  }
  const auto sched = detail::schedule_lpt(std::move(tasks), int(streams.size()));
  ExecSpace().fence();
  for (const auto &t : sched) {
    const size_t c = size_t(t.id);
    const auto [la, lb] = im.pairs.classes[c];
    detail::dispatch_class<max_l_ao + 1>(la, lb, [&](auto LA, auto LB) {
      detail::launch_one_electron_nabla<LA(), LB()>(g, im.pairs.pairs[c], streams[t.stream]);
    });
  }
  detail::fence_streams(streams, int(sched.size()));
#else
  for (size_t c = 0; c < im.pairs.classes.size(); ++c) {
    const auto [la, lb] = im.pairs.classes[c];
    detail::dispatch_class<max_l_ao + 1>(la, lb, [&](auto LA, auto LB) {
      detail::launch_one_electron_nabla<LA(), LB()>(g, im.pairs.pairs[c]);
    });
  }
  Kokkos::fence();
#endif
  return out;
}

} // namespace

Tensor3 IntegralPlan::overlap_nabla() const { return run_nabla(*m_impl, 0, {}); }
Tensor3 IntegralPlan::kinetic_nabla() const { return run_nabla(*m_impl, 1, {}); }
Tensor3 IntegralPlan::nuclear_nabla(const std::vector<PointCharge> &charges) const {
  return run_nabla(*m_impl, 2, charges);
}

Tensor3 IntegralPlan::multipole_nabla(int order, const std::array<double, 3> &origin) const {
  if (order != 1 && order != 2)
    throw std::invalid_argument("kint::multipole_nabla: order must be 1 (dipole) or 2 (quadrupole)");
  const auto &im = *m_impl;
  const int n = im.ao.nbf(), ncomp = order == 1 ? 3 : 6;
  Tensor3 out("kint::1e::multipole_nabla", n, n, ncomp * 3);
  detail::MultipoleNablaLaunch g{
      im.ao.device(), out, {origin[0], origin[1], origin[2]}, order, im.ao.pure()};
#if KINT_DEVICE
  const auto &streams = detail::gpu_streams();
  std::vector<detail::GpuTask> tasks;
  for (size_t c = 0; c < im.pairs.classes.size(); ++c) {
    const auto [la, lb] = im.pairs.classes[c];
    tasks.push_back({int(c), double(im.pairs.pairs[c].extent(0)) * ncart(la) * ncart(lb), 0});
  }
  const auto sched = detail::schedule_lpt(std::move(tasks), int(streams.size()));
  ExecSpace().fence();
  for (const auto &t : sched) {
    const size_t c = size_t(t.id);
    const auto [la, lb] = im.pairs.classes[c];
    detail::dispatch_class<max_l_ao + 1>(la, lb, [&](auto LA, auto LB) {
      detail::launch_multipole_nabla<LA(), LB()>(g, im.pairs.pairs[c], streams[t.stream]);
    });
  }
  detail::fence_streams(streams, int(sched.size()));
#else
  for (size_t c = 0; c < im.pairs.classes.size(); ++c) {
    const auto [la, lb] = im.pairs.classes[c];
    detail::dispatch_class<max_l_ao + 1>(la, lb, [&](auto LA, auto LB) {
      detail::launch_multipole_nabla<LA(), LB()>(g, im.pairs.pairs[c]);
    });
  }
  Kokkos::fence();
#endif
  return out;
}

Matrix IntegralPlan::one_electron_hessian(const Matrix &P, const Matrix &Q,
                                          const std::vector<PointCharge> &charges,
                                          const std::vector<int> &shell_atom,
                                          const std::vector<int> &charge_atom, int natom,
                                          bool include_st) const {
  const auto &im = *m_impl;
  const int n = im.ao.nbf();
  if (P.extent(0) != size_t(n) || P.extent(1) != size_t(n))
    throw std::invalid_argument("kint::one_electron_hessian: P shape");
  if (include_st && (Q.extent(0) != size_t(n) || Q.extent(1) != size_t(n)))
    throw std::invalid_argument("kint::one_electron_hessian: Q shape");
  if (int(shell_atom.size()) != im.ao.nshells() || charge_atom.size() != charges.size())
    throw std::invalid_argument("kint::one_electron_hessian: atom map size");
  Matrix H("kint::1e::hess", 3 * natom, 3 * natom);
  const auto sa = upload_ints(shell_atom, "kint::1e::sh_atom");
  const auto ca = upload_ints(charge_atom, "kint::1e::q_atom");
  const auto q = upload_charges(charges);
  detail::OneElectronHessLaunch g{im.ao.device(),
                                  sa,
                                  q,
                                  ca,
                                  RysTable::instance().data.data(),
                                  P.data(),
                                  include_st ? Q.data() : nullptr,
                                  H,
                                  n,
                                  im.ao.pure(),
                                  include_st};
  for (size_t c = 0; c < im.pairs.classes.size(); ++c) {
    const auto [la, lb] = im.pairs.classes[c];
    detail::dispatch_class<max_l_ao + 1>(la, lb, [&](auto LA, auto LB) {
      detail::launch_one_electron_hess<LA(), LB()>(g, im.pairs.pairs[c]);
    });
  }
  Kokkos::fence();
  return H;
}

Matrix IntegralPlan::point_charge_potentials(const std::vector<Matrix> &D,
                                             const std::vector<std::array<double, 3>> &points) const {
  const auto &im = *m_impl;
  const int n = im.ao.nbf(), nd = int(D.size()), npts = int(points.size());
  Matrix V("kint::1e::pc_pot", npts, nd);
  if (nd == 0 || npts == 0)
    return V;
  const size_t nn = size_t(n) * n;
  Kokkos::View<double *, MemSpace> Dall(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::1e::pc_Dall"), nn * nd);
  for (int id = 0; id < nd; ++id) {
    if (D[id].extent(0) != size_t(n) || D[id].extent(1) != size_t(n))
      throw std::invalid_argument("kint::point_charge_potentials: D shape");
    Kokkos::deep_copy(
        Kokkos::subview(Dall, std::make_pair(size_t(id) * nn, size_t(id + 1) * nn)),
        Kokkos::View<const double *, MemSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
            D[id].data(), nn));
  }
  Kokkos::View<double *[3], MemSpace> pts("kint::1e::pc_pts", npts);
  {
    auto h = Kokkos::create_mirror_view(pts);
    for (int k = 0; k < npts; ++k)
      for (int d = 0; d < 3; ++d)
        h(k, d) = points[k][d];
    Kokkos::deep_copy(pts, h);
  }
  detail::PointChargePotLaunch g{
      im.ao.device(), pts, RysTable::instance().data.data(), Dall, V, n, nd, im.ao.pure()};
  for (size_t c = 0; c < im.pairs.classes.size(); ++c) {
    const auto [la, lb] = im.pairs.classes[c];
    detail::dispatch_class<max_l_ao + 1>(la, lb, [&](auto LA, auto LB) {
      detail::launch_point_charge_pot<LA(), LB()>(g, im.pairs.pairs[c]);
    });
  }
  Kokkos::fence();
  return V;
}

Tensor3 IntegralPlan::point_charge_matrices(
    const Matrix &Q, const std::vector<std::array<double, 3>> &points) const {
  const auto &im = *m_impl;
  const int n = im.ao.nbf(), npts = int(points.size()), nv = int(Q.extent(1));
  if (int(Q.extent(0)) != npts)
    throw std::invalid_argument("kint::point_charge_matrices: Q row count != points.size()");
  Tensor3 out("kint::1e::pc_mats", n, n, nv);
  if (npts == 0 || nv == 0)
    return out;
  Kokkos::View<double *[3], MemSpace> pts("kint::1e::pc_pts", npts);
  {
    auto h = Kokkos::create_mirror_view(pts);
    for (int k = 0; k < npts; ++k)
      for (int d = 0; d < 3; ++d)
        h(k, d) = points[k][d];
    Kokkos::deep_copy(pts, h);
  }
  detail::PointChargeMatsLaunch g{
      im.ao.device(), pts, RysTable::instance().data.data(), Q, out, nv, im.ao.pure()};
  for (size_t c = 0; c < im.pairs.classes.size(); ++c) {
    const auto [la, lb] = im.pairs.classes[c];
    detail::dispatch_class<max_l_ao + 1>(la, lb, [&](auto LA, auto LB) {
      detail::launch_point_charge_mats<LA(), LB()>(g, im.pairs.pairs[c]);
    });
  }
  Kokkos::fence();
  return out;
}

Matrix IntegralPlan::point_charge_potential_derivatives(
    const Matrix &D, const std::vector<std::array<double, 3>> &points,
    const std::vector<int> &shell_atom, const std::vector<int> &owner, int natom) const {
  const auto &im = *m_impl;
  const int n = im.ao.nbf(), npts = int(points.size());
  if (D.extent(0) != size_t(n) || D.extent(1) != size_t(n))
    throw std::invalid_argument("kint::point_charge_potential_derivatives: D shape");
  if (int(shell_atom.size()) != im.ao.nshells() || owner.size() != points.size())
    throw std::invalid_argument("kint::point_charge_potential_derivatives: atom map size");
  Matrix G("kint::1e::pc_pot_deriv", 3 * natom, npts);
  if (npts == 0)
    return G;
  Kokkos::View<double *[3], MemSpace> pts("kint::1e::pc_pts", npts);
  {
    auto h = Kokkos::create_mirror_view(pts);
    for (int k = 0; k < npts; ++k)
      for (int d = 0; d < 3; ++d)
        h(k, d) = points[k][d];
    Kokkos::deep_copy(pts, h);
  }
  const auto sa = upload_ints(shell_atom, "kint::1e::sh_atom");
  const auto ow = upload_ints(owner, "kint::1e::owner");
  detail::PointChargePotDerivLaunch g{
      im.ao.device(), sa, pts, ow, RysTable::instance().data.data(), D.data(), G, n, im.ao.pure()};
  for (size_t c = 0; c < im.pairs.classes.size(); ++c) {
    const auto [la, lb] = im.pairs.classes[c];
    detail::dispatch_class<max_l_ao + 1>(la, lb, [&](auto LA, auto LB) {
      detail::launch_point_charge_pot_deriv<LA(), LB()>(g, im.pairs.pairs[c]);
    });
  }
  Kokkos::fence();
  return G;
}

Tensor3 IntegralPlan::point_charge_derivative_matrices(const std::vector<PointCharge> &charges,
                                                       const std::vector<int> &shell_atom,
                                                       const std::vector<int> &owner,
                                                       int natom) const {
  const auto &im = *m_impl;
  const int n = im.ao.nbf();
  if (int(shell_atom.size()) != im.ao.nshells() || owner.size() != charges.size())
    throw std::invalid_argument("kint::point_charge_derivative_matrices: atom map size");
  Tensor3 out("kint::1e::pc_deriv_mats", n, n, 3 * natom);
  if (charges.empty())
    return out;
  const auto sa = upload_ints(shell_atom, "kint::1e::sh_atom");
  const auto ow = upload_ints(owner, "kint::1e::owner");
  const auto q = upload_charges(charges);
  detail::PointChargeDerivMatsLaunch g{
      im.ao.device(), sa, q, ow, RysTable::instance().data.data(), out, im.ao.pure()};
  for (size_t c = 0; c < im.pairs.classes.size(); ++c) {
    const auto [la, lb] = im.pairs.classes[c];
    detail::dispatch_class<max_l_ao + 1>(la, lb, [&](auto LA, auto LB) {
      detail::launch_point_charge_deriv_mats<LA(), LB()>(g, im.pairs.pairs[c]);
    });
  }
  Kokkos::fence();
  return out;
}

} // namespace kint

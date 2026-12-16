#include "core/dispatch.h"
#include "integrals/integral_plan.h"
#include <algorithm>
#include <kint/core/simd.h>
#include <numeric>
#include <stdexcept>

// The two- and three-centre Coulomb gradients on host backends: every class
// (AO pairs against SIMD chunks of aux shells) as jobs of one dynamic host
// launch (kernels_grad_3c.h).
namespace kint {

Matrix IntegralPlan::coulomb_2c_gradient(const Basis &aux, const Matrix &G, double, double omega) {
  if (aux.max_l() > max_l_aux)
    throw std::runtime_error("kint: aux angular momentum beyond compiled range");
  const int na = aux.nbf(), nsh = aux.nshells();
  if (G.extent(0) != size_t(na) || G.extent(1) != size_t(na))
    throw std::invalid_argument("kint::coulomb_2c_gradient: G shape");
  const int nt = Kokkos::DefaultHostExecutionSpace::impl_max_hardware_threads();
  std::vector<double> buf(size_t(nt) * nsh * 3, 0.0);
  detail::Grad3cLaunch g{G.data(), na, na, buf.data(), 0, nsh, omega * omega};
  const auto by_l = shells_by_l(aux);
  const auto &boys = BoysTable::instance();
  std::vector<detail::AuxChunks> chunks(by_l.size());
  for (size_t l = 0; l < by_l.size(); ++l)
    if (by_l[l].extent(0))
      chunks[l] = detail::aux_chunks(aux, by_l[l]);
  std::vector<std::unique_ptr<detail::Grad3cJob>> jobs;
  for (int lp = 0; lp <= aux.max_l(); ++lp) {
    if (by_l[lp].extent(0) == 0)
      continue;
    // pairs (P, P): the bra is P times a unit s function on its centre
    auto ps = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, by_l[lp]);
    PairList pairs("kint::2c_grad::pairs", ps.extent(0));
    for (size_t k = 0; k < ps.extent(0); ++k)
      pairs(k, 0) = pairs(k, 1) = ps(k);
    for (int lq = 0; lq <= aux.max_l(); ++lq) {
      if (by_l[lq].extent(0) == 0)
        continue;
      detail::dispatch_l<max_l_aux + 1>(lq, [&](auto LQ) {
        detail::dispatch_l<max_l_aux + 1>(lp, [&](auto LP) {
          jobs.push_back(detail::coulomb_2c_grad_job<LQ(), LP()>(aux, pairs, chunks[lq], boys, g));
        });
      });
    }
  }
  detail::run_grad_jobs(jobs);
  Matrix out("kint::coulomb_2c_gradient", nsh, 3);
  for (int t = 0; t < nt; ++t)
    for (int s = 0; s < nsh; ++s)
      for (int d = 0; d < 3; ++d)
        out(s, d) += buf[(size_t(t) * nsh + s) * 3 + d];
  return out;
}

Matrix IntegralPlan::coulomb_3c_gradient(const Basis &aux, const Tensor3 &G, double,
                                         double omega) const {
  if (aux.max_l() > max_l_aux)
    throw std::runtime_error("kint: aux angular momentum beyond compiled range");
  const auto &im = *m_impl;
  const int n = im.ao.nbf();
  if (G.extent(0) != size_t(n) || G.extent(1) != size_t(n) || G.extent(2) != size_t(aux.nbf()))
    throw std::invalid_argument("kint::coulomb_3c_gradient: G shape");
  const int nsh = im.ao.nshells() + aux.nshells();
  const int nt = Kokkos::DefaultHostExecutionSpace::impl_max_hardware_threads();
  std::vector<double> buf(size_t(nt) * nsh * 3, 0.0);
  detail::Grad3cLaunch g{G.data(), n, aux.nbf(), buf.data(), im.ao.nshells(), nsh, omega * omega};
  const auto by_l = shells_by_l(aux);
  std::vector<std::unique_ptr<detail::Grad3cJob>> jobs;
  for (int lc = 0; lc <= aux.max_l(); ++lc) {
    if (by_l[lc].extent(0) == 0)
      continue;
    const auto chunks = detail::aux_chunks(aux, by_l[lc]);
    for (size_t c = 0; c < im.pairs.classes.size(); ++c) {
      const auto [la, lb] = im.pairs.classes[c];
      detail::dispatch_l<max_l_aux + 1>(lc, [&](auto LC) {
        detail::dispatch_class<max_l_ao + 1>(la, lb, [&](auto LA, auto LB) {
          jobs.push_back(detail::coulomb_3c_grad_job<LC(), LA(), LB()>(
              im.ao, aux, im.pairs.pairs[c], chunks, im.boys, g));
        });
      });
    }
  }
  detail::run_grad_jobs(jobs);
  Matrix out("kint::coulomb_3c_gradient", nsh, 3);
  for (int t = 0; t < nt; ++t)
    for (int s = 0; s < nsh; ++s)
      for (int d = 0; d < 3; ++d)
        out(s, d) += buf[(size_t(t) * nsh + s) * 3 + d];
  return out;
}

namespace detail {

AuxChunks aux_chunks(const Basis &aux, const ShellList &shells) {
  const int ns = int(shells.extent(0));
  auto ah = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, shells);
  const auto np = aux.device().nprim;
  std::vector<int> order(ns);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return np(ah(x)) < np(ah(y)); });
  constexpr int W = simd::W;
  const int nchunk = (ns + W - 1) / W;
  AuxChunks chunks("kint::3c_grad::chunks", nchunk, W);
  for (int k = 0; k < nchunk * W; ++k)
    chunks(k / W, k % W) = k < ns ? ah(order[k]) : -1;
  return chunks;
}

void run_grad_jobs(std::vector<std::unique_ptr<Grad3cJob>> &jobs) {
  std::stable_sort(jobs.begin(), jobs.end(),
                   [](const auto &x, const auto &y) { return x->cost > y->cost; });
  std::vector<int64_t> off(jobs.size() + 1, 0);
  for (size_t j = 0; j < jobs.size(); ++j)
    off[j + 1] = off[j] + jobs[j]->n;
  Kokkos::parallel_for(
      "kint::coulomb_3c_grad",
      Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace, Kokkos::Schedule<Kokkos::Dynamic>,
                          Kokkos::IndexType<int64_t>>(0, off.back()),
      [&](const int64_t t) {
        const size_t j = std::upper_bound(off.begin(), off.end(), t) - off.begin() - 1;
        jobs[j]->run(t - off[j]);
      });
  Kokkos::fence();
}

} // namespace detail

} // namespace kint

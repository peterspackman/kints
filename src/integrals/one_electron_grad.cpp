#include "integrals/one_electron_grad.h"
#include "core/dispatch.h"
#include <algorithm>
#include <kint/core/rys.h>
#include <kint/integrals.h>
#include <stdexcept>

namespace kint {

Matrix IntegralPlan::one_electron_gradient(const Matrix &W, const Matrix &P,
                                           const std::vector<PointCharge> &charges) const {
  const auto &im = *m_impl;
  const int n = im.ao.nbf();
  if (W.extent(0) != size_t(n) || W.extent(1) != size_t(n) || P.extent(0) != size_t(n) ||
      P.extent(1) != size_t(n))
    throw std::invalid_argument("kint::one_electron_gradient: density shape");
  const int nsh = im.ao.nshells(), nq = int(charges.size());
  Kokkos::View<double *[4], MemSpace> q("kint::charges", nq);
  {
    auto h = Kokkos::create_mirror_view(q);
    for (int c = 0; c < nq; ++c) {
      h(c, 0) = charges[c].q;
      for (int k = 0; k < 3; ++k)
        h(c, k + 1) = charges[c].r[k];
    }
    Kokkos::deep_copy(q, h);
  }
  const int ncol = nsh + nq;
  Matrix out("kint::one_electron_gradient", ncol, 3);
  detail::OneElectronGradLaunch g{im.ao.device(),
                                  q,
                                  RysTable::instance().data.data(),
                                  W.data(),
                                  P.data(),
                                  n,
                                  im.ao.pure(),
                                  nullptr,
                                  ncol,
                                  nsh};
  if constexpr (!device_build) {
    const int nt = Kokkos::DefaultHostExecutionSpace::impl_max_hardware_threads();
    std::vector<double> buf(size_t(nt) * ncol * 3, 0.0);
    g.grad = buf.data();
    for (size_t c = 0; c < im.pairs.classes.size(); ++c) {
      const auto [la, lb] = im.pairs.classes[c];
      detail::dispatch_class<max_l_ao + 1>(la, lb, [&](auto LA, auto LB) {
        detail::launch_one_electron_grad<LA(), LB()>(g, {im.pairs.pairs[c]});
      });
    }
    Kokkos::fence();
    auto h = Kokkos::create_mirror_view(out);
    for (int t = 0; t < nt; ++t)
      for (int s = 0; s < ncol; ++s)
        for (int d = 0; d < 3; ++d)
          h(s, d) += buf[(size_t(t) * ncol + s) * 3 + d];
    Kokkos::deep_copy(out, h);
  } else {
    // rows: per pair its two shells, once per chunk of charges; then one per
    // (block of pairs, charge). The charges of a class are split into enough
    // chunks for ~32k threads.
    constexpr int TEAM = detail::one_electron_grad_team;
    std::vector<int> col;
    std::vector<int> pair_row0, block_row0, nchunk;
    for (size_t c = 0; c < im.pairs.classes.size(); ++c) {
      auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, im.pairs.pairs[c]);
      const int np = std::max(1, int(h.extent(0)));
      nchunk.push_back(std::max(1, std::min(nq, (32768 + np - 1) / np)));
      pair_row0.push_back(int(col.size()));
      for (size_t k = 0; k < h.extent(0); ++k)
        for (int side = 0; side < 2; ++side)
          for (int ch = 0; ch < nchunk[c]; ++ch)
            col.push_back(h(k, side));
    }
    for (size_t c = 0; c < im.pairs.classes.size(); ++c) {
      const int nb = (int(im.pairs.pairs[c].extent(0)) + TEAM - 1) / TEAM;
      block_row0.push_back(int(col.size()));
      for (int b = 0; b < nb; ++b)
        for (int k = 0; k < nq; ++k)
          col.push_back(nsh + k);
    }
    detail::GradRows part("kint::one_electron_gradient::part", col.size());
    for (size_t c = 0; c < im.pairs.classes.size(); ++c) {
      const auto [la, lb] = im.pairs.classes[c];
      detail::dispatch_class<max_l_ao + 1>(la, lb, [&](auto LA, auto LB) {
        detail::launch_one_electron_grad<LA(), LB()>(
            g, {im.pairs.pairs[c], part, pair_row0[c], block_row0[c], nchunk[c]});
      });
    }
    detail::ColumnSum::build(col, ncol).apply(part, out);
    Kokkos::fence();
  }
  return out;
}

} // namespace kint

#include "df/srij.h"
#include "core/dispatch.h"
#include "core/env.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace kint::detail {

struct SplitRIJ::Impl {
  Basis ao, aux;
  ClassPairs cp;
  BoysTable boys;
  PrimPairs pp;
  std::vector<SrijGroup> groups;                           // by la + lb
  std::vector<Kokkos::View<int64_t *, MemSpace>> pp_first; // by class
  std::vector<AuxPrims> auxp;                              // by aux l
  std::vector<int> nk, nshell;                             // by aux l
  int64_t yherm{0};
  // Each launch gets about `target` threads: the forward pass splits the
  // primitive pairs into frows[lc] partial rows, the backward pass the aux
  // primitives into brows(group, lc), so the partial sums stay bounded by
  // target * nherm whatever the system size.
  int64_t target{int64_t(1) << 17};
  bool profile{detail::profiling()};
  std::vector<int> frows;
  std::vector<int64_t> ybase;
  Kokkos::View<double *, MemSpace> X;     // X, then U
  Kokkos::View<double *, MemSpace> Ypart; // [lc][row][k][nherm(lc)]
  Kokkos::View<double *, MemSpace> Upart;
  Kokkos::View<double *, MemSpace> T;

  int brows(int64_t npp, int nk) const {
    return int(
        std::clamp<int64_t>((target + npp - 1) / std::max<int64_t>(npp, 1), 1, std::max(nk, 1)));
  }
};

namespace {

void pairs_all(bool assemble, const SplitRIJ::Impl &im, Kokkos::View<const double *, MemSpace> in,
               double *X, Kokkos::View<double *, MemSpace> Jp) {
  for (size_t c = 0; c < im.cp.classes.size(); ++c) {
    const auto [la, lb] = im.cp.classes[c];
    const auto &grp = im.groups[la + lb];
    dispatch_class<max_l_ao + 1>(la, lb, [&](auto LA, auto LB) {
      if (assemble)
        launch_srij_assemble<LA(), LB()>(im.ao, im.cp.pairs[c], im.cp.offsets[c], im.pp_first[c],
                                         im.pp, grp, X, Jp);
      else
        launch_srij_density<LA(), LB()>(im.ao, im.cp.pairs[c], im.cp.offsets[c], im.pp_first[c],
                                        im.pp, grp, in, X);
    });
  }
}

} // namespace

SplitRIJ::SplitRIJ(const Basis &ao, const Basis &aux, const ClassPairs &cp)
    : m_impl(std::make_unique<Impl>()) {
  auto &im = *m_impl;
  im.ao = ao;
  im.aux = aux;
  im.cp = cp;
  im.boys = BoysTable::instance();

  // Primitive pairs, grouped by la + lb, within a group by class then pair.
  const auto &bd = ao.device();
  auto e = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, bd.exponent);
  auto co = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, bd.coefficient);
  auto fp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, bd.first_prim);
  auto np = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, bd.nprim);
  auto cen = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, bd.center);
  const int nlab = 2 * max_l_ao + 1;
  std::vector<std::vector<std::array<double, 5>>> by_lab(nlab);
  std::vector<std::vector<int64_t>> first_local(cp.classes.size());
  for (size_t c = 0; c < cp.classes.size(); ++c) {
    const int lab = cp.classes[c][0] + cp.classes[c][1];
    auto hp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, cp.pairs[c]);
    auto &v = by_lab[lab];
    auto &fl = first_local[c];
    for (size_t ip = 0; ip < hp.extent(0); ++ip) {
      fl.push_back(int64_t(v.size()));
      const int sa = hp(ip, 0), sb = hp(ip, 1);
      double ab2 = 0;
      for (int d = 0; d < 3; ++d)
        ab2 += (cen(sa, d) - cen(sb, d)) * (cen(sa, d) - cen(sb, d));
      for (int pa = fp(sa); pa < fp(sa) + np(sa); ++pa)
        for (int pb = fp(sb); pb < fp(sb) + np(sb); ++pb) {
          const double a = e(pa), b = e(pb), p = a + b;
          const double K = co(pa) * co(pb) * std::exp(-a * b / p * ab2);
          if (std::abs(K) * std::pow(M_PI / p, 1.5) < 1e-16)
            continue;
          std::array<double, 5> r{p, 0, 0, 0, K};
          for (int d = 0; d < 3; ++d)
            r[1 + d] = (a * cen(sa, d) + b * cen(sb, d)) / p;
          v.push_back(r);
        }
    }
    fl.push_back(int64_t(v.size()));
  }
  im.groups.assign(nlab, {});
  int64_t total = 0, xtotal = 0;
  for (int l = 0; l < nlab; ++l) {
    im.groups[l] = {total, int64_t(by_lab[l].size()), xtotal};
    total += int64_t(by_lab[l].size());
    xtotal += int64_t(by_lab[l].size()) * nherm(l);
  }
  im.pp = PrimPairs(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::srij::pp"), total);
  {
    auto h = Kokkos::create_mirror_view(im.pp);
    for (int l = 0; l < nlab; ++l)
      for (size_t i = 0; i < by_lab[l].size(); ++i)
        for (int k = 0; k < 5; ++k)
          h(im.groups[l].pp_base + int64_t(i), k) = by_lab[l][i][k];
    Kokkos::deep_copy(im.pp, h);
  }
  for (size_t c = 0; c < cp.classes.size(); ++c) {
    const int lab = cp.classes[c][0] + cp.classes[c][1];
    Kokkos::View<int64_t *, MemSpace> d("kint::srij::pp_first", first_local[c].size());
    auto h = Kokkos::create_mirror_view(d);
    for (size_t i = 0; i < first_local[c].size(); ++i)
      h(i) = im.groups[lab].pp_base + first_local[c][i];
    Kokkos::deep_copy(d, h);
    im.pp_first.push_back(d);
  }
  im.X = Kokkos::View<double *, MemSpace>(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::srij::X"),
      std::max<int64_t>(xtotal, 1));

  // Aux primitives by l.
  const auto &xd = aux.device();
  auto ae = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, xd.exponent);
  auto ac = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, xd.coefficient);
  auto afp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, xd.first_prim);
  auto anp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, xd.nprim);
  auto afb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, xd.first_bf);
  auto acen = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, xd.center);
  const int nlc = aux.max_l() + 1;
  im.auxp.resize(nlc);
  im.nk.assign(nlc, 0);
  im.nshell.assign(nlc, 0);
  for (int lc = 0; lc < nlc; ++lc) {
    std::vector<int> shells;
    int nprim = 0;
    for (int s = 0; s < aux.nshells(); ++s)
      if (aux.shells()[s].l == lc) {
        shells.push_back(s);
        nprim += anp(s);
      }
    AuxPrims a;
    a.prim = decltype(a.prim)("kint::srij::aux", nprim);
    a.first_bf = decltype(a.first_bf)("kint::srij::aux_bf", nprim);
    a.herm = decltype(a.herm)("kint::srij::aux_herm", nprim);
    a.shell_first = decltype(a.shell_first)("kint::srij::aux_sf", shells.size());
    a.shell_nprim = decltype(a.shell_nprim)("kint::srij::aux_sn", shells.size());
    auto hp = Kokkos::create_mirror_view(a.prim);
    auto hb = Kokkos::create_mirror_view(a.first_bf);
    auto hh = Kokkos::create_mirror_view(a.herm);
    auto hf = Kokkos::create_mirror_view(a.shell_first);
    auto hn = Kokkos::create_mirror_view(a.shell_nprim);
    int k = 0;
    for (size_t i = 0; i < shells.size(); ++i) {
      const int s = shells[i];
      hf(i) = k;
      hn(i) = anp(s);
      for (int q = afp(s); q < afp(s) + anp(s); ++q, ++k) {
        hp(k, 0) = ae(q);
        for (int d = 0; d < 3; ++d)
          hp(k, 1 + d) = acen(s, d);
        hp(k, 4) = ac(q);
        hb(k) = afb(s);
        hh(k) = im.yherm;
        im.yherm += nherm(lc);
      }
    }
    Kokkos::deep_copy(a.prim, hp);
    Kokkos::deep_copy(a.first_bf, hb);
    Kokkos::deep_copy(a.herm, hh);
    Kokkos::deep_copy(a.shell_first, hf);
    Kokkos::deep_copy(a.shell_nprim, hn);
    im.auxp[lc] = a;
    im.nk[lc] = nprim;
    im.nshell[lc] = int(shells.size());
  }
  int64_t ysize = 0, usize = 1;
  for (int lc = 0; lc < nlc; ++lc) {
    const int nk = std::max(im.nk[lc], 1);
    im.frows.push_back(int(std::clamp<int64_t>((im.target + nk - 1) / nk, 1, 4096)));
    im.ybase.push_back(ysize);
    ysize += int64_t(im.frows[lc]) * im.nk[lc] * nherm(lc);
    for (int l = 0; l < nlab; ++l) {
      const int r = im.brows(im.groups[l].npp, im.nk[lc]);
      if (r > 1)
        usize = std::max(usize, int64_t(r) * im.groups[l].npp * nherm(l));
    }
  }
  im.Ypart = Kokkos::View<double *, MemSpace>("kint::srij::Ypart", std::max<int64_t>(ysize, 1));
  im.Upart = Kokkos::View<double *, MemSpace>(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::srij::Upart"), usize);
  im.T = Kokkos::View<double *, MemSpace>("kint::srij::T", std::max<int64_t>(im.yherm, 1));
}

SplitRIJ::~SplitRIJ() = default;

size_t SplitRIJ::bytes() const {
  const auto &im = *m_impl;
  return 8 * (im.X.size() + im.Ypart.size() + im.Upart.size() + im.T.size() + 5 * im.pp.extent(0));
}

int64_t SplitRIJ::nprim_pairs() const { return int64_t(m_impl->pp.extent(0)); }

void SplitRIJ::forward(Kokkos::View<const double *, MemSpace> Dp,
                       Kokkos::View<double *, MemSpace> g) {
  auto &im = *m_impl;
  Kokkos::Timer timer;
  pairs_all(false, im, Dp, im.X.data(), {});
  Kokkos::deep_copy(im.Ypart, 0.0);
  for (int lab = 0; lab < int(im.groups.size()); ++lab) {
    const auto &grp = im.groups[lab];
    if (grp.npp == 0)
      continue;
    dispatch_l<2 * max_l_ao + 1>(lab, [&](auto LAB) {
      for (int lc = 0; lc < int(im.auxp.size()); ++lc)
        dispatch_l<max_l_aux + 1>(lc, [&](auto LC) {
          launch_srij_forward<LAB(), LC()>(im.pp, im.X.data(), grp, im.frows[lc], im.auxp[lc],
                                           im.nk[lc], im.boys, im.Ypart.data(), im.ybase[lc],
                                           im.aux.pure());
        });
    });
  }
  for (int lc = 0; lc < int(im.auxp.size()); ++lc)
    if (im.nshell[lc] > 0)
      dispatch_l<max_l_aux + 1>(lc, [&](auto LC) {
        launch_srij_gather<LC()>(im.auxp[lc], im.nshell[lc], im.Ypart.data(), im.ybase[lc],
                                 im.frows[lc], im.nk[lc], g, im.aux.pure());
      });
  if (im.profile) {
    ExecSpace().fence();
    std::printf("split-RI-J forward  %8.3f ms (%lld primitive pairs)\n", timer.seconds() * 1e3,
                (long long)im.pp.extent(0));
  }
}

void SplitRIJ::backward(Kokkos::View<const double *, MemSpace> d,
                        Kokkos::View<double *, MemSpace> Jp) {
  auto &im = *m_impl;
  Kokkos::Timer timer;
  for (int lc = 0; lc < int(im.auxp.size()); ++lc)
    if (im.nk[lc] > 0)
      dispatch_l<max_l_aux + 1>(lc, [&](auto LC) {
        launch_srij_scatter<LC()>(im.auxp[lc], im.nk[lc], d, im.T.data(), im.aux.pure());
      });
  Kokkos::deep_copy(im.X, 0.0);
  for (int lab = 0; lab < int(im.groups.size()); ++lab) {
    const auto &grp = im.groups[lab];
    if (grp.npp == 0)
      continue;
    dispatch_l<2 * max_l_ao + 1>(lab, [&](auto LAB) {
      for (int lc = 0; lc < int(im.auxp.size()); ++lc)
        dispatch_l<max_l_aux + 1>(lc, [&](auto LC) {
          launch_srij_backward<LAB(), LC()>(im.pp, im.X.data(), grp, im.auxp[lc], im.nk[lc],
                                            im.brows(grp.npp, im.nk[lc]), im.boys, im.T.data(),
                                            im.Upart.data(), im.aux.pure());
        });
    });
  }
  pairs_all(true, im, {}, im.X.data(), Jp);
  if (im.profile) {
    ExecSpace().fence();
    std::printf("split-RI-J backward %8.3f ms\n", timer.seconds() * 1e3);
  }
}

} // namespace kint::detail

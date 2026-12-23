#include "core/dispatch.h"
#include "core/env.h"
#include "eri/eri_plan.h"
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <kint/core/boys.h>
#include <kint/core/spherical.h>
#include <numeric>
#include <stdexcept>
#include <string>

// The four-centre integrals on device backends: the gradient kernels of
// kernels_4c_dev.h, one launch per ordered class pair (the energy, J and K
// are host-only).
namespace kint {

using detail::eri_fields;
using detail::EriClass;

namespace detail {

namespace {

// A class's pairs on the device, by Schwarz bound, largest first.
EriDevClass to_device(const EriClass &c) {
  EriDevClass d;
  d.la = c.la;
  d.lb = c.lb;
  d.npairs = c.npos();
  std::vector<int> ord(c.npos());
  std::iota(ord.begin(), ord.end(), 0);
  std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { return c.Q[x] > c.Q[y]; });
  std::vector<int> sa, sb, po{0};
  std::vector<double> Q, prim;
  for (int k : ord) {
    sa.push_back(c.sa[k]);
    sb.push_back(c.sb[k]);
    Q.push_back(c.Q[k]);
    prim.insert(prim.end(), c.prim.begin() + size_t(c.prim_off[k]) * eri_fields,
                c.prim.begin() + size_t(c.prim_off[k + 1]) * eri_fields);
    po.push_back(int(prim.size()) / eri_fields);
  }
  auto up = [](auto &v, const char *name) {
    using T = typename std::decay_t<decltype(v)>::value_type;
    Kokkos::View<T *, MemSpace> d(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(name)),
        std::max<size_t>(1, v.size()));
    Kokkos::deep_copy(
        Kokkos::subview(d, std::make_pair(size_t(0), v.size())),
        Kokkos::View<const T *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
            v.data(), v.size()));
    return d;
  };
  d.sa = up(sa, "kint::eri::sa");
  d.sb = up(sb, "kint::eri::sb");
  d.prim_off = up(po, "kint::eri::prim_off");
  d.Q = up(Q, "kint::eri::Q");
  d.prim = up(prim, "kint::eri::prim");
  d.nprim = int(po.back());
  return d;
}

// The classes compiled for the device: AO pairs to l = 4, and shells to
// l = max_l_aux with a unit s function.
constexpr bool dev_class(int la, int lb) { return la <= eri_max_l || lb == 0; }
#ifndef KINT_DEV_MAX_L
#define KINT_DEV_MAX_L 6
#endif
// the device classes this build compiled (all unless KINT_DEV_MAX_L)
constexpr bool dev_built(int la, int lb, int lc = 0, int ld = 0) {
  return std::max({la, lb, lc, ld}) <= KINT_DEV_MAX_L;
}

// A float copy of a matrix.
Kokkos::View<float *, MemSpace> to_f32(const Matrix &M) {
  const size_t n = M.size();
  Kokkos::View<float *, MemSpace> f(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("kint::eri::D_f")), n);
  const double *x = M.data();
  Kokkos::parallel_for(
      "kint::eri::to_f32", Range<>(0, n), KOKKOS_LAMBDA(const size_t i) { f(i) = float(x[i]); });
  return f;
}

} // namespace

void eri_make_tables(EriDevClass &c, bool pure, bool pure_b, bool f32) {
  if (!c.npairs)
    return;
  const size_t ne = size_t(c.nprim) * eri_etab_size(c.la, c.lb);
  if (c.etab.extent(0) != ne) {
    c.etab = Kokkos::View<double *, MemSpace>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("kint::eri::etab")), ne);
    dispatch_class<max_l_aux + 1>(c.la, c.lb, [&](auto LA, auto LB) {
      if constexpr (!dev_built(LA(), LB()))
        throw std::runtime_error("kint: four-centre device class not compiled (KINT_DEV_MAX_L)");
      else if constexpr (dev_class(LA(), LB()))
        eri_tables_dev<LA(), LB()>(c, pure, pure_b);
    });
  }
  if (!f32 || c.etab_f.extent(0) == ne)
    return;
  // float copies; P as hi + lo
  c.etab_f = Kokkos::View<float *, MemSpace>(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("kint::eri::etab_f")), ne);
  c.prim_f = Kokkos::View<float *, MemSpace>(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("kint::eri::prim_f")),
      size_t(c.nprim) * 18);
  auto e = c.etab, prim = c.prim;
  auto ef = c.etab_f, pf = c.prim_f;
  Kokkos::parallel_for(
      "kint::eri::etab_f", Range<>(0, ne), KOKKOS_LAMBDA(const size_t i) { ef(i) = float(e(i)); });
  Kokkos::parallel_for(
      "kint::eri::prim_f", Range<>(0, c.nprim), KOKKOS_LAMBDA(const int q) {
        const double *r = &prim(size_t(q) * 14);
        float *o = &pf(size_t(q) * 18);
        for (int i = 0; i < 14; ++i)
          o[i] = float(r[i]);
        for (int d = 0; d < 3; ++d)
          o[14 + d] = float(r[1 + d] - double(o[1 + d]));
        o[17] = 0.0f;
      });
}

namespace {
void ensure_dev_tables(const ERIPlan::Impl &im, bool f32) {
  if (im.dev_etab_ready && (!f32 || im.dev_etab_f32))
    return;
  for (auto &c : im.dev)
    eri_make_tables(c, im.ao.pure(), im.pure_b(), f32);
  im.dev_etab_ready = true;
  if (f32)
    im.dev_etab_f32 = true;
}
} // namespace

int eri_launch_dev(EriDevArgs &a, int la, int lb, int lc, int ld, bool f32) {
  int nseg = 1;
  dispatch_class<max_l_aux + 1>(la, lb, [&](auto LA, auto LB) {
    dispatch_class<max_l_aux + 1>(lc, ld, [&](auto LC, auto LD) {
      constexpr bool ao_bra = LA() <= eri_max_l, ao_ket = LC() <= eri_max_l;
      if constexpr (!dev_built(LA(), LB(), LC(), LD()))
        throw std::runtime_error("kint: four-centre device class not compiled (KINT_DEV_MAX_L)");
      else if constexpr ((ao_bra && ao_ket) || (ao_bra && LD() == 0) || (LB() == 0 && LD() == 0)) {
        if (f32)
          nseg = eri_grad_dev<LA(), LB(), LC(), LD(), float>(a);
        else
          nseg = eri_grad_dev<LA(), LB(), LC(), LD(), double>(a);
      }
    });
  });
  return nseg;
}

void eri_schwarz(const ERIPlan::Impl &im, const EriClass &c, double *Q) {
  auto d = to_device(c);
  eri_make_tables(d, im.ao.pure(), im.pure_b(), false);
  // every Q of c is still 1, so to_device keeps its order
  auto a = im.dev_args(d, d);
  a.mode = EriDevMode::Schwarz;
  a.cut = 0.0;
  a.nseg = 1;
  a.rows = decltype(a.rows)("kint::eri::schwarz", d.npairs);
  eri_launch_dev(a, c.la, c.lb, c.la, c.lb);
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, a.rows);
  for (int k = 0; k < c.npos(); ++k)
    Q[k] = std::sqrt(h(k, 0));
}

void eri_prepare(ERIPlan::Impl &im) {
  im.tuv = Kokkos::View<int *, MemSpace>("kint::eri::tuv", eri_tuv_count);
  auto h = Kokkos::create_mirror_view(im.tuv);
  for (int l = 0, i = 0; i < eri_tuv_count; ++l)
    for (int t = l; t >= 0; --t)
      for (int u = l - t; u >= 0; --u, ++i)
        h(i) = t | u << 6 | (l - t - u) << 12;
  Kokkos::deep_copy(im.tuv, h);
}

void eri_upload(ERIPlan::Impl &im) {
  im.dev.resize(im.classes.size());
  for (size_t c = 0; c < im.classes.size(); ++c)
    if (im.classes[c].npos())
      im.dev[c] = to_device(im.classes[c]);
}

Matrix eri_jk_gradient(const ERIPlan::Impl &im, const Matrix &DJ, const std::vector<Matrix> &DK,
                       double jf, double kf, double cut, double cut32, double *energy) {
  const int nsh = im.ao.nshells();
  Laps laps;
  const bool f32 = cut >= 0.0 && cut32 > cut;
  if (cut >= 0.0)
    ensure_dev_tables(im, f32);
  const auto &dev = im.dev;
  Kokkos::View<float *, MemSpace> DJf, DKf[2];
  if (f32) {
    DJf = to_f32(DJ);
    for (size_t m = 0; m < DK.size(); ++m)
      DKf[m] = to_f32(DK[m]);
  }
  // per pair of every class: d/dX, d/dA + d/dB, energy
  std::vector<int> off(dev.size() + 1, 0);
  int most = 0;
  for (size_t c = 0; c < dev.size(); ++c) {
    off[c + 1] = off[c] + dev[c].npairs;
    most = std::max(most, dev[c].npairs);
  }
  Kokkos::View<double *[8], Kokkos::LayoutRight, MemSpace> acc("kint::eri::grad_acc",
                                                               std::max(1, off.back()));
  Kokkos::View<double *[8], Kokkos::LayoutRight, MemSpace> rows(
      "kint::eri::grad_rows", size_t(std::max(1, most)) * eri_dev_max_seg);
  if (cut >= 0.0)
    for (size_t x = 0; x < dev.size(); ++x)
      for (size_t y = 0; y < dev.size(); ++y) {
        const auto &bra = dev[x], &ket = dev[y];
        if (!bra.npairs || !ket.npairs)
          continue;
        auto a = im.dev_args(bra, ket);
        a.mode = EriDevMode::Gradient;
        a.cut = cut;
        a.DJ = DJ.data();
        a.DJf = DJf.data();
        a.ndk = int(DK.size());
        for (int s = 0; s < a.ndk; ++s) {
          a.DK[s] = DK[s].data();
          a.DKf[s] = DKf[s].data();
        }
        a.jf = jf;
        a.kf = kf;
        a.rows = rows;
        laps.skip();
        const int o = off[x];
        int nseg_last = 0;
        eri_launch_mixed(a, bra.la, bra.lb, ket.la, ket.lb, cut32, [&](const int nseg) {
          nseg_last = nseg;
          Kokkos::parallel_for(
              "kint::eri::grad_sum", Range<>(0, 7 * bra.npairs), KOKKOS_LAMBDA(const int i) {
                const int p = i / 7, d = i % 7;
                double v = 0.0;
                for (int sg = 0; sg < nseg; ++sg)
                  v += rows(p * nseg + sg, d);
                acc(o + p, d) += v;
              });
        });
        if (laps.on())
          laps.lap("(" + std::to_string(bra.la) + std::to_string(bra.lb) + "|" +
                   std::to_string(ket.la) + std::to_string(ket.lb) + ") " +
                   std::to_string(bra.npairs) + " x " + std::to_string(ket.npairs) + " seg " +
                   std::to_string(nseg_last));
      }
  laps.print("jk_gradient kernels");
  // to the shells, in pair order; the ket centres arrived as bras, hence 2
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, acc);
  Kokkos::View<double **, Kokkos::LayoutLeft, Kokkos::HostSpace> g("kint::eri::gradient_h", nsh, 3);
  double e = 0.0;
  for (size_t c = 0; c < dev.size(); ++c) {
    if (!dev[c].npairs)
      continue;
    auto sa = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, dev[c].sa);
    auto sb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, dev[c].sb);
    for (int p = 0; p < dev[c].npairs; ++p) {
      const int r = off[c] + p;
      for (int d = 0; d < 3; ++d) {
        g(sa(p), d) += 2.0 * h(r, d);
        g(sb(p), d) += 2.0 * (h(r, 3 + d) - h(r, d));
      }
      e += h(r, 6);
    }
  }
  if (energy)
    *energy = e;
  Matrix out("kint::eri::gradient", nsh, 3);
  Kokkos::deep_copy(out, g);
  return out;
}

namespace {

// Stream instances for the small J and K launches, made on first use and
// released before Kokkos finalizes.
const std::vector<ExecSpace> &eri_streams() {
  static std::vector<ExecSpace> *s = nullptr;
  if (!s) {
    s = new std::vector<ExecSpace>(
        Kokkos::Experimental::partition_space(ExecSpace(), std::vector<int>(8, 1)));
    Kokkos::push_finalize_hook([] {
      delete s;
      s = nullptr;
    });
  }
  return *s;
}

int eri_j_launch(const EriJArgs &a, int lab, int lcd, int nprim, bool f32) {
  dispatch_l<2 * eri_max_l + 1>(lab, [&](auto LAB) {
    dispatch_l<2 * eri_max_l + 1>(lcd, [&](auto LCD) {
      if constexpr (!dev_built(LAB() / 2 + LAB() % 2, 0, LCD() / 2 + LCD() % 2))
        throw std::runtime_error("kint: four-centre device class not compiled (KINT_DEV_MAX_L)");
      else if (f32)
        eri_j_dev<LAB(), LCD(), float>(a, nprim);
      else
        eri_j_dev<LAB(), LCD(), double>(a, nprim);
    });
  });
  return 0;
}

// J_ab = sum_cd (ab|cd) D_cd by the J-engine, quartets with
// Q_ab Q_cd deg max|D_cd| below cut skipped.
void eri_j_device(const ERIPlan::Impl &im, const Matrix &D, Matrix J, double cut) {
  const bool pure = im.ao.pure();
  const int n = im.ao.nbf();
  const double cut32 = im.fp32_jk;
  const bool f32 = cut32 > cut;
  ensure_dev_tables(im, f32);
  const auto &dev = im.dev;
  if (im.j_owner.empty())
    im.j_owner.resize(dev.size());
  const auto first_bf = im.ao.device().first_bf;
  const double *Dp = D.data();
  // per class: rho, deg max|D| per pair (owner cached on im)
  struct Side {
    Kokkos::View<double *, MemSpace> rho, dmax;
    Kokkos::View<float *, MemSpace> rho_f;
  };
  std::vector<Side> side(dev.size());
  double dmax_all = 0.0;
  for (size_t c = 0; c < dev.size(); ++c) {
    const auto &d = dev[c];
    if (!d.npairs)
      continue;
    auto &s = side[c];
    const int NH = nherm(d.la + d.lb), TS = eri_etab_size(d.la, d.lb);
    const int nfa = nbf_shell(d.la, pure), nfb = nbf_shell(d.lb, pure);
    const bool need_owner = im.j_owner[c].extent(0) != size_t(d.nprim);
    if (need_owner)
      im.j_owner[c] = Kokkos::View<int *, MemSpace>(
          Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::eri::owner"), d.nprim);
    s.rho = Kokkos::View<double *, MemSpace>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::eri::rho"), size_t(d.nprim) * NH);
    s.dmax = Kokkos::View<double *, MemSpace>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::eri::dmax"), d.npairs);
    auto owner = im.j_owner[c];
    auto po = d.prim_off, sa = d.sa, sb = d.sb;
    auto rho = s.rho, dmax = s.dmax;
    auto tab = d.etab;
    double m = 0.0;
    Kokkos::parallel_reduce(
        "kint::eri::rho", Range<>(0, d.npairs),
        KOKKOS_LAMBDA(const int p, double &mx) {
          const int fa = first_bf(sa(p)), fb = first_bf(sb(p));
          const double deg = sa(p) == sb(p) ? 1.0 : 2.0;
          double dm = 0.0;
          for (int i = 0; i < nfa; ++i)
            for (int j = 0; j < nfb; ++j)
              dm = Kokkos::fmax(dm, Kokkos::fabs(Dp[(fa + i) + size_t(n) * (fb + j)]));
          dmax(p) = deg * dm;
          mx = Kokkos::fmax(mx, deg * dm);
          for (int q = po(p); q < po(p + 1); ++q) {
            if (need_owner)
              owner(q) = p;
            const double *e = &tab(size_t(q) * TS);
            for (int h = 0; h < NH; ++h) {
              double v = 0.0;
              for (int i = 0; i < nfa; ++i)
                for (int j = 0; j < nfb; ++j)
                  v += e[(i * nfb + j) * NH + h] * Dp[(fa + i) + size_t(n) * (fb + j)];
              rho(size_t(q) * NH + h) = deg * v;
            }
          }
        },
        Kokkos::Max<double>(m));
    dmax_all = std::max(dmax_all, m);
    if (f32) {
      s.rho_f = Kokkos::View<float *, MemSpace>(
          Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::eri::rho_f"), rho.size());
      auto rf = s.rho_f;
      Kokkos::parallel_for(
          "kint::eri::rho_f", Range<>(0, int(rho.size())),
          KOKKOS_LAMBDA(const int i) { rf(i) = float(rho(i)); });
    }
  }
  Kokkos::deep_copy(J, 0.0);
  if (dmax_all == 0.0)
    return;
  double *Jp = J.data();
  // each bra class on a stream of its own (its J blocks are its own), its
  // buffers made before any launch so that no allocation waits on them
  const auto &streams = eri_streams();
  auto nseg_of = [&](const EriDevClass &bra, const EriDevClass &ket) {
    return std::max(1,
                    std::min({eri_dev_max_seg, ket.npairs, (65536 + bra.nprim - 1) / bra.nprim}));
  };
  std::vector<Kokkos::View<double *, MemSpace>> waccs(dev.size()), wsegs(dev.size());
  for (size_t x = 0; x < dev.size(); ++x) {
    const auto &bra = dev[x];
    if (!bra.npairs)
      continue;
    const int NHB = nherm(bra.la + bra.lb);
    int most = 1;
    for (const auto &ket : dev)
      if (ket.npairs)
        most = std::max(most, nseg_of(bra, ket));
    waccs[x] = Kokkos::View<double *, MemSpace>("kint::eri::wacc", size_t(bra.nprim) * NHB);
    wsegs[x] = Kokkos::View<double *, MemSpace>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("kint::eri::wseg")),
        size_t(bra.nprim) * most * NHB);
  }
  ExecSpace().fence();
  for (size_t x = 0; x < dev.size(); ++x) {
    const auto &bra = dev[x];
    if (!bra.npairs)
      continue;
    const auto &space = streams[x % streams.size()];
    const int NHB = nherm(bra.la + bra.lb), TS = eri_etab_size(bra.la, bra.lb);
    auto wacc = waccs[x], wseg = wsegs[x];
    for (size_t y = 0; y < dev.size(); ++y) {
      const auto &ket = dev[y];
      if (!ket.npairs)
        continue;
      EriJArgs a{};
      a.owner = im.j_owner[x].data();
      a.kpo = ket.prim_off.data();
      a.bQ = bra.Q.data();
      a.kQ = ket.Q.data();
      a.dmax = side[y].dmax.data();
      a.dmax_all = dmax_all;
      a.bprim = bra.prim.data();
      a.kprim = ket.prim.data();
      a.rho = side[y].rho.data();
      a.bprim_f = bra.prim_f.data();
      a.kprim_f = ket.prim_f.data();
      a.rho_f = side[y].rho_f.data();
      a.tuv = im.tuv.data();
      a.boys = BoysTable::instance().data.data();
      a.boys_f32 = BoysTable::instance().data_f32.data();
      a.nket = ket.npairs;
      a.nseg = nseg_of(bra, ket);
      a.omega2 = im.omega2;
      a.space = space;
      a.wseg = wseg.data();
      const int nseg = a.nseg;
      auto run = [&](double lo, double hi, bool f) {
        a.cut = lo;
        a.cut_hi = hi;
        eri_j_launch(a, bra.la + bra.lb, ket.la + ket.lb, bra.nprim, f);
        Kokkos::parallel_for(
            "kint::eri::wsum",
            Range<Kokkos::IndexType<int64_t>>(space, 0, int64_t(bra.nprim) * NHB),
            KOKKOS_LAMBDA(const int64_t i) {
              const int64_t q = i / NHB, h = i % NHB;
              double v = 0.0;
              for (int sg = 0; sg < nseg; ++sg)
                v += wseg((q * nseg + sg) * NHB + h);
              wacc(i) += v;
            });
      };
      run(f32 ? cut32 : cut, 0.0, false);
      if (f32)
        run(cut, cut32, true);
    }
    const int nfa = nbf_shell(bra.la, pure), nfb = nbf_shell(bra.lb, pure);
    auto po = bra.prim_off, sa = bra.sa, sb = bra.sb;
    auto tab = bra.etab;
    Kokkos::parallel_for(
        "kint::eri::jfinish", Range<>(space, 0, bra.npairs * nfa * nfb),
        KOKKOS_LAMBDA(const int i) {
          const int p = i / (nfa * nfb), ab = i % (nfa * nfb);
          double v = 0.0;
          for (int q = po(p); q < po(p + 1); ++q)
            for (int h = 0; h < NHB; ++h)
              v += tab(size_t(q) * TS + ab * NHB + h) * wacc(size_t(q) * NHB + h);
          const int a = first_bf(sa(p)) + ab / nfb, b = first_bf(sb(p)) + ab % nfb;
          Jp[a + size_t(n) * b] = v;
          if (sa(p) != sb(p))
            Jp[b + size_t(n) * a] = v;
        });
  }
  for (const auto &sp : streams)
    sp.fence();
}

void eri_k_launch(const EriKArgs &a, int lp, int lq, bool f32) {
  dispatch_l<2 * eri_max_l + 1>(lp, [&](auto LP) {
    dispatch_l<2 * eri_max_l + 1>(lq, [&](auto LQ) {
      if constexpr (!dev_built(LP() / 2 + LP() % 2, 0, LQ() / 2 + LQ() % 2))
        throw std::runtime_error("kint: four-centre device class not compiled (KINT_DEV_MAX_L)");
      else if (f32)
        eri_k_dev<LP(), LQ(), float>(a);
      else
        eri_k_dev<LP(), LQ(), double>(a);
    });
  });
}

// K_xy = sum_bd (xb|yd) D_bd, quartets with Q_xb Q_yd max|D_bd| below cut
// skipped.
void eri_k_device(const ERIPlan::Impl &im, const Matrix &D, Matrix K, double cut) {
  const bool pure = im.ao.pure();
  const double cut32 = im.fp32_jk;
  const bool f32 = cut32 > cut;
  ensure_dev_tables(im, f32);
  const auto &dev = im.dev;
  // per class: its shells and each one's entries (pair, partner, first),
  // cached lazily on im so repeated SCF calls pay zero setup or H2D/D2H copy
  if (im.k_side.empty()) {
    im.k_side.resize(dev.size());
    for (size_t c = 0; c < dev.size(); ++c) {
      const auto &d = dev[c];
      if (!d.npairs)
        continue;
      auto sa = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, d.sa);
      auto sb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, d.sb);
      std::vector<std::vector<std::array<int, 3>>> by(im.ao.nshells());
      for (int p = 0; p < d.npairs; ++p) {
        by[sa(p)].push_back({p, sb(p), 1});
        if (sb(p) != sa(p))
          by[sb(p)].push_back({p, sa(p), 0});
      }
      std::vector<int> sh, off{0}, ent;
      for (int x = 0; x < int(by.size()); ++x) {
        if (by[x].empty())
          continue;
        sh.push_back(x);
        for (auto &e : by[x])
          ent.insert(ent.end(), e.begin(), e.end());
        off.push_back(int(ent.size() / 3));
      }
      auto up = [](const std::vector<int> &v, const char *name) {
        Kokkos::View<int *, MemSpace> o(name, std::max<size_t>(1, v.size()));
        Kokkos::deep_copy(
            Kokkos::subview(o, std::make_pair(size_t(0), v.size())),
            Kokkos::View<const int *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                v.data(), v.size()));
        return o;
      };
      im.k_side[c].sh = up(sh, "kint::eri::ksh");
      im.k_side[c].off = up(off, "kint::eri::koff");
      im.k_side[c].ent = up(ent, "kint::eri::kent");
      im.k_side[c].nsh = int(sh.size());
      auto po = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, d.prim_off);
      for (int p = 0; p < d.npairs; ++p)
        im.k_side[c].maxprim = std::max(im.k_side[c].maxprim, po(p + 1) - po(p));
    }
  }
  const auto &side = im.k_side;
  // max |D| over each shell pair, and row/global maxima for LinK early exit
  const int nsh = im.ao.nshells();
  if (im.k_dsh.extent(0) != size_t(nsh) * nsh) {
    im.k_dsh = Kokkos::View<double *, MemSpace>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::eri::dsh"), size_t(nsh) * nsh);
    im.k_dsh_max = Kokkos::View<double *, MemSpace>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::eri::dsh_max"), nsh);
  }
  auto dsh = im.k_dsh;
  auto dsh_max = im.k_dsh_max;
  double dsh_all = 0.0;
  {
    const auto bd = im.ao.device();
    const int nb = im.ao.nbf();
    double *ds = dsh.data(), *dsm = dsh_max.data();
    const double *Dp = D.data();
    Kokkos::parallel_reduce(
        "kint::eri::dsh", Range<>(0, nsh),
        KOKKOS_LAMBDA(const int b, double &gm) {
          const int fb = bd.first_bf(b), nb_ = nbf_shell(bd.l(b), pure);
          double rm = 0.0;
          for (int d = 0; d < nsh; ++d) {
            const int fd = bd.first_bf(d), nd_ = nbf_shell(bd.l(d), pure);
            double m = 0.0;
            for (int j = 0; j < nb_; ++j)
              for (int l = 0; l < nd_; ++l)
                m = Kokkos::fmax(m, Kokkos::fabs(Dp[(fb + j) + size_t(nb) * (fd + l)]));
            ds[size_t(b) * nsh + d] = m;
            rm = Kokkos::fmax(rm, m);
          }
          dsm[b] = rm;
          gm = Kokkos::fmax(gm, rm);
        },
        Kokkos::Max<double>(dsh_all));
  }
  if (dsh_all == 0.0) {
    Kokkos::deep_copy(K, 0.0);
    return;
  }
  // The class pairs' launches are small: they run on several streams at
  // once, each stream into its own copy of K, the copies summed in order.
  const auto &streams = eri_streams();
  const int ns = int(streams.size());
  const size_t nn = size_t(im.ao.nbf()) * im.ao.nbf();
  if (im.k_streams_buf.extent(0) != ns * nn)
    im.k_streams_buf = Kokkos::View<double *, MemSpace>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::eri::K_streams"), ns * nn);
  auto Ks = im.k_streams_buf;
  Kokkos::deep_copy(Ks, 0.0);
  ExecSpace().fence();
  const auto &bd = im.ao.device();
  Laps laps;
  int launch = 0;
  for (size_t x = 0; x < dev.size(); ++x)
    for (size_t y = 0; y < dev.size(); ++y) {
      const auto &bra = dev[x], &ket = dev[y];
      if (!bra.npairs || !ket.npairs)
        continue;
      EriKArgs a{};
      a.bsh = side[x].sh.data();
      a.boff = side[x].off.data();
      a.bent = side[x].ent.data();
      a.ksh = side[y].sh.data();
      a.koff = side[y].off.data();
      a.kent = side[y].ent.data();
      a.nshb = side[x].nsh;
      a.nshk = side[y].nsh;
      a.bpo = bra.prim_off.data();
      a.kpo = ket.prim_off.data();
      a.lsh = bd.l.data();
      a.first_bf = bd.first_bf.data();
      a.bQ = bra.Q.data();
      a.kQ = ket.Q.data();
      a.bprim = bra.prim.data();
      a.kprim = ket.prim.data();
      a.btab = bra.etab.data();
      a.ktab = ket.etab.data();
      a.bprim_f = bra.prim_f.data();
      a.kprim_f = ket.prim_f.data();
      a.btab_f = bra.etab_f.data();
      a.ktab_f = ket.etab_f.data();
      a.tsb = eri_etab_size(bra.la, bra.lb);
      a.tsk = eri_etab_size(ket.la, ket.lb);
      a.tuv = im.tuv.data();
      a.boys = BoysTable::instance().data.data();
      a.boys_f32 = BoysTable::instance().data_f32.data();
      a.D = D.data();
      a.dsh = dsh.data();
      a.dsh_max = dsh_max.data();
      a.dsh_all = dsh_all;
      a.bmaxprim = side[x].maxprim;
      a.kmaxprim = side[y].maxprim;
      a.nfx_max = std::max(nbf_shell(bra.la, pure), nbf_shell(bra.lb, pure));
      a.nfy_max = std::max(nbf_shell(ket.la, pure), nbf_shell(ket.lb, pure));
      a.nfd_max = a.nfy_max;
      a.smax = int(Kokkos::TeamPolicy<ExecSpace>::scratch_size_max(0));
      a.nsh = nsh;
      a.space = streams[launch % ns];
      a.K = Ks.data() + size_t(launch % ns) * nn;
      ++launch;
      a.nbf = im.ao.nbf();
      a.pure = pure;
      a.omega2 = im.omega2;
      a.cut = f32 ? cut32 : cut;
      a.cut_hi = 0.0;
      eri_k_launch(a, bra.la + bra.lb, ket.la + ket.lb, false);
      if (f32) {
        a.cut = cut;
        a.cut_hi = cut32;
        eri_k_launch(a, bra.la + bra.lb, ket.la + ket.lb, true);
      }
      if (laps.on())
        laps.lap("K (" + std::to_string(bra.la) + std::to_string(bra.lb) + "|" +
                 std::to_string(ket.la) + std::to_string(ket.lb) + ") owners " +
                 std::to_string(a.nshb) + " x " + std::to_string(a.nshk));
    }
  for (const auto &sp : streams)
    sp.fence();
  laps.print("K kernels");
  double *Kp = K.data();
  Kokkos::parallel_for(
      "kint::eri::k_sum", Range<Kokkos::IndexType<int64_t>>(0, int64_t(nn)),
      KOKKOS_LAMBDA(const int64_t i) {
        double v = 0.0;
        for (int s = 0; s < ns; ++s)
          v += Ks(s * nn + i);
        Kp[i] = v;
      });
}

} // namespace

} // namespace detail

Tensor4 ERIPlan::tensor() const {
  throw std::runtime_error("kint::ERIPlan::tensor: host backends only");
}

void ERIPlan::jk(const std::vector<Matrix> &Dv, const std::vector<Matrix> &Jv,
                 const std::vector<Matrix> &Kv, double threshold) const {
  if ((!Jv.empty() && Jv.size() != Dv.size()) || (!Kv.empty() && Kv.size() != Dv.size()))
    throw std::invalid_argument("kint::ERIPlan::jk: one J and K per density");
  const size_t n = size_t(m_impl->ao.nbf());
  auto square = [&](const Matrix &M) { return M.extent(0) == n && M.extent(1) == n; };
  for (size_t s = 0; s < Dv.size(); ++s) {
    if (!square(Dv[s]) || (!Jv.empty() && !square(Jv[s])) || (!Kv.empty() && !square(Kv[s])))
      throw std::invalid_argument("kint::ERIPlan::jk: D, J or K shape");
    if (!Jv.empty())
      detail::eri_j_device(*m_impl, Dv[s], Jv[s], threshold);
    if (!Kv.empty())
      detail::eri_k_device(*m_impl, Dv[s], Kv[s], threshold);
  }
}

} // namespace kint

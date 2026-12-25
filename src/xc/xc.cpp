// XC energy and potential on a molecular grid. The grid's batches are grouped
// by recursive bisection of space into chunks; each chunk is evaluated with
// the basis functions significant anywhere on it, as dense products:
//   X = phi (and grad phi) at the chunk's points       (collocation)
//   F = X [D_a D_b],  rho_s, grad rho_s from X and F   (GEMM + per point)
//   exc, vrho, vsigma                                  (functional)
//   W_s from them, V_loc = X^T [W_a W_b]               (per point + GEMM)
// and V_loc is added into V. Chunks run in order on one stream, so every
// update of V belongs to one kernel thread and nothing needs atomics.
#include "core/env.h"
#include "xc/kernels_xc.h"
#include "xc/xc_eval.h"
#include "xc/xc_impl.h"
#include "xc/xc_vv10.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <kint/core/workspace.h>
#include <kint/linalg.h>
#include <kint/xc.h>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#if !KINT_DEVICE && defined(_OPENMP)
#include <omp.h>
#endif

namespace kint {

using detail::xc::evaluate_terms;

namespace {

// Largest r at which sum_p |c_p| r^l exp(-a_p r^2) reaches thr.
double shell_extent(const Shell &s, double thr) {
  auto f = [&](double r) {
    double v = 0;
    for (size_t p = 0; p < s.exponents.size(); ++p)
      v += std::abs(s.coefficients[p]) * std::exp(-s.exponents[p] * r * r);
    return v * std::pow(r, s.l);
  };
  double r = 60.0;
  while (r > 0.0 && f(r) < thr)
    r -= 0.05;
  return r + 0.05;
}

} // namespace

XCPlan::XCPlan(const Basis &ao, const MolecularGrid &grid, const xc::Functional &f, XCOptions opts)
    : m_impl(std::make_unique<Impl>()) {
  auto &im = *m_impl;
  im.ao = ao;
  im.func = f;
  im.opts = opts;
  im.sized_fp64 = opts.precision == XCOptions::Precision::FP64;
  im.gga = f.family() != xc::Family::LDA;
  im.mgga = f.family() == xc::Family::MGGA;
  im.npoints = grid.npoints();
  im.grid = grid;
  if (ao.max_l() > max_l_ao)
    throw std::invalid_argument("kint::XCPlan: angular momentum beyond max_l_ao");

  const auto &gd = grid.device();
  auto bo = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, gd.batch_offset);
  auto bsph = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, gd.batch_sphere);
  auto hp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, gd.points);
  const int nb = grid.nbatches();
  const auto &sh = ao.shells();
  const int nsh = ao.nshells();

  // significant shells of every batch
  std::vector<double> ext(nsh);
  for (int s = 0; s < nsh; ++s)
    ext[s] = shell_extent(sh[s], opts.basis_threshold);
  std::vector<std::vector<int>> bshells(nb);
  for (int b = 0; b < nb; ++b)
    for (int s = 0; s < nsh; ++s) {
      const double dx = sh[s].center[0] - bsph(b, 0), dy = sh[s].center[1] - bsph(b, 1),
                   dz = sh[s].center[2] - bsph(b, 2);
      if (std::sqrt(dx * dx + dy * dy + dz * dz) - bsph(b, 3) < ext[s])
        bshells[b].push_back(s);
    }

  // chunks: recursive bisection of the batch centres
  const int ns_max = 2;
  std::vector<int> mark(nsh, -1);
  int stamp = 0;
  auto union_shells = [&](const std::vector<int> &bs, std::vector<int> *out) {
    ++stamp;
    int nf = 0;
    for (int b : bs)
      for (int s : bshells[b])
        if (mark[s] != stamp) {
          mark[s] = stamp;
          nf += nbf_shell(sh[s].l, ao.pure());
          if (out)
            out->push_back(s);
        }
    return nf;
  };
  std::vector<std::vector<int>> groups;
  std::vector<int> all(nb);
  std::iota(all.begin(), all.end(), 0);
  auto npts_of = [&](const std::vector<int> &bs) {
    int n = 0;
    for (int b : bs)
      n += bo(b + 1) - bo(b);
    return n;
  };
  auto split = [&](auto &&self, std::vector<int> bs) -> void {
    if (bs.empty())
      return;
    const int np = npts_of(bs);
    const bool fits = np <= opts.chunk_points &&
                      im.chunk_bytes(np, union_shells(bs, nullptr), ns_max) <= opts.workspace_limit;
    if (fits || bs.size() == 1) {
      groups.push_back(std::move(bs));
      return;
    }
    double mn[3] = {1e300, 1e300, 1e300}, mx[3] = {-1e300, -1e300, -1e300};
    for (int b : bs)
      for (int d = 0; d < 3; ++d) {
        mn[d] = std::min(mn[d], bsph(b, d));
        mx[d] = std::max(mx[d], bsph(b, d));
      }
    int ax = 0;
    for (int d = 1; d < 3; ++d)
      if (mx[d] - mn[d] > mx[ax] - mn[ax])
        ax = d;
    std::sort(bs.begin(), bs.end(), [&](int a, int b) { return bsph(a, ax) < bsph(b, ax); });
    // split at half the points
    size_t cut = 0;
    for (int acc = 0; cut < bs.size() && 2 * acc < np; ++cut)
      acc += bo(bs[cut] + 1) - bo(bs[cut]);
    cut = std::clamp<size_t>(cut, 1, bs.size() - 1);
    self(self, std::vector<int>(bs.begin(), bs.begin() + cut));
    self(self, std::vector<int>(bs.begin() + cut, bs.end()));
  };
  split(split, all);

  std::vector<double> hpts;
  std::vector<int> hshell, hfirst, hfmap;
  hpts.reserve(4 * size_t(im.npoints));
  const auto &fbf = ao.first_bf();
  for (auto &bs : groups) {
    Impl::Chunk c{};
    c.g0 = int(hpts.size() / 4);
    for (int b : bs)
      for (int g = bo(b); g < bo(b + 1); ++g) {
        for (int q = 0; q < 4; ++q)
          hpts.push_back(hp(g, q));
        im.source.push_back(grid.source_index().empty() ? g : grid.source_index()[g]);
      }
    c.np = int(hpts.size() / 4) - c.g0;
    std::vector<int> ss;
    union_shells(bs, &ss);
    std::sort(ss.begin(), ss.end());
    c.sh0 = int(hshell.size());
    c.nsh = int(ss.size());
    c.f0 = int(hfmap.size());
    int nf = 0;
    for (int s : ss) {
      hshell.push_back(s);
      hfirst.push_back(nf);
      const int n = nbf_shell(sh[s].l, ao.pure());
      for (int i = 0; i < n; ++i)
        hfmap.push_back(fbf[s] + i);
      nf += n;
    }
    c.nf = nf;
    if (c.np == 0 || c.nf == 0)
      continue;
    c.cb0 = int(im.chunk_batch.size());
    c.ncb = int(bs.size());
    im.chunk_batch.insert(im.chunk_batch.end(), bs.begin(), bs.end());
    im.max_np = std::max(im.max_np, c.np);
    im.max_nf = std::max(im.max_nf, c.nf);
    im.max_nsh = std::max(im.max_nsh, c.nsh);
    im.chunks.push_back(c);
  }
  auto upload = [](const auto &v, const char *name) {
    using T = typename std::decay_t<decltype(v)>::value_type;
    Kokkos::View<T *, MemSpace> d(name, std::max<size_t>(v.size(), 1));
    Kokkos::deep_copy(
        Kokkos::subview(d, std::make_pair(size_t(0), v.size())),
        Kokkos::View<const T *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
            v.data(), v.size()));
    return d;
  };
  im.pts = upload(hpts, "kint::xc::points");
  im.shell = upload(hshell, "kint::xc::shell");
  im.first = upload(hfirst, "kint::xc::first");
  im.fmap = upload(hfmap, "kint::xc::fmap");
  im.epoint = Kokkos::View<double *, MemSpace>("kint::xc::epoint", std::max(im.npoints, 1));
  im.npoint = Kokkos::View<double *, MemSpace>("kint::xc::npoint", std::max(im.npoints, 1));
  im.nl = f.nonlocal().b > 0;
  if (im.nl) {
    const size_t n = std::max(im.npoints, 1);
    im.nl_rho = Kokkos::View<double *, MemSpace>("kint::xc::nl_rho", n);
    im.nl_sigma = Kokkos::View<double *, MemSpace>("kint::xc::nl_sigma", n);
    im.nl_q = Kokkos::View<double *, MemSpace>("kint::xc::nl_q", 6 * n);
    im.nl_exc = Kokkos::View<double *, MemSpace>("kint::xc::nl_exc", n);
    im.nl_vrho = Kokkos::View<double *, MemSpace>("kint::xc::nl_vrho", n);
    im.nl_vsigma = Kokkos::View<double *, MemSpace>("kint::xc::nl_vsigma", n);
    im.nl_gpos = Kokkos::View<double *, MemSpace>("kint::xc::nl_gpos", 3 * n);
    im.nl_fhalf = Kokkos::View<double *, MemSpace>("kint::xc::nl_fhalf", n);
  }
  im.ws = Workspace(im.chunk_bytes(im.max_np, im.max_nf, ns_max));
}

XCPlan::~XCPlan() = default;
XCPlan::XCPlan(XCPlan &&) noexcept = default;
XCPlan &XCPlan::operator=(XCPlan &&) noexcept = default;
int XCPlan::nchunks() const { return int(m_impl->chunks.size()); }

void XCPlan::set_precision(XCOptions::Precision p) {
  if (m_impl->sized_fp64 && p != XCOptions::Precision::FP64)
    throw std::invalid_argument("kint::XCPlan: made for FP64, its workspace has no fp32 buffers");
  m_impl->opts.precision = p;
}

XCOptions::Precision XCPlan::precision() const { return m_impl->opts.precision; }
int XCPlan::max_chunk_functions() const { return m_impl->max_nf; }
double XCPlan::mean_chunk_functions() const {
  const auto &c = m_impl->chunks;
  double s = 0;
  for (const auto &x : c)
    s += x.nf;
  return c.empty() ? 0.0 : s / double(c.size());
}
double XCPlan::last_electrons() const { return m_impl->electrons; }
bool XCPlan::last_used_factors() const { return m_impl->used_factors; }
const XCPlan::Timings &XCPlan::last_timings() const { return m_impl->t; }

namespace {

// sum of x[0, n) in a fixed order: blocks of 1024 summed in order, then the
// block sums on the host
double ordered_sum(const Kokkos::View<double *, MemSpace> &x, int n) {
  constexpr int B = 1024;
  const int nb = (n + B - 1) / B;
  Kokkos::View<double *, MemSpace> part("kint::xc::partial", std::max(nb, 1));
  Kokkos::parallel_for(
      "kint::xc::ordered_sum", Range<>(0, nb), KOKKOS_LAMBDA(const int b) {
        double s = 0;
        const int e = Kokkos::min(n, (b + 1) * B);
        for (int i = b * B; i < e; ++i)
          s += x(i);
        part(b) = s;
      });
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, part);
  double s = 0;
  for (int b = 0; b < nb; ++b)
    s += h(b);
  return s;
}

} // namespace

namespace detail::xc {

// The functional at n points, its family and spin picking the kernel.
void evaluate_terms(const Terms &t, bool pol, kint::xc::Family fam, int n, const double *rho,
                    const double *sigma, const double *tau, double *exc, double *vrho,
                    double *vsigma, double *vtau) {
  using kint::xc::Family;
  auto run = [&](auto p, auto f) {
    detail::xc::evaluate<decltype(p)::value, decltype(f)::value>(t, n, rho, sigma, tau, exc, vrho,
                                                                 vsigma, vtau);
  };
  auto by_family = [&](auto p) {
    switch (fam) {
    case Family::LDA:
      run(p, std::integral_constant<Family, Family::LDA>{});
      break;
    case Family::GGA:
      run(p, std::integral_constant<Family, Family::GGA>{});
      break;
    case Family::MGGA:
      run(p, std::integral_constant<Family, Family::MGGA>{});
      break;
    }
  };
  if (pol)
    by_family(std::true_type{});
  else
    by_family(std::false_type{});
}

} // namespace detail::xc

double XCPlan::vxc(const std::vector<Matrix> &D, std::vector<Matrix> &V) const {
  return vxc(D, V, {});
}

double XCPlan::energy(const std::vector<Matrix> &D) const {
  std::vector<Matrix> V;
  m_impl->energy_only = true;
  struct Reset {
    bool &b;
    ~Reset() { b = false; }
  } reset{m_impl->energy_only};
  return vxc(D, V, {});
}

namespace {

// VV10's energy per electron and potentials at every point, from the total
// density and sigma the density pass left in nl_rho and nl_sigma.
template <typename Impl> void nonlocal_terms(const Impl &im) {
  const auto nl = im.func.nonlocal();
  constexpr double pi = Kokkos::numbers::pi;
  const double kappa_f = nl.b * 1.5 * pi * std::pow(9.0 * pi, -1.0 / 6.0);
  const double beta = std::pow(3.0 / (nl.b * nl.b), 0.75) / 32.0;
  const int n = im.npoints;
  Kokkos::parallel_for("kint::xc::vv10_prep", Range<>(0, n),
                       detail::xc::VV10Prep{im.pts.data(), im.nl_rho.data(), im.nl_sigma.data(),
                                            nl.C, kappa_f, im.nl_q.data()});
  auto run = [&](auto r, auto grad) {
    using K = detail::xc::VV10Pairs<decltype(r), decltype(grad)::value>;
    Kokkos::parallel_for("kint::xc::vv10_pairs",
                         typename K::Policy((n + K::TEAM - 1) / K::TEAM, K::TEAM)
                             .set_scratch_size(0, Kokkos::PerTeam(K::scratch())),
                         K{im.nl_q.data(), im.nl_rho.data(), im.nl_sigma.data(), n, nl.C, beta,
                           im.nl_exc.data(), im.nl_vrho.data(), im.nl_vsigma.data(),
                           im.nl_gpos.data(), im.nl_fhalf.data()});
  };
  auto by_grad = [&](auto r) {
    if (im.nl_grad)
      run(r, std::true_type{});
    else
      run(r, std::false_type{});
  };
  if (im.opts.precision != XCOptions::Precision::FP64)
    by_grad(float{});
  else
    by_grad(double{});
}

// VV10's terms (ne, nvr, nvs at the chunk's points) added to the functional's.
void add_nonlocal(const double *ne, const double *nvr, const double *nvs, int np, int ns, double *e,
                  double *vr, double *vs) {
  Kokkos::parallel_for(
      "kint::xc::vv10_add", Range<>(0, np), KOKKOS_LAMBDA(const int g) {
        e[g] += ne[g];
        if (ns == 2) {
          vr[2 * g] += nvr[g];
          vr[2 * g + 1] += nvr[g];
          vs[3 * g] += nvs[g];
          vs[3 * g + 1] += 2.0 * nvs[g];
          vs[3 * g + 2] += nvs[g];
        } else {
          vr[g] += nvr[g];
          vs[g] += nvs[g];
        }
      });
}

} // namespace

namespace {

// Whether L L^T reproduces D to rounding: max |D - L L^T| <= 1e-10 max |D|
// D_loc[i + nf j] = D_s(fm[i], fm[j]) (spin s at column block s), or with
// ra >= 0 the factors' rows L_loc[i + nf k] = L_a(fm[i], k) for k < ra, else
// L_b(fm[i], k - ra); in T.
template <typename T> struct Gather {
  Matrix L0, L1, D0, D1;
  const int *fm;
  int nf, ra;
  bool pol;
  T *dl;
  KINT_FN void operator()(const int i, const int j) const {
    if (ra >= 0) {
      dl[i + size_t(nf) * j] = T(j < ra ? L0(fm[i], j) : L1(fm[i], j - ra));
    } else {
      dl[i + size_t(nf) * j] = T(D0(fm[i], fm[j]));
      if (pol)
        dl[i + size_t(nf) * (j + nf)] = T(D1(fm[i], fm[j]));
    }
  }
};

bool factor_matches(const Matrix &D, const Matrix &L, linalg::Precision prec) {
  const int n = int(D.extent(0)), r = int(L.extent(1));
  if (L.extent(0) != size_t(n))
    return false;
  Matrix R(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::xc::residual"), n, n);
  Kokkos::deep_copy(R, D);
  if (r > 0)
    linalg::gemm(linalg::Op::N, linalg::Op::T, n, n, r, -1.0, L.data(), n, L.data(), n, 1.0,
                 R.data(), n, prec);
  double dmax = 0, rmax = 0;
  Kokkos::parallel_reduce(
      "kint::xc::factor_check", Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>({0, 0}, {n, n}),
      KOKKOS_LAMBDA(const int i, const int j, double &dm, double &rm) {
        dm = Kokkos::max(dm, Kokkos::abs(D(i, j)));
        rm = Kokkos::max(rm, Kokkos::abs(R(i, j)));
      },
      Kokkos::Max<double>(dmax), Kokkos::Max<double>(rmax));
  return rmax <= 1e-10 * dmax;
}

} // namespace

double XCPlan::vxc(const std::vector<Matrix> &D, std::vector<Matrix> &V,
                   const std::vector<Matrix> &L) const {
  const auto &im = *m_impl;
  const int ns = int(D.size());
  if (ns != 1 && ns != 2)
    throw std::invalid_argument("kint::XCPlan::vxc: one or two densities");
  const int nbf = im.ao.nbf();
  V.resize(ns);
  for (int s = 0; s < ns; ++s) {
    if (V[s].extent(0) != size_t(nbf) || V[s].extent(1) != size_t(nbf))
      V[s] = Matrix("kint::xc::V", nbf, nbf);
    else
      Kokkos::deep_copy(V[s], 0.0);
  }
  const bool gga = im.gga, mgga = im.mgga;
  const bool mixed = im.opts.precision != XCOptions::Precision::FP64;
  const bool fp32_density = im.opts.precision == XCOptions::Precision::FP32;
  const bool pol = ns == 2;
  const auto prec = device_fp64_weak ? linalg::Precision::FP64Emulated : linalg::Precision::FP64;
  const int nq = gga ? 4 : 1, nqf = mgga ? 4 : 1;

  im.t = Timings{};
  const bool prof = detail::profiling();
  Kokkos::Timer total, timer;
  auto lap = [&](double &acc) {
    if (prof) {
      ExecSpace().fence();
      acc += timer.seconds();
      timer.reset();
    }
  };

  // the factors, if they reproduce the densities: columns [0, ra) spin a,
  // [ra, R) spin b
  const bool always = im.opts.factors == XCOptions::Factors::Always;
  // emulated fp64 runs the skinny factored product slowly, which only a
  // meta-GGA's four-fold [X; dX] D product outweighs; fp32 runs it at speed
  bool factored = int(L.size()) == ns && (always || !device_fp64_weak || mgga || fp32_density);
  for (int s = 0; factored && s < ns; ++s)
    factored = factor_matches(D[s], L[s], prec);
  im.used_factors = false;
  const int ra = factored ? int(L[0].extent(1)) : 0;
  const int R = factored ? ra + (pol ? int(L[1].extent(1)) : 0) : 0;
  Matrix L0 = factored ? L[0] : Matrix(), L1 = factored && pol ? L[1] : L0;
  lap(im.t.gather);

  const detail::xc::Terms terms = detail::xc::terms_of(im.func.terms());
  const Basis::Device bs = im.ao.device();
  const bool pure = im.ao.pure();
  const double *ptsd = im.pts.data();
  const int *fmapd = im.fmap.data();
  double *ep = im.epoint.data(), *npd = im.npoint.data();
  Matrix D0 = D[0], D1 = pol ? D[1] : D[0];
  Matrix V0 = V[0], V1 = pol ? V[1] : V[0];

  // with a nonlocal term, a first pass of the densities alone (stage 0), the
  // term from all of them, then the full pass (stage 1)
  for (int stage = im.nl ? 0 : 1; stage < 2; ++stage) {
    if (stage == 1 && im.nl) {
      lap(im.t.density);
      nonlocal_terms(im);
      lap(im.t.functional);
    }
#if !KINT_DEVICE && defined(_OPENMP)
    const int max_nt = std::max(1, Kokkos::DefaultHostExecutionSpace().concurrency());
    if (int(im.chunks.size()) >= 4 && max_nt > 1) {
      const size_t cb = im.chunk_bytes(im.max_np, im.max_nf, 2);
      const int mem_cap = int((size_t(2) << 30) / std::max<size_t>(1, cb));
      linalg::SingleThreadBlas st_blas;
      if (st_blas.active && mem_cap >= 2) {
        const int nt = std::min({max_nt, int(im.chunks.size()), mem_cap});
        if (int(im.host_ws.size()) < nt) {
          im.host_ws.reserve(nt);
          while (int(im.host_ws.size()) < nt)
            im.host_ws.emplace_back(cb);
        }
        const size_t nn = size_t(nbf) * nbf;
        std::vector<std::vector<double>> tv;
        if (stage == 1 && !im.energy_only)
          tv.assign(nt, std::vector<double>(nn * ns, 0.0));
        std::vector<uint8_t> used_l_thr(nt, 0);
        const int nchunks = int(im.chunks.size());
        auto as = [](auto tag, auto &buf) { return reinterpret_cast<decltype(tag) *>(buf.data()); };
        auto typed = [&](auto f) {
          if (fp32_density)
            f(float{});
          else
            f(double{});
        };
        const double *nl_e = im.nl ? im.nl_exc.data() : nullptr;
        const double *nl_vr = im.nl ? im.nl_vrho.data() : nullptr;
        const double *nl_vs = im.nl ? im.nl_vsigma.data() : nullptr;
        double *nl_r = im.nl ? im.nl_rho.data() : nullptr;
        double *nl_s = im.nl ? im.nl_sigma.data() : nullptr;
        const int *shelld = im.shell.data(), *firstd = im.first.data();

#pragma omp parallel num_threads(nt)
        {
          const int tid = omp_get_thread_num();
          Workspace &ws = im.host_ws[tid];
          double *vt0 = (stage == 1 && !im.energy_only) ? tv[tid].data() : nullptr;
          double *vt1 = (vt0 && pol) ? (vt0 + nn) : nullptr;
          std::vector<int> idx_pos, idx_neg;
          std::vector<double> wt_pos, wt_neg;
          idx_pos.reserve(im.max_np);
          idx_neg.reserve(im.max_np);
          wt_pos.reserve(im.max_np);
          wt_neg.reserve(im.max_np);

#pragma omp for schedule(dynamic, 2)
          for (int ci = 0; ci < nchunks; ++ci) {
            const auto &c = im.chunks[ci];
            Workspace::Frame frame(ws);
            const int np = c.np, nf = c.nf;
            const size_t pf = size_t(np) * nf;
            const int ldx = nq * np, ldf = nqf * np;
            const bool use_l = factored && nq * R < nqf * ns * nf;
            if (use_l)
              used_l_thr[tid] = 1;
            auto X = ws.take<double>(pf * nq);
            auto F = ws.take<double>(pf * nqf * ns);
            auto Dl = ws.take<double>(size_t(nf) * nf * ns);
            auto Vl = ws.take<double>(size_t(nf) * nf * ns);
            auto rho = ws.take<double>(size_t(np) * ns);
            auto sigma = ws.take<double>(size_t(np) * 3);
            auto exc = ws.take<double>(size_t(np));
            auto vrho = ws.take<double>(size_t(np) * ns);
            auto vsigma = ws.take<double>(size_t(np) * 3);
            auto grad = ws.take<double>(size_t(np) * 3 * ns);
            auto tau = ws.take<double>(size_t(np) * ns);
            auto vtau = ws.take<double>(size_t(np) * ns);
            const double *cp = ptsd + 4 * size_t(c.g0);
            const int *fm = fmapd + c.f0;

            // gather
            typed([&](auto t) {
              using T = decltype(t);
              T *dl = as(t, Dl);
              const int nc = use_l ? R : nf;
              const int ra_l = use_l ? ra : -1;
              for (int j = 0; j < nc; ++j) {
                T *dst = dl + size_t(nf) * j;
                if (ra_l >= 0) {
                  const Matrix &Ls = j < ra_l ? L0 : L1;
                  const int jj = j < ra_l ? j : j - ra_l;
                  for (int i = 0; i < nf; ++i)
                    dst[i] = T(Ls(fm[i], jj));
                } else {
                  const int fj = fm[j];
                  for (int i = 0; i < nf; ++i)
                    dst[i] = T(D0(fm[i], fj));
                  if (pol) {
                    T *dst1 = dl + size_t(nf) * (j + nf);
                    for (int i = 0; i < nf; ++i)
                      dst1[i] = T(D1(fm[i], fj));
                  }
                }
              }
            });

            // collocation
            typed([&](auto t) {
              using T = decltype(t);
              if (gga) {
                using K = detail::xc::CollocationSimd<1, T>;
                const int ntiles = (np + K::TILE - 1) / K::TILE;
                K k{bs, pure, cp, shelld + c.sh0, firstd + c.sh0, np, ntiles, ldx, size_t(np),
                    as(t, X)};
                for (int idx = 0; idx < c.nsh * ntiles; ++idx)
                  k(idx);
              } else {
                using K = detail::xc::CollocationSimd<0, T>;
                const int ntiles = (np + K::TILE - 1) / K::TILE;
                K k{bs, pure, cp, shelld + c.sh0, firstd + c.sh0, np, ntiles, ldx, size_t(np),
                    as(t, X)};
                for (int idx = 0; idx < c.nsh * ntiles; ++idx)
                  k(idx);
              }
            });

            // F = X D_loc or Y = [X; dX] L_loc
            typed([&](auto t) {
              using T = decltype(t);
              const int m = use_l ? ldx : ldf, n = use_l ? R : nf * ns;
              if constexpr (std::is_same_v<T, float>)
                linalg::gemm(linalg::Op::N, linalg::Op::N, m, n, nf, 1.0f, as(t, X), ldx,
                             as(t, Dl), nf, 0.0f, as(t, F), m);
              else
                linalg::gemm(linalg::Op::N, linalg::Op::N, m, n, nf, 1.0, X.data(), ldx, Dl.data(),
                             nf, 0.0, F.data(), m, prec);
            });

            // density
            {
              const detail::xc::DensityOut out{np, ns, rho.data(), sigma.data(), grad.data(),
                                               tau.data()};
              typed([&](auto t) {
                using T = decltype(t);
                const T *x = as(t, X), *y = as(t, F);
                constexpr int B = detail::xc::DensityBlocked<0, T>::B;
                const int nb = (np + B - 1) / B;
                if (use_l) {
                  if (mgga) {
                    detail::xc::DensityFactoredBlocked<2, T> dk{y, ldx, ra, R, out};
                    for (int b = 0; b < nb; ++b)
                      dk(b);
                  } else if (gga) {
                    detail::xc::DensityFactoredBlocked<1, T> dk{y, ldx, ra, R, out};
                    for (int b = 0; b < nb; ++b)
                      dk(b);
                  } else {
                    detail::xc::DensityFactoredBlocked<0, T> dk{y, ldx, ra, R, out};
                    for (int b = 0; b < nb; ++b)
                      dk(b);
                  }
                } else {
                  if (mgga) {
                    detail::xc::DensityBlocked<2, T> dk{x, y, ldx, ldf, nf, out};
                    for (int b = 0; b < nb; ++b)
                      dk(b);
                  } else if (gga) {
                    detail::xc::DensityBlocked<1, T> dk{x, y, ldx, ldf, nf, out};
                    for (int b = 0; b < nb; ++b)
                      dk(b);
                  } else {
                    detail::xc::DensityBlocked<0, T> dk{x, y, ldx, ldf, nf, out};
                    for (int b = 0; b < nb; ++b)
                      dk(b);
                  }
                }
              });
            }

            if (stage == 0) {
              const double *r = rho.data(), *sg = sigma.data();
              double *nr = nl_r + c.g0, *ns_ = nl_s + c.g0;
              for (int g = 0; g < np; ++g) {
                if (ns == 2) {
                  nr[g] = r[2 * g] + r[2 * g + 1];
                  ns_[g] = sg[3 * g] + 2.0 * sg[3 * g + 1] + sg[3 * g + 2];
                } else {
                  nr[g] = r[g];
                  ns_[g] = sg[g];
                }
              }
              continue;
            }

            // functional
            evaluate_terms(terms, pol, im.func.family(), np, rho.data(), sigma.data(), tau.data(),
                           exc.data(), vrho.data(), vsigma.data(), vtau.data());
            if (im.nl) {
              const double *ne = nl_e + c.g0, *nvr = nl_vr + c.g0, *nvs = nl_vs + c.g0;
              double *e = exc.data(), *vr = vrho.data(), *vs = vsigma.data();
              for (int g = 0; g < np; ++g) {
                e[g] += ne[g];
                if (ns == 2) {
                  vr[2 * g] += nvr[g];
                  vr[2 * g + 1] += nvr[g];
                  vs[3 * g] += nvs[g];
                  vs[3 * g + 1] += 2.0 * nvs[g];
                  vs[3 * g + 2] += nvs[g];
                } else {
                  vr[g] += nvr[g];
                  vs[g] += nvs[g];
                }
              }
            }
            {
              const double *r = rho.data(), *e = exc.data();
              const int g0 = c.g0;
              for (int g = 0; g < np; ++g) {
                double n = r[size_t(ns) * g];
                if (ns == 2)
                  n += r[size_t(ns) * g + 1];
                const double wn = cp[4 * g + 3] * n;
                ep[g0 + g] = wn * e[g];
                npd[g0 + g] = wn;
              }
            }
            if (im.energy_only)
              continue;

            // potential & Vl = X^T W
            auto potential_serial = [&](auto *w) {
              using TW = std::remove_pointer_t<decltype(w)>;
              auto coef = ws.take<double>(size_t(np) * 5 * ns);
              TW *cf = reinterpret_cast<TW *>(coef.data());
              typed([&](auto t) {
                using T = decltype(t);
                auto run = [&](auto k) {
                  constexpr int K = decltype(k)::value;
                  detail::xc::PotentialCoefficients<K, TW> pc{
                      cp, vrho.data(), vsigma.data(), grad.data(), vtau.data(), np, ns, cf};
                  for (int g = 0; g < np; ++g)
                    pc(g);
                  detail::xc::PotentialCols<K, TW, T> pw{as(t, X), cf, ldx, np, nf, ns, ldf, w};
                  for (int f = 0; f < nf; ++f)
                    pw(f);
                };
                if (mgga)
                  run(std::integral_constant<int, 2>{});
                else if (gga)
                  run(std::integral_constant<int, 1>{});
                else
                  run(std::integral_constant<int, 0>{});
              });
            };
            if (mixed) {
              auto Wf = ws.take<float>(pf * nqf * ns);
              auto Vf = ws.take<float>(size_t(nf) * nf * ns);
              potential_serial(Wf.data());
              const float *xf = nullptr;
              int ldxf = ldx;
              if (fp32_density) {
                xf = reinterpret_cast<const float *>(X.data());
              } else {
                auto Xf = ws.take<float>(pf * nqf);
                const double *x = X.data();
                float *xo = Xf.data();
                for (int f = 0; f < nf; ++f) {
                  const double *xc = x + size_t(ldx) * f;
                  float *oc = xo + size_t(ldf) * f;
                  for (int p = 0; p < ldf; ++p)
                    oc[p] = float(xc[p]);
                }
                xf = Xf.data();
                ldxf = ldf;
              }
              constexpr int kb = 1024;
              const float *vf = Vf.data();
              double *vl = Vl.data();
              const size_t nv = size_t(nf) * nf * ns;
              for (int k0 = 0; k0 < ldf; k0 += kb) {
                const int kn = std::min(kb, ldf - k0);
                linalg::gemm(linalg::Op::T, linalg::Op::N, nf, nf * ns, kn, 1.0f, xf + k0, ldxf,
                             Wf.data() + k0, ldf, 0.0f, Vf.data(), nf);
                if (k0 == 0)
                  for (size_t i = 0; i < nv; ++i)
                    vl[i] = double(vf[i]);
                else
                  for (size_t i = 0; i < nv; ++i)
                    vl[i] += double(vf[i]);
              }
            } else {
              auto W = ws.take<double>(pf * nqf * ns);
              if (mgga || !gga) {
                auto coef = ws.take<double>(size_t(np) * 5 * ns);
                double *cf = coef.data();
                if (mgga) {
                  detail::xc::PotentialCoefficients<2, double> pc{
                      cp, vrho.data(), vsigma.data(), grad.data(), vtau.data(), np, ns, cf};
                  for (int g = 0; g < np; ++g)
                    pc(g);
                  double *w0_all = W.data();
                  const double *xd = X.data();
                  for (int f = 0; f < nf; ++f) {
                    const double *x0 = xd + size_t(ldx) * f;
                    const double *x1 = x0 + np, *x2 = x0 + 2 * size_t(np),
                                 *x3 = x0 + 3 * size_t(np);
                    for (int s = 0; s < ns; ++s) {
                      const double *c0 = cf + size_t(5) * s * np;
                      const double *c1 = c0 + np, *c2 = c0 + 2 * size_t(np),
                                   *c3 = c0 + 3 * size_t(np);
                      double *w0 = w0_all + size_t(np) * (size_t(nf) * s + f);
                      for (int g = 0; g < np; ++g)
                        w0[g] = c0[g] * x0[g] + c1[g] * x1[g] + c2[g] * x2[g] + c3[g] * x3[g];
                    }
                  }
                } else {
                  detail::xc::PotentialCoefficients<0, double> pc{
                      cp, vrho.data(), vsigma.data(), grad.data(), vtau.data(), np, ns, cf};
                  for (int g = 0; g < np; ++g)
                    pc(g);
                }
                double *zbuf = mgga ? W.data() + pf * ns : W.data();
                const double *xd = X.data();
                const int ncomp = mgga ? 3 : 1;
                for (int s = 0; s < ns; ++s) {
                  const double *cs = mgga ? (cf + (size_t(5) * s + 4) * np) : (cf + size_t(s) * np);
                  idx_pos.clear();
                  idx_neg.clear();
                  wt_pos.clear();
                  wt_neg.clear();
                  for (int g = 0; g < np; ++g) {
                    const double v = cs[g];
                    if (v > 0.0) {
                      idx_pos.push_back(g);
                      wt_pos.push_back(std::sqrt(v));
                    } else if (v < 0.0) {
                      idx_neg.push_back(g);
                      wt_neg.push_back(std::sqrt(-v));
                    }
                  }
                  const int npos = int(idx_pos.size()), nneg = int(idx_neg.size());
                  const int kp = ncomp * npos, kn = ncomp * nneg;
                  double *zp_all = zbuf;
                  double *zn_all = zbuf + size_t(kp) * nf;
                  const int *ipd = idx_pos.data(), *ind = idx_neg.data();
                  const double *wpd = wt_pos.data(), *wnd = wt_neg.data();
                  if (npos > 0 || nneg > 0) {
                    for (int f = 0; f < nf; ++f) {
                      const double *xf = xd + size_t(ldx) * f;
                      if (mgga) {
                        const double *x1 = xf + np, *x2 = xf + 2 * size_t(np),
                                     *x3 = xf + 3 * size_t(np);
                        if (npos > 0) {
                          double *zp = zp_all + size_t(kp) * f;
                          for (int k = 0; k < npos; ++k) {
                            const int g = ipd[k];
                            const double wt = wpd[k];
                            zp[k] = wt * x1[g];
                            zp[npos + k] = wt * x2[g];
                            zp[2 * npos + k] = wt * x3[g];
                          }
                        }
                        if (nneg > 0) {
                          double *zn = zn_all + size_t(kn) * f;
                          for (int k = 0; k < nneg; ++k) {
                            const int g = ind[k];
                            const double wt = wnd[k];
                            zn[k] = wt * x1[g];
                            zn[nneg + k] = wt * x2[g];
                            zn[2 * nneg + k] = wt * x3[g];
                          }
                        }
                      } else {
                        if (npos > 0) {
                          double *zp = zp_all + size_t(kp) * f;
                          for (int k = 0; k < npos; ++k)
                            zp[k] = wpd[k] * xf[ipd[k]];
                        }
                        if (nneg > 0) {
                          double *zn = zn_all + size_t(kn) * f;
                          for (int k = 0; k < nneg; ++k)
                            zn[k] = wnd[k] * xf[ind[k]];
                        }
                      }
                    }
                  }
                  double *vls = Vl.data() + size_t(nf) * nf * s;
                  if (npos > 0)
                    linalg::syrk_lower(linalg::Op::T, nf, kp, 1.0, zp_all, kp, 0.0, vls, nf);
                  if (nneg > 0)
                    linalg::syrk_lower(linalg::Op::T, nf, kn, -1.0, zn_all, kn,
                                       npos > 0 ? 1.0 : 0.0, vls, nf);
                  if (npos == 0 && nneg == 0) {
                    std::memset(vls, 0, size_t(nf) * nf * sizeof(double));
                  } else {
                    for (int j = 0; j < nf; ++j)
                      for (int i = 0; i < j; ++i)
                        vls[i + size_t(nf) * j] = vls[j + size_t(nf) * i];
                  }
                }
                if (mgga)
                  linalg::gemm(linalg::Op::T, linalg::Op::N, nf, nf * ns, np, 1.0, X.data(), ldx,
                               W.data(), np, 1.0, Vl.data(), nf, prec);
              } else {
                potential_serial(W.data());
                linalg::gemm(linalg::Op::T, linalg::Op::N, nf, nf * ns, ldf, 1.0, X.data(), ldx,
                             W.data(), ldf, 0.0, Vl.data(), nf, prec);
              }
            }

            // scatter into thread-local V accumulator
            const double *vl = Vl.data();
            for (int j = 0; j < nf; ++j) {
              const size_t col = size_t(nbf) * fm[j];
              double *dst0 = vt0 + col;
              const double *src0 = vl + size_t(nf) * j;
              for (int i = 0; i < nf; ++i)
                dst0[fm[i]] += src0[i];
              if (pol) {
                double *dst1 = vt1 + col;
                const double *src1 = vl + size_t(nf) * (j + nf);
                for (int i = 0; i < nf; ++i)
                  dst1[fm[i]] += src1[i];
              }
            }
          }
        }
        for (uint8_t u : used_l_thr)
          im.used_factors |= (u != 0);
        if (stage == 1 && !im.energy_only) {
          Kokkos::parallel_for("kint::xc::reduce_v", Range<>(0, nbf), [&](const int j) {
            const size_t col = size_t(nbf) * j;
            for (int tid = 0; tid < nt; ++tid) {
              const double *s0 = tv[tid].data() + col;
              for (int i = 0; i < nbf; ++i)
                V0(i, j) += s0[i];
              if (pol) {
                const double *s1 = tv[tid].data() + nn + col;
                for (int i = 0; i < nbf; ++i)
                  V1(i, j) += s1[i];
              }
            }
          });
        }
        lap(im.t.products);
        continue;
      }
    }
#endif
    for (const auto &c : im.chunks) {
      Workspace::Frame frame(im.ws);
      const int np = c.np, nf = c.nf;
      const size_t pf = size_t(np) * nf;
      const int ldx = nq * np;
      // F = X D_s, or [X; dX] D_s for a meta-GGA (ldf rows), and W alike
      const int ldf = nqf * np;
      // the factored density's products, nq np nf R flops, against
      // nqf np nf nf ns; Y = [X; dX] L takes F's workspace, which bounds R even
      // when Always
      const bool use_l = factored && nq * R < nqf * ns * nf;
      im.used_factors |= use_l;
      // X, F and D_loc are float in FP32 (no conversions, in the first half
      // of their buffers), else double; typed(f) calls f with that type
      auto X = im.ws.take<double>(pf * nq);
      auto F = im.ws.take<double>(pf * nqf * ns);         // F, or Y = [X; dX] L
      auto Dl = im.ws.take<double>(size_t(nf) * nf * ns); // D_loc, or L_loc
      auto Vl = im.ws.take<double>(size_t(nf) * nf * ns);
      auto rho = im.ws.take<double>(size_t(np) * ns);
      auto sigma = im.ws.take<double>(size_t(np) * 3);
      auto exc = im.ws.take<double>(size_t(np));
      auto vrho = im.ws.take<double>(size_t(np) * ns);
      auto vsigma = im.ws.take<double>(size_t(np) * 3);
      auto grad = im.ws.take<double>(size_t(np) * 3 * ns);
      auto tau = im.ws.take<double>(size_t(np) * ns);
      auto vtau = im.ws.take<double>(size_t(np) * ns);
      const double *cp = ptsd + 4 * size_t(c.g0);
      const int *fm = fmapd + c.f0;

      auto typed = [&](auto f) {
        if (fp32_density)
          f(float{});
        else
          f(double{});
      };
      auto as = [](auto tag, auto &buf) { return reinterpret_cast<decltype(tag) *>(buf.data()); };
      // D_loc, or L_loc = the factors' rows of the chunk's functions
      typed([&](auto t) {
        using T = decltype(t);
        const int nc = use_l ? R : nf;
        if constexpr (!device_build) {
          T *dl = as(t, Dl);
          const int ra_l = use_l ? ra : -1;
          Kokkos::parallel_for(
              "kint::xc::gather", Range<>(0, nc), [&](const int j) {
                T *dst = dl + size_t(nf) * j;
                if (ra_l >= 0) {
                  const Matrix &Ls = j < ra_l ? L0 : L1;
                  const int jj = j < ra_l ? j : j - ra_l;
                  for (int i = 0; i < nf; ++i)
                    dst[i] = T(Ls(fm[i], jj));
                } else {
                  const int fj = fm[j];
                  for (int i = 0; i < nf; ++i)
                    dst[i] = T(D0(fm[i], fj));
                  if (pol) {
                    T *dst1 = dl + size_t(nf) * (j + nf);
                    for (int i = 0; i < nf; ++i)
                      dst1[i] = T(D1(fm[i], fj));
                  }
                }
              });
        } else {
          Kokkos::parallel_for(
              "kint::xc::gather",
              Kokkos::MDRangePolicy<ExecSpace,
                                    Kokkos::Rank<2, Kokkos::Iterate::Left, Kokkos::Iterate::Left>>(
                  {0, 0}, {nf, nc}),
              Gather<T>{L0, L1, D0, D1, fm, nf, use_l ? ra : -1, pol, as(t, Dl)});
        }
      });
      lap(im.t.gather);
      // [X; dX], stacked: X[q np + g + ldx f]
      {
#if !KINT_DEVICE
        typed([&](auto t) {
          using T = decltype(t);
          if (gga) {
            using K = detail::xc::CollocationSimd<1, T>;
            const int nt = (np + K::TILE - 1) / K::TILE;
            Kokkos::parallel_for("kint::xc::collocation", Range<>(0, c.nsh * nt),
                                 K{bs, pure, cp, im.shell.data() + c.sh0, im.first.data() + c.sh0,
                                   np, nt, ldx, size_t(np), as(t, X)});
          } else {
            using K = detail::xc::CollocationSimd<0, T>;
            const int nt = (np + K::TILE - 1) / K::TILE;
            Kokkos::parallel_for("kint::xc::collocation", Range<>(0, c.nsh * nt),
                                 K{bs, pure, cp, im.shell.data() + c.sh0, im.first.data() + c.sh0,
                                   np, nt, ldx, size_t(np), as(t, X)});
          }
        });
#else
        auto launch = [&](auto k) {
          Kokkos::parallel_for(
              "kint::xc::collocation",
              Kokkos::MDRangePolicy<ExecSpace,
                                    Kokkos::Rank<2, Kokkos::Iterate::Left, Kokkos::Iterate::Left>>(
                  {0, 0}, {np, c.nsh}),
              k);
        };
        typed([&](auto t) {
          using T = decltype(t);
          if (gga)
            launch(detail::xc::Collocation<1, T>{bs, pure, cp, im.shell.data() + c.sh0,
                                                 im.first.data() + c.sh0, ldx, size_t(np),
                                                 as(t, X)});
          else
            launch(detail::xc::Collocation<0, T>{bs, pure, cp, im.shell.data() + c.sh0,
                                                 im.first.data() + c.sh0, ldx, size_t(np),
                                                 as(t, X)});
        });
#endif
      }
      lap(im.t.collocation);
      // densities
      typed([&](auto t) {
        using T = decltype(t);
        const int m = use_l ? ldx : ldf, n = use_l ? R : nf * ns;
        if constexpr (std::is_same_v<T, float>)
          linalg::gemm(linalg::Op::N, linalg::Op::N, m, n, nf, 1.0f, as(t, X), ldx, as(t, Dl), nf,
                       0.0f, as(t, F), m);
        else
          linalg::gemm(linalg::Op::N, linalg::Op::N, m, n, nf, 1.0, X.data(), ldx, Dl.data(), nf,
                       0.0, F.data(), m, prec);
      });
      lap(im.t.products);
      {
        const detail::xc::DensityOut out{np, ns, rho.data(), sigma.data(), grad.data(), tau.data()};
#if !KINT_DEVICE
        typed([&](auto t) {
          using T = decltype(t);
          const T *x = as(t, X), *y = as(t, F);
          constexpr int B = detail::xc::DensityBlocked<0, T>::B;
          const int nb = (np + B - 1) / B;
          if (use_l) {
            if (mgga)
              Kokkos::parallel_for("kint::xc::density", Range<>(0, nb),
                                   detail::xc::DensityFactoredBlocked<2, T>{y, ldx, ra, R, out});
            else if (gga)
              Kokkos::parallel_for("kint::xc::density", Range<>(0, nb),
                                   detail::xc::DensityFactoredBlocked<1, T>{y, ldx, ra, R, out});
            else
              Kokkos::parallel_for("kint::xc::density", Range<>(0, nb),
                                   detail::xc::DensityFactoredBlocked<0, T>{y, ldx, ra, R, out});
          } else {
            if (mgga)
              Kokkos::parallel_for("kint::xc::density", Range<>(0, nb),
                                   detail::xc::DensityBlocked<2, T>{x, y, ldx, ldf, nf, out});
            else if (gga)
              Kokkos::parallel_for("kint::xc::density", Range<>(0, nb),
                                   detail::xc::DensityBlocked<1, T>{x, y, ldx, ldf, nf, out});
            else
              Kokkos::parallel_for("kint::xc::density", Range<>(0, nb),
                                   detail::xc::DensityBlocked<0, T>{x, y, ldx, ldf, nf, out});
          }
        });
#else
        auto launch = [&](auto d) {
          using Dk = decltype(d);
          if (ns == 1) {
            using Tk = detail::xc::DensityTeams<Dk, 1>;
            Kokkos::parallel_for("kint::xc::density",
                                 typename Tk::Policy((np + Tk::P - 1) / Tk::P, Tk::P * Tk::S)
                                     .set_scratch_size(0, Kokkos::PerTeam(Tk::scratch())),
                                 Tk{d});
          } else {
            using Tk = detail::xc::DensityTeams<Dk, 2>;
            Kokkos::parallel_for("kint::xc::density",
                                 typename Tk::Policy((np + Tk::P - 1) / Tk::P, Tk::P * Tk::S)
                                     .set_scratch_size(0, Kokkos::PerTeam(Tk::scratch())),
                                 Tk{d});
          }
        };
        typed([&](auto t) {
          using T = decltype(t);
          const T *x = as(t, X), *y = as(t, F);
          if (use_l) {
            if (mgga)
              launch(detail::xc::DensityFactored<2, T>{y, ldx, ra, R, out});
            else if (gga)
              launch(detail::xc::DensityFactored<1, T>{y, ldx, ra, R, out});
            else
              launch(detail::xc::DensityFactored<0, T>{y, ldx, ra, R, out});
          } else {
            if (mgga)
              launch(detail::xc::Density<2, T>{x, y, ldx, ldf, nf, out});
            else if (gga)
              launch(detail::xc::Density<1, T>{x, y, ldx, ldf, nf, out});
            else
              launch(detail::xc::Density<0, T>{x, y, ldx, ldf, nf, out});
          }
        });
#endif
      }
      lap(im.t.density);
      if (stage == 0) {
        const double *r = rho.data(), *sg = sigma.data();
        double *nr = im.nl_rho.data() + c.g0, *ns_ = im.nl_sigma.data() + c.g0;
        Kokkos::parallel_for(
            "kint::xc::vv10_density", Range<>(0, np), KOKKOS_LAMBDA(const int g) {
              if (ns == 2) {
                nr[g] = r[2 * g] + r[2 * g + 1];
                ns_[g] = sg[3 * g] + 2.0 * sg[3 * g + 1] + sg[3 * g + 2];
              } else {
                nr[g] = r[g];
                ns_[g] = sg[g];
              }
            });
        continue;
      }
      // functional, and the chunk's energy and electron count per point
      evaluate_terms(terms, pol, im.func.family(), np, rho.data(), sigma.data(), tau.data(),
                     exc.data(), vrho.data(), vsigma.data(), vtau.data());
      if (im.nl)
        add_nonlocal(im.nl_exc.data() + c.g0, im.nl_vrho.data() + c.g0, im.nl_vsigma.data() + c.g0,
                     np, ns, exc.data(), vrho.data(), vsigma.data());
      {
        const double *r = rho.data(), *e = exc.data();
        const int g0 = c.g0;
        Kokkos::parallel_for(
            "kint::xc::energy", Range<>(0, np), KOKKOS_LAMBDA(const int g) {
              double n = r[size_t(ns) * g];
              if (ns == 2)
                n += r[size_t(ns) * g + 1];
              const double wn = cp[4 * g + 3] * n;
              ep[g0 + g] = wn * e[g];
              npd[g0 + g] = wn;
            });
      }
      lap(im.t.functional);
      if (im.energy_only)
        continue;
      // V_loc = X^T W, into V
      auto policy2 =
          Kokkos::MDRangePolicy<ExecSpace,
                                Kokkos::Rank<2, Kokkos::Iterate::Left, Kokkos::Iterate::Left>>(
              {0, 0}, {np, nf});
      // V_s = [X; dX]^T W_s over W's ldf rows (X's first ldf rows)
      auto potential = [&](auto *w) {
        using TW = std::remove_pointer_t<decltype(w)>;
        auto coef = im.ws.take<double>(size_t(np) * 5 * ns); // TW's in its first part
        TW *cf = reinterpret_cast<TW *>(coef.data());
        typed([&](auto t) {
          using T = decltype(t);
          auto run = [&](auto k) {
            constexpr int K = decltype(k)::value;
            Kokkos::parallel_for(
                "kint::xc::potential_coefficients", Range<>(0, np),
                detail::xc::PotentialCoefficients<K, TW>{cp, vrho.data(), vsigma.data(),
                                                         grad.data(), vtau.data(), np, ns, cf});
#if !KINT_DEVICE
            Kokkos::parallel_for(
                "kint::xc::potential", Range<>(0, nf),
                detail::xc::PotentialCols<K, TW, T>{as(t, X), cf, ldx, np, nf, ns, ldf, w});
#else
            Kokkos::parallel_for(
                "kint::xc::potential", policy2,
                detail::xc::Potential<K, TW, T>{as(t, X), cf, ldx, np, nf, ns, ldf, w});
#endif
          };
          if (mgga)
            run(std::integral_constant<int, 2>{});
          else if (gga)
            run(std::integral_constant<int, 1>{});
          else
            run(std::integral_constant<int, 0>{});
        });
      };
      if (mixed) {
        auto Wf = im.ws.take<float>(pf * nqf * ns);
        auto Vf = im.ws.take<float>(size_t(nf) * nf * ns);
        potential(Wf.data());
        // X's first ldf rows in fp32, contiguous
        const float *xf = nullptr;
        int ldxf = ldx;
        if (fp32_density) {
          xf = reinterpret_cast<const float *>(X.data());
        } else {
          auto Xf = im.ws.take<float>(pf * nqf);
          const double *x = X.data();
          float *xo = Xf.data();
          Kokkos::parallel_for(
              "kint::xc::to_float", Range<>(0, pf * nqf), KOKKOS_LAMBDA(const size_t i) {
                xo[i] = float(x[i % ldf + size_t(ldx) * (i / ldf)]);
              });
          xf = Xf.data();
          ldxf = ldf;
        }
        lap(im.t.potential);
        // fp32 products over blocks of points, the blocks summed in fp64 (how
        // far a BLAS accumulates in fp32 is its own choice)
        constexpr int kb = 1024;
        const float *vf = Vf.data();
        double *vl = Vl.data();
        for (int k0 = 0; k0 < ldf; k0 += kb) {
          const int kn = std::min(kb, ldf - k0);
          linalg::gemm(linalg::Op::T, linalg::Op::N, nf, nf * ns, kn, 1.0f, xf + k0, ldxf,
                       Wf.data() + k0, ldf, 0.0f, Vf.data(), nf);
          const bool first = k0 == 0;
          Kokkos::parallel_for(
              "kint::xc::to_double", Range<>(0, size_t(nf) * nf * ns),
              KOKKOS_LAMBDA(const size_t i) { vl[i] = (first ? 0.0 : vl[i]) + double(vf[i]); });
        }
      } else {
        auto W = im.ws.take<double>(pf * nqf * ns);
        if constexpr (!device_build) {
          if (mgga || !gga) {
            // Host FP64 LDA and meta-GGA: the q=0 (LDA) and q=1..3 (meta-GGA
            // vtau) contributions are symmetric (X^T diag(c) X), so splitting
            // points by sign of c and using syrk_lower halves their FLOPs.
            auto coef = im.ws.take<double>(size_t(np) * 5 * ns);
            double *cf = coef.data();
            if (mgga) {
              Kokkos::parallel_for(
                  "kint::xc::potential_coefficients", Range<>(0, np),
                  detail::xc::PotentialCoefficients<2, double>{
                      cp, vrho.data(), vsigma.data(), grad.data(), vtau.data(), np, ns, cf});
              double *w0_all = W.data();
              const double *xd = X.data();
              Kokkos::parallel_for(
                  "kint::xc::potential_w0", Range<>(0, nf), [&](const int f) {
                    const double *x0 = xd + size_t(ldx) * f;
                    const double *x1 = x0 + np, *x2 = x0 + 2 * size_t(np),
                                 *x3 = x0 + 3 * size_t(np);
                    for (int s = 0; s < ns; ++s) {
                      const double *c0 = cf + size_t(5) * s * np;
                      const double *c1 = c0 + np, *c2 = c0 + 2 * size_t(np),
                                   *c3 = c0 + 3 * size_t(np);
                      double *w0 = w0_all + size_t(np) * (size_t(nf) * s + f);
                      for (int g = 0; g < np; ++g)
                        w0[g] = c0[g] * x0[g] + c1[g] * x1[g] + c2[g] * x2[g] + c3[g] * x3[g];
                    }
                  });
            } else {
              Kokkos::parallel_for(
                  "kint::xc::potential_coefficients", Range<>(0, np),
                  detail::xc::PotentialCoefficients<0, double>{
                      cp, vrho.data(), vsigma.data(), grad.data(), vtau.data(), np, ns, cf});
            }
            lap(im.t.potential);
            // Reuse W's remaining space for sign-split scaled basis columns:
            // LDA has pf * ns >= pf; meta-GGA has 4 * pf * ns - pf * ns >= 3 * pf.
            double *zbuf = mgga ? W.data() + pf * ns : W.data();
            const double *xd = X.data();
            std::vector<int> idx_pos, idx_neg;
            std::vector<double> wt_pos, wt_neg;
            idx_pos.reserve(np);
            idx_neg.reserve(np);
            wt_pos.reserve(np);
            wt_neg.reserve(np);
            const int ncomp = mgga ? 3 : 1;
            for (int s = 0; s < ns; ++s) {
              const double *cs = mgga ? (cf + (size_t(5) * s + 4) * np) : (cf + size_t(s) * np);
              idx_pos.clear();
              idx_neg.clear();
              wt_pos.clear();
              wt_neg.clear();
              for (int g = 0; g < np; ++g) {
                const double v = cs[g];
                if (v > 0.0) {
                  idx_pos.push_back(g);
                  wt_pos.push_back(std::sqrt(v));
                } else if (v < 0.0) {
                  idx_neg.push_back(g);
                  wt_neg.push_back(std::sqrt(-v));
                }
              }
              const int npos = int(idx_pos.size()), nneg = int(idx_neg.size());
              const int kp = ncomp * npos, kn = ncomp * nneg;
              double *zp_all = zbuf;
              double *zn_all = zbuf + size_t(kp) * nf;
              const int *ipd = idx_pos.data(), *ind = idx_neg.data();
              const double *wpd = wt_pos.data(), *wnd = wt_neg.data();
              if (npos > 0 || nneg > 0) {
                Kokkos::parallel_for(
                    "kint::xc::pack_syrk", Range<>(0, nf), [&](const int f) {
                      const double *xf = xd + size_t(ldx) * f;
                      if (mgga) {
                        const double *x1 = xf + np, *x2 = xf + 2 * size_t(np),
                                     *x3 = xf + 3 * size_t(np);
                        if (npos > 0) {
                          double *zp = zp_all + size_t(kp) * f;
                          for (int k = 0; k < npos; ++k) {
                            const int g = ipd[k];
                            const double wt = wpd[k];
                            zp[k] = wt * x1[g];
                            zp[npos + k] = wt * x2[g];
                            zp[2 * npos + k] = wt * x3[g];
                          }
                        }
                        if (nneg > 0) {
                          double *zn = zn_all + size_t(kn) * f;
                          for (int k = 0; k < nneg; ++k) {
                            const int g = ind[k];
                            const double wt = wnd[k];
                            zn[k] = wt * x1[g];
                            zn[nneg + k] = wt * x2[g];
                            zn[2 * nneg + k] = wt * x3[g];
                          }
                        }
                      } else {
                        if (npos > 0) {
                          double *zp = zp_all + size_t(kp) * f;
                          for (int k = 0; k < npos; ++k)
                            zp[k] = wpd[k] * xf[ipd[k]];
                        }
                        if (nneg > 0) {
                          double *zn = zn_all + size_t(kn) * f;
                          for (int k = 0; k < nneg; ++k)
                            zn[k] = wnd[k] * xf[ind[k]];
                        }
                      }
                    });
              }
              double *vls = Vl.data() + size_t(nf) * nf * s;
              if (npos > 0)
                linalg::syrk_lower(linalg::Op::T, nf, kp, 1.0, zp_all, kp, 0.0, vls, nf);
              if (nneg > 0)
                linalg::syrk_lower(linalg::Op::T, nf, kn, -1.0, zn_all, kn, npos > 0 ? 1.0 : 0.0,
                                   vls, nf);
              if (npos == 0 && nneg == 0) {
                std::memset(vls, 0, size_t(nf) * nf * sizeof(double));
              } else {
                Kokkos::parallel_for("kint::xc::sym_vl", Range<>(0, nf), [&](const int j) {
                  for (int i = 0; i < j; ++i)
                    vls[i + size_t(nf) * j] = vls[j + size_t(nf) * i];
                });
              }
            }
            if (mgga)
              linalg::gemm(linalg::Op::T, linalg::Op::N, nf, nf * ns, np, 1.0, X.data(), ldx,
                           W.data(), np, 1.0, Vl.data(), nf, prec);
          } else {
            potential(W.data());
            lap(im.t.potential);
            linalg::gemm(linalg::Op::T, linalg::Op::N, nf, nf * ns, ldf, 1.0, X.data(), ldx,
                         W.data(), ldf, 0.0, Vl.data(), nf, prec);
          }
        } else {
          potential(W.data());
          lap(im.t.potential);
          if (linalg::has_fp64_emulation()) {
            // cuBLAS emulated FP64 handles Op::T, Op::N directly at full speed
            // and skips the explicit X^T transpose kernel.
            linalg::gemm(linalg::Op::T, linalg::Op::N, nf, nf * ns, ldf, 1.0, X.data(), ldx,
                         W.data(), ldf, 0.0, Vl.data(), nf, prec);
          } else {
            // V = Xt W with Xt = X^T in F's workspace (free after the density):
            // a transposed operand runs DGEMM several times slower on rocBLAS
            using Tk = detail::xc::Transpose;
            Kokkos::parallel_for("kint::xc::transpose",
                                 Tk::Policy(Tk::tiles(ldf, nf), Tk::T * Tk::R)
                                     .set_scratch_size(0, Kokkos::PerTeam(Tk::scratch())),
                                 Tk{X.data(), ldx, ldf, nf, F.data(), nf});
            linalg::gemm(linalg::Op::N, linalg::Op::N, nf, nf * ns, ldf, 1.0, F.data(), nf,
                         W.data(), ldf, 0.0, Vl.data(), nf, prec);
          }
        }
      }
      {
        const double *vl = Vl.data();
        if constexpr (!device_build) {
          Kokkos::parallel_for(
              "kint::xc::scatter", Range<>(0, nf), [&](const int j) {
                const int fj = fm[j];
                const double *src0 = vl + size_t(nf) * j;
                for (int i = 0; i < nf; ++i)
                  V0(fm[i], fj) += src0[i];
                if (pol) {
                  const double *src1 = vl + size_t(nf) * (j + nf);
                  for (int i = 0; i < nf; ++i)
                    V1(fm[i], fj) += src1[i];
                }
              });
        } else {
          Kokkos::parallel_for(
              "kint::xc::scatter",
              Kokkos::MDRangePolicy<ExecSpace,
                                    Kokkos::Rank<2, Kokkos::Iterate::Left, Kokkos::Iterate::Left>>(
                  {0, 0}, {nf, nf}),
              KOKKOS_LAMBDA(const int i, const int j) {
                V0(fm[i], fm[j]) += vl[i + size_t(nf) * j];
                if (pol)
                  V1(fm[i], fm[j]) += vl[i + size_t(nf) * (j + nf)];
              });
        }
      }
      lap(im.t.products);
    }
  }
  // V = V_acc + V_acc^T
  for (int s = 0; s < ns; ++s) {
    Matrix Vs = V[s];
    Kokkos::parallel_for(
        "kint::xc::symmetrise",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>({0, 0}, {nbf, nbf}),
        KOKKOS_LAMBDA(const int i, const int j) {
          if (i < j) {
            const double v = Vs(i, j) + Vs(j, i);
            Vs(i, j) = v;
            Vs(j, i) = v;
          } else if (i == j) {
            Vs(i, i) *= 2.0;
          }
        });
  }
  const double E = ordered_sum(im.epoint, im.npoints);
  im.electrons = ordered_sum(im.npoint, im.npoints);
  if (prof) {
    ExecSpace().fence();
    im.t.total = total.seconds();
    std::printf("XC %8.1f ms: gather %.1f, collocation %.1f, products %.1f, density %.1f, "
                "functional %.1f, potential %.1f (%d points, %zu chunks, %.0f functions mean, "
                "%d max%s)\n",
                im.t.total * 1e3, im.t.gather * 1e3, im.t.collocation * 1e3, im.t.products * 1e3,
                im.t.density * 1e3, im.t.functional * 1e3, im.t.potential * 1e3, im.npoints,
                im.chunks.size(), mean_chunk_functions(), im.max_nf,
                im.used_factors ? ", factored density" : "");
  }
  return E;
}

void XCPlan::set_response_orbitals(const Matrix &Co, XCOptions::Precision precision,
                                   int n_alpha) {
  auto &im = *m_impl;
  im.r_prec = precision;
  const int nbf = im.ao.nbf(), no = int(Co.extent(1));
  if (Co.extent(0) != size_t(nbf))
    throw std::invalid_argument("kint::XCPlan::set_response_orbitals: C_o is not nbf rows");
  if (n_alpha > no)
    throw std::invalid_argument("kint::XCPlan::set_response_orbitals: n_alpha exceeds C_o's columns");
  const bool pol = n_alpha >= 0;
  const int ns = pol ? 2 : 1, na = pol ? n_alpha : no;
  im.r_na = pol ? n_alpha : -1;
  im.r_Co = Matrix(Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::xc::response_Co"), nbf,
                   no);
  Kokkos::deep_copy(im.r_Co, Co);
  const int nh = im.func.kernel_size(pol);
  const size_t n = std::max(im.npoints, 1);
  im.r_grad = Kokkos::View<double *, MemSpace>("kint::xc::response_grad", 3 * ns * n);
  im.r_vsigma = Kokkos::View<double *, MemSpace>("kint::xc::response_vsigma", (pol ? 3 : 1) * n);
  im.r_v2 = Kokkos::View<double *, MemSpace>("kint::xc::response_v2", size_t(nh) * n);
  if (im.rws.capacity() == 0)
    im.rws = Workspace(im.opts.workspace_limit);

  const bool gga = im.gga, mgga = im.mgga;
  const int nq = gga ? 4 : 1;
  const auto prec = device_fp64_weak ? linalg::Precision::FP64Emulated : linalg::Precision::FP64;
  const detail::xc::Terms terms = detail::xc::terms_of(im.func.terms());
  const Basis::Device bs = im.ao.device();
  const bool pure = im.ao.pure();
  Matrix C = im.r_Co;
#if !KINT_DEVICE && defined(_OPENMP)
  const int ng = pol ? 3 : 1;
  const double lf = pol ? 1.0 : std::sqrt(2.0);
  bool did_set_par = false;
  const int max_nt = std::max(1, Kokkos::DefaultHostExecutionSpace().concurrency());
  if (int(im.chunks.size()) >= 4 && max_nt > 1) {
    const size_t mp = size_t(im.max_np), mf = size_t(im.max_nf);
    const size_t ldx_m = size_t(nq) * mp;
    const size_t need =
        Workspace::bytes_for<double>(ldx_m * mf) +
        Workspace::bytes_for<double>(mf * std::max(no, 1)) +
        Workspace::bytes_for<double>(ldx_m * std::max(no, 1)) +
        Workspace::bytes_for<double>((size_t(ns) * 7 + size_t(ng) * 2 + 1) * mp) + 4096;
    const int mem_cap = int((size_t(2) << 30) / std::max<size_t>(1, need));
    linalg::SingleThreadBlas st_blas;
    if (st_blas.active && mem_cap >= 2) {
      did_set_par = true;
      const int nt = std::min({max_nt, int(im.chunks.size()), mem_cap});
      std::vector<Workspace> tws;
      tws.reserve(nt);
      for (int t = 0; t < nt; ++t)
        tws.emplace_back(need);
      const int nchunks = int(im.chunks.size());
      const double *ptsd = im.pts.data();
      const int *shelld = im.shell.data(), *firstd = im.first.data(), *fmapd = im.fmap.data();
      double *r_grad_d = im.r_grad.data(), *r_vs_d = im.r_vsigma.data(), *r_v2_d = im.r_v2.data();
#pragma omp parallel num_threads(nt)
      {
        Workspace &ws = tws[omp_get_thread_num()];
#pragma omp for schedule(dynamic, 2)
        for (int ci = 0; ci < nchunks; ++ci) {
          const auto &c = im.chunks[ci];
          Workspace::Frame frame(ws);
          const int np = c.np, nf = c.nf, ldx = nq * np;
          auto X = ws.take<double>(size_t(ldx) * nf);
          auto L = ws.take<double>(size_t(nf) * no);
          auto Y = ws.take<double>(size_t(ldx) * std::max(no, 1));
          auto rho = ws.take<double>(size_t(ns) * np), sigma = ws.take<double>(size_t(ng) * np),
               tau = ws.take<double>(size_t(ns) * np), exc = ws.take<double>(np),
               vrho = ws.take<double>(size_t(ns) * np),
               vsigma = ws.take<double>(size_t(ng) * np),
               vtau = ws.take<double>(size_t(ns) * np),
               grad = ws.take<double>(3 * size_t(ns) * np);
          const double *cp = ptsd + 4 * size_t(c.g0);
          const int *fm = fmapd + c.f0;
          double *ld = L.data();
          for (int j = 0; j < no; ++j)
            for (int i = 0; i < nf; ++i)
              ld[i + size_t(nf) * j] = lf * C(fm[i], j);
          if (gga) {
            using K = detail::xc::CollocationSimd<1, double>;
            const int ntiles = (np + K::TILE - 1) / K::TILE;
            K k{bs, pure, cp, shelld + c.sh0, firstd + c.sh0, np, ntiles, ldx, size_t(np), X.data()};
            for (int idx = 0; idx < c.nsh * ntiles; ++idx)
              k(idx);
          } else {
            using K = detail::xc::CollocationSimd<0, double>;
            const int ntiles = (np + K::TILE - 1) / K::TILE;
            K k{bs, pure, cp, shelld + c.sh0, firstd + c.sh0, np, ntiles, ldx, size_t(np), X.data()};
            for (int idx = 0; idx < c.nsh * ntiles; ++idx)
              k(idx);
          }
          if (no > 0)
            linalg::gemm(linalg::Op::N, linalg::Op::N, ldx, no, nf, 1.0, X.data(), ldx, L.data(),
                         nf, 0.0, Y.data(), ldx, prec);
          const detail::xc::DensityOut out{np, ns, rho.data(), sigma.data(), grad.data(),
                                           tau.data()};
          constexpr int B = detail::xc::DensityBlocked<0, double>::B;
          const int nb = (np + B - 1) / B;
          if (mgga) {
            detail::xc::DensityFactoredBlocked<2, double> dk{Y.data(), ldx, na, no, out};
            for (int b = 0; b < nb; ++b)
              dk(b);
          } else if (gga) {
            detail::xc::DensityFactoredBlocked<1, double> dk{Y.data(), ldx, na, no, out};
            for (int b = 0; b < nb; ++b)
              dk(b);
          } else {
            detail::xc::DensityFactoredBlocked<0, double> dk{Y.data(), ldx, na, no, out};
            for (int b = 0; b < nb; ++b)
              dk(b);
          }
          evaluate_terms(terms, pol, im.func.family(), np, rho.data(), sigma.data(), tau.data(),
                         exc.data(), vrho.data(), vsigma.data(), vtau.data());
          im.func.kernel(np, pol, rho.data(), sigma.data(), tau.data(),
                         r_v2_d + size_t(nh) * c.g0);
          if (gga) {
            const double *gd = grad.data(), *vs = vsigma.data();
            double *rg = r_grad_d + 3 * size_t(ns) * c.g0, *rv = r_vs_d + size_t(ng) * c.g0;
            for (int g = 0; g < np; ++g) {
              for (int s = 0; s < ns; ++s)
                for (int d = 0; d < 3; ++d)
                  rg[3 * (ns * g + s) + d] = gd[size_t(3 * s + d) * np + g];
              for (int c2 = 0; c2 < ng; ++c2)
                rv[ng * g + c2] = vs[size_t(ng) * g + c2];
            }
          }
        }
      }
    }
  }
  if (!did_set_par)
#endif
  for (const auto &c : im.chunks) {
    Workspace::Frame frame(im.rws);
    const int np = c.np, nf = c.nf, ldx = nq * np;
    auto X = im.rws.take<double>(size_t(ldx) * nf);
    auto L = im.rws.take<double>(size_t(nf) * no);
    auto Y = im.rws.take<double>(size_t(ldx) * std::max(no, 1));
    const int ng = pol ? 3 : 1;
    auto rho = im.rws.take<double>(size_t(ns) * np), sigma = im.rws.take<double>(size_t(ng) * np),
         tau = im.rws.take<double>(size_t(ns) * np), exc = im.rws.take<double>(np),
         vrho = im.rws.take<double>(size_t(ns) * np),
         vsigma = im.rws.take<double>(size_t(ng) * np),
         vtau = im.rws.take<double>(size_t(ns) * np),
         grad = im.rws.take<double>(3 * size_t(ns) * np);
    const double *cp = im.pts.data() + 4 * size_t(c.g0);
    const int *fm = im.fmap.data() + c.f0;
    // D0 = L L^T with L = sqrt(2) C_o, or per spin L^s = C^s
    double *l = L.data();
    const double lf = pol ? 1.0 : Kokkos::sqrt(2.0);
    Kokkos::parallel_for(
        "kint::xc::response_gather",
        Kokkos::MDRangePolicy<ExecSpace,
                              Kokkos::Rank<2, Kokkos::Iterate::Left, Kokkos::Iterate::Left>>(
            {0, 0}, {nf, no}),
        KOKKOS_LAMBDA(const int i, const int j) { l[i + size_t(nf) * j] = lf * C(fm[i], j); });
    auto launch = [&](auto k) {
      Kokkos::parallel_for(
          "kint::xc::collocation",
          Kokkos::MDRangePolicy<ExecSpace,
                                Kokkos::Rank<2, Kokkos::Iterate::Left, Kokkos::Iterate::Left>>(
              {0, 0}, {np, c.nsh}),
          k);
    };
    if (gga)
      launch(detail::xc::Collocation<1, double>{bs, pure, cp, im.shell.data() + c.sh0,
                                                im.first.data() + c.sh0, ldx, size_t(np),
                                                X.data()});
    else
      launch(detail::xc::Collocation<0, double>{bs, pure, cp, im.shell.data() + c.sh0,
                                                im.first.data() + c.sh0, ldx, size_t(np),
                                                X.data()});
    if (no > 0)
      linalg::gemm(linalg::Op::N, linalg::Op::N, ldx, no, nf, 1.0, X.data(), ldx, L.data(), nf,
                   0.0, Y.data(), ldx, prec);
    const detail::xc::DensityOut out{np, ns, rho.data(), sigma.data(), grad.data(), tau.data()};
    if (mgga)
      Kokkos::parallel_for("kint::xc::density", Range<>(0, np),
                           detail::xc::DensityFactored<2, double>{Y.data(), ldx, na, no, out});
    else if (gga)
      Kokkos::parallel_for("kint::xc::density", Range<>(0, np),
                           detail::xc::DensityFactored<1, double>{Y.data(), ldx, na, no, out});
    else
      Kokkos::parallel_for("kint::xc::density", Range<>(0, np),
                           detail::xc::DensityFactored<0, double>{Y.data(), ldx, na, no, out});
    evaluate_terms(terms, pol, im.func.family(), np, rho.data(), sigma.data(), tau.data(),
                   exc.data(), vrho.data(), vsigma.data(), vtau.data());
    im.func.kernel(np, pol, rho.data(), sigma.data(), tau.data(),
                   im.r_v2.data() + size_t(nh) * c.g0);
    if (gga) {
      // grad rho^s [3 (ns g + s) + d], vsigma [ng g + c]
      const double *gd = grad.data(), *vs = vsigma.data();
      double *rg = im.r_grad.data() + 3 * size_t(ns) * c.g0, *rv = im.r_vsigma.data() + size_t(ng) * c.g0;
      Kokkos::parallel_for(
          "kint::xc::response_ground", Range<>(0, np), KOKKOS_LAMBDA(const int g) {
            for (int s = 0; s < ns; ++s)
              for (int d = 0; d < 3; ++d)
                rg[3 * (ns * g + s) + d] = gd[size_t(3 * s + d) * np + g];
            for (int c2 = 0; c2 < ng; ++c2)
              rv[ng * g + c2] = vs[size_t(ng) * g + c2];
          });
    }
  }
  ExecSpace().fence();
}

namespace {

// out[i + nf j] = M(fm[i], c0 + j)
template <typename T> struct GatherColumns {
  Matrix M;
  const int *fm;
  int nf, c0;
  T *out;
  KINT_FN void operator()(const int i, const int j) const {
    out[i + size_t(nf) * j] = T(M(fm[i], c0 + j));
  }
};
struct AddToDouble {
  double *acc;
  const float *x;
  bool first;
  KINT_FN void operator()(const size_t i) const { acc[i] = (first ? 0.0 : acc[i]) + double(x[i]); }
};
// vt_k = V_k + V_k^T for the nf x nf blocks k
template <typename T> struct SymmetriseBlocks {
  const double *v;
  int nf;
  T *vt;
  KINT_FN void operator()(const int i, const int jk) const {
    const int j = jk % nf, k = jk / nf;
    const size_t b = size_t(nf) * nf * k;
    vt[b + i + size_t(nf) * j] = T(v[b + i + size_t(nf) * j] + v[b + j + size_t(nf) * i]);
  }
};
// G(fm[i], c0 + stride k + o) += Gt[o + no (i + nf k)]
template <typename T> struct ScatterTransposed {
  Matrix G;
  const T *gt;
  const int *fm;
  int nf, no, c0, stride;
  KINT_FN void operator()(const int o, const int ik) const {
    const int i = ik % nf, k = ik / nf;
    G(fm[i], c0 + stride * k + o) += double(gt[o + size_t(no) * ik]);
  }
};

// XCPlan::response in T (the products' type); Impl deduced (private to XCPlan).
template <typename T, typename Impl>
void response_impl(const Impl &im, const Matrix &Cx, Matrix &G) {
  const int no = int(im.r_Co.extent(1));
  const int nd = int(Cx.extent(1)) / no;
  const bool gga = im.gga, mgga = im.mgga;
  const int nq = gga ? 4 : 1, nqf = mgga ? 4 : 1;
  const int K = mgga ? 2 : gga ? 1 : 0;
  const int NC = K == 0 ? 1 : K == 1 ? 4 : 5;
  // unrestricted: a potential block per spin and perturbation, s nk + k
  const bool pol = im.r_na >= 0;
  const int na = pol ? im.r_na : no, nsb = pol ? 2 : 1;
  const int nh = im.func.kernel_size(pol);
  const auto prec = device_fp64_weak ? linalg::Precision::FP64Emulated : linalg::Precision::FP64;
  const Basis::Device bs = im.ao.device();
  const bool pure = im.ao.pure();
  const Matrix C = im.r_Co;
  constexpr bool fp32 = std::is_same_v<T, float>;
  constexpr int kb = 1024; // fp32 products over blocks of points, summed in fp64
  auto gemm = [&](linalg::Op ta, linalg::Op tb, int m, int n, int k, const T *A, int lda,
                  const T *B, int ldb, T *Cm, int ldc) {
    if constexpr (fp32)
      linalg::gemm(ta, tb, m, n, k, 1.0f, A, lda, B, ldb, 0.0f, Cm, ldc);
    else
      linalg::gemm(ta, tb, m, n, k, 1.0, A, lda, B, ldb, 0.0, Cm, ldc, prec);
  };
  auto rect = [](int a, int b) {
    return Kokkos::MDRangePolicy<ExecSpace,
                                 Kokkos::Rank<2, Kokkos::Iterate::Left, Kokkos::Iterate::Left>>(
        {0, 0}, {a, b});
  };
#if !KINT_DEVICE && defined(_OPENMP)
  const int max_nt = std::max(1, Kokkos::DefaultHostExecutionSpace().concurrency());
  if (int(im.chunks.size()) >= 4 && max_nt > 1) {
    const int nbf = im.ao.nbf();
    const size_t mp = size_t(im.max_np), mf = size_t(im.max_nf);
    const size_t ldx_m = size_t(nq) * mp, ldf_m = size_t(nqf) * mp;
    const size_t base_b = Workspace::bytes_for<T>(ldx_m * mf) +
                          Workspace::bytes_for<T>(mf * no) +
                          Workspace::bytes_for<T>(ldx_m * no);
    const size_t per_k_m =
        Workspace::bytes_for<T>(mf * no) + Workspace::bytes_for<T>(ldx_m * no) +
        (Workspace::bytes_for<T>(ldf_m * mf) + Workspace::bytes_for<T>(mp * NC) +
         Workspace::bytes_for<T>(mf * mf) * (fp32 ? 2 : 1) +
         Workspace::bytes_for<double>(mf * mf)) *
            nsb +
        Workspace::bytes_for<T>(size_t(no) * mf);
    const size_t g_bytes = size_t(nbf) * size_t(no) * size_t(nd) * sizeof(double);
    const size_t target_ws = base_b + per_k_m * std::min(nd, 16) + 8 * 4096;
    const size_t ws_cap = std::min(target_ws, std::max(base_b + per_k_m + 8 * 4096, size_t(128) << 20));
    const int mem_cap = int((size_t(2) << 30) / std::max<size_t>(1, ws_cap + g_bytes));
    linalg::SingleThreadBlas st_blas;
    if (st_blas.active && mem_cap >= 2) {
      const int nt = std::min({max_nt, int(im.chunks.size()), mem_cap});
      std::vector<Workspace> tws;
      tws.reserve(nt);
      for (int t = 0; t < nt; ++t)
        tws.emplace_back(ws_cap);
      const size_t g_len = size_t(nbf) * size_t(no) * size_t(nd);
      std::vector<std::vector<double>> tg(nt, std::vector<double>(g_len, 0.0));
      const int nchunks = int(im.chunks.size());
      const double *ptsd = im.pts.data();
      const int *shelld = im.shell.data(), *firstd = im.first.data(), *fmapd = im.fmap.data();
      const double *r_grad_d = im.r_grad.data(), *r_vs_d = im.r_vsigma.data(),
                   *r_v2_d = im.r_v2.data();
#pragma omp parallel num_threads(nt)
      {
        const int tid = omp_get_thread_num();
        Workspace &ws = tws[tid];
        double *gacc = tg[tid].data();
#pragma omp for schedule(dynamic, 2)
        for (int ci = 0; ci < nchunks; ++ci) {
          const auto &c = im.chunks[ci];
          Workspace::Frame frame(ws);
          const int np = c.np, nf = c.nf, ldx = nq * np, ldf = nqf * np;
          const double *cp = ptsd + 4 * size_t(c.g0);
          const int *fm = fmapd + c.f0;
          auto X = ws.template take<T>(size_t(ldx) * nf);
          auto Col = ws.template take<T>(size_t(nf) * no);
          auto Yo = ws.template take<T>(size_t(ldx) * no);
          const size_t per_k =
              Workspace::bytes_for<T>(size_t(nf) * no) +
              Workspace::bytes_for<T>(size_t(ldx) * no) +
              (Workspace::bytes_for<T>(size_t(ldf) * nf) +
               Workspace::bytes_for<T>(size_t(np) * NC) +
               Workspace::bytes_for<T>(size_t(nf) * nf) * (fp32 ? 2 : 1) +
               Workspace::bytes_for<double>(size_t(nf) * nf)) *
                  nsb +
              Workspace::bytes_for<T>(size_t(no) * nf);
          const size_t avail = ws.available() > 8 * 4096 ? ws.available() - 8 * 4096 : 0;
          const int nkmax = std::max(1, int(std::min<size_t>(nd, avail / std::max<size_t>(1, per_k))));
          {
            T *col = Col.data();
            for (int j = 0; j < no; ++j)
              for (int i = 0; i < nf; ++i)
                col[i + size_t(nf) * j] = T(C(fm[i], j));
          }
          if (gga) {
            using K_t = detail::xc::CollocationSimd<1, T>;
            const int ntiles = (np + K_t::TILE - 1) / K_t::TILE;
            K_t kc{bs, pure, cp, shelld + c.sh0, firstd + c.sh0, np, ntiles, ldx, size_t(np),
                   X.data()};
            for (int idx = 0; idx < c.nsh * ntiles; ++idx)
              kc(idx);
          } else {
            using K_t = detail::xc::CollocationSimd<0, T>;
            const int ntiles = (np + K_t::TILE - 1) / K_t::TILE;
            K_t kc{bs, pure, cp, shelld + c.sh0, firstd + c.sh0, np, ntiles, ldx, size_t(np),
                   X.data()};
            for (int idx = 0; idx < c.nsh * ntiles; ++idx)
              kc(idx);
          }
          gemm(linalg::Op::N, linalg::Op::N, ldx, no, nf, X.data(), ldx, Col.data(), nf, Yo.data(),
               ldx);
          for (int k0 = 0; k0 < nd; k0 += nkmax) {
            Workspace::Frame group(ws);
            const int nk = std::min(nkmax, nd - k0);
            auto Cxl = ws.template take<T>(size_t(nf) * no * nk);
            auto Yx = ws.template take<T>(size_t(ldx) * no * nk);
            const int nb = nsb * nk;
            auto W = ws.template take<T>(size_t(ldf) * nf * nb);
            auto coef = ws.template take<T>(size_t(np) * NC * nb);
            auto Vl = ws.template take<double>(size_t(nf) * nf * nb);
            auto Vt = ws.template take<T>(size_t(nf) * nf * nb);
            auto Gt = ws.template take<T>(size_t(no) * nf * nk);
            {
              T *cxl = Cxl.data();
              const int col0 = k0 * no;
              for (int j = 0; j < no * nk; ++j)
                for (int i = 0; i < nf; ++i)
                  cxl[i + size_t(nf) * j] = T(Cx(fm[i], col0 + j));
            }
            gemm(linalg::Op::N, linalg::Op::N, ldx, no * nk, nf, X.data(), ldx, Cxl.data(), nf,
                 Yx.data(), ldx);
            auto run = [&](auto kk) {
              constexpr int KK = decltype(kk)::value;
              if (pol) {
                detail::xc::ResponseCoefficientsPol<KK, T> rc{
                    cp, Yo.data(), Yx.data(), ldx, np, no, na, nk,
                    r_grad_d + 6 * size_t(c.g0), r_vs_d + 3 * size_t(c.g0),
                    r_v2_d + size_t(nh) * c.g0, coef.data()};
                for (int k = 0; k < nk; ++k)
                  for (int g = 0; g < np; ++g)
                    rc(g, k);
              } else {
                detail::xc::ResponseCoefficients<KK, T> rc{
                    cp, Yo.data(), Yx.data(), ldx, np, no, r_grad_d + 3 * size_t(c.g0),
                    r_vs_d + c.g0, r_v2_d + size_t(nh) * c.g0, coef.data()};
                for (int k = 0; k < nk; ++k)
                  for (int g = 0; g < np; ++g)
                    rc(g, k);
              }
              detail::xc::PotentialCols<KK, T, T> pw{X.data(), coef.data(), ldx, np, nf, nb, ldf,
                                                     W.data()};
              for (int f = 0; f < nf; ++f)
                pw(f);
            };
            if (mgga)
              run(std::integral_constant<int, 2>{});
            else if (gga)
              run(std::integral_constant<int, 1>{});
            else
              run(std::integral_constant<int, 0>{});
            double *vl = Vl.data();
            if constexpr (fp32) {
              auto Vf = ws.template take<float>(size_t(nf) * nf * nb);
              const float *vf = Vf.data();
              const size_t nv = size_t(nf) * nf * nb;
              for (int p0 = 0; p0 < ldf; p0 += kb) {
                const int kn = std::min(kb, ldf - p0);
                linalg::gemm(linalg::Op::T, linalg::Op::N, nf, nf * nb, kn, 1.0f, X.data() + p0,
                             ldx, W.data() + p0, ldf, 0.0f, Vf.data(), nf);
                if (p0 == 0)
                  for (size_t i = 0; i < nv; ++i)
                    vl[i] = double(vf[i]);
                else
                  for (size_t i = 0; i < nv; ++i)
                    vl[i] += double(vf[i]);
              }
            } else {
              linalg::gemm(linalg::Op::T, linalg::Op::N, nf, nf * nb, ldf, 1.0, X.data(), ldx,
                           W.data(), ldf, 0.0, Vl.data(), nf, prec);
            }
            {
              T *vt = Vt.data();
              for (int k = 0; k < nb; ++k) {
                const size_t b = size_t(nf) * nf * k;
                for (int j = 0; j < nf; ++j)
                  for (int i = 0; i < nf; ++i)
                    vt[b + i + size_t(nf) * j] =
                        T(vl[b + i + size_t(nf) * j] + vl[b + j + size_t(nf) * i]);
              }
            }
            for (int s = 0; s < nsb; ++s) {
              const int o0 = s == 0 ? 0 : na, os = pol ? (s == 0 ? na : no - na) : no;
              if (os == 0)
                continue;
              T *gt = Gt.data() + size_t(o0) * nf * nk;
              gemm(linalg::Op::T, linalg::Op::N, os, nf * nk, nf, Col.data() + size_t(nf) * o0, nf,
                   Vt.data() + size_t(nf) * nf * nk * s, nf, gt, os);
              const int c0 = k0 * no + o0;
              for (int k = 0; k < nk; ++k) {
                for (int i = 0; i < nf; ++i) {
                  const int fi = fm[i];
                  const T *src = gt + size_t(os) * (i + size_t(nf) * k);
                  for (int o = 0; o < os; ++o)
                    gacc[fi + size_t(nbf) * (c0 + no * k + o)] += double(src[o]);
                }
              }
            }
          }
        }
      }
      const int ncols = no * nd;
      Kokkos::parallel_for("kint::xc::response_reduce", Range<>(0, ncols), [&](const int j) {
        const size_t col = size_t(nbf) * j;
        for (int tid = 0; tid < nt; ++tid) {
          const double *src = tg[tid].data() + col;
          for (int i = 0; i < nbf; ++i)
            G(i, j) += src[i];
        }
      });
      return;
    }
  }
#endif
  for (const auto &c : im.chunks) {
    Workspace::Frame frame(im.rws);
    const int np = c.np, nf = c.nf, ldx = nq * np, ldf = nqf * np;
    const double *cp = im.pts.data() + 4 * size_t(c.g0);
    const int *fm = im.fmap.data() + c.f0;
    auto X = im.rws.template take<T>(size_t(ldx) * nf);
    auto Col = im.rws.template take<T>(size_t(nf) * no);
    auto Yo = im.rws.template take<T>(size_t(ldx) * no);
    // perturbations per pass: what fits the rest of the workspace
    const size_t per_k =
        Workspace::bytes_for<T>(size_t(nf) * no) + Workspace::bytes_for<T>(size_t(ldx) * no) +
        (Workspace::bytes_for<T>(size_t(ldf) * nf) + Workspace::bytes_for<T>(size_t(np) * NC) +
         Workspace::bytes_for<T>(size_t(nf) * nf) * (fp32 ? 2 : 1) +
         Workspace::bytes_for<double>(size_t(nf) * nf)) *
            nsb +
        Workspace::bytes_for<T>(size_t(no) * nf);
    const size_t avail = im.rws.available() > 8 * 4096 ? im.rws.available() - 8 * 4096 : 0;
    const int nkmax = int(std::min<size_t>(nd, avail / per_k));
    if (nkmax < 1)
      throw std::runtime_error("kint::XCPlan::response: workspace too small for a chunk");
    {
      Kokkos::parallel_for("kint::xc::response_gather", rect(nf, no),
                           GatherColumns<T>{C, fm, nf, 0, Col.data()});
      auto launch = [&](auto k) {
        Kokkos::parallel_for("kint::xc::collocation", rect(np, c.nsh), k);
      };
      if (gga)
        launch(detail::xc::Collocation<1, T>{bs, pure, cp, im.shell.data() + c.sh0,
                                             im.first.data() + c.sh0, ldx, size_t(np), X.data()});
      else
        launch(detail::xc::Collocation<0, T>{bs, pure, cp, im.shell.data() + c.sh0,
                                             im.first.data() + c.sh0, ldx, size_t(np), X.data()});
      gemm(linalg::Op::N, linalg::Op::N, ldx, no, nf, X.data(), ldx, Col.data(), nf, Yo.data(),
           ldx);
    }
    for (int k0 = 0; k0 < nd; k0 += nkmax) {
      Workspace::Frame group(im.rws);
      const int nk = std::min(nkmax, nd - k0);
      auto Cxl = im.rws.template take<T>(size_t(nf) * no * nk);
      auto Yx = im.rws.template take<T>(size_t(ldx) * no * nk);
      const int nb = nsb * nk; // potential blocks
      auto W = im.rws.template take<T>(size_t(ldf) * nf * nb);
      auto coef = im.rws.template take<T>(size_t(np) * NC * nb);
      auto Vl = im.rws.template take<double>(size_t(nf) * nf * nb);
      auto Vt = im.rws.template take<T>(size_t(nf) * nf * nb);
      auto Gt = im.rws.template take<T>(size_t(no) * nf * nk);
      {
        Kokkos::parallel_for("kint::xc::response_gather", rect(nf, no * nk),
                             GatherColumns<T>{Cx, fm, nf, k0 * no, Cxl.data()});
      }
      gemm(linalg::Op::N, linalg::Op::N, ldx, no * nk, nf, X.data(), ldx, Cxl.data(), nf,
           Yx.data(), ldx);
      auto run = [&](auto kk) {
        constexpr int KK = decltype(kk)::value;
        if (pol)
          Kokkos::parallel_for(
              "kint::xc::response_coefficients", rect(np, nk),
              detail::xc::ResponseCoefficientsPol<KK, T>{
                  cp, Yo.data(), Yx.data(), ldx, np, no, na, nk,
                  im.r_grad.data() + 6 * size_t(c.g0), im.r_vsigma.data() + 3 * size_t(c.g0),
                  im.r_v2.data() + size_t(nh) * c.g0, coef.data()});
        else
          Kokkos::parallel_for(
              "kint::xc::response_coefficients", rect(np, nk),
              detail::xc::ResponseCoefficients<KK, T>{
                  cp, Yo.data(), Yx.data(), ldx, np, no, im.r_grad.data() + 3 * size_t(c.g0),
                  im.r_vsigma.data() + c.g0, im.r_v2.data() + size_t(nh) * c.g0, coef.data()});
        Kokkos::parallel_for(
            "kint::xc::potential", rect(np, nf),
            detail::xc::Potential<KK, T, T>{X.data(), coef.data(), ldx, np, nf, nb, ldf, W.data()});
      };
      if (mgga)
        run(std::integral_constant<int, 2>{});
      else if (gga)
        run(std::integral_constant<int, 1>{});
      else
        run(std::integral_constant<int, 0>{});
      // V1 = X^T W (+ transpose below)
      double *vl = Vl.data();
      if constexpr (fp32) {
        auto Vf = im.rws.template take<float>(size_t(nf) * nf * nb);
        const float *vf = Vf.data();
        const size_t nv = size_t(nf) * nf * nb;
        for (int p0 = 0; p0 < ldf; p0 += kb) {
          const int kn = std::min(kb, ldf - p0);
          linalg::gemm(linalg::Op::T, linalg::Op::N, nf, nf * nb, kn, 1.0f, X.data() + p0, ldx,
                       W.data() + p0, ldf, 0.0f, Vf.data(), nf);
          const bool first = p0 == 0;
          Kokkos::parallel_for("kint::xc::to_double", Range<>(0, nv), AddToDouble{vl, vf, first});
        }
      } else {
        linalg::gemm(linalg::Op::T, linalg::Op::N, nf, nf * nb, ldf, 1.0, X.data(), ldx, W.data(),
                     ldf, 0.0, Vl.data(), nf, prec);
      }
      {
        Kokkos::parallel_for("kint::xc::response_symmetrise", rect(nf, nf * nb),
                             SymmetriseBlocks<T>{vl, nf, Vt.data()});
      }
      // G_k^T = C_o^T V1_k, all k at once (per spin, its columns and blocks)
      for (int s = 0; s < nsb; ++s) {
        const int o0 = s == 0 ? 0 : na, os = pol ? (s == 0 ? na : no - na) : no;
        if (os == 0)
          continue;
        T *gt = Gt.data() + size_t(o0) * nf * nk;
        gemm(linalg::Op::T, linalg::Op::N, os, nf * nk, nf, Col.data() + size_t(nf) * o0, nf,
             Vt.data() + size_t(nf) * nf * nk * s, nf, gt, os);
        Kokkos::parallel_for("kint::xc::response_scatter", rect(os, nf * nk),
                             ScatterTransposed<T>{G, gt, fm, nf, os, k0 * no + o0, no});
      }
    }
  }
  ExecSpace().fence();
}

} // namespace

void XCPlan::response(const Matrix &Cx, Matrix &G) const {
  const auto &im = *m_impl;
  const int nbf = im.ao.nbf();
  const int no = int(im.r_Co.extent(1));
  if (im.r_Co.extent(0) != size_t(nbf))
    throw std::logic_error("kint::XCPlan::response: set_response_orbitals first");
  if (Cx.extent(0) != size_t(nbf) || no == 0 || Cx.extent(1) % no != 0)
    throw std::invalid_argument("kint::XCPlan::response: Cx is not nbf x nocc nd");
  const int nd = int(Cx.extent(1)) / no;
  if (G.extent(0) != size_t(nbf) || G.extent(1) != Cx.extent(1))
    G = Matrix("kint::xc::response_G", nbf, Cx.extent(1));
  else
    Kokkos::deep_copy(G, 0.0);
  if (nd == 0)
    return;
  if (im.r_prec == XCOptions::Precision::FP64)
    response_impl<double>(im, Cx, G);
  else
    response_impl<float>(im, Cx, G);
}

XCGradient XCPlan::gradient(const std::vector<Matrix> &D) const {
  const auto &im = *m_impl;
  const int ns = int(D.size());
  if (im.nl && (ns == 1 || ns == 2)) {
    // the nonlocal term's point data and its explicit gradient terms, from
    // an fp64 density
    auto &opts = m_impl->opts;
    const auto p = opts.precision;
    if (p == XCOptions::Precision::FP32)
      opts.precision = XCOptions::Precision::Mixed;
    std::vector<Matrix> Vt;
    im.nl_grad = true;
    vxc(D, Vt);
    im.nl_grad = false;
    opts.precision = p;
  }
  if (ns != 1 && ns != 2)
    throw std::invalid_argument("kint::XCPlan::gradient: one or two densities");
  const int nbf = im.ao.nbf();
  const bool gga = im.gga, mgga = im.mgga, pol = ns == 2;
  const auto prec = device_fp64_weak ? linalg::Precision::FP64Emulated : linalg::Precision::FP64;
  const int nq = gga ? 10 : 4, nqf = mgga ? 4 : 1;

  // points per sub-block of a chunk, from the workspace limit
  auto bytes = [&](int np, int nf) {
    const size_t pf = size_t(np) * nf;
    return Workspace::bytes_for<double>(pf * nq) +              // X
           Workspace::bytes_for<double>(pf * nqf * ns) +        // F
           2 * Workspace::bytes_for<double>(pf * ns) +          // W, B
           Workspace::bytes_for<double>(pf * 3) +               // C
           Workspace::bytes_for<double>(size_t(nf) * nf * ns) + // D_loc
           Workspace::bytes_for<double>(size_t(np) * (3 * ns + 3 + 1 + ns + 3 + 3 * ns)) +
           Workspace::bytes_for<double>(size_t(np) * 4 * ns) + 4096; // potential coefficients
  };
  auto block_points = [&](const Impl::Chunk &c) {
    int np = c.np;
    while (np > 64 && bytes(np, c.nf) > im.opts.workspace_limit)
      np = (np + 1) / 2;
    return np;
  };
  size_t need = 0;
  for (const auto &c : im.chunks)
    need = std::max(need, bytes(block_points(c), c.nf));

  const detail::xc::Terms terms = detail::xc::terms_of(im.func.terms());
  const Basis::Device bs = im.ao.device();
  const bool pure = im.ao.pure();
  const double *ptsd = im.pts.data();
  const int *fmapd = im.fmap.data();
  Matrix D0 = D[0], D1 = pol ? D[1] : D[0];
  Kokkos::View<double *, MemSpace> Gf("kint::xc::Gf", 3 * size_t(nbf)),
      Gp("kint::xc::Gp", 3 * size_t(std::max(im.npoints, 1))),
      ed("kint::xc::edens", std::max(im.npoints, 1));
  double *ep = im.epoint.data(), *edd = ed.data(), *gfd = Gf.data(), *gpd = Gp.data();
  Kokkos::deep_copy(im.epoint, 0.0);

#if !KINT_DEVICE && defined(_OPENMP)
  bool did_chunk_parallel = false;
  const int max_nt = std::max(1, Kokkos::DefaultHostExecutionSpace().concurrency());
  if (int(im.chunks.size()) >= 4 && max_nt > 1) {
    // Fused host path omits the 3 * np * nf intermediate C buffer.
    auto hbytes = [&](int np, int nf) {
      const size_t pf = size_t(np) * nf;
      return Workspace::bytes_for<double>(pf * nq) +
             Workspace::bytes_for<double>(pf * nqf * ns) +
             (gga ? 2 * Workspace::bytes_for<double>(pf * ns) : size_t(0)) +
             Workspace::bytes_for<double>(size_t(nf) * nf * ns) +
             Workspace::bytes_for<double>(size_t(np) * (3 * ns + 3 + 1 + ns + 3 + 3 * ns)) +
             Workspace::bytes_for<double>(size_t(np) * (5 * ns + 3)) + 4096;
    };
    size_t hneed = 0;
    for (const auto &c : im.chunks)
      hneed = std::max(hneed, hbytes(block_points(c), c.nf));
    const int mem_cap = int((size_t(2) << 30) / std::max<size_t>(1, hneed));
    linalg::SingleThreadBlas st_blas;
    if (st_blas.active && mem_cap >= 2) {
      did_chunk_parallel = true;
      const int nt = std::min({max_nt, int(im.chunks.size()), mem_cap});
      std::vector<Workspace> tws;
      tws.reserve(nt);
      for (int t = 0; t < nt; ++t)
        tws.emplace_back(hneed);
      std::vector<std::vector<double>> tgf(nt, std::vector<double>(3 * size_t(nbf), 0.0));
      const int nchunks = int(im.chunks.size());
      const int *shelld = im.shell.data(), *firstd = im.first.data();
      const double *nl_e = im.nl ? im.nl_exc.data() : nullptr;
      const double *nl_vr = im.nl ? im.nl_vrho.data() : nullptr;
      const double *nl_vs = im.nl ? im.nl_vsigma.data() : nullptr;

#pragma omp parallel num_threads(nt)
      {
        const int tid = omp_get_thread_num();
        Workspace &ws = tws[tid];
        double *gft = tgf[tid].data();

#pragma omp for schedule(dynamic, 2)
        for (int ci = 0; ci < nchunks; ++ci) {
          const auto &c = im.chunks[ci];
          const int nf = c.nf;
          const int *fm = fmapd + c.f0;
          const int npb = block_points(c);
          Workspace::Frame chunk_frame(ws);
          auto Dl = ws.take<double>(size_t(nf) * nf * ns);
          {
            double *dl = Dl.data();
            for (int j = 0; j < nf; ++j) {
              const int fj = fm[j];
              double *dst0 = dl + size_t(nf) * j;
              for (int i = 0; i < nf; ++i)
                dst0[i] = D0(fm[i], fj);
              if (pol) {
                double *dst1 = dl + size_t(nf) * (j + nf);
                for (int i = 0; i < nf; ++i)
                  dst1[i] = D1(fm[i], fj);
              }
            }
          }
          for (int p0 = 0; p0 < c.np; p0 += npb) {
            Workspace::Frame frame(ws);
            const int np = std::min(npb, c.np - p0);
            const size_t pf = size_t(np) * nf;
            const int ldx = nq * np, ldf = nqf * np;
            const int g0 = c.g0 + p0;
            auto X = ws.take<double>(pf * nq);
            auto F = ws.take<double>(pf * nqf * ns);
            auto rho = ws.take<double>(size_t(np) * ns);
            auto sigma = ws.take<double>(size_t(np) * 3);
            auto exc = ws.take<double>(size_t(np));
            auto vrho = ws.take<double>(size_t(np) * ns);
            auto vsigma = ws.take<double>(size_t(np) * 3);
            auto grad = ws.take<double>(size_t(np) * 3 * ns);
            auto tau = ws.take<double>(size_t(np) * ns);
            auto vtau = ws.take<double>(size_t(np) * ns);
            auto gpb = ws.take<double>(size_t(np) * 3);
            const double *cp = ptsd + 4 * size_t(g0);

            // collocation (order 2 for GGA/mGGA, order 1 for LDA)
            if (gga) {
              using K = detail::xc::CollocationSimd<2, double>;
              const int ntiles = (np + K::TILE - 1) / K::TILE;
              K k{bs, pure, cp, shelld + c.sh0, firstd + c.sh0, np, ntiles, ldx, size_t(np),
                  X.data()};
              for (int idx = 0; idx < c.nsh * ntiles; ++idx)
                k(idx);
            } else {
              using K = detail::xc::CollocationSimd<1, double>;
              const int ntiles = (np + K::TILE - 1) / K::TILE;
              K k{bs, pure, cp, shelld + c.sh0, firstd + c.sh0, np, ntiles, ldx, size_t(np),
                  X.data()};
              for (int idx = 0; idx < c.nsh * ntiles; ++idx)
                k(idx);
            }

            linalg::gemm(linalg::Op::N, linalg::Op::N, ldf, nf * ns, nf, 1.0, X.data(), ldx,
                         Dl.data(), nf, 0.0, F.data(), ldf, prec);

            // density
            {
              const detail::xc::DensityOut out{np, ns, rho.data(), sigma.data(), grad.data(),
                                               tau.data()};
              constexpr int B = detail::xc::DensityBlocked<0, double>::B;
              const int nb = (np + B - 1) / B;
              if (mgga) {
                detail::xc::DensityBlocked<2> dk{X.data(), F.data(), ldx, ldf, nf, out};
                for (int b = 0; b < nb; ++b)
                  dk(b);
              } else if (gga) {
                detail::xc::DensityBlocked<1> dk{X.data(), F.data(), ldx, ldf, nf, out};
                for (int b = 0; b < nb; ++b)
                  dk(b);
              } else {
                detail::xc::DensityBlocked<0> dk{X.data(), F.data(), ldx, ldf, nf, out};
                for (int b = 0; b < nb; ++b)
                  dk(b);
              }
            }

            // functional
            evaluate_terms(terms, pol, im.func.family(), np, rho.data(), sigma.data(), tau.data(),
                           exc.data(), vrho.data(), vsigma.data(), vtau.data());
            if (im.nl) {
              const double *ne = nl_e + g0, *nvr = nl_vr + g0, *nvs = nl_vs + g0;
              double *e = exc.data(), *vr = vrho.data(), *vs = vsigma.data();
              for (int g = 0; g < np; ++g) {
                e[g] += ne[g];
                if (ns == 2) {
                  vr[2 * g] += nvr[g];
                  vr[2 * g + 1] += nvr[g];
                  vs[3 * g] += nvs[g];
                  vs[3 * g + 1] += 2.0 * nvs[g];
                  vs[3 * g + 2] += nvs[g];
                } else {
                  vr[g] += nvr[g];
                  vs[g] += nvs[g];
                }
              }
            }
            {
              const double *r = rho.data(), *e = exc.data();
              for (int g = 0; g < np; ++g) {
                double n = r[size_t(ns) * g];
                if (ns == 2)
                  n += r[size_t(ns) * g + 1];
                ep[g0 + g] = cp[4 * g + 3] * n * e[g];
                edd[g0 + g] = n * e[g];
              }
            }

            double *gp0 = gpb.data(), *gp1 = gp0 + np, *gp2 = gp1 + np;
            std::memset(gp0, 0, size_t(np) * 3 * sizeof(double));
            const double *xd = X.data(), *fd = F.data();

            if (gga) {
              auto W = ws.take<double>(pf * ns);
              auto B = ws.take<double>(pf * ns);
              auto coef = ws.take<double>(size_t(np) * 4 * ns);
              double *cf = coef.data();
              detail::xc::PotentialCoefficients<1, double> pc{
                  cp, vrho.data(), vsigma.data(), grad.data(), nullptr, np, ns, cf};
              for (int g = 0; g < np; ++g)
                pc(g);
              detail::xc::PotentialCols<1, double, double> pw{xd, cf, ldx, np, nf, ns, np,
                                                              W.data()};
              for (int f = 0; f < nf; ++f)
                pw(f);
              for (int s = 0; s < ns; ++s)
                linalg::gemm(linalg::Op::N, linalg::Op::N, np, nf, nf, 1.0, W.data() + pf * s, np,
                             Dl.data() + size_t(nf) * nf * s, nf, 0.0, B.data() + pf * s, np, prec);

              auto vtb = ws.take<double>(mgga ? size_t(np) * ns : size_t(0));
              double *vtd = mgga ? vtb.data() : nullptr;
              if (mgga) {
                const double *vt_in = vtau.data();
                for (int g = 0; g < np; ++g) {
                  const double hw = 0.5 * cp[4 * g + 3];
                  for (int s = 0; s < ns; ++s)
                    vtd[size_t(s) * np + g] = hw * vt_in[size_t(ns) * g + s];
                }
              }

              const double *bd = B.data();
              for (int f = 0; f < nf; ++f) {
                const double *xf = xd + size_t(ldx) * f;
                const double *dx0 = xf + np, *dx1 = xf + 2 * size_t(np),
                             *dx2 = xf + 3 * size_t(np);
                const double *h0 = xf + 4 * size_t(np), *h1 = xf + 5 * size_t(np),
                             *h2 = xf + 6 * size_t(np), *h3 = xf + 7 * size_t(np),
                             *h4 = xf + 8 * size_t(np), *h5 = xf + 9 * size_t(np);
                double gf0 = 0.0, gf1 = 0.0, gf2 = 0.0;
                for (int s = 0; s < ns; ++s) {
                  const double *cs = cf + size_t(4) * s * np;
                  const double *vr = cs, *fj0 = cs + np, *fj1 = cs + 2 * size_t(np),
                               *fj2 = cs + 3 * size_t(np);
                  const double *fs = fd + size_t(ldf) * nf * s + size_t(ldf) * f;
                  const double *bs_f = bd + pf * s + size_t(np) * f;
                  if (mgga) {
                    const double *vt = vtd + size_t(s) * np;
                    const double *G0 = fs + np, *G1 = fs + 2 * size_t(np),
                                 *G2 = fs + 3 * size_t(np);
                    for (int g = 0; g < np; ++g) {
                      const double a0 = fj0[g], a1 = fj1[g], a2 = fj2[g];
                      const double hx = h0[g] * a0 + h1[g] * a1 + h2[g] * a2;
                      const double hy = h1[g] * a0 + h3[g] * a1 + h4[g] * a2;
                      const double hz = h2[g] * a0 + h4[g] * a1 + h5[g] * a2;
                      const double Fs = fs[g], Bs = bs_f[g], vtg = vt[g];
                      const double g0v = G0[g], g1v = G1[g], g2v = G2[g];
                      const double c0v = dx0[g] * Bs + (dx0[g] * vr[g] + hx) * Fs +
                                         vtg * (h0[g] * g0v + h1[g] * g1v + h2[g] * g2v);
                      const double c1v = dx1[g] * Bs + (dx1[g] * vr[g] + hy) * Fs +
                                         vtg * (h1[g] * g0v + h3[g] * g1v + h4[g] * g2v);
                      const double c2v = dx2[g] * Bs + (dx2[g] * vr[g] + hz) * Fs +
                                         vtg * (h2[g] * g0v + h4[g] * g1v + h5[g] * g2v);
                      gf0 += c0v;
                      gf1 += c1v;
                      gf2 += c2v;
                      gp0[g] += c0v;
                      gp1[g] += c1v;
                      gp2[g] += c2v;
                    }
                  } else {
                    for (int g = 0; g < np; ++g) {
                      const double a0 = fj0[g], a1 = fj1[g], a2 = fj2[g];
                      const double hx = h0[g] * a0 + h1[g] * a1 + h2[g] * a2;
                      const double hy = h1[g] * a0 + h3[g] * a1 + h4[g] * a2;
                      const double hz = h2[g] * a0 + h4[g] * a1 + h5[g] * a2;
                      const double Fs = fs[g], Bs = bs_f[g], vrg = vr[g];
                      const double c0v = dx0[g] * Bs + (dx0[g] * vrg + hx) * Fs;
                      const double c1v = dx1[g] * Bs + (dx1[g] * vrg + hy) * Fs;
                      const double c2v = dx2[g] * Bs + (dx2[g] * vrg + hz) * Fs;
                      gf0 += c0v;
                      gf1 += c1v;
                      gf2 += c2v;
                      gp0[g] += c0v;
                      gp1[g] += c1v;
                      gp2[g] += c2v;
                    }
                  }
                }
                const size_t off = 3 * size_t(fm[f]);
                gft[off] += gf0;
                gft[off + 1] += gf1;
                gft[off + 2] += gf2;
              }
            } else {
              auto vrb = ws.take<double>(size_t(np) * ns);
              double *vrd = vrb.data();
              const double *vr_in = vrho.data();
              for (int g = 0; g < np; ++g) {
                const double w = cp[4 * g + 3];
                for (int s = 0; s < ns; ++s)
                  vrd[size_t(s) * np + g] = w * vr_in[size_t(ns) * g + s];
              }
              for (int f = 0; f < nf; ++f) {
                const double *xf = xd + size_t(ldx) * f;
                const double *dx0 = xf + np, *dx1 = xf + 2 * size_t(np),
                             *dx2 = xf + 3 * size_t(np);
                double gf0 = 0.0, gf1 = 0.0, gf2 = 0.0;
                for (int s = 0; s < ns; ++s) {
                  const double *vr = vrd + size_t(s) * np;
                  const double *fs = fd + size_t(ldf) * nf * s + size_t(ldf) * f;
                  for (int g = 0; g < np; ++g) {
                    const double t0 = vr[g] * fs[g];
                    const double c0v = dx0[g] * t0;
                    const double c1v = dx1[g] * t0;
                    const double c2v = dx2[g] * t0;
                    gf0 += c0v;
                    gf1 += c1v;
                    gf2 += c2v;
                    gp0[g] += c0v;
                    gp1[g] += c1v;
                    gp2[g] += c2v;
                  }
                }
                const size_t off = 3 * size_t(fm[f]);
                gft[off] += gf0;
                gft[off + 1] += gf1;
                gft[off + 2] += gf2;
              }
            }

            double *gp_out = gpd + 3 * size_t(g0);
            for (int g = 0; g < np; ++g) {
              gp_out[3 * size_t(g)] = gp0[g];
              gp_out[3 * size_t(g) + 1] = gp1[g];
              gp_out[3 * size_t(g) + 2] = gp2[g];
            }
          }
        }
      }

      for (int tid = 0; tid < nt; ++tid) {
        const double *s = tgf[tid].data();
        for (size_t i = 0; i < 3 * size_t(nbf); ++i)
          gfd[i] += s[i];
      }
    }
  }
  if (!did_chunk_parallel) {
    if (im.gws.capacity() < need)
      im.gws = Workspace(need);
#else
  {
    if (im.gws.capacity() < need)
      im.gws = Workspace(need);
#endif
  for (const auto &c : im.chunks) {
    const int nf = c.nf;
    const int *fm = fmapd + c.f0;
    const int npb = block_points(c);
    Workspace::Frame chunk_frame(im.gws);
    auto Dl = im.gws.take<double>(size_t(nf) * nf * ns);
    {
      double *dl = Dl.data();
      Kokkos::parallel_for(
          "kint::xc::gather",
          Kokkos::MDRangePolicy<ExecSpace,
                                Kokkos::Rank<2, Kokkos::Iterate::Left, Kokkos::Iterate::Left>>(
              {0, 0}, {nf, nf}),
          KOKKOS_LAMBDA(const int i, const int j) {
            dl[i + size_t(nf) * j] = D0(fm[i], fm[j]);
            if (pol)
              dl[i + size_t(nf) * (j + nf)] = D1(fm[i], fm[j]);
          });
    }
    for (int p0 = 0; p0 < c.np; p0 += npb) {
      Workspace::Frame frame(im.gws);
      const int np = std::min(npb, c.np - p0);
      const size_t pf = size_t(np) * nf;
      const int ldx = nq * np, ldf = nqf * np;
      const int g0 = c.g0 + p0;
      auto X = im.gws.take<double>(pf * nq);
      auto F = im.gws.take<double>(pf * nqf * ns);
      auto W = im.gws.take<double>(pf * ns);
      auto B = im.gws.take<double>(pf * ns);
      auto C = im.gws.take<double>(pf * 3);
      auto rho = im.gws.take<double>(size_t(np) * ns);
      auto sigma = im.gws.take<double>(size_t(np) * 3);
      auto exc = im.gws.take<double>(size_t(np));
      auto vrho = im.gws.take<double>(size_t(np) * ns);
      auto vsigma = im.gws.take<double>(size_t(np) * 3);
      auto grad = im.gws.take<double>(size_t(np) * 3 * ns);
      auto tau = im.gws.take<double>(size_t(np) * ns);
      auto vtau = im.gws.take<double>(size_t(np) * ns);
      const double *cp = ptsd + 4 * size_t(g0);

      auto policy2 =
          Kokkos::MDRangePolicy<ExecSpace,
                                Kokkos::Rank<2, Kokkos::Iterate::Left, Kokkos::Iterate::Left>>(
              {0, 0}, {np, nf});
#if !KINT_DEVICE
      if (gga) {
        using K = detail::xc::CollocationSimd<2, double>;
        const int nt = (np + K::TILE - 1) / K::TILE;
        Kokkos::parallel_for("kint::xc::collocation", Range<>(0, c.nsh * nt),
                             K{bs, pure, cp, im.shell.data() + c.sh0, im.first.data() + c.sh0, np,
                               nt, ldx, size_t(np), X.data()});
      } else {
        using K = detail::xc::CollocationSimd<1, double>;
        const int nt = (np + K::TILE - 1) / K::TILE;
        Kokkos::parallel_for("kint::xc::collocation", Range<>(0, c.nsh * nt),
                             K{bs, pure, cp, im.shell.data() + c.sh0, im.first.data() + c.sh0, np,
                               nt, ldx, size_t(np), X.data()});
      }
#else
      auto coll =
          Kokkos::MDRangePolicy<ExecSpace,
                                Kokkos::Rank<2, Kokkos::Iterate::Left, Kokkos::Iterate::Left>>(
              {0, 0}, {np, c.nsh});
      if (gga)
        Kokkos::parallel_for("kint::xc::collocation", coll,
                             detail::xc::Collocation<2>{bs, pure, cp, im.shell.data() + c.sh0,
                                                        im.first.data() + c.sh0, ldx, size_t(np),
                                                        X.data()});
      else
        Kokkos::parallel_for("kint::xc::collocation", coll,
                             detail::xc::Collocation<1>{bs, pure, cp, im.shell.data() + c.sh0,
                                                        im.first.data() + c.sh0, ldx, size_t(np),
                                                        X.data()});
#endif
      linalg::gemm(linalg::Op::N, linalg::Op::N, ldf, nf * ns, nf, 1.0, X.data(), ldx, Dl.data(),
                   nf, 0.0, F.data(), ldf, prec);
      {
        const detail::xc::DensityOut out{np, ns, rho.data(), sigma.data(), grad.data(), tau.data()};
#if !KINT_DEVICE
        constexpr int B = detail::xc::DensityBlocked<0, double>::B;
        const int nb = (np + B - 1) / B;
        if (mgga)
          Kokkos::parallel_for("kint::xc::density", Range<>(0, nb),
                               detail::xc::DensityBlocked<2>{X.data(), F.data(), ldx, ldf, nf, out});
        else if (gga)
          Kokkos::parallel_for("kint::xc::density", Range<>(0, nb),
                               detail::xc::DensityBlocked<1>{X.data(), F.data(), ldx, ldf, nf, out});
        else
          Kokkos::parallel_for("kint::xc::density", Range<>(0, nb),
                               detail::xc::DensityBlocked<0>{X.data(), F.data(), ldx, ldf, nf, out});
#else
        auto launch = [&](auto d) {
          using Dk = decltype(d);
          if (ns == 1) {
            using Tk = detail::xc::DensityTeams<Dk, 1>;
            Kokkos::parallel_for("kint::xc::density",
                                 typename Tk::Policy((np + Tk::P - 1) / Tk::P, Tk::P * Tk::S)
                                     .set_scratch_size(0, Kokkos::PerTeam(Tk::scratch())),
                                 Tk{d});
          } else {
            using Tk = detail::xc::DensityTeams<Dk, 2>;
            Kokkos::parallel_for("kint::xc::density",
                                 typename Tk::Policy((np + Tk::P - 1) / Tk::P, Tk::P * Tk::S)
                                     .set_scratch_size(0, Kokkos::PerTeam(Tk::scratch())),
                                 Tk{d});
          }
        };
        if (mgga)
          launch(detail::xc::Density<2>{X.data(), F.data(), ldx, ldf, nf, out});
        else if (gga)
          launch(detail::xc::Density<1>{X.data(), F.data(), ldx, ldf, nf, out});
        else
          launch(detail::xc::Density<0>{X.data(), F.data(), ldx, ldf, nf, out});
#endif
      }
      evaluate_terms(terms, pol, im.func.family(), np, rho.data(), sigma.data(), tau.data(),
                     exc.data(), vrho.data(), vsigma.data(), vtau.data());
      if (im.nl)
        add_nonlocal(im.nl_exc.data() + g0, im.nl_vrho.data() + g0, im.nl_vsigma.data() + g0, np,
                     ns, exc.data(), vrho.data(), vsigma.data());
      {
        const double *r = rho.data(), *e = exc.data();
        Kokkos::parallel_for(
            "kint::xc::energy", Range<>(0, np), KOKKOS_LAMBDA(const int g) {
              double n = r[size_t(ns) * g];
              if (ns == 2)
                n += r[size_t(ns) * g + 1];
              ep[g0 + g] = cp[4 * g + 3] * n * e[g];
              edd[g0 + g] = n * e[g];
            });
      }
      if (gga) {
        // W's value block only: B = W D_s (a meta-GGA's tau term enters through vt)
        auto coef = im.gws.take<double>(size_t(np) * 4 * ns);
        Kokkos::parallel_for(
            "kint::xc::potential_coefficients", Range<>(0, np),
            detail::xc::PotentialCoefficients<1, double>{
                cp, vrho.data(), vsigma.data(), grad.data(), nullptr, np, ns, coef.data()});
        Kokkos::parallel_for(
            "kint::xc::potential", policy2,
            detail::xc::Potential<1, double>{X.data(), coef.data(), ldx, np, nf, ns, np, W.data()});
        for (int s = 0; s < ns; ++s)
          linalg::gemm(linalg::Op::N, linalg::Op::N, np, nf, nf, 1.0, W.data() + pf * s, np,
                       Dl.data() + size_t(nf) * nf * s, nf, 0.0, B.data() + pf * s, np, prec);
        if (mgga)
          Kokkos::parallel_for("kint::xc::gradient_terms", policy2,
                               detail::xc::GradientTerms<2>{
                                   X.data(), F.data(), B.data(), cp, vrho.data(), vsigma.data(),
                                   grad.data(), vtau.data(), ldx, np, nf, ns, ldf, C.data()});
        else
          Kokkos::parallel_for("kint::xc::gradient_terms", policy2,
                               detail::xc::GradientTerms<1>{
                                   X.data(), F.data(), B.data(), cp, vrho.data(), vsigma.data(),
                                   grad.data(), nullptr, ldx, np, nf, ns, ldf, C.data()});
      } else {
        Kokkos::parallel_for("kint::xc::gradient_terms", policy2,
                             detail::xc::GradientTerms<0>{X.data(), F.data(), nullptr, cp,
                                                          vrho.data(), vsigma.data(), grad.data(),
                                                          nullptr, ldx, np, nf, ns, ldf, C.data()});
      }
      const detail::xc::FunctionSums fsum{C.data(), fm, np, gfd};
      if constexpr (device_build)
        Kokkos::parallel_for("kint::xc::function_sums",
                             detail::xc::FunctionSums::Policy(nf, Kokkos::AUTO), fsum);
      else
        Kokkos::parallel_for("kint::xc::function_sums", Range<>(0, nf), fsum);
      Kokkos::parallel_for("kint::xc::point_sums", Range<>(0, np),
                           detail::xc::PointSums{C.data(), np, nf, gpd + 3 * size_t(g0)});
    }
  }
  }

  if (im.nl) {
    const double *nr = im.nl_rho.data(), *fh = im.nl_fhalf.data(), *gp = im.nl_gpos.data();
    Kokkos::parallel_for(
        "kint::xc::vv10_gradient", Range<>(0, im.npoints), KOKKOS_LAMBDA(const int g) {
          edd[g] += nr[g] * fh[g];
          for (int k = 0; k < 3; ++k)
            gpd[3 * size_t(g) + k] += gp[3 * size_t(g) + k];
        });
  }
  XCGradient out;
  out.energy = ordered_sum(im.epoint, im.npoints);
  auto hf = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, Gf);
  auto hp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, Gp);
  auto he = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, ed);
  out.function_terms.assign(hf.data(), hf.data() + 3 * size_t(nbf));
  out.point_terms.assign(3 * size_t(im.npoints), 0.0);
  out.energy_density.assign(im.npoints, 0.0);
  for (int g = 0; g < im.npoints; ++g) {
    const int o = im.source[g];
    for (int k = 0; k < 3; ++k)
      out.point_terms[3 * size_t(o) + k] = hp(3 * size_t(g) + k);
    out.energy_density[o] = he(g);
  }
  return out;
}

} // namespace kint

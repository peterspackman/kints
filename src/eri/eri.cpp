#include "eri/eri_plan.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace kint {

using detail::eri_fields;
using detail::EriClass;

namespace {

struct PairPrims {
  int sa, sb;
  double Q;
  std::vector<double> prim; // rows of eri_fields
  int np() const { return int(prim.size()) / eri_fields; }
};

// unit_b: B is a unit s function of exponent 0 on A's centre (sb == sa)
PairPrims pair_prims(const Basis &b, int sa, int sb, bool unit_b = false) {
  const auto &A = b.shells()[sa], &B = b.shells()[sb];
  const std::vector<double> zero{0.0}, one{1.0};
  const auto &Bexp = unit_b ? zero : B.exponents, &Bcoef = unit_b ? one : B.coefficients;
  const auto &Bc = unit_b ? A.center : B.center;
  PairPrims pp{sa, sb, 1.0, {}};
  double AB2 = 0.0;
  for (int d = 0; d < 3; ++d)
    AB2 += (A.center[d] - Bc[d]) * (A.center[d] - Bc[d]);
  for (size_t i = 0; i < A.exponents.size(); ++i)
    for (size_t j = 0; j < Bexp.size(); ++j) {
      const double a = A.exponents[i], c = Bexp[j], p = a + c;
      const double mu = a * c / p * AB2;
      if (mu > 34.5) // exp(-34.5) ~ 1e-15
        continue;
      const double K = A.coefficients[i] * Bcoef[j] * std::exp(-mu);
      double row[eri_fields];
      row[0] = p;
      row[4] = K / p;
      row[11] = 0.5 / p;
      row[12] = a;
      row[13] = c;
      for (int d = 0; d < 3; ++d) {
        const double P = (a * A.center[d] + c * Bc[d]) / p;
        row[1 + d] = P;
        row[5 + d] = P - A.center[d];
        row[8 + d] = P - Bc[d];
      }
      pp.prim.insert(pp.prim.end(), row, row + eri_fields);
    }
  return pp;
}

// Lays out one class from its pairs: subclasses by primitive count (fewest
// first), each sorted by Q descending.
EriClass build_class(int la, int lb, std::vector<PairPrims> pairs) {
  constexpr int W = detail::eri_lanes;
  std::stable_sort(pairs.begin(), pairs.end(), [](const PairPrims &x, const PairPrims &y) {
    return x.np() != y.np() ? x.np() < y.np() : x.Q > y.Q;
  });
  EriClass c;
  c.la = la;
  c.lb = lb;
  c.prim_off.push_back(0);
  for (size_t k = 0; k < pairs.size(); ++k) {
    const auto &p = pairs[k];
    if (c.subs.empty() || c.subs.back().np != p.np())
      c.subs.push_back({p.np(), int(k), 0, 0});
    c.subs.back().n++;
    c.sa.push_back(p.sa);
    c.sb.push_back(p.sb);
    c.Q.push_back(p.Q);
    c.sub_of.push_back(int(c.subs.size()) - 1);
    c.prim.insert(c.prim.end(), p.prim.begin(), p.prim.end());
    c.prim_off.push_back(int(c.prim.size()) / eri_fields);
  }
  for (auto &s : c.subs) {
    s.chunk_off = c.chunk.size();
    const int nchunk = (s.n + W - 1) / W;
    c.chunk.resize(c.chunk.size() + size_t(nchunk) * s.np * eri_fields * W, 0.0);
    for (int k = 0; k < nchunk * W; ++k) {
      const int pos = s.off + std::min(k, s.n - 1);
      const double *src = c.prim.data() + size_t(c.prim_off[pos]) * eri_fields;
      double *dst = c.chunk.data() + s.chunk_off + size_t(k / W) * s.np * eri_fields * W;
      for (int ip = 0; ip < s.np; ++ip)
        for (int f = 0; f < eri_fields; ++f)
          dst[(size_t(ip) * eri_fields + f) * W + k % W] =
              (k >= s.n && f == 4) ? 0.0 : src[size_t(ip) * eri_fields + f];
    }
  }
  return c;
}

} // namespace

ERIPlan::ERIPlan(const Basis &ao, double schwarz_floor, double omega)
    : m_impl(std::make_unique<Impl>(ao, schwarz_floor, false, omega)) {}

ERIPlan::Impl::Impl(const Basis &basis, double schwarz_floor, bool unit, double omega) {
  using detail::eri_class_index;
  auto &im = *this;
  const Basis &ao = basis;
  im.ao = basis;
  im.unit_b = unit;
  im.omega2 = omega * omega;
  for (const auto &s : ao.shells())
    im.centers.insert(im.centers.end(), s.center.begin(), s.center.end());
  detail::eri_prepare(im);
  const int lmax = unit ? max_l_aux : detail::eri_max_l;
  if (ao.max_l() > lmax)
    throw std::runtime_error("kint::ERIPlan: angular momentum above the compiled range");
  const auto &sh = ao.shells();
  const int nc = eri_class_index(lmax, lmax) + 1;
  std::vector<std::vector<PairPrims>> by_class(nc);
  for (int i = 0; i < ao.nshells(); ++i) {
    if (unit) {
      by_class[eri_class_index(sh[i].l, 0)].push_back(pair_prims(ao, i, i, true));
      continue;
    }
    for (int j = 0; j <= i; ++j) {
      int sa = i, sb = j;
      if (sh[sa].l < sh[sb].l)
        std::swap(sa, sb);
      auto pp = pair_prims(ao, sa, sb);
      if (pp.np())
        by_class[eri_class_index(sh[sa].l, sh[sb].l)].push_back(std::move(pp));
    }
  }
  std::vector<std::array<int, 2>> ls(nc);
  for (int la = 0; la <= lmax; ++la)
    for (int lb = 0; lb <= la; ++lb)
      ls[eri_class_index(la, lb)] = {la, lb};
  im.classes.resize(nc);
  for (int c = 0; c < nc; ++c) {
    if (by_class[c].empty())
      continue;
    // Schwarz bounds from the diagonal quartets, then the final layout
    EriClass tmp = build_class(ls[c][0], ls[c][1], by_class[c]);
    std::vector<double> Q(tmp.npos());
    detail::eri_schwarz(im, tmp, Q.data());
    std::vector<PairPrims> kept;
    for (int k = 0; k < tmp.npos(); ++k) {
      if (Q[k] < schwarz_floor)
        continue;
      PairPrims pp{
          tmp.sa[k], tmp.sb[k], Q[k],
          std::vector<double>(tmp.prim.begin() + size_t(tmp.prim_off[k]) * eri_fields,
                              tmp.prim.begin() + size_t(tmp.prim_off[k + 1]) * eri_fields)};
      kept.push_back(std::move(pp));
      im.qmax = std::max(im.qmax, Q[k]);
    }
    im.npairs += kept.size();
    im.classes[c] = build_class(ls[c][0], ls[c][1], std::move(kept));
  }
  detail::eri_upload(im);
}

ERIPlan::~ERIPlan() = default;
ERIPlan::ERIPlan(ERIPlan &&) noexcept = default;
ERIPlan &ERIPlan::operator=(ERIPlan &&) noexcept = default;

const Basis &ERIPlan::basis() const { return m_impl->ao; }
double ERIPlan::max_schwarz() const { return m_impl->qmax; }
size_t ERIPlan::npairs() const { return m_impl->npairs; }

void ERIPlan::set_gradient_fp32(double fp32_below) { m_impl->fp32 = fp32_below; }
void ERIPlan::set_jk_fp32(double fp32_below) { m_impl->fp32_jk = fp32_below; }

Matrix ERIPlan::jk_gradient(const Matrix &DJ, const std::vector<Matrix> &DK, double jf, double kf,
                            double threshold, double *energy) const {
  const auto &im = *m_impl;
  const int n = im.ao.nbf();
  if (DK.size() > 2)
    throw std::invalid_argument("kint::ERIPlan::jk_gradient: at most two DK");
  auto check = [&](const Matrix &M) {
    if (M.extent(0) != size_t(n) || M.extent(1) != size_t(n))
      throw std::invalid_argument("kint::ERIPlan::jk_gradient: density shape");
  };
  auto absmax = [&](const Matrix &M) {
    double m = 0.0;
    Kokkos::parallel_reduce(
        "kint::eri::absmax", Range<>(0, size_t(n) * n),
        KOKKOS_LAMBDA(const size_t i, double &v) {
          v = Kokkos::fmax(v, Kokkos::fabs(M.data()[i]));
        },
        Kokkos::Max<double>(m));
    return m;
  };
  check(DJ);
  double gmax = std::abs(jf) * absmax(DJ) * absmax(DJ);
  for (const auto &M : DK) {
    check(M);
    gmax = std::max(gmax, std::abs(kf) * absmax(M) * absmax(M));
  }
  const double cut = gmax > 0.0 ? threshold / gmax : -1.0;
  const double cut32 = gmax > 0.0 ? im.fp32 / gmax : 0.0;
  if (energy && !device_build) {
    // the host kernels' energy from J and K: one more pass over the integrals
    Matrix J("kint::eri::J", n, n), K("kint::eri::K", n, n), none;
    jk(DJ, J, none, 0.0);
    double e = 0.0;
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        e += 0.5 * jf * J(i, j) * DJ(i, j);
    for (const auto &D : DK) {
      jk(D, none, K, 0.0);
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
          e -= 0.5 * kf * K(i, j) * D(i, j);
    }
    *energy = e;
    energy = nullptr;
  }
  return detail::eri_jk_gradient(im, DJ, DK, jf, kf, cut, cut32, energy);
}

void ERIPlan::jk(const Matrix &D, Matrix J, Matrix K, double threshold) const {
  std::vector<Matrix> Jv, Kv;
  if (J.data())
    Jv.push_back(J);
  if (K.data())
    Kv.push_back(K);
  jk(std::vector<Matrix>{D}, Jv, Kv, threshold);
}

} // namespace kint

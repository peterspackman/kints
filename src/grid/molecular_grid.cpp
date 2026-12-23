#include "grid/grid_tables.h"
#include "grid/lebedev.h"
#include <algorithm>
#include <cmath>
#include <kint/grid.h>
#include <map>
#include <numeric>
#include <stdexcept>

namespace kint {

namespace grid {

CosxAtomSpec cosx_atom_spec(int Z, int level) {
  auto s = detail::cosx_spec(Z, level);
  if (s.num_radial == 0)
    throw std::invalid_argument("kint: no COSX grid for Z=" + std::to_string(Z) + " level " +
                                std::to_string(level));
  return s;
}

std::vector<double> cosx_atom_grid(int Z, int level) {
  const auto spec = cosx_atom_spec(Z, level);
  // Perez-Jorda Gauss-Chebyshev (second kind) with the M3 map
  // r = xi / ln2 * ln(2 / (1 - x)), innermost shell first.
  const int n = spec.num_radial;
  std::vector<double> r(n), wr(n);
  const double pi = 3.141592653589793238462643383279502884;
  const double n1 = n + 1.0, scale = spec.xi / std::log(2.0);
  for (int i = 1; i <= n; ++i) {
    const double t = i * pi / n1, st = std::sin(t), ct = std::cos(t);
    const double x = (n1 - 2.0 * i) / n1 + 2.0 / pi * (1.0 + 2.0 / 3.0 * st * st) * ct * st;
    const double wx = 16.0 / (3.0 * n1) * st * st * st * st;
    const double ri = scale * std::log(2.0 / (1.0 - x));
    r[n - i] = ri;
    wr[n - i] = wx * scale / (1.0 - x) * ri * ri;
  }
  std::vector<double> out;
  int shell = 0;
  for (const auto &[order, count] : spec.angular_runs) {
    const auto leb = lebedev(order);
    for (int k = 0; k < count; ++k, ++shell)
      for (int p = 0; p < order; ++p) {
        out.push_back(leb[4 * p] * r[shell]);
        out.push_back(leb[4 * p + 1] * r[shell]);
        out.push_back(leb[4 * p + 2] * r[shell]);
        out.push_back(4 * pi * wr[shell] * leb[4 * p + 3]);
      }
  }
  return out;
}

} // namespace grid

namespace {

// Bragg radii (angstrom), as occ uses them for partitioning.
constexpr double bragg[] = {
    0.35, 1.40, 1.45, 1.05, 0.85, 0.70, 0.65, 0.60, 0.50, 1.50, 1.80, 1.50, 1.25, 1.10, 1.00,
    1.00, 1.00, 1.80, 2.20, 1.80, 1.60, 1.40, 1.35, 1.40, 1.40, 1.40, 1.35, 1.35, 1.35, 1.35,
    1.30, 1.25, 1.15, 1.15, 1.15, 1.90, 2.35, 2.00, 1.80, 1.55, 1.45, 1.45, 1.35, 1.30, 1.35,
    1.40, 1.60, 1.55, 1.55, 1.45, 1.45, 1.40, 1.40, 2.10, 2.60, 2.15, 1.95, 1.85, 1.85, 1.85,
    1.85, 1.85, 1.85, 1.80, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.55, 1.45, 1.35, 1.35,
    1.30, 1.35, 1.35, 1.35, 1.50, 1.90, 1.80, 1.60, 1.90, 1.45, 2.10};

double bragg_radius_bohr(int Z) {
  const double r = (Z >= 1 && Z <= int(std::size(bragg)) ? bragg[Z - 1] : 1.0) / 0.52917721067;
  return std::round(r * 1000.0) / 1000.0;
}

// Recursive coordinate bisection of points [x, y, z, w]* into leaves of at
// most bs points; returns the permutation and leaf offsets.
void rcb(const std::vector<double> &g, std::vector<int> &idx, int lo, int hi, int bs,
         std::vector<int> &offsets) {
  if (hi - lo <= bs) {
    offsets.push_back(hi);
    return;
  }
  double mn[3] = {1e300, 1e300, 1e300}, mx[3] = {-1e300, -1e300, -1e300};
  for (int k = lo; k < hi; ++k)
    for (int d = 0; d < 3; ++d) {
      mn[d] = std::min(mn[d], g[4 * idx[k] + d]);
      mx[d] = std::max(mx[d], g[4 * idx[k] + d]);
    }
  int ax = 0;
  for (int d = 1; d < 3; ++d)
    if (mx[d] - mn[d] > mx[ax] - mn[ax])
      ax = d;
  const int mid = lo + (hi - lo) / 2;
  std::nth_element(idx.begin() + lo, idx.begin() + mid, idx.begin() + hi,
                   [&](int a, int b) { return g[4 * a + ax] < g[4 * b + ax]; });
  rcb(g, idx, lo, mid, bs, offsets);
  rcb(g, idx, mid, hi, bs, offsets);
}

struct Template {
  std::vector<double> pts;  // batched order
  std::vector<int> offsets; // leaves, starting with 0
};

Template make_template(int Z, int level, int bs) {
  const auto g = grid::cosx_atom_grid(Z, level);
  const int n = int(g.size() / 4);
  std::vector<int> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  Template t;
  t.offsets.push_back(0);
  rcb(g, idx, 0, n, bs, t.offsets);
  t.pts.resize(g.size());
  for (int k = 0; k < n; ++k)
    for (int c = 0; c < 4; ++c)
      t.pts[4 * k + c] = g[4 * idx[k] + c];
  return t;
}

// Becke switching factor s(nu_bc) = 0.5 * (1 - f3(nu_bc)) from distances
// rb, rc and precomputed (1 / R_bc, a_ta(b, c)).
KINT_FN double becke_s(double rb, double rc, double invR, double a_ta) {
  double nu = (rb - rc) * invR;
  nu += a_ta * (1.0 - nu * nu);
  nu = 0.5 * (3.0 - nu * nu) * nu;
  nu = 0.5 * (3.0 - nu * nu) * nu;
  nu = 0.5 * (3.0 - nu * nu) * nu;
  return 0.5 * (1.0 - nu);
}

// Becke cell function fallback for very large atom counts (no pair table).
KINT_FN double becke_cell(const Kokkos::View<const double *[4], MemSpace> &atoms, int b, double x,
                          double y, double z, double thresh = 0.0) {
  const int n = int(atoms.extent(0));
  const double bx = atoms(b, 0), by = atoms(b, 1), bz = atoms(b, 2);
  const double rb = Kokkos::sqrt((x - bx) * (x - bx) + (y - by) * (y - by) + (z - bz) * (z - bz));
  double p = 1.0;
  for (int c = 0; c < n && p > thresh; ++c) {
    if (c == b)
      continue;
    const double cx = atoms(c, 0), cy = atoms(c, 1), cz = atoms(c, 2);
    const double rc = Kokkos::sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy) + (z - cz) * (z - cz));
    const double R =
        Kokkos::sqrt((bx - cx) * (bx - cx) + (by - cy) * (by - cy) + (bz - cz) * (bz - cz));
    double nu = (rb - rc) / R;
    const double chi = atoms(b, 3) / atoms(c, 3);
    if (Kokkos::fabs(chi - 1.0) > 1e-14) {
      const double u = (chi - 1.0) / (chi + 1.0);
      const double a = Kokkos::fmin(0.5, Kokkos::fmax(-0.5, u / (u * u - 1.0)));
      nu += a * (1.0 - nu * nu);
    }
    for (int k = 0; k < 3; ++k)
      nu = 0.5 * (3.0 - nu * nu) * nu;
    p *= 0.5 * (1.0 - nu);
  }
  return p > thresh ? p : 0.0;
}

KINT_FN double becke_eval_cell(
    const double *r, const Kokkos::View<const double **, Kokkos::LayoutRight, MemSpace> &pair,
    int na, int a, int nearest, int b, double thresh) {
  const double rb = r[b];
  double p = 1.0;
  if (nearest != b) {
    p *= becke_s(rb, r[nearest], pair(b, 2 * nearest), pair(b, 2 * nearest + 1));
    if (p <= thresh)
      return 0.0;
  }
  if (a != b && a != nearest) {
    p *= becke_s(rb, r[a], pair(b, 2 * a), pair(b, 2 * a + 1));
    if (p <= thresh)
      return 0.0;
  }
  for (int c = 0; c < na; ++c) {
    if (c == b || c == nearest || c == a)
      continue;
    p *= becke_s(rb, r[c], pair(b, 2 * c), pair(b, 2 * c + 1));
    if (p <= thresh)
      return 0.0;
  }
  return p;
}

template <int MAX_A>
void becke_partition_cached(
    const Kokkos::View<const double *[4], MemSpace> &catoms,
    const Kokkos::View<const double **, Kokkos::LayoutRight, MemSpace> &pair,
    const Kokkos::View<const double *[4], MemSpace> &d_tmpl,
    const Kokkos::View<const int *, MemSpace> &d_pt_atom,
    const Kokkos::View<const int *, MemSpace> &d_pt_tmpl,
    const Kokkos::View<double *[4], MemSpace> &raw, const Kokkos::View<int *, MemSpace> &keep,
    int nraw, double cutoff) {
  const int na = int(catoms.extent(0));
  Kokkos::parallel_for(
      "kint::grid::becke", Range<>(0, nraw), KOKKOS_LAMBDA(const int g) {
        const int a = d_pt_atom(g), t = d_pt_tmpl(g);
        const double x = catoms(a, 0) + d_tmpl(t, 0), y = catoms(a, 1) + d_tmpl(t, 1),
                     z = catoms(a, 2) + d_tmpl(t, 2);
        double r[MAX_A];
        int nearest = 0;
        double rmin = 1e300;
        for (int b = 0; b < na; ++b) {
          const double dx = x - catoms(b, 0), dy = y - catoms(b, 1), dz = z - catoms(b, 2);
          const double rb = Kokkos::sqrt(dx * dx + dy * dy + dz * dz);
          r[b] = rb;
          if (rb < rmin) {
            rmin = rb;
            nearest = b;
          }
        }
        double frac = 0.0;
        const double pa = becke_eval_cell(r, pair, na, a, nearest, a, 0.0);
        if (pa > 0.0) {
          double sum = pa;
          bool dropped = false;
          if (nearest != a) {
            sum += becke_eval_cell(r, pair, na, a, nearest, nearest, 1e-20 * sum);
            if (cutoff > 0.0 && pa < cutoff * sum)
              dropped = true;
          }
          if (!dropped) {
            for (int b = 0; b < na; ++b) {
              if (b == a || b == nearest)
                continue;
              sum += becke_eval_cell(r, pair, na, a, nearest, b, 1e-20 * sum);
              if (cutoff > 0.0 && pa < cutoff * sum) {
                dropped = true;
                break;
              }
            }
          }
          if (!dropped)
            frac = pa / sum;
        }
        raw(g, 0) = x;
        raw(g, 1) = y;
        raw(g, 2) = z;
        raw(g, 3) = d_tmpl(t, 3) * frac;
        keep(g) = cutoff > 0.0 ? (frac >= cutoff) : 1;
      });
}

} // namespace

MolecularGrid MolecularGrid::cosx(const std::vector<Atom> &atoms, int level, GridOptions opts) {
  const int na = int(atoms.size());
  std::map<int, Template> tmpl;
  for (const auto &a : atoms)
    if (!tmpl.count(a.Z))
      tmpl.emplace(a.Z, make_template(a.Z, level, opts.batch_size));

  // Raw points of every atom (template order) and their template batches.
  std::vector<double> tp;
  std::map<int, int> tp_off;
  for (auto &[Z, t] : tmpl) {
    tp_off[Z] = int(tp.size() / 4);
    tp.insert(tp.end(), t.pts.begin(), t.pts.end());
  }
  std::vector<int> pt_atom, pt_tmpl, raw_batch{0};
  for (int a = 0; a < na; ++a) {
    const auto &t = tmpl.at(atoms[a].Z);
    const int n = t.offsets.back(), base = int(pt_atom.size());
    for (int k = 0; k < n; ++k) {
      pt_atom.push_back(a);
      pt_tmpl.push_back(tp_off[atoms[a].Z] + k);
    }
    for (size_t b = 1; b < t.offsets.size(); ++b)
      raw_batch.push_back(base + t.offsets[b]);
  }
  const int nraw = int(pt_atom.size()), nrb = int(raw_batch.size()) - 1;

  auto up_i = [](const std::vector<int> &v, const char *name) {
    Kokkos::View<int *, MemSpace> d(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(name)), v.size());
    auto h = Kokkos::create_mirror_view(d);
    for (size_t i = 0; i < v.size(); ++i)
      h(i) = v[i];
    Kokkos::deep_copy(d, h);
    return d;
  };
  Kokkos::View<double *[4], MemSpace> d_tmpl(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::grid::templates"), tp.size() / 4);
  Kokkos::View<double *[4], MemSpace> d_atoms(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::grid::atoms"), na);
  {
    auto h = Kokkos::create_mirror_view(d_tmpl);
    for (size_t k = 0; k < tp.size() / 4; ++k)
      for (int c = 0; c < 4; ++c)
        h(k, c) = tp[4 * k + c];
    Kokkos::deep_copy(d_tmpl, h);
    auto ha = Kokkos::create_mirror_view(d_atoms);
    for (int a = 0; a < na; ++a) {
      for (int c = 0; c < 3; ++c)
        ha(a, c) = atoms[a].r[c];
      ha(a, 3) = std::sqrt(bragg_radius_bohr(atoms[a].Z));
    }
    Kokkos::deep_copy(d_atoms, ha);
  }
  auto d_pt_atom = up_i(pt_atom, "kint::grid::pt_atom");
  auto d_pt_tmpl = up_i(pt_tmpl, "kint::grid::pt_tmpl");
  auto d_raw_batch = up_i(raw_batch, "kint::grid::raw_batch");

  // Partitioned points and which survive the cutoff.
  Kokkos::View<double *[4], MemSpace> raw(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::grid::raw"), nraw);
  Kokkos::View<int *, MemSpace> keep("kint::grid::keep", nraw + 1);
  const double cutoff = opts.partition_cutoff;
  Kokkos::View<const double *[4], MemSpace> catoms = d_atoms;
  if (na <= 512) {
    // Precompute interatomic inverse distances and Treutler-Ahlrichs shift
    // parameters once so the per-point Becke kernel needs only na sqrts and
    // zero divisions inside the atom-pair loop.
    Kokkos::View<double **, Kokkos::LayoutRight, MemSpace> d_pair(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "kint::grid::pair"), na, 2 * na);
    auto hp = Kokkos::create_mirror_view(d_pair);
    std::vector<double> rad(na);
    for (int a = 0; a < na; ++a)
      rad[a] = std::sqrt(bragg_radius_bohr(atoms[a].Z));
    for (int b = 0; b < na; ++b) {
      for (int c = 0; c < na; ++c) {
        if (b == c) {
          hp(b, 2 * c) = 0.0;
          hp(b, 2 * c + 1) = 0.0;
          continue;
        }
        const double dx = atoms[b].r[0] - atoms[c].r[0], dy = atoms[b].r[1] - atoms[c].r[1],
                     dz = atoms[b].r[2] - atoms[c].r[2];
        const double R = std::sqrt(dx * dx + dy * dy + dz * dz);
        hp(b, 2 * c) = R > 0.0 ? 1.0 / R : 0.0;
        const double chi = rad[b] / rad[c];
        double a_ta = 0.0;
        if (std::abs(chi - 1.0) > 1e-14) {
          const double u = (chi - 1.0) / (chi + 1.0);
          a_ta = std::clamp(u / (u * u - 1.0), -0.5, 0.5);
        }
        hp(b, 2 * c + 1) = a_ta;
      }
    }
    Kokkos::deep_copy(d_pair, hp);
    Kokkos::View<const double **, Kokkos::LayoutRight, MemSpace> cpair = d_pair;
    if (na <= 128)
      becke_partition_cached<128>(catoms, cpair, d_tmpl, d_pt_atom, d_pt_tmpl, raw, keep, nraw,
                                  cutoff);
    else
      becke_partition_cached<512>(catoms, cpair, d_tmpl, d_pt_atom, d_pt_tmpl, raw, keep, nraw,
                                  cutoff);
  } else {
    Kokkos::parallel_for(
        "kint::grid::becke", Range<>(0, nraw), KOKKOS_LAMBDA(const int g) {
          const int a = d_pt_atom(g), t = d_pt_tmpl(g);
          const double x = catoms(a, 0) + d_tmpl(t, 0), y = catoms(a, 1) + d_tmpl(t, 1),
                       z = catoms(a, 2) + d_tmpl(t, 2);
          double frac = 0.0;
          const double pa = becke_cell(catoms, a, x, y, z);
          if (pa > 0.0) {
            double sum = pa;
            bool dropped = false;
            for (int b = 0; b < int(catoms.extent(0)); ++b) {
              if (b == a)
                continue;
              sum += becke_cell(catoms, b, x, y, z, 1e-20 * sum);
              if (cutoff > 0.0 && pa < cutoff * sum) {
                dropped = true;
                break;
              }
            }
            if (!dropped)
              frac = pa / sum;
          }
          raw(g, 0) = x;
          raw(g, 1) = y;
          raw(g, 2) = z;
          raw(g, 3) = d_tmpl(t, 3) * frac;
          keep(g) = cutoff > 0.0 ? (frac >= cutoff) : 1;
        });
  }
  // keep -> exclusive prefix (new index), keep(nraw) = total
  Kokkos::parallel_scan(
      "kint::grid::scan_points", Range<>(0, nraw + 1),
      KOKKOS_LAMBDA(const int g, int &acc, const bool final) {
        const int v = g < nraw ? keep(g) : 0;
        if (final)
          keep(g) = acc;
        acc += v;
      });
  int npts = 0;
  Kokkos::deep_copy(npts, Kokkos::subview(keep, nraw));
  // Non-empty batches.
  Kokkos::View<int *, MemSpace> bkeep("kint::grid::bkeep", nrb + 1);
  Kokkos::parallel_scan(
      "kint::grid::scan_batches", Range<>(0, nrb + 1),
      KOKKOS_LAMBDA(const int b, int &acc, const bool final) {
        const int v = b < nrb ? int(keep(d_raw_batch(b + 1)) > keep(d_raw_batch(b))) : 0;
        if (final)
          bkeep(b) = acc;
        acc += v;
      });
  int nb = 0;
  Kokkos::deep_copy(nb, Kokkos::subview(bkeep, nrb));

  MolecularGrid out;
  out.m_npoints = npts;
  out.m_nbatches = nb;
  auto &dev = out.m_dev;
  dev.points = decltype(dev.points)("kint::grid::points", npts);
  dev.batch_offset = Kokkos::View<int *, MemSpace>("kint::grid::batch_offset", nb + 1);
  dev.batch_sphere = decltype(dev.batch_sphere)("kint::grid::batch_sphere", nb);
  dev.batch_atom = Kokkos::View<int *, MemSpace>("kint::grid::batch_atom", nb);
  dev.atoms = decltype(dev.atoms)("kint::grid::partition_atoms", na);
  Kokkos::deep_copy(dev.atoms, d_atoms);
  auto P = dev.points;
  auto BO = dev.batch_offset;
  auto BA = dev.batch_atom;
  Kokkos::parallel_for(
      "kint::grid::compact", Range<>(0, nraw), KOKKOS_LAMBDA(const int g) {
        if (keep(g + 1) > keep(g))
          for (int c = 0; c < 4; ++c)
            P(keep(g), c) = raw(g, c);
      });
  Kokkos::parallel_for(
      "kint::grid::batches", Range<>(0, nrb), KOKKOS_LAMBDA(const int b) {
        if (bkeep(b + 1) > bkeep(b)) {
          BO(bkeep(b)) = keep(d_raw_batch(b));
          BA(bkeep(b)) = d_pt_atom(d_raw_batch(b));
        }
        if (b == nrb - 1)
          BO(bkeep(nrb)) = keep(d_raw_batch(nrb));
      });
  auto S = dev.batch_sphere;
  int maxb = 0;
  Kokkos::parallel_reduce(
      "kint::grid::spheres", Range<>(0, nb),
      KOKKOS_LAMBDA(const int b, int &mx) {
        const int s = BO(b), e = BO(b + 1);
        double c[3] = {0, 0, 0}, wmax = 0;
        for (int g = s; g < e; ++g) {
          for (int d = 0; d < 3; ++d)
            c[d] += P(g, d);
          wmax = Kokkos::fmax(wmax, Kokkos::fabs(P(g, 3)));
        }
        for (int d = 0; d < 3; ++d)
          c[d] /= (e - s);
        double r2 = 0;
        for (int g = s; g < e; ++g) {
          const double dx = P(g, 0) - c[0], dy = P(g, 1) - c[1], dz = P(g, 2) - c[2];
          r2 = Kokkos::fmax(r2, dx * dx + dy * dy + dz * dz);
        }
        for (int d = 0; d < 3; ++d)
          S(b, d) = c[d];
        S(b, 3) = Kokkos::sqrt(r2);
        S(b, 4) = wmax;
        mx = Kokkos::max(mx, e - s);
      },
      Kokkos::Max<int>(maxb));
  out.m_max_batch = maxb;
  return out;
}

MolecularGrid MolecularGrid::from_points(const std::vector<Atom> &atoms,
                                         const std::vector<std::array<double, 4>> &points,
                                         const std::vector<int> &point_atom, GridOptions opts,
                                         const std::vector<double> &partition_size) {
  const int na = int(atoms.size());
  const size_t np = points.size();
  if (point_atom.size() != np)
    throw std::invalid_argument("kint::MolecularGrid::from_points: one atom per point");
  std::vector<std::vector<int>> per_atom(na);
  for (size_t k = 0; k < np; ++k) {
    const int a = point_atom[k];
    if (a < 0 || a >= na)
      throw std::invalid_argument("kint::MolecularGrid::from_points: atom index out of range");
    per_atom[a].push_back(int(k));
  }
  std::vector<double> flat(4 * np);
  for (size_t k = 0; k < np; ++k)
    for (int c = 0; c < 4; ++c)
      flat[4 * k + c] = points[k][c];
  // per atom: bisect its points into batches, appended in leaf order
  std::vector<int> order, offsets{0}, batch_atom;
  order.reserve(np);
  for (int a = 0; a < na; ++a) {
    auto &idx = per_atom[a];
    if (idx.empty())
      continue;
    std::vector<int> leaf{0};
    rcb(flat, idx, 0, int(idx.size()), opts.batch_size, leaf);
    for (size_t b = 1; b < leaf.size(); ++b) {
      offsets.push_back(int(order.size()) + leaf[b]);
      batch_atom.push_back(a);
    }
    order.insert(order.end(), idx.begin(), idx.end());
  }
  const int nb = int(batch_atom.size());

  MolecularGrid out;
  out.m_npoints = int(np);
  out.m_nbatches = nb;
  auto &dev = out.m_dev;
  dev.points = decltype(dev.points)("kint::grid::points", np);
  dev.batch_offset = Kokkos::View<int *, MemSpace>("kint::grid::batch_offset", nb + 1);
  dev.batch_sphere = decltype(dev.batch_sphere)("kint::grid::batch_sphere", nb);
  dev.batch_atom = Kokkos::View<int *, MemSpace>("kint::grid::batch_atom", nb);
  dev.atoms = decltype(dev.atoms)("kint::grid::partition_atoms", na);
  auto hp = Kokkos::create_mirror_view(dev.points);
  auto ho = Kokkos::create_mirror_view(dev.batch_offset);
  auto hs = Kokkos::create_mirror_view(dev.batch_sphere);
  auto hb = Kokkos::create_mirror_view(dev.batch_atom);
  auto ha = Kokkos::create_mirror_view(dev.atoms);
  for (size_t k = 0; k < np; ++k)
    for (int c = 0; c < 4; ++c)
      hp(k, c) = flat[4 * size_t(order[k]) + c];
  int maxb = 0;
  for (int b = 0; b < nb; ++b) {
    const int s = offsets[b], e = offsets[b + 1];
    ho(b) = s;
    hb(b) = batch_atom[b];
    double c[3] = {0, 0, 0}, wmax = 0, r2 = 0;
    for (int g = s; g < e; ++g) {
      for (int d = 0; d < 3; ++d)
        c[d] += hp(g, d);
      wmax = std::max(wmax, std::abs(hp(g, 3)));
    }
    for (int d = 0; d < 3; ++d)
      c[d] /= (e - s);
    for (int g = s; g < e; ++g) {
      const double dx = hp(g, 0) - c[0], dy = hp(g, 1) - c[1], dz = hp(g, 2) - c[2];
      r2 = std::max(r2, dx * dx + dy * dy + dz * dz);
    }
    for (int d = 0; d < 3; ++d)
      hs(b, d) = c[d];
    hs(b, 3) = std::sqrt(r2);
    hs(b, 4) = wmax;
    maxb = std::max(maxb, e - s);
  }
  ho(nb) = int(np);
  for (int a = 0; a < na; ++a) {
    for (int c = 0; c < 3; ++c)
      ha(a, c) = atoms[a].r[c];
    ha(a, 3) = int(partition_size.size()) == na ? partition_size[a]
                                                : std::sqrt(bragg_radius_bohr(atoms[a].Z));
  }
  Kokkos::deep_copy(dev.points, hp);
  Kokkos::deep_copy(dev.batch_offset, ho);
  Kokkos::deep_copy(dev.batch_sphere, hs);
  Kokkos::deep_copy(dev.batch_atom, hb);
  Kokkos::deep_copy(dev.atoms, ha);
  out.m_max_batch = maxb;
  out.m_source = std::move(order);
  return out;
}

} // namespace kint

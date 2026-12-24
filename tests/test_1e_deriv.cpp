// Unit tests for uncontracted 1e nabla matrices, multipole ket-gradient
// matrices, 1e/point-charge skeleton Hessians, and batched point-charge ops.
#include "libcint_ref.h"
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstdio>
#include <kint/host.h>
#include <kint/integrals.h>

extern "C" {
int int1e_ipovlp_sph(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int1e_ipkin_sph(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int1e_ipnuc_sph(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int1e_irp_sph(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int1e_irrp_sph(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int1e_ipovlp_cart(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int1e_ipkin_cart(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int1e_ipnuc_cart(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int1e_irp_cart(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int1e_irrp_cart(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
}

using namespace kint;
using namespace kint::test;

namespace {

struct Atom {
  int Z;
  std::array<double, 3> r;
};

const std::vector<Atom> atoms = {
    {8, {0.0, 0.1, -0.2}}, {1, {0.3, 1.5, 0.8}}, {6, {-1.2, -0.6, 1.1}}};

Shell sh(int l, std::array<double, 3> r, std::vector<double> e, std::vector<double> c) {
  return Shell{l, r, std::move(e), std::move(c)};
}

std::vector<std::pair<int, Shell>> ao_shells() {
  std::vector<std::pair<int, Shell>> s;
  for (int a = 0; a < 3; ++a) {
    const auto r = atoms[a].r;
    s.push_back({a, sh(0, r, {130.7, 23.8, 6.44}, {0.154, 0.535, 0.444})});
    s.push_back({a, sh(1, r, {5.03, 1.17, 0.38}, {0.156, 0.607, 0.392})});
    s.push_back({a, sh(2, r, {1.2, 0.4}, {0.6, 0.5})});
  }
  s.push_back({0, sh(3, atoms[0].r, {0.9}, {1.0})});
  s.push_back({2, sh(4, atoms[2].r, {1.1}, {1.0})});
  return s;
}

std::vector<host::Shell> to_host_shells(const std::vector<std::pair<int, Shell>> &s) {
  std::vector<host::Shell> out;
  for (const auto &[a, x] : s)
    out.push_back({x.l, x.center, x.exponents, x.coefficients});
  return out;
}

CintSystem make_cint(bool cart, std::array<double, 3> common_origin = {0.0, 0.0, 0.0}) {
  CintSystem cs;
  cs.env.assign(PTR_ENV_START, 0.0);
  for (int d = 0; d < 3; ++d)
    cs.env[PTR_COMMON_ORIG + d] = common_origin[d];
  for (auto &a : atoms)
    cs.add_centre(a.r, a.Z);
  for (auto &[a, s] : ao_shells()) {
    cs.ao_shells.push_back(cs.nbas);
    cs.add_shell(s, a, cart);
  }
  return cs;
}

using Fn = int (*)(double *, int *, int *, int *, int, int *, int, double *, void *, double *);

int nfun(int l, bool pure) { return pure ? 2 * l + 1 : (l + 1) * (l + 2) / 2; }

double compare_tensor3(const std::vector<double> &got, int n, int ncomp, CintSystem &cs, Fn fn,
                       bool pure, const std::vector<int> &cint_slice_map = {}) {
  double err = 0.0, big = 0.0;
  const int ncomp_cint = cint_slice_map.empty() ? ncomp : int(cint_slice_map.size());
  int cint_max = ncomp;
  for (int c : cint_slice_map)
    cint_max = std::max(cint_max, c + 1);
  int fi = 0;
  for (int si : cs.ao_shells) {
    const int ni = nfun(cs.bas[si * BAS_SLOTS + ANG_OF], pure);
    int fj = 0;
    for (int sj : cs.ao_shells) {
      const int nj = nfun(cs.bas[sj * BAS_SLOTS + ANG_OF], pure);
      std::vector<double> buf(size_t(ni) * nj * cint_max, 0.0);
      int shls[2] = {si, sj};
      fn(buf.data(), nullptr, shls, cs.atm.data(), cs.natm, cs.bas.data(), cs.nbas, cs.env.data(),
         nullptr, nullptr);
      for (int c = 0; c < ncomp_cint; ++c) {
        const int cs_idx = cint_slice_map.empty() ? c : cint_slice_map[c];
        for (int j = 0; j < nj; ++j)
          for (int i = 0; i < ni; ++i) {
            const double ref = buf[size_t(cs_idx) * ni * nj + j * ni + i];
            const double val = got[size_t(c) * n * n + (fj + j) * n + (fi + i)];
            err = std::max(err, std::abs(val - ref));
            big = std::max(big, std::abs(ref));
          }
      }
      fj += nj;
    }
    fi += ni;
  }
  return big > 0.0 ? err / big : err;
}

} // namespace

TEST_CASE("1e nabla matrices match libcint", "[1e_deriv]") {
  const bool pure = GENERATE(true, false);
  const auto shs = ao_shells();
  host::OneElectron oe(to_host_shells(shs), pure);
  const int n = oe.nbf();
  auto cs = make_cint(!pure);

  std::vector<std::array<double, 4>> charges;
  for (const auto &a : atoms)
    charges.push_back({double(a.Z), a.r[0], a.r[1], a.r[2]});

  std::vector<double> Sg(3 * n * n), Tg(3 * n * n), Vg(3 * n * n);
  oe.overlap_nabla(Sg.data());
  oe.kinetic_nabla(Tg.data());
  oe.nuclear_nabla(charges, Vg.data());

  const double es = compare_tensor3(Sg, n, 3, cs, pure ? int1e_ipovlp_sph : int1e_ipovlp_cart,
                                    pure);
  const double et = compare_tensor3(Tg, n, 3, cs, pure ? int1e_ipkin_sph : int1e_ipkin_cart, pure);
  const double ev = compare_tensor3(Vg, n, 3, cs, pure ? int1e_ipnuc_sph : int1e_ipnuc_cart, pure);
  std::printf("pure=%d 1e nabla rel err: S=%.2e T=%.2e V=%.2e\n", pure, es, et, ev);
  CHECK(es < 1e-12);
  CHECK(et < 1e-12);
  CHECK(ev < 1e-12);
}

TEST_CASE("multipole ket-gradient matrices match libcint", "[1e_deriv]") {
  const bool pure = GENERATE(true, false);
  const std::array<double, 3> origin = {0.25, -0.4, 0.7};
  const auto shs = ao_shells();
  host::OneElectron oe(to_host_shells(shs), pure);
  const int n = oe.nbf();
  auto cs = make_cint(!pure, origin);

  std::vector<double> irp(9 * n * n), irrp(18 * n * n);
  oe.multipole_nabla(1, origin, irp.data());
  oe.multipole_nabla(2, origin, irrp.data());

  const double e1 = compare_tensor3(irp, n, 9, cs, pure ? int1e_irp_sph : int1e_irp_cart, pure);
  // libcint int1e_irrp has 9*3 = 27 slices: row-major (xx,xy,xz,yx,yy,yz,zx,zy,zz) x (x,y,z).
  // kint stores the 6 unique upper-triangle components (xx=0, xy=1, xz=2, yy=4, yz=5, zz=8) x 3.
  const int qidx[6] = {0, 1, 2, 4, 5, 8};
  std::vector<int> qmap;
  for (int q : qidx)
    for (int d = 0; d < 3; ++d)
      qmap.push_back(3 * q + d);
  const double e2 = compare_tensor3(irrp, n, 18, cs, pure ? int1e_irrp_sph : int1e_irrp_cart, pure,
                                    qmap);
  std::printf("pure=%d multipole nabla rel err: dipole=%.2e quadrupole=%.2e\n", pure, e1, e2);
  CHECK(e1 < 1e-12);
  CHECK(e2 < 1e-12);
}

TEST_CASE("1e skeleton Hessian matches finite differences of 1e gradient", "[1e_deriv]") {
  const bool pure = GENERATE(true, false);
  const bool include_st = GENERATE(true, false);
  const auto shs = ao_shells();
  const int natom = int(atoms.size());
  std::vector<int> sh_atom;
  for (const auto &[a, x] : shs)
    sh_atom.push_back(a);

  // Mix of moving charges (nuclei) and a fixed external charge (owner = -1).
  std::vector<std::array<double, 4>> charges;
  std::vector<int> q_atom;
  for (int a = 0; a < natom; ++a) {
    charges.push_back({double(atoms[a].Z), atoms[a].r[0], atoms[a].r[1], atoms[a].r[2]});
    q_atom.push_back(a);
  }
  charges.push_back({-0.65, 0.9, -0.8, 0.5});
  q_atom.push_back(-1);

  host::OneElectron oe(to_host_shells(shs), pure);
  const int n = oe.nbf();
  std::vector<double> P(n * n), Q(n * n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i <= j; ++i) {
      const double vp = std::sin(0.2 + 0.3 * i + 0.17 * j);
      const double vq = std::cos(0.4 - 0.13 * i + 0.29 * j);
      P[j * n + i] = P[i * n + j] = vp;
      Q[j * n + i] = Q[i * n + j] = vq;
    }

  const int n3 = 3 * natom;
  std::vector<double> H(n3 * n3, 0.0);
  oe.one_electron_hessian(P.data(), include_st ? Q.data() : nullptr, charges, sh_atom, q_atom,
                          natom, H.data(), include_st);

  // Check symmetry of H.
  double sym_err = 0.0;
  for (int i = 0; i < n3; ++i)
    for (int j = 0; j < n3; ++j)
      sym_err = std::max(sym_err, std::abs(H[j * n3 + i] - H[i * n3 + j]));
  CHECK(sym_err < 1e-11);

  // Central finite differences of analytic 1e gradient wrt each nuclear coordinate.
  auto eval_grad = [&](int move_atom, int dir, double delta) {
    auto sh_m = to_host_shells(shs);
    for (size_t s = 0; s < sh_m.size(); ++s)
      if (sh_atom[s] == move_atom)
        sh_m[s].center[dir] += delta;
    auto ch_m = charges;
    for (size_t c = 0; c < ch_m.size(); ++c)
      if (q_atom[c] == move_atom)
        ch_m[c][dir + 1] += delta;
    std::vector<Shell> ks;
    for (const auto &x : sh_m)
      ks.push_back({x.l, x.center, x.exponents, x.coefficients});
    const Basis bs(ks, pure);
    Matrix Pm("P", n, n), Qm("Q", n, n);
    auto Ph = Kokkos::create_mirror_view(Pm);
    auto Qh = Kokkos::create_mirror_view(Qm);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        Ph(i, j) = P[j * n + i];
        Qh(i, j) = include_st ? Q[j * n + i] : 0.0;
      }
    Kokkos::deep_copy(Pm, Ph);
    Kokkos::deep_copy(Qm, Qh);
    std::vector<PointCharge> pc;
    for (const auto &c : ch_m)
      pc.push_back({c[0], {c[1], c[2], c[3]}});
    std::vector<double> g(n3, 0.0);
    if (include_st) {
      const auto gd = Kokkos::create_mirror_view_and_copy(
          Kokkos::HostSpace{}, IntegralPlan(bs).one_electron_gradient(Qm, Pm, pc));
      for (size_t s = 0; s < sh_m.size(); ++s)
        for (int d = 0; d < 3; ++d)
          g[3 * sh_atom[s] + d] += gd(s, d);
      for (size_t c = 0; c < ch_m.size(); ++c)
        if (q_atom[c] >= 0)
          for (int d = 0; d < 3; ++d)
            g[3 * q_atom[c] + d] += gd(sh_m.size() + c, d);
    } else {
      // V-only gradient: subtract the zero-charge (T-only) gradient!
      const auto gd_tv = Kokkos::create_mirror_view_and_copy(
          Kokkos::HostSpace{}, IntegralPlan(bs).one_electron_gradient(Qm, Pm, pc));
      const auto gd_t = Kokkos::create_mirror_view_and_copy(
          Kokkos::HostSpace{}, IntegralPlan(bs).one_electron_gradient(Qm, Pm, {}));
      for (size_t s = 0; s < sh_m.size(); ++s)
        for (int d = 0; d < 3; ++d)
          g[3 * sh_atom[s] + d] += gd_tv(s, d) - gd_t(s, d);
      for (size_t c = 0; c < ch_m.size(); ++c)
        if (q_atom[c] >= 0)
          for (int d = 0; d < 3; ++d)
            g[3 * q_atom[c] + d] += gd_tv(sh_m.size() + c, d);
    }
    return g;
  };

  const double h = 1e-4;
  double err = 0.0, big = 0.0;
  for (int a = 0; a < natom; ++a)
    for (int d = 0; d < 3; ++d) {
      const auto gp = eval_grad(a, d, +h);
      const auto gm = eval_grad(a, d, -h);
      const int col = 3 * a + d;
      for (int row = 0; row < n3; ++row) {
        const double fd = (gp[row] - gm[row]) / (2.0 * h);
        err = std::max(err, std::abs(H[col * n3 + row] - fd));
        big = std::max(big, std::abs(fd));
      }
    }
  std::printf("pure=%d include_st=%d 1e hessian: worst err %.2e of %.2e (rel %.2e)\n", pure,
              include_st, err, big, err / big);
  CHECK(err / big < 1e-7);
}

TEST_CASE("batched point-charge potentials, derivatives, and derivative matrices", "[1e_deriv]") {
  const bool pure = GENERATE(true, false);
  const auto shs = ao_shells();
  const int natom = int(atoms.size());
  std::vector<int> sh_atom;
  for (const auto &[a, x] : shs)
    sh_atom.push_back(a);
  host::OneElectron oe(to_host_shells(shs), pure);
  const int n = oe.nbf();

  const std::vector<std::array<double, 3>> pts = {
      {0.8, -0.5, 0.3}, {-0.7, 1.1, -0.4}, {0.2, 0.3, 1.4}, {-1.5, -0.2, 0.0}, {1.2, 1.0, -0.9}};
  const std::vector<int> owner = {0, 1, 2, -1, 0};
  const std::vector<double> wq = {0.4, -0.7, 0.25, 0.9, -0.35};
  const int npts = int(pts.size());

  // 3 symmetric densities
  const int nd = 3;
  std::vector<std::vector<double>> Ds(nd, std::vector<double>(n * n));
  std::vector<const double *> Dptrs(nd);
  for (int id = 0; id < nd; ++id) {
    for (int j = 0; j < n; ++j)
      for (int i = 0; i <= j; ++i)
        Ds[id][j * n + i] = Ds[id][i * n + j] =
            std::sin(0.1 * (id + 1) + 0.23 * i + 0.19 * j);
    Dptrs[id] = Ds[id].data();
  }

  // 1. point_charge_potentials vs individual nuclear({-1, p_k}) calls
  std::vector<double> V(npts * nd, 0.0);
  oe.point_charge_potentials(Dptrs, pts, V.data());
  double epot = 0.0, bpot = 0.0;
  std::vector<double> L(n * n);
  for (int k = 0; k < npts; ++k) {
    oe.nuclear({{-1.0, pts[k][0], pts[k][1], pts[k][2]}}, L.data()); // +1/|r - s_k|
    for (int id = 0; id < nd; ++id) {
      double ref = 0.0;
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
          ref += Ds[id][j * n + i] * L[j * n + i];
      epot = std::max(epot, std::abs(V[id * npts + k] - ref));
      bpot = std::max(bpot, std::abs(ref));
    }
  }
  CHECK(epot / bpot < 1e-12);

  // 1b. point_charge_matrices vs nuclear({-Q(k, v), p_k})
  const int nv = 4;
  std::vector<double> Qm(npts * nv);
  for (int iv = 0; iv < nv; ++iv)
    for (int k = 0; k < npts; ++k)
      Qm[iv * npts + k] = std::cos(0.3 * (iv + 1) + 0.7 * k);
  std::vector<double> Mbatch(size_t(nv) * n * n, 0.0);
  oe.point_charge_matrices(Qm.data(), nv, pts, Mbatch.data());
  double emat = 0.0, bmat = 0.0;
  for (int iv = 0; iv < nv; ++iv) {
    std::vector<std::array<double, 4>> ch_neg;
    for (int k = 0; k < npts; ++k)
      ch_neg.push_back({-Qm[iv * npts + k], pts[k][0], pts[k][1], pts[k][2]});
    oe.nuclear(ch_neg, L.data());
    for (int i = 0; i < n * n; ++i) {
      emat = std::max(emat, std::abs(Mbatch[size_t(iv) * n * n + i] - L[i]));
      bmat = std::max(bmat, std::abs(L[i]));
    }
  }
  CHECK(emat / bmat < 1e-12);

  // 2. point_charge_potential_derivatives vs central FD of point_charge_potentials
  const int n3 = 3 * natom;
  std::vector<double> G(n3 * npts, 0.0);
  oe.point_charge_potential_derivatives(Ds[0].data(), pts, sh_atom, owner, natom, G.data());

  // 3. point_charge_derivative_matrices vs central FD of sum_k wq[k] L^k
  std::vector<std::array<double, 4>> pc_w;
  for (int k = 0; k < npts; ++k)
    pc_w.push_back({wq[k], pts[k][0], pts[k][1], pts[k][2]});
  std::vector<double> DM(size_t(n3) * n * n, 0.0);
  oe.point_charge_derivative_matrices(pc_w, sh_atom, owner, natom, DM.data());

  const double h = 1e-5;
  double eg = 0.0, bg = 0.0, edm = 0.0, bdm = 0.0;
  for (int a = 0; a < natom; ++a)
    for (int d = 0; d < 3; ++d) {
      auto eval_at = [&](double delta) {
        auto sh_m = to_host_shells(shs);
        for (size_t s = 0; s < sh_m.size(); ++s)
          if (sh_atom[s] == a)
            sh_m[s].center[d] += delta;
        auto pts_m = pts;
        for (int k = 0; k < npts; ++k)
          if (owner[k] == a)
            pts_m[k][d] += delta;
        host::OneElectron oev(sh_m, pure);
        std::vector<double> vk(npts);
        oev.point_charge_potentials({Ds[0].data()}, pts_m, vk.data());
        std::vector<std::array<double, 4>> ch_neg;
        for (int k = 0; k < npts; ++k)
          ch_neg.push_back({-wq[k], pts_m[k][0], pts_m[k][1], pts_m[k][2]});
        std::vector<double> mat(n * n);
        oev.nuclear(ch_neg, mat.data());
        return std::make_pair(std::move(vk), std::move(mat));
      };
      const auto [vp, mp] = eval_at(+h);
      const auto [vm, mm] = eval_at(-h);
      const int x = 3 * a + d;
      for (int k = 0; k < npts; ++k) {
        const double fd = (vp[k] - vm[k]) / (2.0 * h);
        eg = std::max(eg, std::abs(G[k * n3 + x] - fd));
        bg = std::max(bg, std::abs(fd));
      }
      for (int i = 0; i < n * n; ++i) {
        const double fd = (mp[i] - mm[i]) / (2.0 * h);
        edm = std::max(edm, std::abs(DM[size_t(x) * n * n + i] - fd));
        bdm = std::max(bdm, std::abs(fd));
      }
    }
  std::printf("pure=%d pc ops: pot=%.2e pot_deriv=%.2e deriv_mats=%.2e\n", pure, epot / bpot,
              eg / bg, edm / bdm);
  CHECK(eg / bg < 1e-7);
  CHECK(edm / bdm < 1e-7);
}

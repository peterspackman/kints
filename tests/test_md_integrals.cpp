// Unit tests for Milestone 2 host McMurchie-Davidson 2c/3c derivatives,
// 2c/3c Hessians, packed/tensor 4c ERIs, half-transform, and mixed-basis JK.
#include "libcint_ref.h"
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstdio>
#include <kint/host.h>
#include <kint/integrals.h>

extern "C" {
int int2c2e_ip1_sph(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int2c2e_ip1_cart(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int2e_sph(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int2e_cart(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int2e_ip1_sph(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
int int2e_ip1_cart(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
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

host::Shell hsh(int l, std::array<double, 3> r, std::vector<double> e, std::vector<double> c) {
  return host::Shell{l, r, std::move(e), std::move(c)};
}

std::vector<std::pair<int, host::Shell>> ao_shells_small() {
  std::vector<std::pair<int, host::Shell>> s;
  for (int a = 0; a < 3; ++a) {
    const auto r = atoms[a].r;
    s.push_back({a, hsh(0, r, {13.7, 2.38}, {0.4, 0.7})});
    s.push_back({a, hsh(1, r, {2.03, 0.57}, {0.5, 0.6})});
  }
  s.push_back({0, hsh(2, atoms[0].r, {0.9}, {1.0})});
  s.push_back({2, hsh(3, atoms[2].r, {0.8}, {1.0})});
  return s;
}

std::vector<std::pair<int, host::Shell>> aux_shells() {
  std::vector<std::pair<int, host::Shell>> s;
  for (int a = 0; a < 3; ++a) {
    const auto r = atoms[a].r;
    s.push_back({a, hsh(0, r, {20.0, 4.0}, {0.3, 0.8})});
    s.push_back({a, hsh(1, r, {2.5}, {1.0})});
    s.push_back({a, hsh(2, r, {1.5, 0.5}, {0.5, 0.6})});
  }
  s.push_back({0, hsh(3, atoms[0].r, {1.1}, {1.0})});
  s.push_back({1, hsh(4, atoms[1].r, {0.9}, {1.0})});
  s.push_back({2, hsh(5, atoms[2].r, {0.75}, {1.0})});
  s.push_back({0, hsh(6, atoms[0].r, {0.65}, {1.0})});
  return s;
}

std::pair<std::vector<host::Shell>, std::vector<int>>
split_shells(const std::vector<std::pair<int, host::Shell>> &v) {
  std::vector<host::Shell> shs;
  std::vector<int> at;
  for (const auto &[a, s] : v) {
    shs.push_back(s);
    at.push_back(a);
  }
  return {std::move(shs), std::move(at)};
}

int nfun(int l, bool pure) { return pure ? 2 * l + 1 : (l + 1) * (l + 2) / 2; }

} // namespace

TEST_CASE("2c Coulomb nabla matches libcint and 2c Hessian matches FD", "[md]") {
  const bool pure = GENERATE(true, false);
  const auto [aux, aux_atom] = split_shells(aux_shells());
  const int natom = int(atoms.size()), n3 = 3 * natom;

  // Build libcint system for aux
  CintSystem cs;
  cs.env.assign(PTR_ENV_START, 0.0);
  for (auto &a : atoms)
    cs.add_centre(a.r, a.Z);
  for (size_t i = 0; i < aux.size(); ++i) {
    cs.aux_shells.push_back(cs.nbas);
    cs.add_shell({aux[i].l, aux[i].center, aux[i].exponents, aux[i].coefficients}, aux_atom[i],
                 !pure);
  }
  int naux = 0;
  for (const auto &s : aux)
    naux += nfun(s.l, pure);

  // 1. coulomb_2c_nabla vs libcint int2c2e_ip1
  std::vector<double> Vg(3 * size_t(naux) * naux);
  host::OneElectron::coulomb_2c_nabla(aux, pure, Vg.data(), 0.0);
  auto fn = pure ? int2c2e_ip1_sph : int2c2e_ip1_cart;
  double err = 0.0, big = 0.0;
  int fi = 0;
  for (int si : cs.aux_shells) {
    const int ni = nfun(cs.bas[si * BAS_SLOTS + ANG_OF], pure);
    int fj = 0;
    for (int sj : cs.aux_shells) {
      const int nj = nfun(cs.bas[sj * BAS_SLOTS + ANG_OF], pure);
      std::vector<double> buf(3 * size_t(ni) * nj, 0.0);
      int shls[2] = {si, sj};
      fn(buf.data(), nullptr, shls, cs.atm.data(), cs.natm, cs.bas.data(), cs.nbas, cs.env.data(),
         nullptr, nullptr);
      for (int d = 0; d < 3; ++d)
        for (int j = 0; j < nj; ++j)
          for (int i = 0; i < ni; ++i) {
            const double ref = buf[size_t(d) * ni * nj + j * ni + i];
            const double val = Vg[size_t(d) * naux * naux + size_t(fj + j) * naux + (fi + i)];
            err = std::max(err, std::abs(val - ref));
            big = std::max(big, std::abs(ref));
          }
      fj += nj;
    }
    fi += ni;
  }
  std::printf("pure=%d 2c nabla rel err %.2e\n", pure, err / big);
  CHECK(err / big < 1e-12);

  // 2. coulomb_2c_hessian vs FD of coulomb_2c_gradient (omega = 0.0 and 0.3)
  for (double omega : {0.0, 0.3}) {
    std::vector<double> M(size_t(naux) * naux);
    for (int j = 0; j < naux; ++j)
      for (int i = 0; i <= j; ++i)
        M[j * naux + i] = M[i * naux + j] = std::sin(0.2 + 0.17 * i + 0.23 * j);
    std::vector<double> H(n3 * n3, 0.0);
    host::OneElectron::coulomb_2c_hessian(aux, pure, M.data(), aux_atom, natom, H.data(), omega);

    auto eval_g = [&](int a_move, int d_move, double delta) {
      auto x = aux;
      for (size_t s = 0; s < x.size(); ++s)
        if (aux_atom[s] == a_move)
          x[s].center[d_move] += delta;
      std::vector<double> vg(3 * size_t(naux) * naux);
      host::OneElectron::coulomb_2c_nabla(x, pure, vg.data(), omega);
      // g_atom(A, d) = -2 sum_{P on A, Q} M_{PQ} (nabla_d P | Q)
      std::vector<double> g(n3, 0.0);
      int f0 = 0;
      for (size_t s = 0; s < x.size(); ++s) {
        const int nf = nfun(x[s].l, pure), A = aux_atom[s];
        for (int d = 0; d < 3; ++d) {
          double acc = 0.0;
          for (int q = 0; q < naux; ++q)
            for (int p = f0; p < f0 + nf; ++p)
              acc += M[q * naux + p] * vg[size_t(d) * naux * naux + q * naux + p];
          g[3 * A + d] -= 2.0 * acc;
        }
        f0 += nf;
      }
      return g;
    };
    const double h = 1e-4;
    double eh = 0.0, bh = 0.0;
    for (int a = 0; a < natom; ++a)
      for (int d = 0; d < 3; ++d) {
        auto gp = eval_g(a, d, +h), gm = eval_g(a, d, -h);
        const int col = 3 * a + d;
        for (int r = 0; r < n3; ++r) {
          const double fd = (gp[r] - gm[r]) / (2.0 * h);
          eh = std::max(eh, std::abs(H[col * n3 + r] - fd));
          bh = std::max(bh, std::abs(fd));
        }
      }
    std::printf("pure=%d omega=%.1f 2c hess rel err %.2e\n", pure, omega, eh / bh);
    CHECK(eh / bh < 1e-7);
  }
}

TEST_CASE("3c RI-J/RI-K derivatives and 3c Hessian match FD", "[md]") {
  const bool pure = GENERATE(true, false);
  const auto [ao, ao_atom] = split_shells(ao_shells_small());
  const auto [aux, aux_atom] = split_shells(aux_shells());
  const int natom = int(atoms.size()), n3 = 3 * natom;

  host::TwoElectron te(ao, pure);
  te.set_aux(aux, pure);
  const int n = te.nbf(), naux = te.naux();

  std::vector<double> D(n * n), dvec(naux);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i <= j; ++i)
      D[j * n + i] = D[i * n + j] = std::cos(0.3 + 0.19 * i + 0.27 * j);
  for (int p = 0; p < naux; ++p)
    dvec[p] = std::sin(0.5 + 0.31 * p);

  const int nocc = 3;
  std::vector<double> C(n * nocc);
  for (int o = 0; o < nocc; ++o)
    for (int i = 0; i < n; ++i)
      C[o * n + i] = std::sin(0.1 * (o + 1) + 0.23 * i);

  // 1. RI-J G_out, F_out
  std::vector<double> G_out(naux * n3), F_out(size_t(n) * n * n3);
  te.coulomb_3c_rij_deriv(D.data(), dvec.data(), ao_atom, aux_atom, natom, G_out.data(),
                          F_out.data(), 0.0);

  // 2. RI-K half-deriv for atom 1
  const int testA = 1;
  std::vector<double> B_out(size_t(n) * nocc * naux * 3);
  te.coulomb_3c_rik_half_deriv(C.data(), nocc, testA, ao_atom, aux_atom, B_out.data(), 0.0);

  const double h = 1e-5;
  double eg = 0.0, bg = 0.0, ef = 0.0, bf = 0.0, eb = 0.0, bb = 0.0;
  for (int a = 0; a < natom; ++a)
    for (int d = 0; d < 3; ++d) {
      auto eval_3c = [&](double delta) {
        auto ao_m = ao;
        auto aux_m = aux;
        for (size_t s = 0; s < ao_m.size(); ++s)
          if (ao_atom[s] == a)
            ao_m[s].center[d] += delta;
        for (size_t s = 0; s < aux_m.size(); ++s)
          if (aux_atom[s] == a)
            aux_m[s].center[d] += delta;
        host::TwoElectron tev(ao_m, pure);
        tev.set_aux(aux_m, pure);
        std::vector<double> I3(size_t(n) * n * naux);
        tev.coulomb_3c(0, int(aux_m.size()), I3.data(), 0.0);
        return I3;
      };
      const auto Ip = eval_3c(+h), Im = eval_3c(-h);
      const int X = 3 * a + d;
      for (int p = 0; p < naux; ++p) {
        double fd_g = 0.0;
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < n; ++i) {
            const size_t idx = size_t(p) * n * n + j * n + i;
            fd_g += D[j * n + i] * (Ip[idx] - Im[idx]) / (2.0 * h);
          }
        eg = std::max(eg, std::abs(G_out[size_t(X) * naux + p] - fd_g));
        bg = std::max(bg, std::abs(fd_g));
      }
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
          double fd_f = 0.0;
          for (int p = 0; p < naux; ++p) {
            const size_t idx = size_t(p) * n * n + j * n + i;
            fd_f += 2.0 * dvec[p] * (Ip[idx] - Im[idx]) / (2.0 * h);
          }
          ef = std::max(ef, std::abs(F_out[size_t(X) * n * n + j * n + i] - fd_f));
          bf = std::max(bf, std::abs(fd_f));
        }
      if (a == testA) {
        const size_t slice = size_t(n) * nocc * naux;
        for (int p = 0; p < naux; ++p)
          for (int o = 0; o < nocc; ++o)
            for (int mu = 0; mu < n; ++mu) {
              double fd_b = 0.0;
              for (int nu = 0; nu < n; ++nu) {
                const size_t idx = size_t(p) * n * n + nu * n + mu;
                fd_b += ((Ip[idx] - Im[idx]) / (2.0 * h)) * C[o * n + nu];
              }
              const double got = B_out[size_t(d) * slice + size_t(p * nocc + o) * n + mu];
              eb = std::max(eb, std::abs(got - fd_b));
              bb = std::max(bb, std::abs(fd_b));
            }
      }
    }
  std::printf("pure=%d 3c deriv rel err: G=%.2e F=%.2e B_rik=%.2e\n", pure, eg / bg, ef / bf,
              eb / bb);
  CHECK(eg / bg < 1e-7);
  CHECK(ef / bf < 1e-7);
  CHECK(eb / bb < 1e-7);

  // 3. 3c Hessian (separable & general G = D * d) vs FD of coulomb_3c_gradient
  std::vector<double> G3(size_t(n) * n * naux);
  for (int p = 0; p < naux; ++p)
    for (int i = 0; i < n * n; ++i)
      G3[size_t(p) * n * n + i] = D[i] * dvec[p];
  std::vector<double> Hsep(n3 * n3), Hgen(n3 * n3);
  te.coulomb_3c_hessian_separable(D.data(), dvec.data(), ao_atom, aux_atom, natom, Hsep.data(),
                                  0.0);
  te.coulomb_3c_hessian(G3.data(), ao_atom, aux_atom, natom, Hgen.data(), 0.0);
  double ediff = 0.0;
  for (int i = 0; i < n3 * n3; ++i)
    ediff = std::max(ediff, std::abs(Hsep[i] - Hgen[i]));
  CHECK(ediff < 1e-11);

  auto eval_g3 = [&](int a_move, int d_move, double delta) {
    auto ao_m = ao;
    auto aux_m = aux;
    for (size_t s = 0; s < ao_m.size(); ++s)
      if (ao_atom[s] == a_move)
        ao_m[s].center[d_move] += delta;
    for (size_t s = 0; s < aux_m.size(); ++s)
      if (aux_atom[s] == a_move)
        aux_m[s].center[d_move] += delta;
    host::TwoElectron tev(ao_m, pure);
    tev.set_aux(aux_m, pure);
    const int ns = int(ao_m.size() + aux_m.size());
    std::vector<double> gs(ns * 3);
    tev.coulomb_3c_gradient(G3.data(), 0, int(aux_m.size()), gs.data());
    std::vector<double> ga(n3, 0.0);
    for (size_t s = 0; s < ao_m.size(); ++s)
      for (int d = 0; d < 3; ++d)
        ga[3 * ao_atom[s] + d] += gs[d * ns + s];
    for (size_t s = 0; s < aux_m.size(); ++s)
      for (int d = 0; d < 3; ++d)
        ga[3 * aux_atom[s] + d] += gs[d * ns + ao_m.size() + s];
    return ga;
  };
  const double hh = 1e-4;
  double eh = 0.0, bh = 0.0;
  for (int a = 0; a < natom; ++a)
    for (int d = 0; d < 3; ++d) {
      auto gp = eval_g3(a, d, +hh), gm = eval_g3(a, d, -hh);
      const int col = 3 * a + d;
      for (int r = 0; r < n3; ++r) {
        const double fd = (gp[r] - gm[r]) / (2.0 * hh);
        eh = std::max(eh, std::abs(Hsep[col * n3 + r] - fd));
        bh = std::max(bh, std::abs(fd));
      }
    }
  std::printf("pure=%d 3c hess rel err %.2e\n", pure, eh / bh);
  CHECK(eh / bh < 1e-7);
}

TEST_CASE("4c packed, tensor, half-transform, Schwarz, and mixed-basis JK match libcint", "[md]") {
  const bool pure = GENERATE(true, false);
  const auto [ao, ao_atom] = split_shells(ao_shells_small());
  host::TwoElectron te(ao, pure);
  const int n = te.nbf(), nsh = int(ao.size());
  const size_t npair = size_t(n) * (n + 1) / 2;

  // Reference 4c tensor via libcint
  CintSystem cs;
  cs.env.assign(PTR_ENV_START, 0.0);
  for (auto &a : atoms)
    cs.add_centre(a.r, a.Z);
  for (size_t i = 0; i < ao.size(); ++i) {
    cs.ao_shells.push_back(cs.nbas);
    cs.add_shell({ao[i].l, ao[i].center, ao[i].exponents, ao[i].coefficients}, ao_atom[i], !pure);
  }
  auto fn = pure ? int2e_sph : int2e_cart;
  std::vector<double> Tref(size_t(n) * n * n * n, 0.0);
  std::vector<int> foff;
  {
    int f = 0;
    for (const auto &s : ao) {
      foff.push_back(f);
      f += nfun(s.l, pure);
    }
  }
  for (int p = 0; p < nsh; ++p)
    for (int q = 0; q < nsh; ++q)
      for (int r = 0; r < nsh; ++r)
        for (int s = 0; s < nsh; ++s) {
          const int np = nfun(ao[p].l, pure), nq = nfun(ao[q].l, pure);
          const int nr = nfun(ao[r].l, pure), ns = nfun(ao[s].l, pure);
          std::vector<double> buf(size_t(np) * nq * nr * ns, 0.0);
          int shls[4] = {p, q, r, s};
          fn(buf.data(), nullptr, shls, cs.atm.data(), cs.natm, cs.bas.data(), cs.nbas,
             cs.env.data(), nullptr, nullptr);
          size_t idx = 0;
          for (int i3 = 0; i3 < ns; ++i3)
            for (int i2 = 0; i2 < nr; ++i2)
              for (int i1 = 0; i1 < nq; ++i1)
                for (int i0 = 0; i0 < np; ++i0, ++idx) {
                  const size_t a = foff[p] + i0, b = foff[q] + i1;
                  const size_t c = foff[r] + i2, d = foff[s] + i3;
                  Tref[((d * n + c) * n + b) * n + a] = buf[idx];
                }
        }

  // 1. four_center_tensor
  std::vector<double> Tgot(Tref.size());
  te.four_center_tensor(Tgot.data(), 1e-14, 0.0);
  double et = 0.0, bt = 0.0;
  for (size_t i = 0; i < Tref.size(); ++i) {
    et = std::max(et, std::abs(Tgot[i] - Tref[i]));
    bt = std::max(bt, std::abs(Tref[i]));
  }
  CHECK(et / bt < 1e-12);

  // 2. four_center_packed
  std::vector<double> Apack(npair * npair);
  te.four_center_packed(Apack.data(), 1e-14, 0.0);
  auto pack = [](size_t a, size_t b) {
    return (a <= b) ? (b * (b + 1) / 2 + a) : (a * (a + 1) / 2 + b);
  };
  double ep = 0.0;
  for (int d = 0; d < n; ++d)
    for (int c = 0; c <= d; ++c)
      for (int b = 0; b < n; ++b)
        for (int a = 0; a <= b; ++a)
          ep = std::max(ep, std::abs(Apack[pack(c, d) * npair + pack(a, b)] -
                                     Tref[((size_t(d) * n + c) * n + b) * n + a]));
  CHECK(ep / bt < 1e-12);

  // 3. ao_direct_half_transform
  const int nblk = 2;
  std::vector<double> C(n * nblk);
  for (int i = 0; i < n * nblk; ++i)
    C[i] = std::cos(0.4 + 0.13 * i);
  std::vector<double> Hgot(size_t(nblk) * n * n * n);
  te.ao_direct_half_transform(C.data(), nblk, Hgot.data(), 1e-14, 0.0);
  double eh = 0.0, bh = 0.0;
  for (int sig = 0; sig < n; ++sig)
    for (int rho = 0; rho < n; ++rho)
      for (int nu = 0; nu < n; ++nu)
        for (int i = 0; i < nblk; ++i) {
          double ref = 0.0;
          for (int mu = 0; mu < n; ++mu)
            ref += C[i * n + mu] * Tref[((size_t(sig) * n + rho) * n + nu) * n + mu];
          const double got = Hgot[((size_t(sig) * n + rho) * n + nu) * nblk + i];
          eh = std::max(eh, std::abs(got - ref));
          bh = std::max(bh, std::abs(ref));
        }
  CHECK(eh / bh < 1e-12);

  // 4. schwarz
  std::vector<double> Sgot(nsh * nsh);
  te.schwarz(Sgot.data(), 0.0);
  double es = 0.0, bs = 0.0;
  for (int p = 0; p < nsh; ++p)
    for (int q = 0; q < nsh; ++q) {
      double ref = 0.0;
      for (int i = foff[p]; i < foff[p] + nfun(ao[p].l, pure); ++i)
        for (int j = foff[q]; j < foff[q] + nfun(ao[q].l, pure); ++j)
          ref = std::max(ref, std::abs(Tref[((size_t(j) * n + i) * n + j) * n + i]));
      ref = std::sqrt(ref);
      es = std::max(es, std::abs(Sgot[q * nsh + p] - ref));
      bs = std::max(bs, ref);
    }
  CHECK(es / bs < 1e-12);

  // 5. mixed_basis_jk (with D_bs == ao, compare against 2*J - K from Tref)
  std::vector<double> D(n * n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i <= j; ++i)
      D[j * n + i] = D[i * n + j] = std::sin(0.7 + 0.11 * i + 0.17 * j);
  std::vector<double> Ggot(n * n), Kgot(n * n);
  te.mixed_basis_jk(ao, pure, D.data(), true, Ggot.data(), 1e-14, 0.0);
  te.mixed_basis_jk(ao, pure, D.data(), false, Kgot.data(), 1e-14, 0.0);
  double eg = 0.0, ek = 0.0, bg = 0.0;
  for (int p = 0; p < n; ++p)
    for (int q = 0; q < n; ++q) {
      double jv = 0.0, kv = 0.0;
      for (int r = 0; r < n; ++r)
        for (int s = 0; s < n; ++s) {
          const double d = D[s * n + r];
          jv += Tref[((size_t(s) * n + r) * n + q) * n + p] * d;
          kv += Tref[((size_t(s) * n + q) * n + r) * n + p] * d;
        }
      const double gref = 2.0 * jv - kv;
      const double kref = -kv;
      eg = std::max(eg, std::abs(Ggot[q * n + p] - gref));
      ek = std::max(ek, std::abs(Kgot[q * n + p] - kref));
      bg = std::max(bg, std::abs(gref));
    }
  std::printf("pure=%d 4c rel errs: T=%.2e pack=%.2e half=%.2e Q=%.2e mixG=%.2e mixK=%.2e\n", pure,
              et / bt, ep / bt, eh / bh, es / bs, eg / bg, ek / bg);
  CHECK(eg / bg < 1e-12);
  CHECK(ek / bg < 1e-12);
}

TEST_CASE("4c general_k, jk_grad_matrices, jk_derivative_fock, and jk_hessian", "[md]") {
  const bool pure = GENERATE(true, false);
  const auto [ao, ao_atom] = split_shells(ao_shells_small());
  const int natom = int(atoms.size()), n3 = 3 * natom;
  host::TwoElectron te(ao, pure);
  const int n = te.nbf(), nsh = int(ao.size());
  const size_t nn = size_t(n) * n;

  // Non-symmetric D for general_k & K_grad, symmetric Dj/Pa/Pb for J/Fock/Hess
  std::vector<double> Dns(nn), Dj(nn), Pa(nn), Pb(nn), Pt(nn);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      Dns[j * n + i] = std::sin(0.2 + 0.17 * i + 0.31 * j);
      if (i <= j) {
        Dj[j * n + i] = Dj[i * n + j] = std::cos(0.4 + 0.13 * i + 0.21 * j);
        Pa[j * n + i] = Pa[i * n + j] = std::sin(0.5 + 0.19 * i + 0.11 * j);
        Pb[j * n + i] = Pb[i * n + j] = std::cos(0.7 + 0.23 * i + 0.09 * j);
      }
    }
  for (size_t i = 0; i < nn; ++i)
    Pt[i] = Pa[i] + Pb[i];

  // Build libcint reference system
  CintSystem cs;
  cs.env.assign(PTR_ENV_START, 0.0);
  for (auto &a : atoms)
    cs.add_centre(a.r, a.Z);
  for (size_t i = 0; i < ao.size(); ++i) {
    cs.ao_shells.push_back(cs.nbas);
    cs.add_shell({ao[i].l, ao[i].center, ao[i].exponents, ao[i].coefficients}, ao_atom[i], !pure);
  }
  std::vector<int> foff;
  {
    int f = 0;
    for (const auto &s : ao) {
      foff.push_back(f);
      f += nfun(s.l, pure);
    }
  }

  // 1. general_k vs libcint int2e
  std::vector<double> Tref(size_t(n) * n * n * n, 0.0);
  auto fn2e = pure ? int2e_sph : int2e_cart;
  for (int p = 0; p < nsh; ++p)
    for (int q = 0; q < nsh; ++q)
      for (int r = 0; r < nsh; ++r)
        for (int s = 0; s < nsh; ++s) {
          const int np = nfun(ao[p].l, pure), nq = nfun(ao[q].l, pure);
          const int nr = nfun(ao[r].l, pure), ns = nfun(ao[s].l, pure);
          std::vector<double> buf(size_t(np) * nq * nr * ns, 0.0);
          int shls[4] = {p, q, r, s};
          fn2e(buf.data(), nullptr, shls, cs.atm.data(), cs.natm, cs.bas.data(), cs.nbas,
               cs.env.data(), nullptr, nullptr);
          size_t idx = 0;
          for (int i3 = 0; i3 < ns; ++i3)
            for (int i2 = 0; i2 < nr; ++i2)
              for (int i1 = 0; i1 < nq; ++i1)
                for (int i0 = 0; i0 < np; ++i0, ++idx)
                  Tref[(((size_t(foff[s] + i3) * n + (foff[r] + i2)) * n + (foff[q] + i1)) * n) +
                       (foff[p] + i0)] = buf[idx];
        }
  std::vector<double> Kgot(nn);
  te.general_k(Dns.data(), Kgot.data(), 1e-14, 0.0);
  double egk = 0.0, bgk = 0.0;
  for (int q = 0; q < n; ++q)
    for (int p = 0; p < n; ++p) {
      double ref = 0.0;
      for (int s = 0; s < n; ++s)
        for (int r = 0; r < n; ++r)
          ref += Tref[(((size_t(s) * n + q) * n + r) * n) + p] * Dns[s * n + r];
      egk = std::max(egk, std::abs(Kgot[q * n + p] - ref));
      bgk = std::max(bgk, std::abs(ref));
    }
  CHECK(egk / bgk < 1e-12);

  // 2. jk_grad_matrices vs libcint int2e_ip1 (-nabla = d/dR)
  auto fnip1 = pure ? int2e_ip1_sph : int2e_ip1_cart;
  std::vector<double> Jg_ref(3 * nn, 0.0), Kg_ref(3 * nn, 0.0);
  for (int p = 0; p < nsh; ++p)
    for (int q = 0; q < nsh; ++q)
      for (int r = 0; r < nsh; ++r)
        for (int s = 0; s < nsh; ++s) {
          const int np = nfun(ao[p].l, pure), nq = nfun(ao[q].l, pure);
          const int nr = nfun(ao[r].l, pure), ns = nfun(ao[s].l, pure);
          const size_t ne = size_t(np) * nq * nr * ns;
          std::vector<double> buf(3 * ne, 0.0);
          int shls[4] = {p, q, r, s};
          fnip1(buf.data(), nullptr, shls, cs.atm.data(), cs.natm, cs.bas.data(), cs.nbas,
                cs.env.data(), nullptr, nullptr);
          for (int x = 0; x < 3; ++x) {
            size_t idx = 0;
            for (int i3 = 0; i3 < ns; ++i3) {
              const size_t d = foff[s] + i3;
              for (int i2 = 0; i2 < nr; ++i2) {
                const size_t c = foff[r] + i2;
                for (int i1 = 0; i1 < nq; ++i1) {
                  const size_t b = foff[q] + i1;
                  for (int i0 = 0; i0 < np; ++i0, ++idx) {
                    const size_t a = foff[p] + i0;
                    const double v = -buf[x * ne + idx]; // d/dR_a = -nabla_a
                    Jg_ref[x * nn + b * n + a] += v * Dj[d * n + c];
                    Kg_ref[x * nn + c * n + a] += v * Dns[d * n + b];
                  }
                }
              }
            }
          }
        }
  std::vector<double> Jg_got(3 * nn), Kg_got(3 * nn);
  te.jk_grad_matrices(Dj.data(), {Dns.data()}, Jg_got.data(), {Kg_got.data()}, 1e-14, 0.0);
  double ejg = 0.0, bjg = 0.0, ekg = 0.0, bkg = 0.0;
  for (size_t i = 0; i < 3 * nn; ++i) {
    ejg = std::max(ejg, std::abs(Jg_got[i] - Jg_ref[i]));
    bjg = std::max(bjg, std::abs(Jg_ref[i]));
    ekg = std::max(ekg, std::abs(Kg_got[i] - Kg_ref[i]));
    bkg = std::max(bkg, std::abs(Kg_ref[i]));
  }
  CHECK(ejg / bjg < 1e-12);
  CHECK(ekg / bkg < 1e-12);

  // 3. jk_derivative_fock & jk_hessian (R & U, omega = 0.0 & 0.3) vs central FD
  const double jf = 1.0, kf = 0.75;
  for (double omega : {0.0, 0.3}) {
    // Restricted: Pt = 2 Pa
    std::vector<double> Pt_r(nn);
    for (size_t i = 0; i < nn; ++i)
      Pt_r[i] = 2.0 * Pa[i];

    std::vector<double> Fr(nn * n3), Fa_u(nn * n3), Fb_u(nn * n3);
    te.jk_derivative_fock(Pt_r.data(), Pa.data(), nullptr, jf, kf, ao_atom, natom, Fr.data(),
                          nullptr, 1e-14, omega);
    te.jk_derivative_fock(Pt.data(), Pa.data(), Pb.data(), jf, kf, ao_atom, natom, Fa_u.data(),
                          Fb_u.data(), 1e-14, omega);

    std::vector<double> Hr(n3 * n3), Hu(n3 * n3);
    te.jk_hessian(Pt_r.data(), Pa.data(), nullptr, jf, kf, ao_atom, natom, Hr.data(), 1e-14, omega);
    te.jk_hessian(Pt.data(), Pa.data(), Pb.data(), jf, kf, ao_atom, natom, Hu.data(), 1e-14, omega);

    const double hf = 1e-5, hh = 1e-4;
    double efr = 0.0, bfr = 0.0, efu = 0.0, bfu = 0.0;
    double ehr = 0.0, bhr = 0.0, ehu = 0.0, bhu = 0.0;
    for (int a = 0; a < natom; ++a)
      for (int d = 0; d < 3; ++d) {
        const int col = 3 * a + d;
        auto shifted = [&](double delta) {
          auto m = ao;
          for (size_t s = 0; s < m.size(); ++s)
            if (ao_atom[s] == a)
              m[s].center[d] += delta;
          return m;
        };
        // FD for Fock derivatives: F_r = jf J[Pt_r] - kf K[Pa], F_ua = jf J[Pt] - kf K[Pa]
        auto eval_f = [&](double delta, std::vector<double> &fr, std::vector<double> &fua,
                          std::vector<double> &fub) {
          host::TwoElectron tev(shifted(delta), pure);
          std::vector<double> J0(nn), J1(nn), K0(nn), K1(nn);
          tev.jk({Pt_r.data(), Pt.data()}, {J0.data(), J1.data()}, {}, 1e-14, omega);
          tev.jk({Pa.data(), Pb.data()}, {}, {K0.data(), K1.data()}, 1e-14, omega);
          fr.resize(nn);
          fua.resize(nn);
          fub.resize(nn);
          for (size_t i = 0; i < nn; ++i) {
            fr[i] = jf * J0[i] - kf * K0[i];
            fua[i] = jf * J1[i] - kf * K0[i];
            fub[i] = jf * J1[i] - kf * K1[i];
          }
        };
        std::vector<double> frp, frm, fuap, fuam, fubp, fubm;
        eval_f(+hf, frp, fuap, fubp);
        eval_f(-hf, frm, fuam, fubm);
        for (size_t i = 0; i < nn; ++i) {
          const double r_fd = (frp[i] - frm[i]) / (2.0 * hf);
          const double ua_fd = (fuap[i] - fuam[i]) / (2.0 * hf);
          const double ub_fd = (fubp[i] - fubm[i]) / (2.0 * hf);
          efr = std::max(efr, std::abs(Fr[size_t(col) * nn + i] - r_fd));
          bfr = std::max(bfr, std::abs(r_fd));
          efu = std::max(efu, std::abs(Fa_u[size_t(col) * nn + i] - ua_fd));
          efu = std::max(efu, std::abs(Fb_u[size_t(col) * nn + i] - ub_fd));
          bfu = std::max(bfu, std::max(std::abs(ua_fd), std::abs(ub_fd)));
        }

        // FD for Hessian from jk_gradient
        auto eval_g = [&](double delta, std::vector<double> &gr, std::vector<double> &gu) {
          host::TwoElectron tev(shifted(delta), pure);
          std::vector<double> gsr(nsh * 3), gsu(nsh * 3);
          tev.jk_gradient(Pt_r.data(), {Pa.data(), Pa.data()}, jf, kf, gsr.data(), 1e-14, omega);
          tev.jk_gradient(Pt.data(), {Pa.data(), Pb.data()}, jf, kf, gsu.data(), 1e-14, omega);
          gr.assign(n3, 0.0);
          gu.assign(n3, 0.0);
          for (int s = 0; s < nsh; ++s)
            for (int x = 0; x < 3; ++x) {
              gr[3 * ao_atom[s] + x] += gsr[x * nsh + s];
              gu[3 * ao_atom[s] + x] += gsu[x * nsh + s];
            }
        };
        std::vector<double> grp, grm, gup, gum;
        eval_g(+hh, grp, gup);
        eval_g(-hh, grm, gum);
        for (int r = 0; r < n3; ++r) {
          const double hr_fd = (grp[r] - grm[r]) / (2.0 * hh);
          const double hu_fd = (gup[r] - gum[r]) / (2.0 * hh);
          ehr = std::max(ehr, std::abs(Hr[col * n3 + r] - hr_fd));
          bhr = std::max(bhr, std::abs(hr_fd));
          ehu = std::max(ehu, std::abs(Hu[col * n3 + r] - hu_fd));
          bhu = std::max(bhu, std::abs(hu_fd));
        }
      }
    std::printf(
        "pure=%d omega=%.1f 4c deriv/hess rel errs: genK=%.2e Jg=%.2e Kg=%.2e Fr=%.2e Fu=%.2e "
        "Hr=%.2e Hu=%.2e\n",
        pure, omega, egk / bgk, ejg / bjg, ekg / bkg, efr / bfr, efu / bfu, ehr / bhr, ehu / bhu);
    CHECK(efr / bfr < 1e-7);
    CHECK(efu / bfu < 1e-7);
    CHECK(ehr / bhr < 1e-7);
    CHECK(ehu / bhu < 1e-7);
  }
}

TEST_CASE("kint::host::parallel_for nesting, thread_id, and exceptions", "[md]") {
  host::initialize();
  REQUIRE(host::is_initialized());
  const int nc = host::concurrency();
  REQUIRE(nc >= 1);
  REQUIRE_FALSE(host::in_parallel());

  // Basic parallel sum + nested parallel_for running inline + in_parallel/thread_id checks
  std::vector<size_t> out(64, 0);
  host::parallel_for(size_t(64), [&](size_t i) {
    REQUIRE(host::in_parallel());
    const int tid = host::thread_id();
    REQUIRE(tid >= 0);
    REQUIRE(tid < nc);
    size_t acc = 0;
    host::parallel_for(size_t(10), [&](size_t j) {
      REQUIRE(host::in_parallel());
      acc += i * 10 + j;
    });
    out[i] = acc;
  });
  REQUIRE_FALSE(host::in_parallel());
  for (size_t i = 0; i < 64; ++i) {
    size_t expected = 0;
    for (size_t j = 0; j < 10; ++j)
      expected += i * 10 + j;
    CHECK(out[i] == expected);
  }

  // Exception propagation out of parallel_for
  bool caught = false;
  try {
    host::parallel_for(size_t(32), [&](size_t i) {
      if (i == 7)
        throw std::runtime_error("boom");
    });
  } catch (const std::runtime_error &e) {
    caught = (std::string(e.what()) == "boom");
  }
  CHECK(caught);
  REQUIRE_FALSE(host::in_parallel());

  // initialize() inside parallel_for throws
  bool init_threw = false;
  try {
    host::parallel_for(size_t(4), [&](size_t) { host::initialize(1); });
  } catch (const std::runtime_error &) {
    init_threw = true;
  }
  CHECK(init_threw);
}

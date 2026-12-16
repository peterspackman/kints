// kint_ints_bench <molecule> <basis> [aux] [--reps N]
// kint against libcint (each with its optimiser, OpenMP over shell pairs, the
// same threads) for full matrices in host memory: S, T, V, the order-2
// multipoles, (P|Q) and (ab|P). Both compute every shell pair.
#include "../tests/libcint_ref.h"
#include "basis_io.h"
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <functional>
#include <kint/eri.h>
#include <kint/integrals.h>
#include <omp.h>

extern "C" {
#define KINT_CINT(name)                                                                            \
  int name##_sph(double *, int *, int *, int *, int, int *, int, double *, void *, double *);      \
  int name##_cart(double *, int *, int *, int *, int, int *, int, double *, void *, double *);     \
  void name##_optimizer(CINTOpt **, int *, int, int *, int, double *);
KINT_CINT(int1e_ovlp)
KINT_CINT(int1e_kin)
KINT_CINT(int1e_nuc)
KINT_CINT(int1e_rr)
KINT_CINT(int2c2e)
KINT_CINT(int3c2e)
KINT_CINT(int2e)
KINT_CINT(int3c2e_ip1)
KINT_CINT(int2c2e_ip1)
KINT_CINT(int2e_ip1)
}

using namespace kint;
using Clock = std::chrono::steady_clock;
using Intor = int (*)(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
using Optim = void (*)(CINTOpt **, int *, int, int *, int, double *);

namespace {

double best_of(int reps, const std::function<void()> &f) {
  double best = 1e300;
  for (int r = 0; r < reps; ++r) {
    auto t0 = Clock::now();
    f();
    best = std::min(best, std::chrono::duration<double>(Clock::now() - t0).count());
  }
  return best;
}

struct Cint {
  test::CintSystem cs;
  std::vector<int> first, nf; // per libcint shell
  bool pure;
  int nfun(int s) const {
    const int l = cs.bas[s * BAS_SLOTS + ANG_OF];
    return pure ? 2 * l + 1 : (l + 1) * (l + 2) / 2;
  }
};

Cint make_cint(const std::vector<Atom> &atoms, const Basis &ao, const Basis *aux) {
  Cint c;
  c.pure = ao.pure();
  c.cs.env.assign(PTR_ENV_START, 0.0);
  for (auto &a : atoms)
    c.cs.add_centre(a.r, a.Z);
  auto atom_of = [&](const Shell &s) {
    for (size_t i = 0; i < atoms.size(); ++i)
      if (atoms[i].r == s.center)
        return int(i);
    throw std::runtime_error("shell off an atom");
  };
  for (const Basis *b : {&ao, aux}) {
    if (!b)
      continue;
    auto &list = b == &ao ? c.cs.ao_shells : c.cs.aux_shells;
    for (auto &s : b->shells()) {
      list.push_back(c.cs.nbas);
      c.cs.add_shell(s, atom_of(s), !c.pure);
    }
  }
  return c;
}

// J and K of a symmetric D from int2e over unique shell quartets with
// Q_ij Q_kl max|D| >= thr (Q from the diagonal quartets, computed once)
struct CintJK {
  std::vector<std::array<int, 2>> pairs;
  std::vector<double> Q;
  CINTOpt *opt = nullptr;
};

CintJK cint_jk_setup(Cint &c, Intor f, Optim o) {
  CintJK s;
  auto &cs = c.cs;
  o(&s.opt, cs.atm.data(), cs.natm, cs.bas.data(), cs.nbas, cs.env.data());
  const auto &sh = cs.ao_shells;
  for (size_t i = 0; i < sh.size(); ++i)
    for (size_t j = 0; j <= i; ++j)
      s.pairs.push_back({int(i), int(j)});
  s.Q.resize(s.pairs.size());
#pragma omp parallel
  {
    std::vector<double> buf;
#pragma omp for schedule(dynamic)
    for (size_t p = 0; p < s.pairs.size(); ++p) {
      const int a = sh[s.pairs[p][0]], b = sh[s.pairs[p][1]];
      const int na = c.nfun(a), nb = c.nfun(b);
      buf.assign(size_t(na) * nb * na * nb, 0.0);
      int q[4] = {a, b, a, b};
      f(buf.data(), nullptr, q, cs.atm.data(), cs.natm, cs.bas.data(), cs.nbas, cs.env.data(),
        s.opt, nullptr);
      double m = 0;
      for (int y = 0; y < nb; ++y)
        for (int x = 0; x < na; ++x)
          m = std::max(m, std::abs(buf[(x + na * y) * (1 + size_t(na) * nb)]));
      s.Q[p] = std::sqrt(m);
    }
  }
  return s;
}

void cint_jk(Cint &c, CintJK &s, Intor f, const std::vector<double> &D, double thr,
             std::vector<double> &J, std::vector<double> &K) {
  auto &cs = c.cs;
  const auto &sh = cs.ao_shells;
  std::vector<int> first(sh.size());
  int n = 0;
  for (size_t i = 0; i < sh.size(); ++i)
    first[i] = n, n += c.nfun(sh[i]);
  double dmax = 0;
  for (double d : D)
    dmax = std::max(dmax, std::abs(d));
  const int nt = omp_get_max_threads();
  std::vector<double> Jt(size_t(nt) * n * n, 0.0), Kt(size_t(nt) * n * n, 0.0);
#pragma omp parallel
  {
    const int tid = omp_get_thread_num();
    double *Jl = Jt.data() + size_t(tid) * n * n, *Kl = Kt.data() + size_t(tid) * n * n;
    std::vector<double> buf;
#pragma omp for schedule(dynamic)
    for (size_t P = 0; P < s.pairs.size(); ++P) {
      const int i = s.pairs[P][0], j = s.pairs[P][1];
      for (size_t R = 0; R <= P; ++R) {
        if (s.Q[P] * s.Q[R] * dmax < thr)
          continue;
        const int k = s.pairs[R][0], l = s.pairs[R][1];
        int q[4] = {sh[i], sh[j], sh[k], sh[l]};
        const int ni = c.nfun(q[0]), nj = c.nfun(q[1]), nk = c.nfun(q[2]), nl = c.nfun(q[3]);
        buf.resize(size_t(ni) * nj * nk * nl);
        if (!f(buf.data(), nullptr, q, cs.atm.data(), cs.natm, cs.bas.data(), cs.nbas,
               cs.env.data(), s.opt, nullptr))
          continue;
        const double deg = (i == j ? 1.0 : 2.0) * (k == l ? 1.0 : 2.0) * (P == R ? 1.0 : 2.0);
        for (int d = 0; d < nl; ++d)
          for (int cc = 0; cc < nk; ++cc)
            for (int b = 0; b < nj; ++b)
              for (int a = 0; a < ni; ++a) {
                const size_t I = first[i] + a, Jx = first[j] + b, Kx = first[k] + cc,
                             L = first[l] + d;
                const double v = deg * buf[a + ni * (b + nj * (cc + size_t(nk) * d))];
                Jl[I + n * Jx] += D[Kx + n * L] * v;
                Jl[Kx + n * L] += D[I + n * Jx] * v;
                Kl[I + n * Kx] += D[Jx + n * L] * v;
                Kl[Jx + n * L] += D[I + n * Kx] * v;
                Kl[I + n * L] += D[Jx + n * Kx] * v;
                Kl[Jx + n * Kx] += D[I + n * L] * v;
              }
      }
    }
  }
  J.assign(size_t(n) * n, 0.0);
  K.assign(size_t(n) * n, 0.0);
  for (int t = 0; t < nt; ++t)
    for (int y = 0; y < n; ++y)
      for (int x = 0; x < n; ++x) {
        const size_t o = size_t(t) * n * n;
        J[x + size_t(n) * y] += 0.25 * (Jt[o + x + size_t(n) * y] + Jt[o + y + size_t(n) * x]);
        K[x + size_t(n) * y] += 0.125 * (Kt[o + x + size_t(n) * y] + Kt[o + y + size_t(n) * x]);
      }
}

// sum_abP G_abP d(ab|P)/dR per shell (AO then aux) from int3c2e_ip1, which
// differentiates the first shell only: both orders of each AO pair against
// G_ab + G_ba, the aux centre by translational invariance
std::vector<double> cint_3c_grad(Cint &c, const std::vector<double> &G, int n, int naux) {
  auto &cs = c.cs;
  const auto &ao = cs.ao_shells, &ax = cs.aux_shells;
  const int nsa = int(ao.size()), nst = nsa + int(ax.size());
  std::vector<int> fa(ao.size()), fx(ax.size());
  for (int i = 0, f = 0; i < nsa; ++i)
    fa[i] = f, f += c.nfun(ao[i]);
  for (size_t i = 0, f = 0; i < ax.size(); ++i)
    fx[i] = int(f), f += c.nfun(ax[i]);
  CINTOpt *opt = nullptr;
  int3c2e_ip1_optimizer(&opt, cs.atm.data(), cs.natm, cs.bas.data(), cs.nbas, cs.env.data());
  Intor f = c.pure ? int3c2e_ip1_sph : int3c2e_ip1_cart;
  const int nt = omp_get_max_threads();
  std::vector<double> gt(size_t(nt) * nst * 3, 0.0);
#pragma omp parallel
  {
    double *g = gt.data() + size_t(omp_get_thread_num()) * nst * 3;
    std::vector<double> buf;
#pragma omp for schedule(dynamic)
    for (int p = 0; p < nsa; ++p)
      for (int q = 0; q <= p; ++q)
        for (int R = 0; R < int(ax.size()); ++R)
          for (int o = 0; o < (p == q ? 1 : 2); ++o) {
            const int a = o ? q : p, b = o ? p : q;
            int sh[3] = {ao[a], ao[b], ax[R]};
            const int na = c.nfun(sh[0]), nb = c.nfun(sh[1]), nr = c.nfun(sh[2]);
            buf.resize(size_t(3) * na * nb * nr);
            if (!f(buf.data(), nullptr, sh, cs.atm.data(), cs.natm, cs.bas.data(), cs.nbas,
                   cs.env.data(), opt, nullptr))
              continue;
            for (int x = 0; x < 3; ++x) {
              double s = 0;
              for (int r = 0; r < nr; ++r)
                for (int j = 0; j < nb; ++j)
                  for (int i = 0; i < na; ++i)
                    s += buf[i + na * (j + nb * (r + size_t(nr) * x))] *
                         (G[(fa[a] + i) + size_t(n) * (fa[b] + j) + size_t(n) * n * (fx[R] + r)] +
                          G[(fa[b] + j) + size_t(n) * (fa[a] + i) + size_t(n) * n * (fx[R] + r)]);
              // ip1 is the electron-coordinate derivative: -d/dA
              g[a * 3 + x] -= s;
              g[(nsa + R) * 3 + x] += s;
            }
          }
  }
  std::vector<double> out(size_t(nst) * 3, 0.0);
  for (int t = 0; t < nt; ++t)
    for (size_t k = 0; k < out.size(); ++k)
      out[k] += gt[size_t(t) * nst * 3 + k];
  CINTdel_optimizer(&opt);
  return out;
}

// dE/dR per shell for E = jf/2 (ab|cd) D_ab D_cd - kf/2 (ab|cd) D_ac D_bd
// from int2e_ip1 over unique Schwarz-screened quartets: the first three
// centres by permuting each to the front, the fourth by invariance
std::vector<double> cint_jk_grad(Cint &c, CintJK &s, const std::vector<double> &D, double jf,
                                 double kf, double thr) {
  auto &cs = c.cs;
  const auto &sh = cs.ao_shells;
  const int nsh = int(sh.size());
  std::vector<int> first(nsh);
  int n = 0;
  for (int i = 0; i < nsh; ++i)
    first[i] = n, n += c.nfun(sh[i]);
  double dmax = 0;
  for (double d : D)
    dmax = std::max(dmax, std::abs(d));
  const double gmax = std::max(std::abs(jf), std::abs(kf)) * dmax * dmax;
  CINTOpt *opt = nullptr;
  int2e_ip1_optimizer(&opt, cs.atm.data(), cs.natm, cs.bas.data(), cs.nbas, cs.env.data());
  Intor f = c.pure ? int2e_ip1_sph : int2e_ip1_cart;
  const int nt = omp_get_max_threads();
  std::vector<double> gt(size_t(nt) * nsh * 3, 0.0);
#pragma omp parallel
  {
    double *g = gt.data() + size_t(omp_get_thread_num()) * nsh * 3;
    std::vector<double> buf, G;
#pragma omp for schedule(dynamic)
    for (size_t P = 0; P < s.pairs.size(); ++P) {
      const int i = s.pairs[P][0], j = s.pairs[P][1];
      for (size_t R = 0; R <= P; ++R) {
        if (s.Q[P] * s.Q[R] * gmax < thr)
          continue;
        const int k = s.pairs[R][0], l = s.pairs[R][1];
        const int q[4] = {i, j, k, l};
        int nf[4];
        for (int x = 0; x < 4; ++x)
          nf[x] = c.nfun(sh[q[x]]);
        const double deg = (i == j ? 1.0 : 2.0) * (k == l ? 1.0 : 2.0) * (P == R ? 1.0 : 2.0);
        const size_t nq = size_t(nf[0]) * nf[1] * nf[2] * nf[3];
        G.resize(nq);
        for (int d = 0; d < nf[3]; ++d)
          for (int cc = 0; cc < nf[2]; ++cc)
            for (int b = 0; b < nf[1]; ++b)
              for (int a = 0; a < nf[0]; ++a) {
                const size_t A = first[i] + a, B = first[j] + b, C = first[k] + cc,
                             Dd = first[l] + d;
                G[a + nf[0] * (b + nf[1] * (cc + size_t(nf[2]) * d))] =
                    deg *
                    (0.5 * jf * D[A + n * B] * D[C + n * Dd] -
                     0.25 * kf * (D[A + n * C] * D[B + n * Dd] + D[A + n * Dd] * D[B + n * C]));
              }
        // centre x first: (i j|k l), (j i|k l), (k l|i j)
        const int perm[3][4] = {{0, 1, 2, 3}, {1, 0, 2, 3}, {2, 3, 0, 1}};
        double tot[3] = {0, 0, 0};
        for (int p = 0; p < 3; ++p) {
          int shl[4];
          int m[4];
          for (int x = 0; x < 4; ++x)
            shl[x] = sh[q[perm[p][x]]], m[x] = nf[perm[p][x]];
          buf.resize(3 * nq);
          if (!f(buf.data(), nullptr, shl, cs.atm.data(), cs.natm, cs.bas.data(), cs.nbas,
                 cs.env.data(), opt, nullptr))
            continue;
          for (int x = 0; x < 3; ++x) {
            double sum = 0;
            int e[4];
            for (e[3] = 0; e[3] < m[3]; ++e[3])
              for (e[2] = 0; e[2] < m[2]; ++e[2])
                for (e[1] = 0; e[1] < m[1]; ++e[1])
                  for (e[0] = 0; e[0] < m[0]; ++e[0]) {
                    int o[4];
                    for (int y = 0; y < 4; ++y)
                      o[perm[p][y]] = e[y];
                    sum +=
                        buf[e[0] + m[0] * (e[1] + m[1] * (e[2] + size_t(m[2]) *
                                                                     (e[3] + size_t(m[3]) * x)))] *
                        G[o[0] + nf[0] * (o[1] + nf[1] * (o[2] + size_t(nf[2]) * o[3]))];
                  }
            // ip1 is the electron-coordinate derivative: -d/dR
            g[q[perm[p][0]] * 3 + x] -= sum;
            tot[x] -= sum;
          }
        }
        for (int x = 0; x < 3; ++x)
          g[l * 3 + x] -= tot[x];
      }
    }
  }
  std::vector<double> out(size_t(nsh) * 3, 0.0);
  for (int t = 0; t < nt; ++t)
    for (size_t k = 0; k < out.size(); ++k)
      out[k] += gt[size_t(t) * nsh * 3 + k];
  CINTdel_optimizer(&opt);
  return out;
}

// out[i + n j (+ n n k)] over the AO shell pairs (and one aux shell for 3c)
void cint_2(Cint &c, Intor f, Optim o, int ncomp, const std::vector<int> &shells, double *out) {
  CINTOpt *opt = nullptr;
  o(&opt, c.cs.atm.data(), c.cs.natm, c.cs.bas.data(), c.cs.nbas, c.cs.env.data());
  const int ns = int(shells.size());
  std::vector<int> first(ns + 1, 0);
  for (int i = 0; i < ns; ++i)
    first[i + 1] = first[i] + c.nfun(shells[i]);
  const int n = first[ns];
#pragma omp parallel
  {
    std::vector<double> buf, cache(1 << 20);
#pragma omp for schedule(dynamic)
    for (int64_t ij = 0; ij < int64_t(ns) * (ns + 1) / 2; ++ij) {
      int i = int((std::sqrt(8.0 * ij + 1) - 1) / 2);
      while (int64_t(i) * (i + 1) / 2 > ij)
        --i;
      while (int64_t(i + 1) * (i + 2) / 2 <= ij)
        ++i;
      const int j = int(ij - int64_t(i) * (i + 1) / 2);
      const int ni = first[i + 1] - first[i], nj = first[j + 1] - first[j];
      buf.resize(size_t(ni) * nj * ncomp);
      int shls[2] = {shells[i], shells[j]};
      f(buf.data(), nullptr, shls, c.cs.atm.data(), c.cs.natm, c.cs.bas.data(), c.cs.nbas,
        c.cs.env.data(), opt, cache.data());
      for (int k = 0; k < ncomp; ++k)
        for (int b = 0; b < nj; ++b)
          for (int a = 0; a < ni; ++a) {
            const double v = buf[(size_t(k) * nj + b) * ni + a];
            out[(size_t(k) * n + first[j] + b) * n + first[i] + a] = v;
            out[(size_t(k) * n + first[i] + a) * n + first[j] + b] = v;
          }
    }
  }
  CINTdel_optimizer(&opt);
}

void cint_3c(Cint &c, Intor f, Optim o, double *out) {
  CINTOpt *opt = nullptr;
  o(&opt, c.cs.atm.data(), c.cs.natm, c.cs.bas.data(), c.cs.nbas, c.cs.env.data());
  const auto &ao = c.cs.ao_shells, &aux = c.cs.aux_shells;
  const int ns = int(ao.size()), nx = int(aux.size());
  std::vector<int> fa(ns + 1, 0), fx(nx + 1, 0);
  for (int i = 0; i < ns; ++i)
    fa[i + 1] = fa[i] + c.nfun(ao[i]);
  for (int i = 0; i < nx; ++i)
    fx[i + 1] = fx[i] + c.nfun(aux[i]);
  const size_t n = fa[ns];
#pragma omp parallel
  {
    std::vector<double> buf, cache(1 << 22);
#pragma omp for schedule(dynamic)
    for (int64_t q = 0; q < int64_t(ns) * (ns + 1) / 2 * nx; ++q) {
      const int64_t ij = q / nx;
      const int p = int(q % nx);
      int i = int((std::sqrt(8.0 * ij + 1) - 1) / 2);
      while (int64_t(i) * (i + 1) / 2 > ij)
        --i;
      while (int64_t(i + 1) * (i + 2) / 2 <= ij)
        ++i;
      const int j = int(ij - int64_t(i) * (i + 1) / 2);
      const int ni = fa[i + 1] - fa[i], nj = fa[j + 1] - fa[j], np = fx[p + 1] - fx[p];
      buf.resize(size_t(ni) * nj * np);
      int shls[3] = {ao[i], ao[j], aux[p]};
      f(buf.data(), nullptr, shls, c.cs.atm.data(), c.cs.natm, c.cs.bas.data(), c.cs.nbas,
        c.cs.env.data(), opt, cache.data());
      for (int k = 0; k < np; ++k)
        for (int b = 0; b < nj; ++b)
          for (int a = 0; a < ni; ++a) {
            const double v = buf[(size_t(k) * nj + b) * ni + a];
            out[(fx[p] + k) * n * n + (fa[j] + b) * n + fa[i] + a] = v;
            out[(fx[p] + k) * n * n + (fa[i] + a) * n + fa[j] + b] = v;
          }
    }
  }
  CINTdel_optimizer(&opt);
}

template <typename V> double max_diff(const V &d, const std::vector<double> &ref) {
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, d);
  const double *p = h.data();
  double e = 0, big = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    e = std::max(e, std::abs(p[i] - ref[i]));
    big = std::max(big, std::abs(ref[i]));
  }
  return e / std::max(big, 1e-300);
}

} // namespace

int main(int argc, char **argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  if (argc < 3) {
    std::fprintf(stderr, "usage: kint_ints_bench molecule basis [aux] [--reps N] [--cart] "
                         "[--no-3c] [--jk threshold [--only-jk]]\n");
    return 1;
  }
  std::string mol = argv[1], bname = argv[2], aname;
  int reps = 3;
  bool cart = false, do3c = true, only_jk = false, grad = false;
  double jk_thr = 0.0, jkgrad_thr = 0.0, fp32 = 0.0;
  std::string ref_file; // --ref: the libcint dJK gradient, read if present, else written
  for (int i = 3; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--reps")
      reps = std::atoi(argv[++i]);
    else if (a == "--cart")
      cart = true;
    else if (a == "--no-3c")
      do3c = false;
    else if (a == "--jk")
      jk_thr = std::atof(argv[++i]);
    else if (a == "--only-jk")
      only_jk = true;
    else if (a == "--grad")
      grad = true;
    else if (a == "--jkgrad")
      jkgrad_thr = std::atof(argv[++i]);
    else if (a == "--fp32")
      fp32 = std::atof(argv[++i]);
    else if (a == "--ref")
      ref_file = argv[++i];
    else
      aname = a;
  }
  const std::string bdir = bench::basis_dir();
  auto atoms = bench::read_xyz(std::string(KINT_BENCH_DIR) + "/molecules/" + mol + ".xyz");
  Basis ao0 = bench::load_basis(bdir + "/" + bname + ".json", atoms);
  Basis ao(ao0.shells(), !cart);
  std::unique_ptr<Basis> aux;
  if (!aname.empty()) {
    Basis a0 = bench::load_basis(bdir + "/" + aname + ".json", atoms);
    aux = std::make_unique<Basis>(a0.shells(), !cart);
  }
  Cint c = make_cint(atoms, ao, aux.get());
  const int n = ao.nbf();
  std::printf("%s %s%s nbf %d nshell %d%s threads %d %s\n", mol.c_str(), bname.c_str(),
              cart ? " (cart)" : "", n, ao.nshells(),
              aux ? (" naux " + std::to_string(aux->nbf())).c_str() : "", omp_get_max_threads(),
              Kokkos::DefaultExecutionSpace::name());
  IntegralPlan plan(ao);
  std::vector<PointCharge> q;
  for (auto &a : atoms)
    q.push_back({double(a.Z), a.r});
  std::vector<double> ref;
  auto row = [&](const char *name, double tk, double tc, double err) {
    std::printf("%-10s kint %9.2f ms  libcint %9.2f ms  ratio %5.2f  rel err %.1e\n", name,
                tk * 1e3, tc * 1e3, tc / tk, err);
  };
  if (jkgrad_thr > 0) {
    Matrix D("D", n, n);
    auto Dh = Kokkos::create_mirror_view(D);
    std::vector<double> Dv(size_t(n) * n);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        Dv[i + size_t(n) * j] = Dh(i, j) =
            std::cos(0.1 * (i + j)) * std::exp(-0.01 * std::abs(i - j));
    Kokkos::deep_copy(D, Dh);
    ERIPlan eri(ao);
    eri.set_gradient_fp32(fp32);
    CintJK cj = cint_jk_setup(c, cart ? int2e_cart : int2e_sph, int2e_optimizer);
    Matrix gk;
    std::vector<double> gc;
    const double tk = best_of(reps, [&] {
      gk = eri.jk_gradient(D, {D}, 1.0, 0.5, jkgrad_thr);
      Kokkos::fence();
    });
    const auto gkh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, gk);
    double tc = 0.0;
    if (FILE *f = ref_file.empty() ? nullptr : std::fopen(ref_file.c_str(), "rb")) {
      gc.resize(gk.extent(0) * 3);
      const size_t got = std::fread(gc.data(), sizeof(double), gc.size(), f);
      std::fclose(f);
      if (got != gc.size())
        throw std::runtime_error("--ref: " + ref_file + " does not match this system");
    } else {
      tc = best_of(reps, [&] { gc = cint_jk_grad(c, cj, Dv, 1.0, 0.5, jkgrad_thr); });
      if (!ref_file.empty())
        if (FILE *o = std::fopen(ref_file.c_str(), "wb")) {
          std::fwrite(gc.data(), sizeof(double), gc.size(), o);
          std::fclose(o);
        }
    }
    double err = 0, big = 0;
    for (size_t s = 0; s < gk.extent(0); ++s)
      for (int d = 0; d < 3; ++d) {
        err = std::max(err, std::abs(gkh(s, d) - gc[s * 3 + d]));
        big = std::max(big, std::abs(gc[s * 3 + d]));
      }
    row("dJK(4c)", tk, tc, err / big);
    return 0;
  }
  if (grad) {
    // one-electron gradient with smooth symmetric W and P
    Matrix W("W", n, n), P("P", n, n);
    auto Wh = Kokkos::create_mirror_view(W), Ph = Kokkos::create_mirror_view(P);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        Wh(i, j) = std::cos(0.1 * (i + j));
        Ph(i, j) = std::sin(0.2 + 0.1 * (i + j));
      }
    Kokkos::deep_copy(W, Wh);
    Kokkos::deep_copy(P, Ph);
    const double t1 = best_of(reps, [&] {
      auto g = plan.one_electron_gradient(W, P, q);
      Kokkos::fence();
    });
    std::printf("d(1e)      kint %9.2f ms\n", t1 * 1e3);
  }
  if (grad && aux) {
    const int na = aux->nbf();
    Tensor3 G("G", n, n, na);
    auto Gh = Kokkos::create_mirror_view(G);
    std::vector<double> Gv(size_t(n) * n * na);
    for (int k = 0; k < na; ++k)
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
          Gv[i + size_t(n) * (j + size_t(n) * k)] = Gh(i, j, k) =
              std::sin(0.3 + 0.7 * i + 0.11 * j + 0.05 * k);
    Kokkos::deep_copy(G, Gh);
    Kokkos::View<double **, Kokkos::LayoutLeft, Kokkos::HostSpace> gk;
    std::vector<double> gc;
    const double tk = best_of(reps, [&] {
      gk = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                               plan.coulomb_3c_gradient(*aux, G, fp32));
    });
    const double tc = best_of(reps, [&] { gc = cint_3c_grad(c, Gv, n, na); });
    double err = 0, big = 0;
    for (size_t s = 0; s < gk.extent(0); ++s)
      for (int d = 0; d < 3; ++d) {
        err = std::max(err, std::abs(gk(s, d) - gc[s * 3 + d]));
        big = std::max(big, std::abs(gc[s * 3 + d]));
      }
    row("d(ab|P)", tk, tc, err / big);
    return 0;
  }
  if (jk_thr > 0 && device_build) {
    // device backends: J and K, each alone
    std::vector<double> Dv(size_t(n) * n), Jr, Kr;
    Matrix D("D", n, n), J("J", n, n), K("K", n, n), none;
    {
      auto h = Kokkos::create_mirror_view(D);
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
          Dv[i + size_t(n) * j] = h(i, j) =
              std::cos(0.1 * (i + j)) * std::exp(-0.01 * std::abs(i - j));
      Kokkos::deep_copy(D, h);
    }
    ERIPlan eri(ao);
    eri.set_jk_fp32(fp32);
    const double tk = best_of(reps, [&] {
      eri.jk(D, J, none, jk_thr);
      Kokkos::fence();
    });
    const double tkk = best_of(reps, [&] {
      eri.jk(D, none, K, jk_thr);
      Kokkos::fence();
    });
    CintJK cj = cint_jk_setup(c, cart ? int2e_cart : int2e_sph, int2e_optimizer);
    const double tc =
        best_of(reps, [&] { cint_jk(c, cj, cart ? int2e_cart : int2e_sph, Dv, jk_thr, Jr, Kr); });
    auto Jh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, J);
    double ej = 0, bj = 0;
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        ej = std::max(ej, std::abs(Jh(i, j) - Jr[i + size_t(n) * j]));
        bj = std::max(bj, std::abs(Jr[i + size_t(n) * j]));
      }
    auto Kh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, K);
    double ek = 0, bk = 0;
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        ek = std::max(ek, std::abs(Kh(i, j) - Kr[i + size_t(n) * j]));
        bk = std::max(bk, std::abs(Kr[i + size_t(n) * j]));
      }
    row("J(4c)", tk, tc, ej / bj);
    row("K(4c)", tkk, tc, ek / bk);
    if (only_jk)
      return 0;
  } else if (jk_thr > 0) {
    // a symmetric D with max|D| = 1 (the screening sees only that)
    Matrix D("D", n, n), J("J", n, n), K("K", n, n);
    std::vector<double> Dv(size_t(n) * n), Jr, Kr;
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        Dv[i + size_t(n) * j] = D(i, j) =
            std::cos(0.1 * (i + j)) * std::exp(-0.01 * std::abs(i - j));
    auto t0 = Clock::now();
    ERIPlan eri(ao);
    const double tplan = std::chrono::duration<double>(Clock::now() - t0).count();
    t0 = Clock::now();
    CintJK cj = cint_jk_setup(c, cart ? int2e_cart : int2e_sph, int2e_optimizer);
    const double tcset = std::chrono::duration<double>(Clock::now() - t0).count();
    std::printf("4c setup: kint plan %.1f ms (%zu pairs), libcint Schwarz %.1f ms\n", tplan * 1e3,
                eri.npairs(), tcset * 1e3);
    const double tk = best_of(reps, [&] { eri.jk(D, J, K, jk_thr); });
    const double tc =
        best_of(reps, [&] { cint_jk(c, cj, cart ? int2e_cart : int2e_sph, Dv, jk_thr, Jr, Kr); });
    double ej = 0, ek = 0, bj = 0, bk = 0;
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        ej = std::max(ej, std::abs(J(i, j) - Jr[i + size_t(n) * j]));
        ek = std::max(ek, std::abs(K(i, j) - Kr[i + size_t(n) * j]));
        bj = std::max(bj, std::abs(Jr[i + size_t(n) * j]));
        bk = std::max(bk, std::abs(Kr[i + size_t(n) * j]));
      }
    row("JK(4c)", tk, tc, std::max(ej / bj, ek / bk));
    if (only_jk)
      return 0;
  }
  auto one = [&](const char *name, auto kfn, Intor fs, Intor fc, Optim os, Optim oc, int ncomp) {
    ref.assign(size_t(n) * n * ncomp, 0.0);
    decltype(kfn()) K;
    const double tk = best_of(reps, [&] { K = kfn(); });
    const double tc = best_of(reps, [&] {
      cint_2(c, cart ? fc : fs, cart ? oc : os, ncomp, c.cs.ao_shells, ref.data());
    });
    return std::make_tuple(tk, tc, K);
  };
  {
    auto [tk, tc, K] = one(
        "S", [&] { return plan.overlap(); }, int1e_ovlp_sph, int1e_ovlp_cart, int1e_ovlp_optimizer,
        int1e_ovlp_optimizer, 1);
    row("S", tk, tc, max_diff(K, ref));
  }
  {
    auto [tk, tc, K] = one(
        "T", [&] { return plan.kinetic(); }, int1e_kin_sph, int1e_kin_cart, int1e_kin_optimizer,
        int1e_kin_optimizer, 1);
    row("T", tk, tc, max_diff(K, ref));
  }
  {
    auto [tk, tc, K] = one(
        "V", [&] { return plan.nuclear(q); }, int1e_nuc_sph, int1e_nuc_cart, int1e_nuc_optimizer,
        int1e_nuc_optimizer, 1);
    row("V", tk, tc, max_diff(K, ref));
  }
  {
    // libcint's rr has 9 components to kint's 10 (with S, x, y, z); time only
    ref.assign(size_t(n) * n * 9, 0.0);
    Tensor3 M("M", n, n, 10);
    const double tk = best_of(reps, [&] { plan.multipole(2, {0, 0, 0}, M); });
    const double tc = best_of(reps, [&] {
      cint_2(c, cart ? int1e_rr_cart : int1e_rr_sph, cart ? int1e_rr_optimizer : int1e_rr_optimizer,
             9, c.cs.ao_shells, ref.data());
    });
    row("rr", tk, tc, 0.0);
  }
  if (aux) {
    const int na = aux->nbf();
    ref.assign(size_t(na) * na, 0.0);
    Matrix K;
    const double tk = best_of(reps, [&] { K = IntegralPlan::coulomb_2c(*aux); });
    const double tc = best_of(reps, [&] {
      cint_2(c, cart ? int2c2e_cart : int2c2e_sph, cart ? int2c2e_optimizer : int2c2e_optimizer, 1,
             c.cs.aux_shells, ref.data());
    });
    row("(P|Q)", tk, tc, max_diff(K, ref));
    if (do3c) {
      ref.assign(size_t(n) * n * na, 0.0);
      Tensor3 K3("K3", n, n, na);
      const double tk3 = best_of(reps, [&] { plan.coulomb_3c(*aux, K3); });
      const double tc3 = best_of(reps, [&] {
        cint_3c(c, cart ? int3c2e_cart : int3c2e_sph, cart ? int3c2e_optimizer : int3c2e_optimizer,
                ref.data());
      });
      row("(ab|P)", tk3, tc3, max_diff(K3, ref));
    }
  }
}

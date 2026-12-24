#pragma once
// The partition weights' second nuclear derivatives, sum_g e_g d2 w_g / dX dY
// with the points moving with their atoms (becke_hessian.cpp). Per point,
// with P_C the cell products, Z = sum_C P_C, w = w0 P_A / Z (A the point's
// atom) and kappa_C = e w0 P_C (delta_CA / Z - P_A / Z^2), the point-fixed
// second derivative of e w is
//   sum_C kappa_C (B_C + gl_C gl_C^T)
//     - e w0 (gPA gZ^T + gZ gPA^T) / Z^2 + 2 e w0 P_A gZ gZ^T / Z^3,
// gl_C = grad ln P_C, gZ = sum_C P_C gl_C, gPA = P_A gl_A, and B_C the
// second derivatives of ln s_CD, which touch only the 3x3 blocks of C with
// each D. Cells with P_C < 1e-18 Z (but the parent's) are left out.
#include "cosx/kernels_cosx_grad_dev.h"

namespace kint::detail {

struct BeckeHessKernel {
  using Team = Kokkos::TeamPolicy<ExecSpace>::member_type;
  using SD = Kokkos::View<double *, typename ExecSpace::scratch_memory_space,
                          Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using SI = Kokkos::View<int *, typename ExecSpace::scratch_memory_space,
                          Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  Kokkos::View<const double *[4], Kokkos::LayoutRight, MemSpace> pts;
  Kokkos::View<const double *[4], MemSpace> atoms;
  const int *bo;
  const double *tab; // BeckePairTable
  // per task: batches [b0, b1), all of atom A
  const int *task_b0, *task_b1, *task_atom;
  const double *e;
  const int *eidx; // e[eidx[g]] at point g when set
  int natom;
  double *H;  // per task, n3 x n3: the point-fixed terms
  double *GL; // per task: work(natom) doubles (see operator())

  // per task: gl_C (natom n3), gZ, gPA (n3 each), s_CD (natom^2), grad ln
  // s_CD at C (3 natom^2) and each pair's part of the diagonal blocks
  // (9 natom^2)
  KINT_FN static size_t work(int natom) {
    return size_t(natom + 2) * 3 * natom + size_t(13) * natom * natom;
  }

  static size_t scratch_bytes(int natom) {
    return SD::shmem_size(6 * size_t(natom)) + SI::shmem_size(size_t(natom) + 1);
  }

  KINT_FN const double *pair(int C, int D) const { return tab + 5 * (size_t(C) * natom + D); }

  // s(nu(mu)) and its first two derivatives in nu, x -> (3 - x^2) x / 2
  // three times carried as p = 1 - x and q = 1 + x
  KINT_FN static void cell2(double mu, double a, double &s, double &s1, double &s2) {
    double pp = (1.0 - mu) * (1.0 - a * (1.0 + mu)), qq = (1.0 + mu) * (1.0 + a * (1.0 - mu));
    double d = 1.0, dd = 0.0;
    for (int k = 0; k < 3; ++k) {
      const double p1 = 1.5 * pp * qq, p2 = -1.5 * (qq - pp);
      dd = p2 * d * d + p1 * dd;
      d *= p1;
      pp = 0.5 * pp * pp * (3.0 - pp);
      qq = 0.5 * qq * qq * (3.0 - qq);
    }
    s = 0.5 * pp;
    s1 = -0.5 * d;
    s2 = -0.5 * dd;
  }
  KINT_FN double cell(const double *dist, int C, int D) const {
    const double *t = pair(C, D);
    double s, s1, s2;
    cell2((dist[C] - dist[D]) * t[0], t[1], s, s1, s2);
    return s;
  }

  // vC, vD: grad ln s_CD at the fixed point for atoms C and D; with second,
  // hCC, hDD, hCD: the second derivatives of s_CD over s_CD (3x3, row-major)
  KINT_FN void pair_terms(const double *dist, const double *u, int C, int D, bool second,
                          double *vC, double *vD, double *hCC, double *hDD,
                          double *hCD) const {
    const double *t = pair(C, D);
    const double ir = t[0], a = t[1], *ec = t + 2;
    const double N = dist[C] - dist[D], mu = N * ir, ir2 = ir * ir;
    const double *uC = u + 3 * C, *uD = u + 3 * D;
    // dmu/dR_C = -u_C / R - N e / R^2, dmu/dR_D = u_D / R + N e / R^2
    double mC[3], mD[3];
    for (int k = 0; k < 3; ++k) {
      mC[k] = -uC[k] * ir - N * ec[k] * ir2;
      mD[k] = uD[k] * ir + N * ec[k] * ir2;
    }
    const double dnu = 1.0 - 2.0 * a * mu;
    double s, s1, s2;
    cell2(mu, a, s, s1, s2);
    if (s <= 0.0) {
      for (int k = 0; k < 3; ++k)
        vC[k] = vD[k] = 0.0;
      if (second)
        for (int k = 0; k < 9; ++k)
          hCC[k] = hDD[k] = hCD[k] = 0.0;
      return;
    }
    const double f1 = s1 * dnu / s;
    for (int k = 0; k < 3; ++k) {
      vC[k] = f1 * mC[k];
      vD[k] = f1 * mD[k];
    }
    if (!second)
      return;
    const double ir3 = ir2 * ir, dC = dist[C], dD = dist[D];
    // d2mu = d2N / R - (dNx dRy^T + dRx dNy^T) / R^2 - N d2R / R^2
    //        + 2 N dRx dRy^T / R^3, dN_C = -u_C, dN_D = u_D, dR_C = e,
    // dR_D = -e, d2R_CC = d2R_DD = -d2R_CD = (I - e e^T) / R
    const double g2 = s2 * dnu * dnu / s, ga = -2.0 * a * s1 / s, gm = s1 * dnu / s;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        const double I = i == j ? 1.0 : 0.0;
        const double Pe = (I - ec[i] * ec[j]) * ir;
        const double nCC = dC > 0 ? (I - uC[i] * uC[j]) / dC : 0.0;
        const double nDD = dD > 0 ? -(I - uD[i] * uD[j]) / dD : 0.0;
        const double mCC = nCC * ir - (-uC[i] * ec[j] + ec[i] * -uC[j]) * ir2 - N * Pe * ir2 +
                           2.0 * N * ec[i] * ec[j] * ir3;
        const double mDD = nDD * ir - (uD[i] * -ec[j] + -ec[i] * uD[j]) * ir2 - N * Pe * ir2 +
                           2.0 * N * ec[i] * ec[j] * ir3;
        const double mCD = -(-uC[i] * -ec[j] + ec[i] * uD[j]) * ir2 + N * Pe * ir2 -
                           2.0 * N * ec[i] * ec[j] * ir3;
        // s'' nu_x nu_y^T + s' (dnu mu_xy - 2 a mu_x mu_y^T), over s
        hCC[3 * i + j] = (g2 + ga) * mC[i] * mC[j] + gm * mCC;
        hDD[3 * i + j] = (g2 + ga) * mD[i] * mD[j] + gm * mDD;
        hCD[3 * i + j] = (g2 + ga) * mC[i] * mD[j] + gm * mCD;
      }
  }

  KINT_FN void operator()(const Team &team) const {
    const int t = team.league_rank(), tid = team.team_rank(), nt = team.team_size();
    const int A = task_atom[t], n3 = 3 * natom, nn = natom * natom;
    double *Ht = H + size_t(t) * n3 * n3;
    double *G = GL + size_t(t) * work(natom), *gZ = G + size_t(natom) * n3, *gPA = gZ + n3;
    double *S = gPA + n3, *V = S + nn, *Rd = V + 3 * size_t(nn);
    SD sd(team.team_scratch(0), 6 * size_t(natom));
    SI si(team.team_scratch(0), size_t(natom) + 1);
    double *dist = sd.data(), *u = dist + natom, *P = u + 3 * natom, *kap = P + natom;
    int *L = si.data(), *nlp = L + natom;
    for (int i = tid; i < n3 * n3; i += nt)
      Ht[i] = 0.0;
    const int nunit = natom * (natom - 1) / 2;
    for (int b = task_b0[t]; b < task_b1[t]; ++b)
      for (int g = bo[b]; g < bo[b + 1]; ++g) {
        const double w = pts(g, 3), ev = eidx ? e[eidx[g]] : e[g];
        if (w == 0.0 || ev == 0.0)
          continue;
        team.team_barrier();
        for (int C = tid; C < natom; C += nt) {
          double d[3];
          for (int k = 0; k < 3; ++k)
            d[k] = pts(g, k) - atoms(C, k);
          const double dc = Kokkos::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
          dist[C] = dc;
          for (int k = 0; k < 3; ++k)
            u[3 * C + k] = dc > 0 ? d[k] / dc : 0.0;
        }
        team.team_barrier();
        for (int r = tid; r < nn; r += nt) {
          const int C = r / natom, D = r % natom;
          S[r] = C == D ? 1.0 : cell(dist, C, D);
        }
        team.team_barrier();
        for (int C = tid; C < natom; C += nt) {
          double p = 1.0;
          for (int D = 0; D < natom; ++D)
            p *= S[C * natom + D];
          P[C] = p;
        }
        team.team_barrier();
        double Z = 0.0, Zo = 0.0;
        for (int C = 0; C < natom; ++C) {
          Z += P[C];
          if (C != A)
            Zo += P[C];
        }
        const double PA = P[A];
        if (PA <= 0.0 || Z <= 0.0)
          continue;
        const double invZ = 1.0 / Z, ew = ev * w;
        if (tid == 0) {
          int nl = 0;
          for (int C = 0; C < natom; ++C) {
            const bool live = P[C] > 0.0 && (C == A || P[C] >= 1e-18 * Z);
            kap[C] = !live ? 0.0
                     : C == A ? ew * (Zo * invZ)
                              : -ew * (P[C] * invZ);
            if (live)
              L[nl++] = C;
          }
          *nlp = nl;
        }
        team.team_barrier();
        const int nl = *nlp;
        // gl_C for the live cells: grad ln s_CD at D, and at C (summed next)
        for (int r = tid; r < nl * natom; r += nt) {
          const int C = L[r / natom], D = r % natom;
          double vC[3] = {0, 0, 0}, vD[3] = {0, 0, 0};
          if (D != C)
            pair_terms(dist, u, C, D, false, vC, vD, nullptr, nullptr, nullptr);
          for (int k = 0; k < 3; ++k) {
            G[size_t(C) * n3 + 3 * D + k] = vD[k];
            V[3 * (size_t(C) * natom + D) + k] = vC[k];
          }
        }
        team.team_barrier();
        for (int r = tid; r < 3 * nl; r += nt) {
          const int C = L[r / 3], k = r % 3;
          double v = 0.0;
          for (int D = 0; D < natom; ++D)
            v += V[3 * (size_t(C) * natom + D) + k];
          G[size_t(C) * n3 + 3 * C + k] = v;
        }
        team.team_barrier();
        for (int i = tid; i < n3; i += nt) {
          double z = 0.0;
          for (int k = 0; k < nl; ++k)
            z += (P[L[k]] * invZ) * G[size_t(L[k]) * n3 + i];
          gZ[i] = z;
          gPA[i] = G[size_t(A) * n3 + i];
        }
        team.team_barrier();
        const double c1 = -ew, c2 = 2.0 * ew;
        auto rank1 = [&](int i, int j) {
          double v = c1 * (gPA[i] * gZ[j] + gZ[i] * gPA[j]) + c2 * gZ[i] * gZ[j];
          for (int l = 0; l < nl; ++l) {
            const double *gl = G + size_t(L[l]) * n3;
            v += kap[L[l]] * gl[i] * gl[j];
          }
          return v;
        };
        // a unit per pair Qa < Pa: the blocks (Pa, Qa) and (Qa, Pa), and its
        // parts of the diagonal blocks of Pa and Qa (Rd[Pa][Qa], Rd[Qa][Pa])
        for (int k = tid; k < nunit; k += nt) {
          int Pa = int((Kokkos::sqrt(8.0 * k + 1.0) + 1.0) * 0.5);
          while (Pa * (Pa - 1) / 2 > k)
            --Pa;
          while ((Pa + 1) * Pa / 2 <= k)
            ++Pa;
          const int Qa = k - Pa * (Pa - 1) / 2;
          double blk[9], blkT[9], dP[9] = {}, dQ[9] = {};
          for (int x = 0; x < 3; ++x)
            for (int y = 0; y < 3; ++y) {
              const double v = rank1(3 * Pa + x, 3 * Qa + y);
              blk[3 * x + y] = v;
              blkT[3 * y + x] = v;
            }
          double vC[3], vD[3], hCC[9], hDD[9], hCD[9];
          for (int o = 0; o < 2; ++o) {
            const int C = o == 0 ? Pa : Qa, D = o == 0 ? Qa : Pa;
            const double kc = kap[C];
            if (kc == 0.0)
              continue;
            pair_terms(dist, u, C, D, true, vC, vD, hCC, hDD, hCD);
            double *bCD = o == 0 ? blk : blkT, *bDC = o == 0 ? blkT : blk;
            double *dC = o == 0 ? dP : dQ, *dD = o == 0 ? dQ : dP;
            for (int x = 0; x < 3; ++x)
              for (int y = 0; y < 3; ++y) {
                const double c = kc * (hCD[3 * x + y] - vC[x] * vD[y]);
                bCD[3 * x + y] += c;
                bDC[3 * y + x] += c;
                dC[3 * x + y] += kc * (hCC[3 * x + y] - vC[x] * vC[y]);
                dD[3 * x + y] += kc * (hDD[3 * x + y] - vD[x] * vD[y]);
              }
          }
          double *rP = Rd + 9 * (size_t(Pa) * natom + Qa), *rQ = Rd + 9 * (size_t(Qa) * natom + Pa);
          for (int x = 0; x < 3; ++x)
            for (int y = 0; y < 3; ++y) {
              const int i = 3 * Pa + x, j = 3 * Qa + y;
              Ht[i + size_t(n3) * j] += blk[3 * x + y];
              Ht[j + size_t(n3) * i] += blkT[3 * y + x];
              rP[3 * x + y] = dP[3 * x + y];
              rQ[3 * x + y] = dQ[3 * x + y];
            }
        }
        team.team_barrier();
        // the diagonal blocks: their rank-1 terms and the pairs' parts
        for (int r = tid; r < 9 * natom; r += nt) {
          const int Pa = r / 9, x = (r % 9) / 3, y = r % 3;
          double v = rank1(3 * Pa + x, 3 * Pa + y);
          for (int D = 0; D < natom; ++D)
            if (D != Pa)
              v += Rd[9 * (size_t(Pa) * natom + D) + 3 * x + y];
          Ht[3 * Pa + x + size_t(n3) * (3 * Pa + y)] += v;
        }
      }
  }
};

} // namespace kint::detail

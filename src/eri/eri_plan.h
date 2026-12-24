#pragma once
// ERIPlan's state: the shell-pair classes, built by the backend-neutral plan
// (eri.cpp) and run by the host (eri_host.cpp) or device (eri_device.cpp)
// kernels.
#include "eri/eri_data.h"
#include "eri/eri_dev.h"
#include <kint/core/boys.h>
#include <kint/eri.h>
#include <vector>

namespace kint {

namespace detail {
// AO shells to l = 4; with a unit s function (aux shells) to max_l_aux.
inline constexpr int eri_max_l = 4;
constexpr int eri_class_index(int la, int lb) { return la * (la + 1) / 2 + lb; }
} // namespace detail

struct ERIPlan::Impl {
  Basis ao;
  bool unit_b{false};  // pairs (P, s0): every shell with a unit s function
  double fp32{0.0};    // device gradients: fp32 below this quartet bound
  double fp32_jk{0.0}; // device J and K: the same for their integrals
  std::vector<double> centers;
  std::vector<detail::EriClass> classes;        // by class_index
  mutable std::vector<detail::EriDevClass> dev; // by class_index, device builds
  mutable bool dev_etab_ready{false}, dev_etab_f32{false};
  struct KSide {
    Kokkos::View<int *, MemSpace> sh, off, ent;
    int nsh{0}, maxprim{0};
  };
  mutable std::vector<KSide> k_side;
  mutable Kokkos::View<double *, MemSpace> k_dsh, k_dsh_max;
  struct JSide {
    Kokkos::View<int *, MemSpace> owner;
    Kokkos::View<double *, MemSpace> rho, dmax, wacc;
    Kokkos::View<float *, MemSpace> rho_f;
  };
  mutable std::vector<JSide> j_side;
  Kokkos::View<int *, MemSpace> tuv; // device builds: Hermite (t, u, v) by index
  double qmax{0.0};
  size_t npairs{0};
  double omega2{0.0}; // erf(omega r) / r for omega2 = omega^2 > 0, else 1/r

  detail::EriLaunch base(const detail::EriClass &bra, const detail::EriClass &ket) const {
    detail::EriLaunch a{};
    a.bra = detail::EriClassView::of(bra);
    a.ket = detail::EriClassView::of(ket);
    a.same_class = &bra == &ket;
    a.pure = ao.pure();
    a.boys = BoysTable::instance().data.data();
    a.omega2 = omega2;
    a.first_bf = ao.first_bf().data();
    a.centers = centers.data();
    a.nbf = ao.nbf();
    return a;
  }

  // Pairs whose Schwarz bound is below schwarz_floor are dropped; unit_b:
  // the pairs (P, s0) of every shell with a unit s function instead.
  Impl(const Basis &basis, double schwarz_floor, bool unit_b, double omega = 0.0);

  // E tables of the B shells: Cartesian unit s functions when unit_b
  bool pure_b() const { return ao.pure() && !unit_b; }

  detail::EriDevArgs dev_args(const detail::EriDevClass &bra,
                              const detail::EriDevClass &ket) const {
    return dev_args(bra, *this, ket);
  }
  // with the ket's pairs from the plan kp (its own basis)
  detail::EriDevArgs dev_args(const detail::EriDevClass &bra, const Impl &kp,
                              const detail::EriDevClass &ket) const {
    detail::EriDevArgs a{};
    a.bsa = bra.sa.data();
    a.bsb = bra.sb.data();
    a.bpo = bra.prim_off.data();
    a.bQ = bra.Q.data();
    a.bprim = bra.prim.data();
    a.ksa = ket.sa.data();
    a.ksb = ket.sb.data();
    a.kpo = ket.prim_off.data();
    a.kQ = ket.Q.data();
    a.kprim = ket.prim.data();
    a.btab = bra.etab.data();
    a.ktab = ket.etab.data();
    a.bprim_f = bra.prim_f.data();
    a.kprim_f = ket.prim_f.data();
    a.btab_f = bra.etab_f.data();
    a.ktab_f = ket.etab_f.data();
    a.nbra = bra.npairs;
    a.nket = ket.npairs;
    a.omega2 = omega2;
    a.first_bf = ao.device().first_bf.data();
    a.kfirst_bf = kp.ao.device().first_bf.data();
    a.tuv = tuv.data();
    a.boys = BoysTable::instance().data.data();
    a.boys_f32 = BoysTable::instance().data_f32.data();
    a.pure = ao.pure();
    a.kpure = kp.ao.pure();
    a.nbf = ao.nbf();
    return a;
  }

  // Every class pair (bra >= ket) in turn.
  template <typename F> void each_quartet_class(F &&f) const {
    for (size_t x = 0; x < classes.size(); ++x)
      for (size_t y = 0; y <= x; ++y)
        if (classes[x].npos() && classes[y].npos())
          f(classes[x], classes[y]);
  }
};

namespace detail {
// The backend's part of the plan (eri_host.cpp or eri_device.cpp).
// Q[k] = max |(ab|ab)|^1/2 over the functions of each pair k of c.
void eri_schwarz(const ERIPlan::Impl &im, const EriClass &c, double *Q);
// Before the Schwarz bounds: the backend's own tables (device builds).
void eri_prepare(ERIPlan::Impl &im);
// Once the classes are final: their device copies (device builds).
void eri_upload(ERIPlan::Impl &im);
// The gradient over the quartets with Q_ab Q_cd >= cut (none when cut < 0),
// those below cut32 in fp32 where the backend has it; with energy, E too
// (device builds only).
Matrix eri_jk_gradient(const ERIPlan::Impl &im, const Matrix &DJ, const std::vector<Matrix> &DK,
                       double jf, double kf, double cut, double cut32, double *energy);
} // namespace detail

} // namespace kint

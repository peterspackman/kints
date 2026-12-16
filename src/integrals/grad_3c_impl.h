#pragma once
// The three-centre gradient job bodies, included only by the generated TUs.
#include "integrals/integral_plan.h"
#include "integrals/kernels_grad_3c.h"

namespace kint::detail {

template <int LC, int LA, int LB, bool TWO_C> struct Grad3cJobT final : Grad3cJob {
  Coulomb3cGradKernel<LA, LB, LC, TWO_C> k;
  explicit Grad3cJobT(Coulomb3cGradKernel<LA, LB, LC, TWO_C> kk) : k(std::move(kk)) {
    n = int64_t(k.pairs.extent(0)) * int64_t(k.chunks.extent(0));
    cost = LA + LB + LC;
  }
  void run(int64_t t) const override { k(t); }
};

template <int LC, int LA, int LB, bool TWO_C>
std::unique_ptr<Grad3cJob> make_grad_job(const Basis &ao, const Basis &aux, PairList pairs,
                                         const AuxChunks &chunks, const BoysTable &boys,
                                         const Grad3cLaunch &g) {
  return std::make_unique<Grad3cJobT<LC, LA, LB, TWO_C>>(Coulomb3cGradKernel<LA, LB, LC, TWO_C>{
      ao.device(), aux.device(), pairs, chunks, boys.data.data(), ao.pure(), aux.pure(), g});
}

template <int LC, int LA, int LB>
std::unique_ptr<Grad3cJob> coulomb_3c_grad_job(const Basis &ao, const Basis &aux, PairList pairs,
                                               const AuxChunks &chunks, const BoysTable &boys,
                                               const Grad3cLaunch &g) {
  return make_grad_job<LC, LA, LB, false>(ao, aux, pairs, chunks, boys, g);
}

template <int LQ, int LP>
std::unique_ptr<Grad3cJob> coulomb_2c_grad_job(const Basis &aux, PairList pairs,
                                               const AuxChunks &chunks, const BoysTable &boys,
                                               const Grad3cLaunch &g) {
  return make_grad_job<LQ, LP, 0, true>(aux, aux, pairs, chunks, boys, g);
}

} // namespace kint::detail

#define KINT_INSTANTIATE_COULOMB_2C_GRAD(LQ, LP)                                                   \
  template std::unique_ptr<Grad3cJob> coulomb_2c_grad_job<LQ, LP>(                                 \
      const Basis &, PairList, const AuxChunks &, const BoysTable &, const Grad3cLaunch &);
#define KINT_INSTANTIATE_COULOMB_3C_GRAD(LC, LA, LB)                                               \
  template std::unique_ptr<Grad3cJob> coulomb_3c_grad_job<LC, LA, LB>(                             \
      const Basis &, const Basis &, PairList, const AuxChunks &, const BoysTable &,                \
      const Grad3cLaunch &);

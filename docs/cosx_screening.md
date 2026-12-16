# COSX screening with a bounded error

`COSXOptions::tolerance` (host `Options::cosx_tolerance`, default 1e-6)
bounds the Frobenius norm of the change in K from the work a build skips.
The bound is rigorous and holds whatever the grid, its batching or the
system size. The worst-case bounds are loose: the error measured is
typically 1e-4 to 1e-3 of the tolerance.

## The pair bound

For each shell pair, an envelope bounds |V_ab(C)| for every function pair
at any point C: near the pair, inside it or far from it, with no truncated
series. The construction is in `pair_bound` in `src/cosx/cosx.cpp`:

- A primitive pair's product is e^(-μR²) e^(-p s²) |r−A|^la |r−B|^lb,
  with s = |r − P|. Bounding |r−A| ≤ s + |PA| and |r−B| ≤ s + |PB| gives
  a polynomial Σ c_k s^k, and
  s^k e^(-p s²) ≤ (k / (2p(1−θ)e))^(k/2) e^(-θ p s²).
  So the product is bounded by s Gaussians of exponent θp about P, keeping
  the exact e^(-μR²).
- The angular factor of a shell is max_f Σ_c |T_fc| over its functions'
  Cartesian expansions.
- The primitive pairs merge into one envelope:
  M F_0(q_min max(0, d − spread)²), where d is the distance from the most
  diffuse primitive pair's centre.
- Two θ (0.5 and 0.9) are kept, and the smaller of the two bounds is used.

The test "COSX envelope bounds every potential integral" checks the bound
against libcint's |V_ab(C)| for every class up to g, including diffuse
shells. It also reports the bound's tightness: a median ratio of 8 for
Cartesian and 22 for pure functions.

## The error of a build

Skipping item i = (pair ab, batch B) changes G over the batch's rows by at
most

    c_i = V̄_i sqrt(nfa nfb) (‖F_a‖_B + ‖F_b‖_B)

(one term when a = b), where V̄_i is the envelope bound at the batch's
sphere and ‖·‖_B is the 2-norm of F over the batch's points and the
shell's functions. A batch's skipped items add to at most Σ c_i. Different
batches occupy different rows of δG, so their contributions are
orthogonal, and K = sym(Xᵀ G) gives

    ‖δK‖_F ≤ ‖X‖₂ sqrt(Σ_B (Σ_{i ∈ B skipped} c_i)²).

‖X‖₂² ≤ max_μ Σ_ν |S_num,μν| (Gershgorin). S_num is computed once per
plan, and it is the same matrix the overlap fit uses.

## Selection

For each chunk of batches:

1. Make the shells' F norms per batch.
2. Accumulate each batch's histogram of c_i: 32 bins of factor 4. Each
   thread fills its own row in team scratch, and the rows are summed in a
   fixed order, so there are no atomics.
3. q(k) = Σ_B (Σ_{j ≤ k} h_B[j])² for every k.
4. Keep the largest k with q(k) inside the chunk's share of
   (tolerance / ‖X‖₂)². A chunk's share is proportional to its points, plus
   whatever earlier chunks left unused.
5. The ESP kernels skip items whose bin is ≤ k. They recompute c_i with the
   same arithmetic, so their classification matches the histogram's.

An incremental (ΔD) build has its own error within the tolerance, so n of
them add to at most n times the tolerance.

The gradient keeps the charge × max|F| screen with an absolute threshold.
A derivative envelope (l + 1 on each side) would bound the derivative
integrals' share, but the screened G and Gu also reach the gradient through
the overlap-fit projector (S_num⁻¹) and the partition-weight derivatives,
whose norms would make an end-to-end bound loose by orders of magnitude.
It is also not worth much: screening saves at most ~20% of the gradient
(RTX 4080, paxlovid def2-SVP, grid level 3, fp32 integrals):

| threshold | gradient | max error (Eh/bohr) |
|---|---|---|
| 1e-13 | 1834 ms | 1.2e-9 |
| 1e-12 | 1743 ms | 1.3e-8 |
| 1e-11 | 1644 ms | 9.3e-8 |
| 1e-10 | 1536 ms | 1.2e-6 |
| 1e-9 | 1417 ms | 9.9e-6 |

so the threshold stays tight (occ passes 1e-12 / |kf|).

## Measured

RTX 4080, paxlovid def2-SVP, random density, fp32 integrals, against an
absolute screen (charge × max|F| < f_threshold √w per item).

| grid level | screen | ‖δK‖_F measured | evaluated | K |
|---|---|---|---|---|
| 1 | absolute, f 1e-10 | 7.1e-8 | 66% | 66 ms |
| 1 | bounded, tol 1e-5 | 2.6e-9 | 73% | 72 ms |
| 3 | absolute, f 1e-11 | 7.7e-9 | 72% | 342 ms |
| 3 | bounded, tol 1e-5 | 3.8e-9 | 71% | 341 ms |

At equal measured error the cost is the same. The difference is that the
error has a guaranteed bound.

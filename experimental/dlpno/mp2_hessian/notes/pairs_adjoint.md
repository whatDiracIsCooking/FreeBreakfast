# pairs_adjoint — the pair stage's adjoint to first order

`src/pairs_adjoint.rs`, checked by `tests/pairs_adjoint.rs` (#6115). The
method is `../../README.md`, "The Hessian", "The reverse tangents"; what is
differentiated is `../../mp2_gradient/notes/pairs.md`'s `pairs_adjoint`.

`pairs_adjoint_tangent(frozen, inputs, stage, inputs_v, stage_v)`, `stage_v`
being `pair_stage_tangent`'s, takes the gradient's steps in its order. Each
pair redoes the gradient's own step and then its tangent, since every product
rule reads both:

    partials_tangent                                 K̄^v, f̄^v, S̄^v, F̄^v of the PNOs
    here                                             Q̄^v, and the overlaps' S̄̃^v
    exchange_, correction_, absorb_fock_tangent      d̄^v, k̄^v, φ̄^v
    subspace_tangent, density_tangent                D̄^v, and its k̄^v, φ̄^v, F̄^v
    here                                             T̄_D^v
    invariant_domain_adjoint_tangent                 S̄̃^v, F̄̃^v
    here, exchange_block_adjoint_tangent             K̄^v; B̄^v, V̄^v

The maps written here are the product rule over the gradient's:

    Y^v = Σ_q [Q^{q,v} (S̄^{pq}ᵀ + S̄^{qp}) + Q^q (S̄^{pq}ᵀ + S̄^{qp})^v],
    Q̄^v = S̃^v Y + S̃ Y^v,   S̄̃^v += ½ Σ_p (Q^p Yᵀ)^v,
    T̄_D^v = (Q̄ dᵀ + K T_D k̄ᵀ + Kᵀ T_D k̄)^v,   K̄^v = (T_D k̄ T_Dᵀ)^v.

The result has `PairsAdjoint`'s fields, `fit`, `paos` and `fock`, and owns
them. It is summed a thread at a time, as the gradient's is.

## The guards

Two antisymmetric parts are zero for an energy and errors naming the pair
above `ASYMMETRY`, 1e-6: of `(dᵀ d̄)^v` over the kept PNOs, and of the
domain's `(Tᵀ M)^v`. Each is relative to the largest of **the tangent's own
two terms and the gradient's** `dᵀ d̄`, or the two terms of `Tᵀ M`.

The gradient's terms are there for the directions the energy does not see.
Along a translation every input's tangent is rounding; the first-order
solve, whose right-hand side is below its tolerance, returns `T^v = 0`; and
the antisymmetric part is as large as the terms: 0.85 and 0.47 of them,
where the result is 3e-12 of the gradient's adjoint. An antisymmetric part
of 1e-6 of the gradient's term is an error of `H v` of that size for a unit
v, whatever the tangent's own size, so it is the scale there. It loosens an
ordinary direction's guard where the gradient's terms are the larger: the
largest part over the pairs reads 1 to 30 times smaller than over the
tangent's terms alone, on h2o_dimer and butane at the defaults. Amplitudes left at 1e-5 are still refused in every one of the five
directions, at 2.7e-6 to 3.8e-5; converged ones leave at most 8.3e-12.

## Diagnostics

Per pair: `occupation_gap`, `n_a − n_x`; `response`, the Frobenius norm of
what `subspace`'s tangent adds to `k̄^v` over the domain's PAOs; and the two
asymmetries. A step that drops the response, `without_subspace`, is hidden
from the documentation and exists for the tests.

## What the tests show

The harness's reference points, one seeded direction in each of the five
inputs alone. The four-point difference of `pairs_adjoint` over displaced
inputs, the steps `notes/pair_stage.md`'s, the error over the output's
largest element, the worst of the directions, bar 1e-6. Under the
reference's `S̃` in every PAO index (`B̄ S̃` of a slab, `S̃ A S̃` of `S̄̃` and
`F̄̃`):

| Point | slabs | `S̄̃` | `F̄̃` | `F̄_ij` | metric | without `subspace` |
|---|---|---|---|---|---|---|
| h2o, zero | 3.2e-9 | 6.4e-11 | 8.1e-11 | 1.0e-10 | 3.9e-9 | 3.9e-9 |
| h2o, defaults (nothing dropped) | 3.2e-9 | 6.4e-11 | 8.1e-11 | 1.0e-10 | 3.9e-9 | 3.9e-9 |
| h2o_dimer, zero | 6.3e-9 | 2.2e-10 | 2.1e-10 | 2.3e-10 | 1.4e-8 | 1.4e-8 |
| h2o_dimer, defaults | 1.5e-8 | 1.3e-9 | 7.9e-10 | 2.6e-9 | 2.1e-8 | 1.9e-3 to 4.4e-1 |
| butane, defaults | 1.9e-7 | 2.1e-8 | 2.6e-8 | 1.0e-8 | 5.9e-8 | 1.2e-2 to 3.5e-1 |

As they are, element by element:

| Point | slabs | `S̄̃` | `F̄̃` |
|---|---|---|---|
| h2o, either | 3.4e-9 | 3.4e-11 | 2.5e-11 |
| h2o_dimer, zero | 6.1e-9 | 1.3e-10 | 1.4e-10 |
| h2o_dimer, defaults | 1.9e-8 | 4.0e-8 | 2.0e-9 |
| butane, defaults | 9.3e-5 | 3.0e-5 | 1.8e-5 |

Butane misses the bar bare, and is not held to it. `T_D` reaches `s^{-½}`,
over a thousand, along a domain's near-null combinations; `S̄̃` and `F̄̃`
carry it twice and a slab once, with the displaced points' rounding over an
occupation gap of 1e-9 and over the step. At three times the steps the slabs
still err by 7.0e-5 bare. `S̃ T_D` is at most one. What S̃ removes is what no
`P̃ᵀ X P̃` pairs with; the other four points are held to the bar both ways.

`⟨a, H b⟩ = ⟨b, H a⟩`, a and b each moving every input, two pairs a case:
3.4e-14 relative at worst, bar 1e-7.

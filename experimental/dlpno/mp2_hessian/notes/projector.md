# projector — the redundant PAOs to first order, and their adjoint's tangent

`src/projector.rs`, checked by `tests/projector.rs` (#6100). The method is
`../../README.md`, "The Hessian"; what is differentiated is
`../../mp2/notes/pao.md`'s `Paos::from_fock` and
`../../mp2_gradient/notes/pao.md`'s `projector_adjoint`.

## The surface

- `projector_tangent(paos, s, c_occ, f_ao, inputs_v)`, from a
  `ReferenceTangent { c_occ, s, f_ao }`, borrowed, to a `PaosTangent`:
  `P̃^v`, `S̃^v`, `F̃^v`, and per PAO the normalization `N_μ` and its relative
  change `(N^v/N)_μ`.
- `projector_adjoint_tangent(paos, s, c_occ, f_ao, inputs_v, paos_v, bar,
  bar_v, out_v)`: the adjoint's arguments, `projector_tangent`'s result, and
  `P̄̃`, `S̄̃`, `F̄̃` with their derivatives. It accumulates into a
  `ReferenceAdjoint` of its own, the core's columns before the valence's.

## The equations

C the occupied orbitals, `P₀ = 1 − C (S C)ᵀ`, `p_μ = N_μ p₀_μ`. Forwards:

    P₀^v = −[C^v (S C)ᵀ + C (S C)^vᵀ],   (S C)^v = S^v C + S C^v,
    q_μ = N_μ p₀_μ^v,   ν_μ = (N^v/N)_μ = −(p_μᵀ S q_μ + ½ p_μᵀ S^v p_μ),
    p_μ^v = q_μ + ν_μ p_μ,

`S̃^v` and `F̃^v` the product rule of `P̃ᵀ M P̃`. Backwards, with P̄ the whole
adjoint of P̃ (`P̄̃ + 2 S P̃ S̄̃ + 2 F_ao P̃ F̄̃`, the two symmetrized) and `P̄^v`
the product rule, for each column

    g = p̄ᵀ p,                 g^v = p̄^vᵀ p + p̄ᵀ p^v,
    p̄₀ = N (p̄ − g S p),       p̄₀^v = ν p̄₀ + N [p̄^v − g^v S p − g (S p)^v],

and then the product rule over the sums that are left:

    S̄ −= ½ Σ_μ g_μ p_μ p_μᵀ + sym[C (P̄₀ᵀ C)ᵀ],
    C̄ −= P̄₀ S C + S P̄₀ᵀ C.

## Decisions

- **C is not assumed orthonormal in S**, as neither function differentiated
  does; so nothing here asks `C^v` and `S^v` to keep it so.
- **N and ν are returned** by the forward tangent. They are the one
  intermediate the backward tangent needs that `P̃`, `S̃` and `F̃` do not
  hold; `g` belongs to the adjoint and is formed there.
- **`bar`'s and `bar_v`'s overlap and Fock need not be symmetric**, as
  `projector_adjoint`'s need not; what is added for S and `F_ao` is.

## What the tests show

40 seeded projectors a test, `../../mp2_gradient/tests/pao.rs`'s: n in
3..20 with 1 to n − 1 occupied, `S = A Aᵀ + 1`, C uniform in ±1. All three
arguments move at once, each along its own unit direction, and for the
adjoint `P̄̃`, `S̄̃`, `F̄̃` as well. Two-point difference at step 1e-4, the
largest elementwise error over the tangent's largest element, bar 1e-6:

| h | `P̃^v` | `S̃^v` | `F̃^v` | `C̄_occ^v` | `S̄^v` | `F̄_ao^v` |
|---|---|---|---|---|---|---|
| 1e-2 | 6.0e-4 | 6.6e-4 | 1.8e-3 | 3.3e-3 | 3.6e-3 | 7.2e-4 |
| 1e-3 | 6.0e-6 | 6.6e-6 | 1.8e-5 | 3.3e-5 | 3.6e-5 | 7.2e-6 |
| **1e-4** | 6.0e-8 | 6.6e-8 | 1.8e-7 | 3.3e-7 | 3.6e-7 | 7.2e-8 |
| 1e-5 | 6.1e-10 | 1.9e-9 | 1.8e-9 | 3.3e-9 | 3.6e-9 | 7.1e-10 |

h² throughout: the error is the difference's. The pairing of the first
function with `projector_adjoint` holds to 3.3e-15 (bar 1e-11), and the
Hessian-vector product of a seeded linear functional of `(P̃, S̃, F̃)` through
the second is symmetric to 2.4e-15 (bar 1e-10), each relative to the largest
of its terms.

# pno — a pair's PNO stage to first order

`src/pno.rs`, checked by `tests/pno.rs` (#6097). The method is
`../../README.md`, "The Hessian", "The frames" and "The forward tangents";
the forward functions are `../../mp2/notes/pno.md`'s and the adjoints
`../../mp2_gradient/notes/pno.md`'s, whose `Input` this takes.

## The pieces

A `PnoInputTangent` is the `Input`'s derivative along v: `k^v`, `φ^v`,
`F_ii^v`, `F_jj^v`. `φ^v` is the whole symmetric PAO Fock block's.

- `amplitudes_tangent`: `t^v` from the first-order equation, `D^v` from
  `D = T̃ᵀ t + T̃ tᵀ`, the map `t → T̃` being linear. It returns t and D too.
- `pnos_tangent`: `d^v = X θ W`, `θ_xa = u_xᵀ D^v u_a / (n_a − n_x)`, then
  `f^v = d^vᵀ φ d + dᵀ φ^v d + dᵀ φ d^v` and `(dᵀ k d)^v`.
- `correction_tangent`: `ΔE_PNO`'s derivative.

In the pair stage, for one pair: the domain's `φ^v` and `(T_Dᵀ K T_D)^v`
with `F_ii^v`, `F_jj^v` make the `PnoInputTangent`; the three functions in
order; then `Q^v = T_D^v d + T_D d^v`, and `PnosTangent`'s `fock` and
`exchange` are the residual equations' `f^v` and `K^v`.

## Decisions

- **The kept PNOs do not turn among themselves**: `dᵀ d^v = 0`. Then `f^v`
  is a whole matrix, where the forward code rediagonalizes, and no PNO
  energy gap is met. `d^v` is therefore not `Pnos::at_count`'s derivative
  column by column, and only `d dᵀ`, `d f dᵀ` and the like are comparable.
- **`pnos_tangent` returns the eigendecomposition**, as a `Cut` (the
  occupations, X and U, W and θ): the forward stage stores none, and
  `subspace`'s tangent divides by the same gaps again. It is none when
  nothing is dropped or nothing kept, where `d^v = 0`.
- **`pnos_tangent` takes D and `D^v` as arguments** instead of forming them,
  so the space's response can be checked alone at a planted gap.
- **`correction_tangent` pairs `../mp2_gradient`'s `pno::correction`** with
  the tangents, `f̄` with the whole `f^v`: the partials are not written a
  second time, and no `t^v` enters.
- **A gap at or below 1e-10 of the largest occupation is
  `Error::numerical`** naming the pair and both occupations, as the
  gradient's `subspace` has it.

## What the tests show

100 seeded cases a test, n in 5..=20, one in four diagonal, every input
moving at once along its own unit direction, five-point difference at step
1e-4; the largest elementwise error over the tangent's largest element, bar
1e-6. Worst:

| Check | `t` | D | `d dᵀ` | `d f dᵀ` | `d (dᵀ k d) dᵀ` | `ΔE_PNO` |
|---|---|---|---|---|---|---|
| `amplitudes_tangent` | 7.1e-11 | 1.6e-10 | | | | |
| `pnos_tangent`, a planted gap of 1e-2 | | | 1.4e-8 | 2.3e-8 | 1.7e-8 | |
| a whole pair, D following its inputs | | | 8.6e-11 | 2.3e-9 | 6.9e-11 | 6.9e-10 |

`dᵀ d^v` is at most 2.2e-15 of `d^v`. The planted cases include exactly equal
occupations inside the kept and inside the dropped set, and exactly equal
PAO energies; the whole pairs include counts of zero and of n.

**The stencil.** The planted cases' error is the stencil's truncation, a
factor of 16 per halving down to the rounding, so a wrong term would stay:

| h | 4e-4 | 2e-4 | 1e-4 | 5e-5 | 2.5e-5 | 1e-5 |
|---|---|---|---|---|---|---|
| `d dᵀ` | 3.7e-6 | 2.3e-7 | 1.4e-8 | 9.5e-10 | 9.4e-10 | 2.6e-9 |
| `d f dᵀ` | 5.9e-6 | 3.6e-7 | 2.3e-8 | 1.4e-9 | 1.1e-9 | 3.1e-9 |

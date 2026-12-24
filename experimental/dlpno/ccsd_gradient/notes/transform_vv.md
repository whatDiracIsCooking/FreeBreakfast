# transform_vv — `(μ̃ ν̃|K)` and `(i j|K)`, backwards

`src/transform_vv.rs`, checked by `tests/transform_vv.rs` (#6204). It reverses
`../../ccsd/src/transform_vv.rs` (`../../ccsd/notes/transform_vv.md`, whose maps
and cuts these are), in the way of `../../mp2_gradient/notes/transform.md`; the
equations are `../../README.md`, "The CCSD gradient", "The two new
transformations".

One aux shell at a time, with `C^K` either set's coefficients, zero where a map
cuts, and `X̄^K` its adjoint as a full symmetric matrix:

    bar += 2 I_K C^K X̄^K     where the map keeps the coefficient
    Γ_K  = Σ_sets C^K X̄^K C^Kᵀ

A packed off-diagonal element holds both orders, so each place of `X̄^K` takes
half of it. Both indices are one coefficient matrix, whence the 2.

## The surface

- `LikeInputs { eri, basis, aux, c, paos, maps }`: `transform_like`'s six
  arguments.
- `transform_like_adjoint(at, sets_bar, out)`: `sets_bar` is a `PairIntegrals`,
  `blocks::SourceAdjoint::like` as it stands; `out` is
  `mp2_gradient::transform::TransformAdjoint`, added to. One buffer of each kind
  serves this and `transform_adjoint`, in either order.

## Decisions

- **Both sets in one pass**, from the one block of integrals a shell that the
  forward reads, and one `Γ_K` for the two.
- **Γ_K is symmetric here**, unlike `(i μ̃|K)`'s, so a packed row is read from
  one triangle, twice its value off the diagonal.
- **Batches of 16 shells**, a task a shell and then one a row of Γ, as
  `mp2_gradient::transform`: no copy of Γ a thread, and no bit depends on the
  thread count.

## Results

h2o_dimer (48 AOs), seeded coefficients, integrals (a stored tensor), sets'
adjoint and directions. Four-point stencil at a step of 1/8, the error over
`Σ |x̄ v|`, bar 1e-10:

| Maps | P̃̄ | C̄ | Γ |
|---|---|---|---|
| defaults, which cut nothing here | 1.6e-17 | 2.9e-16 | 6.6e-17 |
| looser, the diagonal pairs alone | 1.2e-16 | 3.6e-16 | 4.2e-18 |
| the same with `L(K→ν)` thinned | 2.2e-18 | 3.5e-16 | 1.5e-16 |

The looser cutoffs keep 34 to 46% of every map but `L(K→ν)`, which the PAOs'
tails leave whole on so small a molecule; the third row takes a seeded third of
the AOs out of it. What the maps leave out is exactly zero, asserted.

At zero thresholds, against the dense formula over every AO, relative to each
output's largest element, bar 1e-12: P̃̄ 1.4e-15, C̄ 5.5e-16, Γ 4.4e-16.

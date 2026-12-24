# domain — a fixed-rank domain's quasi-canonical PAOs to first order

`src/domain.rs`, checked by `tests/domain.rs` (#6099). The method is
`../../README.md`, "The Hessian", "The frames"; the forward is
`../../mp2/notes/pao.md`'s and its adjoint `../../mp2_gradient/notes/pao.md`'s.

## The equations

`S̃_D = V s Vᵀ`, k the m kept and x the dropped eigenvectors, `T = V_k R`,
`φ = Tᵀ F̃_D T`, which is `diag(ε)` at the reference:

    η_xk = (V_xᵀ S̃_D^v V_k)_xk / (s_k − s_x),
    T^v = −½ T (Tᵀ S̃_D^v T) + V_x η R,
    φ^v = T^vᵀ F̃_D T + Tᵀ F̃_D^v T + Tᵀ F̃_D T^v.

It is `../../mp2_gradient/notes/pao.md`'s `dT` with its free rotation Ω zero.
The first term keeps `Tᵀ S̃_D T = 1`; in V's terms `R^v = −½ R (Tᵀ S̃_D^v T)`.
The forward's Löwdin step is the identity in exact arithmetic and is not
differentiated.

## Decisions

- **No rotation inside the span** (Ω = 0): `φ^v` is whole, and neither an
  energy gap nor a gap between two kept overlap eigenvalues is met. `T^v` is
  therefore not `Paos::domain_at_rank`'s derivative column by column; only
  `T Tᵀ`, `T φ Tᵀ` and the like are comparable.
- **`domain_tangent` takes `[S̃^v, F̃^v]`** over all the redundant PAOs, as the
  forward reads `Paos`, and gathers the domain's block.
- **It returns the eigendecomposition**, as a `Span` (s, V, R and η), and
  `metric = Tᵀ S̃_D^v T`: the adjoint's tangent divides by the same gaps
  again. No span when nothing is dropped or nothing kept.
- **A gap across the rank at or below 1e-12 of the largest eigenvalue is
  `Error::numerical`** naming the domain's atoms, as in the gradient.

## What the tests show

100 seeded domains a test, overlap eigenvalues from 1 to 1e-3 kept and the
largest dropped 1e-4 below, one domain in six with nothing dropped; S̃ and F̃
moving at once along unit directions; two-point difference at step 1e-8, the
largest elementwise error over the tangent's largest element, bar 1e-5:

| Energies | `T Tᵀ` | `T φ Tᵀ` | `(Tᵀ S̃ T)^v` |
|---|---|---|---|
| separated | 3.0e-7 | 3.1e-7 | 6.8e-16 |
| in exact pairs | 5.9e-7 | 3.5e-7 | 3.4e-16 |

`(Tᵀ S̃ T)^v`, zero in exact arithmetic, is over the largest element of
`|T^v|ᵀ |S̃| |T|`, the size of what cancels in it, and its bar is 1e-12.
`V_xᵀ S̃ T`, zero too, is left at rounding and multiplied by `η R`, which
holds `1 / (s_k − s_x)`: over the largest element of `Tᵀ S̃^v T` alone, which
holds no gap, the same numbers read 1.2e-12 and 5.5e-12.

**The stencil.** The error falls as h² until the forward's rounding, over
the step, meets it (the worse of the two tests):

| h | 1e-5 | 1e-6 | 1e-7 | 1e-8 | 1e-9 |
|---|---|---|---|---|---|
| `T Tᵀ` | 1.7e-3 | 1.7e-5 | 1.7e-7 | 5.9e-7 | 3.5e-6 |
| `T φ Tᵀ` | 2.7e-3 | 2.7e-5 | 2.7e-7 | 3.5e-7 | 5.2e-6 |

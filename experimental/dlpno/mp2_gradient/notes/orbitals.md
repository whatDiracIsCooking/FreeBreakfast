# orbitals — the orbital stage backwards, and the whole reverse pass (#5763)

`src/orbitals.rs`, checked by `tests/orbitals.rs`. It reverses
`frozen::orbital_stage` (`frozen.md`), and composes it with `pairs`' reverse
of the pair stage (`pairs.md`) into the reverse of `frozen::frozen_energy`.

## The surface

- `orbitals_adjoint(frozen, integrals, orbitals, stage, fit, paos, F̄_ij)`:
  from the adjoints of `stage.inputs`, `fit` the slabs' and the metric's
  (`local_fit::FitAdjoint`) and `paos` `S̃̄` and `F̃̄` (`pao::PaosAdjoint`),
  the pair stage's own accumulators, taken by value.
- `FrozenAdjoint { c_core, c_val, f_ao, overlap, dipoles, gamma, metric }`:
  the adjoints of everything the frozen energy is a function of.

- `frozen_adjoint(frozen, integrals, orbitals, tolerance, response) ->
  ReversePass { energy, adjoint, diagnostics }`: the two stages forwards,
  then `pairs_adjoint` with `response`, then `orbitals_adjoint`.
  `diagnostics` is the pair stage's, one per pair. A caller that times the
  stages apart, or keeps the forward's intermediates, calls the four itself.

## The order

The forward's, reversed, each step one module's adjoint:

1. `transform_adjoint`: the slabs' to `C̄_loc`, `P̃̄` and Γ.
2. `projector_adjoint`: `P̃̄`, `S̃̄`, `F̃̄` to `C̄_occ`, `S̄` and `F̄_ao`.
   `C̄_occ` is then split at the core.
3. `localize_adjoint`: `C̄_loc` and `F̄_ij` to `C̄_val`, `F̄_ao` and the
   dipoles', added to what step 2 left.

The metric's passes through. The localization's start, built from `C_val`
and S, has no adjoint (`localize.md`, "Decided").

## The whole pass

`frozen_adjoint` along one seeded unit direction in each argument at fixed
geometry, C not kept orthonormal, `F_ao` symmetric, against the four-point
difference `(4 D(h) − D(2h)) / 3` of the frozen energy, both residuals at
1e-13. Relative to the derivative, bar 1e-6:

| Case | `C_core`, h = 1e-7 | `C_val`, 1e-6 | `F_ao`, 1e-4 |
|---|---|---|---|
| h2o, both threshold sets | 8.9e-9 | 5.1e-10 | 1.5e-10 |
| h2o_dimer, zero thresholds | 5.1e-10 | 2.4e-9 | 2.2e-10 |
| h2o_dimer, defaults | 7.7e-10 | 3.1e-9 | 1.9e-10 |
| butane, defaults | 1.2e-8 | 2.6e-8 | 7.7e-10 |

**The steps** (`frozen.md`, "Differencing it"), butane, central then
four-point:

| h | `C_core` | `C_val` |
|---|---|---|
| 1e-6 | 1.4e-3, 3.2e-6 | 8.2e-6, 1.4e-8 |
| 3e-7 | 1.2e-4, 2.9e-8 | 7.3e-7, 8.9e-9 |
| 1e-7 | 1.4e-5, 1.1e-9 | 1.0e-7, 1.6e-8 |

**The integrals' adjoints by scaling.** At fixed maps the energy is
quadratic in the exchange integrals and so, exactly: of fourth degree in
`(μν|K)`, of degree −2 in the metric, −1 in `F_ao`, 0 in the dipoles.
Euler's theorem then gives each adjoint's contraction with its own
integral, `Σ Γ (μν|K) = 4 E`, `⟨V̄, V⟩ = −2 E`, `⟨F̄_ao, F_ao⟩ = −E`,
`⟨M̄, M⟩ = 0`, with no difference taken: 4.9e-13 of E at worst, bar 1e-9.
The geometry's check is `explicit`'s.

## The stage alone

The dot-product test at seeded weights over every element of the stage's
result, `P̃` included; error relative to the argument's adjoint's largest
element, bar 1e-6 (Γ: relative to `Σ Γ (μν|K)`, exact, bar 1e-10):

| Case | `C_core` | `C_val` | `F_ao` | S | dipoles | Γ |
|---|---|---|---|---|---|---|
| h2o, zero thresholds | 2.9e-9 | 1.2e-11 | 2.2e-15 | 1.9e-12 | 4.8e-10 | 3.2e-15 |
| h2o_dimer, defaults | 1.4e-9 | 2.7e-12 | 1.6e-15 | 4.0e-12 | 1.7e-10 | 1.8e-14 |
| butane, defaults | 6.5e-12 | 1.5e-12 | 4.8e-15 | 3.0e-12 | 5.2e-10 | 2.7e-13 |

(The dimer at zero thresholds gives the same numbers: its stage's maps are
full at either set.)

**The steps.** Relative to the directional derivative itself, h2o_dimer at
the defaults, central then four-point `(4 D(h) − D(2h)) / 3`:

| h | `C_core` | `C_val` | S | dipoles |
|---|---|---|---|---|
| 1e-3 | 1.6e-1, 8.6e-2 | 7.3e-3, 2.6e-4 | 1.3e-3, 1.1e-5 | 1.9e-9, 2.5e-9 |
| 1e-4 | 2.1e-3, 2.6e-5 | 7.4e-5, 2.8e-8 | 1.3e-5, 1.1e-9 | 3.1e-8, 3.8e-8 |
| 1e-5 | 2.1e-5, 2.7e-9 | 7.4e-7, 5.0e-11 | 1.3e-7, 4.2e-11 | 3.9e-7, 4.9e-7 |
| 1e-6 | 2.1e-7, 2.3e-11 | 8.4e-9, 1.3e-9 | 1.5e-9, 2.9e-10 | 5.2e-6, 6.4e-6 |

The first three fall as h² and h⁴ from a radius of about 1e-3, the
projected norm of a 1s PAO (`frozen.md`, "Differencing it"); the dipoles
rise as 1/h, the 1e-12 rad the localization stops at. The stage is linear
in `F_ao`.

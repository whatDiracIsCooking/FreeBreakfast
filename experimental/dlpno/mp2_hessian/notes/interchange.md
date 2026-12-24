# interchange — the whole matrix without the first-order multipliers

`src/interchange.rs`, checked by `tests/interchange.rs` (#6119). The method
is `../../README.md`, "The Hessian", "The solves of one direction"; the
matrix it is held to is `hessian.md`'s.

## The surface

- `interchange(&HessianReference) -> InterchangedHessian`: the matrix, a
  `Hessian` as `Hessian::at` returns it, the orbital equations solved, the
  wall time by stage.
- `relax_right_hand_side` (`src/relax.rs`), `StageAdjoint::right_hand_side`
  (`src/orbitals_adjoint.rs`) and `localize_adjoint_right_hand_side`
  (`src/localize_adjoint.rs`): the reverse tangents stopped before their
  solve. Each gives the result with the multipliers' first-order part left
  out, and the right-hand side `r^y`.
- `ScfReference::solves()`: the response equations solved with that
  reference, counted where they are solved.

## The equations

Along y the multipliers solve `H z^y = r^y`; along x the orbitals solve
`H U^x = B^x`, H the same symmetric operator. Everything of `H_xy` linear in
`z^y` sums to

```text
⟨z^y, B^x⟩ = ⟨H⁻¹ r^y, B^x⟩ = ⟨r^y, H⁻¹ B^x⟩ = ⟨r^y, U_vo^x⟩.
```

The Boys condition is the same with another sign. The LMOs' turn solves
`H_loc κ^x = −4 Q^x`, `4 Q^x` the condition's derivative along x at fixed U,
so

```text
⟨z_loc^y, 4 Q^x⟩ = −⟨r_loc^y, κ^x⟩,

H_xy = H_xy[z^y = z_loc^y = 0] + ⟨r^y, U_vo^x⟩ − ⟨r_loc^y, κ^x⟩.
```

`r^y` is itself formed without `z_loc^y`'s share. Nothing is lost: κ^x is
the turn at x's whole first-order `C_val`, coupled-perturbed part included,
so the last term already holds what `z_loc^y` would have sent through the
orbitals.

The result is `docs/mp2_hessian.md`'s 2n+1 form, reached by differentiating
the gradient's code backwards.

## Decisions

- **The core-valence multipliers stay**: they are a division by a gap.
- **Both sides are held, and the products come last**, `6N` vectors of
  `nvir × nocc + n(n−1)/2` numbers, 1.2 MB on butane. Forming every `U^x`
  and `κ^x` in a pass of its own holds `3N` but forms each coordinate's
  integral derivatives twice, or keeps them.
- **The count is on the reference**, not a static, so that tests in one
  process do not count each other's.

## What the tests show

On `h2o_dimer`, both forms unsymmetrized, hartree/bohr² (the largest element
is 3.1e-2):

| | Bar | Defaults | Zero thresholds |
|---|---|---|---|
| the two forms apart | 1e-8 | 7.7e-12 | 1.4e-11 |
| asymmetry | 1e-7 | 3.2e-12 | 3.2e-12 |
| asymmetry of the columns' form | | 9.2e-12 | 9.8e-12 |
| orbital solves, of the columns' form | `3N`, `6N` | 18, 36 | 18, 36 |

Without `⟨r^y, U_vo^x⟩` the two are 1.8e-2 apart, without `⟨r_loc^y, κ^x⟩`
3.8e-4.

On `h2o`, what a solve adds to each reverse tangent, contracted with what
moves along another direction, is its right-hand side against that
direction's `U` or κ: to 3.3e-12 and 7e-16 of the largest term (bar 1e-8).

At the default thresholds, a release build, 4 threads on a 4-core host with
nothing else running, the reference point left out, one run of each form, the
columns' first:

| Stage, s | `h2o_dimer`, columns | interchanged | `butane`, columns | interchanged |
|---|---|---|---|---|
| integrals | 0.4 | 0.4 | 4.6 | 3.8 |
| orbital response | 0.5 | 0.5 | 24.4 | 19.8 |
| orbital stage | 3.2 | 3.4 | 78.9 | 69.0 |
| pair stage | 0.8 | 0.9 | 27.5 | 24.2 |
| pair stage backwards | 0.5 | 0.5 | 23.2 | 19.3 |
| orbital stage backwards | 5.1 | 5.4 | 126.6 | 110.5 |
| orbital multipliers | 0.5 | 0.0 | 24.7 | 1.3 |
| integral derivatives | 1.2 | 1.3 | 26.5 | 24.0 |
| all | 12.2 | 12.4 | 336.4 | 271.9 |

What the interchange saves is the orbital multipliers' stage: 23.4 s of
butane's 336 s, 7%, and half a second on `h2o_dimer`, inside its noise. The
rest of butane's difference is no saving that this shows: the stages that run
the same code in both came out 9 to 19% faster in the second run. The orbital
stage's two directions are most of either form. On butane the two matrices
are 2.5e-11 apart.

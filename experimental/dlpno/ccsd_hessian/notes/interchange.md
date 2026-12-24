# interchange — the whole matrix without the first-order multipliers

`src/interchange.rs`, checked by `tests/interchange.rs` (#6599). The method is
`../../README.md`, "The CCSD Hessian", "The interchange"; the matrix it is held
to is `hessian.md`'s, and the orbital half is `../../mp2_hessian/notes/interchange.md`'s.

`interchange(&reference)` is an `InterchangedHessian`: the matrix as `hessian`
returns it, the orbital equations solved, the first-order amplitudes' updates
and the seconds a stage.

## One coordinate

`hessian_vector`'s stages, less three solves of its six:

| Stage | `hessian_vector` | here | kept for the last step |
|---|---|---|---|
| up to `t^y` (`Forward`) | three solves | the same three | `U_vo^y`, `κ^y`, `t^y` |
| the amplitudes' multipliers | `lambda::solve` | `lambda::source`, and `weak_tangent` of it | `s^y` |
| the pair stage backwards | at `λ^y` | at `λ^y = 0` | |
| the orbital stage and the dropped pairs backwards | Boys solves | `right_hand_side` | `r_loc^y`, the two passes' sum |
| the orbital multipliers | `relax_tangent` | `relax_right_hand_side` | `r^y` |
| the integrals' derivatives | the same | the same | |

and then, once every coordinate is in,

    H_xy += Σ_i ⟨s_i^y, t_i^x⟩ + Σ_{p strong} ⟨s_p^y, t_p^x⟩ − ⟨r_loc^y, κ^x⟩ + ⟨r^y, U_vo^x⟩.

## Decisions

- **The weak pairs are not in the sum.** Their `t̄_w^y` at `λ^y = 0` goes through
  their closed-form multiplier, as the core-valence ones stay in the MP2 form.
- **The dropped pairs' Boys right-hand side is added to the kept ones'**: the
  equations are the same, over the same LMOs. Their tangent's own κ is still
  solved a second time, as `hessian_vector` does.
- **The pair stage's antisymmetric parts are not read.** At `λ^y = 0` nothing
  makes them vanish.
- **Both sides are held, the products last.** On butane a coordinate is 46 082
  numbers a side (43 988 doubles, 503 singles, 1 513 of `U_vo`, 78 of κ), 31 MB
  for all 42; one direction's tangents are dropped before the next. The butane
  test's peak resident size, both forms in it, was 3.6 GB, 3.4 GB of it reached
  within the first coordinates: the reference and one direction.

## Results

Both forms unsymmetrized; errors and asymmetries relative to the largest
element.

| | bar | h2o, `t_cut_pairs` 2.2e-2 | h2o_dimer, defaults | butane, defaults |
|---|---|---|---|---|
| pairs: strong, weak, dropped | | 4, 1, 5 | 27, 9, 0 | 82, 9, 0 |
| the largest element, hartree/bohr² | | 3.9e-2 | 2.9e-2 | 3.8e-2 |
| the two forms apart | 1e-8 | 2.6e-11 | 3.8e-10 | 1.5e-9 |
| asymmetry | 1e-8 | 1.8e-11 | 6.5e-11 | 8.1e-9 |
| asymmetry of the columns' form | | 2.2e-11 | 4.0e-10 | 8.4e-9 |
| orbital solves, of the columns' form | `3N`, `6N` | 9, 18 | 18, 36 | 42, 84 |

Butane's asymmetry is near its bar in both forms, 3e-10 hartree/bohr²: it is
the two forms' shared part, not the interchange.

**Planted**, each turning h2o's case red (relative): the amplitudes' products
left out (4.5), κ's (0.92), `U`'s (1.4), the dropped pairs' Boys right-hand side
(3.2e-2), the weak pairs taken into the sum (1.2e-2).

### The time

Seconds a coordinate, two rayon threads on a shared 4-core cloud host: here the
mean over all of them, by columns one direction.

| Stage | h2o_dimer, columns | interchanged | butane, columns | interchanged |
|---|---|---|---|---|
| integrals | 0.10 | 0.05 | 0.3 | 0.3 |
| orbital response | 0.07 | 0.07 | 0.7 | 1.2 |
| orbital stage | 0.89 | 0.81 | 5.3 | 9.2 |
| pair stage | 0.26 | 0.30 | 4.6 | 7.6 |
| amplitudes | 3.54 | 3.47 | 27.3 | 43.2 |
| multipliers | 3.92 | 0.35 | 30.8 | 5.3 |
| pair stage backwards | 0.88 | 1.08 | 16.0 | 24.0 |
| orbital stage backwards | 1.55 | 1.43 | 8.8 | 14.5 |
| dropped pairs | 0.00 | 0.00 | 0.0 | 0.0 |
| orbital multipliers | 0.06 | 0.01 | 1.3 | 0.1 |
| integral derivatives | 0.75 | 0.69 | 3.9 | 6.4 |
| the whole matrix | 211 | 148 | 4184 | 4694 |

**Butane's two totals do not compare the forms.** Other jobs shared the host
throughout, and more of them during the interchanged half (a load of 6 to 7,
then of about 4): the stages that run the same code took about 1.6 times as
long there. What the interchange saves is the multipliers' stage, λ^y's solve
of as many updates as `t^y`'s (27 and 27 in the dimer's direction), and the
z-vector's: 62 s of the dimer's 211. For butane, putting only those two stages'
seconds, as slowed as they were, into the columns' 99 s a coordinate leaves
72, some 27% less: an estimate, not a run.

The everyday cases take 7 minutes. Butane's takes 2.6 hours and is
`#[ignore]`d:

    cargo test --locked --test interchange -- --ignored --nocapture

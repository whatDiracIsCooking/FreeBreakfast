# hessian_vector — one direction of the Hessian

`src/hessian_vector.rs` (#6117), checked by `tests/hessian_vector.rs`: the
derivative along v of `../mp2_gradient`'s `frozen_gradient`. `../README.md`,
"The Hessian", is the method; each stage's own note has its equations.

## The surface

| Item | What |
|---|---|
| `HessianReference::new(molecule, &frozen, scf)` | the gradient's pass at the geometry `frozen` was captured at, every stage's result and adjoint kept, and the second derivatives' matrices |
| `hessian_vector(&reference, v)` | `HessianVector`: `total`, its `terms()`, each solve's iterations, the pairs' diagnostics, the seconds a stage |

## One direction

| Stage | Reads | Gives |
|---|---|---|
| `geometry` | v | `S^v`, the dipoles', `(μν\|K)^v`, `V^v` |
| `orbital_response` | `S^v` | `C_core^v`, `C_val^v`, `F_ao^v`; `U^v`, `D^v`, `φ^v` for `relax` |
| `orbital_stage` | both | the LMOs, the PAOs, the slabs |
| `pair_stage` | the last | every pair's frames, `T^v` |
| `pairs_adjoint` | the last two | the slabs', the PAOs', `F̄_ij` and `V̄` along v |
| `orbitals_adjoint` | all | `FrozenAdjoint` along v |
| `relax` | `C̄^v`, `F̄_ao^v` | `F̄_response^v`, `(C W̄ Cᵀ)^v` |

and then, `X̄` running over every relaxed adjoint,

    (H v)_x = Σ_X [ ⟨X̄^v, X^(x)⟩ + Σ_y ⟨X̄, X^(xy)⟩ v_y ].

The second sum is a `3N × 3N` matrix an integral, formed once in
`HessianReference`: `explicit`'s four, `fock`'s, and the energy-weighted
density's with `S^(xy)`.

## Decisions

- **The Fock terms are one, at the relaxed F̄**, `F̄_ao` and the response's
  together: `fock_hessian` is once a geometry and not twice, and
  `RelaxReference` already holds `G^(x)[F̄]` there.
- **`F^(x)[D]` and `G^(x)[F̄]` are read where they are held**, by a
  `pub(crate)` accessor each on `ScfReference` and `RelaxReference`.
- **The orbitals are the SCF's canonical ones**, as `frozen_gradient`'s are.
- **A direction's asymmetry checks are `pairs_adjoint`'s**, relative to the
  gradient's own terms too, so a translation, whose tangents are zero, is a
  direction like any other.

## Results

Hartree/bohr², bar 1e-7 throughout; two seeded unit directions, the
difference at 1e-3 bohr. Host only.

| | against the difference | `⟨a, H b⟩ − ⟨b, H a⟩` | translations | sum over the atoms |
|---|---|---|---|---|
| h2o, zero thresholds | 2.4e-9, 5.0e-9 | 1.5e-12 | 4.2e-15 | 1.3e-15 |
| h2o_dimer, zero thresholds | 8.3e-11, 6.7e-11 | 6.0e-12 | 2.0e-14 | 7.1e-15 |
| h2o_dimer, defaults | 2.3e-10, 6.7e-11 | 5.9e-12 | 2.1e-14 | 6.7e-15 |
| butane, defaults | 1.6e-8, 3.3e-8 | 1.8e-9 | 1.2e-14 | 3.2e-15 |

Butane's difference carries its SCFs' noise: with them converged to 1e-11
and not 1e-9 it moves by 4.0e-8 and 2.9e-8, as much as the errors here. The
symmetry reads no difference.

The seconds, butane at the defaults, two rayon threads on a 4-core cloud
host with other jobs running, so no more than the stages' proportions:

| Once | s | A direction | s |
|---|---|---|---|
| the energy and its adjoints | 14 | the integrals' tangents | 13 |
| the SCF's fit, `F^(x)[D]`, the z-vector, `G^(x)[F̄]` | 34 | the orbital stage, both ways | 14 |
| the integrals' second derivatives | 2 | the pair stage, both ways | 3 |
| `fock_hessian` | 61 | the two orbital solves | 3 |
| | | the contractions | 2 |

Each of a direction's three iterative solves takes 14 to 17 updates.

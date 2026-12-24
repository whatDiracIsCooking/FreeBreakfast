# hessian_vector — one direction of the Hessian

`src/hessian_vector.rs` (#6597), checked by `tests/hessian_vector.rs`: the
derivative along v of `../../ccsd_gradient`'s `frozen_gradient`.
`../../README.md`, "The CCSD Hessian", is the method; each stage's own note has
its equations.

## The surface

| Item | What |
|---|---|
| `GradientPass::new(molecule, &choices, scf)` | the gradient's pass at the geometry `choices` were captured at, every stage's result and adjoint kept, and the second derivatives' matrices |
| `pass.amplitude_point()` | the amplitude equations dressed at the converged t |
| `HessianReference::new(&pass, &point)` | the same with `Jᵀ λ`'s adjoints and the pair stage's: what every direction shares |
| `hessian_vector(&reference, v)` | `HessianVector`: `total`, its `terms()`, each solve's iterations, the pairs' diagnostics, the seconds a stage |

## One direction

| Stage | Reads | Gives |
|---|---|---|
| `mp2_hessian::geometry` | v | `S^v`, the dipoles', `(μν\|K)^v`, `V^v` |
| `mp2_hessian::orbital_response` | `S^v` | `C_core^v`, `C_val^v`, `F_ao^v`, `D^v` |
| `orbital_stage` | both | the LMOs, the PAOs, the three integral sets |
| `pair_stage` | the last | the domains, the spaces, the blocks along v |
| `amplitudes` | the last | `t^v` |
| `lambda` | both | `λ^v` and the weak pairs' |
| `pairs_adjoint` | all of them | the integral sets', the PAOs', `F̄_ij` and `V̄` along v |
| `orbitals_adjoint` | the last | the kept pairs' `FrozenAdjoint` along v |
| `crude` | the integrals', the orbitals' | the dropped pairs', added to it |
| `mp2_hessian::relax` | `C̄^v`, `F̄_ao^v` | `F̄_response^v`, `(C W̄ Cᵀ)^v` |

and then, `X̄` running over every relaxed adjoint,

    (H v)_x = Σ_X [ ⟨X̄^v, X^(x)⟩ + Σ_y ⟨X̄, X^(xy)⟩ v_y ],

the second sum a `3N × 3N` matrix an integral, formed once in `GradientPass`,
and for the Fock matrix `⟨F̄, G^(x)[D^v]⟩` besides.

## Decisions

- **The reference is three values, the caller holding the first two.** The
  residual's adjoint borrows its point and the point the pair stage's
  equations; one struct with all of them would borrow from itself.
- **`Forward` is a direction up to `t^v`**, before any first-order multiplier.
  The interchanged Hessian goes on from it with `lambda::source` and the
  right-hand sides in place of the solves; `Forward::pairs_adjoint` and
  `Forward::contracted` serve both.
- **`⟨F̄, G^(x)[D^v]⟩` is `fock_gradient` at `D^v`** less the core
  Hamiltonian's, which is once a geometry. `mp2_hessian` reads it from the
  matrices its references hold privately; this is two gradient contractions a
  direction, part of butane's 5 s of "integral derivatives".
- **The Fock terms are one, at the relaxed F̄**, as `mp2_hessian`'s.

## Results

Two seeded unit directions, the difference at 1e-3 bohr of gradients whose
SCFs are converged to 1e-12; hartree/bohr². The skew is
`⟨a, H b⟩ − ⟨b, H a⟩`.

| | bar | h2o_dimer, defaults | h2o_dimer, `t_cut_pairs` 1e-3 | butane, defaults |
|---|---|---|---|---|
| pairs: strong, weak, dropped | | 27, 9, 0 | 20, 7, 9 | 82, 9, 0 |
| against the difference | 1e-7 | 7.3e-11, 3.6e-11 | 7.2e-11, 4.7e-11 | 2.4e-9, 5.3e-10 |
| the skew | | 3.6e-13 | 2.2e-13 | 1.0e-11 |
| over `‖a‖ ‖H b‖` | 1e-8 | 1.2e-11 | 7.6e-12 | 3.7e-10 |
| over `⟨a, H b⟩` | | 1.1e-10 | 7.0e-11 | 2.6e-8 |
| translations | 1e-9 | 1.5e-14 | 7.7e-15 | 1.6e-14 |
| sum over the atoms | 1e-9 | 3.3e-15 | 3.1e-15 | 3.2e-15 |

**The symmetry's bar is over the norms, not over the product.** #6597 says
1e-8 relative and not to what. Over the product itself butane is at 2.6e-8:
its two seeds' `⟨a, H b⟩` is 3.9e-4, 70 times under the norms' 2.7e-2. The
skew, 1.0e-11, is what terms of 0.3 leave through solves that stop at 1e-10 to
1e-12; which of them is the largest was not looked for.

**Planted**, each turning the all-classes case red: the dropped pairs' adjoint
left out (5.6e-4, and the translations 1.9e-5), and `⟨F̄, G^(x)[D^v]⟩` left out
(1.2e-3, and the symmetry 6.2e-3 while the translations still vanish).

The seconds, butane at the defaults, two rayon threads on a 4-core cloud host
with other jobs running, so no more than the stages' proportions:

| Once | s | A direction | s |
|---|---|---|---|
| the energy | 23 | the integrals' tangents | 7 |
| the multipliers | 27 | the orbital stage, both ways | 18 |
| backwards | 14 | the pair stage, both ways | 25 |
| the SCF's fit and `F^(x)[D]`, the z-vector | 17 | the amplitudes | 31 |
| the Fock second derivatives | 37 | the multipliers | 32 |
| the integrals' | 1 | the two orbital solves | 2 |
| | | the contractions | 5 |

A direction is some 120 s there, half of it the two first-order amplitude
solves of 22 and 23 updates. The three cases take 22 minutes.

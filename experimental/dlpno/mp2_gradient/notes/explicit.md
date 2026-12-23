# explicit — the geometry's own term (#5764)

`src/explicit.rs`, checked by `tests/explicit.rs`: `∂E/∂x` of the frozen
energy at fixed `(C_core, C_val, F_ao)`. The digest's "The final
contraction" (`../../README.md`) without its last two terms, which are the
orbitals' response and `gradient`'s.

## The surface

- `explicit_gradient(integrals, origin, adjoint) -> ExplicitGradient`:
  `adjoint` is `orbitals::frozen_adjoint`'s at the same `integrals`,
  `origin` is `Frozen::origin`.
- `ExplicitGradient { overlap, dipoles, three_center, metric }`, `3 N` each
  in hartree per bohr; `terms()` names them for a table, `total()` sums.

## The contractions

| Term | Adjoint | By |
|---|---|---|
| overlap | `S̄`, `nao × nao` | `s_overlap_gradient::overlap_gradient` |
| dipoles | one `nao × nao` per component | `r_moment_gradient::moment_gradient`, order 1 |
| three-centre | Γ, packed | `three_center_gradient::contract_gamma`, the aux shells on their atoms |
| metric | packed, unpacked with each off-diagonal element halved | `df_metric_gradient::metric_gradient` |

`moment_gradient` contracts one matrix with all three components, so it runs
once per component and two thirds of what it returns is dropped: a small
part of a 0.86 s term on butane (below), and not worth a second entry point.

## Decided

- **The origin does not move.** The dipole term is the localization's
  response, so it vanishes when nothing is truncated (4.9e-16 on h2o). It is
  the one integral that is not translationally invariant, but moving the
  molecule under a fixed origin adds `t S` to each dipole matrix, which is
  `t 1` in orthonormal LMOs, and the Boys condition does not see it. So the
  sum rule holds for the total.
- **F_ao is held**, though it is a function of x: `F̄_ao` with the Fock
  matrix's own derivative is `gradient`'s.

## Checked by

Two seeded unit directions in the 3N coordinates per case, against the
four-point difference `(4 D(h) − D(2h)) / 3` of the frozen energy, both
residuals at 1e-13; the worse of the two, Eh/bohr, bar 1e-7. C is held in
one column, at 1e-6 bohr. In the other it follows the atoms as
`C (Cᵀ S(x) C)^{-1/2}`, at 1e-3 bohr, and
`⟨C̄, −½ C Cᵀ dS C⟩` joins the explicit term. The sum rule's bar is 1e-9:

| Case | C held | C following | Sum rule |
|---|---|---|---|
| h2o, both threshold sets | 9.0e-11 | 2.9e-12 | 1.1e-16 |
| h2o_dimer, zero thresholds | 3.8e-10 | 2.2e-11 | 8.3e-16 |
| h2o_dimer, defaults | 1.3e-10 | 2.2e-11 | 1.7e-16 |
| butane, defaults | 2.2e-9 | 8.7e-12 | 3.5e-16 |

The norms of the terms, Eh/bohr. With C held the overlap's dominates, and
most of it goes when C follows (butane's derivative along the first
direction is −1.5e-1 held and −2.8e-4 following):

| Case | overlap | dipoles | three-centre | metric |
|---|---|---|---|---|
| h2o | 1.65 | 4.9e-16 | 1.43e-1 | 9.88e-2 |
| h2o_dimer, defaults | 2.22 | 8.5e-5 | 2.08e-1 | 1.46e-1 |
| butane, defaults | 8.90e-1 | 7.8e-6 | 1.49e-1 | 1.34e-1 |

**The steps.** Butane along its first direction, central then four-point,
Eh/bohr:

| h, C held | 1e-5 | 3e-6 | 1e-6 | 3e-7 |
|---|---|---|---|---|
| | 1.6e-5, 2.8e-6 | 1.4e-6, 3.0e-8 | 1.5e-7, 2.1e-9 | 1.6e-8, 5.5e-9 |
| **h, C following** | **1e-2** | **3e-3** | **1e-3** | **1e-4** |
| | 8.5e-10, 1.1e-11 | 7.3e-11, 5.1e-12 | 1.2e-11, 4.8e-12 | 4.9e-11, 6.7e-11 |

At fixed C a displacement leaves C non-orthonormal, and the 1s PAOs answer
over 1e-3 (`frozen.md`, "Differencing it"); a C that follows does not.

**Time**, two rayon threads on a 4-core cloud host other work shared, one
run: 0.09 s on h2o_dimer, 0.86 s on butane.

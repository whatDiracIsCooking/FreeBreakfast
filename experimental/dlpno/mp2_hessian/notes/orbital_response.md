# orbital_response — the SCF to first order

`src/orbital_response.rs` (#6111), checked by `tests/orbital_response.rs`:
the converged DF-RHF along v. `../README.md`, "The forward tangents", has
the equations.

## The surface

| Item | What |
|---|---|
| `ScfReference::new(molecule, &golden)` | one geometry's SCF: `scf` (with its fit), `n_core`, both placed sets, and `F^(x)[D]` for all `3N` coordinates |
| `reference.fock_derivative(v)` | `F^(v)[D]`, their sum with v's weights |
| `orbital_response(&reference, S^v, v)` | `OrbitalResponse`, one direction |

`OrbitalResponse` holds what the orbital stage reads (`c_core`, `c_val`,
`f_ao`), and what `relax` does: `density` (`D^v`), `turn` (`U^v`,
`nmo × nmo`), `fock` (`(Cᵀ F_ao C)^v`, `nmo × nmo`). The coupled-perturbed
solution is `turn`'s virtual-occupied block.

## The order

1. `Ŝ = Cᵀ S^v C`, `D_oo = −2 C_occ Ŝ_oo C_occᵀ`, `F_ao^v = F^(v)[D] + G[D_oo]`.
2. `H U = ε_i Ŝ_ai − (Cᵀ F_ao^v C)_ai`, by
   `host_scf::cphf::solve_right_hand_sides` to `gradient::Z_TOLERANCE`, 1e-10.
   `ε_i Ŝ_ai` is no AO matrix's projection, so the entry is the
   right-hand sides' and not `solve`.
3. `D^v` and `F_ao^v` gain `δD(U)` and `G[δD(U)]`.
4. `U_ci = (F̂_ci − ε_i Ŝ_ci) / (ε_i − ε_c)`; each block's transpose from
   `U + Uᵀ = −Ŝ`; `−½ Ŝ` within the core, the valence and the virtuals.

`fock` is `F̂ + Uᵀ ε + ε U`. Its zero blocks are left as computed: they are
the solver's residual (virtual-occupied) and rounding (core-valence).

## Decisions

- **The Fock derivatives are formed once a geometry**, `3N` matrices,
  3.8 MB on butane, and a direction is a weighted sum of them.
  `JkDerivative` works a coordinate at a time, so a direction summed on the
  spot would cost what the whole matrix's directions do.
- **`ScfReference` owns its `Scf`**, so a caller can hold it with no
  lifetime; its `fit` serves every J and K of `relax` too.
- **The frame** is the harness's: `Point`'s orbitals along a direction have
  the same `C^v`, element by element.

## The difference's noise

The four-point difference of the core's projector, butane, first seeded
direction, largest error, the displaced SCFs stopped at three residuals:

| SCF's residual | error | of the derivative's largest element, 2.1e-3 |
|---|---|---|
| 1e-9, `TestMolecule::computed`'s | 3.6e-9 | 1.7e-6 |
| 1e-10 | 9.8e-10 | 4.7e-7 |
| 1e-11 | 1.4e-10 | 6.6e-8 |

The error falls with the SCF's tolerance, so it is the difference's. The
core barely moves, being held by its own nuclei. The test runs its SCFs at
1e-11, the reference's included, at the harness's geometries and step.

## Results

Relative to each derivative's largest element, the worse of two directions;
bar 1e-6. The conditions are absolute, bar 1e-9. Host only.

| | core `C Cᵀ` | valence `C Cᵀ` | `F_ao` | `(Cᵀ S C)^v` | `F_ci` | `F_ai` |
|---|---|---|---|---|---|---|
| h2o | 3.0e-9 | 5.0e-9 | 4.1e-10 | 6.8e-16 | 4.6e-15 | 5.0e-11 |
| h2o_dimer | 4.2e-9 | 4.9e-10 | 2.9e-11 | 2.8e-16 | 1.8e-15 | 4.4e-11 |
| butane | 2.5e-8 | 5.1e-9 | 3.4e-9 | 6.8e-16 | 1.4e-15 | 4.5e-11 |

15 or 16 Fock builds a direction. On butane, two rayon threads on a
4-core cloud host with other jobs running, `ScfReference::new` took 16 s,
nearly all of it `JkDerivative`'s 42 coordinates, and a direction 1.2 s.

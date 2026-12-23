# gradient — the orbital response and the whole gradient

`src/gradient.rs` (#5765), checked by `tests/gradient.rs`. The method is
`../../README.md`, "The SCF" and "The final contraction".

## The surface

- `gradient(molecule, thresholds)`: captures the choices at the molecule's
  geometry and calls `frozen_gradient(molecule, frozen, reference,
  response)`, `reference` the SCF, here `frozen.reference`; a caller
  comparing `PnoResponse`s at one set of choices uses it itself.
- `Gradient { energy, total, explicit, fock, response, energy_weighted,
  iterations, diagnostics, seconds }`, and `terms()`, the seven that sum
  to `total`, by name.
- `relax(scf, S, n_core, C̄, F̄_ao)`: the orbital response alone, for any
  energy of `(C_core, C_val, F_ao)` blind to a rotation inside the core or
  the valence; `scf(molecule, reference)` is its first argument.

## The response, in order

1. The core-valence multipliers, closed form, into `F̄`.
2. `Y = A + 4 Cᵀ G[F̄] C_occ` and the z-vector equation, `H z = Y_ai`, by
   `host_scf::cphf::solve`. It takes an AO perturbation and forms
   `−C_virᵀ h¹ C_occ`, so `h¹ = −S (C_vir Y C_occᵀ + h.c.) S`.
3. `−¼ δD(z)` into `F̄`, `Y` again at that `F̄`, and `W̄` from it.

`W̄` is over ordered pairs: the core-valence block carries both orders, and
the valence-core one is zero.

## Decisions

- **Two Fock contractions**, `F̄_ao`'s and the response's, for the term
  table. The contraction is linear, so one would give the same total and
  save half of the largest stage.
- **The residual stops at 1e-13**, the z-vector at 1e-10. The adjoints are
  first order in the residual, and `pairs` checks it against 1e-8.
- **`gradient` takes the pipeline's own SCF**, the one `Frozen::capture`
  converged, so that it is the derivative of the energy `dlpno_mp2` gives
  and runs one SCF. The error is linear in how far that is from
  self-consistency, which its 1e-9 residual leaves unseen: gate 1 gives
  1.2e-10, 1.1e-10 and 3.0e-11 (h2o, dimer, butane) from it and from
  `../mp2`'s goldens, and 2.8e-11 on butane from the harness's. An SCF
  stopped at 1e-10 in the energy alone gave 3.0e-9, 1.4e-8 and 8.4e-9.
- **The SCF is an argument of `frozen_gradient`**: gate 2's difference is
  over PySCF's displaced SCFs, so its gradient is taken at PySCF's
  reference one. The choices alone are the pipeline's there.

## Results

Eh/bohr; bars 1e-7, the sum rule's 1e-8.

| | Gate 1, zero thresholds, largest of `3N` | Gate 2, defaults, largest of four directions | Sum rule |
|---|---|---|---|
| h2o | 1.2e-10 | | 1.2e-15 |
| h2o_dimer | 1.1e-10 | 1.7e-10 | 1.5e-15 |
| butane | 3.0e-11 | 2.8e-11 | 2.2e-15 |

Both gates are at their stencils' own error (1e-10,
`reference/data/README.md`). The gradient's largest component is 6e-3 to
3e-2.

**The gates see each term.** Norms at the defaults, and what leaving the
PNO response out would do:

| Term | h2o_dimer | butane |
|---|---|---|
| overlap | 2.2 | 0.89 |
| dipoles (the localization) | 8.5e-5 | 7.8e-6 |
| three-centre | 0.21 | 0.15 |
| metric | 0.15 | 0.13 |
| Fock | 4.1e-2 | 1.7e-2 |
| orbital response | 1.9e-2 | 3.1e-2 |
| energy-weighted | 2.2 | 0.91 |
| the PNO response, largest component | 6.1e-5 | |

At zero thresholds both responses vanish: the dipoles' term is 1e-15 and
the PNO response exactly zero, so gate 1 alone checks neither. The two
overlap terms nearly cancel.

**The response alone.** A seeded functional of the core's and the
valence's projectors and of `F_ao`, one at a time, over the displaced SCFs:
1.8e-8 of the gradient's largest component at worst, bar 1e-7.

**Wall time**, butane, two rayon threads on a 4-core cloud host with other
jobs running: one energy (integrals and both stages) 3.0 s at the defaults
and 4.1 s at zero thresholds, the rest of the gradient 9.8 s and 9.4 s, of
which the two Fock contractions 4.0 s and 3.7 s. `seconds` has each stage.

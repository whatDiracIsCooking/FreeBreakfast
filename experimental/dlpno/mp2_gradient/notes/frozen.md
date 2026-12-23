# frozen — the frozen-map energy, in two stages

`src/frozen.rs` (#5751), checked by `tests/frozen.rs`. The digest's "What
is differentiated" (`../../README.md`) is the definition; this is what the
module decided and measured.

## The surface

| Item | What |
|---|---|
| `Frozen::capture(molecule, thresholds)` | the maps and pair list (`Domains`), per pair a `FrozenPair` (domain atoms, rank, PNO count, both partner lists), the dipole origin, the reference LMOs, and the SCF the run made (`reference`) |
| `Integrals::new(basis, aux, origin)` | S, the dipoles, the metric and the `Eri3` of one geometry; reused by every evaluation there, each field replaceable |
| `OrbitalInputs { c_core, c_val, f_ao }`, `ao_fock(&scf)` | the other arguments, and `S C ε Cᵀ S` |
| `orbital_stage(frozen, integrals, orbitals)` | `OrbitalStage { localized, inputs }` |
| `PairInputs { slabs, paos, fock, metric }` | the pair stage's inputs: `paos.overlap` is `S̃`, `paos.fock` is `F̃`, `fock` is `F_ij`; owned and `Clone`, so one is perturbed alone |
| `pair_stage(frozen, inputs, tolerance)` | `PairStage { pairs, equations, solution, delta_e_pno }`, and `energy()` |
| `frozen_energy(frozen, integrals, orbitals, tolerance)` | the two in order |

Another geometry is `Integrals::new` of its bases (a `TestMolecule` with its
`molecule` replaced gives them) at `frozen.origin`.

What the backward pass reads, and where it is: `U`, `C_loc`: `localized`;
`P̃`: `inputs.paos.coefficients`; per pair (`PairStage::pairs`) `T_D` and
the PAO energies: `domain`; `K^ij` in the redundant PAOs: `fitted`, and in
the domain's: `exchange`; `d`, `e`, `n_a`, `n_x`: `pno.pnos`; `Q`: `q`. The
PNO-basis K, the partners' overlaps and `F_ij` are `equations`, T is
`solution.amplitudes`. The semicanonical T in either space is one
`pno::amplitudes`, and the dropped eigenvectors one `eigh` of the pair
density, so neither is stored.

## Decisions

- **Capture calls the pipeline's stages** (`energy::orbitals` to
  `energy::equations`), so the choices are `dlpno_mp2`'s by construction;
  the partner lists are read off its equations. The frozen stages are
  written here: the pipeline's take thresholds, an SCF and canonical
  energies.
- **The energy is `fb_integrals_host`'s S at x**, not the SCF's: x is an
  argument.
- **The SCF is captured, not used**: the pipeline runs its own
  (`TestMolecule::computed`), and the choices, the origin and the LMOs are
  made at it. The stages take any orbitals, so a finite difference may
  start from another SCF of the same molecule; at `reference`'s the
  frozen energy is `dlpno_mp2`'s.
- **The start** is `A (AᵀA)^{-1/2}`, `A = C_valᵀ S C_loc,ref`. A seeded
  orthogonal mix of the valence orbitals gives h2o_dimer's LMOs back to
  5.8e-15, order and sign included.
- **The localization stops at 1e-12 rad**, a constant: 2 to 4 sweeps from
  the carried start.
- **`f_cut = 0` over the frozen lists**: a coupling that crosses `f_cut`
  neither appears nor vanishes.

## The residual's tolerance

`E_iterated` is Eq. 14, `⟨K, T̃⟩`, and at a residual R it is
`E_H(T) − ⟨R, T̃⟩`, `E_H` the Hylleraas functional: **first order in R**, not
second. Pair-stage energies at the reference, against the converged one:

| Case | 1e-9 | 1e-10 | 1e-11 | 1e-12 | 1e-13 | Updates at 1e-9 / 1e-11 / 1e-13 / 1e-14 |
|---|---|---|---|---|---|---|
| h2o, zero | 7.4e-11 | 2.5e-12 | 1.7e-12 | 1.3e-13 | 1e-15 | 11 / 13 / 16 / 17 |
| h2o_dimer, zero | 1.4e-11 | 7.3e-12 | 1.2e-12 | 2.7e-14 | 4e-15 | 12 / 14 / 17 / 19 |
| h2o_dimer, defaults | 1.3e-10 | 4.7e-12 | 5.8e-13 | 5.8e-14 | 9e-15 | 11 / 14 / 16 / 18 |
| butane, zero | 5.9e-11 | 3.1e-12 | 7.3e-13 | 2.7e-14 | < 1e-15 | 11 / 14 / 17 / 19 |
| butane, defaults | 1.7e-10 | 6.9e-12 | 4.9e-12 | 1.0e-13 | 7e-15 | 10 / 12 / 15 / 16 |

So `dlpno_mp2`, which stops at 1e-9, is itself up to 1.7e-10 Eh from its
converged energy, and the test compares the two at the same tolerance:
5e-15 Eh at worst, bar 1e-10. A central difference at step h carries
about 5e-12 / h from 1e-11; 1e-13 costs three more updates (butane at the
defaults 0.61 s to 0.66 s) and leaves the energy's rounding, so a small
step should use it.

## Differencing it

Nothing inside is thresholded and a repeat is the same to the bit, so the
energy is smooth, and every direction below converges as h → 0. It is also
**steep** in some directions, and a step of 1e-4 is not small in those.
Relative error of the central difference and of the four-point one,
`(4 D(h) − D(2h)) / 3`, at butane's defaults with the residual at 1e-13,
against the ladder's plateau, along one seeded direction each (unit norm,
the metric's apart):

| Direction | h = 1e-4: central, four-point | 1e-5 | 1e-6 |
|---|---|---|---|
| slabs, by the transformation of a random `δC_loc` | 3e-8, < 1e-8 | < 1e-8 | 1e-8, 3e-8 |
| `S̃`, by `P̃ᵀ X P̃` | < 1e-8 | 7e-8, 1e-7 | 3e-7, 4e-7 |
| `F̃`, by `P̃ᵀ X P̃` | 5e-8, 1e-8 | < 1e-8 | 3e-8, 5e-8 |
| `F_ij`, random symmetric | < 1e-8 | < 1e-8 | 3e-8, 6e-8 |
| metric, `(a_K + a_L) V_KL`, a in [−1, 1) | 3e-3, 2e-5 | 3e-5, < 1e-8 | 3e-7, 2e-8 |
| `F_ao`, random symmetric | 4e-7, 2e-8 | < 1e-8, 2e-8 | 2e-6, 3e-6 |
| `C_val`, random | 6e-1, 2e-1 | 9e-3, 1e-3 | 9e-5, < 1e-8 |
| `C_core`, random | an energy denominator turns negative | 1, 1e-1 | 1e-2, 2e-4 |
| x at fixed C | 3e-2, 7e-2 | 4e-3, 3e-5 | 4e-5, taken as the plateau |

(`C_core` at 1e-7: 1e-4 central, the four-point value taken as the
plateau. x in bohr.) Three causes:

- **A random element-by-element direction in the slabs or `S̃` breaks a
  domain's near-null combinations.** Butane's smallest kept overlap
  eigenvalue is 2.1e-7 of the largest, and those combinations of the slabs
  cancel with it. Noise in the slabs (each element scaled at random) gave
  central differences a factor of 1.2 apart at 1e-4 and 1e-5, and with
  noise in `S̃` an evaluation at 1e-4 failed. A direction
  the orbital stage could produce, as in the table, keeps the
  cancellation.
- **The metric's** smallest eigenvalues do the same through `V⁻¹`: 1e-6, or
  1e-5 with four points.
- **The 1s PAOs.** An AO that is almost its own core orbital has a
  projected norm of only 1.3e-3 (O) to 1.7e-3 (C) before it is normalized,
  so a `δC` that leaves C non-orthonormal by h turns that PAO into the
  core by about h / 1.3e-3. `C_core`, `C_val` and x at fixed C all do; so
  does a rotation of the occupied orbitals into the virtuals at fixed S
  (1% off at 1e-4, C orthonormalized). C that follows its
  atoms, as a displaced SCF's does, does not: with C re-orthonormalized in
  S(x), the central difference at h = 5e-3 bohr is 2e-10 Eh/bohr from the
  plateau on butane and the four-point one 3e-12.

So: directions in the pair stage's inputs from the orbital stage's own maps
at 1e-4 (the metric at 1e-6), and `C` and x at fixed C at 1e-6 or below
with four points and the residual at 1e-13.

## Results

`tests/frozen.rs`, two rayon threads on a 4-core cloud host. One
evaluation of butane: the orbital stage 1.3 s at either threshold set, the
pair stage 2.3 s at zero thresholds and 0.6 s at the defaults.

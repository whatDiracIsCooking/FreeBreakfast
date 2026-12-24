# harness — the converged CCSD points of every later check

`src/harness.rs` (#6575), checked by `tests/harness.rs`. It is
`../../mp2_hessian/notes/harness.md`'s over `../../ccsd_gradient`'s stages,
and re-exports that harness's directions, stencils and step.

## The surface

| Item | What |
|---|---|
| `direction`, `moved`, `stencil`, `difference`, `OFFSETS`, `STEP`, `load`, `TestMolecule`, `Golden` | `mp2_hessian::harness`'s |
| `capture(molecule, thresholds)` | the `Choices` of one run, its reference SCF converged to `SCF_TOLERANCE`, 1e-12 |
| `Point::new(molecule, &choices)`, `Point::reference(molecule, &choices)` | a geometry's converged SCF, its orbitals, `F_ao` and integrals; `reference` takes the capture's own SCF and runs none |
| `orbital_stage()` | the LMOs, the PAOs, the slabs, `F_ij`, the metric, and `like` |
| `pair_stage(&inputs, &like)` | the pair stage, its amplitudes to 1e-12 |
| `unsolved(&inputs, &like)` | the same with no amplitude equation solved: the domains, PNOs, singles spaces and `equations` at one residual's cost |
| `amplitudes(&equations, start)` | t at 1e-12 |
| `multipliers(&equations, &t)` | λ at 1e-12, the weak pairs' among them |
| `pairs_adjoint(&inputs, &like, &pairs, &multipliers)`, `orbitals_adjoint(&stage, adjoints)` | the two stages backwards |
| `dropped()` | `ΔE_crude` and its adjoint |
| `gradient_difference(&point, v, h)` | `H v` by difference of `frozen_gradient`, `ΔE_crude` in it |

A later test takes the chain only as far as it needs, at the point and along
the stencil alike:

```rust
let choices = capture(&molecule, &CcsdThresholds::default())?;
let point = Point::reference(&molecule, &choices)?;
let stage = point.orbital_stage()?;
let (inputs, like) = (&stage.mp2.inputs, &stage.like);
let pairs = point.pair_stage(inputs, like)?;
let lambda = point.multipliers(&pairs.equations, &pairs.solution.amplitudes)?;
let back = point.pairs_adjoint(inputs, like, &pairs, &lambda)?;

let fock_v = stencil(&molecule, &v, STEP, |m| {
    Ok(Point::new(m, &choices)?.orbital_stage()?.mp2.inputs.fock)
})?;
```

## Decisions

- **The SCF stops at 1e-12, not at the pipeline's 1e-9**, at the reference
  and at every displaced point: what is left of it is divided by the step
  and, in the adjoints, by the gaps. At 1e-9 the MP2 harness's Hessian repeats
  between h and 2h to 4.6e-9 hartree/bohr², at 1e-12 this one to 1.5e-11.
  `Choices::capture` runs the pipeline's own SCF, so `capture`
  makes the choices as it does and then converges the reference on. A test
  that builds `Choices` by `Choices::capture` still works, with a reference
  converged to 1e-9.
- **The stages take what they read**, `inputs` and `like` or `equations`, not
  the point's own, so a test moves one input alone.
- **`unsolved` is `pair_stage` at a solver that is met at once**: no second
  body, and a check of the spaces or the blocks along a stencil solves
  nothing.
- **Nothing is cached.** A point holds its SCF and its integrals; a stage's
  result is the caller's.
- **The core and valence orbitals and the LMOs are carried** onto the
  reference's, as `mp2_hessian::harness::Point`'s; `carried` is its private
  function again. `point.scf` keeps the canonical orbitals, which
  `frozen_gradient` and `geometry_gradient` take, so an adjoint of the carried
  ones is turned back before it goes there, `C̄ Rᵀ` with
  `R = Cᵀ S C_carried`.
- **The PNO, singles and domain bases are not carried**: compare what their
  frame drops out of.

## Results

h2o_dimer, on the host with two rayon threads. "Displaced" is 2e-3 bohr along
a seeded direction at `t_cut_pairs` = 1e-3, where nine pairs are dropped; the
carried valence orbitals differ there from the canonical ones by more than
1e-3.

| Check | Measured | Bar |
|---|---|---|
| each part of the energy against `frozen_gradient`'s, reference | 1.1e-16 Eh | 1e-12 Eh |
| the same, displaced | 8.3e-16 Eh | 1e-12 Eh |
| each term of the gradient from the chained adjoint, relative, reference | 2.1e-11 | 1e-8 |
| the same, displaced | 3.4e-11 | 1e-8 |
| `gradient_difference` at h against 2h, defaults, two directions | 4.3e-12, 1.5e-11 Eh/bohr² | 1e-7 |
| `Cᵀ S C^v` against `−½ Cᵀ S^v C`, core and valence | 8.5e-13, 1.0e-12 | 1e-9 |
| `C_core^v`, `C_val^v`, `C_loc^v` at h against 2h, relative | 3.3e-9, 4.0e-10, 9.1e-10 | 1e-7 |

`frozen_gradient` returns no adjoint, so the adjoints are held through the
gradient's seven terms: the overlap's, the dipoles', `(μν|K)`'s and the
metric's each contract one of them, the Fock term `F̄_ao`, and the last two
the rest.

Two planted mistakes turn it red: the valence orbitals left uncarried
(`a_points_orbitals_follow_the_direction`), and `F̃̄` dropped on the way to
`orbitals_adjoint` (`a_points_stages_are_the_frozen_gradients`).

# harness — the goldens, and the converged points of every later check

`src/harness.rs` (#6093), checked by `tests/harness.rs`; the golden's
generator is `reference/hessian.py`, its files `reference/data/README.md`'s.

## The surface

| Item | What |
|---|---|
| `canonical_hessian(name)` | the canonical correlation Hessian of h2o or h2o_dimer, `x + 3N y`, with its asymmetry and sum rule |
| `direction(molecule, seed)`, `moved(molecule, v, h)` | a seeded unit vector in the `3N` coordinates; the molecule at `x + h v` |
| `stencil(molecule, v, h, f)` | the four-point derivative along v of any `f(&TestMolecule) -> Result<Vec<f64>>` |
| `difference(&[f(−2h), f(−h), f(h), f(2h)], h)` | the same of four values at hand, for a function of something else than a molecule |
| `Point::new(molecule, &frozen)`, `Point::reference(molecule, &frozen)` | a geometry's converged SCF, its orbitals, `F_ao` and integrals; `reference` takes the capture's own SCF |
| `point.orbital_stage()`, `pair_stage(&inputs)`, `pairs_adjoint(&inputs, &pairs)`, `orbitals_adjoint(&stage, adjoints)` | the two stages forwards, the residual at 1e-13, and backwards |
| `gradient_difference(&point, v, h)` | `H v` by difference of `frozen_gradient` |

A later test differences a stage, or several fields at once, as

```rust
let frozen = Frozen::capture(&molecule, &Thresholds::default())?;
let point = Point::reference(&molecule, &frozen)?;
let fock_v = stencil(&molecule, &v, STEP, |m| {
    Ok(Point::new(m, &frozen)?.orbital_stage()?.inputs.fock)
})?;
```

## Decisions

- **The stages are methods, run when asked for**, not fields: a check of
  the SCF's response needs no pair stage, and a check of one adjoint feeds
  it its own seeded inputs. Each takes the stage before it as an argument.
- **A point's orbitals are carried onto the reference's.** An SCF's
  canonical orbitals are not a function of h that can be differenced: their
  signs are a convention, and near a degeneracy so is their mix. The core
  and the valence are each turned within themselves by
  `A (AᵀA)^{-1/2}`, `A = Cᵀ S C_ref`, S the displaced geometry's. Then
  `C_refᵀ S C` is symmetric at every h, so its derivative is, and with
  `Cᵀ S C = 1` the tangent within a block is `U^v = −½ Cᵀ S^v C`: the frame
  `../README.md`, "The frames", gives the occupied orbitals. So a tangent
  taken from the difference and `orbital_response`'s are the same matrix
  elementwise, `C_core`, `C_val`, their adjoints and all. The energy, the
  LMOs and the other adjoints do not see the turn. `point.scf` keeps the
  canonical orbitals, which `gradient::scf` and `relax` need.
- **The LMOs** keep the reference's order, signs and maximum by
  `frozen::orbital_stage`'s own start, so the pair stage's inputs compare
  elementwise too. The bases inside a pair's domain and PNO space do not
  carry over: they are eigenvectors chosen anew at each point.
- **`stencil`'s function returns a `Result`**, since nearly every one runs
  an SCF.
- **A moved molecule is renamed**: its `golden()` then fails instead of
  reading the unmoved geometry's SCF.
- **The golden's gradient** is `State` and `state_gradient` of
  `mp2_hessian_dense.py`, the two halves of its `gradient`, which converges
  an SCF of its own and does not return it. Here both gradients, the total
  and the DF-RHF one taken off it, are of one SCF, over
  `../mp2/reference/common.py`'s molecule. At the reference geometry the
  difference agrees with `../mp2_gradient`'s differenced golden to 1.2e-10
  Eh/bohr on h2o and 1.1e-10 on the dimer, that golden's own error.

## The step

`STEP` is 1e-3 bohr, the harness's default. At the defaults on h2o_dimer,
planning measured the asymmetry of the whole differenced Hessian: 3.6e-7
hartree/bohr² at 5e-3, 8.6e-9 at 2e-3 and 5.4e-10 at 1e-3, an h⁴ fall. The
smallest occupation gap across a cut is 1.9e-9 there, which is what makes a
wider step truncate. Butane, 2.5e-10, is the other way about: its asymmetry
grows from 1e-3 to 5e-4, rounding over the step, so no smaller step helps.

## Results

Host only, two rayon threads on a 4-core cloud host shared with other jobs.
Hartree/bohr² where it is a Hessian.

| Check | Measured | Bar |
|---|---|---|
| the goldens' asymmetry and sum rule | 7.8e-10, 1.2e-9 at worst | 1e-7 |
| `gradient_difference` at zero thresholds, every coordinate of h2o, against the golden | 5.2e-9 | 1e-7 |
| h against 2h at the defaults, h2o_dimer, two directions | 4.6e-9, 4.7e-11 | 1e-7 |
| a point's four stages against `frozen_adjoint` at the canonical orbitals: energy; adjoints, relative | 1.7e-15 Eh; 1.2e-11 | 1e-12 Eh; 1e-8 |
| `Cᵀ S C^v` against `−½ Cᵀ S^v C`, core and valence | 4.4e-13, 7.1e-13 | 1e-9 |
| `C_loc^v` at h against 2h, relative | 8.9e-10 | 1e-6 |

The (a) difference's own asymmetry is 6.1e-9 where the golden's is 1.1e-10,
so its distance to the golden is the difference's error, not the golden's;
the likely source is `computed`'s SCF, which stops at a residual of 1e-9
where the golden's stops at 1e-11. A later bar against
`gradient_difference` sits above it.

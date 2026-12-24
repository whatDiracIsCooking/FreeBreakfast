# orbital_stage — the orbital stage to first order

`src/orbital_stage.rs`, checked by `tests/orbital_stage.rs` (#6591). What is
differentiated is `../../ccsd_gradient/notes/frozen.md`'s `orbital_stage`. It
has no equation of its own: the MP2 stage's tangent is
`../../mp2_hessian/notes/orbital_stage.md`'s, the like-index sets'
`transform_vv.md`'s.

## The surface

`orbital_stage_tangent(frozen, integrals, orbitals, stage, integrals_v,
orbitals_v) -> OrbitalStageTangent { mp2, like }`, the fields named as
`OrbitalStage`'s:

| Field | What | Read by |
|---|---|---|
| `mp2` | `mp2_hessian`'s `OrbitalStageTangent`: `localized`, `paos`, `slabs`, `metric` | the pair stage, the way back |
| `like` | `(μ̃ ν̃\|K)^v` and `(i j\|K)^v` | the pair stage |

`integrals_v` is `geometry::IntegralsTangent::new(integrals, origin, v)` and
`orbitals_v` borrows `orbital_response`'s result.

## Decisions

- **All three transformations read one `TransformInputsTangent`**, made from
  the integrals' tangent and the MP2 stage's. `P̃^v` and `C_loc^v` are formed
  once.
- **The two inputs' tangents are free arguments**, as `mp2_hessian`'s: the
  orbitals need not stay orthonormal.

## Results

h2o_dimer at the defaults, two seeded nuclear directions, the orbitals'
tangent `orbital_response`'s. Against the four-point difference over displaced
SCFs at 1e-3 bohr, the largest error over the largest element, the worse
direction, bar 1e-7:

| `C_core` | `C_val` | `F_ao` | `C_loc` | `(i μ̃\|K)` | `(μ̃ ν̃\|K)` | `(i j\|K)` | `P̃` | `S̃` | `F̃` | `F_ij` | V |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4.2e-9 | 4.1e-10 | 7.1e-11 | 1.2e-9 | 6.3e-9 | 2.3e-9 | 9.0e-10 | 3.1e-9 | 2.5e-9 | 3.2e-9 | 5.4e-10 | 1.6e-12 |

The first three hold the harness's frame to `orbital_response`'s.

The energy's own adjoints of the stage's result, paired with its tangent, bar
1e-8 of the derivative itself: against `orbitals_adjoint`'s result paired with
the inputs' tangent 2.0e-13, against `frozen_gradient` along v 8.6e-10. No
pair is dropped at the defaults, so the two are one number.

A planted mistake, `P̃^v` left out of the like-index sets, fails the test.

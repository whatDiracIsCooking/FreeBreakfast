# orbital_stage — the orbital stage to first order

`src/orbital_stage.rs`, checked by `tests/orbital_stage.rs` (#6113). The
method is `../../README.md`, "The Hessian", "The forward tangents"; what is
differentiated is `../../mp2_gradient/notes/frozen.md`'s `orbital_stage`.

## The surface

`orbital_stage_tangent(frozen, integrals, orbitals, stage, integrals_v,
orbitals_v)`, from `geometry`'s `IntegralsTangent` and an
`OrbitalInputsTangent { c_core, c_val, f_ao }`, borrowed from
`orbital_response`'s result, to an `OrbitalStageTangent`:

| Field | What | Read by |
|---|---|---|
| `slabs` | `(i μ̃\|K)^v`, `Slab::values`' layout | the pair stage |
| `paos` | `P̃^v`, `S̃^v`, `F̃^v`, the PAOs' normalization | the pair stage (`S̃^v`, `F̃^v`), the way back |
| `localized` | `C_loc^v`, `F_ij^v`, `D^{x,v}`, κ | the pair stage (`F_ij^v`), the way back |
| `metric` | `V^v` | the pair stage |

## The order

`localize_tangent` from `C_val^v`, `M^{x,v}` and `F_ao^v`; `projector_tangent`
from the core and the valence together, `S^v` and `F_ao^v`;
`transform_tangent` from `(μν|K)^v`, `C_loc^v` and `P̃^v`; `V^v` passed
through. `localize.md`, `projector.md` and `transform.md` have the equations;
this module has none of its own.

## Decisions

- **The result is a struct of its own**, not the pair stage's input type:
  the caller hands over the fields. `F_ij^v` is `localized.fock`, held once.
- **The orbitals' and the integrals' tangents are free arguments**, as the
  stage's inputs are: nothing uses `(Cᵀ S C)^v = 0`. A turn within the core
  or within the valence changes neither the slabs nor any other field, the
  LMOs and the PAOs being functions of the spans.
- **The start has no tangent**, though the stage builds it from C and S: it
  only picks the maximum (`localize.md`).

## What the tests show

At the harness's points at the default thresholds, two seeded nuclear
directions each, against the four-point difference of the stage over
displaced SCFs at 1e-3 bohr, `C_core^v`, `C_val^v` and `F_ao^v` the same
points' own difference; the largest elementwise error over the tangent's
largest element, the worse direction, bar 1e-6:

| Molecule | slabs | `P̃^v` | `S̃^v` | `F̃^v` | `F_ij^v` | `V^v` | the pairing |
|---|---|---|---|---|---|---|---|
| `h2o` | 4.0e-10 | 3.6e-11 | 4.1e-12 | 5.4e-12 | 2.0e-10 | 1.2e-12 | 1.5e-15 |
| `h2o_dimer` | 4.2e-10 | 2.0e-10 | 4.0e-12 | 4.6e-12 | 5.5e-10 | 1.6e-12 | 1.3e-15 |
| `butane` | 5.5e-9 | 4.7e-10 | 1.1e-10 | 1.3e-10 | 3.3e-11 | 3.4e-12 | 5.2e-14 |

The displaced SCFs stop at a residual of 1e-9, the harness's: taken from the
same four points, the inputs' tangents carry that residual as the outputs'
difference does, and it drops out to first order. The pairing is of seeded
adjoints of all six columns with `orbitals_adjoint`'s results, relative to
the largest term (bar 1e-8).

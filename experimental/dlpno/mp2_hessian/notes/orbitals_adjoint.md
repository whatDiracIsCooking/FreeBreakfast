# orbitals_adjoint — the orbital stage backwards, to first order

`src/orbitals_adjoint.rs`, checked by `tests/orbitals_adjoint.rs` (#6116).
The method is `../../README.md`, "The Hessian", "The reverse tangents"; what
is differentiated is `../../mp2_gradient/notes/orbitals.md`'s
`orbitals_adjoint`.

## The surface

- `StagePoint { frozen, integrals, orbitals, stage }`: the reference point,
  four references.
- `StageAdjoint::new(at, fit, paos, fock)`: the pair stage's adjoints at the
  reference, once for all directions. It runs `transform_adjoint` and keeps
  the slabs' adjoints, `C̄_loc`, and `P̄̃` with the slabs' part in it.
- `StageAdjoint::tangent(at, integrals_v, orbitals_v, stage_v, fit_v, paos_v,
  fock_v)`: one direction, `stage_v` being `orbital_stage_tangent`'s of the
  same `integrals_v` and `orbitals_v` (`orbital_stage.md`), the last three the
  pair stage's adjoints along v. The result is a `FrozenAdjoint` whose seven
  fields are the derivatives along v.

## The order

`transform_adjoint_tangent` into `C̄_loc^v`, `P̄̃^v` and `Γ^v`;
`projector_adjoint_tangent` into `C̄_occ^v`, `S̄^v` and `F̄_ao^v`;
`localize_adjoint_tangent` into the valence columns of `C̄_occ^v`, `M̄^v` and
the same `F̄_ao^v`; `V̄^v` passed through. The equations are those modules'
(`transform.md`, `projector.md`, `localize_adjoint.md`).

## Decisions

- **`StageAdjoint` borrows nothing** and the point is passed again with each
  direction, so that the caller can own the point and it together.
- **What the gradient's `orbitals_adjoint` forms on the way is formed
  again**, once: it consumes `P̄̃` and returns neither the filled one nor
  `C̄_loc`, and both enter the tangent beside their derivatives.
- **`Γ^v` is dense and one is held a direction**, as Γ is; the reference's Γ
  is made in `new`, which `transform_adjoint` does not let it leave out, and
  dropped.

## What the tests show

At the harness's points at the default thresholds, seeded adjoints of every
field of `PairInputs`. Held, against the four-point difference of
`orbitals_adjoint` over displaced SCFs at 1e-3 bohr; the largest elementwise
error over the tangent's largest element, bar 1e-6, the worse of two nuclear
directions, on butane one:

| Molecule | `C̄_core^v` | `C̄_val^v` | `F̄_ao^v` | `S̄^v` | `M̄^v` | `Γ^v` |
|---|---|---|---|---|---|---|
| `h2o` | 4.5e-10 | 7.7e-10 | 3.4e-11 | 6.1e-10 | 6.9e-10 | 2.6e-10 |
| `h2o_dimer` | 5.2e-9 | 1.2e-9 | 1.3e-10 | 8.7e-9 | 1.5e-9 | 6.1e-10 |
| `butane` | 2.8e-9 | 9.6e-11 | 1.5e-10 | 2.9e-9 | 1.3e-9 | 1.5e-10 |

`C̄_core^v` and `C̄_val^v` are compared as they are, with no contraction to
take a mix out: the harness carries a displaced point's core and valence
onto the reference's, and `OrbitalInputsTangent` is in that frame
(`harness.md`).

The result is linear in the adjoints put in, so what their tangents add is
`orbitals_adjoint` of those: to 2.6e-12 (bar 1e-9, two solves at 1e-11).

The Hessian-vector product is symmetric between every two of the nuclear
directions and a seeded one of the seven arguments themselves, with C not
kept orthonormal, to 6.6e-14 of the largest term (bar 1e-7).

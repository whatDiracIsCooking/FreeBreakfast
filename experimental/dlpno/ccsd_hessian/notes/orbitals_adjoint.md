# orbitals_adjoint — the orbital stage backwards, to first order

`src/orbitals_adjoint.rs`, checked by `tests/orbitals_adjoint.rs` (#6592).
What is differentiated is `../../ccsd_gradient/notes/orbitals.md`'s
`orbitals_adjoint`; the shape is `../../mp2_hessian/notes/orbitals_adjoint.md`'s,
with two more integral sets.

## The surface

- `StagePoint { frozen, integrals, orbitals, stage }`: the reference point,
  four references.
- `StageAdjoint::new(at, source, paos, fock)`: the pair stage's adjoints at the
  reference, `PairsAdjoint`'s fields, once for all directions.
- `StageAdjoint::tangent(at, integrals_v, orbitals_v, stage_v, source_v,
  paos_v, fock_v)`: one direction, a `FrozenAdjoint` whose seven fields are the
  derivatives along v. `stage_v` is `orbital_stage_tangent`'s of the same
  `integrals_v` and `orbitals_v`.
- `StageAdjoint::right_hand_side(..)`, the same arguments: the tangent with the
  localization's first-order multipliers left out, and their right-hand side
  `r^v`, for `interchange`. What is left out of `⟨u, H v⟩` is `−⟨r^v, κ^u⟩`,
  κ^u being `stage_u.mp2.localized.turn`. The zero-order multipliers are still
  solved for.

## The order

`mp2_hessian`'s `transform_adjoint_tangent` and then
`transform_like_adjoint_tangent`, both into one `C̄_loc^v`, one `P̃̄^v` and one
`Γ^v`; `projector_adjoint_tangent` into `C̄_occ^v`, `S̄^v` and `F̄_ao^v`; the
localization's into the valence columns of `C̄_occ^v`, `M̄^v` and the same
`F̄_ao^v`; `V̄^v` passed through.

## Decisions

- **The composition is written here and not taken from `mp2_hessian`**: its
  `StageAdjoint` makes `C̄_loc` from the slabs alone and has no place for the
  like-index sets' share, which must be in before the localization's solve.
- **`StageAdjoint` borrows nothing** and the point is passed again with each
  direction, so the caller can own both.
- **The dropped pairs are not in it**: `crude`'s adjoints are added after.

## Results

h2o_dimer at the defaults, seeded adjoints of everything the pair stage reads,
two nuclear directions, the orbitals' tangent `orbital_response`'s. Held,
against the four-point difference of `orbitals_adjoint` over displaced SCFs at
1e-3 bohr, the worse direction, bar 1e-7:

| `C̄_core^v` | `C̄_val^v` | `F̄_ao^v` | `S̄^v` | `M̄^v` | `Γ^v` |
|---|---|---|---|---|---|
| 2.0e-8 | 1.2e-8 | 1.9e-9 | 4.1e-8 | 1.8e-9 | 2.2e-9 |

| Check | Measured | Bar |
|---|---|---|
| the adjoints moving: what their tangents add is `orbitals_adjoint` of them | 1.4e-12 | 1e-9 |
| the like-index sets' adjoints zero: `mp2_hessian::orbitals_adjoint`'s | equal | 1e-12 |
| `⟨u, H v⟩` against `⟨v, H u⟩`, of the largest term | 5.9e-15 | 1e-8 |
| `right_hand_side` with `−⟨r^v, κ^u⟩` added against `tangent` | 4.6e-16 | 1e-8 |

A planted mistake, the like-index sets left out of `StageAdjoint::new`, fails
the test.

# orbitals — the orbital stage, backwards

`src/orbitals.rs`, checked by `tests/orbitals.rs` (#6217). It reverses
`frozen::orbital_stage` (`frozen.md`): `../../mp2_gradient/notes/orbitals.md`'s
stage with two more integral sets.

## The order

The forward's, reversed, each step one module's adjoint and each called once:

1. `mp2_gradient::transform::transform_adjoint`, `(i μ̃|K)`, and
   `transform_vv::transform_like_adjoint`, `(μ̃ ν̃|K)` and `(i j|K)`: into one
   `C̄_loc`, one `P̃̄` and one Γ.
2. `pao::projector_adjoint`: `P̃̄`, `S̃̄`, `F̃̄` to `C̄_occ`, `S̄` and `F̄_ao`;
   `C̄_occ` is split at the core.
3. `localize::localize_adjoint`: `C̄_loc` and `F̄_ij` to `C̄_val`, `F̄_ao` and the
   dipoles', added to what step 2 left.

The metric's passes through. The result is `mp2_gradient::orbitals`'
`FrozenAdjoint`: `explicit::explicit_gradient` and `gradient::relax` take it
unchanged.

## Decisions

- **The pieces are called here**, not `mp2_gradient::orbitals::orbitals_adjoint`:
  that one takes the half slabs' adjoint alone and starts `C̄_loc` and Γ at
  zero, and calling it beside a second pass for the new sets would solve for
  the localization's multipliers twice.
- **`source` is `blocks::SourceAdjoint`**, the pair stage's own accumulator,
  taken by value, as `paos` is.

## Results

The dot-product test at seeded weights over every element of the stage's
result, at orbitals converged to 1e-12 and at the default thresholds; the
four-point stencil and its steps are the MP2 stage's (1e-5 in C and S, 1e-1 in
`F_ao`, 1e-3 in the dipoles). The error is over the argument's adjoint's
largest element, bar 1e-6:

| | `C_core` | `C_val` | `F_ao` | S | dipoles | Γ | Γ elsewhere |
|---|---|---|---|---|---|---|---|
| h2o_dimer | 2.6e-10 | 8.3e-13 | 1.1e-15 | 2.6e-12 | 3.5e-11 | 2.3e-14 | 9.9e-14 |
| butane | 1.5e-11 | 7.7e-12 | 1.7e-15 | 7.1e-12 | 1.1e-10 | 1.9e-14 | 8.9e-14 |

Butane's case is 22 orbital stages, two minutes on two threads of a 4-core
cloud box that other builds were using.

Γ: `Σ Γ (μν|K)` against `⟨w, sets⟩`, relative, bar 1e-10. The integrals are
computed where they are read and cannot be moved by a step, but the sets are
linear in them: "elsewhere" is the same Γ against the integrals of the atoms
moved by up to half a bohr, everything else held.

With both like-index sets' adjoints zero every output is
`mp2_gradient::orbitals::orbitals_adjoint`'s to the bit (h2o_dimer, bar 1e-14);
with them, every output but `F̄_ao` and the metric's changes.

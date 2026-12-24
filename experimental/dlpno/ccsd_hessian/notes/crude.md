# crude — the dropped pairs' energy derivative to first order

`src/crude.rs`, checked by `tests/crude.rs` (#6589). The method is
`../../README.md`, "The CCSD Hessian", "The pair stage backwards, to first
order"; what is differentiated is `../../ccsd_gradient/notes/crude.md`'s
`crude_adjoint`.

A dropped pair has no partner and no PNO, so with nothing kept `ΔE_PNO` is the
pair's whole-domain energy, and `ΔE_crude` is the energy of
`../../mp2_gradient`'s two stages over `choices`' `Frozen`. Its Hessian is then
`../../mp2_hessian`'s, stage by stage, and no equation is written here.

## The surface

- `CrudePoint { frozen, integrals, orbitals }`: `crude_adjoint`'s arguments.
- `CrudeReference::new(at)`: the pass there, kept for every direction.
- `.tangent(at, integrals_v, orbitals_v)`: `CrudeTangent { energy, adjoint,
  asymmetry }`; `adjoint` is a `FrozenAdjoint`, to be added to the kept pairs'
  before the relaxation and the geometry.
- `.right_hand_side(..)`: the same without the localization's first-order
  multipliers, and their right-hand side, for the interchanged Hessian.

## One direction

`orbital_stage_tangent`, `pair_stage_tangent`, `pairs_adjoint_tangent`, then
`StageAdjoint::tangent`. The residual's equations have no unknown, so the only
solves are the localization's.

## Decisions

- **`mp2_gradient::pairs::pairs_adjoint` makes the reference**, not
  `crude_adjoint`'s own loop, which keeps no intermediate: the tangent is that
  function's. The two agree, in the test, to 5.8e-12 on h2o_dimer.
- **The arguments' tangents are free of one another**, as `mp2_hessian`'s.
- **The dropped and the kept pairs share the localization**: one C_val, one
  start, one first-order turn. Their right-hand sides add.
- **A domain's antisymmetric part** is refused above `mp2_hessian`'s 1e-6 and
  its largest returned.
- **No pair dropped**: no stage runs, and every array is there, zero.

## What the tests show

`t_cut_pairs` = 1e-3, nine pairs dropped in each molecule. Four-point
differences of `crude_adjoint`, elementwise, over the field's largest element,
the worst of `ΔE_crude^v` and the seven fields. The bar is 1e-7.

| Moved, h2o_dimer | h | h / 10 | h | 10 h |
|---|---|---|---|---|
| `C_core` | 1e-6 | 1.8e-8 | 3.2e-9 | 5.5e-8 |
| `C_val` | 1e-5 | 3.7e-8 | 1.5e-9 | 1.2e-6 |
| `F_ao` | 1e-3 | 2.2e-9 | 5.5e-11 | 1.2e-7 |
| S | 1e-5 | 2.1e-8 | 2.2e-9 | 7.8e-8 |
| dipoles | 1e-2 | 5.3e-8 | 5.6e-9 | 3.8e-5 |
| `(μν\|K)` | 1e-2 | 3.3e-11 | 6.0e-11 | 5.1e-9 |
| metric | 1e-4 | 5.9e-8 | 3.4e-9 | 5.4e-10 |

| All seven at once | h / 3 | h | 3 h |
|---|---|---|---|
| h2o_dimer | 2.1e-8 | 1.7e-9 | 1.1e-7 |
| butane | 2.3e-8 | 2.7e-9 | 1.7e-7 |

With no step in them:

| Check | h2o_dimer | butane | Bar |
|---|---|---|---|
| `ΔE_crude^v` against the adjoint paired with v | 3.5e-10 | 2.9e-11 | 1e-9 |
| `H v` symmetric, every two of the eight directions | 1.9e-11 | 6.8e-11 | 1e-7 |

The first is through two solves stopped at 1e-11, worst along the dipoles,
where one of them is the whole answer; hence its bar.

**Butane is differenced along the joint direction alone.** Its core PAOs, almost
all projected out, leave little room for a step: along `C_core` the worst error
is 2.2e-7 at 1e-7, rounding in the metric's adjoint, and 2.9e-5 at 1e-6,
truncation. The joint direction has less of `C_core` in it.

**The multipliers' solve in a difference.** `localize_adjoint` solves to 1e-11
of its right-hand side, and what that leaves in `M̄` moves with the arguments:
differenced, it is a share of `M̄^v` that no step makes small, 7e-8 to 2e-7
along C, `F_ao` and S on h2o_dimer and 2e-6 along the metric. The test refines
the solve once at every displaced point: `C_valᵀ C̄_val` is symmetric but for
the solve's defect, so `localize_adjoint` of `C̄_val` itself is the correction.
A difference of the whole gradient meets the same floor in `⟨M̄, M^x⟩`.

**The stored tensor.** `crude_adjoint` computes `(μν|K)` as it goes, so moving
it takes the same stages over a stored one: to 1.5e-10 of `crude_adjoint` at
the reference (bar 1e-9), from tensors 7e-16 apart.

**Planted**, each turning the test red: the metric's tangent, or `F_ij`'s, left
out of the pair stage's inputs.

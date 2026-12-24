# blocks — a pair's fitted blocks, backwards

`src/blocks.rs`, checked by `tests/blocks.rs` on `tests/common/`'s seeded
integrals (#6202). It reverses `Source::blocks` and `Source::slab` of
`../../ccsd/src/pno_integrals.rs`; the equations are `../../README.md`, "The
CCSD gradient", "The fitted blocks".

## The surface

| Forward | Reverse | Into |
|---|---|---|
| `Source::blocks`, and the metric of `fitted_coulomb` | `blocks_adjoint` | the slabs, the metric, `(μ̃ ν̃\|K)`, `(i j\|K)`; `Q̄` |
| `Source::slab`, so `singles_slabs` | `slab_adjoint` | LMO i's slab; `Q̄` |

`SourceAdjoint` is a `Source`'s: `fit`, the `mp2_gradient::local_fit::FitAdjoint`
the exchange blocks of the PNOs' own making add into too, and `like`, the two
packed sets in the forward's own container, what `transform_vv` goes on from.

`blocks_adjoint` takes the undressed set's adjoint, `dress`' result, and the
singles' vector X, to make j again. X's own adjoint is
`dress::fitted_coulomb_adjoint`'s: between them the two are j's whole
reverse, L in the one and X in the other.

## Decisions

- **No derivative of a Cholesky factor**, for the digest's reason. So the
  result is wrong for a function that is not one of `Bᵀ B` and `Bᵀ j`, and
  **M's asymmetry is returned** for the caller to bound:
  `‖M − Mᵀ‖ / 2 ‖M‖` in Frobenius norms.
- **`eo` and `vo` are added into `oo` and `ov` first**, before M. They are
  copies of them, so M is the same sum over fewer products. A dressed set
  handed in as `blocks` is refused by a contract, `eo == oo`.
- **`slab_adjoint` takes one slab's buffer**, not a `SourceAdjoint`: for
  `singles_slabs` and for a k of a pair's list alike.
- **An element outside a map takes nothing**: a PAO or an aux function
  missing from a slab, or a member missing from a shell's list. Both orders
  of a like pair land in its one packed element.

## Results

Four-point differences of a seeded `½ ⟨G, Bᵀ B⟩ + ⟨g, Bᵀ j⟩` over all five blocks'
columns, every pair of the system with an orbital and every LMO's second set.
The whole fitting set's metric has condition number 1e4. The linear inputs
and Q at a step of 1/8, over `Σ |x̄ v|`; the metric at 1e-2 of its smallest
eigenvalue, over its adjoint's largest element:

| | Worst | Bar |
|---|---|---|
| `(i μ̃\|K)` | 5.7e-15 | 1e-10 |
| `(μ̃ ν̃\|K)` | 1.5e-14 | 1e-10 |
| `(i j\|K)` | 5.4e-14 | 1e-10 |
| Q | 2.0e-15 | 1e-10 |
| the metric | 3.8e-11 | 1e-7 |
| M's asymmetry | 2.8e-16 | 1e-12 |
| the same, one block's adjoint or `j̄` left out: the smallest | 3.9e-2 | above 1e-3 |

`slab_adjoint`: the slab 3.6e-16, Q 6.7e-16.

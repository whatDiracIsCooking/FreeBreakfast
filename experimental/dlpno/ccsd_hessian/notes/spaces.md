# spaces — the overlaps, carries and Fock blocks to first order, both ways

`src/spaces.rs`, checked by `tests/spaces.rs` on `../ccsd_gradient`'s seeded
system (#6576). The method is `../../README.md`, "The CCSD Hessian", "The
spaces to first order"; what is differentiated is
`../../ccsd_gradient/notes/spaces.md`'s table and `orbitals_adjoint`.

## The surface

| Here | The derivative of |
|---|---|
| `overlaps_tangent` | every `Space::overlap` and every space's `Qᵀ F̃ Q`, whole |
| `orbitals_adjoint_tangent` | `orbitals_adjoint` |
| `MovingBases::{overlap, carried, sandwiched, gathered, singles_in_pair, singles_in_single}` | `Bases`', `r2_ring`'s and `Equations`' of the same name |
| the same names with `_adjoint` | `ccsd_gradient::spaces`' of the same name |

`Moving` is an array with its derivative, `x` and `v`; `MovingBases` is the
`Bases` with the overlaps' derivative, a `SpacesAdjoint` of values as
`overlaps_tangent` returns it. A carry takes and returns `Moving` arrays, so
a product of several factors is written once and reads as the function does:
`ring` and `ring_adjoint` are written in them.

## Decisions

- **`v` and `spaces_v` are `Option`s, `None` for zero**, and no product is
  formed with a `None`. The iterations' path, where the amplitudes alone
  move, is the same code with every other derivative `None`, and costs a
  product for the value and one for the derivative.
- **The adjoints add derivatives alone** to `out_v` and `t1_bar_v`: the
  values are `ccsd_gradient`'s own functions' to give, once a point. What an
  adjoint returns is moving, because the next step multiplies by both.
- **A term linear in what moves is the original called again**: `S x^v`,
  `t̄` and `S̄` from `ȳ^v`, and each of `S^{x,y,v}`'s three. A carry's `S^v x` is
  its own product: `Bases::carried` returns x for p = q, where the
  derivative of the identity is zero.
- **`orbitals_adjoint_tangent` has its own sum over the couplings.** `S̃̄` and
  `F̃̄` are quadratic in the orbitals, so no replacement gives their
  derivative, and `Y^v` is needed beside Y. The spaces run as the original's
  do: a few at a time, summed in order.
- **A space with itself** has no entry in either container, so nothing moves
  there; LMO i's singles space against the pair ii's does.

## Results

Eight-point stencil at 1/8, exact to degree eight; each input moved alone
and then all together; the largest error over the derivative's largest
element, bar 1e-10:

| | Forward | Backward |
|---|---|---|
| `carried`, every (p, q) both ways | 1.7e-15 | 2.4e-15 |
| `sandwiched`, the same | 5.6e-14 | 5.3e-15 |
| `gathered`, every (p, q, r) | 1.5e-13 | 2.1e-12 |
| the singles in a pair | 1.5e-15 | 1.7e-15 |
| the singles in an LMO's space | 1.2e-15 | 9.0e-16 |
| the overlaps and Fock blocks, in Q, `S̃`, `F̃` | 1.6e-15 | |
| `Q̄^v`, in Q, `S̃`, `F̃`, `S̄` and `f̄` | | 1.9e-15 |
| `S̃̄^v` and `F̃̄^v` | | 1.5e-15 |

The overlaps' adjoints are in the backward column, and the same to the bit
is returned without them. Taken out by hand, each fails its case: `S^v x` of
`carried` by 1, `Q_xᵀ S̃ Q_y^v` by 0.64, `S̃^v Y` of `Q̄^v` by 1.

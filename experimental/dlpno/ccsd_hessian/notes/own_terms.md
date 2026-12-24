# own_terms — the ladder and the ring's exchange part to first order

`src/own_terms.rs`, checked by `tests/own_terms.rs` on the seeded system
(#6582). The method is `../../README.md`, "The CCSD Hessian", "The residual
to first order, both ways"; what is differentiated is
`../../ccsd/notes/r2_ladder.md`'s and `r2_ring.md`'s terms and
`../../ccsd_gradient/notes/own_terms.md`'s adjoints.

## The surface

| Function | Tangent of |
|---|---|
| `ladder_tangent` | `r2_ladder::ladder_term` |
| `exchange_part_tangent` | `r2_ring::exchange_part` |
| `ladder_adjoint_tangent` | `ccsd_gradient::own_terms::ladder_adjoint` |
| `exchange_part_adjoint_tangent` | the same module's `exchange_part_adjoint` |

**An argument that moves is given with its tangent**, `[x, x_v]`, or
`(x, x_v)` when the tangent has the layout and not the type: a dressed set's
is a `BlocksAdjoint`, the overlaps' a `SpacesAdjoint`, in the bases' place as
`(bases, Option<spaces_v>)`. `None` is overlaps held still, the solve's
`J x`. Otherwise a signature is the original's, and its accumulators take the
tangent. `fock`, `singles` and `dress` follow this.

## Decisions

- **Each function is the original with every factor carried beside its
  tangent.** `product` gives `a b` and `a^v b + a b^v`, `product_v` the second
  alone, for the last product of a term, whose value nobody reads. So the
  ladder's `Y = B t` and `Ȳ = Λ B`, and the exchange part's `(k e|ac)~`, `T^e`,
  `T̄^e` and `Ī^e`, are each made once.
- **The carries are here for now.** `sandwiched_tangent` and
  `sandwiched_adjoint_tangent` are crate-private, five and ten lines over
  `Bases`' own carries; `fock` takes them too. `spaces` (#6576) has the
  public ones.
- **The parts in the multiplier need no function here.** Both reverses are
  linear in Λ: at `t`, B and S fixed, the tangent is the original at `Λ^v`.

**The cost.** The ladder forwards is five products of `X n³` to the original's
two; backwards twelve to its five. The exchange part's products with the
blocks are under three times its original's, each way, and a carry with its
tangent is eight half carries to two.

## Results

Eight-point stencil at 1/8, exact to degree eight, element by element, over
the largest element of the output array; every strong pair, each input array
moved alone (the five blocks, t, every overlap, and backwards Λ), then all of
them together. Bar 1e-10.

| | alone | together |
|---|---|---|
| the ladder | 2.4e-15 | 1.4e-15 |
| the ladder backwards, `t̄` and `B̄` | 5.5e-15 | 4.7e-15 |
| the exchange part | 2.8e-14 | 1.5e-15 |
| the exchange part backwards, `t̄`, `B̄` and `S̄` | 3.4e-14 | 1.3e-15 |

`t̄^v` is the same to the bit with and without the blocks' and the overlaps'
accumulators. Two mistakes were planted by hand and taken out: `S^v` left out
of `S̄^v` fails the exchange part's reverse alone, and `a b^v` left out of the
product rule fails both tests.

`tests/moved/mod.rs` is the check, shared by the four modules' tests.

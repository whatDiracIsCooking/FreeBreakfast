# fock — the one-index terms and the hole–hole ladder to first order

`src/fock.rs`, checked by `tests/fock.rs` on the seeded system (#6583). The
method is `../../README.md`, "The CCSD Hessian", "The residual to first order,
both ways"; what is differentiated is `../../ccsd/notes/r2_fock.md`'s three
steps and `../../ccsd_gradient/notes/fock.md`'s.

## The steps

| Forwards | |
|---|---|
| `parts_tangent` | of `r2_fock::parts`; the Fock blocks enter by their tangent alone |
| `r2_fock::hole_fock` | itself of the parts' tangents, being linear |
| `fock_term_tangent` | of `r2_fock::fock_term` |

| Backwards | |
|---|---|
| `fock_term_adjoint_tangent` | of `fock_term_adjoint`, into a `CouplingsAdjoint` of tangents |
| `fock::hole_fock_adjoint` | itself on that one |
| `parts_adjoint_tangent` | of `parts_adjoint`, into a `PairOut` |
| `exchange_adjoint_tangent` | of `exchange_adjoint`, public as there: the ring and the energy use it |

`CouplingsTangent` is `Couplings`' three arrays that move. An argument is
given with its tangent as in `own_terms.md`.

## Decisions

- **`parts_adjoint_tangent` needs the parts' adjoint too**, not its tangent
  alone: the adjoint is bilinear in it and the blocks. So a caller holds one
  `CouplingsAdjoint` at the point, from `fock_term_adjoint` and
  `hole_fock_adjoint` at Λ, for all its directions.
- **A neighbour's coefficients are made in one place** (`Neighbour`), with
  their tangents, and both directions read them: forwards as `c₀ t_q + c₁
  t_qᵀ`, backwards that and where each coefficient's adjoint goes. `brackets`
  is the gradient's private function again.
- **`f_cut` is refused above zero**, both ways: a skipped coupling steps. The
  forward term has no such refusal, since it is not differentiated there.
- **The carries** are `own_terms`' two. A neighbour takes two forwards and
  three backwards, each with its tangent, as the originals do.

## Results

Eight-point stencil at 1/8, exact to degree eight, over the largest element of
the output array; each input array moved alone, then all together. Bar 1e-10.
The term at every strong pair, the parts at every pair, the composed over all
of them, in the parts or the blocks and Fock blocks, G, the doubles and the
overlaps, and backwards the multiplier:

| | alone | together |
|---|---|---|
| one pair's term | 7.9e-13 | 1.6e-15 |
| the term backwards | 2.5e-13 | 6.6e-15 |
| one pair's parts | 1.8e-15 | 1.0e-15 |
| the parts backwards | 5.4e-15 | 1.6e-15 |
| `(ia\|jb)` backwards | 5.5e-15 | 1.5e-15 |
| the three composed | 3.2e-13 | 1.1e-15 |
| the three composed, backwards | 4.4e-12 | 5.1e-15 |

One array is zero by cancellation: a diagonal pair's t is symmetric, so
`u = t` and in the coefficient of a `t_ik` its `(0c|kd)` share of W is `hole`'s
of G. Both derivatives of `t̄_ik` in pair ii's `B_kc`, where no other term
reads them, are then rounding, 1e-12 of `t̄_ik` or less, which `tests/moved`
takes as zero.

What `with_ov` and the overlaps' accumulator leave out changes nothing else,
to the bit. Three mistakes were planted by hand and taken out: `c^v t` left
out forwards, `c^v Z` left out backwards, and `K̄^v` left out of
`exchange_adjoint_tangent`'s argument; each fails the step's test and the
composed one.

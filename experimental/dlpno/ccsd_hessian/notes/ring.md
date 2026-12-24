# ring — the ring terms to first order

`src/ring.rs`, checked by `tests/ring.rs` on `../ccsd_gradient`'s seeded
system (#6584). The method is `../../README.md`, "The CCSD Hessian", "The
residual to first order, both ways"; what is differentiated is
`../../ccsd/notes/r2_ring.md`'s `parts` and `ring_term`. The term's part with
`(ki|ac)` in the pair's own space is `own_terms`', the reverse
`ring_adjoint`'s.

## The surface

| Here | The derivative of |
|---|---|
| `parts_tangent(blocks, blocks_v)` | `r2_ring::parts`: a pair's `RingParts` |
| `ring_term_tangent(bases, p, at, at_v)` | `r2_ring::ring_term`: `R_p^v` |

`at` is `ccsd_gradient::ring::RingPoint`, every pair's integrals and doubles;
`at_v` a `RingDirection` of the same two and the overlaps' `SpacesAdjoint`,
each an `Option`. `J x` is the call with `parts` and `t2`, or `t2` alone where
the integrals stand still.

## The nest

The function's own, over `spaces::Moving` arrays: every factor carries its
derivative, so a product up to a moved factor is formed once and used by all
that follow. `M^C_k` and `M^D_k` are summed over l with `M^{C,v}_k` and
`M^{D,v}_k`, and meet `t_jk` and `t_jk^v` after the sum, once a k. No third
occupied sum appears.

Products of `n × n` matrices a (k, l), both halves together:

| | forward | everything moving | t alone |
|---|---|---|---|
| `a S₂`, `· b`, two carries | 8 | 24 | 16 |

Three times the function with five factors moving, not five times: a
product `a b` and its derivative are three products whatever a and b are
made of.

## Decisions

- **One body for the value and the derivative.** The value of M is needed in
  any case, as `t_jk^v` multiplies it; the last products of a k form values
  no one reads, outside the sum over l.
- **`RingDirection` and what it reads are `ring_adjoint`'s too**, so the two
  take the same direction.

## Results

Eight-point stencil at 1/8, exact to degree eight, at every strong pair;
each input moved alone and then all together; the largest error over the
derivative's largest element, bar 1e-10. The linear part has every `(kc|ld)`
and its derivative zero, the quadratic every `D⁰`:

| | integrals | doubles | overlaps | all |
|---|---|---|---|---|
| linear | 2.6e-15 | 1.7e-15 | 1.3e-15 | 1.0e-15 |
| quadratic | 2.0e-15 | 1.6e-15 | 4.8e-15 | 2.1e-15 |
| the whole term | 1.3e-15 | 3.4e-15 | 2.5e-15 | 1.5e-15 |

One pair's integrals, each block alone and all: 1.1e-15.

Taken out by hand, each fails its case: `S₂^v` by 0.41, `M^v` by 1, `B_j^v` of
`(ia|jb)` by 0.42.

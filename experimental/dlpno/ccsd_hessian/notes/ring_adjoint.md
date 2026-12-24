# ring_adjoint — the tangent of the ring terms backwards

`src/ring_adjoint.rs`, checked by `tests/ring_adjoint.rs` on
`../ccsd_gradient`'s seeded system (#6585). The method is `../../README.md`,
"The CCSD Hessian", "The residual to first order, both ways"; what is
differentiated is `../../ccsd_gradient/notes/ring.md`'s two adjoints.

## The surface

| Here | The derivative of what this adds |
|---|---|
| `ring_term_adjoint_tangent` | `ring_term_adjoint`, in Λ, the integrals, the doubles and the overlaps |
| `parts_adjoint_tangent` | `parts_adjoint`, in the dressed blocks and the pair's `RingParts` adjoint |

The multiplier is a `spaces::Moving`: Λ and `Λ^v`, `None` where it stands
still. `at` and `at_v` are `ring`'s. The outputs are the gradient's own
containers and get derivatives alone; the values are `ring_term_adjoint`'s.

## The nest

`ccsd_gradient`'s, over `Moving` arrays, run once a pair:

1. at each k, `M̄ = Ȳ S₃ t_jkᵀ` and `M̄^v` before the sum over l;
2. at each l, `x = a S₂ b` and its share of M, both with their derivatives,
   `x̄ = S₁ᵀ M̄ S₄` with its, and from them the derivatives of everything of il
   and kl and of three overlaps' adjoints;
3. after it `t̄_jk^v = (Mᵀ Ȳ S₃)^v` and `S̄₃^v`, from M and `M^v` whole.

`M^C`, `M^D` and their derivatives are formed once a (k, l). Products of
`n × n` matrices a (k, l), both halves together, everything moving:

| | the gradient's | here |
|---|---|---|
| that a later one reads: `S₂ b`, `a ·`, four carries, `a S₂`, `x̄ bᵀ` | 16 | 48 |
| the last: `ā`, `b̄`, three `S̄` | 10 | 20 |
| | 26 | 68 |

2.6 times `ring_term_adjoint` with its overlaps: a last product forms its
derivative and not its value.

## Decisions

- **`parts_adjoint_tangent` is two calls** of `parts_adjoint`, linear in the
  blocks and in its multiplier: once with each replaced.
- **`t̄_ii^v` is as it falls**, as in the gradient: only its symmetric part has
  a meaning.
- **For Λ alone moving** a caller has the original with `Λ^v` in Λ's place,
  and the first-order multipliers' solve uses it; this function gives the
  same and costs the values besides.

## Results

Eight-point stencil at 1/8, exact to degree eight, at every strong pair;
each input moved alone and then all together; the largest error over the
derivative's largest element in the adjoints of the integrals, the doubles
and the overlaps, bar 1e-10. The linear part has every `(kc|ld)` and its
derivative zero, the quadratic every `D⁰`:

| Moved | linear | quadratic | the whole term |
|---|---|---|---|
| the integrals | 1.7e-15 | 2.0e-15 | 2.0e-15 |
| the doubles | 1.7e-15 | 3.4e-15 | 2.0e-15 |
| the overlaps | 1.6e-15 | 2.4e-15 | 2.2e-15 |
| Λ | 1.9e-15 | 3.0e-15 | 1.6e-15 |
| all | 1.0e-15 | 1.0e-15 | 9.2e-16 |

The integrals' adjoint does not read the integrals, nor the linear part's
`t̄` the doubles: both derivatives are exactly zero. Without the overlaps'
adjoint the rest is the same to the bit. One pair's integrals, with and
without `B̄_kc`: 1.1e-15.

Taken out by hand, each fails its case: `(S₂ b)^v` by 1, `M̄^v` by 0.5, the
blocks' derivative in `parts_adjoint` by 1.

# lambda — the first-order multipliers

`src/lambda.rs`, checked by `tests/lambda.rs` (#6595). The method is
`../../README.md`, "The CCSD Hessian", "The multipliers to first order".

## The surface

All three take a `residual::Reverse`, the point at t and λ, and a
`residual::Along`, `t^v` (`amplitudes::solve`'s, the weak pairs' in it) with
every input:

- `source(reverse, along)`: `s^v = (∂E_CCSD/∂t)^v + (Jᵀ)^v λ`, nothing solved.
  A weak pair's is `t̄_w^v` at `λ^v = 0`. It is what the interchange pairs with
  `t^x`.
- `weak_tangent(reverse, along, weak, t_bar_v)`: `λ_w^v`, `f̄^v` and
  `−⟨λ_w, t_w⟩^v` of every weak pair, `weak` being the reference's
  `Multipliers::weak`. With the source's doubles for `t_bar_v` they are those
  at `λ^v = 0`, the interchange's again.
- `solve(reverse, along, weak, residual, max_iterations)`:
  `Jᵀ λ^v = −s^v`, then `weak_tangent` of `s^v + Jᵀ λ^v`. It returns
  `ccsd_gradient::lambda::Multipliers`, every field a derivative; its
  `lambda` goes into `Reverse::adjoint_tangent` as it is.

## Decisions

- **`Jᵀ` is `ccsd_gradient::residual::Point::transpose`**, made once a solve;
  the loop is `amplitudes`' `iterate`, as `ccsd_gradient::lambda::solve`
  takes no right-hand side but the energy's.
- **`t̄_w^v` is the last iteration's sum**, weak pairs and all: no further
  transpose.
- **`Λ_ii^v` is symmetric by `sym(t̄_ii^v)`**, taken before each update.
  `source` is as it falls: a pairing with a symmetric `t_ii^x` reads that part
  alone.
- **An `Along` with its inputs at rest is an error**: the energy's part has
  no form for it, and no caller has such a direction.

## Results

As `amplitudes.md`'s: the harness's points at the defaults, every input
moving at once along one seeded direction, t and then λ solved again to 1e-13
at the stencil's four points. The error is over the largest element, bar 1e-7:

| | h2o | h2o_dimer |
|---|---|---|
| `λ_i^v` | 1.5e-9 | 1.1e-9 |
| `Λ_ij^v`, strong | 7.8e-11 | 6.9e-11 |
| `λ_w^v` | none | 2.7e-10 |
| a weak pair's `f̄^v` and `−⟨λ_w, t_w⟩^v` | none | 1.7e-9, 1.9e-9 |
| `s^v`, singles | 2.6e-10 | 4.5e-10 |
| `s^v`, strong pairs | 5.9e-12 | 1.1e-11 |
| `s^v`, weak pairs | none | 4.8e-11 |
| updates, λ's own beside them | 29, 26 | 29, 31 |
| the norm of `Jᵀ λ^v + s^v`, bar 1e-12 | 5.1e-13 | 6.3e-13 |

`s^v` is held against the same difference of `∂E_CCSD/∂t + Jᵀ λ` at the
reference's λ. The last norm is the same with `(Jᵀ λ)^v` formed whole by
`Reverse::transpose_tangent` along `λ^v`.

Planted, each fails: `t^v` left out of the energy's part, `λ_i^v` by 7.8e-2;
`Jᵀ λ^v` left out of `t̄_w^v`, `λ_w^v` by 0.69.

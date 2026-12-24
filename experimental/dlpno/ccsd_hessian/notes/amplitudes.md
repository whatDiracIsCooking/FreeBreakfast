# amplitudes — the first-order amplitudes

`src/amplitudes.rs`, checked by `tests/amplitudes.rs` (#6594). The method is
`../../README.md`, "The CCSD Hessian", "The amplitudes to first order".

## The surface

- `solve(point, inputs_v, exchange_v, residual, max_iterations)`:
  `J t^v = −R^{(v)}` at the converged amplitudes of a `residual::Point`,
  returned as `AmplitudesTangent { t, iterations, residual }`. `t` has every
  pair's, so it goes into `Point::along` as it is.
- `weak_tangent(equations, t, inputs_v, exchange_v)`: the weak pairs' `t_w^v`
  alone, which `solve` makes first.

`exchange_v` is one array a pair: a weak pair's `k^v` in its PNOs, which no
other input has; a strong pair's is not read and may be empty.

## Decisions

- **The right-hand side is one call**: `residual_tangent` with every input
  moving and, in t, the weak pairs' `t_w^v` alone.
- **One loop for both solves**, `iterate`: J here, `Jᵀ` in `lambda`. It is
  `ccsd_gradient::lambda::solve`'s, which makes the energy's right-hand side
  inside and takes no other: from zero, `Equations::updated` for the division
  by Δ, DIIS over the last eight.
- **It stops at a norm of 1e-12 absolute**, the callers' argument, as t's and
  λ's solves do.
- **`t_ii^v` is symmetric by the residual's symmetric part**, taken before
  each update.

## Results

The harness's points at the defaults, t to 1e-13. Every input moves at once
along one seeded direction, elements to 0.05, that keeps what ties the inputs
(`tests/inputs/mod.rs`); t is solved again at the four points of the stencil,
2.5e-3 apart, the weak pairs' by their own equation with f whole. The error is
over the largest element, bar 1e-7:

| | h2o | h2o_dimer |
|---|---|---|
| `t_i^v` | 3.0e-9 | 6.4e-9 |
| `t_ij^v`, strong | 7.7e-10 | 4.5e-10 |
| `t_ij^v`, weak | none | 2.1e-14 |
| updates, t's own from its start beside them | 29, 24 | 28, 29 |
| the norm of `J t^v + R^{(v)}`, bar 1e-12 | 5.1e-13 | 6.3e-13 |

That norm is the same with `R^v` formed in one call along all of `t^v` and
the inputs.

Planted, each fails: `t_w^v` left out of the right-hand side, by the one-call
norm; `F_jj^v` left out of a weak pair's equation, `t_i^v` by 2.6e-4.

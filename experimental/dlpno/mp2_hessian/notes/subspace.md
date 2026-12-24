# subspace — the PNO space's response adjoint to first order

`src/subspace.rs`, checked by `tests/subspace.rs` (#6107). The method is
`../../README.md`, "The Hessian", "The reverse tangents"; what is
differentiated is `../../mp2_gradient/notes/pno.md`'s `subspace`.

## The equations

U the kept and X the dropped eigenvectors of D, `W = Uᵀ d`. With both
spaces in their transported frame, `U^v = X θ`, `X^v = −U θᵀ`, `W^v = 0`
(`pno.md`), D's blocks `N_k = Uᵀ D U` and `N_x = Xᵀ D X` are diagonal at the
reference and move by `Uᵀ D^v U` and `Xᵀ D^v X`, whole. The adjoint is

    D̄ = sym(X Y Uᵀ),   Y N_k − N_x Y = Xᵀ d̄ Wᵀ,

and its derivative

    Y^v N_k − N_x Y^v = Xᵀ d̄^v Wᵀ − θ Uᵀ d̄ Wᵀ − Y N_k^v + N_x^v Y,
    D̄^v = sym(X Y^v Uᵀ − U θᵀ Y Uᵀ + X Y θᵀ Xᵀ).

Both equations are solved by dividing by `n_a − n_x`. Written with D's
blocks whole instead of their eigenvalues, the derivative never asks a
vector of either set to stay an eigenvector, so no `1 / (n_a − n_b)` or
`1 / (n_x − n_y)` appears and an exact degeneracy inside a set is no special
case. θ and Y each carry the gap once and `Y^v` divides by it again: it is
squared.

## Decisions

- **It takes `pno`'s `Cut`**, which `pnos_tangent` returns, and decomposes
  nothing; θ is in it, so `d^v` is not an argument of its own. The gap error
  is `pnos_tangent`'s, and this function cannot fail.
- **D̄ is returned beside `D̄^v`**, both being needed by `density`'s tangent
  and D̄ being an intermediate here.
- **The study's two numbers** are `largest`, the largest `|Y^v|`, and `gap`,
  the occupations' own (not relative). `Y^v`'s elements depend on the
  eigenvectors' choice inside a degenerate set, D̄^v does not.

## What the tests show

100 seeded densities a test, `Q diag(n) Qᵀ`, n in 5..=20, the largest
occupation 1 and the gap at the cut 1e-2, moving along a unit direction; `d̄`
the derivative of a quadratic function of `d dᵀ` with a moving coefficient.
Five-point difference at step 1e-4, the largest elementwise error over
`D̄^v`'s largest element, bar 1e-6:

| h | 4e-4 | 2e-4 | 1e-4 | 5e-5 | 2.5e-5 | 1e-5 |
|---|---|---|---|---|---|---|
| random occupations | 5.6e-6 | 3.5e-7 | **2.2e-8** | 1.4e-9 | 8.8e-10 | 2.1e-9 |
| two kept and two dropped exactly equal | 1.9e-5 | 1.2e-6 | **7.4e-8** | 4.7e-9 | 3.3e-10 | 7.7e-10 |

A factor of 16 per halving down to the rounding: the error is the
stencil's. `D̄^v` is symmetric to the bit, and zero with every PNO kept or
none.

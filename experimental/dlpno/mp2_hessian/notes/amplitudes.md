# amplitudes — the first-order residual equations

`src/amplitudes.rs`, checked by `tests/amplitudes.rs` (#6094). The method is
`../../README.md`, "The Hessian", "The forward tangents"; the equations are
`../../mp2/notes/residual.md`'s and their partials
`../../mp2_gradient/notes/residual.md`'s.

`R(T) = K + L T = 0` with L linear, so `L T^v = −(K^v + L^v T)`. Per pair,
with X the partner's amplitudes as its term reads them:

    K^v + L^v T = K^v + f^v T + T f^v − (F_ii^v + F_jj^v) T
                  − Σ [F_pq^v S X Sᵀ + F_pq (S^v X Sᵀ + S X S^vᵀ)].

## The surface

- `EquationsTangent { fock, pairs }` and `PairTangent { exchange,
  virtual_fock, kj, ik }`: the inputs along v, laid out as `Equations` and
  the gradient's `PairPartials`. `f^v` is the whole block: the frames are
  transported with no rotation within a kept set, so f does not stay a
  diagonal.
- `right_hand_side(equations, t, tangent)`.
- `solve_tangent(equations, t, tangent, solver)`: `T^v`, the updates made and
  the residual left.
- `energy_tangent(partials, tangent)`: the iterated energy's derivative.

## Decisions

- **The solve is `residual::solve`**, on a copy of the equations whose K is
  the right-hand side: the operator, the Jacobi updates and DIIS are the
  forward's, and nothing of them is copied.
- **`energy_tangent` takes the gradient's `Partials`**, which the pair stage
  has at hand, not the amplitudes: the functional is stationary, so no `T^v`
  enters.
- **A coupling below `f_cut` has no first-order term**, as it has no
  zeroth-order one; the gradient and the Hessian run at `f_cut = 0`.
- **The error of `T` enters `T^v`**: `L^v δT` is a source the residual does
  not see. T is to be solved as tightly as `T^v`.

## What the tests show

100 seeded sets of equations, 2 to 6 occupied, spaces of up to 12, every
input moving at once; four-point difference of the solve at step 1e-3, both
solves to 1e-13. The displaced f is diagonalized pair by pair and the
amplitudes carried back. Worst, relative to the largest element, bar 1e-6:

| Quantity | Error |
|---|---|
| `T^v` | 1.9e-11 |
| `E^v` | 1.1e-10 |

The residual of `T^v` in its own equations, recomputed by the forward's
`residual`: 9.9e-14 against the 1e-13 asked, 8 updates at most. The skipped
couplings are checked by removing their partners.

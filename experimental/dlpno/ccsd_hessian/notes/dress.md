# dress — the T1 dressing and its Coulomb vector to first order

`src/dress.rs`, checked by `tests/dress.rs` on the seeded system (#6579). The
method is `../../README.md`, "The CCSD Hessian", "The residual to first order,
both ways" and "The fitted blocks in the symmetric K frame"; what is
differentiated is `../../ccsd/notes/dress.md`'s dressing and
`../../ccsd_gradient/notes/dress.md`'s three steps backwards.

## The surface

| Function | Tangent of |
|---|---|
| `dress_tangent` | `dress`: `(B̃^v, F̃^v)`, as `(BlocksAdjoint, FockAdjoint)` |
| `dress_adjoint_tangent` | `dress_adjoint`: `t̄^v`, `j̄^v`, and the undressed `B̄^v`, `F̄^v` into `out` |
| `coulomb_tangent` | `coulomb`: `X^v = X[t^v] + X[(m c\|K)^v]` |
| `coulomb_adjoint_tangent` | `coulomb_adjoint` |

An argument is given with its tangent as in `own_terms.md`; the slabs' is
their values', `None` for slabs held still.

## Decisions

- **`j^v` comes with the blocks**, as the `coulomb` of the undressed set's
  tangent. `j = L⁻¹ 2X` is in the K frame of its set's blocks and turns with
  them, so what makes `B^v` makes `j^v` (`blocks`, #6578). At a metric at rest,
  the solve's `J x`, it is `fitted_coulomb` of `X^v`. Backwards, `j̄^v` goes out
  as the adjoint's `j̄` does, and `x̄^v = L⁻ᵀ j̄^v − ½ V⁻¹ V^v x̄` is `blocks`'
  again, or `fitted_coulomb_adjoint` itself without the metric's move.
- **The dressed set is read, not made again**: `F̃_kc`, `F̃_ke` and `B̃_ke` are
  factors of the last two steps, and `F'_ac = F̃_ac + t F̃_kc`.
- **The undressed Fock blocks are no argument**, only their tangent: the
  dressing is linear in them.
- **No shortcut at zero singles.** The forward returns its arguments there and
  its tangent is still `B_ac t^v`, `j^v·B` and so on.
- **The Coulomb vector has no body of its own**: it and its adjoint are linear
  in each argument, so its functions are called with one replaced. A slab
  replaced is copied, one array the size of the slabs.

## Results

Eight-point stencil at 1/8, exact to degree eight, over the largest element of
the output array; each input array moved alone (the five blocks, F's four, t
and X, and backwards the nine adjoints), then all together. Bar 1e-10. Every
kept pair, the one with no orbital too, and every LMO's second set, at seeded
singles and X up to 0.05, either one zero, and both zero.

| | alone | together |
|---|---|---|
| the dressing, singles or X not zero | 3.1e-13 | 1.4e-14 |
| the dressing, both zero | 3.2e-13 | 3.1e-15 |
| backwards, singles or X not zero | 2.7e-11 | 8.5e-14 |
| backwards, both zero | 7.6e-14 | 1.9e-15 |
| `coulomb` | 1.4e-15 | 6.4e-16 |
| `coulomb` backwards | 4.8e-15 | 3.7e-15 |

The 2.7e-11 is one array of the one-orbital pair, the next 3.7e-12: the error
is 2e-15 of the array's value and the derivative 7e-5 of it, being of second
order in singles of 0.05.

`t̄^v` and `j̄^v` are the same to the bit without `out`. Three mistakes were
planted by hand and taken out: `F̃_ac` for `F'_ac` forwards, `(t F̃_kc)^v` left
out of `F'_ac^v` backwards, and `(m c|K)^v X̄` left out of `t̄_m^v`; each fails
its test.

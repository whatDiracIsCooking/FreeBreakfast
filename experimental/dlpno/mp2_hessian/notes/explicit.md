# explicit — the integrals' second derivatives, contracted

`src/explicit.rs`, checked by `tests/explicit.rs` (#6105). It
differentiates `../../mp2_gradient/notes/explicit.md`'s
`explicit_gradient` along v; the method is `../../README.md`, "The
Hessian", "Forward over reverse".

## The equations

    Σ_X [ ⟨X̄^v, X^(x)⟩ + Σ_y ⟨X̄, X^(xy)⟩ v_y ],   X = S, M^x, M^y, M^z, (μν|K), (K|L).

The first half is `explicit_gradient` itself, linear in the adjoints, at
their tangents. The second is a matrix over x and y that no direction
enters, `explicit_hessian`, formed once:

| Term | From |
|---|---|
| `overlap` | `fb-integrals-host`'s `overlap_hessian` at `S̄` |
| `dipoles` | its `moment_hessian` at order 1, once per `M̄^c`, component c kept |
| `three_center` | `host_scf`'s `three_center_hessian::contract_gamma` at the packed Γ |
| `metric` | `fb-integrals-host`'s `metric_hessian` at the full `V̄` |

## The surface

- `explicit_hessian(&integrals, origin, &adjoint) -> ExplicitHessian`: the
  four `3N × 3N` matrices, `terms()` by the gradient's names and `total()`.
  Of the `FrozenAdjoint` it reads `overlap`, `dipoles`, `gamma` and
  `metric`.
- `explicit_gradient_tangent(&integrals, origin, &adjoint_v, &hessian, v)
  -> ExplicitGradient`: the whole derivative along v, term by term.

## Decisions

- **The energy-weighted density has no argument of its own.** Its
  `⟨C W̄ Cᵀ, S^(xy)⟩` is the overlap's term at another matrix, so a caller
  adds `C W̄ Cᵀ` to `adjoint.overlap`, and its tangent to
  `adjoint_v.overlap`, and gets both of its terms; or leaves it out and
  gets this module's derivative alone.
- **The packed metric adjoint is unpacked with halves off the diagonal**: it
  holds the sum of both orders, and `metric_hessian` sums over both.
- **The dipoles' origin is fixed**, so their matrix's rows do not sum to
  zero over the atoms: moving every atom by t along k adds `t S` to `M^k`,
  so the sum is `⟨M̄^k, S^(x)⟩`. The other three terms do not see a
  translation.

## Results

Seeded random adjoints, an origin off the atoms, host only. (a) is the
four-point difference of `explicit_gradient` at 1e-3 bohr, over every
coordinate of h2o and two directions of h2o_dimer, with the adjoint held
and, on the dimer, moving too; bar 1e-8 of the largest element. The
identities' bar is 1e-10 of it, the translation of the dipoles being the one
above.

| Term | (a), h2o | (a), h2o_dimer | asymmetry | translation |
|---|---|---|---|---|
| overlap | 6.5e-13 | 1.5e-12 | 0 | 7.9e-17 |
| dipoles | 1.2e-12 | 1.0e-11 | 0 | 1.9e-15 |
| three-centre | 4.8e-12 | 1.3e-11 | 1.9e-16 | 3.3e-15 |
| metric | 2.0e-12 | 3.0e-12 | 0 | 1.0e-16 |

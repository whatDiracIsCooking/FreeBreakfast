# pno_adjoint — the closed-form PNO adjoints to first order

`src/pno_adjoint.rs`, checked by `tests/pno_adjoint.rs` (#6108). The method
is `../../README.md`, "The Hessian", "The reverse tangents"; what is
differentiated is `../../mp2_gradient/notes/pno.md`'s closed-form half.

## The pieces

Each function adds the derivative along v of what its namesake there adds,
in the same `InputAdjoint` and `PnoAdjoint` layouts, X̄ being the adjoint of
`dᵀ k d`:

- `exchange_tangent`: `K̄^v += (d X̄ dᵀ)^v`, `d̄^v += (k d X̄ᵀ + kᵀ d X̄)^v`.
- `pair_energy_tangent`: T and `T^v` are `pno::amplitudes_tangent`'s of the
  pair's inputs in its PNOs, `dᵀ k d`, e and their derivatives; then
  `2 T̃^v`, `D[T]^v` and `−2 ⟨T̃, T^v⟩`, `T → T̃` being self-adjoint.
- `correction_tangent`: the same in the PAOs, less `pair_energy_tangent`.
- `absorb_fock_tangent`: `d̄^v += 2 (φ^v d f̄ + φ d^v f̄ + φ d f̄^v)`,
  `φ̄^v += (d f̄ dᵀ)^v`, `f̄^v ← 0`.
- `density_tangent`: `T̄^v` by the product rule, then
  `λ^v = [T̄^v − φ^v λ − λ φ^v + (F_ii^v + F_jj^v) λ] / Δ`, and `K̄^v`,
  `F̄^v`, `φ̄^v` from λ, T and their derivatives.

`subspace`'s is `subspace.md`'s; `canonical` is not an energy's and has no
tangent.

In the pair stage, for one pair, beside the gradient's own pass: a
`PnoAdjoint` of `(T_Dᵀ Q̄)^v` and the Hylleraas `f̄^v`; `exchange_tangent`
with the Hylleraas `K̄` and `K̄^v`; `correction_tangent`;
`absorb_fock_tangent`, handed the `f̄` that `absorb_fock` is about to zero;
the symmetry check on `(dᵀ d̄)^v = d^vᵀ d̄ + dᵀ d̄^v`; `subspace_tangent`;
`density_tangent`.

## Decisions

- **φ and f are read whole.** At the reference they are `diag(ε)` and
  `diag(e)`, which the gradient's functions use; their derivatives are not
  diagonal in the frame used, so λ is the solution of an equation in φ and
  not a quotient, and is differentiated as that.
- **`d^v` and `f^v` are any**: nothing here assumes `dᵀ d^v = 0` or
  `dᵀ d = 1`, so the tests move them freely.
- **`correction_tangent` and `density_tangent` take `AmplitudesTangent`**,
  which the forward tangent already made for the pair.

## What the tests show

100 seeded cases a test, n in 5..=20, one in four diagonal, all of a
function's inputs moving at once along directions of their own (φ and f
along whole symmetric matrices, the adjoint run where they are diagonal and
its outputs carried back). Five-point difference at step 1e-4, the largest
elementwise error over that output's largest element, bar 1e-6. Worst:

| Function | `K̄` | `φ̄` | `F̄_ii`, `F̄_jj` | `d̄` | `f̄` |
|---|---|---|---|---|---|
| `exchange_tangent` | 1.1e-10 | | | 5.8e-11 | |
| `pair_energy_tangent` | 1.4e-10 | | 9.6e-10 | 9.1e-11 | 1.2e-10 |
| `correction_tangent` | 1.0e-10 | 1.5e-10 | 2.5e-9 | 9.1e-11 | 9.4e-11 |
| `absorb_fock_tangent` | | 1.2e-10 | | 1.8e-10 | |
| `density_tangent` | 8.2e-11 | 7.6e-11 | 9.0e-10 | | |

The chain for `ε_ij[PNO]` as a function of (k, φ, `F_ii`, `F_jj`), D and the
PNOs following, `subspace_tangent` among its steps, two seeded directions a
pair; both are identities, bar 1e-10 relative:

| | `⟨a, H b⟩ − ⟨b, H a⟩` | `(dᵀ d̄)^v`'s antisymmetric part, of `d̄^v` |
|---|---|---|
| every PNO kept | 2.6e-14 | 2.6e-15 |
| cut at the widest gap | 8.7e-13 | 1.1e-15 |

The second row holds all three modules at once: `pno`, `subspace` and this
one, with the space responding.

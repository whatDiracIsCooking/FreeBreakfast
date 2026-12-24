# energy — the energy's partials and the weak pairs, to first order

`src/energy.rs`, checked by `tests/energy.rs` on `common`'s seeded system
(#6587). The method is `../../README.md`, "The CCSD Hessian", "The amplitudes
to first order" and "The multipliers to first order"; what is differentiated
is `../../ccsd_gradient/notes/energy.md`'s.

## The surface

- `pair_energy_adjoint_tangent(equations, p, (blocks_v, spaces_v), [t, t^v],
  t_bar_v, out_v)`: a strong pair's `t̄^v`, both singles', `B̄_kc^v` of its
  undressed blocks and `S̄^{k,ij,v}`. `out_v` is an option, as the gradient's.
- `energy_adjoint_tangent(equations, (blocks_v, spaces_v), [t, t^v])`:
  `(∂E_CCSD/∂t)^v`, every pair's, what the first-order multipliers' source
  starts from.
- `WeakPoint { energies, shift, fock_v, shift_v }`: a weak pair's equation in
  its PNOs and its coefficients along v, `shift = F_ii + F_jj`.
  - `amplitudes_tangent(t, k^v)`: `t_w^v`.
  - `adjoint_tangent([t, t^v], weak, t̄^v)`: `WeakAdjoint` along v, `λ_w^v`,
    `f̄^v` and `−⟨λ, t⟩^v`, from the reference's `weak`.

## Decisions

- **One equation, two unknowns.** t solves
  `s + f x + x f − (F_ii + F_jj) x = 0` with `s = k` and λ solves it with
  `s = t̄`, so `λ^v` is `amplitudes_tangent(λ, t̄^v)`.
- **`mp2_hessian::pno::amplitudes_tangent` is not what `t_w^v` calls**, though
  it is the same division: it makes t from k again, and the pair density and
  its tangent with it, and at λ's turn there is no k, nor a `t̄` kept by
  `lambda::Multipliers`.
- **`K^v` is made here from `ov`'s tangent**: `Equations::exchange` is
  `B_iᵀ B_j` and has no tangent of its own to be handed.
- **`f^v` is whole.** The PNOs are canonical at the reference alone.
- **`E_weak`'s partials' tangents are `pno::pao_energy_tangent`** (`pno.md`),
  beside the pair's chain that adds them, and checked there.
- **`WeakAdjoint::element` along v is the caller's to add**, to `F̄_ii^v` and
  to `F̄_jj^v`, as in the gradient.

## What the tests show

Elementwise, over each output array's largest element. A strong pair's
partials, every array of the input moved alone, then all together; an array
the tangent leaves zero has a zero difference to the bit:

| Moved | Worst | Bar |
|---|---|---|
| t | 4.9e-14 | 1e-10 |
| the undressed blocks | 1.5e-14 | 1e-10 |
| the overlaps | 9.5e-14 | 1e-10 |
| all | 1.4e-14 | 1e-10 |
| every pair at once, `(∂E/∂t)^v` | 7.8e-16 | 1e-10 |

With everything moving, `S L[Bᵀ B] Sᵀ t` is of degree five, for which the
four-point stencil is not exact (2e-2 at `common`'s step). The one here has
six points and is, to degree six.

A weak pair, in every i ≠ j pair's space, the same stencil at 2e-3:

| Moved | `t^v` | `λ^v` | `f̄^v` | `−⟨λ, t⟩^v` | Bar |
|---|---|---|---|---|---|
| k | 1.4e-13 | 0 | 1.7e-13 | 2.6e-13 | 1e-7 |
| f | 5.1e-12 | 4.2e-12 | 3.8e-12 | 1.1e-11 | 1e-7 |
| `F_ii + F_jj` | 3.5e-13 | 2.8e-13 | 2.3e-13 | 2.7e-13 | 1e-7 |
| `t̄` | 0 | 2.3e-13 | 2.3e-13 | 1.2e-12 | 1e-7 |
| all | 1.0e-12 | 1.9e-12 | 1.4e-12 | 2.5e-12 | 1e-7 |

**Planted**, each turning the tests red: `S^v` left out of the carried
singles; `B^v K̄` left out of `B̄^v`; `(F_ii^v + F_jj^v) t` left out of the weak
equation.

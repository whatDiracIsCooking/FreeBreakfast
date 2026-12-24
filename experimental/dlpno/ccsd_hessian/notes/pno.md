# pno — two cuts of one density to first order, both ways

`src/pno.rs`, checked by `tests/pno.rs` (#6581). The method is
`../../README.md`, "The CCSD Hessian", "The spaces to first order" and "The
pair stage backwards, to first order"; what is differentiated is
`../../ccsd_gradient/notes/pno.md`'s. Every piece is `../../mp2_hessian`'s
(`pno.md`, `pno_adjoint.md`, `subspace.md` there), called in this order.

## The surface

`PointTangent` is `ccsd_gradient::pno::Point` along v, three references.

- `input_tangent(at, domain_v, fitted_v, [F_ii^v, F_jj^v])`: the PNO stage's
  `PnoInputTangent`, `k^v = (T_Dᵀ K T_D)^v` and the domain's `φ^v`.
- `pair_tangent(at, at_v, pair, single)`: a `PairTangent`, the amplitudes'
  and D's tangent once and a `CutTangent` a space (`PnosTangent` and `Q^v`).
  `ΔE_PNO^v` is `mp2_hessian::pno::correction_tangent` of the pair's.
- `pair_adjoint_tangent(at, at_v, amplitudes, pair, single, [own, own_v],
  response)`: a space is a `KeptSpaceTangent`, its `KeptSpace`, its cut and
  `Q̄^v`. The answer is `still`, `pair_adjoint`'s own, and `along`, its
  derivative, both `PairAdjoint`.
- `pao_energy_tangent(input, amplitudes, out_v)`: `E_weak`'s partials along v,
  `K̄^v += 2 T̃^v`, `φ̄^v += D^v`, `F̄_ii^v`, `F̄_jj^v −= 2 ⟨T̃^v, T⟩`.

## Decisions

- **`still` comes with `along`.** The chain needs k̄, d̄ and f̄ between its
  steps, which `pair_adjoint` does not return, so each step is the gradient's
  and then its tangent. The two that follow, `invariant_domain_adjoint_tangent`
  and `exchange_block_adjoint_tangent`, read `[x̄, x̄^v]`, so the caller does not
  run `pair_adjoint` again.
- **A tangent is in its adjoint's containers**: `own_v` is an `Own`, `along` a
  `PairAdjoint`. A weak pair's `own_v` is `k̄^v = λ_w^v` and `f̄^v` from
  `energy`, which also has the Fock elements' share, the caller's to add.
- **What is folded where** is the gradient's: the residual's Fock blocks are
  in `Q̄` and `Q̄^v`, and only the pair's own `f̄`, `f̄^v` are absorbed here.
- **Each cut has its own `subspace_tangent`**, over its own gap, and the sums
  of `D̄` and `D̄^v` go through one `density_tangent`.
- **`(dᵀ d̄)^v` is reported, not used.** The response reads `Xᵀ d̄^v` alone;
  inside a kept space `d̄^v` has only a symmetric part to give, the frame's
  rotation being any. The antisymmetric part is returned in `along`'s
  `kept_asymmetry`, over the largest of the two terms and of `dᵀ d̄`, and not
  refused: how large it may be is the pair stage's to say, as in the gradient.
- **`response` leaves out a space's share of `D̄` and `D̄^v` in `along`**, for
  `pairs_adjoint`'s check that the difference sees it. `still` is always
  whole.

## What the tests show

60 seeded pairs a kind, m in 4..=14 PAOs over up to 4 more redundant ones, a
gap of at least 1e-2 of the largest occupation at both cuts. K, F̃, `T_D` and
the Fock elements move alone along unit directions, then together; five-point
differences, elementwise, over the tangent's largest element. The bar is 1e-7.
Worst over every kind:

| Moved | `d dᵀ`, `d f dᵀ`, `d k dᵀ`, `Q Qᵀ` | `T̄_D`, `φ̄`, `K̄`, `F̄` |
|---|---|---|
| K | 2.6e-10 | 1.2e-8 |
| F̃ | 6.3e-10 | 1.6e-8 |
| `T_D` | 5.9e-10 | 2.2e-8 |
| `F_ii`, `F_jj` | 9.6e-10 | 9.6e-10 |
| all | 7.1e-10 | 2.6e-9 |

The kinds: a diagonal pair with both spaces; an off-diagonal one, strong and
weak; a weak one with no PNO; and spaces that drop, or keep, nothing. A strong
pair with nothing dropped does not depend on K or the Fock elements, so there
the error is held at 1e-7 itself.

| Check | Worst | Bar |
|---|---|---|
| two equal cuts against one with the summed `Q̄` | 3.9e-13 | 1e-10 |
| `(dᵀ d̄)^v` antisymmetric | 1.5e-15 | 1e-11 |
| `still` against `pair_adjoint` | 1.3e-15 | 1e-12 |

**The step** is a pair's own, at `x = |D^v| h / gap` of 5e-3 (`|D^v|` by a
bound). The worst of either side over the same pairs:

| x | 2e-2 | 1e-2 | 5e-3 | 2.5e-3 | 5e-4 |
|---|---|---|---|---|---|
| forwards | 3.3e-8 | 2.1e-9 | 9.6e-10 | 2.0e-9 | 6.2e-9 |
| back | 4.8e-7 | 2.6e-8 | 2.2e-8 | 8.3e-8 | 2.1e-7 |

truncation, 16-fold a halving, on the left and rounding on the right.

**Planted**, each turning the tests red: `D̄^v` left out of the response;
`D[T]^v` left out of `pao_energy_tangent`; a weak pair's `f̄^v` left out. In
the suite itself, either space's response left out is off by more than 1e-3.

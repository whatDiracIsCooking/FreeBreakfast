# blocks — a pair's fitted blocks to first order, both ways

`src/blocks.rs`, checked by `tests/blocks.rs` on `../ccsd_gradient`'s seeded
integrals (#6578). The method is `../../README.md`, "The CCSD Hessian", "The
fitted blocks in the symmetric K frame"; what is differentiated is
`Source::blocks`, `Source::slab` and `fitted_coulomb` of `../../ccsd`, and
`../../ccsd_gradient/notes/blocks.md`'s two adjoints.

## The equations

With `L^v = ½ V^v L⁻ᵀ` made once a set,

    B^v = L⁻¹ (I^v − L^v B),            j^v = L⁻¹ (2 X^v − L^v j),
    Ī^v = L⁻ᵀ B̄^v − H Ī,                H = L⁻ᵀ L^vᵀ = ½ V⁻¹ V^v,
    V̄^v = −½ [L⁻ᵀ M^v L⁻¹ − H W − (H W)ᵀ],   W = L⁻ᵀ M L⁻¹,

the digest's equations with Y written out: `−½ (Σ Ī Yᵀ)^v` is the third
line, and M and `M^v` are what the symmetry check needs anyway.

## The surface

| Here | The derivative of |
|---|---|
| `blocks_tangent` | `Source::blocks`: a `PairBlocks` of `B^v`, its `metric` `L^v` |
| `fitted_coulomb_tangent` | `dress::fitted_coulomb`, in the same frame |
| `slab_tangent` | `Source::slab`, so of `singles_slabs` |
| `blocks_adjoint_tangent` | `blocks_adjoint`, into a `SourceAdjoint` and a `Q̄` |
| `slab_adjoint_tangent` | `slab_adjoint` |

The integrals' derivative is a `Source` of `(i μ̃|K)^v`, `(μ̃ ν̃|K)^v`,
`(i j|K)^v` and `V^v` over the source's own lists: `Source::slab` and
`LikePairs::block` then cut it as they cut the integrals. `FittedSet` is what
the adjoint reads of a set, and `at_v` is the same struct of derivatives.

## Decisions

- **`L^v` is returned as the blocks' `metric`.** It is a full matrix, not a
  triangle, and `L^v Lᵀ + L L^vᵀ = V^v`. `fitted_coulomb_tangent` and the
  adjoint read it, so no one forms `V^v` over a domain twice, and the
  dressing, which copies the metric, may hand on a dressed set.
- **`B^v` alone has no difference to be held to**, being in its own K frame.
  `B̄^v` must be in the same one: for a function of `Cᵀ C` it is, whenever it
  is formed from `B^v`.
- **The asymmetry returned** is `M^v`'s, over the largest of its two halves'
  norms and M's: M, because along a translation every derivative is rounding
  and has no size of its own, as `mp2_hessian::domain_adjoint` has it.
- **`slab_adjoint_tangent` is three calls** of `slab_adjoint`, one argument
  replaced in each. Two of them form an output that is no part of the
  derivative; it goes to a scratch buffer.

## Results

Four-point differences at 2.5e-3 of `Cᵀ C` (C the columns of the five blocks
and j) and of `blocks_adjoint` from the partials of `½ ⟨G, Cᵀ C⟩`, every pair
with an orbital and every LMO's second set, a metric of condition number 1e4.
Largest error over the largest element, bar 1e-7:

| Moved | `Cᵀ C` | the reverse's five outputs |
|---|---|---|
| V | 8.0e-10 | 2.2e-9 |
| `(i μ̃\|K)` | 8.0e-14 | 3.6e-13 |
| `(μ̃ ν̃\|K)` | 9.1e-14 | 1.1e-12 |
| `(i j\|K)` | 7.6e-14 | 4.6e-13 |
| Q | 1.4e-13 | 7.4e-13 |
| X | 2.0e-13 | 2.0e-12 |
| `B̄`, through G | 0 | 1.4e-12 |
| all | 3.7e-9 | 4.2e-9 |

`M^v`'s asymmetry is 3.7e-16 at most, bar 1e-10; with one block's adjoint or
`j̄` left out it is 6.9e-2 at least. The slab's values, its adjoint and `Q̄`,
by a stencil at 1/8: 1.2e-15, 1.2e-15, 1.9e-15, bar 1e-10.

Taken out by hand, each fails its case: `L^v B` by 1, one `H W` of `V̄^v` by
0.25, `Q^v` in the slab's adjoint by 0.93.

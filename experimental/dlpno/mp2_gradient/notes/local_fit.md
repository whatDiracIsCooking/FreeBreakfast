# local_fit — the adjoint of a pair's exchange block (#5757)

`src/local_fit.rs`, checked by `tests/local_fit.rs`. It reverses
`../mp2/src/local_fit.rs` (`../../mp2/notes/local_fit.md`).

`K^ij = B^i V⁻¹ (B^j)ᵀ` over the pair's PAO and fitting lists. With
`X_i = V⁻¹ (B^i)ᵀ` (aux × PAO):

    B̄^i = K̄ X_jᵀ,  B̄^j = K̄ᵀ X_iᵀ,  V̄ = −sym(X_i K̄ X_jᵀ)

## The surface

- `FitAdjoint { slabs, metric }`, caller-owned: per LMO its slab's adjoint
  in `Slab::values`' layout over that slab's own lists, and the metric's in
  the packed lower triangle `df_metric::metric` returns.
  `FitAdjoint::zeros(slabs, metric.len())` makes one; the pair loop keeps
  one per thread and sums them.
- `exchange_block_adjoint([i, j], slabs, paos, aux, metric, k_bar, out)`:
  the forward's lists, with every LMO's slab in place of the pair's two.

## Decided

- **Slabs by LMO index**, not two `&mut` buffers: a diagonal pair's two
  sides are one buffer, which two exclusive borrows cannot express, and
  the pair loop indexes by LMO anyway. For `i = j` both `K̄ Xᵀ` and
  `K̄ᵀ Xᵀ` land in it; `K̄` need not be symmetric.
- **The packed metric holds the sum of both orders** off the diagonal, the
  package's convention, so a contraction with the stored triangle's
  derivative needs no factor of two.
- **One factorization per pair**: `V [X_i, X_j] = [B^iᵀ, B^jᵀ]` is one
  solve, and a diagonal pair's has one side.
- **The contracts are always on**, as the forward's: a list missing from a
  slab would add to a wrong row with no panic.
- `positions` and `contains` are `fb_dlpno_mp2::local_fit`'s, made public
  for this: the scatter must find what the gather found.

## Checked by

40 seeded cases each, one in four a diagonal pair, slabs over unsorted
supersets of the pair's lists, κ(V) = 1e6; the difference of
`⟨K̄, K⟩` along a unit direction, relative to the adjoint's largest element:

| Check | Bar | Worst seen |
|---|---|---|
| the two slabs, step 1 (exact) | 1e-10 | 6.6e-15 |
| a diagonal pair's one slab, step 1 (exact) | 1e-10 | 1.2e-15 |
| the metric, step 1e-2 of its smallest eigenvalue | 1e-5 | 7.8e-9 |
| one slab against the sum of two equal ones, and a second call adding | 1e-10 | 3.3e-16 |

**The metric's step.** The issue names 1e-6 of the smallest eigenvalue.
K changes by about that fraction of itself there, while each evaluation
carries `ε κ(V)` = 2e-10 of rounding, so the difference is good to about
1e-4 and no better. The error falls as 1/h up to 1e-2 and rises as h² past
it, so the step is 1e-2 and the bar is unchanged:

| Step / λ_min | 1e-6 | 1e-5 | 1e-4 | 1e-3 | 1e-2 | 1e-1 |
|---|---|---|---|---|---|---|
| error | 5.0e-5 | 5.9e-6 | 3.7e-7 | 3.9e-8 | 7.8e-9 | 7.6e-7 |

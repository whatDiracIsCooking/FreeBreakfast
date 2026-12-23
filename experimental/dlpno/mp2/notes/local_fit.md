# local_fit — a pair's exchange block from its fitting domain (#5533)

`src/local_fit.rs`: paper I's local density fit (Eqs. 15–16),

`K^ij_μ̃ν̃ = (i μ̃|j ν̃) ≈ Σ_{K,L ∈ {ij}} (i μ̃|K) [V_(ij)⁻¹]_KL (L|j ν̃)`,

`{ij} = L(i→K) ∪ L(j→K)` the pair's fitting domain (`Domains::pair_aux`),
`V_(ij)` the Coulomb metric's block over it, μ̃ and ν̃ over the pair
domain (`Domains::pair_pao`).

## The surface

- `Slab { values, paos, aux }`: one orbital's `(i μ̃|K)`, column-major
  `paos.len() × aux.len()`, PAO index fastest, over the orbital's own
  lists in any order — the layout `transform` stores per LMO (its extended
  domains, which hold every one of its pairs' lists).
- `metric_block(metric, aux)`: `V_(ij)` in `aux`'s order, read from the
  packed lower triangle `fb_integrals_host::df_metric::metric` returns.
  The global metric is never unpacked.
- `exchange_block(pair, i, j, paos, aux, metric) -> Result<Vec<f64>>`:
  `K^ij`, column-major `paos.len() × paos.len()`.

## How

Gather `B^i` (`paos × aux`) and `(B^j)ᵀ` (`aux × paos`) out of the slabs
by each list's positions (a sorted copy of the slab's list and a binary
search, so the slab may be in any order), gather `V_(ij)`, then
`X = V_(ij)⁻¹ (B^j)ᵀ` by `linalg::cholesky_solve` (Cholesky and two
triangular solves, never `V⁻¹` or `V^{-1/2}`), and `K = B^i X`. A pair
with `i = j` passes the same slab twice.

## Decided

- **The contracts are always on** (`#[requires]`): each slab's size and
  that the pair's lists are in the slabs' lists. A missing member would
  otherwise read a wrong row in release with no panic; the check is a
  sort and a search per list, `O(n log n)` against the solve's `O(n_K³)`.
- **A metric block that is not positive definite** is
  `Error::numerical`, its context `pair (i, j)` (the `pair` argument,
  used for nothing else).
- **One factorization per call**, the pair's own: `K^ji = (K^ij)ᵀ`, so a
  caller fits each pair `i ≤ j` once (`Domains::pairs`).

## Costs

Per pair: the gather `O(n_μ̃ n_K)`, the factorization `n_K³ / 3`, the
solve `2 n_K² n_μ̃`, the product `2 n_μ̃² n_K`. The factorization is the
pair's dominant cost when `n_K > n_μ̃`, which it is for JKFIT domains.

## Checked by

`tests/local_fit.rs`, 40 seeded cases each, the metric a random
`Q diag(λ) Qᵀ` with λ log-spaced over [1e-6, 1] (κ = 1e6), the slabs
random over unsorted supersets of the pair's lists, the reference
`B V⁻¹ Bᵀ` with `V⁻¹` by its eigendecomposition. Bar 1e-9 in
`max |ΔK| / max |K|` (ε κ = 2.2e-10, a few-fold margin):

| Check | Worst seen |
|---|---|
| full fitting domain against the global dense fit | 2.8e-11 |
| sub-domain against the dense fit in its block | 2.5e-11 |
| `K^ji` against `(K^ij)ᵀ` | 2.8e-15 |
| identity metric: `K = B^i (B^j)ᵀ` (the gather; bar 1e-13) | 0 |
| H2O cc-pVDZ-JKFIT (116): `‖VX − B‖ / ‖B‖`, bar 1e-10 | 1.6e-12 |
| the same, `‖VX − B‖ / (‖V‖ ‖X‖)` | 7.0e-18 |

and an indefinite block (two aux functions made one) returns the error
naming its pair.

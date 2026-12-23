# doi — AO values on a grid, the differential overlap integrals

`src/doi.rs` (#5527), checked by `tests/doi.rs`; the golden is
`reference/doi.py`'s. Paper I, Eq. 4 and Scheme 2, in the digest's words
(`../../README.md`, step 3 of "The pipeline").

## The surface

- `ao_values(basis, points) -> Vec<f64>`: every spherical AO at every
  point, `points × nao` column-major (column μ is AO μ), the tree's AO
  order and normalization.
- `doi(basis, points, weights, x, y) -> Vec<f64>`: `DOI_lm = sqrt(Σ_k w_k
  X_l(r_k)² Y_m(r_k)²)` for `x` (`nao × nx`) and `y` (`nao × ny`), `nx × ny`
  column-major. Called with (LMOs, PAOs) for the domains, (LMOs, LMOs) for
  the pair prescreening; a caller that wants `DOI(i, μ̃)` with the PAO as
  the row (`prescreen::orbitals`' `nao × n`) passes (PAOs, LMOs).
- `grid(molecule) -> Result<MolecularGrid>`: the quadrature the method
  takes, `GRID_LEVEL` = 3 under `GRID_SCHEME` = `Scheme::OriginalBecke`;
  a caller passes `&grid.points, &grid.weights`.

## Decisions

- **No evaluator existed to reuse.** `fb-basis` has the harmonics
  (`SolidHarmonics`, with the `sqrt((2l-1)!!)` scale folded in) but no
  point evaluator; `fb-integrals-host` integrates analytically;
  `experimental/grid/src/density.rs` evaluates the SAD density's radial
  parts only. So `ao_values` is written here, over `SolidHarmonics`'
  terms and the contraction as the basis holds it, which is why `∫ φ_μ
  φ_ν` on a grid is the host overlap with no normalization of its own.
- **Deterministic sums.** `doi` batches the points by 128 (one AO block,
  two products `φ x`, `φ y` through `linalg::matmul`) and gives each rayon
  task a fixed block of 32 batches; the blocks' partial sums are added in
  order. The result depends on the points and weights, not the thread
  count.
- **Exact properties by construction.** Each term is `w_k (X_kl² Y_km²)`,
  the product of the two squares formed first, summed over `k` in order:
  with `x = y` the `(l, m)` and `(m, l)` sums are the same floating-point
  operations, so the matrix is bitwise symmetric; squares make a sign flip
  of a column invisible; a non-negative sum's square root is
  non-negative. A faer product for the last contraction would be faster
  but not bitwise symmetric.
- **No screening.** Every primitive of every shell at every point, as the
  issue says the prototype does.

## What was measured

- AO values against `eval_gto` at 200 seeded points (H2O, butane): 4.1e-16
  and 3.8e-16 relative to each AO's largest value. The DOI on the golden's
  1000 points against numpy's: 1.5e-15 relative.
- `∫ φ_μ φ_ν` on butane's level-3 grid (154552 points) against
  `fb_integrals_host::s_overlap`: 9.37e-5 absolute, worst on the middle
  carbons' second p shell's diagonal, under the issue's 1e-4. PySCF's
  level-3 grid on the same points, original Becke or Stratmann, gives
  9.3715e-5 and 9.32e-5: the grid's quadrature error, not the evaluator's.
  The electron-count table of `experimental/grid/README.md` (2e-7 at
  level 3) is a sum where the partition's errors partly cancel; a single
  product is not. Paper I's 3–4 significant figures for a DOI that only
  builds sparse maps are well inside this.

## The port's job: Scheme 2's sparse batching

The prototype evaluates every AO at every point: `O(N_points N_AO)`
values, and `O(N_points N_AO (n_x + n_y))` for the two expansions, both
quadratic in the molecule's size. Paper I's Scheme 2 makes it linear:

1. Batch the grid by space (points of one atom's shells, or a cube).
2. Per batch, keep the AOs whose value exceeds a threshold anywhere in it
   (each shell's radial extent at that threshold against the batch's
   bounding sphere).
3. Per batch, keep the LMOs (and PAOs) whose coefficients on the batch's
   AOs are significant: a sparse map batch → AO → orbital, built with
   `sparse_map`.
4. Form `X` and `Y` only on the batch's AOs and orbitals, and accumulate
   `w X² Y²` only into the `(l, m)` entries both sides keep; every other
   DOI is below the threshold and is left zero.

A PAO's coefficients are dense in principle but small away from its
atom, so step 3 needs its own threshold; the sums stay deterministic as
long as the batches and their order are fixed.

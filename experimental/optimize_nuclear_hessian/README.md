# `optimize_nuclear_hessian/`

What the DF-RHF nuclear Hessian's CPHF would cost as an inner-outer solve:
sweeps on a cheap inner operator, the exact fp64 operator only correcting
the residual (milestone "Nuclear Hessian: the inner-outer response solve,
explored"). Each sibling issue owns its own section here.

## Probe

`probe/probe.py` (#3188) is a host probe, no card: PySCF's DF-RHF over this
tree's cc-pVDZ / cc-pVDZ-JKFIT JSON, on benzene and gly5
(`tests/data/*.xyz`), and the CPHF `M U^x = B^x` of `docs/hessian.md`,
"The equations", one right-hand side a nuclear coordinate. M's
two-electron part is `A_ai,bj = 4 (ai|bj) − (ab|ij) − (aj|bi)` from
PySCF's fitted `(ij|Q)`, `(ai|Q)` and `(ab|Q)`, as "The CPHF's product from
the MO store" writes it; `B^x` is `−F^(x)_ai + ε_i S^x_ai + G(D_S^x)_ai`
with PySCF's DF Fock derivative. A column stops once its recurrence
residual's norm is at or under 1e-6 (the tree's `[scf.response]
tolerance`) and drops out of the sweeps.

```bash
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 uv run --group tools \
    python experimental/optimize_nuclear_hessian/probe/probe.py
```

It prints each row and writes `probe/probe.json`. `--cache DIR` keeps
PySCF's DF Fock derivative (`make_h1`, most of gly5's run) a molecule in
DIR and reads it on the next run.

**The rows.**

- *Baseline*: the tree's lockstep PCG from U = 0, preconditioner
  `(ε_a − ε_i)⁻¹`, Fletcher-Reeves β (`recipes/gpu/src/pcg.rs`).
- *Outer*, the same for every inner operator: flexible PCG on the exact
  fp64 operator, Polak-Ribière β, its preconditioner an approximate solve
  with the inner operator.
- *Operator 1*, diagonal plus exact Coulomb: `P = D + 4 Bᵀ B`, B the
  `(ai|Q)` block, inverted exactly by Woodbury,
  `P⁻¹ = D⁻¹ − D⁻¹ Bᵀ (¼ I + B D⁻¹ Bᵀ)⁻¹ B D⁻¹`, one `n_aux` Cholesky a
  run; no inner iteration.
- *Operator 2*, the exact operator in fp32: solved by the baseline's PCG in
  fp32, a column stopped at 1e-2 of the outer residual's norm.
- *Operator 3*, the exchange kept for nearby pairs (#3339): the occupied
  orbitals localized by Pipek-Mezey (`pyscf.lo.PM`, Mulliken populations,
  as `df_hessian`'s), and the exchange `(ab|ij) + (aj|bi)` of
  `A_ai,bj` kept only for the pairs ij whose fitted pair norm
  `‖L⁻¹ (ij|P)‖` is at or past τ, Coulomb's term whole; the result turned
  back to the canonical orbitals, `Ã = A + U [(1 − kept) ∘ K_loc] Uᵀ`, so
  the outer's diagonal and right-hand sides are unchanged. Solved as
  operator 2, in fp64 and in fp32, at τ = 1e-4, 1e-5 and 3.2e-6
  (`docs/hessian.md`'s measured point for `cross_pair_threshold`).
- *Operator 4*, operator 1 preconditioning the inner solves (#3339): operator
  2's and operator 3's inner PCG with operator 1's Woodbury inverse, in the
  inner's precision, in place of the diagonal. It runs since operator 1
  cuts the baseline's sweeps (gly5 12 to 10, 12.6 to 9.9 exact
  product-columns a coordinate); over operator 3 only at operator 3's
  leading row by fp64-equivalent flops at ratio 2 on gly5, τ = 1e-4 in
  fp32.

An inner operator is a class of the script (`Inner`: `build` once, `solve`
a sweep) that counts its own work; a new one joins the list in `main`
without touching the outer loop or its counting.

**What is counted.** An exact fp64 product-column for every active column
of every outer sweep and for the closing true residual's product over every
column; the inner solves' product-columns by precision (operator 1's are
Woodbury applications; under operator 4 a Woodbury application counts its
multiply-adds, in the inner's precision, and no product-column). Flops are
the page's counts, in multiply-adds as it writes them: a store product `n_aux (n_vir² n_occ + 3 n_vir n_occ²)` a
column, fp64 or fp32 by the product's precision; operator 3's product
from its kept blocks, `2 n_aux n_vir n_occ` for Coulomb from the store,
`n_vir²` an ordered kept pair for the exchange and `2 n_vir n_occ²` for
turning the column into the localized orbitals and back, and its blocks'
build `2 n_aux n_vir²` an unordered kept pair, in fp64 once a run (the
localization itself not counted); Woodbury's apply
`2 n_aux n_vir n_occ` a column and its build `n_aux² n_vir n_occ +
n_aux³ / 3` once a run, spread over the coordinates. The fp64-equivalent
column is fp64 plus fp32 over the card's fp32-to-fp64 rate ratio, 2 (A100,
H100, GH200) and 64 (RTX 3080). Every count is a coordinate's share: the
solve's total over its columns.

How a product is computed is not what is counted: the probe forms `A` once,
`(n_vir n_occ)²` doubles (4.6 GB at gly5), and its fp32 cast, so a product
is one gemm. Operator 2's fp32 product is therefore the cast triangle's,
the error model of the tree's fp32 triangle product (#3027), not the fp32
store product's; both are fp32 rounding of the same operator.

**The baseline reproduces the page's counts** (`docs/hessian.md`, "What a
run measured") before any other row is read. Benzene's 18 and gly5's first
21 were measured at the tolerance before #2484, 1e-10, over the coordinates
alone: the probe gives 18 and 21. Gly5's 16 is at 1e-6 with the dipole's
three columns, `−μ_c,vo`, solved beside the 114 coordinates (#2484): the
probe gives 16, its largest true residual 9.90e-7 as the page's. The
coordinates alone at 1e-6 stop after 12 sweeps on both molecules: the
dipole's columns are what took gly5 to 16. The rows below are over the
coordinates alone, as the issue's system is.

**The table**, one run on 2026-12-10 of #3339's script (5724 s on the
host at 8 threads under a loaded box, 5014 s of it PySCF's DF `make_h1`
for gly5's right-hand sides, which took 603 s in #3188's run; the
localization and the exchange turned 113 s; every solve under 32 s). #3188's
rows are rerun by it unchanged and match #3188's table. The `make_h1`
figure is the box's load, not the script's: `--cache DIR` keeps it, and a
rerun reads it. The two "on the fp32 triangle" rows are no solve:
`--recount` derives them from operator 2's and operator 4's rows (below). A row's counts are
a coordinate's share; flops are Gflop, the page's multiply-adds. The pairs
are the unordered occupied pairs `i ≤ j`; the bytes are the kept exchange
blocks (`n_vir²` a pair, `n_vir (n_vir + 1) / 2` a diagonal one) against
the whole triangle's, `n (n + 1) / 2`, in the row's precision.

| Molecule | Row | Columns | Outer sweeps | Exact fp64 product-columns a coordinate | Inner fp64 a coordinate | Inner fp32 a coordinate | fp64 Gflop | fp32 Gflop | fp64-equivalent at 2 | fp64-equivalent at 64 | Largest true residual | Pairs kept | Kept exchange bytes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| benzene | baseline at 1e-10 (reproduction) | 36 | 18 | 16.67 | 0.00 | 0.00 | 2.83 | 0 | 2.83 | 2.83 | 9.96e-11 | — | — |
| benzene | baseline, the dipole's columns too (reproduction) | 39 | 12 | 10.72 | 0.00 | 0.00 | 1.82 | 0 | 1.82 | 1.82 | 9.06e-07 | — | — |
| benzene | baseline | 36 | 12 | 10.78 | 0.00 | 0.00 | 1.83 | 0 | 1.83 | 1.83 | 9.06e-07 | — | — |
| benzene | 1: diagonal + exact Coulomb (Woodbury) | 36 | 10 | 9.83 | 8.83 | 0.00 | 1.71 | 0 | 1.71 | 1.71 | 8.39e-07 | — | — |
| benzene | 2: exact operator in fp32 | 36 | 3 | 4.00 | 0.00 | 13.94 | 0.68 | 2.37 | 1.87 | 0.717 | 6.75e-08 | — | — |
| benzene | 3: exchange kept for nearby pairs (τ 1.0e-04, fp64) | 36 | 3 | 4.00 | 13.94 | 0.00 | 0.827 | 0 | 0.827 | 0.827 | 6.75e-08 | 231 of 231 | 15.3 MB of 15.3 MB |
| benzene | 3: exchange kept for nearby pairs (τ 1.0e-04, fp32) | 36 | 3 | 4.00 | 0.00 | 13.94 | 0.742 | 0.0847 | 0.784 | 0.743 | 6.75e-08 | 231 of 231 | 7.6 MB of 7.6 MB |
| benzene | 3: exchange kept for nearby pairs (τ 1.0e-05, fp64) | 36 | 3 | 4.00 | 13.94 | 0.00 | 0.827 | 0 | 0.827 | 0.827 | 6.75e-08 | 231 of 231 | 15.3 MB of 15.3 MB |
| benzene | 3: exchange kept for nearby pairs (τ 1.0e-05, fp32) | 36 | 3 | 4.00 | 0.00 | 13.94 | 0.742 | 0.0847 | 0.784 | 0.743 | 6.75e-08 | 231 of 231 | 7.6 MB of 7.6 MB |
| benzene | 3: exchange kept for nearby pairs (τ 3.2e-06, fp64) | 36 | 3 | 4.00 | 13.94 | 0.00 | 0.827 | 0 | 0.827 | 0.827 | 6.75e-08 | 231 of 231 | 15.3 MB of 15.3 MB |
| benzene | 3: exchange kept for nearby pairs (τ 3.2e-06, fp32) | 36 | 3 | 4.00 | 0.00 | 13.94 | 0.742 | 0.0847 | 0.784 | 0.743 | 6.75e-08 | 231 of 231 | 7.6 MB of 7.6 MB |
| benzene | 4: operator 1 preconditioning operator 2's inner | 36 | 3 | 4.00 | 0.00 | 11.33 | 0.699 | 1.95 | 1.67 | 0.729 | 2.95e-08 | — | — |
| benzene | 4: operator 1 preconditioning operator 3's inner (τ 1.0e-04, fp32) | 36 | 3 | 4.00 | 0.00 | 11.33 | 0.76 | 0.0936 | 0.807 | 0.762 | 2.95e-08 | 231 of 231 | 7.6 MB of 7.6 MB |
| benzene | 2 on the fp32 triangle | 36 | 3 | 4.00 | 0.00 | 13.94 | 0.772 | 0.0532 | 0.798 | 0.772 | 6.75e-08 | 231 of 231 | 7.6 MB of 7.6 MB |
| benzene | 4 over 2 on the fp32 triangle | 36 | 3 | 4.00 | 0.00 | 11.33 | 0.79 | 0.0679 | 0.824 | 0.791 | 2.95e-08 | 231 of 231 | 7.6 MB of 7.6 MB |
| gly5 | baseline at 1e-10 (reproduction) | 114 | 21 | 21.33 | 0.00 | 0.00 | 512 | 0 | 512 | 512 | 9.97e-11 | — | — |
| gly5 | baseline, the dipole's columns too (reproduction) | 117 | 16 | 12.70 | 0.00 | 0.00 | 305 | 0 | 305 | 305 | 9.90e-07 | — | — |
| gly5 | baseline | 114 | 12 | 12.61 | 0.00 | 0.00 | 302 | 0 | 302 | 302 | 9.90e-07 | — | — |
| gly5 | 1: diagonal + exact Coulomb (Woodbury) | 114 | 10 | 9.89 | 8.89 | 0.00 | 239 | 0 | 239 | 239 | 9.90e-07 | — | — |
| gly5 | 2: exact operator in fp32 | 114 | 3 | 4.00 | 0.00 | 14.60 | 96 | 350 | 271 | 101 | 1.85e-07 | — | — |
| gly5 | 3: exchange kept for nearby pairs (τ 1.0e-04, fp64) | 114 | 3 | 4.00 | 14.60 | 0.00 | 109 | 0 | 109 | 109 | 1.85e-07 | 2118 of 3240 | 1.49 GB of 2.29 GB |
| gly5 | 3: exchange kept for nearby pairs (τ 1.0e-04, fp32) | 114 | 3 | 4.00 | 0.00 | 14.60 | 102 | 6.78 | 106 | 102 | 1.85e-07 | 2118 of 3240 | 0.74 GB of 1.14 GB |
| gly5 | 3: exchange kept for nearby pairs (τ 1.0e-05, fp64) | 114 | 3 | 4.00 | 14.60 | 0.00 | 113 | 0 | 113 | 113 | 1.85e-07 | 2776 of 3240 | 1.96 GB of 2.29 GB |
| gly5 | 3: exchange kept for nearby pairs (τ 1.0e-05, fp32) | 114 | 3 | 4.00 | 0.00 | 14.60 | 104 | 8.5 | 108 | 104 | 1.85e-07 | 2776 of 3240 | 0.98 GB of 1.14 GB |
| gly5 | 3: exchange kept for nearby pairs (τ 3.2e-06, fp64) | 114 | 3 | 4.00 | 14.60 | 0.00 | 114 | 0 | 114 | 114 | 1.85e-07 | 2985 of 3240 | 2.11 GB of 2.29 GB |
| gly5 | 3: exchange kept for nearby pairs (τ 3.2e-06, fp32) | 114 | 3 | 4.00 | 0.00 | 14.60 | 105 | 9.04 | 109 | 105 | 1.85e-07 | 2985 of 3240 | 1.05 GB of 1.14 GB |
| gly5 | 4: operator 1 preconditioning operator 2's inner | 114 | 3 | 4.00 | 0.00 | 11.46 | 96.7 | 276 | 235 | 101 | 1.22e-07 | — | — |
| gly5 | 4: operator 1 preconditioning operator 3's inner (τ 1.0e-04, fp32) | 114 | 3 | 4.00 | 0.00 | 11.46 | 103 | 6.34 | 106 | 103 | 1.22e-07 | 2118 of 3240 | 0.74 GB of 1.14 GB |
| gly5 | 2 on the fp32 triangle | 114 | 3 | 4.00 | 0.00 | 14.60 | 110 | 8.35 | 114 | 110 | 1.85e-07 | 3240 of 3240 | 1.14 GB of 1.14 GB |
| gly5 | 4 over 2 on the fp32 triangle | 114 | 3 | 4.00 | 0.00 | 11.46 | 111 | 7.57 | 115 | 111 | 1.22e-07 | 3240 of 3240 | 1.14 GB of 1.14 GB |

Sizes: benzene 114 AOs, 558 aux, 21 occupied, 93 virtual; gly5 379, 1861,
80, 299. Every row's largest true residual, by the exact fp64 operator, is
at or under 1e-6.

**Operator 2 on the fp32 triangle.** Operator 2's inner product could run
on the explicit fp32 triangle, #3027's product, as operator 3's runs on its
kept blocks. The rows "2 on the fp32 triangle" and "4 over 2 on the fp32
triangle" are operator 2's and operator 4-over-2's solves recounted that
way (`--recount`, from the counts in `probe.json`): the same sweeps,
product counts and residuals, the fp32 inner product `(n_vir n_occ)²` a
column in place of the store product, and the triangle's build counted as
operator 3's blocks' is, in fp64 once a run, `2 n_aux n_vir²` a pair over
every pair plus Coulomb's `n_aux n (n + 1) / 2`.

What the rows say: operator 1 cuts the exact products a coordinate from
12.6 to 9.9 on gly5 (10.8 to 9.8 on benzene), 0.79 of the baseline's fp64
flops. Operator 2 needs 4.0, three outer sweeps and the closing product;
its 14.6 fp32 inner products a coordinate put it at 0.90 of the baseline
at ratio 2 and 0.34 at ratio 64 on the store, and at 0.38 at ratio 2 on
the triangle (114.2). Operator 3 converges as operator 2 does at every τ
(the same 3 sweeps and 14.6 inner products on gly5; on benzene every pair
is past 1e-4, so its rows are operator 2's operator), its inner product
0.47 to 0.62 Gflop a column on gly5 against the triangle's 0.57 and the
store product's 24.0. Under operator 4 the inner products fall from 14.6
to 11.5 a coordinate, which pays on operator 2 on the store (271 to 235 at
ratio 2) and not where the inner product is already cheaper than the
Woodbury applications that replace it (operator 3, 105.5 to 106.1; the
triangle, 114.2 to 115.1).

**The decision, on equal footing: #3190 builds operator 3 at τ = 1e-4 in
fp32**, the exchange kept for the Pipek-Mezey pairs whose fitted pair norm
is at or past 1e-4, Coulomb whole from the store, its inner solve the
baseline's PCG with the diagonal preconditioner in fp32 to 1e-2 of the
outer residual, under the outer flexible PCG on the exact fp64 operator.
It has the least fp64-equivalent flops at ratio 2 on gly5, 105.5 Gflop a
coordinate (0.35 of the baseline's 302), ahead of operator 4 over it
(106.1), operator 3 at τ = 1e-5 in fp32 (108.3) and operator 2 on the fp32
triangle (114.2). It beats the triangle by 8.7 Gflop a coordinate, about
half of it screening's saving on the triangle: the 1122 pairs it drops
are 3.3 Gflop of the build and 1.5 of the inner products (at ratio 2),
and 0.40 GB of the triangle's 1.14 GB. The rest, 4.0, is Coulomb read
from the store each product rather than built into the triangle (4.7 of
build against 0.7 of products). At ratio 64 operator 4 over operator 2 on
the store leads, 101.0 against operator 2's 101.4 and operator 3's 102.3:
recorded as card-specific (the RTX 3080), within 1 % of the decision's row
there.

**What each candidate holds on the device, #3190's input** (beside the MO
store the tree already holds, whose `(ai|Q)` block Coulomb and Woodbury
read):

| Candidate | Held at gly5 | Grows as | gly10 (155 occupied, 579 virtual, 3606 aux) |
|---|---|---|---|
| 3 at τ = 1e-4, fp32 (the decision) | 0.74 GB kept blocks | `n_vir²` a kept pair: the triangle's `N⁴` while every pair is kept, toward `N³` once the kept pairs grow as the chain's length | at most 7.5 GB: the 16.1 GB triangle times the 46.3 % `docs/hessian.md` counts kept at 1e-5, and 1e-4 keeps fewer |
| 2 on the fp32 triangle | 1.14 GB | `(n_vir n_occ)²`, `N⁴` | 16.1 GB |
| 2 on the store | nothing new | the store's, `N³` | nothing new |
| 4 over any of them | + the `n_aux²` Woodbury factor, 14 MB | `N²` | 52 MB |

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

It prints each row and writes `probe/probe.json`.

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

An inner operator is a class of the script (`Inner`: `build` once, `solve`
a sweep) that counts its own work; a new one joins the list in `main`
without touching the outer loop or its counting.

**What is counted.** An exact fp64 product-column for every active column
of every outer sweep and for the closing true residual's product over every
column; the inner solves' product-columns by precision (operator 1's are
Woodbury applications). Flops are the page's counts, in multiply-adds as
it writes them: a store product `n_aux (n_vir² n_occ + 3 n_vir n_occ²)` a
column, fp64 or fp32 by the product's precision; Woodbury's apply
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

**The table**, one run on 2026-12-10 (676 s on the host at 8 threads, 603
s of it PySCF's DF `make_h1` for gly5's right-hand sides; every solve under
10 s). A row's counts are a coordinate's share; flops are Gflop, the
page's multiply-adds.

| Molecule | Row | Columns | Outer sweeps | Exact fp64 product-columns a coordinate | Inner fp64 a coordinate | Inner fp32 a coordinate | fp64 Gflop | fp32 Gflop | fp64-equivalent at 2 | fp64-equivalent at 64 | Largest true residual |
|---|---|---|---|---|---|---|---|---|---|---|---|
| benzene | baseline at 1e-10 (reproduction) | 36 | 18 | 16.67 | 0.00 | 0.00 | 2.83 | 0 | 2.83 | 2.83 | 9.96e-11 |
| benzene | baseline, the dipole's columns too (reproduction) | 39 | 12 | 10.72 | 0.00 | 0.00 | 1.82 | 0 | 1.82 | 1.82 | 9.06e-07 |
| benzene | baseline | 36 | 12 | 10.78 | 0.00 | 0.00 | 1.83 | 0 | 1.83 | 1.83 | 9.06e-07 |
| benzene | 1: diagonal + exact Coulomb (Woodbury) | 36 | 10 | 9.83 | 8.83 | 0.00 | 1.71 | 0 | 1.71 | 1.71 | 8.39e-07 |
| benzene | 2: exact operator in fp32 | 36 | 3 | 4.00 | 0.00 | 13.94 | 0.68 | 2.37 | 1.87 | 0.717 | 6.75e-08 |
| gly5 | baseline at 1e-10 (reproduction) | 114 | 21 | 21.33 | 0.00 | 0.00 | 512 | 0 | 512 | 512 | 9.97e-11 |
| gly5 | baseline, the dipole's columns too (reproduction) | 117 | 16 | 12.70 | 0.00 | 0.00 | 305 | 0 | 305 | 305 | 9.90e-07 |
| gly5 | baseline | 114 | 12 | 12.61 | 0.00 | 0.00 | 302 | 0 | 302 | 302 | 9.90e-07 |
| gly5 | 1: diagonal + exact Coulomb (Woodbury) | 114 | 10 | 9.89 | 8.89 | 0.00 | 239 | 0 | 239 | 239 | 9.90e-07 |
| gly5 | 2: exact operator in fp32 | 114 | 3 | 4.00 | 0.00 | 14.60 | 96 | 350 | 271 | 101 | 1.85e-07 |

Sizes: benzene 114 AOs, 558 aux, 21 occupied, 93 virtual; gly5 379, 1861,
80, 299. Every row's largest true residual, by the exact fp64 operator, is
at or under 1e-6.

What the rows say, with no decision (#3339 names the operator #3190
builds, with its own rows in): operator 1 cuts the exact products a
coordinate from 12.6 to 9.9 on gly5 (10.8 to 9.8 on benzene), 0.79 of the
baseline's fp64 flops; operator 2 needs 4.0, three outer sweeps and the
closing product, but its 14.6 fp32 inner products a coordinate put it at
0.90 of the baseline at ratio 2 and 0.34 at ratio 64.

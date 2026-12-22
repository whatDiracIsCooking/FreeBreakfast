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

**The baseline reproduces the page's counts** (`docs/measured/hessian.md`, "What a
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

## Harness

The crate here (#3189, `Cargo.toml`, `build.rs`, `src/`) is the device
harness every prototype of the milestone is timed in: the DF-RHF Hessian's
CPHF alone, on one GPU, with today's products, on the tree's own crates
(`fb-core-gpu`, `fb-integrals`, `fb-integrals-host`, `fb-scf`, `fb-io`,
`fb-basis`; none of them changed). It is a cargo package outside the
workspace, built by hand.

**What it runs.** `harness RUN_DIR XYZ` reads a `free-breakfast` run's
files: the SCF's `orbitals.npy` and `orbital_energies.npy` (the files
`[scf] load` reads) and `hessian_response`'s `cphf_right_hand_side.npy`,
the step's own B, every nuclear coordinate's column (`[scf.response]
write = true`). It forms the dipole's three columns as the step does,
`M_c,vo = C_vᵀ μ_c C_o` about the origin, on the host. It then runs a bus
of two steps on the tree's flow (`src/run.rs`): `eri`, the manager and B
built from the host metric at the binary's `[eri]` defaults (screen
1e-12, ring 2, `mem_per_gpu` unset), and `cphf`, which builds the MO store
(`EriManager::mo_store`, as the `mo_store` step does), the explicit
triangle where asked (`EriManager::orbital_hessian`), times the card's
gemms, and solves every column at once with each product asked.

- **The seam** (`src/operator.rs`): an operator is one trait,
  `apply(held, input, m, fp32, output)`, `output = M input` over `m`
  columns in the precision asked. Today's two are `MoStore`
  (`EriManager::mo_rotation_product`, `hessian_response`'s default) and
  `Triangle` (`EriManager::orbital_hessian_product`, `[scf.response]
  explicit_orbital_hessian`). A prototype adds its own beside them.
- **The solver** (`src/pcg.rs`): a copy of `fb_recipes`' lockstep PCG's
  recurrence (`recipes/gpu/src/pcg.rs`), turn for turn on gpu0: from
  `U = 0`, the preconditioner `fb_scf::gaps`' floored `(ε_a − ε_i)⁻¹`,
  Fletcher-Reeves β, a column stopping once its recurrence residual is at
  or under the tolerance, the fp32 phase and its fp64 restart under
  `--fp32` (`[eri] fp32_copy`'s), and one closing fp64 product for the
  true residuals. It is copied rather than called so that #3190 can
  replace the loop, and so that it counts the product-columns.
- **What it reports**, a row a product: the sweeps; the fp64 and the fp32
  product-columns a column (every active column of every sweep, the
  restart's and the closing true residuals', as the probe counts them);
  the largest true residual `‖M U − B‖`; and the `cphf` time, from the
  solve's first enqueue to the true residuals' read, the MO store's and
  the triangle's builds apart. Beside them, the card's fp64 and fp32 gemm
  rates, `C = A A` at `n_ao × n_ao`, the mean of ten calls after one
  untimed, so a time reads on another card; the step's own sweeps from
  `hessian_response.json`; and, with both products, their U's largest
  column difference against `2 τ / λ_min`, `λ_min` the smallest
  `ε_a − ε_i` (two solves stopped at one residual differ by at most that).
  It exits 1 when a largest true residual is above the tolerance or the U
  difference is past the bound.

All the columns run as one block. `hessian_response` solves a batch of
atoms at a time, the dipole's columns in the last, and reports the most
sweeps a batch took; at fp64 each column's recurrence reads no other
column's, so the most over one block is the same count.

**Build and run** (CUDA; the CMake build first, from the repository
root, then the run that writes the files, then the harness):

```bash
cmake --preset cuda && cmake --build build-cuda
cargo build --release --locked -p fb-steps
cd experimental/optimize_nuclear_hessian
../../target/release/free-breakfast gly5.toml          # writes .run/gly5
cargo build --release
./target/release/harness .run/gly5 ../../tests/data/gly5.xyz
```

`benzene.toml` and `gly5.toml` are the two runs: the binary's defaults (the
CPHF at 1e-6 over the MO store's product) with `[scf.response] write`.
`build.rs` gives the binary an rpath to WarpWraps' C ABI directory and to
each `<build>/<module>/kernels` (a dependency's rpath reaches its own
targets alone); `FB_RUST_BUILD_DIR` points it at another CMake build than
`build-cuda`. Options: `--product store|triangle|both` (both) or a comma list of `store`,
`triangle`, `inner` (the inner-outer solve, "Inner-outer" below) and
`fp32` (the fp32 triangle, "fp32 triangle" below), `--save-u FILE` (the
first row's U, raw fp64) and `--against-u FILE` (every row's U against
it, at `2 τ / λ_min`),
`--tolerance` (1e-6), `--max-iterations` (100), `--fp32`,
`--coordinates-only` (no dipole columns), `--tau` (1e-4, the inner-outer's
pair threshold), `--check` (each product applied
to the step's own U, `orbital_response.npy`, against B: `‖M U − B‖` at the
step's tolerance says the harness's operator is the step's), `--basis`,
`--aux`; `HARNESS_MEM_PER_GPU` sets the manager's `[eri] mem_per_gpu`,
unset as the binary's default. `orbitals.npy` holds C with the AO index
slowest, `[μ][p]`; the harness turns it column-major, as the manager
takes it.

**The baseline rows**, one run each on the RTX 3080 (CUDA, one card, held
by `devtools/lib.sh`'s `with_gpu_card cuda`, no other process on it before
or after), at the binary's defaults: tolerance 1e-6, fp32 sweeps off
(`[eri] fp32_copy` is off by default), every nuclear coordinate's column
and the dipole's three, as `hessian_response` solves them. The card's
gemm rates at the run's `n_ao`: benzene (114) fp64 21 GFLOP/s, fp32 448
GFLOP/s, latency-bound at that size; gly5 (379) fp64 217 GFLOP/s, fp32
7037 GFLOP/s. A product-column count is a column's share of every
product-column the solve asked, the closing true residuals' among them.

| Molecule | Product | Columns | Sweeps (`hessian_response`'s) | fp64 product-columns a column | fp32 product-columns a column | Largest true residual | `cphf` (s) | Build (s) |
|---|---|---|---|---|---|---|---|---|
| benzene | MO store (`mo_rotation_product`) | 39 | 12 (12) | 10.72 | 0.00 | 9.06e-7 | 1.44 | 0.03 |
| benzene | triangle (`orbital_hessian_product`) | 39 | 12 (12) | 10.72 | 0.00 | 9.06e-7 | 0.06 | 0.09 |
| gly5 | MO store (`mo_rotation_product`) | 117 | 16 (16) | 12.70 | 0.00 | 9.90e-7 | 200.3 | 1.82 |
| gly5 | triangle (`orbital_hessian_product`) | 117 | 16 (16) | 12.70 | 0.00 | 9.90e-7 | 8.64 | 17.8 |

The build is the MO store's (`EriManager::mo_store`) for its row, and the
triangle's (`EriManager::orbital_hessian`, over the store) for its; B's
build is in neither. The sweeps and product-columns are the probe's
"baseline, the dipole's columns too" rows' (12 and 10.72 on benzene, 16
and 12.70 on gly5), and their largest true residuals too. The issue's 18
on benzene is `docs/hessian.md`'s figure at the old 1e-10 tolerance
("Probe"). The two products' U agree to 1.2e-14 on benzene and 2.4e-14
on gly5, against `2 τ / λ_min` = 4.2e-6 (λ_min 0.472 and 0.476 hartree).
On gly5 the triangle's solve is 23× faster than the store's, and its
build plus solve (26.5 s) 7.6× faster, at 2.29 GB of host heap for the
triangle; this is the baseline #3190's operator is timed against.

## Inner-outer

#3190 builds the probe's decision on the device, in the harness: operator
3 at τ = 1e-4 in fp32 as the inner operator, under the outer flexible PCG
on the MO store's exact fp64 product (`--product inner`). Two modules,
the harness's solver and products untouched:

- `src/kept.rs`, the operator. `localize` is a host Pipek-Mezey over
  Mulliken populations (Jacobi two-by-two rotations, PySCF `lo.PM`'s
  objective at exponent 2); `build` turns the MO store's `(ij|Q)` by U on
  the device, takes each occupied pair's fitted norm `‖(ij|Q)‖` over Q,
  keeps the unordered pairs at or past τ, and forms their blocks
  `K_ij[a, b] = (ab|ij) + (aj|bi)` in the localized orbitals in fp64 (one
  gemm `(ab|Q) · (ij|Q)` a batch of 64 pairs, then `V_j V_iᵀ` a pair over
  `(ai|Q) U`), cast to fp32, `n_vir²` a pair. `KeptExchange` is the
  harness's `Operator`: `(ε_a − ε_i) x + 4 B (Bᵀ x) − [Σ kept K_ij (x U)_j] Uᵀ`,
  Coulomb from an fp32 copy of the store's `(ai|Q)` block each product,
  the exchange one sgemm an ordered kept pair over every column at once,
  the turns a strided-batched sgemm, the diagonal in fp64.
- `src/outer.rs`, #3188's loops as the probe runs them: the outer flexible
  PCG from U = 0, Polak-Ribière β, a column dropped once its recurrence
  `‖r‖` is at or under 1e-6, one closing exact product over every column;
  its preconditioner the inner PCG from zero, Fletcher-Reeves β, the
  floored `(ε_a − ε_i)⁻¹`, a column stopped at 1e-2 of its outer
  residual's norm. Counted as the probe counts: an exact product-column
  for every active column of every outer sweep and for the closing
  product, an inner fp32 product-column for every active inner column.

**Operator 3 is the probe's.** At τ = 0, every pair kept, it is the exact
operator in fp32: `‖Ã b − M b‖ / ‖M b‖` on B's first four columns is
5.3e-8 to 1.6e-7 against the MO store's fp64 product. At τ = 1e-4 it is
1.1e-5 to 2.1e-5, the screening's. It keeps 2125 of 3240 pairs where the
probe's PySCF localization kept 2118 (Pipek-Mezey has more than one
maximum; the Jacobi sweeps converge in 7 sweeps, 0.4 s on the host).

**The row**, one run on 2026-12-10 on the RTX 3080 (CUDA, one card, held
by `devtools/lib.sh`'s `with_gpu_card cuda`, no other process on it before
or after), gly5 (379 AOs, 1861 aux, 80 occupied, 299 virtual), the 114
nuclear coordinates alone (`--coordinates-only`, the probe's system), at
1e-6; the card's gemm rates at `n_ao` 379, fp64 219 GFLOP/s and fp32 6898
GFLOP/s (ratio 31.5). The two baseline rows are the same run's, over the
same 114 columns (the "Harness" table's rows also solve the dipole's
three). Flops are the probe's multiply-adds a coordinate, Gflop:
operator 3's fp64 holds its blocks' build, `2 n_aux n_vir²` a kept pair,
once. The predicted times are the whole solve's flops at the card's fp64
rate, `2 (F_fp64 + F_fp32 / R) / rate_fp64`, at R = 2 (A100, H100, GH200)
and 64 (this card's class).

| Row | Outer sweeps | Exact fp64 product-columns a coordinate | Inner fp32 product-columns a coordinate | fp64 Gflop | fp32 Gflop | Largest true residual | `cphf` (s) | Build (s) | Predicted at 2 (s) | Predicted at 64 (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline, MO store (`mo_rotation_product`) | 12 | 12.61 | 0.00 | 302.4 | 0 | 9.90e-7 | 191.5 | 5.0 (store) | 315.2 | 315.2 |
| baseline, triangle (`orbital_hessian_product`) | 12 | 12.61 | 0.00 | 7.2 | 0 | 9.90e-7 | 5.86 | 18.0 (triangle) | 7.5 | 7.5 |
| inner-outer, operator 3 at τ = 1e-4 in fp32 | 3 | 4.00 | 14.60 | 102.2 | 6.80 | 1.85e-7 | 62.2 | 7.2 (kept blocks) + 0.3 (localization) | 110.0 | 106.6 |
| the probe's row for it (host, #3339) | 3 | 4.00 | 14.60 | 102 | 6.78 | 1.85e-7 | — | — | (106 Gflop) | (102 Gflop) |

The acceptance: every column's true residual by the exact fp64 product is
at or under 1e-6 (the largest 1.85e-7, the probe's); U agrees with the MO
store baseline's to 1.10e-6 in the largest column, against `2 τ / λ_min` =
4.20e-6 (λ_min = 0.476 hartree); and the exact fp64 product-columns a
coordinate are the probe's, 4.00 against 4.00 (3 outer sweeps and the
closing product), as are the inner's 14.60 (17 inner sweeps over the three
preconditioner calls).

**What it says on this card.** The inner-outer cuts the exact products a
coordinate from 12.6 to 4.0, and with them the solve on the MO store from
191.5 s to 62.2 s (3.1×): 456 exact store product-columns at the store
product's measured 0.13 s a column are 60.7 s of it, the 1663 inner fp32
product-columns about 1.5 s. It is still 10.6× slower than the triangle's
solve (5.86 s) and 2.6× slower than the triangle's build and solve (23.9
s), since its exact product is the store's, 24 Gflop a column against the
triangle's 0.57 (fp64), and the store product is what the fp64 flops
count: 102 of its 109 Gflop a coordinate. Slower than the triangle
baseline on the 3080 is the finding, by the flop counts: at ratio 2 or 64
the predicted 107 to 110 s against the triangle's 7.5 s. Where the triangle
fits (2.29 GB fp64 at gly5, 32 GB at gly10), the triangle wins; the
inner-outer is the store's answer where it does not, holding 0.75 GB of
kept fp32 blocks, which grow as `n_vir²` a kept pair, against the
triangle's `(n_vir n_occ)²`. Its exact product on the triangle would be
the obvious combination (4.00 × 0.57 Gflop fp64 and 14.6 × 0.47 Gflop
fp32 a coordinate, plus the triangle's build), not built here.

**Device memory.** The harness's default cap is the card less the 4 GiB
margin, 4.8 GiB on the 3080; the inner-outer's step holds 3.3 GiB with
the manager's 1.05 GiB: `(ab|Q)` as fp64 squares (1.33 GB, staged for the
build alone, and the room `(ai|Q)` and the oo turn's intermediate are
staged in before it), the kept blocks at the all-pairs bound (1.16 GB,
the pair count is known only after the localization), `(ai|Q) U` in
fp64 and `(ai|Q)` in fp32.

**Landing it would need, from the crates** (none built here):

- A Pipek-Mezey call outside the step: `fb_steps`' localization step
  drives `fb-localization-sys`' sweeps, and no crate exposes `C_o ↦ U`
  for a caller's orbitals and overlap; the harness's host Jacobi copy is
  the stopgap.
- An `EriManager` call that builds the kept blocks from the MO store on
  the device (the store is host-side and packed; here `(ab|Q)` is
  unpacked to fp64 squares and uploaded whole for the build), with its
  `_least` and lengths for the plan, and the pair norms and kept list it
  returns; and the fp32 copy of `(ai|Q)` (or `mo_rotation_product`'s fp32
  path restricted to Coulomb) for the product.
- A budget tenant for the kept blocks in `hessian_response`, planned at
  the all-pairs bound or by a plan made after the localization, and the
  config key for τ beside `cross_pair_threshold`.
- `fb_recipes::pcg` with a flexible outer (Polak-Ribière β) and a
  pluggable preconditioner that is itself a lockstep PCG with per-column
  relative stops, counting both levels.
- The exact product on the triangle where it fits, the combination the
  table above points at.

**Built and run** as "Harness" says, then:

```bash
./target/release/harness .run/gly5 ../../tests/data/gly5.xyz \
    --product store,triangle,inner --coordinates-only
```

## fp32 triangle

#3191 holds the explicit orbital Hessian's triangle in fp32 on the host,
#3027's triangle half, for the early sweeps, with the finish in fp64 from
the MO store's product (`--product fp32`, `src/fp32_triangle.rs`):

- **The build** is `EriManager::orbital_hessian`'s, copied onto gpu0
  over the safe BLAS wrappers: a row batch's rectangle (256 MiB) built in
  fp64 over the store's blocks, an aux batch of 64 rows at a time, by the
  manager's three products (`4 (ai|bj)`, `−(ab|ij)`, `−(aj|bi)`). Each
  batch comes down through a 16 MiB pinned host end, a run of rows at a
  time, and each row is cast into its packed place in an `f32` heap slab,
  `n (n + 1) / 2` floats at `n = n_vir n_occ`. The manager's build and
  product take an `f64` store alone, so the harness has its own copies.
- **The pass** is a pass over that slab: a row batch's rows staged into
  one of two 8 MiB pinned rectangles (the upper part of its diagonal
  block zero, its diagonal halved), uploaded, and two sgemms,
  `y[rows] += Rᵀ x[..end]` and `y[..end] += R x[rows]`, each batch's `f32`
  sum folded into the fp64 `y` by the recipes' mixed axpy. The diagonal's
  term is fp64. Against the MO store's fp64 product on B's first four
  columns it is within 1.5e-8 to 2.3e-8, relative.
- **The solve** is the harness's PCG, the recipe's fp32 phase turn for
  turn. `Split` hands it the fp32 triangle's product while it asks for
  fp32, and the MO store's fp64 product for the restart, the last sweeps
  and the true residuals. The fp32 phase ends at `1e-7 ‖b‖` or the
  tolerance.

**The rows**, one run each on 2026-12-10 on the RTX 3080 (CUDA, one card,
held by `with_gpu_card cuda`, no other process on it before or after).
The input is gly5 (379 AOs, 1861 aux, 80 occupied, 299 virtual), the 114
coordinates alone (`--coordinates-only`, as "Inner-outer"), at 1e-6. The
baselines ran in one process (`--product triangle,store --save-u`) and
the fp32 row in its own (`--product fp32 --against-u`), so its resident
peak never saw the fp64 triangle. Its run's gemm rates at `n_ao` 379 are
fp64 224 GFLOP/s and fp32 7023 GFLOP/s; the baselines' run had 224 and
6860. Flops are the products' multiply-adds a coordinate, Gflop: a store
product `n_aux (n_vir² n_occ + 3 n_vir n_occ²)` a column, a triangle
product `(n_vir n_occ)²` in its precision. The builds are apart: the
triangle's `1.5 n_aux (n_vir n_occ)²`, 1597 Gflop fp64 once (14.0 a
coordinate), the same for both triangles. The predicted time is the
solve's flops at the card's fp64 rate, `2 (F_fp64 + F_fp32 / R) /
rate_fp64`, at R = 2 and 64.

| Row | Triangle host bytes | Build (s) | Sweeps (fp32, fp64) | Exact fp64 product-columns a coordinate | fp32 product-columns a coordinate | fp64 Gflop | fp32 Gflop | Largest true residual | `cphf` (s) | Predicted at 2 (s) | Predicted at 64 (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline, triangle in fp64 (`orbital_hessian_product`) | 2.289 GB | 18.8 | 12 (0, 12) | 12.61 | 0.00 | 7.2 | 0 | 9.90e-7 | 6.16 | 7.4 | 7.4 |
| baseline, MO store (`mo_rotation_product`) | — | 2.8 (store) | 12 (0, 12) | 12.61 | 0.00 | 302.4 | 0 | 9.90e-7 | 191.4 | 308.2 | 308.2 |
| fp32 triangle, MO store finish | 1.144 GB | 15.2 | 12 (12, 0) + restart | 2.00 | 11.61 | 48.0 | 6.64 | 9.90e-7 | 32.6 | 52.2 | 48.9 |

Every sweep ran in fp32: each column's fp32 recurrence reached 1e-6
before `1e-7 ‖b‖`. The restart's fp64 product then found every true
residual at or under the tolerance, so no fp64 sweep followed. The two
exact product-columns a coordinate are the restart's and the closing
true residuals'.

**Acceptance.**

- **Residuals and U.** The largest true residual by the store's fp64
  product is 9.90e-7, at or under 1e-6. U agrees with the fp64
  triangle's to 2.02e-8 in the largest column, against `2 τ / λ_min` =
  4.20e-6 (λ_min = 0.476 hartree).
- **Host resident peak.** The peak (`VmHWM` of `/proc/self/status`, read
  after the solve, and at the step's start, after the MO store and after
  the build) is 3.309 GB. The bar, the fp64 triangle's 2.289 GB plus the
  MO store's 1.072 GB, is 3.361 GB.
- **Measured from the process, read with care.** The process also holds
  the manager's host copy of AO B, 1.0 GiB (the `eri` step's heap), which
  the bar's sum leaves out. Under the bar it stands in for most of the
  fp32/fp64 difference, 1.145 GB.
- **The first run missed the bar.** With 256 MiB of pinned rectangle and
  2 × 64 MiB of pass staging, the peak was 3.677 GB. The staging was
  shrunk to 16 MiB and 2 × 8 MiB, at no cost in time (build 15.4 to 15.2
  s, `cphf` 32.5 to 32.6 s).
- **The firmer evidence** that the fp64 triangle was never held: the
  baselines' process, the same apart from its fp64 triangle and with no
  fp32 staging, peaks at 4.401 GB, 1.09 GB above the fp32 row's. The
  fp32 row's own resident set grows by 0.07 GB from the step's start to
  the end of its solve; the budget's slabs are resident from its plan.

**Against the plain fp64 triangle**, which beat everything where it fits
("Inner-outer"):

- **Host bytes.** The fp32 triangle halves them on any card, 1.144 GB
  against 2.289 GB at gly5, and 16 GB against 32 GB at gly10.
- **Time.** On the 3080 it is 5.3× slower to solve (32.6 s against
  6.16 s), and 1.9× slower build and solve together (47.8 s against
  25.0 s).
- **Where the time goes.** Its own sweeps are cheap: 1324 fp32
  product-columns, about 2 s. The finish is the cost: two fp64
  product-columns a coordinate on the MO store, 228 store products at
  about 0.13 s each, 30 s. That is the store's 24 Gflop a column against
  the triangle's 0.57, the same finding as the inner-outer's. The
  flops say the same at any rate ratio: 48 Gflop fp64 a coordinate
  against the triangle's 7.2.
- **The verdict for #3192.** Where the fp64 triangle fits, it wins on
  time. The fp32 triangle is the answer where only half of it fits, and
  its cost there is the fp64 finish. A finish that never reads the MO
  store would remove it. There is no fp64 copy of the triangle to read,
  so it would need an exact product cheaper than the store's: the DF
  J/K pass in the AO basis is one candidate, unmeasured.

**What landing it would need from the crates** (none built here):

- An `f32` store for `EriManager::orbital_hessian` to land into, or a
  row-batch callback, so a caller can cast as rows come down.
- `EriManager::orbital_hessian_product` over an `f32` store. Its fp32
  form today streams an `f64` store and casts at staging.
- `hessian_response`'s budget sizing the triangle at 4 bytes an
  element, and an `[scf.response]` key choosing it.
- The fp64 finish's product kept apart from the fp32 sweeps' in
  `fb_recipes::pcg`. It takes one operator for both today, and `Split`
  is the harness's stand-in.

```bash
./target/release/harness .run/gly5 ../../tests/data/gly5.xyz \
    --product triangle,store --coordinates-only --save-u tri-u.bin
./target/release/harness .run/gly5 ../../tests/data/gly5.xyz \
    --product fp32 --coordinates-only --against-u tri-u.bin
```

## Baseline

`baseline/baseline.py` (#3187) is the milestone's baseline: what a nuclear
Hessian costs by finite differences of the analytic DF-RHF gradient,
beside what the analytic Hessian costs today, on one card. A small Python
driver over the release `free-breakfast` binary, no crate changed; each
run a directory of its own under `.run/baseline/` (gitignored), its
config written there.

```bash
cmake --preset cuda && cmake --build build-cuda
cargo build --release --locked -p fb-steps
uv run --group numeric python \
    experimental/optimize_nuclear_hessian/baseline/baseline.py
```

under the card's lock (`devtools/lib.sh`'s `with_gpu_card cuda`). A run
whose `timing.json` exists is read, not rerun; `--fresh` starts over.

**The runs.** `--budget-only` of `[scf]` with `[hessian]` at the defaults
on gly5 and gly10 picks the molecule. `reference` converges the SCF from
SAD at the commutator tolerance below, with the run's `sync_stages` on, so
its turn's `contract` stage is the device's time; `rate32` is the same with
`[eri] fp32_copy`. The three analytic rows load `reference`'s SCF
(`[scf] load`) with `[hessian]`: the defaults; `[scf.response]
explicit_orbital_hessian = true`; `[eri] fp32_copy = true`. The
finite-difference point, `plus`, and its partner `minus` displace one
coordinate by ±h and run `[scf]` with `[gradient]`, the SCF from
`reference`'s orbitals (`[guess] type = "orbitals"`, `docs/testing.md`,
"Timing a step at molecule scale") at the same tolerance. The
finite-difference Hessian is `plus` times `3 n_atom` (one-sided) and
`6 n_atom` (central); it is not run in full.

**The size: gly5.** gly10's plan at the defaults is refused on the RTX
3080, 6.22 GiB of device memory (the ERI buffer's 5.32 GiB at one atom a
batch, with the step scratch) against the card's defaulted cap of 4.69
GiB, as `docs/measured/hessian.md`, "What a run measured", found. gly5's fits.

**The step and the SCF's tolerance, by analysis.** The target is 1e-6
hartree/bohr² on a Hessian element. The central difference
`H_yx ≈ (g_y(x + h) − g_y(x − h)) / 2h` is off by two terms:

- *Truncation*, `(h² / 6) max|∂³g|`. Its third derivative is bounded by a
  Morse oscillator at the stiffest bond, the carbonyl:
  `∂⁴V = 14 D a⁴ = 3.5 k² / D`, with k ≈ 1.0 hartree/bohr² (an HF C=O
  stretch near 2000 cm⁻¹) and D ≈ 0.28 hartree, 13.5 hartree/bohr⁴,
  rounded up to 20 for an HF D that is smaller. Any other bond of gly5
  (C–H, N–H: 2 to 3) is softer, and a Cartesian displacement takes the
  bond's fourth derivative times `cos⁴` of its angle to the bond.
- *The gradient's error over 2h*. The gradient is first order in the
  SCF's commutator: with the orbitals off by the rotation κ that the
  SCF's residual leaves, `κ = M⁻¹ F_vo`, the gradient moves by
  `δg_y = 4 U^y · F_vo`, U^y the CPHF solution of `M U^y = B^y`
  (`docs/hessian.md`, "The equations"; `E_κκ = 4 M`, `E_yκ = −4 B^y`).
  The SCF stops on `‖e‖ = ‖Xᵀ (F D S − S D F) X‖_F`, which with
  `D = 2 C_o C_oᵀ` is `2√2 ‖F_vo‖`, so `|δg_y| ≤ √2 ‖U^y‖ ‖e‖`. Each
  point's error is independent, so the difference is off by at most
  `2 |δg| / 2h = √2 max‖U^y‖ τ / h`, τ the commutator tolerance.
  `max_y ‖U^y‖` is 0.459 at gly5 (the `default` row's
  `orbital_response.npy`).

**h = 3e-4 bohr and `[scf] commutator_tolerance = 1e-10`** (the default
is 1e-7): truncation 3.0e-7, the gradient's term 2.2e-7, the bound
5.2e-7 hartree/bohr². The SCF's default tolerance would put the gradient's
term at 2.2e-4, so it is what the finite-difference Hessian has to pay:
from the reference's orbitals each point takes 17 turns to 1e-10 (the
points end at 3.4e-11). The analytic rows' own error is far below it: the
CPHF's `4 τ² / λ_min`, 1e-11 at τ = 1e-6, and the reference SCF's
commutator through B, a few times 1e-10.

**The acceptance**, one run: the timed coordinate is the middle carbonyl
O's z (atom 18, 0-based; coordinate 56), along its C=O bond's larger
component. The central difference of the `plus` and `minus` gradients
agrees with the `default` row's Hessian column within **5.4e-8**
hartree/bohr² in the largest element, against twice the bound, **1.03e-6**
(the column's largest element 0.539). The `explicit` and `fp32` rows'
columns agree with it to the same 5.4e-8: the difference is the finite
difference's, not the analytic rows'.

**The table**, one run a row on 2026-12-10 on the RTX 3080 (CUDA, one
card, held by `devtools/lib.sh`'s `with_gpu_card cuda`, no other process
on it before or after), the release binary at ddb3c813, gly5 in cc-pVDZ /
cc-pVDZ-JKFIT (379 AOs, 1861 aux, 80 occupied, 38 atoms). A row's time is
its run's setup, budget and execute from `timing.json`; every row starts
from the same reference SCF (the analytic rows load it, the points start
from its orbitals), whose own 11.9 s from SAD both approaches pay once
and no row counts. **The card's rates**, read off the SCF turn's `contract`
stage under `sync_stages` by the turn's flop count, 64.9 GFLOP (the
occupied factor's half-transform `2 n_aux n_ao² n_occ`, K's syrk
`n_ao (n_ao + 1) n_occ n_aux` and J's two gemvs): fp64 0.359 s a pass,
**181 GFLOP/s** (26 passes); fp32 0.0155 s a pass, **4194 GFLOP/s** (the
10 fp32 passes of `rate32`'s 27, its 17 fp64 passes taken out at the fp64
time). A turn equivalent is the time over the fp64 pass's 0.359 s.

| Row | Seconds | fp64 turn equivalents | Analytic over one-sided | Analytic over central |
|---|---|---|---|---|
| finite difference: one displaced point (17 SCF turns 5.8 s, the gradient's steps 2.3 s) | 9.6 | 27 | — | — |
| finite difference, one-sided: × 3N = 114 | 1094 | 3049 | — | — |
| finite difference, central: × 6N = 228 | 2188 | 6098 | — | — |
| analytic, the defaults (`hessian_response` 223.6 s, `df_hessian` 41.8 s) | 276.1 | 770 | 0.252 | 0.126 |
| analytic, `[scf.response] explicit_orbital_hessian = true` (`hessian_response` 41.0 s, `df_hessian` 40.3 s) | 88.8 | 248 | 0.081 | 0.041 |
| analytic, `[eri] fp32_copy = true` (`hessian_response` 71.8 s, `df_hessian` 40.8 s) | 119.8 | 334 | 0.110 | 0.055 |

The CPHF took 16 sweeps at the defaults and with the triangle, 17 with
the fp32 early sweeps, each to a largest true residual of 9.9e-7 and 9.8e-7.
The `default` row also writes the response's files, for ‖U‖: 0.25 s of
`write`.

**What it says.** On this card the analytic Hessian at the defaults is a
quarter of the one-sided finite difference and an eighth of the central
one; with the explicit triangle, 1/12 and 1/24. A displaced point costs
27 fp64 turns, three fifths of it its 17 SCF turns at the tolerance the
bound asks; the analytic default's 770 turn equivalents are 80 % the CPHF's step,
`hessian_response`, the part the milestone's inner-outer solve
works on. The finite difference's 3N points are independent runs, so on several
cards its time divides where the analytic Hessian's does not: the ratios
are one card's.

## Verdict

#3192's answer, from the sections above and their PRs alone (no run of
its own). **The analytic DF-RHF Hessian is already faster than finite
differences at gly5.** At the defaults it costs 0.252 of the one-sided
difference and 0.126 of the central one. With the explicit triangle it
costs 0.081 and 0.041, on the RTX 3080. **What should land first is not a
prototype.** It is the plain fp64 triangle by default wherever it fits
the host. Both prototypes lose to it there, because each one takes its
exact fp64 products from the MO store: 24.0 Gflop a column, against the
triangle's 0.57. The inner-outer solve is the store's lever on
fp64-strong cards, for runs past the triangle's host cap. Once the solve
is the triangle's, `df_hessian` leads.

**The measured table.** gly5 in cc-pVDZ / cc-pVDZ-JKFIT, on the RTX 3080.
A turn equivalent is "Baseline"'s fp64 J/K pass, 0.359 s.

- **Five rows are #3187's runs:** the two finite differences and the three
  analytic rows.
- **Two rows are composites,** as the issue asks.
  - The composites start from the default run less its `cphf` scope. No
    file of #3187's run gives that scope apart, so the harness's store
    solve over the step's own 117 columns stands in for it: 200.3 s
    ("Harness"). The rest of the default run is 75.8 s: `df_hessian`
    41.8 s, `hessian_response` less the solve 23.3 s, and the setup and
    the other steps 10.7 s.
  - Each prototype's own solve and build are then added: `cphf` and
    build from its section, over the 114 coordinates alone, since both
    ran `--coordinates-only`.
  - **The same construction undershoots the triangle by 15 %.** It gives
    the explicit row 75.8 + 8.64 + 17.8 = 102.2 s, against its measured
    88.8 s. Take that as the composites' error.

| Row | Seconds | fp64 turn equivalents | Over one-sided | Over central | Source |
|---|---|---|---|---|---|
| finite difference, one-sided, 3N = 114 points | 1094 | 3047 | 1 | 0.5 | "Baseline" |
| finite difference, central, 6N = 228 points | 2188 | 6095 | 2 | 1 | "Baseline" |
| analytic, the defaults (CPHF on the MO store) | 276.1 | 769 | 0.252 | 0.126 | "Baseline" |
| analytic, `explicit_orbital_hessian = true` (fp64 triangle) | 88.8 | 247 | 0.081 | 0.041 | "Baseline" |
| analytic, `[eri] fp32_copy = true` (fp32 sweeps on the store) | 119.8 | 334 | 0.110 | 0.055 | "Baseline" |
| analytic, the inner-outer's `cphf` (62.2 s + 7.5 s build) in the default's place | 145.5 | 405 | 0.133 | 0.066 | composite: "Inner-outer" |
| analytic, the fp32 triangle's `cphf` (32.6 s + 15.2 s build) in the default's place | 123.6 | 344 | 0.113 | 0.057 | composite: "fp32 triangle" |

**The flops a row counts.** Multiply-adds are the probe's and are doubled
to flops here, so they compare with "Baseline"'s rate in GFLOP/s.

- **The turn:** "Baseline"'s 64.9 GFLOP.
- **A store product:** `n_aux (n_vir² n_occ + 3 n_vir n_occ²)`, 23.99
  Gmul-add a column.
- **A triangle product:** `(n_vir n_occ)²`, 0.572 a column.
- **The triangle's build:** `1.5 n_aux (n_vir n_occ)²`, 1597, once.
- **The kept blocks' build:** `2 n_aux n_vir²` a kept pair, 705 for 2118
  pairs, once. Their product is 0.464 a column ("Probe").

What each row counts, and leaves out:

- **Finite differences:** a point's 17 SCF turns. Not counted: the
  gradient's steps (2.3 s) and the setup (1.5 s), 3.8 s of a point's
  9.6 s.
- **The defaults:** 12.70 store product-columns a column over 117
  columns.
- **The triangle:** 12.70 triangle product-columns a column, plus the
  build.
- **`fp32_copy`:** 2.00 fp64 and 11.61 fp32 store product-columns a
  column. This is an estimate. #3187 does not report the split, so it
  takes the fp32 triangle's harness row, the same recurrence with the
  same fp32 phase rule (#3191: 12 fp32 sweeps, then the restart and the
  closing product). Its measured solve is taken as `hessian_response`
  less the default's non-solve 23.3 s, so 48.5 s.
- **The inner-outer:** 4.00 store product-columns, 14.60 kept-block fp32
  product-columns and the blocks' build, over 114 columns.
- **The fp32 triangle:** 2.00 store product-columns and 11.61 fp32
  triangle product-columns, plus the build, over 114 columns.
- **Every analytic row:** the uncounted rest (`df_hessian`, the
  derivative J/K, B and the setup) is carried at its measured seconds.

**The arithmetic check: each row at the card's own ratio.**

- **The card's ratio:** "Baseline"'s fp32 rate over its fp64 rate,
  4194 / 181 = 23.2.
- **The prediction:** a row's counted part, `F_fp64 / rate_fp64 + F_fp32
  / (R rate_fp64)`, against the measured time of the part it stands for.
- **At one rate, "Baseline"'s 181 GFLOP/s:**
  - **Within 1.5×:** finite differences 6.10 s against 5.8 s a point
    (1.05×), and the triangle 27.0 s against 26.4 s (1.02×).
  - **Outside, all four rows that make store products:** the defaults
    393.9 s against 200.3 s (1.97×), `fp32_copy` 77.6 s against 48.5 s
    (1.60×), the inner-outer 129.1 s against 69.7 s (1.85×), and the fp32
    triangle 78.5 s against 47.8 s (1.64×).
- **Why the store rows miss: one rate is what the flop count leaves out.**
  The store product's gemms contract `n_aux` = 1861 deep at widths of
  `n_vir n_occ`. They run at 356 GFLOP/s: 1485.9 product-columns × 47.99
  GFLOP in 200.3 s. That is 1.97× the SCF pass's 181 GFLOP/s on `n_ao` =
  379 and 1.6× the harness's `n_ao` gemm (217 to 224 GFLOP/s). The two
  prototype sections both read 0.13 s a store column, 369 GFLOP/s.
- **At the store's own 356 GFLOP/s,** the other flops at 181 and every
  fp32 flop at 181 R, every row is within:

| Row | Counted, predicted at R = 23.2 (s) | Measured (s) | Predicted over measured |
|---|---|---|---|
| finite difference, a point's 17 turns | 6.1 | 5.8 | 1.05 |
| the defaults' solve | 200.3 | 200.3 | 1.00 (the rate is fit here) |
| the triangle's solve and build | 27.0 | 26.4 | 1.02 |
| `fp32_copy`'s solve (estimated split) | 47.1 | 48.5 | 0.97 |
| the inner-outer's solve and build | 69.6 | 69.7 | 1.00 |
| the fp32 triangle's solve and build | 48.7 | 47.8 | 1.02 |

The predicted tables below use that rule, with the card's fp64 rates held
and its fp32 rate set to R times the SCF pass's. Read them for the
ordering and the ratios, not the seconds: on a card with full-rate fp64
every row is faster.

**Predicted at R = 2** (A100, H100, GH200):

| Row | Seconds | fp64 turn equivalents | Over one-sided | Over central |
|---|---|---|---|---|
| finite difference, one-sided | 1127 | 3140 | 1 | 0.5 |
| finite difference, central | 2255 | 6280 | 2 | 1 |
| the defaults | 276.1 | 769 | 0.245 | 0.122 |
| the fp64 triangle | 89.4 | 249 | 0.079 | 0.040 |
| `fp32_copy` | 282.9 | 788 | 0.251 | 0.125 |
| the inner-outer | 149.3 | 416 | 0.132 | 0.066 |
| the fp32 triangle | 128.4 | 358 | 0.114 | 0.057 |

**Predicted at R = 64** (the RTX 3080's class, whose datasheet ratio is
64 but whose measured ratio here is 23.2):

| Row | Seconds | fp64 turn equivalents | Over one-sided | Over central |
|---|---|---|---|---|
| finite difference, one-sided | 1127 | 3140 | 1 | 0.5 |
| finite difference, central | 2255 | 6280 | 2 | 1 |
| the defaults | 276.1 | 769 | 0.245 | 0.122 |
| the fp64 triangle | 89.4 | 249 | 0.079 | 0.040 |
| `fp32_copy` | 108.5 | 302 | 0.096 | 0.048 |
| the inner-outer | 145.2 | 404 | 0.129 | 0.064 |
| the fp32 triangle | 124.3 | 346 | 0.110 | 0.055 |

- **The card at hand, at R = 23.2,** lands between the two tables:
  - the rows at R = 64 are within 10 % of the measured ones (`fp32_copy`
    108.5 against 119.8 s, the inner-outer 145.2 against 145.5, the fp32
    triangle 124.3 against 123.6);
  - at R = 2, `fp32_copy` alone moves far (282.9 s), because its 11.6
    fp32 store products a column lose their 23× discount.
- **The order at R = 2:** the fp64 triangle, then the fp32 triangle, then
  the inner-outer, then the defaults and `fp32_copy`, which tie.
- **The order at R = 64:** the fp64 triangle, then `fp32_copy`, then the
  fp32 triangle, then the inner-outer, then the defaults.
- **The verdict holds at both ratios:** the fp64 triangle leads by 1.2× or
  more wherever it fits.

**One size up: gly10** (734 AOs, 3606 aux, 155 occupied, 579 virtual, 73
atoms: 219 coordinates and 222 columns).

- **Counts a column are held at gly5's.** gly10's first 38-atom batch took
  13 sweeps, against gly5's 12 over the coordinates ("What a run measured"
  in `docs/hessian.md`). A point's SCF is held at 17 turns.
- **The kept blocks** are at the probe's bound, 46.3 % of the pairs kept.
- **Per column:** a turn is 908.5 GFLOP, a store product 337.9 Gmul-add,
  a triangle product 8.05.
- **Once a run:** the triangle's build is 43,565 Gmul-add, the kept
  blocks' at most 13,534.
- **Flops are TFLOP of counted work.** `docs/hessian.md` measured the
  uncounted part on the 3080 (`df_hessian` 866 s, the derivative J/K
  257 s at one atom a batch). At gly10 it is as large as the solve.

| Row | fp64 TFLOP | fp32 TFLOP | fp64-equivalent at 2 | at 64 | Over one-sided at 2 | at 64 | Host bytes beside the 8.75 GB MO store |
|---|---|---|---|---|---|---|---|
| finite difference, one-sided, 219 points | 3382 | 0 | 3382 | 3382 | 1 | 1 | none |
| finite difference, central, 438 points | 6765 | 0 | 6765 | 6765 | 2 | 2 | none |
| the defaults | 1905 | 0 | 1905 | 1905 | 0.563 | 0.563 | none |
| the fp64 triangle | 132.6 | 0 | 132.6 | 132.6 | 0.039 | 0.039 | 32.2 GB |
| `fp32_copy` | 300.0 | 1742 | 1171 | 327.2 | 0.346 | 0.097 | none |
| the inner-outer | 619.0 | 28.0 | 633.0 | 619.4 | 0.187 | 0.183 | at most 7.4 GB of fp32 blocks |
| the fp32 triangle | 383.1 | 41.0 | 403.6 | 383.7 | 0.119 | 0.113 | 16.1 GB |

- **The order and the ratios are gly5's.** Every counted row grows as
  `N⁵`: 3N columns or points, each `N⁴`, and the triangle's build
  `n_aux (n_vir n_occ)²`. So the counted ratios barely move. The
  defaults are 0.567 of the one-sided count at gly5 (71.3 of 125.7
  TFLOP) and 0.563 at gly10, and the triangle 0.039 at both. A store
  product does 41.9 times a triangle product's work at both sizes
  (`n_aux (1/n_occ + 3/n_vir)`). What changes with size is the bytes.
- **The triangle is 32.2 GB of host heap at gly10.** With the 8.75 GB
  store that is 41 GB together, against the host cap. Where that does not
  fit, the fp32 triangle needs 25 GB with the store and the inner-outer's
  blocks 16 GB.
- **At one atom a batch, streaming leads the triangle's CPHF.** gly10 on
  the 3080 runs one atom a batch, so each batch's 17 products stream the
  32.2 GB triangle. That is about 4,700 s ("What a run measured"),
  against the products' 45 TFLOP (about 250 s at 181 GFLOP/s).

**The recommendation**, each line an issue filed outside the milestone,
or the reason none is.

- **`[scf.response] explicit_orbital_hessian` unset turns on under
  `[scf]` with `[hessian]` where the triangle and the MO store fit the
  host cap: #3556.** It is the rule `[mp2]` with `[hessian]` already
  has.
  - Measured 3.1× on the whole gly5 Hessian (276.1 to 88.8 s), with the
    same Hessian.
  - By the count it wins once a run makes more than `1.5 n_aux / 40.9`
    product-columns, 68 at gly5. Every Hessian does.
- **The CPHF's column block, sized by its own room rather than the
  derivative J/K's atom batch: #3557.** It follows from #3556: at a narrow
  atom batch the triangle's stream, not its arithmetic, sets the solve.
- **The inner-outer solve lands, with #3190's operator** (operator 3 at
  τ = 1e-4 in fp32: exchange kept for the Pipek-Mezey pairs, Coulomb whole
  from the store). It lands on the MO store's path alone, behind a key
  that is off by default.
  - **The pieces:** #3558 (the flexible outer PCG in `fb-recipes`), #3559
    (the kept blocks and their fp32 product on `EriManager`) and #3560
    (the step, the localization driver factored, the τ key, the blocks'
    tenant).
  - **It is for runs past the triangle's host cap.** There it measured
    3.1× over the store's fp64 solve on the 3080 (191.5 to 62.2 s).
  - **The key stays off by default** because of `fp32_copy`'s restart on
    the store. That restart is already in the tree and needs 2 exact store
    products a column against the inner-outer's 4. By the count (48.0 +
    278.5 / R against 102.2 + 6.8 / R Gflop a coordinate), the inner-outer
    wins only below R ≈ 5: 1.8× at R = 2, and a loss on the 3080's class.
  - **The other operators lose to operator 3:** operator 2 on the store
    loses to it and to `fp32_copy` at both ratios, and operator 4 gains
    under 1 % over it ("Probe").
- **The fp32 triangle (#3191; #3027's triangle half) does not land, and
  no issue is filed.** #3027 is closed: its fp32 product over the fp64
  triangle already landed.
  - **What is left is the fp32-held triangle,** and its only gain is host
    bytes: half the triangle, so it reaches `2^(1/4)` = 1.19 times
    further in molecule size.
  - **In that band its cost is the store's fp64 finish,** 30 of its 32.6 s
    on the 3080.
  - **It does not pay on either kind of card.** On the 3080's class it
    ties `fp32_copy` on the store (47.8 s against about 48.5 s measured;
    124.3 against 108.5 s predicted at R = 64). On fp64-strong cards it
    beats the inner-outer that #3560 would run there by about 1.4×
    (52.6 against 73.5 s counted at R = 2).
  - **That is too narrow a band for a second triangle dtype, a key and a
    split operator in the solver.** Revisit only if a run that matters
    sits in it, or if an exact fp64 product cheaper than the store's
    (the AO J/K pass, unmeasured) removes the finish.
- **What leads once the solve is cheap: `df_hessian`, #3561.**
  - **At gly5 with the triangle:** `df_hessian` is 40.3 of 88.8 s (45 %).
    In `hessian_response`'s 41.0 s, the triangle's build is 17.8 s, the
    derivative J/K about 13 s, and the solve 8.6 s.
  - **At gly10:** `df_hessian` is 866 s, against the build's 668 s and a
    solve of about 250 s by the count once #3557 lands.
  - **Inside `df_hessian`, the cross terms are 75 % at gly5.** `Y and Z`'s
    about 98,000 small gemms are 29 %, `X` 24 % and the `trsm` 14 %;
    `ssd2eri3` is the other 24 %.
  - **None of these has a flop count.** #3561 counts them against the
    card's rate and names the lever.
  - **The triangle's build needs no issue.** It is gemm-bound at the
    card's fp64 rate (17.6 s predicted against 17.8 s measured), so only a
    cheaper count would move it, and none is known.
- **Finite differences need no issue.** Their 3N points are independent
  runs, so they divide across cards where the analytic Hessian does not.
  Even so, one-sided differences on twelve cards would only tie the
  triangle's run on one (1094 / 88.8 = 12.3). The existing `[hessian]`
  covers what a user would want.

Checked before filing: #3027 (closed: the fp32 products landed), #3134
(`fb-mcscf`'s J/K passes, not this Hessian), #3478 (the state average's
`sa_terms`, unrelated), #1088 (Notay's flexible CG for inexact products,
closed unbuilt; #3558 is the Polak-Ribière outer the probe measured),
and no open issue on `df_hessian`, the CPHF's atom batch or the triangle's
default.

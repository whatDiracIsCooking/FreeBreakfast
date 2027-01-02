# The five analytic Hessians today (#7906)

What each method's Hessian plans, counts and takes on one card, by the `fbf`
binary alone. The later pages of this directory compare with these numbers,
not with those of [`docs/measured/`](../../docs/measured/), which predate
later changes.

- **Commit**: f6a301729, main on 2027-01-02. It is before #7864, which
  changes what a QD state's `nevpt2_hessian_response` reserves, so the device
  bytes of the two QD cases and of L-RSB are "before #7864".
- **Card**: one NVIDIA GeForce RTX 3080 (sm_86, 10 GB, driver 580.126.20,
  CUDA 13.0.88), preset `cuda`, beside a Ryzen 9 5900X. HIP was not run.
- **Runs**: one run a case, each its own hold of the card's lock, on
  2027-01-02. The load average was 2 to 5 on 24 threads, from other work.
  No run is held to a bar. Every case fits at its default memory settings.

Bytes and counts carry to another card. Seconds do not.

## How a case is run

```bash
cmake --preset cuda && cmake --build --preset cuda
FB_RUST_BUILD_DIR=$PWD/build-cuda CARGO_TARGET_DIR=$PWD/target/cuda \
  cargo build --locked --release -p fb-steps --bin fbf
B=$PWD/target/cuda/release/fbf
$B <case>.toml --budget-only                                    # the plan
bash -c '. devtools/lib.sh && with_gpu_card cuda '"$B"' <case>.toml'
```

Each config is given whole under its case. The `.xyz` files are
`tests/data/gly5.xyz`, `benzene.xyz` and `decapentaene.xyz`, and for
`h2co.xyz` `steps/tests/data/nevpt2_gradient/h2co_skew_ccpvdz_sa3.xyz`;
`gly3.xyz` is under its case. Each config keeps the settings of the
`docs/measured/` page it follows, with two keys the same in every case:
`sync_stages = true`, so a scope's time is the device's, and 4 and 4 host
threads, since the box was shared (the CCSD, CASSCF and NEVPT2 pages left the
threads at their defaults, and the NEVPT2 page left `sync_stages` off).

## What the columns mean

- **Device scratch, Pinned scratch**: the step's own plan, from
  `budget.txt`. The steps run one at a time on gpu0, so the packed scratch is
  the largest step's, not the sum. **Heap kept** is the host heap of the
  step's outputs.
- **J/K passes**: the `contract` scopes in `timing.json`, one a call over the
  fitted B whatever the number of densities in it.
- **Walks**: the `walk` scopes, the derivative J/K's passes over the
  derivative three-centre integrals. The scope closes twice a walk, the
  second time for its closing trsm (`jk_derivative/walk.rs`, `solve_g`), so
  the walks over the integrals are **half the number given**, in every case
  here. **X builds**: the `X` scopes outside a walk, one an atom and a batch,
  where the same integrals are built for a half-transform (the fitted
  derivative, and `df_hessian`'s cross terms). The next column is the two's
  seconds together. Both counts depend on the runs of atoms the memory
  allows, so compare them at equal runs.
- **Explicit passes**: the `explicit pass` scopes, one a whole pass over the
  second-derivative integrals (gradient-only passes, `pass two`, are in the
  scope tables).
- **Seconds**: the step's `run`. **Share**: of execute mode.
- **Solver products (columns)**: products of the response operator, from the
  run's log and `hessian.json`. CPHF's and MP2's Z-vector's are products over
  a block of every column; the CASSCF side's (CP, Z-vector) are summed over
  the columns.

Counts that no output prints are marked *derived*, with their formula.

## The table

| Case | Device total | of it scratch, packed | Pinned | Heap | Solver products (columns) | J/K passes | Walks; X builds; explicit passes | Execute |
|---|---|---|---|---|---|---|---|---|
| gly5 DF-RHF | 3.77 GiB | 670.11 MiB | 777.13 MiB | 3.91 GiB | CPHF 17 (117) | 19 | 2; 266; 1 | 87.8 s |
| gly3 DF-MP2 | 4.56 GiB | 2.21 GiB | 918.77 MiB | 3.07 GiB | CPHF 25 (75); Z-vector 21 (1) | 43 | 4; 504; 1 | 238.4 s |
| benzene DF-CCSD | 2.39 GiB | 2.01 GiB | 1.37 GiB | 2.87 GiB | right sigmas 706 (39); CPHF 18 sweeps (39) | 30 | 2; 48; 1 | 1208.7 s |
| decapentaene CAS(6,6), one root | 4.13 GiB | 2.85 GiB | 830.71 MiB | 149.72 MiB | CP 1729 (69) | 291 | 4; 66; 1 | 91.3 s |
| decapentaene CAS(6,6), root 1 of two | 3.28 GiB | 2.00 GiB | 977.02 MiB | 131.53 MiB | CP 1901 (69); Z-vector 27 (1) | 896 | 72; 814; 2 | 227.1 s |
| H₂CO SC, one root | 904.24 MiB | 715.99 MiB | 67.43 MiB | 19.11 MiB | CP 357 (15); Z-vector 22 (1) | 377 | 68; 132; 5 | 32.5 s |
| H₂CO PC, one root | 865.46 MiB | 677.20 MiB | 66.57 MiB | 26.12 MiB | CP 357 (15); Z-vector 22 (1) | 377 | 68; 132; 5 | 64.6 s |
| H₂CO SC-QD, state 1 of three | 908.40 MiB | 720.14 MiB | 72.93 MiB | 47.32 MiB | CP 328 (15); Z-vectors 20, 21, 22, 21 (4) | 693 | 36; 76; 4 | 40.8 s |
| H₂CO PC-QD, state 1 of three | 947.64 MiB | 759.39 MiB | 71.11 MiB | 54.97 MiB | CP 328 (15); Z-vectors 20, 22, 22, 21 (4) | 695 | 36; 76; 4 | 183.4 s |

Device total is the plan's: outputs, packed scratch, the BLAS workspace's
128 MiB and the rows of B that stay resident. The defaulted cap was 4.92 GiB.

What the rows say:

- **DF-RHF** is two halves: `hessian_response` (44 %) and `df_hessian`
  (43 %). The cross terms are 70 % of `df_hessian`, 26.2 s, of which
  10.9 s builds X and 6.6 s is the triangular solve.
- **DF-MP2** is `mp2_hessian_amplitudes`, 80 %, and that step is its
  `response phase`, 117.9 s, half the run.
- **DF-CCSD** is `ccsd_hessian_amplitudes`, 98 %. Its 706 right sigmas are
  two thirds of the run (`column`, 797.8 s), and ζ's `quadratic` (133.6 s), the
  first-order densities (110.0 s) and the host's `rotation` and `stacks`
  (96.2 s) are most of the rest.
- **CASSCF** is the CP solve: 78 % at one root, and 85.5 s of 227 s at
  two. At one root 91 % of the solve is J/K passes, and in them the
  half-transforms take twice K's time. At two roots `lxl` (38.3 s), `third`
  (17.4 s) and z_o (30.4 s) come next.
- **NEVPT2** depends on the contraction. PC's `product` is 34.7 s against
  SC's 2.7 s at one root, and 157.1 s against 14.4 s at a QD state, where it
  is 86 % of the run. The rest of SC's run is derivative integrals: at one
  root the z terms take 21.0 s, and at a QD state `df_hessian` takes 16.1 s.
- **Memory**: one step sets each plan's scratch. It is
  `nevpt2_hessian_response` for every NEVPT2 case (677 to 759 MiB, the next
  step 86 to 211 MiB), `mp2_hessian_amplitudes`, `ccsd_hessian_amplitudes`,
  `df_hessian` for the one-root CASSCF, and for the two-root one
  `casscf_hessian_response`, with `df_hessian` 3 % under it.

## gly5, DF-RHF

38 atoms, 379 AOs, 1861 aux functions, 80 occupied.

```toml
sync_stages = true

[molecule]
xyz = "gly5.xyz"

[basis]
name = "cc-pvdz"

[eri]
aux_basis = "cc-pvdz-jkfit"

[scf]

[hessian]

[resources]
host_task_threads = 4
host_compute_threads = 4
```

| Step | Device scratch | Pinned scratch | Heap kept | J/K passes | Walks | X builds | Walks and X builds | Explicit passes | Seconds | Share |
|---|---|---|---|---|---|---|---|---|---|---|
| `hessian_shell` | — | — | 409.56 MiB | — | — | — | — | — | 3.419 | 3.9 % |
| `eri` | 179.09 MiB | 4.10 MiB | — | — | — | — | — | — | 1.081 | 1.2 % |
| `scf` | 32.31 MiB | 2.20 MiB | 2.19 MiB | 19 | — | — | — | — | 6.925 | 7.9 % |
| `mo_store` | — | — | 1.12 GiB | — | — | — | — | — | 1.698 | 1.9 % |
| `one_electron_hessian` | — | — | 406.12 KiB | — | — | — | — | — | 0.039 | 0.0 % |
| `hessian_response` | 670.11 MiB | 511.41 MiB | 2.27 GiB | — | 2 | — | 12.49 s | — | 39.077 | 44.5 % |
| `response_hessian` | 75.35 MiB | 37.65 MiB | 101.53 KiB | — | — | — | — | — | 0.013 | 0.0 % |
| `df_gradient` | 77.54 MiB | 30.54 MiB | 117.29 MiB | — | — | — | — | — | 1.120 | 1.3 % |
| `df_hessian` | 135.08 MiB | 84.86 MiB | 304.59 KiB | — | — | 266 | 10.89 s | 1 | 37.470 | 42.7 % |
| `hessian` | 1.59 MiB | 4.96 MiB | 105.98 KiB | — | — | — | — | — | 0.324 | 0.4 % |

Under 0.1 % each, 0.250 s together: `core_hamiltonian`, `metric`, `overlap`, `orthogonalizer`, `guess`, `densities`, `one_electron_gradient`, `gradient`.

CPHF: 114 coordinates in one batch of 38 atoms, and the field's three columns
beside them; 16 sweeps, 17 products over an explicit orbital Hessian of
2,288,761,280 bytes on the host, no J/K call, largest residual 9.9e-7.

| Scope, 3 % of the run and over | Closings | Seconds | Share |
|---|---|---|---|
| `scf` › loop | 1 | 6.92 | 7.9 % |
| `scf` › loop › contract | 19 | 6.14 | 7.0 % |
| `scf` › loop › contract › K | 171 | 3.61 | 4.1 % |
| `hessian_shell` › one-electron store | 1 | 3.42 | 3.9 % |
| `hessian_response` › derivative J/K | 1 | 13.26 | 15.1 % |
| `hessian_response` › derivative J/K › walk | 2 | 12.49 | 14.2 % |
| `hessian_response` › response | 1 | 25.81 | 29.4 % |
| `hessian_response` › response › orbital Hessian | 1 | 16.61 | 18.9 % |
| `hessian_response` › response › batch | 1 | 9.14 | 10.4 % |
| `hessian_response` › response › batch › G and B | 1 | 3.84 | 4.4 % |
| `hessian_response` › response › batch › cphf | 1 | 5.30 | 6.0 % |
| `df_hessian` › three-center and cross terms | 1 | 37.46 | 42.7 % |
| `df_hessian` › three-center and cross terms › explicit pass | 1 | 11.27 | 12.8 % |
| `df_hessian` › three-center and cross terms › explicit pass › launches | 9 | 11.12 | 12.7 % |
| `df_hessian` › three-center and cross terms › cross terms | 1 | 26.18 | 29.8 % |
| `df_hessian` › three-center and cross terms › cross terms › batch | 7 | 26.16 | 29.8 % |
| `df_hessian` › three-center and cross terms › cross terms › batch › X | 266 | 10.89 | 12.4 % |
| `df_hessian` › three-center and cross terms › cross terms › batch › X L | 798 | 4.27 | 4.9 % |
| `df_hessian` › three-center and cross terms › cross terms › batch › trsm | 7 | 6.55 | 7.5 % |

## gly3, DF-MP2

24 atoms, 237 AOs, 1163 aux functions; 13 frozen, 37 active occupied and
187 virtual orbitals. The geometry is gly5's first three residues (its first
22 atoms), then its last two atoms, the C-terminal OH, translated by
the difference of the third and fifth residues' carbonyl carbons (atoms 18
and 32 of the file):

```text
24
gly3: gly5's first three residues, its OH moved by the carbonyl carbons' difference
N       0.00000      0.00000      0.00000
C       1.44675      0.00000      0.00000
C       1.96825      0.00000      1.43350
O       1.23855      0.00000      2.42187
H       1.79887     -0.89599     -0.52238
H       1.79973      0.89301     -0.52356
H      -0.47223     -0.00252      0.89965
H      -0.50800      0.07669     -0.87653
N       3.28785     -0.00000      1.66639
C       3.78246      0.00022      3.02597
C       5.30787      0.00017      3.02597
O       5.98722     -0.00002      2.00234
H       3.41197      0.89631      3.53531
H       3.41109     -0.89269      3.53683
H       3.97186      0.00237      0.91504
N       5.97787      0.00035      4.18645
C       7.42462      0.00009      4.18645
C       7.94612      0.00037      5.61994
O       7.21641      0.00075      6.60831
H       7.77658     -0.89610      3.66430
H       7.77776      0.89290      3.66265
H       5.50563     -0.00185      5.08610
O       9.28860     -0.00004      5.77143
H       9.92057     -0.00071      4.91544
```

```toml
sync_stages = true

[molecule]
xyz = "gly3.xyz"

[basis]
name = "cc-pvdz"

[eri]
aux_basis = "cc-pvdz-jkfit"

[scf]

[mp2]

[hessian]
terms = true

[resources]
host_task_threads = 4
host_compute_threads = 4
```

| Step | Device scratch | Pinned scratch | Heap kept | J/K passes | Walks | X builds | Walks and X builds | Explicit passes | Seconds | Share |
|---|---|---|---|---|---|---|---|---|---|---|
| `hessian_shell` | — | — | 133.63 MiB | — | — | — | — | — | 0.948 | 0.4 % |
| `eri` | 147.78 MiB | 1.62 MiB | — | — | — | — | — | — | 0.280 | 0.1 % |
| `scf` | 13.46 MiB | 881.75 KiB | 879.49 KiB | 19 | — | — | — | — | 1.044 | 0.4 % |
| `mp2_density` | 488.32 MiB | 123.08 MiB | 61.97 MiB | — | — | — | — | — | 0.624 | 0.3 % |
| `mp2_lagrangian` | 1.79 MiB | 1.36 MiB | 63.15 MiB | 1 | — | — | — | — | 0.315 | 0.1 % |
| `mp2_response` | 3.52 MiB | 2.95 MiB | 1.79 MiB | 22 | — | — | — | — | 1.359 | 0.6 % |
| `df_gradient` | 31.21 MiB | 13.25 MiB | 553.71 MiB | — | — | — | — | — | 1.321 | 0.6 % |
| `one_electron_hessian` | — | — | 162.00 KiB | — | — | — | — | — | 0.011 | 0.0 % |
| `df_hessian` | 52.91 MiB | 33.24 MiB | 121.50 KiB | — | — | 216 | 6.24 s | 1 | 22.602 | 9.5 % |
| `mo_store` | — | — | 281.53 MiB | — | — | — | — | — | 0.319 | 0.1 % |
| `hessian_response` | 220.73 MiB | 142.15 MiB | 465.24 MiB | 1 | 2 | — | 2.49 s | — | 8.911 | 3.7 % |
| `mp2_hessian_amplitudes` | 2.21 GiB | 660.55 MiB | 1.11 GiB | — | — | 288 | 3.94 s | — | 189.816 | 79.6 % |
| `mp2_hessian_response` | 158.48 MiB | 89.56 MiB | 376.68 MiB | — | 2 | — | 5.18 s | — | 11.659 | 4.9 % |
| `hessian` | 1.09 MiB | 51.25 KiB | 603.63 KiB | — | — | — | — | — | 0.037 | 0.0 % |

Under 0.1 % each, 0.132 s together: `core_hamiltonian`, `metric`, `overlap`, `orthogonalizer`, `guess`, `mp2_pairs`, `densities`, `one_electron_gradient`, `gradient`, `mp2`.

CPHF: 72 coordinates in one batch and the field's three columns; 24 sweeps,
25 products over an explicit orbital Hessian of 349,727,400 bytes, one J/K
call, largest residual 1.0e-10. MP2's Z-vector: 20 sweeps and the true
residual's product, a J/K pass each. `mp2_hessian_amplitudes` runs 12 batches
of 2 atoms, its phase resident in blocks of 14 occupied orbitals, 6 perturbations a
pass: 36 tasks over the batches, *derived* as
`batches × ⌈6 / pass⌉ × ⌈37 / 14⌉` (`ResponsePhase::tasks`), each of which
rebuilds every row of the zeroth-order amplitudes. The field's batch comes
after them. `fit` closes 72 times, once a coordinate.

| Scope, 3 % of the run and over | Closings | Seconds | Share |
|---|---|---|---|
| `df_hessian` › three-center and cross terms | 1 | 22.60 | 9.5 % |
| `df_hessian` › three-center and cross terms › cross terms | 1 | 18.90 | 7.9 % |
| `df_hessian` › three-center and cross terms › cross terms › batch | 9 | 18.89 | 7.9 % |
| `mp2_hessian_amplitudes` › first-order B_ia | 12 | 23.81 | 10.0 % |
| `mp2_hessian_amplitudes` › response phase | 12 | 117.93 | 49.5 % |
| `mp2_hessian_amplitudes` › first-order Y | 72 | 10.76 | 4.5 % |
| `mp2_hessian_amplitudes` › first-order Y › waits | 576 | 8.71 | 3.7 % |
| `mp2_hessian_amplitudes` › fit | 72 | 12.80 | 5.4 % |
| `mp2_hessian_amplitudes` › fit › product | 72 | 7.63 | 3.2 % |
| `mp2_hessian_amplitudes` › pass two | 12 | 14.61 | 6.1 % |
| `mp2_hessian_amplitudes` › pass two › launches | 36 | 7.56 | 3.2 % |

## Benzene, DF-CCSD

12 atoms, 114 AOs, 558 aux functions; 6 frozen, 15 active occupied and 93
virtual orbitals. The run held the card for 20 minutes, one run that cannot
be cut.

```toml
sync_stages = true

[molecule]
xyz = "benzene.xyz"

[basis]
name = "cc-pvdz"

[eri]
aux_basis = "cc-pvdz-jkfit"

[scf]
energy_tolerance = 1e-12
commutator_tolerance = 1e-10

[ccsd]
energy_tolerance = 1e-11
amplitude_tolerance = 1e-9

[ccsd_lambda]
tolerance = 1e-9

[hessian]
terms = true

[resources]
host_task_threads = 4
host_compute_threads = 4
```

| Step | Device scratch | Pinned scratch | Heap kept | J/K passes | Walks | X builds | Walks and X builds | Explicit passes | Seconds | Share |
|---|---|---|---|---|---|---|---|---|---|---|
| `hessian_shell` | — | — | 19.35 MiB | — | — | — | — | — | 0.188 | 0.0 % |
| `ccsd` | 557.95 MiB | 93.24 MiB | 42.74 MiB | — | — | — | — | — | 5.632 | 0.5 % |
| `ccsd_lambda` | 822.46 MiB | 258.75 MiB | 153.31 MiB | — | — | — | — | — | 13.478 | 1.1 % |
| `one_electron_hessian` | — | — | 40.50 KiB | — | — | — | — | — | 0.002 | 0.0 % |
| `df_hessian` | 12.20 MiB | 7.65 MiB | 30.38 KiB | — | — | — | — | 1 | 0.572 | 0.0 % |
| `hessian_response` | 32.11 MiB | 21.30 MiB | 15.23 MiB | 1 | 2 | — | 0.38 s | — | 2.511 | 0.2 % |
| `ccsd_hessian_amplitudes` | 2.01 GiB | 1.31 GiB | 2.29 GiB | — | — | 48 | 0.66 s | — | 1184.453 | 98.0 % |
| `ccsd_hessian_response` | 14.45 MiB | 9.91 MiB | 26.86 MiB | — | — | — | — | — | 0.748 | 0.1 % |
| `hessian` | 776.75 KiB | 15.75 KiB | 41.91 KiB | — | — | — | — | — | 0.004 | 0.0 % |

Under 0.1 % each, 1.317 s together: `core_hamiltonian`, `overlap`, `metric`, `orthogonalizer`, `guess`, `eri`, `scf`, `mo_store`, `ccsd_density`, `ccsd_response`, `df_gradient`, `densities`, `one_electron_gradient`, `gradient`.

First-order solves: 39 columns (36 coordinates and the field's three), one
solve each, in two batches of 6 atoms and one of the field. They take 706
right sigmas in 745 Jacobi iterations, at most 21 a column, and 39 more
sigma-like passes build ξ^x. A sigma is 1.12 s, 0.556 s of it the `ladder` and
0.544 s `right`. Each column restarts its DIIS once. The store's `fit` and
`pass two` close 39 times each, once a column; `quadratic` takes 36 ζ^y, one
a coordinate. CPHF: 18 sweeps, one J/K call, largest residual 1.0e-10.
CCSD took 18 iterations and Λ 15. The host's `rotation` and `stacks`
take 37.9 s and 58.2 s over the 39 columns.

| Scope, 3 % of the run and over | Closings | Seconds | Share |
|---|---|---|---|
| `ccsd_hessian_amplitudes` › rotation | 39 | 37.94 | 3.1 % |
| `ccsd_hessian_amplitudes` › first-order amplitudes | 39 | 829.11 | 68.6 % |
| `ccsd_hessian_amplitudes` › first-order amplitudes › column | 39 | 797.79 | 66.0 % |
| `ccsd_hessian_amplitudes` › first-order amplitudes › column › ladder | 706 | 392.37 | 32.5 % |
| `ccsd_hessian_amplitudes` › first-order amplitudes › column › ladder › tile | 63540 | 257.66 | 21.3 % |
| `ccsd_hessian_amplitudes` › first-order amplitudes › column › ladder › ladder | 95310 | 101.95 | 8.4 % |
| `ccsd_hessian_amplitudes` › first-order amplitudes › column › right | 706 | 383.81 | 31.8 % |
| `ccsd_hessian_amplitudes` › first-order densities | 39 | 110.00 | 9.1 % |
| `ccsd_hessian_amplitudes` › first-order densities › ladder | 5733 | 37.74 | 3.1 % |
| `ccsd_hessian_amplitudes` › stacks | 39 | 58.23 | 4.8 % |
| `ccsd_hessian_amplitudes` › quadratic | 1 | 133.55 | 11.0 % |
| `ccsd_hessian_amplitudes` › quadratic › rows | 36 | 51.96 | 4.3 % |
| `ccsd_hessian_amplitudes` › quadratic › singles | 36 | 78.49 | 6.5 % |
| `ccsd_hessian_amplitudes` › quadratic › singles › tangent | 20088 | 70.36 | 5.8 % |

## Decapentaene, CASSCF CAS(6,6)

C₁₀H₁₂, 22 atoms, 200 AOs, 976 aux functions, 33 core orbitals.

### One root

```toml
sync_stages = true

[molecule]
xyz = "decapentaene.xyz"

[basis]
name = "cc-pvdz"

[eri]
aux_basis = "cc-pvdz-jkfit"

[casscf]
ncas = 6
nelecas = 6
active = [33, 34, 35, 36, 37, 42]
conv_tol_grad = 1e-8

[hessian]
terms = true

[resources]
host_task_threads = 4
host_compute_threads = 4
```

| Step | Device scratch | Pinned scratch | Heap kept | J/K passes | Walks | X builds | Walks and X builds | Explicit passes | Seconds | Share |
|---|---|---|---|---|---|---|---|---|---|---|
| `hessian_shell` | — | — | 89.87 MiB | — | — | — | — | — | 0.618 | 0.7 % |
| `eri` | 90.89 MiB | 1.13 MiB | — | — | — | — | — | — | 0.173 | 0.2 % |
| `scf` | 9.91 MiB | 628.50 KiB | 626.56 KiB | 16 | — | — | — | — | 0.644 | 0.7 % |
| `casscf` | 69.47 MiB | 32.64 MiB | 1.87 KiB | 169 | — | — | — | — | 3.900 | 4.3 % |
| `df_hessian` | 2.85 GiB | 573.68 MiB | 55.44 MiB | 4 | 4 | 66 | 4.85 s | 1 | 15.071 | 16.5 % |
| `casscf_hessian_response` | 167.61 MiB | 42.39 MiB | 3.66 MiB | 102 | — | — | — | — | 71.332 | 78.1 % |
| `hessian` | 1.03 MiB | 44.25 KiB | 138.71 KiB | — | — | — | — | — | 0.105 | 0.1 % |

Under 0.1 % each, 0.074 s together: `core_hamiltonian`, `metric`, `overlap`, `orthogonalizer`, `guess`.

CP solve: 69 columns (66 coordinates and the field's three) in one batch,
1729 products of H̃ in 102 J/K passes that hold 7314 exchange builds (the
`K` scopes, one a density and aux batch); largest unreduced residual 6.3e-11.
Sigmas: at least 1729 of H′, *derived* as products × roots
(`RelaxedHessian`'s `derivative_sigmas`); the inner CI solves' are counted in
the code but printed nowhere. Derivative runs: 1 of 22 atoms, 66 first-order
sigmas.

| Scope, 3 % of the run and over | Closings | Seconds | Share |
|---|---|---|---|
| `casscf` › loop | 1 | 3.89 | 4.3 % |
| `casscf` › loop › step | 7 | 3.01 | 3.3 % |
| `casscf` › loop › step › contract | 145 | 2.79 | 3.1 % |
| `df_hessian` › derivative | 1 | 7.56 | 8.3 % |
| `df_hessian` › derivative › jk derivative | 1 | 3.81 | 4.2 % |
| `df_hessian` › derivative › jk derivative › walk | 4 | 3.40 | 3.7 % |
| `df_hessian` › derivative › g of tau | 1 | 3.51 | 3.8 % |
| `df_hessian` › derivative › g of tau › contract | 1 | 3.49 | 3.8 % |
| `df_hessian` › explicit | 1 | 5.25 | 5.8 % |
| `casscf_hessian_response` › solve | 1 | 71.24 | 78.0 % |
| `casscf_hessian_response` › solve › contract | 100 | 64.78 | 71.0 % |
| `casscf_hessian_response` › solve › contract › half-transform | 7312 | 40.93 | 44.8 % |
| `casscf_hessian_response` › solve › contract › K | 7312 | 20.70 | 22.7 % |

### Root 1 of two, equal weights

The config above with `nroots = 2` in `[casscf]`, whose default weights are
equal, and `root = 1` in `[hessian]`:

```toml
sync_stages = true

[molecule]
xyz = "decapentaene.xyz"

[basis]
name = "cc-pvdz"

[eri]
aux_basis = "cc-pvdz-jkfit"

[casscf]
ncas = 6
nelecas = 6
active = [33, 34, 35, 36, 37, 42]
conv_tol_grad = 1e-8
nroots = 2

[hessian]
root = 1
terms = true

[resources]
host_task_threads = 4
host_compute_threads = 4
```

| Step | Device scratch | Pinned scratch | Heap kept | J/K passes | Walks | X builds | Walks and X builds | Explicit passes | Seconds | Share |
|---|---|---|---|---|---|---|---|---|---|---|
| `hessian_shell` | — | — | 89.87 MiB | — | — | — | — | — | 0.614 | 0.3 % |
| `scf` | 9.91 MiB | 628.50 KiB | 626.56 KiB | 16 | — | — | — | — | 0.646 | 0.3 % |
| `casscf` | 69.61 MiB | 32.65 MiB | 2.17 KiB | 511 | — | — | — | — | 13.664 | 6.0 % |
| `casscf_response` | 60.90 MiB | 32.30 MiB | 40 B | 101 | — | — | — | — | 3.214 | 1.4 % |
| `df_hessian` | 1.95 GiB | 719.99 MiB | 36.83 MiB | 18 | 72 | 330 | 27.32 s | 2 | 65.148 | 28.7 % |
| `casscf_hessian_response` | 2.00 GiB | 481.62 MiB | 4.01 MiB | 250 | — | 484 | 4.43 s | — | 144.123 | 63.5 % |
| `hessian` | 1.03 MiB | 44.25 KiB | 206.78 KiB | — | — | — | — | — | 0.101 | 0.0 % |

Under 0.1 % each, 0.250 s together: `core_hamiltonian`, `metric`, `overlap`, `orthogonalizer`, `guess`, `eri`.

CP solve: 69 columns in batches of 31, 1901 products of H̃ in 232 J/K passes;
largest unreduced residual 6.6e-11. The Z-vector: 27 products. Sigmas:
at least 3802 of H′ in the CP solve, *derived* as above. Derivative runs of 9
of the 22 atoms, three for the 22, at two densities each in `derivative` and
z_c; 264 first-order sigmas.

| Scope, 3 % of the run and over | Closings | Seconds | Share |
|---|---|---|---|
| `casscf` › loop | 1 | 13.66 | 6.0 % |
| `casscf` › loop › step | 17 | 10.51 | 4.6 % |
| `casscf` › loop › step › contract | 433 | 9.14 | 4.0 % |
| `df_hessian` › derivative | 1 | 16.14 | 7.1 % |
| `df_hessian` › derivative › jk derivative | 6 | 8.22 | 3.6 % |
| `df_hessian` › derivative › jk derivative › walk | 24 | 7.11 | 3.1 % |
| `df_hessian` › derivative › g of tau | 6 | 7.20 | 3.2 % |
| `df_hessian` › derivative › g of tau › contract | 6 | 7.15 | 3.1 % |
| `df_hessian` › explicit | 1 | 48.84 | 21.5 % |
| `df_hessian` › explicit › z_c | 1 | 16.21 | 7.1 % |
| `df_hessian` › explicit › z_c › jk derivative | 6 | 8.22 | 3.6 % |
| `df_hessian` › explicit › z_c › jk derivative › walk | 24 | 7.12 | 3.1 % |
| `df_hessian` › explicit › z_c › g of tau | 6 | 7.20 | 3.2 % |
| `df_hessian` › explicit › z_c › g of tau › contract | 6 | 7.15 | 3.1 % |
| `df_hessian` › explicit › z_o | 1 | 30.44 | 13.4 % |
| `df_hessian` › explicit › z_o › rotated fock | 1 | 11.07 | 4.9 % |
| `df_hessian` › explicit › z_o › rotated explicit | 1 | 14.86 | 6.5 % |
| `df_hessian` › explicit › z_o › rotated explicit › cross terms | 2 | 7.39 | 3.3 % |
| `df_hessian` › explicit › z_o › rotated explicit › cross terms › batch | 6 | 7.37 | 3.2 % |
| `casscf_hessian_response` › solve | 1 | 85.51 | 37.6 % |
| `casscf_hessian_response` › solve › contract | 232 | 74.05 | 32.6 % |
| `casscf_hessian_response` › solve › contract › half-transform | 8016 | 45.51 | 20.0 % |
| `casscf_hessian_response` › solve › contract › K | 8016 | 23.56 | 10.4 % |
| `casscf_hessian_response` › third | 1 | 17.41 | 7.7 % |
| `casscf_hessian_response` › lxl | 1 | 38.31 | 16.9 % |

## Skew H₂CO, cc-pVTZ, CAS(4,3) NEVPT2

4 atoms, 88 AOs, 218 aux functions, 6 core orbitals, 12 Cartesian directions.
It is S2 of
[`docs/measured/nevpt2_hessian.md`](../../docs/measured/nevpt2_hessian.md). One
config serves the four cases; this is PC-QD's:

```toml
sync_stages = true

[molecule]
xyz = "h2co.xyz"

[basis]
name = "cc-pvtz"

[eri]
aux_basis = "cc-pvtz-jkfit"
schwarz_threshold = 0.0

[scf]
energy_tolerance = 1e-12
commutator_tolerance = 1e-10

[casscf]
ncas = 3
nelecas = 4
conv_tol_grad = 1e-10
nroots = 3

[nevpt2]
contraction = "pc"
quasi_degenerate = true

[hessian]
root = 1
terms = true

[resources]
host_task_threads = 4
host_compute_threads = 4
```

| Case | `contraction` | `quasi_degenerate` | `nroots` | `[hessian] root` |
|---|---|---|---|---|
| SC, one root | `"sc"` | left out | left out | left out |
| PC, one root | `"pc"` | left out | left out | left out |
| SC-QD | `"sc"` | `true` | 3 | 1 |
| PC-QD | `"pc"` | `true` | 3 | 1 |

Counts, and the product:

| | SC | PC | SC-QD | PC-QD |
|---|---|---|---|---|
| CP columns; products of H̃ | 15; 357 | 15; 357 | 15; 328 | 15; 328 |
| H′ sigmas in the CP solve, at least, *derived* as products × roots | 357 | 357 | 984 | 984 |
| `nevpt2_response`'s Z-vector: products; sigmas in its CI solves; H′ sigmas | 22; 177; 34 | 22; 177; 34 | 20; 285; 90 | 20; 285; 90 |
| The three h_PQ's Z-vectors: products; sigmas; H′ sigmas | — | — | 64; 699; 222 | 65; 708; 225 |
| `product`, 12 directions in one chunk; a direction | 2.70 s; 0.22 s | 34.69 s; 2.89 s | 14.42 s; 1.20 s | 157.11 s; 13.09 s |
| `tangents` | 1.97 s | 2.00 s | 1.98 s | 2.00 s |
| `z terms` | 21.00 s | 21.17 s | 2.04 s | 2.07 s |

`product` holds no J/K pass and no derivative walk. At SC its rung walks are
504 (1.53 s). PC-QD's `ket product` closes 36 times, a root and a direction,
for 155.7 s of it.

### SC, one root

| Step | Device scratch | Pinned scratch | Heap kept | J/K passes | Walks | X builds | Walks and X builds | Explicit passes | Seconds | Share |
|---|---|---|---|---|---|---|---|---|---|---|
| `hessian_shell` | — | — | 4.09 MiB | — | — | — | — | — | 0.048 | 0.1 % |
| `orthogonalizer` | 1.31 MiB | 256 B | — | — | — | — | — | — | 0.051 | 0.2 % |
| `eri` | 4.68 MiB | 158.75 KiB | — | — | — | — | — | — | 0.060 | 0.2 % |
| `scf` | 2.61 MiB | 122.75 KiB | 121.69 KiB | 22 | — | — | — | — | 0.136 | 0.4 % |
| `casscf` | 6.62 MiB | 1.80 MiB | 800 B | 166 | — | — | — | — | 0.288 | 0.9 % |
| `nevpt2_response` | 34.63 MiB | 29.88 MiB | 13.06 MiB | 93 | — | — | — | — | 0.179 | 0.6 % |
| `nevpt2_hessian_skeleton` | 86.25 MiB | 16.90 MiB | 1.12 KiB | — | — | 16 | 1.78 s | 1 | 2.557 | 7.9 % |
| `df_hessian` | 43.12 MiB | 23.29 MiB | 1.73 MiB | 4 | 4 | 8 | 2.34 s | 1 | 2.733 | 8.4 % |
| `casscf_hessian_response` | 7.33 MiB | 1.97 MiB | 88.12 KiB | 79 | — | — | — | — | 0.722 | 2.2 % |
| `nevpt2_hessian_response` | 715.99 MiB | 53.73 MiB | 14.62 KiB | 13 | 64 | 108 | 21.25 s | 3 | 25.721 | 79.2 % |
| `hessian` | 591.75 KiB | 3.25 KiB | 20.34 KiB | — | — | — | — | — | 0.008 | 0.0 % |

Under 0.1 % each, 0.008 s together: `core_hamiltonian`, `metric`, `overlap`, `guess`.

| Scope, 3 % of the run and over | Closings | Seconds | Share |
|---|---|---|---|
| `df_hessian` › derivative | 1 | 1.25 | 3.9 % |
| `df_hessian` › derivative › jk derivative | 1 | 1.23 | 3.8 % |
| `df_hessian` › derivative › jk derivative › walk | 4 | 1.21 | 3.7 % |
| `df_hessian` › explicit | 1 | 1.46 | 4.5 % |
| `nevpt2_hessian_response` › tangents | 1 | 1.97 | 6.1 % |
| `nevpt2_hessian_response` › tangents › X | 16 | 1.75 | 5.4 % |
| `nevpt2_hessian_response` › product | 1 | 2.70 | 8.3 % |
| `nevpt2_hessian_response` › product › rung walk | 504 | 1.52 | 4.7 % |
| `nevpt2_hessian_response` › z terms | 1 | 21.00 | 64.7 % |
| `nevpt2_hessian_response` › z terms › X | 32 | 3.40 | 10.5 % |
| `nevpt2_hessian_response` › z terms › jk derivative | 8 | 4.69 | 14.5 % |
| `nevpt2_hessian_response` › z terms › jk derivative › walk | 32 | 4.65 | 14.3 % |
| `nevpt2_hessian_response` › z terms › jk derivative › walk › X | 20 | 2.29 | 7.0 % |
| `nevpt2_hessian_response` › z terms › rotated fock | 1 | 6.42 | 19.8 % |
| `nevpt2_hessian_response` › z terms › rotated fock › jk derivative | 4 | 2.35 | 7.2 % |
| `nevpt2_hessian_response` › z terms › rotated fock › jk derivative › walk | 16 | 2.33 | 7.2 % |
| `nevpt2_hessian_response` › z terms › rotated fock › jk derivative › walk › X | 10 | 1.14 | 3.5 % |
| `nevpt2_hessian_response` › z terms › rotated fock › rotated jk derivative | 4 | 2.33 | 7.2 % |
| `nevpt2_hessian_response` › z terms › rotated fock › rotated jk derivative › walk | 16 | 2.32 | 7.1 % |
| `nevpt2_hessian_response` › z terms › rotated fock › b derivative | 4 | 1.72 | 5.3 % |
| `nevpt2_hessian_response` › z terms › rotated fock › b derivative › X | 16 | 1.70 | 5.2 % |
| `nevpt2_hessian_response` › z terms › rotated explicit | 1 | 5.21 | 16.1 % |
| `nevpt2_hessian_response` › z terms › rotated explicit › cross terms | 2 | 1.15 | 3.5 % |
| `nevpt2_hessian_response` › z terms › rotated explicit › cross terms › batch | 2 | 1.15 | 3.5 % |
| `nevpt2_hessian_response` › z terms › rotated explicit › cross terms › batch › X | 8 | 1.13 | 3.5 % |
| `nevpt2_hessian_response` › z terms › rotated explicit › r gauge | 1 | 3.43 | 10.6 % |
| `nevpt2_hessian_response` › z terms › rotated explicit › r gauge › X | 32 | 3.42 | 10.5 % |
| `nevpt2_hessian_skeleton` › skeleton | 1 | 2.56 | 7.9 % |
| `nevpt2_hessian_skeleton` › skeleton › X | 16 | 1.78 | 5.5 % |

### PC, one root

| Step | Device scratch | Pinned scratch | Heap kept | J/K passes | Walks | X builds | Walks and X builds | Explicit passes | Seconds | Share |
|---|---|---|---|---|---|---|---|---|---|---|
| `hessian_shell` | — | — | 4.09 MiB | — | — | — | — | — | 0.036 | 0.1 % |
| `scf` | 2.61 MiB | 122.75 KiB | 121.69 KiB | 22 | — | — | — | — | 0.136 | 0.2 % |
| `casscf` | 6.62 MiB | 1.80 MiB | 800 B | 166 | — | — | — | — | 0.286 | 0.4 % |
| `nevpt2_response` | 34.63 MiB | 29.88 MiB | 13.06 MiB | 93 | — | — | — | — | 0.231 | 0.4 % |
| `nevpt2_hessian_skeleton` | 86.25 MiB | 16.90 MiB | 1.12 KiB | — | — | 16 | 1.77 s | 1 | 2.473 | 3.8 % |
| `df_hessian` | 43.12 MiB | 23.29 MiB | 1.73 MiB | 4 | 4 | 8 | 2.34 s | 1 | 2.732 | 4.2 % |
| `casscf_hessian_response` | 7.33 MiB | 1.97 MiB | 88.12 KiB | 79 | — | — | — | — | 0.711 | 1.1 % |
| `nevpt2_hessian_response` | 677.20 MiB | 52.87 MiB | 7.02 MiB | 13 | 64 | 108 | 21.44 s | 3 | 57.914 | 89.6 % |
| `hessian` | 591.75 KiB | 3.25 KiB | 20.34 KiB | — | — | — | — | — | 0.012 | 0.0 % |

Under 0.1 % each, 0.108 s together: `core_hamiltonian`, `metric`, `overlap`, `orthogonalizer`, `guess`, `eri`.

| Scope, 3 % of the run and over | Closings | Seconds | Share |
|---|---|---|---|
| `nevpt2_hessian_response` › tangents | 1 | 2.00 | 3.1 % |
| `nevpt2_hessian_response` › product | 1 | 34.69 | 53.7 % |
| `nevpt2_hessian_response` › z terms | 1 | 21.17 | 32.8 % |
| `nevpt2_hessian_response` › z terms › X | 32 | 3.44 | 5.3 % |
| `nevpt2_hessian_response` › z terms › jk derivative | 8 | 4.73 | 7.3 % |
| `nevpt2_hessian_response` › z terms › jk derivative › walk | 32 | 4.69 | 7.3 % |
| `nevpt2_hessian_response` › z terms › jk derivative › walk › X | 20 | 2.30 | 3.6 % |
| `nevpt2_hessian_response` › z terms › rotated fock | 1 | 6.48 | 10.0 % |
| `nevpt2_hessian_response` › z terms › rotated fock › jk derivative | 4 | 2.37 | 3.7 % |
| `nevpt2_hessian_response` › z terms › rotated fock › jk derivative › walk | 16 | 2.34 | 3.6 % |
| `nevpt2_hessian_response` › z terms › rotated fock › rotated jk derivative | 4 | 2.35 | 3.6 % |
| `nevpt2_hessian_response` › z terms › rotated fock › rotated jk derivative › walk | 16 | 2.34 | 3.6 % |
| `nevpt2_hessian_response` › z terms › rotated explicit | 1 | 5.23 | 8.1 % |
| `nevpt2_hessian_response` › z terms › rotated explicit › r gauge | 1 | 3.44 | 5.3 % |
| `nevpt2_hessian_response` › z terms › rotated explicit › r gauge › X | 32 | 3.42 | 5.3 % |
| `nevpt2_hessian_skeleton` › skeleton | 1 | 2.47 | 3.8 % |

### SC-QD, state 1 of three, before #7864

| Step | Device scratch | Pinned scratch | Heap kept | J/K passes | Walks | X builds | Walks and X builds | Explicit passes | Seconds | Share |
|---|---|---|---|---|---|---|---|---|---|---|
| `hessian_shell` | — | — | 4.09 MiB | — | — | — | — | — | 0.049 | 0.1 % |
| `orthogonalizer` | 1.31 MiB | 256 B | — | — | — | — | — | — | 0.048 | 0.1 % |
| `eri` | 4.68 MiB | 158.75 KiB | — | — | — | — | — | — | 0.056 | 0.1 % |
| `scf` | 2.61 MiB | 122.75 KiB | 121.69 KiB | 22 | — | — | — | — | 0.136 | 0.3 % |
| `casscf` | 6.63 MiB | 1.80 MiB | 992 B | 153 | — | — | — | — | 0.279 | 0.7 % |
| `nevpt2_response` | 34.78 MiB | 31.70 MiB | 13.06 MiB | 88 | — | — | — | — | 0.331 | 0.8 % |
| `nevpt2_eigenvector_response` | 69.16 MiB | 59.22 MiB | 1.80 KiB | 246 | — | — | — | — | 2.150 | 5.3 % |
| `nevpt2_hessian_skeleton` | 86.25 MiB | 16.90 MiB | 1.12 KiB | — | — | 16 | 1.77 s | 1 | 2.461 | 6.0 % |
| `df_hessian` | 61.81 MiB | 32.78 MiB | 1.62 MiB | 15 | 36 | 28 | 14.64 s | 3 | 16.059 | 39.3 % |
| `casscf_hessian_response` | 211.40 MiB | 25.01 MiB | 96.14 KiB | 73 | — | — | — | — | 0.767 | 1.9 % |
| `nevpt2_hessian_response` | 720.14 MiB | 55.07 MiB | 28.32 MiB | 96 | — | 32 | 3.45 s | — | 18.505 | 45.3 % |
| `hessian` | 591.75 KiB | 3.25 KiB | 20.34 KiB | — | — | — | — | — | 0.016 | 0.0 % |

Under 0.1 % each, 0.011 s together: `core_hamiltonian`, `overlap`, `metric`, `guess`.

| Scope, 3 % of the run and over | Closings | Seconds | Share |
|---|---|---|---|
| `df_hessian` › derivative | 1 | 2.47 | 6.0 % |
| `df_hessian` › derivative › jk derivative | 2 | 2.41 | 5.9 % |
| `df_hessian` › derivative › jk derivative › walk | 8 | 2.39 | 5.8 % |
| `df_hessian` › explicit | 1 | 8.43 | 20.6 % |
| `df_hessian` › explicit › z_c | 1 | 2.45 | 6.0 % |
| `df_hessian` › explicit › z_c › jk derivative | 2 | 2.39 | 5.9 % |
| `df_hessian` › explicit › z_c › jk derivative › walk | 8 | 2.37 | 5.8 % |
| `df_hessian` › explicit › z_o | 1 | 5.96 | 14.6 % |
| `df_hessian` › explicit › z_o › rotated fock | 1 | 2.98 | 7.3 % |
| `df_hessian` › explicit › z_o › rotated explicit | 1 | 2.94 | 7.2 % |
| `df_hessian` › zeta | 1 | 5.16 | 12.6 % |
| `df_hessian` › zeta › jk derivative | 3 | 3.58 | 8.8 % |
| `df_hessian` › zeta › jk derivative › walk | 12 | 3.55 | 8.7 % |
| `df_hessian` › zeta › jk derivative › walk › X | 12 | 1.71 | 4.2 % |
| `nevpt2_hessian_response` › tangents | 1 | 1.98 | 4.9 % |
| `nevpt2_hessian_response` › tangents › X | 16 | 1.75 | 4.3 % |
| `nevpt2_hessian_response` › product | 1 | 14.42 | 35.3 % |
| `nevpt2_hessian_response` › product › ket shifted | 36 | 4.77 | 11.7 % |
| `nevpt2_hessian_response` › product › ket shifted › rung walk | 1512 | 4.31 | 10.6 % |
| `nevpt2_hessian_response` › product › pair shifted | 72 | 6.43 | 15.8 % |
| `nevpt2_hessian_response` › z terms | 1 | 2.04 | 5.0 % |
| `nevpt2_hessian_response` › z terms › X | 16 | 1.70 | 4.2 % |
| `nevpt2_hessian_skeleton` › skeleton | 1 | 2.46 | 6.0 % |
| `nevpt2_hessian_skeleton` › skeleton › X | 16 | 1.77 | 4.3 % |
| `nevpt2_eigenvector_response` › h_PQ | 3 | 2.10 | 5.1 % |

### PC-QD, state 1 of three, before #7864

| Step | Device scratch | Pinned scratch | Heap kept | J/K passes | Walks | X builds | Walks and X builds | Explicit passes | Seconds | Share |
|---|---|---|---|---|---|---|---|---|---|---|
| `hessian_shell` | — | — | 4.09 MiB | — | — | — | — | — | 0.040 | 0.0 % |
| `casscf` | 6.63 MiB | 1.80 MiB | 992 B | 153 | — | — | — | — | 0.275 | 0.1 % |
| `nevpt2_response` | 34.78 MiB | 29.89 MiB | 13.06 MiB | 88 | — | — | — | — | 0.281 | 0.2 % |
| `nevpt2_eigenvector_response` | 69.16 MiB | 57.41 MiB | 1.80 KiB | 248 | — | — | — | — | 1.898 | 1.0 % |
| `nevpt2_hessian_skeleton` | 86.25 MiB | 16.90 MiB | 1.12 KiB | — | — | 16 | 1.76 s | 1 | 2.446 | 1.3 % |
| `df_hessian` | 61.81 MiB | 32.78 MiB | 1.62 MiB | 15 | 36 | 28 | 14.54 s | 3 | 15.957 | 8.7 % |
| `casscf_hessian_response` | 211.40 MiB | 25.01 MiB | 96.14 KiB | 73 | — | — | — | — | 0.793 | 0.4 % |
| `nevpt2_hessian_response` | 759.39 MiB | 54.22 MiB | 35.97 MiB | 96 | — | 32 | 3.48 s | — | 161.235 | 87.9 % |
| `hessian` | 591.75 KiB | 3.25 KiB | 20.34 KiB | — | — | — | — | — | 0.012 | 0.0 % |

Under 0.1 % each, 0.250 s together: `metric`, `core_hamiltonian`, `overlap`, `orthogonalizer`, `guess`, `eri`, `scf`.

| Scope, 3 % of the run and over | Closings | Seconds | Share |
|---|---|---|---|
| `df_hessian` › explicit | 1 | 8.36 | 4.6 % |
| `df_hessian` › explicit › z_o | 1 | 5.91 | 3.2 % |
| `nevpt2_hessian_response` › product | 1 | 157.11 | 85.6 % |
| `nevpt2_hessian_response` › product › ket product | 36 | 155.72 | 84.9 % |

## L-RSB, the plan alone, before #7864

C₂₄H₃₆N⁺ (61 atoms, 183 coordinates), cc-pVDZ / cc-pVDZ-JKFIT, 530 orbitals,
2578 aux functions, SA(2)-CASSCF(12,12), state 1 of 2. No card was visible
(`CUDA_VISIBLE_DEVICES=""`), so no device cap applies and no BLAS work
buffer is asked for. The configs of #4624 and #4635 are gone; this one is
rebuilt from the same geometry's energy run
(`.temp/nevpt2/rsb/sim/261213/02_energy/config.toml` in the primary
checkout, outside the repository; the geometry, `LRSB_S1_trans.xyz`, is beside
it, here as `lrsb.xyz`, from the supporting information of Gruber 2022). The
plan reads no converged state, so the config names no `input`.

```toml
sync_stages = true

[molecule]
xyz = "lrsb.xyz"
charge = 1

[basis]
name = "cc-pvdz"

[eri]
aux_basis = "cc-pvdz-jkfit"

[casscf]
ncas = 12
nelecas = 12
nroots = 2
conv_tol_grad = 1e-10

[nevpt2]
contraction = "pc"
quasi_degenerate = true
frozen_core = false

[hessian]
root = 1

[resources]
host_task_threads = 4
host_compute_threads = 4
```

SC-QD's has `contraction = "sc"`. At the default `[eri] mem_per_gpu` both are
refused:

```text
nevpt2_hessian_response: the PC-QD product's least, two directions and their partners, is 46166410032 B on gpu0 and 129289656 B pinned, past [eri] mem_per_gpu unset, its default 2147483648 B; raise [eri] mem_per_gpu
nevpt2_hessian_response: the SC-QD product's least, two directions and their partners, is 45872433456 B on gpu0 and 517158624 B pinned, past [eri] mem_per_gpu unset, its default 2147483648 B; raise [eri] mem_per_gpu
```

With `mem_per_gpu` at each product's least (4 directions a chunk), and at
50 GiB (53687091200, 7 directions):

| | PC-QD, least | PC-QD, 50 GiB | SC-QD, least | SC-QD, 50 GiB |
|---|---|---|---|---|
| `nevpt2_hessian_response`, device scratch | 2,351,212,349,984 B | 2,357,585,964,256 B | 2,333,481,815,456 B | 2,339,855,429,728 B |
| its pinned scratch | 33,780,398,480 B | 33,780,398,480 B | 34,168,267,472 B | 34,168,267,472 B |
| of the device's: the Ḃ stack (`x · q m²`) | 1,060,170,532,800 B | same | same | same |
| of it: every direction's products | 1,075,531,468,960 B | same | same | same |
| of it: the rest | 215,510,348,224 B, 200.7 GiB | 221,883,962,496 B, 206.6 GiB | 197,779,813,696 B, 184.2 GiB | 204,153,427,968 B, 190.1 GiB |
| `df_hessian`, device scratch | 41.53 GiB | 49.45 GiB | 41.53 GiB | 49.45 GiB |
| `casscf_hessian_response` | 42.91 GiB | 49.97 GiB | 42.64 GiB | 49.97 GiB |
| `nevpt2_hessian_skeleton` | 33.84 GiB | 33.84 GiB | 33.84 GiB | 33.84 GiB |
| `nevpt2_eigenvector_response` | 23.21 GiB | 23.21 GiB | 23.21 GiB | 23.21 GiB |
| `nevpt2_response` | 7.98 GiB | 7.98 GiB | 7.98 GiB | 7.98 GiB |
| Device outputs, B among them | 8.86 GiB | 8.86 GiB | 8.86 GiB | 8.86 GiB |
| Plan's total: device; pinned; heap | 2.15 TiB; 31.79 GiB; 43.92 GiB | 2.15 TiB; 31.85 GiB; 43.92 GiB | 2.13 TiB; 32.15 GiB; 24.03 GiB | 2.14 TiB; 32.21 GiB; 24.03 GiB |

"The rest" at the least, by tenant, those over 5 GiB (`log_level = "debug"`
prints the whole table):

| Tenant | PC-QD | SC-QD |
|---|---|---|
| `work`, the product its largest | 43.00 GiB | 42.72 GiB |
| `qd` | 30.77 GiB | 30.77 GiB |
| `op` | 19.71 GiB | 19.71 GiB |
| `connection` | 16.55 GiB | 16.55 GiB |
| `terms` | 16.33 GiB | 16.33 GiB |
| `pc_tenants.degenerate` | 16.24 GiB | — |
| W^x; the run's Ḃ | 16.19 GiB; 16.19 GiB | 16.19 GiB; 16.19 GiB |
| B_MO; Λ | 5.40 GiB; 5.40 GiB | 5.40 GiB; 5.40 GiB |

PR #5066's table had 2,351,332,755,808 B (PC-QD) and 2,333,602,221,280 B
(SC-QD) at the least: 120,405,824 B more, most of it in its larger `qd`.

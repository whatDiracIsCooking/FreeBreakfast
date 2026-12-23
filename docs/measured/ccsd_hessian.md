# The DF-CCSD Hessian: what was measured

The measurements of [`ccsd_hessian.md`](../ccsd_hessian.md)'s chain,
append-only and not spec ([`documentation.md`](../documentation.md), "What
a comment and a page hold"), each entry with its card, commit and date.

## What a run measured

Water (`examples/water.xyz`), formaldehyde and benzene
(`tests/data/benzene.xyz`) in cc-pVDZ over cc-pVDZ-JKFIT with the core
frozen, at `examples/ccsd_hessian.toml`'s tolerances (`[scf]` 1e-12 and
1e-10, `[ccsd]` 1e-11 and 1e-9, Λ 1e-9, the CPHF 1e-10, the first-order
amplitudes 1e-9), `[hessian] terms = true` and `sync_stages = true`,
every other key at its default. The release binary of main at #4916's dipole derivative
(9ef21a617); one run each, on
one A100-SXM4-40GB (`devices = [0]`, driver 580.196.11, CUDA 13.0)
beside an EPYC 7J13 at the default host threads, the card held for each
run under `devtools/lib.sh`'s `with_gpu_card`, on 2026-12-23.
Formaldehyde is C2v with C=O 1.205 Å, C–H 1.111 Å and HCH 116.1°, in the
yz plane. Times are each step's `run` and its scopes from `timing.json`;
a count is how often the scope closed. Bytes are the plan's, from
`--budget-only`. The timings are recorded and held to no bar. The config,
for benzene (water's and formaldehyde's name their xyz):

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
```

```bash
FB_RUST_BUILD_DIR=$PWD/build-cuda CARGO_TARGET_DIR=$PWD/target/cuda-release \
  cargo build --locked --release -p fb-steps --bin free-breakfast
B=$PWD/target/cuda-release/release/free-breakfast
source devtools/config.sh && source devtools/lib.sh
$B benzene.toml --budget-only            # the bytes
with_gpu_card cuda $B benzene.toml
```

| | Water | Formaldehyde | Benzene |
|---|---|---|---|
| Atoms; perturbations, the field's three among them | 3; 12 | 4; 15 | 12; 39 |
| Frozen / active occupied / virtual; nao / naux | 1 / 4 / 19; 24 / 116 | 2 / 6 / 30; 38 / 186 | 6 / 15 / 93; 114 / 558 |
| `ccsd_hessian_amplitudes`' batches: of atoms; the field's | 1 of 3; 1 | 1 of 4; 1 | 2 of 6; 1 |
| CPHF sweeps | 13 | 14 | 18 |
| **First-order sigmas**: ξ^x; the solves' (their Jacobi iterations) | 12; 156 (168) | 15; 272 (287) | 39; 706 (745) |
| **The store's passes**: fit; pass two | 12; 12 | 15; 15 | 39; 39 |
| First-order density families; ζ^y | 24; 9 | 30; 12 | 78; 36 |
| Execute mode; the steps' sum | 2.927 s; 2.932 s | 5.766 s; 5.775 s | 496.40 s; 496.50 s |
| The plan: device; pinned; heap | 148 MiB; 9.95 MiB; 17.6 MiB | 213 MiB; 44.3 MiB; 77.1 MiB | 2.39 GiB; 1.37 GiB; 2.87 GiB |
| The amplitudes' step: device scratch; pinned scratch; heap | 16.6 MiB; 8.6 MiB; 11.9 MiB | 74.8 MiB; 40.7 MiB; 55.3 MiB | 2.01 GiB; 1.31 GiB; 2.29 GiB |
| `max \|H\|`; asymmetry; sum over atoms (hartree/bohr²) | 0.721; 2.0e-15; 1.0e-10 | 1.043; 1.6e-14; 6.7e-11 | 0.786; 1.1e-13; 7.7e-11 |

| Step | Water | | Formaldehyde | | Benzene | |
|---|---|---|---|---|---|---|
| The SCF and the gradient's chain, to `gradient`'s end | 0.287 s | 9.8 % | 0.356 s | 6.2 % | 2.790 s | 0.6 % |
| `hessian_response` | 0.154 s | 5.3 % | 0.240 s | 4.2 % | 0.763 s | 0.2 % |
| `df_hessian` | 0.088 s | 3.0 % | 0.094 s | 1.6 % | 0.306 s | 0.1 % |
| `ccsd_hessian_amplitudes` | 2.368 s | **80.9 %** | 4.992 s | **86.6 %** | 491.86 s | **99.1 %** |
| `ccsd_hessian_response` | 0.029 s | 1.0 % | 0.083 s | 1.4 % | 0.677 s | 0.1 % |
| `hessian`, the dipole derivative among it | 0.001 s | 0.0 % | 0.001 s | 0.0 % | 0.003 s | 0.0 % |

`ccsd_hessian_amplitudes`' scopes; "on the host" is a scope that waits on
no device:

| Scope | Water | Formaldehyde | Benzene |
|---|---|---|---|
| `first-order blocks`, B^[x], a batch of atoms; `first-order rows`, r^x | 0.079 s; 0.023 s | 0.111 s; 0.076 s | 0.89 s; 0.82 s |
| `rotation`, U^x, h^x and B^x on the host | 0.026 s | 0.226 s | **53.25 s** |
| `first-order amplitudes`, ξ^x and the solve | 0.524 s | 1.017 s | **229.08 s** |
| of it the solves' right sigma; their ladder | 0.131 s; 0.256 s | 0.250 s; 0.513 s | **166.58 s**; 39.23 s |
| `first-order densities`; of it outside the device phases | 0.126 s; 0.041 s | 0.409 s; 0.273 s | 64.96 s; **57.13 s** |
| `store`, `fit` and `pass two` | 0.175 s | 0.336 s | 6.29 s |
| `row`; `stacks`, Y^(x) and K^x on the host | 0.020 s; 0.042 s | 0.071 s; 0.348 s | 1.55 s; **84.23 s** |
| `quadratic`, ζ^y and Q; of it ζ's singles, an aux row at a time | 1.339 s; 1.059 s | 2.380 s; 2.267 s | 50.67 s; 42.62 s |

What the rows say:

- **The chain is its amplitudes' step.** `ccsd_hessian_amplitudes` is
  81 % of water's execute mode, 87 % of formaldehyde's and 99 % of
  benzene's; the steps sum to execute mode within 0.2 %, the chain
  running one step at a time.
- **The counts confirm the cost row** of [`ccsd_hessian.md`](../ccsd_hessian.md),
  "The decisions", as this entry's PR corrected it: one solve a
  perturbation, `3 n_atom + 3` with the field's, about 19 Jacobi
  iterations each on benzene, so about `18 (3 n_atom + 3)` first-order
  sigmas beside `3 n_atom + 3` ξ^x; `3 n_atom + 3` passes of the
  gradient's store, a fit and a pass two each; two density-phase families
  a perturbation, the tangent in t and Γ3[β^x]; and `3 n_atom` ζ^y after
  the last batch. The row had said `3 n_atom` of each, one family and no
  ζ.
- **Candidates for a later performance milestone**, in benzene's order:
  1. *The first-order solves' right sigma*: 167 s of the solves' 229 s,
     0.24 s a sigma, EOM's right sigma ([`eom_ccsd.md`](eom_ccsd.md),
     "Measured"). Fewer iterations (a better start or preconditioner than
     Jacobi with DIIS) or a cheaper sigma each pay `3 n_atom + 3` times.
  2. *The host's per-perturbation products on one thread*: `stacks`
     (84 s), `rotation` (53 s), and β^x with the densities' host work
     (57 s), each of order `n_aux n_mo³`, together 39 % of benzene's run
     with no device wait; the process's user time, 506 s, is about its
     execute mode.
  3. *ζ's singles an aux row a batch*: 43 s in 20,088 tangents of 2.0 ms.
     ζ takes its least ([`ccsd_hessian.md`](../ccsd_hessian.md), "What it
     holds"), so its density phase is launch-bound, about 1 ms a row on
     water and formaldehyde alike.
- **Every first-order column restarts its DIIS once**: the step logs
  "the DIIS subspace is singular; restarting it" for each column, 12, 15
  and 39 times, as `ccsd` and `ccsd_lambda` each log it once; every
  column converged under its 1e-9 bar.
- **Naphthalene plans on the card** at these settings (`--budget-only`,
  the geometry [`ccsd_gradient.md`](ccsd_gradient.md)'s): 7.60 GiB on the
  device, `ccsd_hessian_amplitudes`' 6.50 GiB of scratch the most, and
  13.75 GiB of host heap and pinned, the step's 8.95 GiB of heap the
  most. Its run was not taken.

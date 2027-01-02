# `hessian_levers`: the analytic Hessians' prototypes and their harness

Milestone 139. Five methods have an analytic nuclear Hessian: DF-RHF,
DF-MP2, DF-CCSD, CASSCF and NEVPT2. The milestone prototypes levers on
their memory and their time here, over the crates' public API, and changes
no workspace crate. A private function a prototype needs is copied in, and
its page says from where and at which commit. All numbers are CUDA, on one
card, the RTX 3080 (10 GiB), but `mp2_response.md`'s, which are HIP, on the
RX 9060 XT (16 GiB), its "today" too. The two cards' seconds share no table.

| Page | Issue | Binary | What |
|---|---|---|---|
| **[`verdict.md`](verdict.md)** | #7863 | none | **Read this first**: each lever ported or not, L-RSB's bytes and time against finite differences, and the ports in order |
| This file, "The harness" | #7853 | `reference` | A converged reference of each method handed to a prototype, and a number of each run reproduced from it |
| [`baseline.md`](baseline.md) | #7906 | `fbf` alone | Today's bytes, counts and seconds of the five Hessians |
| [`phi_batched.md`](phi_batched.md) | #7854 | `phi_batched` | NEVPT2's z^c term Φ differentiated in batches of aux rows |
| [`directions.md`](directions.md) | #7855 | `directions` | The NEVPT2 Hessian's product a batch of directions at a time, with no stored derivative of B |
| [`directions_qd.md`](directions_qd.md) | #7908 | `directions_qd` | The same at a QD state average, and L-RSB's predicted time and bytes |
| [`directions_degenerate.md`](directions_degenerate.md) | #7909 | `directions_degenerate` | The degenerate inactive pairs' Hessian terms with no stored derivative of B |
| [`pc_walk.md`](pc_walk.md) | #7856 | `pc_walk` | PC-NEVPT2's second-order walk over several directions at once |
| [`stages.md`](stages.md) | #7857 | `stages/model.py`, no crate | One step's stages sharing device memory: a budget extension against splitting the step |
| [`casscf_response.md`](casscf_response.md) | #7858 | `casscf_response` | The CASSCF response solved over an explicit orbital Hessian |
| [`ccsd_solves.md`](ccsd_solves.md) | #7859 | `ccsd_solves` | DF-CCSD's first-order amplitude solves in fewer sigmas: a start, preconditioners, and the DIIS restart's cause |
| [`ccsd_columns.md`](ccsd_columns.md) | #7910 | `ccsd_columns` | DF-CCSD's right sigma over several columns at once, what t alone gives formed once, each column with its own stop |
| [`ccsd_fp32.md`](ccsd_fp32.md) | #7911 | `ccsd_fp32` | DF-CCSD's first-order solves by fp32 sigmas, with one fp64 sigma a column |
| [`ccsd_combined.md`](ccsd_combined.md) | #7912 | `ccsd_combined` | DF-CCSD's first-order solves under the three levers together, and what a port should take in order |
| [`ccsd_products.md`](ccsd_products.md) | #7860 | `ccsd_products` | DF-CCSD's per-coordinate host products by threaded dgemm and on the GPU |
| [`mp2_response.md`](mp2_response.md) | #7861 | `mp2_response` | DF-MP2's first-order response phase without rebuilding the zeroth-order amplitudes |
| [`cross_terms.md`](cross_terms.md) | #7862 | `cross_terms` | `df_hessian`'s cross terms with the half-transformed integrals held across walks |

## Adding a prototype

- Write `src/bin/<name>.rs`, or `src/bin/<name>/main.rs` with its modules
  beside it. Cargo finds it: `Cargo.toml` has no `[[bin]]`, and
  `src/lib.rs` names no prototype.
- Write `<name>.md`, and add your own row above alone.
- `Cargo.toml` declares every crate the prototypes read so far, and
  `Cargo.lock` holds them.

## The harness (`src/lib.rs`)

- **The reference** (`Spec`, `converge`, `Reference`). A `Spec` is an xyz
  file, a charge, the two bases and the text of the config's tables.
  `converge` runs it through `fb_steps::run` (`sync_stages = true`), copies
  the outputs to owned host arrays and drops the run, so the card is free
  for the prototype's own ledger. The handover holds:
  - the molecule and the two placed bases, the SCF's C, ε and energy;
  - `mp2`: the frozen count and the correlation energy;
  - `ccsd`: those, and T1 and T2;
  - `active`: the CASSCF's canonical C and ε, the split, the CI vectors,
    the energies and the weights, for a CASSCF or a NEVPT2 run;
  - `nevpt2`: each root's correlation energy, and the QD energies and
    eigenvectors;
  - `dir`, the run's directory: `Reference::array` reads any `.npy` its
    tables wrote, and `budget.txt` and `timing.json` are in it. A spec
    with `[hessian]` in its tables so hands over today's Hessian too.
- **The molecules.** `Spec::rhf`, `mp2`, `ccsd` and `casscf` are water in
  cc-pVDZ / cc-pVDZ-JKFIT at the settings of `examples/*_hessian.toml`.
  `Spec::nevpt2(roots)` is skew H₂CO (`examples/h2co_skew.xyz`), PC,
  CAS(4,3), at one root or as the QD state average. Every one converges
  the SCF's commutator to 1e-10 and screens no shell pair. `Spec::new`
  takes another xyz and method; every field is public.
- **The fitted tensor** (`Fit`, `EriStep`, `fitted`). `EriStep` is the step
  that builds an `EriManager`, for any bus that implements `EriBus`;
  `EriPlan` is its memory and its screen. `fitted` is B whole on the host,
  built in a ledger that is gone when it returns. `mo_block` transforms it
  by plain host loops, for a check on a small molecule.
- **The row** (`Row`, `table`, `provenance`): below.

The ledger hands out empty buffers past its cap with no error of their
own: pass each through `checked`. It also never gives bytes back, so make
one ledger a plan, and drop it before the next.

## The row each prototype fills

`provenance()` is the line over a table, the card and the commit. A table
is `table(&rows)`:

| Case | Variant | Device held, MiB | Device scratch, MiB | Host, MiB | Counts | Seconds | Error |
|---|---|---|---|---|---|---|---|

- **Case**: the molecule, the method and its size.
- **Variant**: `today`, or the lever's setting. Every case has a `today`
  row, from the same process where that is possible.
- **Device held** and **scratch**: what stays on the card through the
  measured part, and the peak of what it leases. **Host**: pinned and heap.
- **Counts**: by name, such as products, sigmas, J/K passes, walks, flops.
- **Seconds**: to the device's end of the work.
- **Error**: the largest difference from today's, relative to today's
  largest element.

Bytes and counts come first because they carry to another card.

## Building and running it

The crate sits outside the workspace, and no gate builds it. It has no
kernels of its own: `build.rs` carries the rpaths to the CMake build's
libraries. That build is `FB_RUST_BUILD_DIR`, or the repository's
`build-cuda` where that is unset. Where `build-hip` exists too,
`FB_RUST_BUILD_DIR` must be set. From the repository root:

```bash
cmake --preset cuda && cmake --build --preset cuda
export FB_RUST_BUILD_DIR=$PWD/build-cuda
(cd experimental/hessian_levers && cargo build --locked --release)
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/hessian_levers/target/release/reference [--scratch <dir>]'
```

The last command holds the card's lock for the whole process. `--scratch`
is where the runs write, by default a directory of the process's own under
the system's temporary one; a run's directory in it must not exist yet.
`cargo build --bin <name>` builds one prototype alone.

## What `reference` checks

Each number is made from the handed-over arrays alone: S, h and E_nn by
`fb-integrals-host`, B built afresh by `fitted`, and host loops for the
rest. The bars are set by analysis:

| Check | Runs | Bar | Why |
|---|---|---|---|
| CᵀSC = 1 | all; the CASSCF's C too | 1e-10 | round-off times the overlap's condition |
| Σ_i ε_i + ½ tr(D h) + E_nn is the SCF's energy | all | 1e-8 Ha | first order in the SCF's 1e-10 commutator |
| The pair sum over C, ε and B is the MP2 correlation energy | DF-MP2 | 1e-9 Ha | the same C: round-off |
| The energy of T1 and T2 over B is the CCSD's | DF-CCSD | 1e-8 Ha | at most one 1e-9 update apart |
| The CI rows are orthonormal | CASSCF, NEVPT2 | 1e-10 | round-off |
| ⟨c\|H\|c⟩ of each root is its energy | CASSCF, NEVPT2 | 1e-9 Ha | the same C and c: round-off |

One run on the RTX 3080 at eaf15cf8a (2027-01-02) passed all 25 checks.
The largest differences were 2.2e-14 (CᵀSC), 2.1e-11 Ha (the RHF energy,
first order as expected), 1.0e-15 Ha (the MP2 pair sum), 3.6e-16 Ha (the
CCSD energy), 8.9e-16 (the CI rows) and 7.1e-14 Ha (a root's energy). Each
of the six runs took under 0.3 s.

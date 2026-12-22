# `zvector_solves`: the Z-vector solve prototypes' harness

Milestone 90. Every Z-vector of a state-averaged CASSCF, and of the
PC-QD-NEVPT2 gradient and coupling over it, goes through
`fb_mcscf::zvector::BlockTenants::solve` (`mcscf/gpu/src/zvector.rs`, "The
block solve"). The milestone prototypes three levers here, over the public
API of `fb-mcscf`, `fb-recipes` and `fb-steps`, and changes no workspace
crate: one probe a geometry, the columns in one block, and a coupled PCG
over (x, δ). They are judged by counts, which carry to another card, and
by seconds beside them. The counts are products of H̃, CI sigmas, J/K
passes and host waits.

| File | Issue | What |
|---|---|---|
| [`baseline.md`](baseline.md) | #4797 | Today's three solves a point, and the harness |
| [`coupled.md`](coupled.md) | #4799 | The coupled orbital–CI PCG over (x, δ) beside the baseline |
| [`coupled_batched.md`](coupled_batched.md) | #4801 | The coupled PCG at k = 3 columns beside its three single-column calls |

## The harness (`src/lib.rs`)

- **The points.** Each is a state-averaged CASSCF converged through
  `fb_steps::run` (`sync_stages = true`). Its `casscf_orbitals.npy` and
  `casscf_ci.npy` are read back and the run is dropped. Then the harness
  runs a bus of two steps of its own. `eri` builds the manager's B.
  `point` forms the active-space integrals, H₀, the weighted RDMs and the
  Fock, H, H̃ and H's diagonal, as
  `mcscf/gpu/tests/device/zvectors_device.rs`'s probe builds them. H̃'s
  CI response is at `response_tolerance_for` the tightest column's
  tolerance. That is 1e-10 at every point here, the function's floor.
  - Skew water (`examples/water_cs.xyz`): cc-pVDZ / cc-pVDZ-JKFIT,
    CAS(4,4) frontier, three roots at equal weights, `conv_tol_grad` 1e-8.
  - Decapentaene (`tests/data/decapentaene.xyz`): its π CAS(10,10)
    `[31..=37, 42, 46, 47]`, two roots at equal weights, the default
    `conv_tol_grad`.
  - L-RSB SA(2)-CAS(12,12), carried one MD step, only with `--lrsb <dir>`.
    `<dir>` is the workstation's `.temp/nevpt2/rsb/sim/md_step` (gitignored,
    copied by hand). It holds `lrsb_md.xyz` and `lrsb_carried.toml`, whose
    `input` line names the converged run (`261213/02_energy/out`). The
    CASSCF starts from that run, `conv_tol_grad` 1e-7. Without the flag the
    case is skipped, and the binary says so.
- **Three right-hand sides a point** (`Column`), in the energy's rows
  (`docs/nevpt2_gradient.md`, "The Z-vector's right-hand sides"):
  1. root 1's orbital gradient g_1 (`fock::build` at root 1's RDMs), with
     seeded random CI rows a root, and the CI part scaled to ‖g_1‖. Each
     root's rows are symmetrized under the swap of α and β strings (at
     N_α = N_β, the space H̃'s CI response runs over, where
     `2 w_r Q H^x c_r` of singlet roots lies), then projected off every
     root. Unsymmetrized rows have a part the response cannot reach. The
     solve then refuses them: its unreduced residual on skew water was
     0.26;
  2. the CASSCF coupling's orbital right-hand side g^(01)
     (`nac::transition_gradient` at the pair's symmetrized transition
     RDMs), with no CI rows, at `nac::tolerance(1e-10, E_1 − E_0)`;
  3. a second seeded column of both kinds, each part scaled to ‖g_1‖, its
     CI rows as column 1's.

  The NEVPT2 Lagrangian builds its rows and solves them in one call, so
  its own rows cannot be reached from outside the workspace. H̃ is the same
  operator, and these columns are what the later issues are judged on.
- **The baseline** (`baseline`). One `BlockTenants::solve` call a column,
  at 1e-10 or the coupling's gap-scaled tolerance. Per call it records:
  - the products of H̃, split into the column's own (`Lambda::products`)
    and the probe column's, read off the probe's debug line
    (`fb_mcscf::zvector`, which the harness's logger captures);
  - `ResponseCounts`: solves, sweeps and sigmas, the solves' and H′'s;
  - J/K passes (`EriManager::passes`) and host waits
    (`fb_core_gpu::device::sync_meter`);
  - seconds, synced: the call ends on its reads.

  Each column's λ is kept in the process (`Solved`) for the later issues'
  comparison.
- **The check** (`unreduced`). One `RelaxedHessian::apply_coupled` at λ
  gives each column's unreduced residual. The residual is computed here,
  not read off the solve: `‖A λ + b‖` in the solve's coordinates, the
  orbital rows `y_o + b_o` and root r's CI rows `y_c,r + b_c,r / (2 w_r)`.
  At equal weights there are no rotation rows. The bar is the column's own
  tolerance, a solver tolerance (`docs/testing.md`, "Acceptance criteria").
  None of the milestone skill's checks (a) to (d) applies to a linear
  solve. The points are converged ones.

The Ledger hands out empty buffers past its cap with no error, so every
buffer's length is checked, and a short one is an `Allocation` error.

## Building and running it

The crate sits outside the workspace, and no gate builds it. It has no
kernels of its own. `build.rs` carries the rpaths to WarpWraps' C ABI and
to each kernel library of the CMake build. That build is
`FB_RUST_BUILD_DIR`, or the repository's `build-cuda` if that is unset, so
build it first: `cmake --preset cuda && cmake --build --preset cuda` from
the repository root. Then, here:

```bash
cargo build --locked --release
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/zvector_solves/target/release/baseline \
  [--lrsb /path/to/md_step] [--scratch <dir>]'
```

Run the second command from the repository root. It holds the card's lock
for the whole process, so every number in a table comes from one process
on one card. `--scratch` is where the CASSCF runs write their files. By
default it is a fresh directory under the system's temporary one, and each
point's directory in it must not exist yet. The binary prints
`baseline.md`'s tables and one `acceptance:` line a column, and it exits 1
if a column's residual is over its tolerance.

## One probe a point (`src/shared_probe.rs`, #4798)

`shared_probe::run` builds a point's H̃ as the harness does. Then, in one
plan on that same H̃, it runs the baseline's three calls and this
module's solve. That solve takes the probe column once
(`zvector::Tenants::probe`) and solves the three columns after it, one at
a time. Each column is the block solve's steps 3 to 5 at k = 1, rebuilt
from the public pieces:

- w by `RelaxedHessian::respond`, to half the tolerance;
- H_oc w by `apply_coupled` at x_o = 0;
- `fb_recipes::pcg` on H̃, preconditioned by `1 / diag(H)`, to half the
  tolerance;
- λ_c by `RelaxedHessian::delta`, plus w;
- the unreduced residual by one `apply_coupled` at λ.

It also keeps step 6: a column still above its tolerance is solved again
for its residual, at most three times. `probed` takes a slice of columns.
The probe's first product harvests the CI response's deflation vectors.
Nothing after it harvests again, so all three columns use the probe's
vectors.

**What the public API does not reach.** Two of the production solve's
controls are crate-private: H̃'s relaxed products
(`RelaxedHessian::relax`, the module's "Inexact products") and the inner
responses' bound (`RelaxedHessian::bound`). Here every product runs at
H̃'s fixed response tolerance, `response_tolerance_for` of the tightest
column. That is 1e-10, the floor, at both points. The baseline's products
relax, so the two solves' CI sweeps differ by more than the probe. Their
products of H̃ and J/K passes are what compare.

`src/bin/shared_probe.rs` prints [`shared_probe.md`](shared_probe.md)'s
tables and one `acceptance:` line a column (the harness's `unreduced` at
the column's λ against its tolerance). It also prints the probe's
products once a point. Run it from the repository root:

```bash
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/zvector_solves/target/release/shared_probe [--lrsb <dir>] [--scratch <dir>]'
```

## The coupled PCG (`src/coupled.rs`, `coupled`, #4799)

`coupled::solve` finds a block of columns' multipliers with one
`fb_recipes::pcg` over the unreduced system in (x, δ). Its product is
`apply_coupled`, a product of H and two sigmas a root with no inner CI
solve. It works in the energy's rows (root r's CI rows at `2 w_r`), with
every δ_r projected off every root before and after each product. The
preconditioner is block diagonal: `1 / diag(H)` over the pairs and
`1 / (2 w_r max(|diag(H₀) − E_r|, 1e-3))` over the CI rows. It stops on
the PCG's true residual at the tolerance times `min(1, min_r 2 w_r)`. The
probe is taken once a point, and weights that rotate a pair are refused.
The module carries its own copy of the harness's bus, which keeps its
pieces private. That copy adds the probe, the solve's tenants and a
logger that also takes `fb_recipes::pcg`'s Ritz values. The `coupled`
binary runs both solves in one plan a point, and is built and run as
`baseline` is. It prints `coupled.md`'s tables and one `acceptance:`
line a coupled column, and it exits 1 if a column's residual is over
its tolerance.

## The coupled PCG at k columns (`coupled_batched`, #4801)

`coupled::solve` takes up to `BLOCK` = 3 columns in one call: one
`apply_coupled` at k an iteration over the columns still above their
stops, each column its own recurrence (no shared Krylov space, no
deflation), and a converged column leaves the products.
`fb_recipes::pcg` stops every column at one tolerance, so each column's
−b goes in scaled by the tightest stop over its own, and its λ and true
residual come back scaled up. At k = 1 the scale is 1, and the `coupled`
binary's output is unchanged. `coupled::run_blocks` runs a pass of
coupled solves over the three columns for each block size it is given.
The `coupled_batched` binary passes `[1, 3]`: #4799's three
single-column calls, then one call of three, in one plan a point after
the baseline. It is built and run as `baseline` is, and prints
[`coupled_batched.md`](coupled_batched.md)'s tables and one
`acceptance:` line a column of the k = 3 call. It exits 1 if a column's
residual is over its tolerance.

## Three columns in one block (`src/batched.rs`, `batched`, #4800)

`batched::run` builds a point's H̃ as the harness does, with H lent a
block of k = 3 columns (`Hessian::block`) and the manager made to hold a
pass of 2k densities. Then, in one plan on that same H̃, it runs the
baseline's three calls, the probe once, #4798's three calls after it
(k = 1), the three columns in one block (k = 3), and the fold (k = 2).
`shared_probe::together` is the block: #4798's steps 3 to 5 over k
columns side by side, one `respond`, one `apply_coupled` and one lockstep
`pcg` on H̃'s block product. Each column keeps its own recurrence (no
shared Krylov space) and its own stop. `pcg` takes one tolerance, so
column j's right-hand side is scaled by `t / t_j`, t the block's
tightest tolerance and t_j its own, and its λ is scaled back. A
converged column leaves the block's products, and a column still above
its tolerance after a pass is refined, the columns still above it a
block again. At k = 1 it is #4798's column, and `shared_probe` runs
through it.

**The fold.** Columns 2 and 3 stand in for the coupling's two, which are
only ever summed at the gap. Their sum `g^(01) + (E_1 − E_0) b_3`, the
coupling's sum times the gap, is solved as one column beside column 1, to
the tighter of the two tolerances. Its λ is checked against the k = 3
block's `λ_2 + (E_1 − E_0) λ_3`, within `2 t / ρ`, ρ the probe's.

`src/bin/batched.rs` prints [`batched.md`](batched.md)'s tables, the J/K
passes a product at each k, and the `acceptance:` lines. It is built and
run as `shared_probe` is, and it exits 1 if a line fails.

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
| [`shared_probe.md`](shared_probe.md) | #4798 | One probe a point, the three columns after it |
| [`batched.md`](batched.md) | #4800 | The three columns in one block of H̃, and the fold |
| [`coupled.md`](coupled.md) | #4799 | The coupled orbital–CI PCG over (x, δ) beside the baseline |
| [`coupled_batched.md`](coupled_batched.md) | #4801 | The coupled PCG at k = 3 columns beside its three single-column calls |
| [`inner_block.md`](inner_block.md) | #4854 | The CI response's inner solves over a block of k columns, a stop a column, and a sigma at 1, 2 and 3 vectors |
| This file, "The verdict" | #4802 | Every variant in one process (`combined`), the step's ledger, and a verdict a lever |
| [`path.md`](path.md) | #4853 | Three points along a step at constant velocity, their two physical columns, and λ's transport between them by the MO overlap |
| [`casscf_start.md`](casscf_start.md) | #4859 | The CASSCF at point 2 from the carried start, extrapolated orbitals, and extrapolated orbitals and CI |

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

## Points along a step (`src/path.rs`, `path`, #4853)

`path::points` converges three points x_k = x₀ + k (x₁ − x₀), k = 0, 1,
2, a constant-velocity stand-in for three consecutive MD steps, each by
the harness's `converge`. k ≥ 1 is carried from k − 1's run
(`[casscf] start = "input"`, the `active` line dropped). Each `Along`
keeps its `Point` (C, the CI, the energies) and S at its geometry, the
overlap step's integral. `path::solve` builds a point's H̃ as the
harness's point step does, then solves two physical columns by the
baseline and checks each with `unreduced`: root 1's g_1 with no CI rows,
and the coupling's g^(01) at `nac::tolerance`. `path::transport(from, to,
λ, pair)` carries a λ to the next point. The orbital rows go through the
MO overlap `U = C_kᵀ S_{k+1} C_{k+1}`, `κ' = Uᵀ κ U` at the non-redundant
pairs. Root r's CI rows take the sign of `c_r^kᵀ c_r^{k+1}` and are then
projected off every root at k + 1. A column bilinear in two roots (the
coupling's, `pair = Some((0, 1))`) also takes the product of their signs.

The `path` binary runs skew water (x₁ its first hydrogen +0.02 bohr along
x), decapentaene (x₁ `experimental/step_redundancy/moved.xyz`) and, with
`--lrsb <dir>`, L-RSB. L-RSB's x₀ is
`<dir>/../261213/02_energy/out/LRSB_S1_trans.xyz` and its x₁
`<dir>/lrsb_md.xyz`. The binary is built and run as `baseline` is. It
prints [`path.md`](path.md)'s tables and the `acceptance:` lines, and
exits 1 if a gated line fails (L-RSB's are printed, not gated).

## The inner solves over a block (`src/inner_block.rs`, `inner_block`, #4854)

`inner_block::run` builds a point's H̃ as the harness does. It rebuilds
the CI response's inner solve, `P (H₀ − E_r) P δ = P b`, from the public
pieces, as `shared_probe` rebuilds the outer one:

- `Sigma::apply_shifted` with E_r in the sigma's constant, and the roots
  projected off the input and the output;
- the preconditioner `1 / max(|diag(H₀) − E_r|, 1e-3)` a root;
- `fb_recipes::pcg`'s grouped solve, one group a root.

Over k columns, every column's R vectors run in one lockstep `pcg`. Each
product is one sigma call over the active vectors, each vector with its
own shift. A vector stops at `τ_j ‖b_jr‖`, `τ_j = response_tolerance_for`
of its column's tolerance. `pcg` takes one tolerance, so the right-hand
side is scaled and its solution scaled back. A converged vector leaves the
products.

The right-hand sides are the three columns' first products of H̃: #4798's
first direction, one `apply`, and its response by `delta`. The product's
own `P b_r` is not public, so it is recovered as `P (H₀ − E_r) P z_r` by
one sigma, and each column is normalized to 1 over its roots. These
solves are undeflated (the response's W and AW are crate-private), and no
probe is taken.

In one plan a point, the step runs:

- the three columns one at a time (k = 1), then in one block (k = 3);
- each column's inner residual, by one more sigma;
- a sigma at 1, 2 and 3 vectors alone: one call and one wait, and a call
  a vector with a wait each.

The module installs its own logger (`inner_block::install_logger`), which
takes `pcg`'s Ritz values for the block bar. The binary is built and run
as `baseline` is. It prints [`inner_block.md`](inner_block.md)'s tables
and the `acceptance:` lines, and it exits 1 if a line fails.

## λ and ρ carried from the last point (`src/carried.rs`, `carried`, #4858)

`carried::run(along, k, before)` builds point k's H̃ as `path` does and
solves its two physical columns cold, by the baseline. From k = 1 it
also solves them from a carried λ: λ₀ is `path::transport` of point
k − 1's cold λ, one `apply_coupled` gives r₀ = b + A λ₀, the baseline
solves the correction's column r₀ at the column's own absolute
tolerance, and λ = λ₀ + δ. From k = 2 it adds the second-order start
2 T(λ_{k−1}) − T(T(λ_{k−2})). Then it runs the probe once, and #4798's
reassembled solve with point k − 1's ρ handed over and no probe of its
own, alone and on the carried λ's correction. Each final λ is checked by
`unreduced` on the physical column. `before` holds each earlier point's
`Carry`: its cold λ a column, and its probe's ρ.

The points are on a straight line (`path`'s constant-velocity
continuation), so the second-order row is kind to extrapolation. A real
MD step is not that straight, so the verdict weighs the first-order row.

The binary takes `path`'s cases and arguments, and is built and run as
`baseline` is. It prints [`carried.md`](carried.md)'s tables and the
`acceptance:` lines, and exits 1 if a gated line fails (L-RSB's are
printed, not gated).

## Extrapolated CASSCF starts (`src/casscf_start.rs`, `casscf_start`, #4859)

Over `path::points`' three points, the CASSCF at k = 2 is converged from
three starts, each through `fb_steps::run` with `[casscf] start =
"input"`. The **carried** start is `points`' own k = 2 run, from point 1's
files. The other two read files the binary writes:

- **extrapolated orbitals**: C = orth(2 C₁′ − C₀′), with point 1's CI;
- **extrapolated orbitals and CI**: the same C, and each root's
  2 c₁′ − s_r c₀′ orthonormalized over the roots by Löwdin. s_r is the sign
  of c₀′ᵀ c₁′.

`casscf_start::extrapolate` rotates each C_k into a frame F before the
difference is taken. F is point 1's orbitals carried into S₂ block by
block, as the step carries a file (`carry`). No C₂ is read, because a real
start would not have it. The MO overlap is U_k = C_kᵀ S₂ F. The core and
the virtuals are rotated by U_k's polar factor in their block, the
rotation nearest F, because a rotation within either block is redundant.
The active block takes a permutation and signs only: each of F's active
orbitals is matched to the C_k orbital with its largest |U_k|, so point 1's
order is kept. C_k's CI vectors follow that relabelling with each
determinant's phase (`relabel`). The difference is then carried into S₂
the same way, so the step's own carry of the file is the identity to
rounding.

The module installs its own logger (`casscf_start::install_logger`). It
keeps `fb_mcscf::solve`'s info lines, which give the first macro
iteration's |g| and Davidson iterations and the CI response's sigmas
(`counts`). The J/K passes come from `casscf.json`. The binary is built
and run as `baseline` is. It takes `path`'s `--lrsb <dir>` and the same
x₀ and x₁, prints [`casscf_start.md`](casscf_start.md)'s tables and the
`acceptance:` lines, and exits 1 if a gated line fails (L-RSB's are
printed, not gated).

## The verdict (`combined`, #4802)

`src/bin/combined.rs` runs every variant over a point's same three columns,
in one process. It converges the point once, then runs two plans on it,
each building its own H̃: `batched::run` (the baseline, the probe once,
#4798's three calls, #4800's block and fold) and then
`coupled::run_blocks(point, &[1, 3])` (the baseline again, the probe once,
#4799's three coupled calls and #4801's call of three). `coupled`'s logger
is installed, and it fills the harness's probe lines too, so both plans
read their probes under it. A row counts the probe once wherever the
variant takes it once. **Products** are a column for each column a product
holds: of H̃, or of `apply_coupled` for the coupled rows. **Operator calls**
are the block products, or the coupled PCG's sweeps plus a closing product
a call. The last column is the worst column's unreduced residual over its
tolerance. The binary also prints a fit of the rows' seconds to their
sigmas and J/K passes, and one `acceptance:` line a column a variant. It
exits 1 if a line fails.

One run, on one NVIDIA H100 80GB HBM3 (driver 580.196.11, CUDA 13.0,
preset `cuda`), the card's lock held for the whole process
(`with_gpu_card cuda`), each CASSCF converged with `sync_stages = true`.
HIP was not run, and no tier-4 gate covers `experimental/`. The command,
from the repository root:

```bash
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/zvector_solves/target/release/combined \
  --lrsb .temp/nevpt2/rsb/sim/md_step --scratch <dir>'
```

The run took 1.7 s on water, 18.6 s on decapentaene and 396.1 s on L-RSB.
Its 60 `acceptance:` lines (three points, seven variants, two or three
columns each) are all `ok`. Decapentaene's, the acceptance's, follow the
three tables.

### The run

#### skew water SA(3)-CAS(4,4)

131 pairs, 36 determinants a root; CASSCF 8 macro iterations, |g| 8.4e-10, 0.5 s; H̃'s build 7 J/K passes, 0.01 s (batched plan), 7 J/K passes, 0.00 s (coupled plan); the probe's ρ 5.874e-2

| Variant | Products | Operator calls | Sigmas | J/K passes | Host waits | Seconds | Worst residual / tolerance |
|---|---|---|---|---|---|---|---|
| baseline: three `BlockTenants::solve` calls | 73 | 73 | 2665 | 152 | 2614 | 0.26 | 0.30 |
| shared probe (#4798): probe once + three calls | 55 | 55 | 2270 | 116 | 2182 | 0.21 | 0.31 |
| batched (#4800): probe once + one block of three | 55 | 26 | 2275 | 54 | 1110 | 0.18 | 0.30 |
| fold (#4800): probe once + column 1 beside columns 2 + gap · 3 | 43 | 26 | 1797 | 54 | 1059 | 0.14 | 0.36 |
| baseline again, the coupled plan's | 73 | 73 | 2659 | 152 | 2618 | 0.25 | 0.30 |
| coupled (#4799): probe once + three coupled calls | 81 | 81 | 743 | 162 | 960 | 0.09 | 0.68 |
| coupled block (#4801): probe once + one coupled call of three | 82 | 35 | 749 | 164 | 732 | 0.08 | 0.67 |

Fit over the rows, seconds ≈ a · sigmas + b · J/K passes: a = 0.080 ms a sigma, b = 0.22 ms a J/K pass, a / b = 0.3674; largest misfit 18 %.

#### decapentaene SA(2)-CAS(10,10)

6829 pairs, 63504 determinants a root; CASSCF 6 macro iterations, |g| 5.5e-8, 1.5 s; H̃'s build 16 J/K passes, 0.05 s (batched plan), 16 J/K passes, 0.05 s (coupled plan); the probe's ρ 2.190e-1

| Variant | Products | Operator calls | Sigmas | J/K passes | Host waits | Seconds | Worst residual / tolerance |
|---|---|---|---|---|---|---|---|
| baseline: three `BlockTenants::solve` calls | 92 | 92 | 6790 | 190 | 9208 | 2.99 | 0.56 |
| shared probe (#4798): probe once + three calls | 70 | 70 | 6097 | 146 | 8093 | 2.54 | 0.56 |
| batched (#4800): probe once + one block of three | 70 | 35 | 6099 | 72 | 4031 | 2.36 | 0.56 |
| fold (#4800): probe once + column 1 beside columns 2 + gap · 3 | 53 | 36 | 4604 | 74 | 4107 | 1.83 | 0.49 |
| baseline again, the coupled plan's | 92 | 92 | 6789 | 190 | 9206 | 3.00 | 0.56 |
| coupled (#4799): probe once + three coupled calls | 174 | 174 | 1438 | 348 | 2863 | 2.16 | 0.81 |
| coupled block (#4801): probe once + one coupled call of three | 174 | 67 | 1438 | 348 | 2326 | 2.21 | 0.81 |

Fit over the rows, seconds ≈ a · sigmas + b · J/K passes: a = 0.309 ms a sigma, b = 4.95 ms a J/K pass, a / b = 0.0625; largest misfit 5 %.

#### L-RSB SA(2)-CAS(12,12), one MD step

43713 pairs, 853776 determinants a root; CASSCF 5 macro iterations, |g| 2.0e-8, 20.2 s; H̃'s build 34 J/K passes, 1.31 s (batched plan), 34 J/K passes, 1.32 s (coupled plan); the probe's ρ 1.930e-1

| Variant | Products | Operator calls | Sigmas | J/K passes | Host waits | Seconds | Worst residual / tolerance |
|---|---|---|---|---|---|---|---|
| baseline: three `BlockTenants::solve` calls | 191 | 191 | 14093 | 388 | 17457 | 66.88 | 0.63 |
| shared probe (#4798): probe once + three calls | 152 | 152 | 13380 | 312 | 16265 | 56.48 | 0.63 |
| batched (#4800): probe once + one block of three | 152 | 69 | 13382 | 142 | 7363 | 54.02 | 0.63 |
| fold (#4800): probe once + column 1 beside columns 2 + gap · 3 | 111 | 69 | 9724 | 142 | 7272 | 40.04 | 0.62 |
| baseline again, the coupled plan's | 191 | 191 | 14093 | 388 | 17457 | 66.69 | 0.63 |
| coupled (#4799): probe once + three coupled calls | 201 | 201 | 2174 | 402 | 3792 | 48.79 | 0.95 |
| coupled block (#4801): probe once + one coupled call of three | 201 | 86 | 2174 | 402 | 3215 | 50.15 | 0.95 |

Fit over the rows, seconds ≈ a · sigmas + b · J/K passes: a = 2.219 ms a sigma, b = 102.22 ms a J/K pass, a / b = 0.0217; largest misfit 18 %.

```text
acceptance: decapentaene SA(2)-CAS(10,10) / baseline: three `BlockTenants::solve` calls / g_1 + random CI rows: unreduced residual 4.045e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / baseline: three `BlockTenants::solve` calls / coupling g^(01): unreduced residual 2.733e-12 <= tolerance 1.688e-11: ok
acceptance: decapentaene SA(2)-CAS(10,10) / baseline: three `BlockTenants::solve` calls / random, both kinds: unreduced residual 5.569e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / shared probe (#4798): probe once + three calls / g_1 + random CI rows: unreduced residual 4.047e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / shared probe (#4798): probe once + three calls / coupling g^(01): unreduced residual 2.753e-12 <= tolerance 1.688e-11: ok
acceptance: decapentaene SA(2)-CAS(10,10) / shared probe (#4798): probe once + three calls / random, both kinds: unreduced residual 5.570e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / batched (#4800): probe once + one block of three / g_1 + random CI rows: unreduced residual 4.047e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / batched (#4800): probe once + one block of three / coupling g^(01): unreduced residual 2.753e-12 <= tolerance 1.688e-11: ok
acceptance: decapentaene SA(2)-CAS(10,10) / batched (#4800): probe once + one block of three / random, both kinds: unreduced residual 5.570e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / fold (#4800): probe once + column 1 beside columns 2 + gap · 3 / g_1 + random CI rows: unreduced residual 4.047e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / fold (#4800): probe once + column 1 beside columns 2 + gap · 3 / fold: g^(01) + (E_1 − E_0) · random: unreduced residual 8.281e-12 <= tolerance 1.688e-11: ok
acceptance: decapentaene SA(2)-CAS(10,10) / baseline again, the coupled plan's / g_1 + random CI rows: unreduced residual 4.045e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / baseline again, the coupled plan's / coupling g^(01): unreduced residual 2.733e-12 <= tolerance 1.688e-11: ok
acceptance: decapentaene SA(2)-CAS(10,10) / baseline again, the coupled plan's / random, both kinds: unreduced residual 5.569e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / coupled (#4799): probe once + three coupled calls / g_1 + random CI rows: unreduced residual 8.134e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / coupled (#4799): probe once + three coupled calls / coupling g^(01): unreduced residual 1.290e-11 <= tolerance 1.688e-11: ok
acceptance: decapentaene SA(2)-CAS(10,10) / coupled (#4799): probe once + three coupled calls / random, both kinds: unreduced residual 6.778e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / coupled block (#4801): probe once + one coupled call of three / g_1 + random CI rows: unreduced residual 8.134e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / coupled block (#4801): probe once + one coupled call of three / coupling g^(01): unreduced residual 1.290e-11 <= tolerance 1.688e-11: ok
acceptance: decapentaene SA(2)-CAS(10,10) / coupled block (#4801): probe once + one coupled call of three / random, both kinds: unreduced residual 6.778e-11 <= tolerance 1.000e-10: ok
```

The two baselines agree (191 products, 14093 sigmas and 388 J/K passes in
both plans on L-RSB, 66.9 against 66.7 s), so the two plans' rows compare.

### The step's ledger and the derivative pass's share

Quoted from their own runs on the same H100, not rerun here.

**The ledger** (`experimental/step_redundancy/redundancy.md`, #4809): the
L-RSB SA(2)-CAS(12,12) MD step, both QD states' gradients and their
coupling as the two runs a plan takes today, is 345.6 s of the steps'
runs. 102.6 s of it (29.7 %) repeats an identical input:

| | What would remove it | L-RSB s | Share | Decapentaene s | Share |
|---|---|---|---|---|---|
| (1) | every state and coupling from one run (the CASSCF 17.9 s of it) | 34.5 | 10.0 % | 1.73 | 11.6 % |
| (2) | one probe a point (#4798) and one block of right-hand sides (#4800) | 21.9 | 6.3 % | 1.16 | 7.7 % |
| (3) | the coupling's two solves as one, their right-hand sides summed | 17.7 | 5.1 % | 0.61 | 4.1 % |
| (4) | the kets' walk kept for D^PT2 | 0.8 | 0.2 % | 0.17 | 1.1 % |
| (5) | one derivative pass for several adjoints (an upper bound) | 27.7 | 8.0 % | 1.39 | 9.3 % |
| | **All five** | **102.6** | **29.7 %** | **5.05** | **33.7 %** |

**The derivative pass's share**
(`experimental/derivative_pass_share/README.md`, #4810): at gly5, one
pass's three-centre derivative kernels at one adjoint are 139.4 ms. The
three leading classes, (pp|f), (pd|d) and (pp|d), are 31.9 % of it. The
generation alone is 0.655 of today's kernel over those three. A k = 3
kernel costs 0.49 of three launches for (pp|f) and (pd|d), and 0.945 for
(pp|d), whose several-adjoint form exists only in the low-stack variant.
The estimated saving is about 91 ms a state-and-coupling step (k = 2) and
151 ms at k = 3. Only the kernels were timed, not the pass's Γ build or
fit.

### A verdict a lever

The seconds are the H100's. The counts carry to another card. A sigma's
cost against a J/K pass's is the run's fit, seconds ≈ a · sigmas + b · J/K
passes over a point's seven rows: **a / b = 0.022 on L-RSB** (2.2 ms a
sigma, 102 ms a J/K pass, largest misfit 18 %), 0.063 on decapentaene
(misfit 5 %) and 0.37 on water (misfit 18 %). The fit is rough. It only
orders the levers, and each one's seconds are measured in its row.

- **One probe a point (#4798): port.** The probe is the same solve on the
  same H̃ at every call. Taking it once removes two of the three probes:
  191 → 152 products, 388 → 312 J/K passes, 66.9 → 56.5 s on L-RSB (92 →
  70 products, 2.99 → 2.54 s on decapentaene). λ is unchanged to the
  solve's tolerance. In a carried step it is the ledger's group (2),
  21.9 s. The port is #4842, at `BlockTenants::solve`'s probe.
- **The block of three (#4800): no port on its own.** It shares H̃'s J/K
  pass over the columns, 312 → 142 J/K passes, and halves the host waits
  (16265 → 7363). But every column keeps its own inner CI solves, so its
  sigmas are the three calls' (13382 against 13380), and its seconds
  barely move: 56.5 → 54.0 s on L-RSB, 2.54 → 2.36 s on decapentaene. It
  needs H lent a block in production, whose plans' caps #4165 already
  weighed against a smaller saving. It would carry its J/K saving on a
  card where a J/K pass is dearer against a sigma, or once the CI
  response's inner solves are batched over the columns. Neither is
  measured here, so no issue.
- **The fold (#4800): port.** Columns 2 and 3 stand in for the
  coupling's two solves, which are only ever summed at the gap. Solving
  their sum as one column takes 152 → 111 products, 13382 → 9724 sigmas
  and 54.0 → 40.0 s on L-RSB. Its λ equals the block's `λ_2 + (E_1 − E_0)
  λ_3` to 1e-11 relative. Production already solves d^CAS + d^PT2 as one
  combination. What is left is that combination's fold with h_PQ's solve
  (Park 2020 Eqs. 51–52, `docs/nevpt2_gradient.md`, "not ported"), the
  ledger's group (3), 17.7 s. The port is #4843, in `nevpt2_response`'s
  order of right-hand sides and solves.
- **The coupled PCG (#4799): port.** It trades the inner CI solves for
  more products. On L-RSB its sigmas fall 13380 → 2174 and its J/K passes
  rise 312 → 402 against #4798's three calls, so it wins while a sigma
  costs more than 90 / 11206 = 0.008 of a J/K pass. On the H100 a sigma
  costs 0.022 of one, and the coupled calls take 48.8 s against 56.5 s
  (66.9 s for today's baseline). On decapentaene the bar is 0.043 against
  0.063, a narrower win, 2.54 → 2.16 s, because its Ritz low end (0.055)
  doubles its products (70 → 174). On a card with dearer J/K passes
  against sigmas the ratio can fall under the bar, so the port keeps
  `BlockTenants` and chooses between the two. The fold applies to it too:
  probe plus two coupled columns would be about 7 + 2 × 14 ≈ 35 s on
  L-RSB (**estimated** from the three calls' 48.8 s, not run). The port
  is #4844, a coupled solve beside `BlockTenants`.
- **The coupled block (#4801): no port on its own, it goes into #4844.**
  It cuts the operator calls 201 → 86 and the host waits 3792 → 3215 on
  L-RSB. Its seconds do not fall (48.8 → 50.2 s), because `apply_coupled`
  at k still makes two J/K passes a column. If that product shared its
  J/K pass over the k columns, as H̃'s block product does at 2.00 passes,
  the call of three would take about 172 J/K passes instead of 402. By
  the fit that is about 23 s on L-RSB (**estimated**). #4844's scope holds
  it.
- **Every state and coupling from one run: port.** No prototype here: a
  crate outside the workspace cannot change a plan. The ledger's group
  (1), 34.5 s on L-RSB (10.0 %), is the largest group of repeats. The
  port is #4845.
- **One derivative pass for several adjoints, the k-adjoint kernel:
  port.** The ledger's group (5) bounds it at 27.7 s on L-RSB (8.0 %). The
  kernels' own share on the H100 is small (#4810), and the Γ build's and
  fit's were not measured, so the port measures the L-RSB pass's split
  first. The port is #4846.
- **The kets' walk kept for D^PT2: no port.** It is 0.8 s, 0.2 % of the
  L-RSB step.

None of the prototypes could reach the NEVPT2 Lagrangian's own rows,
which `nevpt2_response` builds and solves in one call. Their columns are
the CASSCF energy's and coupling's on the same H̃. Each port issue names
that gap.

# `step_redundancy`: what one carried dynamics step repeats

Milestone 90, #4809. A carried dynamics step needs two QD states'
PC-QD-NEVPT2 gradients and the coupling between them, at a geometry one MD
step from the last. A run's plan takes one `[gradient] root` and one
`[nac] states` pair (`docs/nevpt2_gradient.md`, "Steps"). So today the step
is two runs of the binary over one input, and several stages run twice on
the same input. This directory counts how much of the step those repeats are.
It changes no workspace crate.

| File | What |
|---|---|
| `converged.toml` | The converged run the step is carried from: decapentaene's SA(2)-CASSCF over its π CAS(10,10) `[31..=37, 42, 46, 47]`, cc-pVDZ / cc-pVDZ-JKFIT, two roots at equal weights, at `tests/data/decapentaene.xyz` |
| `moved.xyz` | That geometry with its first carbon moved +0.02 bohr along x (`docs/measured/casscf.md`'s carried start, #3146) |
| `step_0.toml` | Run 0 of the step: `[casscf] start = "input"` from `runs/converged`, PC, `quasi_degenerate = true`, `sync_stages = true`, `[gradient] root = 0`, `[nac] states = [0, 1]` |
| `step_1.toml` | Run 1: the same with `[gradient] root = 1` and no `[nac]` |
| `ledger.py` | Runs the step (`run`) and writes the table (`table`). Standard library only |
| [`redundancy.md`](redundancy.md) | The table, the repeats by what would remove them, and the acceptance lines |

## Running it

Build the CMake project (`cmake --preset cuda && cmake --build --preset
cuda`) and the release binary (`cargo build --release --locked -p fb-steps
--bin free-breakfast`) at the repository root. Then, under the card's lock:

```bash
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  python3 experimental/step_redundancy/ledger.py run [--lrsb .temp/nevpt2/rsb/sim]'
python3 experimental/step_redundancy/ledger.py table
```

`run` runs `converged.toml` when `runs/converged` is missing, and then the
step's two runs back to back. It does not rerun a step that is already in
`runs/` (gitignored). `--lrsb <dir>` names L-RSB's inputs: the
workstation's `.temp/nevpt2/rsb/sim/`, with `md_step/` (`lrsb_md.xyz`,
`lrsb_carried.toml`) and `261213/02_energy/out/`. Copy them by hand, since
they are gitignored. With `--lrsb`, `run` writes L-RSB's two configs into
`runs/lrsb/` from `lrsb_carried.toml` and runs them. Without it, L-RSB is
skipped and the table says so. `table` exits 1 when one of decapentaene's
acceptance lines fails. `ledger.py tree <run dir>` prints a run's scope tree.

## How the ledger reads a run

Each row is one stage, taken from a run's `timing.json`. Its seconds are its
own time: the stage's total, less the rows nested inside it. A stage that is
a whole step with no scopes (the SCF's seven steps, `densities`,
`one_electron_gradient`) is that step's `run`. The time inside a scope that
no scope of its own covers is a `rest:` row. The acceptance check is that
the named rows sum to the steps' runs within 1 s, which means the `rest:`
rows together stay under 1 s.

- **A Z-vector's probe column has no scope.** The debug log gives each
  call's probe products and its own (`zvector.rs`'s probe line and its
  unreduced residual line), so the probe's seconds are the call's seconds
  times the probe's share of the call's columns of H̃. Every probe of the
  step after the first is a repeat for group (2): the same H̃ at the same
  point, the same ρ, 11 products each time.
- **`rdm3`, `trans_rdm3` and their adjoints are enqueued with no sync of
  their own**, so their rows are only the host's enqueue time. Their device
  time falls in the next row that syncs, the walks' rows. A row with that
  caveat is marked "(enqueue)". Giving them device time would need a sync
  scope in `fb-mcscf`, which this issue does not add.
- **Run 0's derivative pass is one `pass` scope holding two sub-passes**:
  the state's adjoint and the coupling's. Group (5)'s repeat is the
  upper bound, every sub-pass after the step's first counted whole: half
  of run 0's pass plus all of run 1's. The bound also counts run 1's
  host-side `one_electron_gradient`, which is a second sweep over the same
  derivative integrals at another density. How much a shared pass would
  really keep per adjoint is not measured here.
- **Group (3)** counts the smaller of the two coupling solves' own products
  (the probe aside) as the repeat. It assumes a summed right-hand side
  takes about as many products as the larger of the two, at the same stop.
  Here the two stops (the gap-scaled `fb_mcscf::nac::tolerance`) are within
  3 % of each other.
- **Group (1)** counts run 1's stages whose input is identical to run 0's:
  the SCF, B, the CASSCF, H̃'s point, the forward builders, the RDMs, E[W]'s
  walk forward and the derivative passes' prelude. The CASSCF starts from
  the same carried input in both runs and takes the same iterations (4
  macro, 13 Hessian products, 71 J/K calls). Run 1's own Lagrangian, its
  walk backwards and its pass belong to a different state, so they are not
  group (1). They are (2) and (5) where those groups apply.

## The verdict (decapentaene, one H100)

From [`redundancy.md`](redundancy.md): the step is 14.98 s of steps' runs
(9.51 s and 5.16 s wall). 5.05 s of it, 33.7 %, repeats an identical
input:

- (1) one run for every state and the coupling: 1.73 s, 11.6 %. The CASSCF
  is most of it (0.81 s).
- (2) one probe a point: 1.16 s, 7.7 %. Three of the step's four probes,
  11 products each, against 17 to 20 products for each solve itself.
- (3) the coupling's two solves as one: 0.61 s, 4.1 %.
- (4) the kets' walk kept for D^PT2: 0.17 s, 1.1 %.
- (5) one derivative pass for several adjoints: at most 1.39 s, 9.3 %.

The two runs' QD energies agree to 8.0e-13 hartree. The rows sum to each
run within 0.051 s and 0.028 s.

**L-RSB SA(2)-CAS(12,12)**, not gated. It is carried by its MD step
(`md_step/lrsb_md.xyz`, one 0.5 fs step from the converged
`261213/02_energy` run), not by one moved atom, at that config's
`conv_tol_grad` of 1e-7. The step is 345.6 s of steps' runs (222.1 s and
119.0 s wall), and 102.6 s of it, 29.7 %, is repeats: (1) 34.5 s, 10.0 %,
with the CASSCF at 17.9 s; (2) 21.9 s, 6.3 %, the probe at 20 products; (3)
17.7 s, 5.1 %; (4) 0.8 s, 0.2 %; (5) at most 27.7 s, 8.0 %. The QD energies
agree to 1.5e-12 hartree. The rows sum to each run within 0.85 s and
0.43 s, almost all of it `E[W] backwards`' own time outside its
nested scopes.

One H100 80GB HBM3 (sm_90, driver 580.196.11, CUDA), the card's lock held,
the release binary at cfa91686a. HIP was not run.

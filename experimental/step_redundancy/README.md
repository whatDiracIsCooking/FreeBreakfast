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
| `ledger.py` | Runs the step (`run`) and writes the tables (`table`, `walks`). Standard library only |
| [`redundancy.md`](redundancy.md) | The table, the repeats by what would remove them, and the acceptance lines |
| [`walks.md`](walks.md) | The class walks backwards inside (#4857): their scopes' rows fixed against a seed, and what #4457, #4661 and #4648 can reach |

`redundancy.md` and `walks.md` were last written by #4981, the
milestone 95 baseline, from one run of each system at 54bc92f43 with
`EriManager::transform`'s `trace` scope added.

## Running it

Build the CMake project (`cmake --preset cuda && cmake --build --preset
cuda`) and the release binary (`cargo build --release --locked -p fb-steps
--bin free-breakfast`) at the repository root. Then, under the card's lock:

```bash
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  python3 experimental/step_redundancy/ledger.py run [--lrsb .temp/nevpt2/rsb/sim]'
python3 experimental/step_redundancy/ledger.py table
python3 experimental/step_redundancy/ledger.py walks
```

`run` runs `converged.toml` when `runs/converged` is missing, and then the
step's two runs back to back. It does not rerun a step that is already in
`runs/` (gitignored). `--lrsb <dir>` names L-RSB's inputs: the
workstation's `.temp/nevpt2/rsb/sim/`, with `md_step/` (`lrsb_md.xyz`,
`lrsb_carried.toml`) and `261213/02_energy/out/`. Copy them by hand, since
they are gitignored. With `--lrsb`, `run` writes L-RSB's two configs into
`runs/lrsb/` from `lrsb_carried.toml` and runs them. Without it, L-RSB is
skipped and the table says so. `table` exits 1 when one of decapentaene's
acceptance lines fails, and `walks` when one of decapentaene's lines in
`walks.md` does. `ledger.py tree <run dir>` prints a run's scope tree.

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
- **`rdm3`, `trans_rdm3` and their adjoints are synced stages** (#4851):
  each ends as a stage (`Scope::end([gpu.stream()])`), so under
  `sync_stages = true` their rows are the device's time, not the host's
  enqueue, and none of it falls in the walks' rows after them.
- **Run 0's derivative pass is one `pass` scope holding two sub-passes**:
  the state's adjoint and the coupling's. Group (5)'s repeat is the
  upper bound, every sub-pass after the step's first counted whole: half
  of run 0's pass plus all of run 1's. The bound also counts run 1's
  host-side `one_electron_gradient`, which is a second sweep over the same
  derivative integrals at another density.
- **Group (5) opened** (#4981): a table under each system's groups splits
  the pass into its Γ build (the adjoint's RDMs, its J/K, the host Fock,
  the store's assembly, the Coulomb vectors, pass two's `rows` and
  `gamma`), its fit (`EriManager::transform`'s `transform`, which makes
  the partner T^w = Cᵀ B C that only the fit reads, and the `fit` scope)
  and its three-centre derivative kernels (pass two's `launches`). The
  `transform` scope is #4981's: before it the partner's transform was the
  pass's unscoped time, 4.0 s of L-RSB's run 0. The line under the table
  is what a shared pass could at most keep: the kernels' generation, the
  partner's transform and the partner's half of the fit's upload and
  trsm, each after the step's first sub-pass. `table` checks that the
  three rows sum to the pass within the same 1 s.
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

From [`redundancy.md`](redundancy.md): the step is 14.63 s of steps' runs
(9.46 s and 5.15 s wall). 5.05 s of it, 34.5 %, repeats an identical
input:

- (1) one run for every state and the coupling: 1.74 s, 11.9 %. The CASSCF
  is most of it (0.81 s).
- (2) one probe a point: 1.15 s, 7.9 %. Three of the step's four probes,
  11 products each, against 17 to 20 products for each solve itself.
- (3) the coupling's two solves as one: 0.61 s, 4.2 %.
- (4) the kets' walk kept for D^PT2: 0.17 s, 1.2 %.
- (5) one derivative pass for several adjoints: at most 1.38 s, 9.4 %.
  A shared pass could at most keep 0.40 s of the pass's 1.19 s after the
  step's first sub-pass (kernels 0.20 s, the partner's transform 0.13 s,
  its fit 0.07 s); 0.73 s if the whole host Fock shared.

The two runs' QD energies agree to 2.8e-13 hartree. The rows sum to each
run within 0.052 s and 0.028 s, and the derivative pass's three rows to
the pass within 0.021 s and 0.011 s.

**L-RSB SA(2)-CAS(12,12)**, not gated. It is carried by its MD step
(`md_step/lrsb_md.xyz`, one 0.5 fs step from the converged
`261213/02_energy` run), not by one moved atom, at that config's
`conv_tol_grad` of 1e-7. The step is 337.6 s of steps' runs (219.7 s and
117.8 s wall), and 100.4 s of it, 29.8 %, is repeats: (1) 33.6 s, 10.0 %,
with the CASSCF at 17.5 s; (2) 21.8 s, 6.4 %, the probe at 20 products; (3)
17.6 s, 5.2 %; (4) 0.8 s, 0.2 %; (5) at most 26.6 s, 7.9 %. The QD
energies agree to 4.0e-12 hartree. The rows sum to each run within 0.86 s
and 0.43 s, almost all of it `E[W] backwards`' own time outside its
nested scopes.

**L-RSB's derivative pass** (group (5) opened, #4981): run 0's 24.8 s
(two sub-passes) and run 1's 12.5 s are the Γ build 14.0 s and 7.1 s,
the fit 8.1 s and 4.1 s, and the three-centre derivative kernels only
2.5 s and 1.2 s; the rest is 0.18 s and 0.09 s. The host Fock, F + F_L on
the host, is the largest single row: 7.8 s and 3.9 s, about 3.9 s an
adjoint. Then the partner's transform (3.8 s and 1.9 s), the store's
assembly (3.0 s and 1.5 s) and pass two's rows of the store up (2.7 s
and 1.3 s). A shared pass could at most keep 7.8 s of the step's 24.8 s
after its first sub-pass: the kernels' generation 2.5 s, the partner's
transform 3.8 s and the partner's half of the fit's upload and trsm
1.5 s. The host Fock's F_A and F̄ (γ̄ and Γ̄'s) share their input as
well, but no scope splits them from F + F_L: with the whole host Fock the
bound is 15.6 s. The kernels a shared pass is named for are the smallest
of the three rows.

One H100 80GB HBM3 (CUDA), the card's lock held with no other process on
it, the release binary at 54bc92f43 (origin/main when #4981 started) with
`EriManager::transform`'s `trace` scope added. A run of the same binary
without the scope, also under the lock, gave the step 336.5 s and the
pass 24.9 s and 12.8 s, the pass's unscoped rest 4.0 s and 2.0 s. HIP was
not run.

## The class walks backwards, inside (#4857)

[`walks.md`](walks.md), written by `ledger.py walks` from the same two
runs, opens `redundancy.md`'s row "The class walks backwards" into its
scopes, each at its own time, and fixes each against a seed: one seed is
run 1's seconds, the second seed's increment run 0's less run 1's, and a
three-seed walk (#4845's one run) is projected at that increment again.

- **The seven classes' reverse leads, and no open lever touches it.** On
  L-RSB it is 15.5 s at one seed, +11.0 s for the second, 37.4 s projected
  at three, of the walks' 32.1 s, +18.0 s and 68.1 s. It is `ket
  backwards`' own time: no scope splits it by class (named in `walks.md`
  as missing).
- **Then the drain's scatter and the fetch's gather**, host loops: 8.3 s
  and 6.9 s at three seeds in the kets' walks.
- The levers' upper bounds at three seeds, projected, which overlap and
  do not add: #4457 (every gather) 12.4 s, #4661 (every drain and every
  fetch less its gather, on a side stream) 18.0 s, #4648 (`tile_mib = 512`,
  calls in proportion to 1 / a slot's columns) 15.2 s. Decapentaene's
  B_cv fits one slot at 256 MiB, so #4648 reaches nothing there.
- The second seed costs a little over half the first (+18.0 s on 32.1 s),
  since the k seeds split each slot k ways: run 0 made 1721 fetches and
  1332 drains to run 1's 639 and 398.

Decapentaene's acceptance: the rows sum to the walks' scope within
0.000 s in both runs, and the QD energies equal `redundancy.md`'s within
0 hartree. Same card and binary as above. HIP was not run.

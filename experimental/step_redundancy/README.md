# `step_redundancy`: one carried dynamics step, measured

A carried step needs two QD states' PC-QD-NEVPT2 gradients and the
coupling between them, at a geometry one MD step from the last. A plan takes
`[gradient] roots = [0, 1]` beside `[nac] states = [0, 1]`
(`docs/nevpt2_gradient.md`, "Steps"), so the step is one run of the binary.
This directory runs it and reads where its time goes. It changes no
workspace crate.

**The measured state.** L-RSB's SA(2)-CAS(12,12) step is **51.0 s** of steps'
runs, 50.8 s of wall time, on one GH200 480GB under an 80 GB card's cap
([`redundancy.md`](redundancy.md), #7006), against the 120 s target. The
porting round "The x86 round" below asked for has landed: #5977, #5979,
#5980, #5981, #6009, #6076, #6147 and #5106 are in the crates. The same
step on an x86 H100 has not been measured since (#6154, open): its last
number is #6010's 187.7 s, before the round. By stage, the GH200's step is

- the class walks backwards, 10.2 s (20.0 %),
- the CASSCF, 8.7 s (17.0 %),
- the Z-vectors, 8.5 s (16.6 %),
- the derivative pass, 4.8 s (9.4 %),
- the right-hand sides, 4.2 s (8.3 %),
- and every other stage under 4 s.

Its gradients are `cold`'s within 4.6e-8 hartree/bohr and its coupling
within 8.4e-8 relative, against 1e-6.

**On the workstation** (one RTX 3080, one gfx1200) the step runs on the
stand-ins of [`workstation.md`](workstation.md) (#7110), milestone 146's
harness, `ledger.py`'s `--system`. Full L-RSB is only planned there.
That milestone's levers, a verdict each, are in "The workstation round"
below (#7125), and milestone 153's in "The second workstation round"
(#7709). What their ports show in a whole step is "The ports, measured"
(#7762).

| File | What |
|---|---|
| `converged.toml` | The converged run decapentaene's step is carried from: its SA(2)-CASSCF over its π CAS(10,10) `[31..=37, 42, 46, 47]`, cc-pVDZ / cc-pVDZ-JKFIT, two roots at equal weights, at `tests/data/decapentaene.xyz` |
| `moved.xyz` | That geometry with its first carbon moved +0.02 bohr along x (`docs/measured/casscf.md`'s carried start, #3146) |
| `step.toml` | Decapentaene's carried step at moved.xyz, every setting `../step_tolerances/carried_step.toml` gives L-RSB's |
| `../step_tolerances/carried_step.toml` | L-RSB's carried step, the config this directory measures |
| `step_0.toml` | #4981's run 0 of the two-run step, which `../step_tolerances/tolerances.py` sweeps |
| `baseline_4981.json` | #4981's rows (`redundancy.md` and `walks.md` at 38de7013b, run 0 and run 1), which the tables print beside today's |
| `baseline_5410.json` | #5410's x86 `cold` at 5097e8f39 (one H100 PCIe 80GB): its `timing.json`, QD energies, gradients, coupling and Z-vector calls, which the x86 column read until #6010; its projection of the step is the measured step's reference |
| `baseline_6010.json` | #6010's x86 `cold` and `step` at one commit + `scopes_5410.patch` (one H100 PCIe 80GB, the box idle): each run's `timing.json`, QD energies, gradients, coupling and Z-vector calls, and the host, which each system's x86 column reads |
| `baseline_5936.json` | #5936's GH200 `cold` at 5097e8f39 + `scopes_5410.patch` (one GH200 480GB): each system's QD energies, gradients and coupling, which the x86 column's acceptance holds the x86's against |
| `scopes_5410.patch` | Trace scopes alone over E[W] backwards' host work before its walk, applied to 5097e8f39 for L-RSB's x86 `cold` and to #6010's commit for its path (`git apply` in a checkout of that commit); each baseline names it and its sha256 |
| `scopes_6014.patch` | Trace scopes alone over each piece of H̃'s product, the block solve and the CASSCF's Newton step, applied on top of `scopes_5410.patch` to 91ae47a86 for #6014's `cold` and `step` (`solves.md`) |
| `scope_cost.patch` | A by-hand test in `fb-core-gpu` timing one `trace` scope's open and close in a step of 256 rows, the cost `solves.md`'s 2 % line takes |
| `threads.py` | A by-thread CPU sampler over `/proc` that needs no privilege (`record`), and its windows from a run's debug log (`windows`), for a box where `perf` cannot sample. Standard library only |
| `ledger.py` | Runs the path (`run`) and writes the tables (`table`, `walks`, `write`, `rhs`, `solves`). Standard library only |
| `workstation.py` | `ledger.py`'s `--system` and `plans`: the workstation's stand-ins, their configs, their runs under the card's lock, and their pages. What a later experiment imports. Standard library only |
| `ports.py` | Milestone 154's ports before and after in whole steps (#7761, #7762), into `workstation.md` and `workstation.json`. Its `table` needs PySCF |
| `psb3_converged.toml`, `psb3_step.toml` | PSB3's converged run and carried step; the L-RSB stand-ins' configs come from `--lrsb`'s `261213/probe/` |
| [`workstation.md`](workstation.md) | One step a stand-in on the 3080: seconds, device peak, counts, stages, acceptance; and full L-RSB's plan on both cards |
| [`workstation_walks.md`](workstation_walks.md), [`workstation_rhs.md`](workstation_rhs.md), [`workstation_solves.md`](workstation_solves.md) | The stand-ins' class walks, right-hand sides and solves inside, a section a system and a column a card |
| [`hip.md`](hip.md) | The step on the gfx1200 against the 3080 (#7115): the gradients and couplings, the claims, the rows, the cross-backend check |
| `workstation.json` | The rows those four pages are written from, a system and a card each, so a card's column outlives its `runs/` |
| [`redundancy.md`](redundancy.md) | The step's stages beside #4981's, what each port took off, and the acceptance lines |
| [`walks.md`](walks.md) | The class walks backwards inside, the seven classes' rows (#4951) |
| [`write.md`](write.md) | The response's write by file, and what the next start reads (#5411) |
| [`rhs.md`](rhs.md) | The right-hand sides inside, a row a scope (#5412) |
| [`solves.md`](solves.md) | The Z-vectors' and the CASSCF step's time inside, the host time no scope named split by cause (#6014) |

## The path

The carried step is the third point of a path: its CASSCF starts from the
orbitals extrapolated over the two points before it (#4967, `[casscf]
earlier_input`), and its Z-vectors from the last point's ρ and from columns
extrapolated over the same two (#4983, #6076, `[nevpt2_response] start =
"input"`). `ledger.py run` writes each run's config from the step's
(`step.toml`, `carried_step.toml`) into `runs/` (decapentaene) or
`runs/lrsb/`, or with `--system` into `runs/<system>/`, and runs them in
this order:

| Run | Geometry | Starts from | What it is |
|---|---|---|---|
| `earlier` | x₋₁ = 2 x₀ − x₁ (`earlier.xyz`, written) | the converged run | The whole step at the carried settings, its response cold and written (`[nevpt2_response] write = true`) |
| `previous` | x₀, the converged run's | `earlier`, its response too | The whole step carried from `earlier`, its response written |
| `step` | x₁ | `previous`, and `earlier_input` `earlier` | The carried step: its CASSCF and its Z-vectors each started extrapolated over the two points, its response written for the next |
| `coupled` | x₁ | as `step` | The step with `[casscf] response_solve = "coupled"` (#4985), which refuses `start = "input"`, so its response is cold. With `--system`, only where `--only` names it |
| `cold` | x₁ | the converged run | #4981's settings in one run: `response_tolerance` 1e-10, the gate on, the block solve, a cold response. The reference the step's gradients and coupling are held to |

x₋₁ puts the path on a constant velocity through x₀ and x₁: for L-RSB x₁
is the MD step (`md_step/lrsb_md.xyz`, one 0.5 fs step from
`261213/LRSB_S1_trans.xyz`), for decapentaene `moved.xyz`, for PSB3
`close1.xyz` from `close0.xyz`. Every run is at `log_level = "debug"` (the
Z-vectors' products are logged there) and `sync_stages = true`, with
`host_compute_threads = 8`, #4981's, or the shared workstation's 6 with
`--system`.

## Running it

Build the CMake project (`cmake --preset cuda && cmake --build --preset
cuda`) and the release binary (`cargo build --release --locked -p fb-steps
--bin fbf`) at the repository root. Then, under the card's lock:

```bash
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  python3 experimental/step_redundancy/ledger.py run [--lrsb .temp/nevpt2/rsb/sim]'
python3 experimental/step_redundancy/ledger.py table
python3 experimental/step_redundancy/ledger.py walks
python3 experimental/step_redundancy/ledger.py write
python3 experimental/step_redundancy/ledger.py rhs
```

`run` runs `converged.toml` when `runs/converged` is missing, then
decapentaene's path. A run already in `runs/` (gitignored) is not run
again. `--lrsb <dir>` names L-RSB's inputs, the workstation's
`.temp/nevpt2/rsb/sim/`, with `md_step/lrsb_md.xyz` and
`261213/02_energy/out/` at `261213/LRSB_S1_trans.xyz`. Copy them by hand,
since they are gitignored. Without it L-RSB is skipped and the tables say
so. `table` exits 1 when one of either system's acceptance lines fails, or
when decapentaene was neither run nor on the page, and `walks` and `rhs`
the same for `walks.md`'s and `rhs.md`'s; the x86 column's lines count
among `table`'s and `walks`'.
`table --x86 <runs dir> --commit <sha>` first writes `baseline_6010.json`
from that directory's `cold` and `step` runs (`cold/`, `step/`,
`lrsb/cold/`, `lrsb/step/`) and this box's host (#6010: `run --only
earlier,previous,step,cold --lrsb …` with `--binary` built at `<sha>` +
`scopes_5410.patch`). A system whose runs `runs/` does not hold keeps its
section as the page has it, so the x86 column is written beside the
GH200's on a box without #4986's runs. `walks` reads `runs/` the same way,
and `rhs` reads only `runs/`, so #6010's order is `rhs` with the runs in
`runs/`, then the runs moved out of it, then `table --x86 <there>` and
`walks`.
`table --gh200 <runs dir>` first writes `baseline_5936.json` the same way
from a GH200's `cold` runs (#5936), whose arrays the x86 column's
gradients and coupling are checked against.
`ledger.py tree <run dir>` prints a run's scope tree, a stand-in's too. `run --only
earlier,previous,step` makes those of the path's runs alone, which is
what `write` reads.

### On the workstation

Build the release binary into the gates' own target directory, then name a
system. Each run takes the card's lock itself, one run a hold, so these
commands are never wrapped in `with_gpu_card`. Between two holds the harness
waits longer than the lock's poll, so another session's waiter gets the card:

```bash
cmake --preset cuda && cmake --build --preset cuda
FB_RUST_BUILD_DIR=$PWD/build-cuda cargo build --release --locked \
  --target-dir target/cuda -p fb-steps --bin fbf
cd experimental/step_redundancy
python3 ledger.py run --system lrsb-cas10 --lrsb ../../.temp/nevpt2/rsb/sim
python3 ledger.py table --system lrsb-cas10    # and walks, rhs, solves
python3 ledger.py plans --lrsb ../../.temp/nevpt2/rsb/sim
```

The systems are `decapentaene`, `lrsb-cas10`, `lrsb-cas8` and `psb3`; only
the two L-RSB ones need `--lrsb`. `--card hip` runs `target/hip`'s binary
into `runs/<system>/hip/` and adds a gfx1200 column to the same pages.
`--cap` is `[resources] device_cap_mib` (the L-RSB systems' default is 8000 on the
3080; every other run takes the card's own). `--commit` records the binary's
commit where the checkout has moved on.
`plans` needs both cards' binaries, or one's with `--card`; its table is
written from every plan in `runs/plans/`. `table` exits 1 on a failed acceptance
line. Each run leaves `<run>.meta.json` beside its log: the commit, the
card, the load average and the device's sampled peak.

A later experiment imports `workstation`: `configs(system, lrsb, into)`
gives the path's configs as dictionaries to edit, `run_config` runs one
under the lock, and `Run(into, name)` reads one back (`counts()`,
`timing`), with `stage_rows` and `checks` over it.

## How the ledger reads a run

Each row is one stage, taken from a run's `timing.json`. Its seconds are its
own time: the stage's total, less the rows nested inside it. A stage that is
a whole step with no scopes (the SCF's seven steps, `densities`,
`one_electron_gradient`) is that step's `run`. The time inside a scope that
no scope of its own covers is a `rest:` row. The acceptance check is that
the named rows sum to the steps' runs within 1 s, which means the `rest:`
rows together stay under 1 s.

- **A Z-vector's probe column has no scope.** Since #4842 H̃ is probed
  once a run, inside its first Z-vector, and since #4983 a carried ρ runs
  no probe at all. `zvector_calls` reads the debug log: the probe line's
  products (`zvector.rs`, "H̃'s probe column: ρ … after N products"), and
  each Z-vector call's own, a block solve's run of "CP-CASSCF's columns"
  lines from columns 0 at pass 0 (its products the last line's), a
  coupled solve's "the coupled solve: column" lines from column 0. The
  calls fill the Z-vector rows in their order, a row of n scope calls the
  next n, and `table` exits when the log's calls and the scopes' counts
  disagree. The probe's seconds are its row's at the probe's share of the
  row's products.
- **`rdm3`, `trans_rdm3` and their adjoints are synced stages** (#4851):
  each ends as a stage (`Scope::end([gpu.stream()])`), so under
  `sync_stages = true` their rows are the device's time, not the host's
  enqueue, and none of it falls in the walks' rows after them.
- **One derivative pass for every adjoint** (#4846, #4984): the step's
  `df_gradient › pass` takes each state's adjoint and h_PQ's in one
  `with_adjoints` pass. Its table splits it into its Γ build (the
  adjoints' RDMs, their J/K, the host Fock, the store's assembly, the
  Coulomb vectors, pass two's `rows` and `gamma`), its fit
  (`EriManager::transform`'s `transform` and the `fit` scope) and its
  three-centre derivative kernels (pass two's `launches`), and `table`
  checks that the three rows sum to the pass within the same 1 s.
- **#4981's rows** are `baseline_4981.json`: its two runs' seconds, run 0
  and run 1 summed in the stage table. A row that is gone (the d^CAS +
  d^PT2 combination's own Z-vector, folded into h_PQ's by #4843) keeps
  its #4981 seconds against an empty column. #4981's run was another card
  (one H100 80GB HBM3, an x86 host) at 54bc92f43.
- **What each port took off** groups the rows into #4860's stages
  (`experimental/zvector_solves/README.md`, "The projected step") and
  prints, for L-RSB, #4860's projection beside the measurement: its
  ledger (#4809's run, 345.58 s), its step after milestone 91 (194.56 s,
  projected), and the step against it.
- **The gradients and coupling** are `gradient.npy` (every state's,
  `k × n_atom × 3`) and `nac.npy`, held to `cold`'s at #4969's bars. The
  coupling's overall sign is each run's own roots' gauge, so it is
  aligned first.

The sections from here on are each round's record, at its own commit and on
its own card. The measured state is at the top of this page.

## The verdict (#4986, one GH200)

From [`redundancy.md`](redundancy.md), one run of each of the five runs a
system, on the run's one card. **The carried L-RSB SA(2)-CAS(12,12) step,
both QD states' gradients and their coupling, is 98.4 s of steps' runs and
107.6 s of wall time (`execute`), against the 120 s target: 12.4 s
under.** Of its `execute`, 9.4 s is the response's write for the next step
(`[nevpt2_response] write = true`, Λ among it), outside every stage's run.
#4981's step was 337.6 s over two runs, and #4860's projection with every
port on was 194.6 s (p).

The card is not #4981's. This run's is one GH200 480GB (an H100 96GB HBM3
behind a Grace CPU, 64 cores visible, over NVLink-C2C); #4981's and #4860's numbers
are one H100 80GB HBM3 behind an x86 host. The host loops (the walks'
scatter, the host Fock) and every pinned copy run on the other side of
another link, so a saving against #4981's column holds the card's change
with the ports'. `cold`, #4981's settings in one run on this card, is the
like-for-like reference: 127.3 s. The step's own settings take 28.9 s off
it:

- **The CASSCF from the extrapolated start** (#4967): 4 macro iterations,
  147 J/K calls, 9.7 s, against `cold`'s 5, 195 and 12.7 s. This is the
  ratio #4860 projected (147 / 195).
- **The Z-vectors** (#4969's 1e-6, #4983's carried ρ and λ): 14.9 s
  against 34.7 s. That is 20, 20 and 23 products of H̃ (each state's,
  then h_PQ's folded one) and no probe column, against `cold`'s 43, 43
  and 47 and a 20-product probe.
- **The symmetry gates** (off with 1e-6, #4855): 0 s against 5.7 s.
- Everything else is within 0.6 s of `cold`. The class walks backwards
  are 29.3 s in both, and the derivative pass, one pass over the three
  adjoints (#4846, #4984), is 14.4 s in both.

**The coupled solve** (#4985), selected on the same step, refuses
`[nevpt2_response] start = "input"`, so it runs cold. Its Z-vectors are
21.8 s: 39, 40 and 46 coupled products after a 20-product probe. Its runs
are 105.4 s. The block solve with the carried start is 7.0 s faster, so
the carried step's config is the block solve
(`../step_tolerances/carried_step.toml`). `coupled`'s row stays in the
table.

**The gradients and the coupling** against `cold`'s (1e-10, cold):

| | Step | Coupled | Bar |
|---|---|---|---|
| Max \|Δg\| over both states' gradients | 2.7e-8 hartree/bohr | 8.6e-8 | 1e-6 |
| The coupling's largest \|Δ\| over its largest component | 7.6e-8 | 7.9e-8 | 1e-6 |

The bars are #4969's. The coupling's sign is aligned first: each run's
CASSCF picks its own roots' gauge, and `coupled`'s came out flipped. The
QD energies differ from `cold`'s by 3.6e-10 hartree, which is not gated.
The PT2 energy is first order in the orbitals, and the two CASSCFs stop at
two points within `conv_tol_grad` from two starts. The rows sum to each
run within 0.56 s, and the derivative pass's three rows to the pass within
0.14 s.

**Against the projection** (the ports' table): the step beats #4860's
194.6 s (p) by 96.1 s. The largest gaps:

- The class walks backwards: 29.3 s against 71.9 s (p). #5068 (a seed's
  multipliers as a sum of the batch's terms) and #4457's gather-free fetch
  landed after the projection, and the host link changed.
- The Z-vectors: 15.0 s against 34.8 s (p).
- The right-hand sides: 12.7 s against 27.6 s (p), which no port was
  projected to touch. It is the same in `cold`, so the card or a later
  merge moved it, not this step's settings.

The derivative pass alone came in over its projection: 14.4 s against
13.4 s (p).

**What is left** is `redundancy.md`'s closing table, by stage, largest
first:

- The class walks backwards, 29.3 s (29.8 %). #4661, the fetch and drain
  on a side stream, can reach at most 11.8 s of it (`walks.md`). The
  seven classes' own reverse, 11.1 s, has no open issue.
- The Z-vectors, 15.0 s. #4878 (milestone 92) reshapes the QD solves.
- The derivative pass, 14.4 s. #4663 reaches its fit (5.2 s).
- The right-hand sides, 12.7 s.
- The CASSCF, 9.7 s.
- Every other stage under 6 s.
- The write, 9.4 s of `execute`, also has no issue. It writes every
  array of the response, Λ among them, where the next step's start reads
  only Z, z, Θ and ρ (#4983).

No port of the milestone was closed unlanded. #4846 and #4984's rule
(close both if #4981's shared-pass bound was under 3 s) did not bind:
#4981's bound was 7.8 s, and both merged. Measured, the pass over three
adjoints is 14.4 s, where #4981's three sub-passes over two runs were
37.2 s on the other card.

**Decapentaene** (gated): the step is 6.29 s of runs and 6.77 s of
`execute`, against `cold`'s 7.87 s, `coupled`'s 6.67 s and #4981's
14.62 s over two runs. Its gradients are `cold`'s within 1.7e-7
hartree/bohr and its coupling within 7.5e-8 relative. The rows sum to
each run within 0.035 s.

The release binary was built at 5097e8f39 (origin/main when #4986
started), and every run was under the card's lock (`with_gpu_card cuda`).
Three sibling agents shared the box and compiled on its CPU while these
ran, so the host rows carry that load. HIP was not run.

## The x86 host's column (#5410, one H100 PCIe)

`cold` again at #4986's commit on one H100 PCIe 80GB behind an x86 host,
one run under the card's lock (`baseline_5410.json`, each system's last
table in `redundancy.md` and `walks.md` until #6010, a mark a row). L-RSB's binary is
5097e8f39 with `scopes_5410.patch`, trace scopes alone over E[W]
backwards' host work before its walk. Without them its rest row was
1.42 s, over the 1 s line, and 1.47 s of it is the zero of the outputs
(Λ's host rows filled on the host). **The host side of L-RSB's `cold`**
(the rows marked host loop or pinned copy) **is 29.7 s on the GH200 and
57.2 s on x86**: host loops 16.8 s and 32.7 s, and pinned copies 12.8 s
and 24.5 s. Its runs are 127.3 s and 258.6 s. **The carried step projected
onto x86, the GH200's step row by row at `cold`'s ratio, is 203.9 s of
runs and 216.3 s of wall time (p)**, with #5411's 12.6 s write on this
card, against the 120 s target. The x86 column mixes the host's change
with the card's. The device rows run 1.5 to 2× slower too, the Z-vectors
1.9× and the CASSCF 1.8×, since this card is an H100 PCIe with HBM2e
against the GH200's H100 with HBM3. So the ratio is not the host's alone.
Sibling agents compiled on the box during the run, and the unpatched run
an hour before was 236.4 s. The QD energies are the GH200's within
3.9e-12 hartree (decapentaene 9.1e-13), so the same arithmetic ran.
#4986 kept no gradient or coupling arrays, so #5936 ran `cold` again on a
GH200 480GB at the same binary (`baseline_5936.json`, 137.6 s of
`execute` for L-RSB, 7.6 s for decapentaene): the x86 gradients are its
within 3.6e-12 hartree/bohr (decapentaene 3.3e-12) against the 1e-8 bar,
and the coupling within 7.1e-11 of its largest component (decapentaene
3.3e-11) against 1e-8.

## The x86 step, measured (#6010, one H100 PCIe)

#5410's x86 step was a projection. #6010 measures it: the path's four
runs (`run --only earlier,previous,step,cold --lrsb …`) at 5f4ac8b14 +
`scopes_5410.patch`, one run each, under the card's lock with no build
or other job on the box (`baseline_6010.json`; the box lock's load
average 1.46 at the start and 1.02 at the end). The binary is main's with
#5410's trace scopes, since without them L-RSB's `rest: E[W] backwards`
is about 1.5 s, over the 1 s line. **The host:** an Intel Xeon Platinum
8480+, 26 cores (one thread each), 221 GiB, one NUMA node, the card on
PCIe Gen5 x16 (32 GT/s a lane, as sysfs reads its link). Neither #5977
(Λ's two files skipped) nor #6009 (the CI response's host maps in memory
order) had merged at that commit, so the step still writes Λ (its writes
row, 12.0 s).

- **The L-RSB step on x86 is 187.7 s of runs and 199.2 s of wall time**
  (`execute`, its writes 12.0 s), against #5410's 203.9 s and 216.3 s
  (p): 17.2 s under the projection, and 79.2 s over the 120 s target.
  `cold` is 231.7 s here, against #5410's 258.6 s, which ran beside
  sibling builds. Decapentaene's step is 9.8 s.
- **Its host side is 81.5 s**: host loops 56.0 s and pinned copies 25.5
  s. Of that, 26.5 s is rhs.md's rows inside the right-hand sides, whose
  stage rows are marked device. The largest host rows:
  1. The state's `orbital source › D, Λ back-transformed against B ›
     Λ's slab staged`, 10.9 s (h_PQ's same loop is 5.6 s), at 2.1 GB/s.
     #5412 saw 9.9 to 25.0 s for the whole row. Here, on an idle box,
     the row is 11.5 s.
  2. Srsi's scatter onto Λ's host rows in the class walks, 9.8 s.
  3. Sijrs' same scatter, 7.2 s.
  Then come the fit's own scope (6.2 s, pinned) and the store's assembly
  (5.6 s).
- **Waits.** Every row has its seconds blocked in a sync beside its
  total (redundancy.md's and walks.md's x86 tables). The step's are 53.0
  s of its 187.7 s. The Z-vectors hold 12.7 s of them, the class walks
  14.4 s and the CASSCF 10.8 s. The host loops' waits are near 0 (the store's
  assembly 0.15 s): they are the host's own time.
- Acceptance: in both runs the named rows sum to the steps' runs within
  0.34 s (the walks within 0.000 s). The step's gradients are `cold`'s
  within 2.7e-8 hartree/bohr, and its coupling within 7.6e-8 of the
  largest component, against #4969's 1e-6 (decapentaene 1.7e-7 and
  7.5e-8). Not gated, because it is another commit: x86 `cold` is #5936's
  GH200 `cold` within 2.8e-12 hartree and 1.2e-12 hartree/bohr. HIP was
  not run.

## The class walks backwards, inside

[`walks.md`](walks.md), written by `ledger.py walks` from `cold` and
`step`, opens the row "The class walks backwards" into its scopes, each
at its own time. Since #4951 that includes each of the seven classes'
`reverse`. The rows are beside #4981's two runs.

- **The step's walks are 29.3 s** (`cold` 29.7 s), against #4981's
  82.3 s over two runs and its 68.1 s projected for one run at three
  seeds.
- **The classes' own reverse is 11.1 s of it**, against #4981's 41.9 s
  for the same rows (its `ket backwards`' own row, which had no class
  scopes). Srsi's leads at 7.3 s.
- **Then the drains' scatter onto Λ's host rows**, host loops: Srsi's
  6.2 s and Sijrs' 4.4 s.
- #4457's gather-free fetch has landed: no gather is left.
- #4661's bound (every drain and every fetch, at most the classes' time
  they hide behind) is 11.8 s. `[nevpt2] tile_mib = 512`'s (#4648's key,
  which the step leaves at 256) is 8.8 s. The two overlap.

Decapentaene's acceptance: the rows sum to the walks' scope within
0.000 s in both runs, and the QD energies equal `redundancy.md`'s within
0 hartree. HIP was not run.

## The response's write (#5411, one H100 PCIe)

[`write.md`](write.md), written by `ledger.py write --bulk` from
`previous` and `step`, opens the step's writes into one row a file, each
its mtime less the file its step wrote before it. One run each of
`earlier`, `previous` and `step` (`run --only earlier,previous,step`), on
one H100 PCIe 80GB behind an x86 host, the card's lock held, at
391cff945. The numbers are this box's, not #4986's GH200's.

- **The L-RSB step's writes are 12.641 s** (the GH200's 9.4 s), of which
  the response's are 12.625 s. The file rows sum to them within 0.006 s.
- **Λ is all of it:** `nevpt2_adjoint_lambda.npy` (both states', 11.6 GB)
  9.079 s and `nevpt2_hpq_adjoint_lambda.npy` (h_PQ's, 5.8 GB) 3.481 s,
  12.560 s at 1.3 and 1.7 GB/s. Every other file of the step is under
  0.04 s, and together 0.08 s.
- **The next start reads none of it.** `[nevpt2_response] start =
  "input"` reads the record, each state's Z and z and h_PQ's
  (`steps/src/steps/nevpt2/response/start.rs:279`–`321`), and `[casscf]
  start = "input"` the CASSCF's record, orbitals and CI
  (`steps/src/steps/casscf/body.rs:146`–`170`). Λ, h̄, X, z^c, the
  coupling's d^CAS and d^PT2 multipliers and its motion are read from
  disk only by `[nevpt2_response] load = true`
  (`steps/src/files.rs:329`). The carried path's `df_gradient` and `nac`
  read them in memory, from the run's own `Output`
  (`steps/src/steps/casscf/gradient/shared.rs:71`,
  `steps/src/steps/nevpt2/nac.rs:237`).
- **The unread files a carried step can skip** are those 11, 17.4 GB and
  12.593 s. Λ's two are 12.560 s of that and the other nine 0.033 s.
- **A faster writer is not the lever.** One bulk `write()` of the same
  bytes takes 10.103 s (1.7 GB/s): 2.5 s off, where skipping Λ takes
  12.6 s. The page cache's rate binds, not `write_npy`'s loop.
- Decapentaene: the step's writes are 0.679 s, Λ's two 0.665 s of them.

**The verdict: the port skips Λ's two files and nothing else**, under one
key, `[nevpt2_response] write_lambda`. It is a boolean that defaults to
true, so `write = true` writes what it writes today. The carried step's
config (`../step_tolerances/carried_step.toml`) sets it false. The key
follows `docs/step.md`'s rule for a step's outputs ("compute, load and
write"): the default writes are n² arrays and small JSON, and the big
stores write only when asked. Λ is `n_aux n_mo²` a column, B's size
class. The other nine unread files are n² and 0.03 s, so the port leaves
them in the write. A directory written without Λ is still every file
`start = "input"` reads. A `load = true` from it is refused at setup for
the missing file (`docs/step_files.md`, "Loading": all or nothing), so
the port's refusal names the key. `docs/step_files.md`'s "There are no
write levels" gains this one exception, with a row in the register.

## The right-hand sides, inside (#5412, one H100 PCIe)

[`rhs.md`](rhs.md), written by `ledger.py rhs` from `cold` and `step`,
opens redundancy.md's stage "The right-hand sides" (each state's and
h_PQ's `orbital source`, `z^c`, `z^c adjoint` and `right-hand side`, 15
calls) into a row a scope. #5412 added the `trace` scopes inside
`orbital_source` (`mcscf/gpu/src/nevpt2/adjoint.rs`) and
`zc::adjoint_batched` (`mcscf/gpu/src/nevpt2/zc.rs`), which had none. One
run each of `step` and `cold` on one H100 PCIe 80GB behind an x86 host,
the card's lock held, the release binary at b9527b899 with the scopes.

- **The L-RSB step's right-hand sides are 49.5 s here** (`cold` 47.6 s),
  against the GH200's 12.7 s. The rows sum to them within 0.13 s, and the
  QD energies are redundancy.md's within 8.2e-12 hartree.
- **The three leading rows** of the step:
  1. The state's `orbital source › D, Λ back-transformed against B`,
     25.0 s over 92 calls, 0.2 s of it waits: a host loop. It is
     `EriManager::lambda` (`integrals/gpu/src/df_eri/lambda.rs`), whose
     host stages each aux batch's rows of Λ's slab, (Q, r, l) to (r, Q,
     l), a strided transpose, with its kernels enqueued behind it.
  2. h_PQ's same row, 11.0 s over 46 calls, 0.1 s waits: the same host
     loop.
  3. The state's `z^c adjoint › B's rows gathered, a host loop`, 3.5 s
     over 88 calls, no waits. Beside it, its scatter of Λ^Φ onto Λ's host
     rows is 2.7 s, also a host loop.
- The J/K pass under `right-hand side` is 1.5 s a call pair, its `J`
  scopes 1.2 s of it, nearly all waits. Every copy row is under 0.5 s.
- **The leading row is not steady.** On this box, at the same plan and
  the same 2212 syncs, the state's back-transform was 9.9 s (#5411's
  `step` at 391cff945), 10.7 s (this tree with the scopes left out), 25.0
  s (`step`), 24.9 s (`cold`) and 18.2 s (a rerun of `step` with the
  scopes). Opening its scope costs a mutex and a scan of under 64 rows, 92
  times, so the scope does not take seconds. A strided host transpose over
  the 11.6 GB Λ is bound by memory latency, and siblings shared the box's
  CPU. Its own split, inside `EriManager::lambda`, is outside this
  milestone's partition and is #5878.
- **It is also the row that scales with `[nevpt2] tile_mib`.** On a host
  Λ, each `EriManager::lambda` call takes a tile's worth of Λ's columns,
  so a wider tile leaves fewer aux rows a batch, and the staging loop
  makes more, shorter strided runs over the same bytes. #4896 measured the
  orbital sources 2.2–2.6× slower at 512 MiB and up than at 256.

Decapentaene: 1.46 s in both runs, its rows within 0.02 s. HIP was not
run.

## The solves' host time, named (#6014, one H100 PCIe)

[`solves.md`](solves.md), written by `ledger.py solves` from L-RSB's
`cold` and `step` at 91ae47a86 + `scopes_5410.patch` + `scopes_6014.patch`,
one run each on #6010's box with no build or other job beside it, opens
the Lagrangian's Z-vector, h_PQ's and the CASSCF's `step` into scopes over
every piece of H̃'s product and its solves.

- **The host maps are the unnamed time.** Of the three totals' seconds
  outside the J/K pass and outside every sync, `Integrals::derivative`
  and `Integrals::adjoint` are 36.7 of 39.9 s in `cold` and 17.6 of 19.1
  s in `step`: 55 and 144 ms a call on this host, on the step's one
  thread, no wait in them. #6009 is the lever (about 27 s off `cold` and
  13 s off `step` (p), at its measured ratios). The CI response's `pcg`
  is the only other cause over 1 s (2.8 s in `cold`), lever none.
- **The CPU's side:** `perf` cannot sample on this box
  (`perf_event_paranoid` 4, no `perf`, no root), so `threads.py` read
  each thread's `/proc` stat beside the runs: the step's own thread is
  on the CPU throughout every Z-vector and CASSCF step, every other
  thread under 0.1 s, so the syncs spin and the host time is one
  thread's.
- Acceptance: the named rows cover each total within 0.2 % (the bar 5 %),
  and the scopes' cost, their closes in the run times one scope's open
  and close (`scope_cost.patch`: 340 ns, the median over 201 batches of
  10,000, in a step of 256 rows), is 9254 × 340 ns = 3.2 ms in `cold` and
  4191 × 340 ns = 1.4 ms in `step`, about 0.001 % of each run against the
  2 % bar. The totals against
  #6010's, `cold` 252.2 s against 231.7 s and `step` 180.5 s against
  187.7 s, cannot resolve 2 %: `cold`'s +20.5 s is the state's orbital
  source (Λ's staging loop, 10.83 → 23.56 s, #5412's 10 to 25 s swing)
  and the class walks (+3.9 s), rows no scope here touches, while the
  three scoped totals moved under 1 s. HIP was not run.

## Off the host (milestone 100, #5418)

Milestone 100 asked which of the carried L-RSB step's host costs can go.
Each lever was a timing or a prototype in `experimental/`, with a verdict
and no crate change. This section reads their pages. Nothing new was run
for it.

**The cards differ.** The milestone's bounds are the GH200's ledger above
(#4986: 107.6 s of `execute`, 98.4 s of runs). Every measurement since was
made on one H100 PCIe 80 GB behind an x86 host. In the table, "bound" is
the row's GH200 seconds before the milestone, and "measured" is its saving
on the H100 PCIe. The GH200 saving is projected (p): the H100 saving
divided by the row's x86 / GH200 ratio in #5410's `cold` column
(`baseline_5410.json`, those tables' x86 column until #6010). That ratio mixes the host
with the card (HBM2e against HBM3), as #5410 says. Where a prototype ran
at seeded inputs, its "before" is its own and need not equal the
production row.

| Lever | Issues | Bound before, GH200 s | Measured saving, H100 PCIe (x86) s | GH200 saving s | Port |
|---|---|---|---|---|---|
| `[nevpt2] tile_mib` 512 or 1024 | #4896 | 8.8 (`walks.md`, 512's bound) | none: 256 is fastest, by 15.8 at 512 and 11.6 at 1024, end to end | none | no port |
| The response's write, Λ's two files skipped | #5411 | 9.4 (the step's write) | 12.560 of the write's 12.641 | 9.34 (p), at the write's ratio 1.34 | #5977 |
| The right-hand sides | #5412 | 12.7 (the stage) | not run: #5412 split the stage into rows (49.5 here) and timed no lever. Its leading rows are `EriManager::lambda`'s host staging of Λ, 25.0 + 11.0, unsteady (10–25 from run to run). #5878 (open, no PR) splits them | not projected | #5979, its lever, unmeasured |
| Λ on the device, the walks' drains as a device add | #5413, #5417 | 11.9 (Srsi's and Sijrs' scatter and drain wait in the step) | 9.076: 9.341 → 0.265, seeded drains; Λ fits (GO at 80 GB, 26.36 GiB peak, 49.29 GiB margin) | 5.08 (p), at ratios 1.76 and 1.82 | #5980 |
| The Γ store, fit and pass two on the device | #5746, #5747, #5748 | 9.6 (the store's assembly 2.833, the fit's own scope 4.048, the rows up 2.706) | 16.158 (p): 5.856 + 4.774 + 5.528 from three runs, with Λ on the card; 14.175 (p) with Λ uploaded | 8.77 (p), at ratios 1.97, 1.51 and 2.09 | #5981, after #5980 |
| The Z-vector start extrapolated over two points | #5414 | 15.0 (the Z-vectors) | 8.4: 26.9 → 18.5 over three CASSCF stand-in solves, −32 %, a straight path's upper bound | 4.33 (p), at the Z-vectors' ratio 1.94, an upper bound | #5982, the measurement first |
| The coupled PCG from the carried start | #5415 | 15.0 (the Z-vectors) | 1.77 and 2.43 over two columns, about 3.0 (p) over the step's three Z-vectors | 1.55 (p), at 1.94 | #5978 |

**The rows:**

- **#4896** timed the gradient (root 1) and the coupling at 9d36246f8, not
  the carried step. The difference is all in the two orbital sources,
  about 15 s slower at 512 MiB and up. That is the `EriManager::lambda`
  row #5412 found, which scales with the tile. The compiled default
  stays.
- **#5411's** key is `[nevpt2_response] write_lambda`, a boolean that
  defaults to true and that the carried config sets false. The next
  start reads none of Λ. A load from a directory without Λ is refused,
  naming the key. `docs/step_files.md`'s "There are no write levels"
  gains the one exception, with a register row. A faster writer would
  save 2.5 s, against 12.6 s for skipping the files.
- **#5412** measured the stage and no lever, so it has no saving. Its
  leading rows are host loops over Λ's slab. #5979 gives
  `EriManager::lambda` a Λ whose leading columns are on gpu0, and the
  saving is #5979's to measure. If #5878 merges first, its rows are the
  "before". A device Λ retires the staging it scopes.
- **#5413 and #5417.** The prototype's drains were seeded at the walks'
  shapes. Its "before" (9.341 s) is under the x86 step's production rows
  (21.3 s (p) for the same two classes), so the projected saving is the
  smaller reading. Sijr's, Sir's and the flush's drains (about 1 s on the
  GH200) and the z^c adjoint's scatter onto Λ (2.7 s on x86) go with the
  port. They are not counted.
- **#5746 to #5748.** Each piece was run on its own, so the sum is (p).
  The rows that change are counted. Pass two's Γ gemms and launches are
  the same calls, and the harness's `cells` writer was slower than
  production's. #5747 assumed T^w stays on the card after its transform,
  which was not measured. Its ERI buffer cut 80 batches where the ledger
  had 61. The absolute 1e-10 hartree/bohr check on the real step is the
  port's.
- **#5414.** The three solves are CASSCF stand-ins (g_0, g_1, g^(01)),
  not the NEVPT2 rows. They ran on a constant-velocity line, the
  extrapolation's best case. On a real trajectory the start is off by
  about λ̈ Δt². **Only the measurement is filed** (#5982): the same
  harness on a path whose third point is a Verlet step on the real
  gradient, with `coupled_carried` from the extrapolated start beside
  it. A port is a crate change, a different PR. It is filed by that
  verdict, if the start still wins.
- **#5415's** port lifts the step's refusal of `response_solve =
  "coupled"` beside `[nevpt2_response] start = "input"`, and the QD
  tenants' refusal of a start. Then it switches the carried config. Its
  1e-6 bar was carried through λ, since the harness has no derivative
  pass. The port checks the step's own gradients and coupling.

**How the two device ports share Λ.** Both want Λ made on the card.
#5980 makes it: Λ's leading orbital rows, core first, are resident on
gpu0. They come from a claim on its remainder, ranked after `eri`'s. Every
writer of those rows adds onto them on the device: the walks' drains, the
zero, the z^c adjoint and (tu|vw)'s builder. #5979's orbital sources read
them. #5981's store reads −½Λ from the same rows in place, so its 1.983 s
upload (H100 PCIe) goes, and #5981 depends on #5980. The `write` downloads
Λ only when it writes it, so with #5977's key no row of Λ crosses the bus.
At L-RSB, Λ (16.19 GiB) and the pass's stores and partner (23.17 GB)
together sit beside today's 10.17 GiB at about 48 GiB (p), under an 80 GB
card's 75.65 GiB cap.

**The carried step with every port in** (#5977, #5978, #5980, #5981),
the savings measured or projected above. The right-hand sides' lever
(#5979) is not counted, since its saving was not run:

| | GH200 | x86 H100 PCIe |
|---|---|---|
| The step today | 107.6 s (#4986, measured) | 199.2 s (#6010, measured; #5410 projected 216.3 s (p)) |
| The four ports' savings | 24.7 s (p) | 40.8 s (p) |
| **The step with the ports in** | **82.9 s (p)** | **158.4 s (p)** |
| With #5414's straight-path bound in place of #5415's | 80.1 s (p) | 153.0 s (p) |

Against the 120 s target, the GH200 step would be 37.1 s (p) under. The
x86 step would be 38.4 s (p) over, from #6010's measured step (55.6 s
(p) from #5410's projection). Its host rows are about twice the
GH200's, and its device rows are 1.5–2× slower too. The two Z-vector
starts are projected as alternatives, not summed: whether they stack is
#5982's extra row.

**What is left outside the ports:**

- **#5106** (Srsi's `finish` and terms pass on the device): still worth
  its bound, 7.3 s on the GH200. No port touches Srsi's own reverse. Once
  #5980 lands it is the walks' largest host loop.
- **#4661** (the side stream): half superseded by #5980, whose drains
  download nothing. The fetches stay, at 4.7 s on the GH200 and 8.9 s (p)
  on x86. B's MO rows resident on gpu0 (5.40 GiB at L-RSB, within
  #5413's margin) would take them off the bus, but nothing measured that.
- **#5936** (a GH200) closes #5410's open gradient line: x86 `cold`'s
  gradients are the GH200's within 3.6e-12 hartree/bohr against 1e-8, and
  its coupling within 7.1e-11 of its largest component against 1e-8
  (`baseline_5936.json`, "The x86 host's column" above).

HIP was not run in any of the milestone's issues.

## The x86 round (milestone 118, #6016)

Milestone 118 asked whether the carried L-RSB step can reach 120 s on
one H100 PCIe 80 GB behind an x86 host. This section reads the
milestone's pages and milestone 100's above, and names one porting
round. Nothing new was run for it. HIP was not run in any of the
milestone's issues.

**The base is #6010's measured step: 199.2 s of wall time** (`execute`
199.169 s; its runs 187.711 s, its writes 12.001 s, `redundancy.md`'s x86
column), not #5410's 216.3 s (p). Every saving below is counted against
that run's rows, by one rule. A port takes off the production rows it
replaces, less their waits, and puts back the prototype's measured
device time. The waits stay, because they are GPU work queued ahead,
which still runs. Where a prototype's "before" is not the production
row, the production row is what goes. The walks' fetches are the one
exception (see their row). No port is built, and each prototype ran in
its own process at seeded inputs, so every saving is (p).

**The Λ staging loop is not steady, and the answer does not rest on it.**
The state's `D, Λ back-transformed against B` row was 11.53 s (#6010's
`step`), 10.83 s (#6010's `cold`), 10.34 s (#6014's `step`) and 23.56 s
(#6014's `cold`) over four runs on a quiet box. That is 10.3–23.6 s, and
the staging loop is 95 % of the row (`rhs.md`). #5412 saw 9.9–25.0 s
beside sibling jobs. The projection uses #6010's `step`: the state's loop
10.897 s and h_PQ's 5.645 s, 16.542 s. #5979 with #5980 removes the loop,
so the projected step is the same at any point of the swing. Only the
base and the saving move, by the same seconds.

### A row a lever

"Rows replaced" are #6010's `step` rows (`redundancy.md`, `walks.md`,
`rhs.md`), and #6014's `step` for the host maps (`solves.md`). "Measured"
is the prototype's own before and after, on this card.

| Lever | Measured by | Rows replaced in #6010's step, s | Measured, s | Counted, s | Port | Verdict |
|---|---|---|---|---|---|---|
| Λ's two files not written | #5411 (`write.md`) | the writes, 12.001 | 12.560 of the write's 12.641 | 11.92 (p): the writes less the other files' 0.08 | #5977 | keep |
| Λ's slab staged on the device | #6011 (`../lambda_slab/`) | the two staging loops, 10.897 + 5.645 = 16.542 | today's loop 16.591; Λ on gpu0 and a device permute 0.336; the call's slab up whole and permuted (way 4) 4.621 | 16.21 (p) with Λ on gpu0 (#5980); 11.93 (p) by way 4 on a host Λ | #5979 | revise |
| Λ resident, the walks' drains a device add | #5413, #5417 (`../device_lambda/scatter.md`) | Srsi's and Sijrs' scatter onto Λ's host rows, 9.805 + 7.164 = 16.969, no waits | 9.341 → 0.265, seeded drains | 16.70 (p) | #5980 | revise |
| The Γ store, its fit and pass two on gpu0 | #5746–#5748 (`../derivative_pass_share/`) | the store's assembly 5.605, the fit's scope 6.193, pass two's rows up 5.496, its Γ gemms 0.297 and launches 2.617: 20.208 | 21.254 → 4.918 (p), three runs | 15.29 (p) | #5981 | revise |
| B in the MO basis resident on gpu0 | #6013 (`../device_lambda/fetch.md`) | the walks' fetch rows 9.004 (8.962 of it waits), z^c's gathers and ups 5.072 | fetches 1.887 → 0.175, z^c 4.801 → 0.029 | 6.48 (p) | #6147 | new |
| Srsi's `finish` and terms on the device | #6012, #6015 (`../srsi_reverse/`) | `srsi backwards' own` 15.890, 0.952 of it waits | 18.676 → 0.847 | 14.09 (p) | #5106 | revise |
| The CI response's host maps in memory order | #6014 (`solves.md`), #6009 | `Integrals::adjoint` 12.83 and `derivative` 4.78 in the Z-vectors and the CASSCF | 160 → 10.5 and 38.5 → 28.5 ms a call (#6009, another CPU) | 13.23 (p): 10.32 in the Z-vectors, 2.91 in the CASSCF | #6009 | keep |
| The Z-vector start extrapolated, on a Verlet path | #5982 (`../zvector_solves/extrapolated.md`) | the two Z-vector rows, 18.341 + 10.122 = 28.463; 18.14 (p) after #6009 | 25.51 → 19.43, −23.8 % | 4.32 (p) after #6009; 6.78 (p) before it | #6076 | keep |
| The coupled PCG from the carried start | #5415, #5982 | the same Z-vector rows | 1.77 + 2.43 over two columns; from the extrapolated start, 19.90 against the block solve's 19.43 | 0: it loses to #6076 once both are in | #5978 | close |
| fp32 J/K in the coupled Z-vector solve | #6024 (`../zvector_solves/fp32_jk.md`) | the Z-vectors' card time, 13.2 (#6014: J/K 2.7 + 1.5, waits 5.8 + 3.2) | slower: 16.24 → 17.73 s at k = 1 and 16.37 → 18.88 s at k = 2 (66 → 69 and 67 → 70 products) | 0: about 0.2 s (p) a Z-vector pair at best, ported | no port | — |
| The fetch and drain on a side stream | #4661, #6013 | the walks' fetch rows, 9.004 | bus time 1.887 of them | 0: the drains are #5980's, the fetches the B port's | #4661 | close |
| `[nevpt2] tile_mib` 512 or 1024 | #4896 | — | none: 256 is fastest | 0 | no port | — |
| Threads in the staging loop | #6011, way 3 | — | 8 threads 7.463, against way 4's 4.621 on one | 0 | no port | — |

**The rows:**

- **#5977.** The other nine unread files stay in the write, 0.08 s
  (`write.md`).
- **#5979 and #6011.** Way 5 is #5979's device part. Its 0.336 s permute
  covers all six sources' 3036 batches. The saving needs Λ made on gpu0,
  which is #5980's, so it lands with #5980. Way 4 is the host part's best
  path: 3.6× on one thread, no rule touched, 262.3 MB (250.2 MiB) of
  slab beside the ERI buffer's batch. It is worth 11.93 s (p) before
  #5980, and on a card short of Λ's rows. The blocked one-thread loop
  (1.53×) is the fallback where that slab does not fit. Threads break
  `docs/programming_model.md`'s "CPU workers" rule and lose to way 4
  anyway.
- **#5980.** The seeded before (9.341 s) is under the production rows,
  so the production scatter is what goes, and the prototype's device add
  (0.265 s) comes in. The drains' downloads (3.746 s, nearly all waits)
  are left in. Not counted, since no prototype timed them: Sijr's, Sir's
  and the flush's scatter (1.418 s), E[W] backwards' zero of Λ's rows
  (1.452 s), and the z^c adjoint's scatter of Λ^Φ (3.777 s) with its
  download (0.752 s). #5980 makes each a device operation, a bound of
  7.4 s more.
- **#5981.** The production pass-two rows are counted whole, because
  #5748's after (3.179 s) includes the unchanged gemms and launches. The
  after is with Λ on the card. With Λ uploaded it is 6.901 s (p), worth
  13.31 s (p).
- **B in the MO basis (#6013).** The fetch rows are 99.5 % waits on GPU
  work queued ahead of the copy (PR 5007's finding on the 3080). A
  resident B takes only their bus time, so the measured 1.711 s is
  counted, not the rows. z^c's before (4.801 s) is its production row
  within 0.3 s, and its 4.772 s is counted. Without device memory, one
  `Stream::upload_2d` from B's host end takes z^c's 4.801 s to 1.059 s.
  That is the port's path for a B outside the grant. No issue held this
  lever, so it is filed (#6147).
- **#5106 (#6012, #6015).** The harness's host part (18.676 s) is over
  the production row, so the row is what goes: its 15.890 s less its
  0.952 s of waits, with the two kernels' 0.847 s back. #6015's terms
  kernel is #5106's terms pass, so no other port is needed.
- **#6009.** #6014's `step` ran 91ae47a86, whose crates differ from
  #6010's only in `df_cubic`. Each map's rows are scaled by #6009's ratio
  on its own CPU: the adjoint keeps 6.6 % and the derivative 74 %.
  #6010's rows hold these maps unscoped, inside the Z-vector and CASSCF
  rows.
- **#6076 and #5978 do not stack.** From the same extrapolated start, the
  coupled PCG is 0.47 s slower than the block solve: 79 coupled products
  and 158 J/K passes against 44 products and 100 passes (#5982). So the
  round takes #6076, the larger alone (6.78 s (p) against #5415's 3.0 s
  (p)) and the one that survives the other. Its −23.8 % is taken on the
  Z-vectors left after #6009, because it saves whole products and #6009
  makes each one cheaper.
- **#6024** (`../zvector_solves/fp32_jk.md`, PR 6146): no port, and no
  fp32 sigma. fp32 J/K in the coupled solve, from the carried start, is
  1.5–2.5 s slower than `coupled_carried`'s fp64 on L-RSB. The restart
  costs 3 more products, and fp32 cuts only `H x_o`, from 54 to 39 ms
  of a 233–255 ms product. In the crate, the 15 ms on 62–63 fp32
  products against the 3 extra fp64 ones would save about 0.2 s (p) a
  Z-vector pair, against the issue's 7 s bound. An fp32 sigma would be at least 1.316 ms
  against the fp64 one's 1.543 ms (85 %), because its gathers move
  scattered 32-byte sectors in either precision. B's fp32 copy would
  take 1.356 GiB of gpu0. It gives no reason to prefer the coupled solve,
  so #5978 stays closed.
- **#4661.** Its drain half went to #5980 and its fetch half to the B
  port, which takes the fetches' bus time with no second stream. What it
  could still hide is under 0.2 s.

### The step with every port in

| | x86 H100 PCIe, s |
|---|---|
| The step, measured (#6010, `execute`) | 199.17 |
| #5977, Λ's files | −11.92 (p) |
| #5979, Λ's slab on the device (with #5980) | −16.21 (p) |
| #5980, the drains as a device add | −16.70 (p) |
| #5981, the Γ store, fit and pass two | −15.29 (p) |
| #6147, B in the MO basis resident | −6.48 (p) |
| #5106, Srsi's `finish` and terms | −14.09 (p) |
| #6009, the host maps | −13.23 (p) |
| #6076, the extrapolated start | −4.32 (p) |
| #6024, fp32 J/K | 0: no port |
| **The step with every port in** | **100.92 (p)** |

**The answer: 120 s is reachable on this card, at 100.9 s (p), 19.1 s
(p) under.** #6024 adds nothing to it. Each overlap is counted once:

- #6011's way 5 is #5979.
- #6013's rows are the fetches' and z^c's gathers. #5980 takes the
  drains and z^c's scatter, and #5981 takes the store, so no row is in
  two levers. They share only gpu0's memory, which `sizing.md` holds
  together.
- #6012 and #6015 are one row, #5106.
- #6014's host maps are #6009.
- #6076 is taken in place of #5978, after #6009.
- #6024's fp32 J/K counts 0, so it overlaps no Z-vector lever.

**#5980 is the one port the answer cannot lose.** Without it, #5979 falls
back to way 4 (11.93 s (p)) and #5981 to Λ uploaded (13.31 s (p)), and
the step is 123.9 s (p), 3.9 s (p) over. With #5980 in, any one other
port can stay out and the step is still under 120 s. The largest miss is
#5979's, at 117.1 s (p). The uncounted rows #5980 also moves are 7.4 s
more, which is headroom.

**What is left, largest first** (p), from #6010's rows less the round:

| Row | Left, s | Bound by |
|---|---|---|
| The class walks backwards | 22.14 (p) | the card: the classes' own reverses (about 9.4), the fetches' waits on queued work (7.3), the drains' download waits (3.7). Host: Sijr's, Sir's and the flush's scatter (1.4), #5980's uncounted rows |
| The CASSCF | 14.06 (p) | the card: 10.76 s of waits, its J/K pass and CI |
| The two Z-vectors | 13.82 (p) | the card: 12.68 s of waits (#6014: J/K and the CI solve's reads). #6024's fp32 J/K does not pay here |
| The right-hand sides | 9.25 (p) | mixed: the z^c adjoint's Λ^Φ scatter, 3.8 host (#5980, uncounted); the J/K pass's 3.0 and the downloads' waits, the card |
| The derivative pass | 8.09 (p) | the card: the three-centre launches 2.62, T^w's transform 2.20, #5981's device pieces |
| E[W]'s walk forward | 7.19 | the card |
| The builders backwards | 5.35 | the card |
| The one-electron gradient | 3.94 | the host: a loop, 2.98× the GH200's. No issue, under 5 % of the step |

With the round in, the step is card-bound. Its host time left is
#5980's uncounted writers and the one-electron gradient, about 11 s.

### The porting round

**The shared design: Λ, B and the Γ store on gpu0, one claim order.**
#5980 makes claims on a GPU's remainder ranked (`docs/memory.md`,
"Finish"), and all three ports claim from that one order. A claim is
granted in rank, and a short card gives claims up in the reverse.
`sizing.md`'s shed order (#6013) is the reverse read: fewest seconds a
GiB first.

1. `eri`'s B rows. Every J/K call reads them.
2. Λ's cv + vc corners at every seed, 4.32 GiB: the drains' rows,
   16.70 s (p).
3. B_cv and B_vc in the MO basis, 1.44 GiB: the walks' fetches, 1.71 s.
4. The rest of B in the MO basis, 3.96 GiB: z^c's last 1.03 s over its
   2D upload.
5. The Γ stores and T^w, 21.58 GiB (#5981, 0.76 s a GiB): their aux
   rows. Rows outside the grant keep today's host path.
6. Λ's other rows, 11.87 GiB: the orbital sources' columns on the device
   (#5979). Outside the grant, they take way 4 from the host Λ.

At L-RSB every claim fits on an 80 GB card: 53.33 GiB, 22.31 GiB under
its 75.65 GiB cap (`sizing.md`, "Every resident claim at once"). #6024's
fp32 B (1.356 GiB) is not claimed, since it has no port. A rank is a
property of the claim, not of the order steps budget in, so the grant
does not depend on that order. Λ's two ranks are
two claims of `nevpt2_response`'s.

**The order.** One PR at a time where files are shared. The first four
can start at once:

| # | Port | After | Files it shares with the round |
|---|---|---|---|
| 1 | #5977, `write_lambda` | — | `steps/src/steps/nevpt2/response/files.rs` (#6076, #5980) |
| 2 | #6009, the host maps in memory order | — | — |
| 3 | #5106, Srsi's `finish` and terms kernels | — | `experimental/step_redundancy/walks.md` (#5980) |
| 4 | #5979, `EriManager::lambda`'s two-part slab and way 4 | — | `docs/nevpt2_gradient.md` (#5980, #6076) |
| 5 | #6076, the extrapolated start | #5977 (files) | `response/files.rs`, `docs/nevpt2_gradient.md` |
| 6 | #5980, Λ resident, ranked claims | #5979 | `core/gpu/src/budget/`, `docs/memory.md` and `docs/rules/core.md` (#6147, #5981); `mcscf/gpu/src/nevpt2/integrals.rs` and `zc.rs` (#6147); `response/files.rs` |
| 7 | #6147, B in the MO basis resident | #5980 | `integrals.rs`, `zc.rs`, the budget, `docs/memory.md` |
| 8 | #5981, the Γ store on gpu0 | #5980, #6147 (the budget and `docs/memory.md`) | `integrals/gpu/src/df_eri/`, the budget |

Closed by the round: #5978 (superseded by #6076) and #4661 (superseded
by #5980 and #6147). #6024 has no port to order. Each port's L-RSB acceptance runs the ledger here,
so the ports that quote `walks.md` or `redundancy.md` also take this
directory one at a time.

## The workstation round (milestone 146, #7125)

Milestone 146 asked what the carried step still wastes, what it can give
up in accuracy, and how it behaves along a real path, on cards that are
not the target's. This section reads the milestone's merged pages and
names the ports. Nothing new was run for it, and every number is its
page's.

- **The cards.** "3080" is one RTX 3080 (10 GB, CUDA) and "gfx1200" one
  RX 9060 XT (16 GB, HIP), both on the workstation. "GH200" is one NVIDIA
  GH200 480GB (97.9 GiB, CUDA, aarch64). The two sides of a comparison ran
  on one card.
- **The stand-ins.** "Decapentaene" is its SA2-CAS(10,10), "PSB3" its
  SA3-CAS(6,6), and "the L-RSB geometry" C24H36N+ at SA2-CAS(10,10) unless
  CAS(8,8) is named, all in cc-pVDZ. Full L-RSB, SA2-CAS(12,12), appears
  as `--budget-only` plans alone.
- **Seconds are one card's.** None is compared with 120 s, and none
  stands in for an H100's or a GH200's. The counts are what carries over:
  products, passes, macro iterations, batches, bytes.
- **"Computed"** is arithmetic on counted flops, bytes and measured rates,
  not a run of a changed step.

### A row an issue

| Issue | Page | Verdict | Counted or measured | Stand-in | GPU | Port |
|---|---|---|---|---|---|---|
| #7110, the path on the stand-ins | [`workstation.md`](workstation.md) | No port: the base, no lever tried | Usable at 29, 7 and 701 s of the card a step. Full L-RSB's least is 7.46 GiB, over the 3080's default cap of 4.87 GiB, so it plans there only at a written cap; the gfx1200 plans it at its default | Decapentaene, PSB3, the L-RSB geometry at CAS(8,8); full L-RSB's plans | 3080; gfx1200 | |
| #7131, the L-RSB geometry at CAS(10,10) | [`workstation.md`](workstation.md) | No port: the base | The step is 734 s, 748 s of the card, and its four-run path 60 minutes; 4 macro iterations, 295 J/K passes, 10, 10 and 13 Z-vector products against `cold`'s 31, 31 and 34 | The L-RSB geometry | 3080 | |
| #7115, the step on HIP | [`hip.md`](hip.md) | No port: it works<br>Not settled here: Sijrs' 100 s of host time outside any sync | Gradients the 3080's within 1.1e-9 hartree/bohr and couplings within 2.8e-9; equal macro iterations, J/K passes and products; 1.2 to 1.6 times the 3080's seconds | Decapentaene, PSB3, the L-RSB geometry at CAS(8,8) | gfx1200 against 3080 | |
| #7111, a sigma by launch group | [`../sigma_split/`](../sigma_split/README.md) | The gemm is the place to look (#7121)<br>No port: the gathers<br>Not settled here: the gemm's rate raised to the card's | At CAS(12,12) the gemm is 80 % of a sigma (a ceiling of 5.07×) and 74 % (3.85×); both gathers are at most 22.1 % (1.21×, 1.28×); the card's 4096³ rate would give 1.19× and 1.18× (computed) | Seeded singlets of CAS(10,10) and CAS(12,12) | 3080; gfx1200 | |
| #7122, one kernel over several vectors | none: closed on its own condition, no code | No port | It is built only if the gathers hold a quarter of a sigma: they hold at most 22.1 % in all eight cases (#7111) | The same | 3080; gfx1200 | |
| #7121, a singlet's sigma over its pivots | [`compressed.md`](../sigma_split/compressed.md) | Port, for a vector that is a singlet<br>Not settled here: inside the Davidson and the response's CG<br>No port: an orthonormal CSF transform (1.37×, counted) | 1.887× fewer gemm flops at CAS(12,12), 5.267 → 2.792 Gflop a vector; a sigma 1.61× faster (18.34 → 11.41 ms) and 1.74× (20.68 → 11.92 ms); σ within 1.3e-15 | Seeded singlets of CAS(10,10) and CAS(12,12) | 3080; gfx1200 | #7429 |
| #7112, the fit's product cut along k | [`product_cut.md`](../derivative_pass_share/product_cut.md) | No port: today's cut of 16 384 columns stays<br>Not settled here: 4096 against 16 384 | Today's cut is 0.96 to 1.05× one gemm's time at 256 aux and up, and 1.00×; reaching a square gemm's rate would save 0.3 % of the L-RSB CAS(8,8) step (computed) | Seeded arrays at L-RSB's k = 280 900, six aux counts | 3080; gfx1200 | |
| #7113, the derivative pass screened on Γ | [`../derivative_screen/`](../derivative_screen/README.md) | No port | A threshold of 1e-8 holds 1e-6 hartree/bohr and drops 24 % and 33 % of the kernels' work: at most 0.10 s, 0.4 % of the step, and 0.31 s, 0.1 % of the run (computed) | Decapentaene's step; gly5's NEVPT2 gradient | 3080 | |
| #7114, what the card does in each row | [`../step_efficiency/`](../step_efficiency/README.md) | Port: a shared-factor batch as one gemm (#7161 ran it)<br>Port: the CI RDMs' `syrk` and `syr2k` as gemms<br>Not settled here: one walk over three seeds; the rank-1 half-transform as a `gemv`; Srsi's 10 × 10 sums<br>No port: fewer syncs, D^PT2's second walk, the other rows | Every row over 5 % keeps a kernel running over 80 % of its seconds. Computed: the one gemm 69 s, 9.5 %, and 71 s, 8.4 %, of the L-RSB step; the RDMs 2.3 s, 8.1 %, and 3.0 s, 7.9 %, of decapentaene's, 0.4 % and 0.5 % of L-RSB's; three seeds 33 s and 29 s; the `gemv` about 35 s on the gfx1200 alone; the sums at most 3.0 s and 30 s | Decapentaene, the L-RSB geometry | 3080; gfx1200 | #7424, #7428 |
| #7161, the shared-factor batches as one gemm | [`../step_one_gemm/`](../step_one_gemm/README.md) | Port<br>Not settled here: the half- and back-transforms' batches (at most 8.2 s, 1.1 %, computed) | Measured in the step: the walks backwards 340.1 → 279.0 s, 61.1 s, 8.3 % of 735.7 s (69.1 s computed), and 7.08 → 5.69 s, 5.0 % of decapentaene's 27.8 s; 5384 of 5384 batches, the same plan, calls and syncs; gradients within 7.6e-13 hartree/bohr | The L-RSB geometry, decapentaene | 3080; the gfx1200 was not run, the card lost | #7424, ported (below) |
| #7162, a fetch and a drain beside the kernels | [`../step_overlap/`](../step_overlap/README.md) | Port both | 52 to 55 s of the 734 s step, 7.1 to 7.5 % (computed from the step's logged copies, at the driver's measured 0.94 to 1.01 of the rule); the third slot costs no byte; beside is bitwise serial | Seeded blocks at the L-RSB geometry's frame and tiles | 3080 | #7425, ported (below) |
| #7120, the short-card path | [`../step_short_card/`](../step_short_card/README.md) | No port: a partial grant is right, and `EriRows` then `LambdaCore` are rightly kept longest<br>Not settled here: the shed order of the four higher ranks | 24 runs below their reference's cap within 1.2e-12 hartree/bohr and 3.3e-11 relative; `EriRows` saves 38 and 63 s a GiB; on decapentaene `LambdaRest` saves 1.77 s a GiB and `GammaStores`, which outranks it, 0.50; the smallest cap takes 29 % and 25 % longer | Decapentaene, the L-RSB geometry | 3080 | |
| #7117, the auxiliary set | [`../step_aux/`](../step_aux/README.md) | Port: acCD at 1e-4, on the user's decision<br>No port: acCD-6-6, acCD at 1e-5, and any set to fit full L-RSB on the 3080 | 2109 functions against JKFIT's 2578 at full L-RSB, 18 % fewer; against JKFIT the gap moves by at most 1.5 meV, a gradient component by at most 6.9e-5 hartree/bohr, the coupling by under 0.1 %; equal solver counts; the L-RSB geometry's `cold` run 900 s against 1047 | PSB3, decapentaene, the L-RSB geometry; full L-RSB's plans | gfx1200 | #7430 |
| #7116, frozen core | [`../step_frozen_core/`](../step_frozen_core/README.md) | Not settled here: with the coupling, which refuses a frozen core<br>No port now: in the gradients, as a speed lever<br>No port: to fit full L-RSB on a card | 6.5 s of a 33.9 s step on the L-RSB geometry, at equal counts, at most 0.9 s of it the box's load; each gradient moves by 6.4e-4 to 7.1e-4 hartree/bohr, the two gradients' difference by under 5e-5, the gap by 0.4 to 0.9 meV; full L-RSB's plan falls by 0.41 GiB of 43.39 | PSB3, decapentaene, the L-RSB geometry; full L-RSB's plans | GH200 | |
| #7118, towards the intersection | [`../step_gap/`](../step_gap/README.md) | Not settled here: the perturber space near a CASSCF degeneracy (#7167)<br>No port: the counts' growth, the carried Z-vector start, the extrapolated start, which is today's step | State-specific gradients miss 1e-6 hartree/bohr from a CASSCF gap of 6.2e-5 hartree down, by up to 3.2e-4, in runs that report success; the uniform space is within 1.4e-7 at every gap to 2.4e-7; a halving of the gap adds 1 to 5 products; the carried Z-vector start saves 11 to 20 % of the products (2 % in the state-specific space at 1.6e-5), and 24 to 28 % at the L-RSB geometry's gaps of 3.5e-2 and 1.7e-2, where both spaces pass at 5.1e-8 | PSB3; the L-RSB geometry | gfx1200 (PSB3), GH200 (the L-RSB geometry); one central difference on the 3080 | |
| #7119, a Verlet trajectory | [`../step_trajectory/`](../step_trajectory/README.md) | No port: the extrapolated starts hold | 40 steps of 0.5 fs: 9 to 15 Z-vector products a column against `cold`'s 23 to 36, 4 or 5 macro iterations, 73 to 109 CASSCF J/K passes; gradients a `cold` run's within 1.3e-7 hartree/bohr; the shadow energy within 1.6 µhartree | Decapentaene | 3080 | |
| #7123, the tolerances against the drift | [`tolerances.md`](../step_trajectory/tolerances.md) | Port: `conv_tol` 1e-9, a config line<br>Keep: `response_tolerance` 1e-6<br>No port: 1e-5, which misses the 1e-6 bars, and 1e-4; `conv_tol_grad` alone<br>Not settled here: `conv_tol` 1e-7 with `conv_tol_grad` 1e-5 on another molecule | `conv_tol` 1e-9 saves the fifth macro iteration at 8 of 39 steps, about 26 J/K passes each, with the gradient's error unchanged at 9.2e-8 hartree/bohr; three trajectories drift alike within 5e-10 hartree a step; the looser pair takes 17 % fewer CASSCF J/K passes | Decapentaene | 3080 | #7426; #7431 for the ceiling |
| #7124, higher-order starts | [`predictors.md`](../step_trajectory/predictors.md) | Port: four points, with the guess's active orbitals turned to the last step's<br>No port: the five-point fits and the always-stable form | 7 to 10 of a step's 31 to 41 Z-vector products fewer in four whole steps, 1.2 to 1.7 s of about 31 s; mostly no macro iteration; 12 to 18 s of the L-RSB geometry's 734 s step (computed, not run) | Decapentaene | 3080 | #7427 |

**The rows:**

- **#7114's first lever and #7161 are one port,** #7424: #7114 computed
  it and #7161 ran it in the step. #7114's second, the fetches and drains
  beside kernels, was its "not settled here" at a ceiling of 64 s; #7162
  settled it, and its port is #7425.
- **#7424 is ported, and on a GH200 480GB it is worth almost nothing on
  decapentaene.** One run each of the carried step, old and new: 224 of
  224 batches are one gemm, the calls (68,473), syncs (9421) and plan's
  peak (5.63 GiB) are the same, the gradients within 8.3e-13 hartree/bohr
  and the coupling within 1.1e-11 relative. `shapes.py` at n = 10 reads
  9.7 to 14.4 TFLOP/s batched and 28 to 36 as one gemm, 2.4 to 3.6 times,
  much the 3080's ratio. But the 682 Gflop are 0.02 s there: 0.018 s
  computed, 0.68 → 0.66 s measured, of a 3.6 s step whose unchanged rows
  moved by 0.03 s between the two runs. So the seconds are the 3080's to
  show. HIP was not run.
- **#7425 is ported, and a GH200 480GB does not decide its saving.** One
  run each of the carried L-RSB CAS(10,10) step at an 8000 MiB cap, before
  and after, both with #7424: the same plan and peak (7.81 GiB), gradients
  within 1.1e-12 hartree/bohr, the coupling within 2.8e-11 relative. The
  walks backwards' seconds with no kernel running fall from 31.8 to 29.3,
  2.5 s where the rule computes 3.7 s from the old run's copies: 0.68 of
  it, under the 0.75 asked for. Srsi alone rose by 0.4 s. The seconds are
  the host's add, about 25 of the 31.8, and host loops the port does not
  touch moved by 7 to 10 % between the two runs, as much as the saving.
  What the traces do show: 1.1 s of the walks' copies ran beside a
  kernel, and none did before. **The 3080's step decides it:** 72.5 of 659 s,
  11.0 % ("The ports, measured", below), over the 52 to 55 computed. HIP was
  not run.
- **#7424 and #7425 were never switched apart in one build.** Both change `reverse`
  and `Streamed` in `mrpt/gpu/src/integrals.rs`. Their 61.1 s and 52 to
  55 s are each against the unchanged L-RSB step on the 3080, 113 to 116 s
  of about 735. Three builds give the walks backwards 340.1 s without either,
  272.2 with #7424 and 203.7 with both, and other changes lie between the
  first two. #7425's saving exists only where rows are streamed: a card
  that holds B's corner rows and Λ's core rows has no copy to hide.
- **#7121's port has a gate.** The product pays on a singlet, and the CI
  solvers' vectors are not singlets today. #7429 counts the sweeps under
  a preconditioner equal over a configuration first, and builds the
  product only if they grow by less than the product gains.
- **#7117's port waits on the user.** The page's verdict is port. The
  switch moves every reference made over JKFIT by up to 7e-5 hartree/bohr,
  past the step's 1e-6 bars, so #7430 carries the decision and is labelled
  for it.
- **#7123's ceiling is a fault, not a lever.** The unreduced ceiling
  follows the key (#7431), so a `response_tolerance` past 1e-6 runs; at 1e-5
  the step misses the 1e-6 bars
  ([`tolerances.md`](../step_trajectory/tolerances.md)).
- **#7116's speed lever is real and has no taker.** The walks backwards
  lose 40 % on the L-RSB geometry, but a step with a coupling cannot
  freeze its core, and the gradients move by ten times what the fit
  already costs.
- **#7118's acceptance line 1 was missed** on PSB3 in the state-specific
  space below a gap of about 7e-5 hartree. The cause is the CASSCF's
  tolerance, not the carried start, and the remedy is #7167's choice.
- **#7119 corrects the ledger's counts.** A real step takes 9 to 15
  products a column and 4 or 5 macro iterations where the ledger's
  one-atom step takes 6 to 7 and 3. A decapentaene lever counted on this
  directory's step is read against the trajectory's table.

### The ports, in order

By what is counted a step, and by what each still needs before its saving
is believed. Seconds do not transfer between cards, so each port's issue
says what a run on the target card must confirm.

| # | Port | Counted a step | Read on | Needs before it is believed | After |
|---|---|---|---|---|---|
| 1 | #7426, `conv_tol` 1e-9 in the step's configs | One macro iteration, about 26 J/K passes, at 8 of 39 steps; at all four steps scored from #7427's start (read from logs) | Decapentaene, 3080 | In the configs. On a GH200 this directory's step passes with the line, 1.5e-7 hartree/bohr and 8.2e-8 of the coupling from `cold`, and saves nothing: 3 macro iterations and 49 J/K passes with it or without. One L-RSB step against its `cold` run says how often it applies there, under that config's `conv_tol_grad` of 1e-7 | — |
| 2 | #7424, `reverse`'s batches as one gemm | 5384 of 5384 batches at three times the rate: 61.1 s of 735.7 s, 8.3 %, measured in the step | The L-RSB geometry, 3080 | Ported. The gfx1200's step, never run; an L-RSB step on the target card, whose two rates at n = 10 a GH200 gives as 10 to 14 and 28 to 36 TFLOP/s | — |
| 3 | #7425, the fetch and the drain beside the kernels | 52 to 55 s of 734 s, 7.1 to 7.5 %, computed; no byte more | The L-RSB geometry's tiles, 3080 | Ported. Measured on the 3080: 72.5 of 659 s, 11.0 % (#7762). A GH200's gave 0.68 of the rule, inside its noise; whether the target card streams any row at all | #7424 (the same code) |
| 4 | #7427, the four-point start | 7 to 10 of 31 to 41 Z-vector products; 12 to 18 s of 734 s on the L-RSB geometry (computed). Ported: 976 products against 1291 over 37 steps of a trajectory fed its own answers, on a GH200 (`docs/measured/nevpt2_gradient.md`) | Decapentaene, 3080 and GH200 | Four consecutive MD points of L-RSB, the fifth started both ways | — |
| 5 | #7428, the CI RDMs as gemms | 214 calls: 2.3 s, 8.1 %, of decapentaene's step; 3.0 s, 0.4 %, of the L-RSB geometry's (computed) | Decapentaene, the L-RSB geometry; 3080 and gfx1200 | A prototype was never built: both forms in one process on the target card, at CAS(12,12)'s determinants | — |
| 6 | #7429, a singlet's sigma over its pivots | 1.887× fewer gemm flops at CAS(12,12); a sigma 1.61× and 1.74× | Seeded singlets; 3080 and gfx1200 | Counted, go ([`averaged.md`](../sigma_split/averaged.md), GH200): the averaged diagonal takes at most 1.046× the sigmas at CAS(10,10) and 1.009× at CAS(12,12). The solvers' vectors put back in the singlets each sweep, and that cost | — |
| 7 | #7430, acCD at 1e-4 as the step's set | 18 % fewer aux functions at equal solver counts; 900 s against 1047 on the L-RSB geometry, gfx1200. On a GH200 nothing: the carried step's `execute` 38.1 s against 36.7, the derivative pass's kernels 2.7 times JKFIT's ([`../step_aux/`](../step_aux/README.md), "On a target card", #7746) | Three stand-ins, gfx1200; the L-RSB geometry, GH200 | The user's decision; one run against exact integrals, which no page made | the decision |

- **#7426 is first** because it is a line, and #7427 makes it worth more:
  with four points the last macro iteration runs for `conv_tol` alone at
  all four steps scored, 1.1 to 1.3 s each.
- **#7424 is the one measured in the step itself.** Everything below it
  is computed or read on a prototype's own loop.
- **#7431, the ceiling, is no port**: it lets a looser key run, and saves
  nothing at the step's 1e-6.
- **The ports share** `mrpt/gpu/src/integrals.rs` (#7424, #7425), the
  step's two configs here (#7426, #7430) and `docs/nevpt2_gradient.md`
  (#7426, #7427), and nothing else.

### What stayed unsettled

Each with the run that would settle it.

| From | Open | The run |
|---|---|---|
| #7118 | Whether a state-specific run near a CASSCF degeneracy warns, refuses or tightens | #7167: its bound derived from the root rotation, then PSB3's 7.8e-6 point again |
| #7116 | Frozen core in the step as it is | None today: a frozen-core QD coupling does not exist. With one, the three variants of `../step_frozen_core/` again, the coupling compared |
| #7116 | A measured pair of full L-RSB steps, frozen and not | Six runs of `frozen.py run --system lrsb` on a card that holds the plan's 43.39 GiB |
| #7120 | The shed order of `BMoCorners`, `BMoWhole`, `GammaStores` and `LambdaRest` at L-RSB's size | The L-RSB geometry on an 80 GB card at caps of 53319, 39497, 17397, 11872 and 10377 MiB, two runs each |
| #7123 | `conv_tol` 1e-7 with `conv_tol_grad` 1e-5 on another molecule: 17 % fewer CASSCF J/K passes here | One L-RSB step against its `cold` run |
| #7124 | The four-point start's saving on L-RSB, and the solvers' error fed back | #7427's own runs |
| #7114 | One walk backwards over three seeds: 33 s, 4.6 %, and 29 s, 3.4 % (computed) | A plan and one walk at three seeds: a third seed cuts each bar slot to a third, so it drains more often |
| #7114 | The rank-1 half-transform as a `gemv` on the gfx1200: about 35 s, 4.1 % (computed) | `gemv` timed at that shape on the gfx1200 |
| #7114 | Srsi's 10 × 10 sums over 684,288 rows: at most 3.0 s and 30 s | Timed as a batch over runs of rows, or as a `gemv` a column |
| #7161 | The half- and back-transforms' batches as one gemm: at most 8.2 s, 1.1 %, and 4.8 s, 0.6 % (computed) | One J/K pass timed with its readers taking a transposed output |
| #7161 | The one gemm on the gfx1200: 71 s of 850 s (computed, #7114) | #7424's step on that card |
| #7162 | How much of #7425's 72.5 s, over the 52 to 55 computed, is the kernels' up to 14 % from a card that no longer idles | The two builds' walks traced on one card |
| #7121 | The compressed product inside the Davidson and the CG | #7429's first piece |
| #7111 | The sigma's gemm at the card's 4096³ rate: 1.19× and 1.18× (computed) | Another shape of the same product timed beside the library's; none was tried |
| #7112 | A cut of 4096 columns against 16 384 | Both widths in one process on an H100, the one card seen to slow on a long k |
| #7115 | Sijrs' 100 s of host time outside any sync on the gfx1200 | Its launches counted against the queue's depth, with #7114's samples on that card |
| #7117 | acCD at 1e-4 against exact integrals, and at an intersection | #7430's conventional-ERI run on PSB3; the gap's shift of 0.3 meV read at a crossing |

Not run in the milestone at all: full L-RSB as a step, on any card, and
any stand-in on the target's card. HIP ran #7110's, #7115's, #7111's,
#7121's, #7112's, #7114's, #7117's and #7118's rows; the gfx1200 was down
for #7161, #7123 and #7124, #7116's GH200 has no HIP, and the other
pages ran CUDA alone.

## The second workstation round (milestone 153, #7709)

Milestone 153 asked whether the carried step can compute less: only what a
dynamics scheme asks of it, over smaller spaces, or with fp32 in its class
walks. This section reads the milestone's merged pages and names the
ports. Nothing new was run for it, and every number is its page's.

- **The cards.** "3080" is one RTX 3080 (10 GB, CUDA) and "gfx1200" one
  RX 9060 XT (16 GB, HIP), both on the workstation. Each row's seconds are
  its card's alone. None is compared with 120 s, and none stands in for an
  H100's or a GH200's.
- **The stand-ins** are the last round's: "decapentaene" is its
  SA2-CAS(10,10), "PSB3" its SA3-CAS(6,6), and "the L-RSB geometry"
  C24H36N+ at SA2-CAS(10,10), in cc-pVDZ over cc-pVDZ-JKFIT unless a row
  says otherwise. Full L-RSB, SA2-CAS(12,12), appears as plans and as a
  count of functions, never as a run.
- **"Of the GH200's step, computed"** is a stand-in's measured ratio applied
  to the stages of the 51.0 s step ("The measured state" above). No changed
  step was run on a GH200.

### A row an issue, second round

| Issue | Page | Verdict | Counted or measured | Stand-in | Card | Port |
|---|---|---|---|---|---|---|
| #7697, a smaller orbital set | [`../step_basis/`](../step_basis/README.md) | Port, on the user's decision: cc-pVDZ without hydrogen's p shell<br>No port: 6-31G* | 422 functions against 530 on L-RSB. The L-RSB geometry's `cold` run takes 642 s against 1040, 38 % less, at the same solver counts. The gap moves by at most 8.9 meV, the coupling by at most 2 %, and a gradient component by up to 4.4e-3 hartree/bohr, mostly the C-H and N-H stretches. 6-31G* costs the same and moves the L-RSB geometry's gap by 30 meV. Of the GH200's step, computed: 27 % | PSB3, decapentaene, the L-RSB geometry; full L-RSB's plans | gfx1200; the 3080 made plans alone | #7731 |
| #7698, what a dynamics mode asks for | [`../step_modes/`](../step_modes/README.md) | Port to the caller: one gradient and the coupling, or two gradients<br>Port to the caller, on the user's decision: one gradient alone, and a frozen core in it<br>Not settled here: a frozen core beside the coupling, which setup refuses | Off the step of the two CAS(10,10) systems: 28 to 30 % with one gradient and the coupling, 21 to 28 % with two gradients, 51 to 52 % with one gradient. A frozen core takes a further 17 to 19 % of what is left on the L-RSB geometry and 7 to 8 % on decapentaene. Of the GH200's step, computed: 18.6 to 19.8 %, 15.0 to 18.1 % and 33.5 to 35.4 % | PSB3, decapentaene, the L-RSB geometry | 3080 | #7729; #7730 for one gradient alone |
| #7699, the states' overlap across a step | [`../step_state_overlap/`](../step_state_overlap/README.md) | Port, for a scheme that needs no coupling vector<br>No port: the antisymmetric part alone, or the average of two vectors, at an intersection<br>Not settled here: a hop's direction without a vector | The coupling is 1.28 s of PSB3's 6.47 s step, 20 %, and 7.53 s of decapentaene's 27.79 s, 27 %; an overlap is 0.01 and 0.10 s on the host. Of the GH200's step, computed: 10.6 %, the coupling's own rows alone | PSB3, decapentaene | 3080, the overlap on the host | #7728 |
| #7700, the walks' gemms in fp32, on seeded blocks | [`../step_fp32_walks/`](../step_fp32_walks/README.md) | The gemms pass their bar of 1.3× on both cards, so #7701 ran them in the step | With the casts counted, the L-RSB geometry's gemms take 4.7 s against 141.1 on the 3080, 30×, and 10.4 against 141.5 on the gfx1200, 14×. The walks as a stage would be 1.96× faster (computed, 3080). Each bar is off by at most 8.3e-7 and 1.1e-6 of its norm | Seeded blocks at the shapes of decapentaene, the L-RSB geometry and full L-RSB | 3080; gfx1200 | |
| #7701, the fp32 walks in the step | [`../step_fp32_walks/`](../step_fp32_walks/README.md), "The step" | No port as it stands<br>No port on a GH200 (computed)<br>Not settled here: a run of gradients alone<br>Port, unchanged by the page: the one fp64 gemm | 128.3 s, 15.5 %, off the L-RSB geometry's `cold` run of 827.3 s, 6.0 % off decapentaene's step and 3.5 % off PSB3's, each against the one fp64 gemm. Gradients within 2.8e-7 hartree/bohr. The L-RSB geometry's coupling is off by 2.9e-6 relative, against a bar of 1e-6. On a GH200 it would save under 4.6 % of the step (computed) | PSB3, decapentaene, the L-RSB geometry | 3080 | #7424 for the one gemm, open since the last round |
| #7702, fewer virtuals: the highest canonical ones left out | [`../step_virtuals/`](../step_virtuals/README.md) | No port | Leaving out 5 % moves the gap by +19.5, +1.1 and −2.2 meV on PSB3, decapentaene and the L-RSB geometry, against a bar of 1 meV, and saves 11 % of the walks forward on the last | PSB3, decapentaene, the L-RSB geometry; the energy alone | gfx1200 | |
| #7703, fewer virtuals: the least occupied natural ones left out | [`../step_virtuals/`](../step_virtuals/README.md) | No port<br>Not settled here: a cut under 5 %, and a density that sees the classes with one virtual index | Leaving out 5 % moves the gap by +6.0, +0.8 and +2.6 meV, for the same 11 %. Of the GH200's step, computed: 2.1 %, less the response a gradient would need | The same | gfx1200 | |
| #7704, the NEVPT2 correction every k steps | [`mts.md`](../step_trajectory/mts.md) | Port at k = 2, as an option on the user's decision, for one state above a gap of 0.076 hartree; k = 3 is its upper end<br>No port: k = 4, surface hopping<br>Not settled here: L-RSB, whose geometry's gaps are under that line | A step's mean falls from 31.8 s to 26.0, 18 %, at k = 2 and to 21.4, 33 %, at k = 3. The energy swings by 74 µhartree rms at k = 2 against plain Verlet's 78, and by 113 against 84 at k = 3. The J/K passes rise at k = 2, from 216 a step to 273. Of the GH200's step, computed: 27 % and 40 %, above the gap only | Decapentaene, 40 to 42 steps of 0.5 fs; PSB3's single points | 3080 | #7732 |
| #7705, natural auxiliary functions, counted | [`../step_naf/`](../step_naf/README.md) | Under the bar of 70 %, so #7706 ran the energy<br>No port: over every orbital pair; one projection a class | At a threshold of 1e-3, over the pairs the classes read, the L-RSB geometry keeps 1336 of JKFIT's 2578 functions, 51.8 %; full L-RSB 1341. Over every pair it keeps 86.2 % | PSB3, decapentaene, the L-RSB geometry, full L-RSB | none, on the host | |
| #7706, the NEVPT2 energy over them | [`energy.md`](../step_naf/energy.md) | Port for the energy, at 1e-3 over JKFIT, off by default<br>No port: on top of acCD at 1e-4<br>Not settled here: the carried step, whose gradients need the projection's response | At 1e-3 the gap moves by at most 0.063 meV and a state by at most 0.065 mhartree, against bars of 1 and 0.1. The L-RSB geometry's walks forward and the projection take 65 % of the walks before. Of the GH200's step, computed: at most about 7 % once a gradient exists | PSB3, decapentaene, the L-RSB geometry; the energy alone | gfx1200 | #7733 |
| #7707, the Z-vector solves with the last step's Ritz vectors | [`recycled.md`](../zvector_solves/recycled.md) | No port | With images one step old, 1 to 4 of a step's 40 to 42 products fewer at four trajectory points, and 11 to 25 more on PSB3's long step, which takes 81. Making the images again costs decapentaene what it saves or more. The carried start has already taken most of it | Decapentaene, PSB3 | 3080 | |
| #7708, the CASSCF stopped early | [`early.md`](../step_trajectory/early.md) | No port, and no trajectory at a stop<br>Not settled here: `conv_tol` 1e-7 with `conv_tol_grad` 1e-5 on another molecule | One macro iteration early is off by at most 1.5e-7 hartree/bohr, but the looser tolerances of [`tolerances.md`](../step_trajectory/tolerances.md) already end there. Two early is off by up to 2.1e-6 on decapentaene and 4.0e-5 on PSB3, against 1e-6 | Decapentaene, PSB3, four points each | gfx1200 | |

**The rows:**

- **Three acceptance lines were missed,** and the pages say so.
  - #7701's L-RSB coupling, 2.9e-6 against 1e-6. It is why there is no port.
  - #7701's bar of 1e-12 for the patched step with its switch off, on PSB3:
    7.8e-12 on the gradients. Two unpatched runs there already differ by
    2.2e-12. The patched walks give the crate's bars bit for bit.
  - #7699's symmetric part, which should fall by 4 when PSB3's step is
    halved. The first point lies on an intersection of the QD states, which
    turn by about 19 degrees however short the step.
- **#7707's accuracy bar has two readings.** It passes as
  [`../step_tolerances/`](../step_tolerances/README.md) defines it. Read with
  each column's own right-hand side it is exceeded by up to 2.1 times, and
  a space of no vectors exceeds it too.
- **#7698 corrects its issue's text.** The recommended spawning mode, `Crude`,
  needs the coupling at every trajectory basis function. Its step is one
  gradient and the coupling. Only mode `Overlap` can use one gradient alone,
  or a frozen core.
- **#7698's shares may be too high for the target card.** A GH200 measured
  two gradients at 9.6 % under the joint step on the L-RSB geometry, where
  the shares above give 15.0 to 18.1 % for full L-RSB.
- **#7698's frozen core has one check missing.** On the L-RSB geometry its one
  run is the `cold` itself, so no carried gradient was compared with it there.
  On PSB3 and decapentaene that check passes.

### Which savings add up

**None of these may be added unless a page ran the levers together.** The
smaller basis, the mode, the frozen core, the auxiliary functions, the virtual
cuts and fp32 all shrink the same class walks. Each saving below is against
the unchanged step or energy, unless its row names another base.

| Lever | The L-RSB geometry's class walks | Card | Of the GH200's step, computed |
|---|---|---|---:|
| No p on hydrogen | Backwards, 365 → 215 s | gfx1200 | 27 % |
| One gradient and the coupling | Backwards, 340.6 → 194.0 s | 3080 | 18.6 to 19.8 % |
| One gradient | Backwards, 340.6 → 126.0 s | 3080 | 33.5 to 35.4 % |
| One gradient with a frozen core | Backwards, 340.6 → 76.5 s | 3080 | 36.4 to 37.3 % |
| Natural auxiliary functions at 1e-3 | Forward, 69.4 → 42.7 s, and 2.1 s for the projection; backwards not run | gfx1200 | 7.1 %, no gradient yet |
| 5 % of the virtuals left out (no port) | Forward, 69.6 → 62.2 s; backwards not run | gfx1200 | 2.1 %, no gradient yet |
| fp32 (no port) | Backwards, 274.7 → 146.4 s, from the one fp64 gemm | 3080 | under 4.6 % |

Three pairs were run together:

- **One gradient and a frozen core stack:** 438.0 s falls to 364.6 on the
  L-RSB geometry. The table's fourth row is the pair.
- **fp32 stacks on the one fp64 gemm** (#7424) on decapentaene: the walks
  backwards go from 7.17 s to 5.74 and then to 4.14.
- **The auxiliary functions do not stack on acCD at 1e-4** (#7430). From
  either set the walks forward end at 43 s and about 1340 functions.

Multiple time-stepping (#7732) was run with none of these. The coupling that
#7728 makes unnecessary is part of what #7730's step leaves out, so those two
savings overlap and are not added either.

### The ports of the second round, in order

First the three that wait on no decision, then the three that do. #7728 leads
because #7729 and #7730 need it. #7733 can start today, and is third because
it saves nothing of the carried step yet. Of the last three, #7731 needs the
decision and no other port, and #7732 is not offered for L-RSB.

| # | Port | Saves | Read on | Needs before it is believed | After |
|---|---|---|---|---|---|
| 1 | #7728, H_eff's eigenvectors written without `[nac]`, and the QD states' overlap | The coupling: 20 % of PSB3's step, 27 % of decapentaene's | PSB3, decapentaene; 3080 | A scheme that asks for no vector anywhere. The overlap timed at CAS(12,12) | #6760, #6761 |
| 2 | #7729, a dynamics backend that asks for no more than its mode needs | 28 to 30 % of the step with one gradient and the coupling, 21 to 28 % with two gradients | Decapentaene, the L-RSB geometry; 3080 | One evaluation of each kind on the target card | #6764, #7728 |
| 3 | #7733, natural auxiliary functions for the NEVPT2 energy | 35 % of the walks forward, the projection counted; nothing of the carried step yet | The L-RSB geometry, gfx1200 | One energy at CAS(12,12): a state's error is 0.065 of the 0.1 mhartree allowed, and grows with the molecule | — |
| 4 | #7731, no p shell on hydrogen | 38 % of the `cold` run | The L-RSB geometry, gfx1200 | The user's decision. The C-H bond lengths, and what the unmatched auxiliary set costs. One `cold` run over each set on the target card | the decision |
| 5 | #7730, mode `Overlap`'s step, one gradient without a coupling | 51 to 52 % of the step, more with a frozen core | Decapentaene, the L-RSB geometry; 3080 | The user's decision: on a model of pyrazine the mode's populations are about four times further from the grid's than `Crude`'s are | the decision, #7728, #7729 |
| 6 | #7732, the NEVPT2 correction every second step | 18 % of a step's mean | Decapentaene, 3080 | The user's decision. For L-RSB, a trajectory of its own: its gaps are under the 0.076 hartree tested | the decision, #7427 |

- **#7424 stays where the last round put it.** #7701 ran its one fp64 gemm
  again, and it took 1.43 s off decapentaene's walks and 0.48 s off PSB3's.
- **#7427 gains a second reader.** #7704 found that without its turn of the
  active orbitals the starts of the two kinds of step feed back on each other.
  Its prototype, `predictors.patch`, no longer applies to e30e0c360 (#7708),
  so that port starts from its page.
- **#7731 and #7430 both change a basis,** and were not run together.

### What stayed unsettled in the second round

Each with the run that would settle it.

| From | Open | The run |
|---|---|---|
| #7697 | Vibrations, barriers, where an intersection lies, CAS(12,12), and the cost of the unmatched auxiliary set | #7731's own checks for the bond lengths and the auxiliary set; the others have no run named |
| #7698 | A frozen core beside the coupling | None today: a frozen-core QD coupling would have to be written first |
| #7698 | The coupling alone, for a spawn's direction, and two couplings at three states | One run of each on decapentaene and PSB3; one plan does not give two couplings today |
| #7699 | A hop's momentum direction without a vector | None named: the overlap is a number along the step |
| #7699 | A scheme that reads the whole overlap at an intersection | A propagation across PSB3's intersection by the whole matrix |
| #7701 | fp32 walks where no coupling is asked: every gradient held 1e-6 | One L-RSB geometry run without `[nac]`, with the one gemm and with fp32 |
| #7701 | fp32 on a GH200: under 1.3× on the gemms, computed from a nominal fp32 rate | `Sgemm` timed there at the walks' shapes |
| #7702, #7703 | A cut under 5 % of the virtuals, worth under 11 % of the walks | The energy with 1 to 20 virtuals left out |
| #7703 | Natural virtuals from a density that sees the classes with one virtual index | The same runs over such a density |
| #7704 | Multiple time-stepping on L-RSB | The correction along five or more carried steps of the L-RSB geometry, then a trajectory at k = 2 |
| #7706 | Natural auxiliary functions in the carried step | Once the response is written: a gradient on decapentaene against finite differences, then a `cold` run of the L-RSB geometry |
| #7708 | `conv_tol` 1e-7 with `conv_tol_grad` 1e-5 on another molecule. On PSB3 the gradients hold, at 1.5e-7, but the coupling is off by up to 7.2e-6 of its largest component | One L-RSB step against its `cold` run |

Not run in this milestone: full L-RSB as a step or an energy, any stand-in
on a GH200 or an H100, and any trajectory but decapentaene's. HIP did not run
the rows of #7698, #7699, #7701, #7704 and #7707. CUDA did not run those of
#7702, #7703, #7706 and #7708, and made plans alone for #7697.

## The ports, measured (milestone 154, #7762)

What each port of the two rounds claimed, and what whole steps show with it
in. The steps are [`workstation.md`](workstation.md), "Milestone 154's ports, in
whole steps": 281f7f22d against 0164d200c, one run each, the RTX 3080, CUDA.
"Deca." is decapentaene's SA2-CAS(10,10), "PSB3" its SA3-CAS(6,6), "L-RSB" the
L-RSB geometry at SA2-CAS(10,10).

| `step`, s | before | after | The milestone's ports |
|---|---:|---:|---|
| PSB3 | 5.98 | 5.76 | All of it, with #7775: −3.7 % |
| Deca. | 24.11 | 23.44 | All of it, with #7775: −2.8 % |
| L-RSB | 658.67 | 584.72 | At most 1.3 s, 0.2 %; the rest is #7425's |

| Port | Claimed | Shown in a step | Card and run | Unsettled |
|---|---|---|---|---|
| A singlet's CI over its pivots and kept in the singlets: #7429, #7754 to #7756, #7758, #7759, #7787 | A sigma 1.61× at CAS(12,12), and 1.20× at CAS(10,10) in the crates; a warm Davidson at CAS(10,10) from 78 iterations to 47 | A sigma 1.23× on Deca., and **0.77× on PSB3: slower**. The sigma is 8.2, 4.3 and about 0.5 % of a step, so the step gains 2.8 %, 3.7 % and at most 0.2 %. The CI solves take a third of their time on all three | 3080, `step` and `cold`; the sigma traced on PSB3 and Deca., computed on L-RSB. The claims: the 3080's sigma, a GH200's Davidson | A step at CAS(12,12), where the sigma matters most. #7754's share of the CI solves against #7775's. Whether a small space should keep the whole product |
| No p on hydrogen, `cc-pVDZ-no-H-p`: #7731, #7757 | 38 % of L-RSB's `cold` | Deca. −21.9 %, PSB3 −13.3 % of `step`, by request only. C-H bonds up to 0.0054 Å longer | 3080, `step`; the claim and the bonds ([`../step_basis/`](../step_basis/README.md)), gfx1200 | L-RSB's `step` over it. Vibrations, barriers and intersections |
| The QD states' overlap in the coupling's place: #7728, #7760, #6760, #6761 | 27 % of Deca.'s step, 20 % of PSB3's | 25.8 and 20.2 %. The overlap itself is 0.129 and 0.011 s on the host | 3080, `step` with no `[nac]` on its own path | No step calls `qd::state_overlaps`. L-RSB's step without its coupling |
| `[nevpt2] naf_threshold = 1e-3`: #7733 | 35 % of L-RSB's walks forward, the projection counted | 37 % there; the energy step −34.6 %, Deca. −6.6, PSB3 −4.8 %. At most 0.065 mhartree and 0.062 meV. Nothing of a carried step, which refuses it | 3080, the energy alone; the claim, gfx1200 | One energy at CAS(12,12): a state's error has a third of its bar left on L-RSB. Gradients |
| `response_tolerance` past 1e-6: #7431 | No saving: what a looser key costs | Nothing to run: a page | — | — |

Two ports of the first round are in "after" too, and outside the milestone:

| Port | Claimed | Shown in a step | Card and run | Unsettled |
|---|---|---|---|---|
| #7425, the fetch and the drain beside the kernels | 52 to 55 s of L-RSB's 734 | **72.5 s of 659, 11.0 %**: the walks backwards 272.2 → 203.7 s, forward 53.6 → 49.6 s. Nothing on Deca. and PSB3, which stream almost nothing | 3080, `step`; `cold` falls by 71.3 s | Why it beats the rule. The gfx1200 |
| #7427, the start over up to four points | 7 to 10 of 31 to 41 Z-vector products | Not exercised: these paths carry two points, whose start is unchanged | A GH200's trajectory of Deca. (`docs/measured/nevpt2_gradient.md`): 976 products against 1291 | Four consecutive points of L-RSB |

- **These savings are not added.** The smaller set, the step without its
  coupling and the threshold were each run alone against the same "after".
- **The sigma's port is for CAS(12,12),** whose step was planned here and not
  run. There it also frees 0.12 GiB of an 8000 MiB plan, which holds 107 more
  of B's AO rows with it.
- **HIP ran none of these steps.**

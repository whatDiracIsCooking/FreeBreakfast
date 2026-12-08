# Rust rebuild: programming model

We design a feature as a DAG of steps before we write it as code. A node is
a step: one config table, the `Output` it owns, its `mem_budget` and its
`run`. An edge is an `Output` one step produces and another reads. The
executor runs the DAG twice, once to budget and once to compute; the steps
only compute.

The model is not new to this tree. The C++ pipeline is already an instance of
it, in its most restricted form, and the first section says exactly which
restrictions the Rust rebuild lifts. The rest of the document is the
contract: what a step declares, what the MainBus and the `EriManager` hold,
the threads a run has and the capabilities a crate may hold.

## The pipeline is already an instance

A C++ pipeline step declares its memory footprint as a formula in the plan's
dimensions, `footprint(dims)`. The plan fold, `then` over the steps in plan
order with `drop` for what each one frees, finds the peak and the step that
reaches it, and `check_plan` refuses the plan against the `[memory]` caps
before the first step runs
(`cpp-final:src/pipeline/footprint/README.md`).
Steps run one at a time, on one device.

Two things are fixed there that the model leaves free:

- **The schedule is a list.** The plan order is the config's order. Formally
  the steps are a DAG: the overlap and the core Hamiltonian share no edge,
  and either may run first. A step is itself a sub-DAG, and some of those are
  replayed: the RHF step runs one iteration's DAG until convergence.
- **The placement is one device.** Every step runs on the one card the plan
  was given.

The rebuild keeps the contract and relaxes both: the list becomes a DAG, and
the device becomes a node's GPUs. A step's GPUs are fixed before budget
mode, so the first job on one GPU is not running steps in parallel but
fitting the budget ([`memory.md`](memory.md), "The budget"); parallelism is
whatever room the DAG leaves.

## Steps on rustflow

The layer is `fb-core-gpu`'s `flow` module, over its `budget` and `device`;
its streams, locks and handles are [`gpu_layer.md`](gpu_layer.md)'s, "The runtime".

**A step is one config table, one slot, `mem_budget` and `run`.** A
`Step` is a unit struct named by value. Its `Output` is what outlives its
`run`, behind a lock used plainly: the owner writes, a reader reads. Its
`mem_budget` allocates the `Output` through a `Budget`, declares its
scratch and the locks its `run` takes, and reads only what setup filled
([`memory.md`](memory.md), "The budget"). Its `run` is handed the
`Output`, a `View`, the guards the wrapper took (`Held`), its streams
(`StepStreams`) and its scratch (`Lease`), and no `Budget` and no bus.

**A step has a name, an optional table under that name, and its files;
it runs or it loads.** This refines the sentence above
([`step_files.md`](step_files.md), "The idea"). The table is named as the step is, the name stdout and
`timing.json` print, and none is required. A step's fixed set of files
determines its `Output`: on `load` its `run` reads them from the run's
`input` directory and fills the same buffers its work fills, skipping the
work; on `write` it writes them into `output` at its own end. Either way
it finishes with its `Output` filled for every reader and the files it
writes complete. Every step implements both, the trait holding it, and
neither changes the plan, nor its `mem_budget` but the ERI's, whose host
slab is whole with `[eri] write` or `load` ("The EriManager").

**The declaration is the edge.** A step names the steps it reads as a
tuple, `Step::Reads`. The builder makes the DAG's edges from those tuples
and nothing else, and `View::read` compiles only for a step in the
reader's tuple, so a read with no edge behind it does not build. A step
the config does not ask for is not in the DAG, and `Dag::build` refuses a
step that reads one, naming both, before anything is budgeted; so is a
step added twice, and a cycle.

**One graph, two modes.** `Plan::budget` runs every step's `mem_budget`
over the DAG's edges on rustflow's `Executor`, then one final node,
`Ledger::finish` ([`memory.md`](memory.md), "The final node").
`Plan::execute` runs every `run` over the same edges, allocates nothing
budgeted, and may be called again: a replay writes into the same buffers
and the same scratch regions. A step's inner work is plain code inside its
`run`: rustflow schedules the outer graph and nothing inside a step.

**The locks are rustflow semaphores on the step's task.** Each lock a
step's `mem_budget` declared (the GPUs' and the managers') is a semaphore
of one, and the step's task names its semaphores: it takes them all or
none, in rank order (`LockId`'s derived order: every manager, then the
GPUs by index), before its body, and gives them back after it, which is
after the wrapper's step-end sync, never before. The executor parks a step
whose lock is held, so no worker waits on a lock, and no worker runs a
step below a lock it holds. **The lock level is the step's:** a task
inside a step takes no lock, and a graph a step runs by corun, a
manager's per-GPU work among them, runs under the locks its step holds.
The budget's packer counts on it: steps under one manager's lock never
run at once, so their scratch may share bytes ([`memory.md`](memory.md),
"Step scratch"). **No blocking GPU mutex in a step that waits by corun:**
a worker that waits by corun may run another ready task on its own stack,
and were that task to block on a mutex held further down the same stack,
the thread would never return; with the locks as semaphores no task
blocks on one.

`Mutex<GpuResources>` stays, for the `&mut` access a GPU's handles need,
and is never contended: the semaphore is what orders steps. The wrapper's
take of a lock is a `try_lock`, and a take that finds it held is a hole in
the semaphores, counted on the run's `Locks` (`contended_takes`, zero) and
logged before it blocks as a plain lock would.

**The wrapper.** Every `run` is entered and left by one function a step
cannot skip, inside its task's semaphores:

1. Make the step's device current: gpu0's for a GPU step, and each thread
   of a fan-out makes its own GPU's current.
2. Take the locks its `mem_budget` declared, in rank order, each
   uncontended, and bind a GPU's handle workspace the first time its lock
   is taken.
3. In the ledger's NaN mode, fill the lease: its host regions, and its
   device regions on the step's first stream on each GPU, that stream
   joined into the GPU's stream when the step holds its lock and the
   step's other streams forked from it, with no host wait. A fill that
   fails is synchronized as in step 5 and the locks released before its
   error returns, so the lock's next holder finds nothing in flight.
4. Call `run` with the held guards.
5. Join every stream the step has on a GPU into that GPU's stream when
   the step holds it, else into the step's first stream there, and
   synchronize that one stream: one host wait per GPU, failed or not.
6. Release the locks; the task then gives back their semaphores.

A step's streams are `ForkStream`s ([`gpu_layer.md`](gpu_layer.md), "The
runtime"), so its `run` orders them against each other and the
GPU's stream with the same fork and join.

So a finished node is finished device work, and the edges order
everything between steps with no event between them. Each execute
records every step's acquisitions in its `StepTime`: the locks in the
order taken, and when it held them all and when it began to release them.
A step waits for a lock before its body begins, so a wait, or an overlap,
is read off two steps' `began`, `held`, `released` and `ended`. **Nothing takes a
lock inside `run`:** a step reaches a GPU's handles only through the
guards in its `Held`, and `Locks` gives no path to a `Mutex`; its one
locking method, `query`, takes a `Budget`, which only `mem_budget` holds.
A step that declares a GPU's lock it does not run on is refused in budget
mode.

**A failed step fails its successors and nothing else.** The wrapper
keeps a failed flag per node; a node with a failed predecessor is skipped
and flagged in turn, and the plan returns the first failure in its one
topological order, the others on its context
([`diagnostics.md`](diagnostics.md), "One worker fails").

### The MainBus and its steps

`fb-steps` is the run's bus and its steps, in one crate so the bus names
every step's `Output` with no dependency cycle; the method code a step calls
stays in its module's crate.

- **The config is one table per step, and its tables are the request**
  ([`step.tmp.md`](step.tmp.md), "Tables"). `[molecule]` and `[basis]`
  are the system; a method table, `[scf]` or `[mp2]`, requests its
  method's energy, the top of the chain they form the run's method;
  `[scf.localization]` the localization of the SCF's occupied orbitals and
  `[scf.stability]` the SCF's stability check, under any run's method;
  `[gradient]`, `[hessian]`, `[cubic]` and `[multipoles]` the property of
  the run's method, `[multipoles]` under `[mp2]` the MP2 relaxed density's
  moments too: there the plan holds the same step, name, table, file and
  slot, as a second type whose `Reads` adds `mp2_response`, since a step's
  reads are its type's ("Steps on rustflow"); `[resources]` the GPUs, the
  executor's width and the caps. The plan is the requests' closure over
  `Reads`, so the chain to the SCF needs no table of its own; `[eri]` is
  required where the ERI is planned, its `aux_basis` having no default.
  With no method table every table present is a request: `[overlap]`
  alone is the overlap's run.
  A relative path a key names (`[molecule] xyz`, and a
  `[basis] name` or `[eri] aux_basis` that is not a compiled-in set's
  name) is read against the config file's directory, never the working
  directory; a compiled-in name is passed on unchanged, and so is
  `[eri] aux_basis = "acCD"`, which is no file: setup generates that aux
  basis from the orbital one, element by element, through `fb-stamps`'
  acCD generator at its defaults, the one that wrote the compiled-in
  `*-acCD-6-6` sets. The top-level
  `input` and `output` are read the same way: `output`, default
  `fbf_output`, is the directory the run writes into, refused at setup if
  it exists or is `input`, and made only once setup and budget mode have
  succeeded; `input`, which must be a directory, is where a loading step
  will read from. Every step may have a table named as it is, holding
  `load` and `write` (a step's own options too, for the tables above), a
  table for a step the plan does not hold refused at its line and a
  spelled table planning nothing. A step acts on `load` and `write` once
  its issue names its files, the overlap and the guess so far
  ([`step_files.md`](step_files.md), "Config").
- **There is no `calculation` key**: one is refused by name at its line,
  the message naming the tables that replace its value. A table names no
  step, a table for a step the plan does not hold, a property the run's
  method does not implement and a property with no method table are each
  refused at the table's line (`InvalidConfig`;
  [`step.tmp.md`](step.tmp.md), "The four rules"). Setup
  checks each optional table set, at one point, before anything is
  allocated: a value of `[guess]`, `[eri]`, `[scf]` or `[scf.localization]`
  out of range, or `[gradient]` beside an open shell, is
  refused naming the key, the file and the table's line. The
  `free-breakfast` binary is `fb-steps`' own: a config through `run`, its
  record written by `Run::write` and each step's files by the step, its
  `main` the one boundary
  ([`diagnostics.md`](diagnostics.md), "The one boundary"). Its command
  line is the config's path and `--budget-only`, a mode of invocation (a
  dry budget: no buffer allocated, nothing run and nothing written to disk,
  the table printed to stdout, on the cards the config names where a card
  is visible), and nothing else:
  every option of a run is a key of the config, with one name and
  no override, so the config is the full record of a run. Any other
  argument is refused with the usage line (`InvalidConfig`).
- **`[guess]` chooses the guess's density, the SAD density when absent.**
  `load = true` reads `guess.npy`, a float64 `n_ao × n_ao` D, from
  `input` into the guess's staging in place of the SAD stamps, so its
  budget is the SAD guess's; an external density is loaded the same way,
  named `guess.npy`. Setup refuses `load = true` beside a spelled `type`
  (`InvalidConfig`, at the table's line), and a missing or wrong-shaped
  file as every step's load ([`step_files.md`](step_files.md), "The
  guess's paths").
- **`[molecule]` sets the charge and the multiplicity, and setup counts
  the occupations.** `charge` (default 0) and `multiplicity` (default 1)
  give `Dims`' `n_alpha` and `n_beta`, `n_alpha - n_beta = multiplicity -
  1`, `n_beta` also the doubly occupied. A multiplicity the
  electron count cannot have is refused `InvalidConfig`, naming the key,
  the file and the line ([`documentation.md`](documentation.md),
  "Configuration: the reference is emitted from the type"); an open
  shell, `n_alpha > n_beta`, runs ROHF in the SCF. A `mem_budget` over
  the AO space reads the occupations only for whether the shell is open
  (the SCF's open-shell scratch, the J/K pass's second density), so its
  budget for a closed-shell ion is the neutral's. A step whose arrays span
  the occupied space, the localization, sizes them by its blocks of C's
  columns, `[0, n_beta)` and `[n_beta, n_alpha)`: an n_ao bound would cost
  it `(n_ao / n_occ)²`, 22 times at gly10, in its population tensor.
- **Setup is the unbudgeted host phase, and it counts.**
  `MainBus::setup` reads the geometry and both bases, fills `Dims` by a
  walk over the shells that builds no array (`for_each_pair`), makes each
  GPU's `GpuResources` before it reads the device caps, and returns the bus.
  Every `mem_budget` is then a function of `Dims`, the step's options and
  the caps, so a dry budget, with no device behind it, prints exact lengths:
  only a solver's work buffer, which needs a live handle to query, is
  counted as zero. A GPU's lock is declared and checked in a dry budget too,
  against the plan's GPUs rather than the devices behind them; a
  host-backed plan refuses to run a step that takes one.
- **A host step builds on the host and uploads.** S, H = T + V, (P|Q) and
  the SAD density are built on rayon's threads ("CPU workers"), or a
  loaded guess read from its file, written
  into the step's pinned scratch and uploaded on the step's own stream,
  S, H and (P|Q) as their packed lower triangles, half the bytes, into
  each GPU's device scratch, from which `fb_integrals_sys::unpack_lower`
  writes the square on the same stream, so no host unpack is on the path;
  each copy's `Pending` dropped, since the staging is a tenant of the
  lease and the wrapper's step-end sync covers the copy. A copy's
  `Pending` holds its host end until its wait, and each later GPU's copy
  of the same host end joins it (`Pending::and_upload`), so a step that
  uploads to every GPU stages once. A host step takes no lock and runs beside the GPU work.
- **A library step takes its GPU's lock and enqueues on the guard's
  stream.** The orthogonalizer, X = S^(-1/2), runs syevd, the inverse
  square root, a `dgmm` and a `gemm` on gpu0's guarded stream, with no
  event, its eigenvectors and work buffer in its device scratch; it reads
  the solver's flag on the host after its last enqueue
  ([`gpu_layer.md`](gpu_layer.md), "The runtime").
- **The SCF is one all-GPU step whose loop is plain code in `run`.** The
  loop is its own crate's, `fb-scf` at `scf/gpu`, and `ScfStep` a thin
  wrapper over it, as `CoreHamiltonianStep` is over `fb-integrals-host`:
  the crate takes gpu0's device buffers (S, H, X, the guess's density or
  orbitals), the run's GPU guards, the step's scratch at its own layout
  (`fb_scf::layout`, whose bytes the step's `mem_budget` declares), a
  plain `fb_scf::Options` and the J/K pass as a function, and knows
  nothing of the bus, the config or another step; the step keeps its
  table, its `Output`, its files, their load and the replay. Each
  iteration is the `EriManager`'s `build_jk` over a factor of the carried
  density (its occupied orbitals, or on a fresh run's first pass the
  guess's eigen-factor above a floor), F, the energy,
  the residual, the DIIS step and the Roothaan step, on gpu0's guarded
  stream in its scratch; the turn's scalars are read on the host through
  their downloads' joined `Pending` once, after the turn's last enqueue. An open
  shell's iteration is ROHF's: one J/K pass over its alpha and beta
  factors, the spin Fock matrices, and the Roothaan effective Fock matrix
  in place of F, on which the residual, the DIIS step and the Roothaan
  step are the closed shell's; its scratch follows the closed shell's in
  the one layout, and its `Output` adds the effective Fock matrix, the
  occupation classes C's columns `[0, n_beta)` and `[n_beta, n_alpha)`.
  `fb_steps::run`
  is setup, budget mode and execute mode over the run's one executor, and
  `Run::replay` execute mode again in the same buffers: the SCF's orbitals
  carry over in its `Output`, nothing in scratch does.
- **`[scf] accelerator = "ediis+cdiis"` blends EDIIS into the DIIS
  step.** Off by default (`"cdiis"`, Pulay's alone), RHF and ROHF. The
  DIIS ring gains an
  energy half on gpu0, beside each `(F, e)` pair the density F was built
  from and its electronic energy, and the `tr(FᵢDⱼ)` matrix, one row and
  column a turn; `fb_recipes::diis::ediis_solve`, one block after the bordered
  CDIIS solve, minimises the closed shell's model energy
  `E(c) = Σ cᵢEᵢ − ¼ Σ cᵢcⱼ tr[(Fᵢ−Fⱼ)(Dᵢ−Dⱼ)]` (`D = 2CCᵀ`,
  `E = ½ tr D(H+F)`; exact for RHF at `D̃ = Σ cᵢDᵢ`) over the simplex
  by enumerating its faces, then blends by the turn's Frobenius `‖e‖`:
  EDIIS's above `[scf] ediis_above` (1), CDIIS's below
  `[scf] cdiis_below` (1e-5), `w c^E + (1 − w) c^C` at
  `w = ‖e‖ / ediis_above` between (Garza and Scuseria 2012, whose 1e-1
  and 1e-4 are on the largest element; the Frobenius norm exceeds it by
  up to `n_ao`). The two defaults are the sweep's choice below: of nine
  pairs, `cdiis_below` 1e-5 to 1e-3 by `ediis_above` 1e-2 to 1, every
  one reaches the same solution on every hard case, and this pair takes
  the fewest J/K passes over them. The SAD
  guess's pair leaves the history after the first turn (its energy is no
  upper bound), the history is at most 16 (`2^m − 1` faces), and the new
  state is counted only with the option on. Water and benzene from SAD
  converge to the default loop's energy in 11 and 11 turns against 11
  (GH200, `ediis_converges_to_the_default_loops_energy`), and gly10 in 20
  against 19. The case it is for:
  F2 stretched to 3.0 Å, where the default loop converges in 15 turns to
  an RHF solution 24 mEh above the one the option reaches in 10
  (`ediis_finds_stretched_f2s_lower_solution`). Ethylene at #865's MECI
  geometry takes 52 turns, as the default loop does; at the papers'
  thresholds it took 61, a difference made in the loop's tail, where the
  blend is CDIIS's: both loops stall at `‖e‖ ≈ 1.3e-6`, 1.5e-7 Eh above
  the minimum along a soft mode (the orbital Hessian's lowest eigenvalue
  3.4e-6 Eh), until the DIIS subspace turns singular and restarts, and
  then wander 30 to 40 turns with `‖e‖` up to 6e-3, where the EDIIS
  weight is at most 0.06. Over the sweep's nine pairs ethylene takes 52
  to 67 turns with no trend in either threshold: the count is the
  wander's, not the blend's.
  At an open shell the ROHF loop extrapolates the Roothaan effective
  Fock matrix, which is no gradient of the energy, so the energy half
  keeps each build's spin densities and UHF-like spin Fock matrices
  `Fσ = H + J − K(Dσ)` instead, and the one EDIIS solve minimises
  `E(c) = Σ cᵢEᵢ − ¼ Σ cᵢcⱼ tr[(Fαᵢ−Fαⱼ)(Dαᵢ−Dαⱼ) + (Fβᵢ−Fβⱼ)(Dβᵢ−Dβⱼ)]`,
  exact at `(Σ cᵢDαᵢ, Σ cᵢDβᵢ)` since the energy is quadratic in the two
  spin densities with gradient `(Fα, Fβ)`; the blended coefficients
  extrapolate the Roothaan matrices, as CDIIS's do. Its half is
  `4 cap × n²` doubles.
- **`[scf] algorithm = "gdm"` or `"diis+gdm"` minimises the energy
  directly.** Off by default (`"diis"`, the loop unchanged), RHF only.
  `"diis+gdm"` runs DIIS turns, of `accelerator`'s flavour, until the
  residual's Frobenius `‖e‖` is under `[scf] switch_below` (1e-2) or for
  `[scf] max_diis_iterations` turns (50), then geometric direct
  minimisation (Van Voorhis and Head-Gordon 2002) to convergence, never
  back; `"gdm"` switches after the guess's Roothaan step. The variables
  are the occupied-virtual rotation κ about the reference orbitals,
  `C = C_ref exp(K)`, formed exactly on gpu0 from one `n_occ` syevd of
  κᵀκ, a series in its eigenvalues and gemms (`fb-orbital-opt`'s `gdm::rotate`,
  which the instability's follow and TRAH reuse with the line search and
  the hand-off's two keys). A GDM turn is one J/K pass at C, F, its
  energy and residual as a DIIS turn's, then F's occupied and virtual
  blocks diagonalised: the pseudo-canonical orbitals, the gradient
  `4 F_ai` in them, and the L-BFGS initial inverse Hessian
  `1 / 4(ε_a − ε_i)`, formed on gpu0 from those energies, a pair under
  the CPHF's floor given 0. The history (8 pairs) lives on gpu0 and is
  carried into each new frame there, `U_vᵀ X U_o`, with the trial's new
  pair; the turn's one host read takes it with the energy, and the host
  finds the line search's decision, the two-loop recursion's
  coefficients and the cap on those copies, after which gpu0 forms the
  step from its own vectors, each coefficient a host scalar of a `geam`:
  nothing is uploaded and nothing else waits. The line search backtracks on
  `½ tr D (H + F)`: a trial more than the pass's rounding (`n_ao ε |E|`)
  above its reference is rejected and its step shortened, each trial one
  J/K pass, and a step's largest rotation is at most 0.5 rad. The
  convergence tests are the loop's, `|ΔE|` against the last accepted
  turn's energy, and the converged orbitals are published from F as
  built, as DIIS's. GDM turns are fp64: `"gdm"` is refused beside
  `[eri] fp32_copy`, and `"diis+gdm"`'s switch ends the fp32 passes. Its
  state, two `n²` orbital sets, the rotations and the ring of 18
  `n_vir × n_occ` matrices with their pinned ends, is counted only with
  the option on. On the GH200, cc-pVDZ over cc-pVDZ-JKFIT from SAD: water
  converges in 13 turns under either against the default's 11, benzene in
  12 against 11 (`gdm_converges_to_the_default_loops_energy`); ethylene
  at #865's MECI geometry in 37 under `"diis+gdm"` against the default's
  52, and F2 at 3.0 Å in 17
  (`diis_then_gdm_converges_at_meci_ethylene_and_stretched_f2`).
- **`[scf] algorithm = "trah"` or `"diis+trah"` is the trust-region
  augmented Hessian** (Helmich-Paris, J. Chem. Phys. 154, 164104
  (2021)) in GDM's place, after the same hand-off (`"diis+trah"`'s by
  `switch_below` and `max_diis_iterations`), RHF only, over the fitted
  ERI. A macro-iteration at a reference, GDM's pseudo-canonical orbitals
  of its Fock build, finds the lowest eigenpair `(μ, (v₀, v))` of the
  augmented Hessian `[[0, fᵀ], [f, M]]`, `f = F_ai` (the gradient `4 f`)
  and M `fb_scf::OrbitalHessian` there (the Hessian in κ `4M`), by the
  stability check's Davidson, its operator one J/K pass a column plus the
  gradient's row and column, preconditioned by `[1, (ε_a − ε_i)⁻¹]`, to a
  residual of a tenth of the turn's `‖e‖` in at most 16 products (the
  micro-iterations; at the cap the last Ritz pair's step). The step
  `x = v / v₀` is the Newton step level-shifted by μ, and when it is past
  the trust radius h the shift is searched inside the Davidson's
  subspace, as the paper does: the gradient scaled by α in the augmented
  Hessian, `[[0, α fᵀ], [α f, M]]`, projected onto the subspace from the
  Davidson's G and its vectors' head row (`fb_recipes::davidson`'s
  `Eigensolver::projected`, one read after it, `read_projected`), and α bisected on the host until
  `‖x‖ = h`; the step is the Ritz vector at that α, formed on gpu0 by
  host scalars, and the model's change is the subspace's, with no
  further product (on every hard case below, the same macro-iterations
  and J/K passes as the α = 1 step scaled into the radius, #2499). The
  trial, `C_ref exp(K)` by GDM's rotation, is one J/K pass: one rising
  above the reference by more than the pass's rounding is rejected and
  the step searched again in the same subspace at 0.7 of its length; an
  accepted one moves h by the ratio of the actual to the predicted change (0.7 of the step under 0.25, 1.2
  times above 0.75, at most 1 rad; 0.4 at first) and is the next
  reference. Its constants are constants, not keys. A trial keeps the
  turn's one host read; a macro-iteration adds the Davidson's one an
  iteration, one more of its projected problem, and nothing else. fp64: `"trah"`
  is refused beside `[eri] fp32_copy`, `"diis+trah"`'s switch ends the
  fp32 passes, and both beside `[eri] mode = "conventional"`. Its state,
  GDM's and the Davidson's at one root over `n_vir n_occ + 1` with the
  product's left factor and sum, is counted only with the option on.
  `scf.json` records its `macro_iterations` and every run's `jk_passes`.
  On the GH200, cc-pVDZ over cc-pVDZ-JKFIT from SAD
  (`trah_converges_to_the_default_loops_energy`): water in 10 Fock
  builds, 8 macro-iterations and 33 J/K passes under `"trah"` (12, 6 and
  28 under `"diis+trah"`) against the default's 11 builds; benzene in 9,
  7 and 27 (11, 5 and 23) against 11. Ethylene at #865's MECI geometry
  converges under `"trah"` in 30 builds, 21 macro-iterations and 118
  passes, and F2 at 3.0 Å in 10, 8 and 27 to the lower solution, whose
  orbital Hessian has no negative eigenvalue
  (`trah_reaches_a_minimum_at_meci_ethylene_and_stretched_f2`).
- **`[scf] follow_instability` follows an internal instability to the
  lower solution.** Off by default (the loop unchanged), RHF only, over
  the fitted ERI. A converged loop publishes its orbitals on gpu0 and
  finds the lowest eigenpairs of the orbital Hessian M there by the
  stability check's Davidson over `fb_scf::OrbitalHessian`'s product, at
  one root, its eigenvector the one followed, and `[scf.stability]`'s
  `tolerance` and `max_iterations` (their
  defaults with no table; `fb-orbital-opt`'s `follow::Follower::lowest`, the
  hook a second-order loop calls for M's lowest pairs, handed M as an
  `fb_recipes::LinearOperator`, its diagonal's inverse and a start). A lowest
  eigenvalue λ under `−tolerance` is followed: the orbitals are rotated
  along its eigenvector x by GDM's exact rotation, `C = C_conv exp(t
  K(x))`, one J/K pass a trial, and GDM's backtracking line search runs
  in `u = t²`, where the energy at a stationary point is the quadratic
  `E₀ + 2λ t² u` to second order (the energy's Hessian in κ is `4M`),
  from `t` at GDM's 0.5 rad: a trial lower than the converged energy by
  more than the pass's rounding is kept and the step doubled while the
  energy falls (to π/2), any other shortened by the quadratic's minimum.
  From the lowest trial the loop resumes by GDM, its history reset,
  whatever `[scf] algorithm`: an energy descent cannot climb back to the
  saddle point it left, and DIIS does (F2 at 3.0 Å falls 6 mEh under the
  saddle point's energy by DIIS, then climbs back to it). At most three
  follows; a line search that finds nothing lower (the loop then resumes
  by `[scf] algorithm` from the converged orbitals), or a follow whose
  converged energy is not lower by more than `energy_tolerance`, ends
  them. Each follow, its eigenvalue and its energy drop are logged
  and written to `scf.json`'s `follows`. A Davidson that does not
  converge (its cap or its stagnation) never ends a converged SCF in an
  error: the follow is skipped with a warning, the converged solution is
  published, its stability unchecked, and `scf.json`'s
  `follow_unconverged` says so. Its state, the Davidson's
  vectors, the product's left factors and sums at the pass's width and
  GDM's rotation tenants, is counted only with the option on. On the
  GH200, cc-pVDZ over cc-pVDZ-JKFIT, F2 at 3.0 Å from SAD under the
  default accelerator reaches `"ediis+cdiis"`'s solution
  (`following_stretched_f2s_instability_reaches_ediiss_energy`), and
  water makes no follow (`water_with_the_follow_makes_none`).
- **Which path for which case.** `tools/scf_hard_cases.py` runs every
  path over the hard cases through the release binary, cc-pVDZ over
  cc-pVDZ-JKFIT from SAD, every other key at its default and `[scf.stability]`
  after the SCF, and prints the table below (one GH200, CUDA; wall times
  are this card's, the loop's from the guess's factor to convergence).
  Turns are Fock builds; TRAH's macro-iterations and the follows are in
  brackets, and the J/K passes count every product (a follow's and TRAH's
  Davidson included). The cases: `tests/data`'s water, benzene, gly10,
  F2, N2 and C2 stretched to 3.0 Å, and ethylene at #865's MECI geometry.

  | case | path | turns | J/K passes | SCF s | E (Eh) | lowest λ |
  |---|---|---|---|---|---|---|
  | water | cdiis | 11 | 11 | 0.01 | -76.026751141 | +3.50e-01 stable |
  | water | ediis+cdiis | 11 | 11 | 0.07 | -76.026751141 | +3.50e-01 stable |
  | water | gdm | 13 | 13 | 0.02 | -76.026751141 | +3.50e-01 stable |
  | water | diis+gdm | 13 | 13 | 0.02 | -76.026751141 | +3.50e-01 stable |
  | water | trah | 10 (8 macro) | 33 | 0.03 | -76.026751141 | +3.50e-01 stable |
  | water | diis+trah | 12 (6 macro) | 28 | 0.02 | -76.026751141 | +3.50e-01 stable |
  | water | cdiis+follow | 11 | 47 | 0.02 | -76.026751141 | +3.50e-01 stable |
  | benzene | cdiis | 11 | 11 | 0.03 | -230.721729271 | +1.74e-01 stable |
  | benzene | ediis+cdiis | 11 | 11 | 0.10 | -230.721729271 | +1.74e-01 stable |
  | benzene | gdm | 12 | 12 | 0.04 | -230.721729271 | +1.74e-01 stable |
  | benzene | diis+gdm | 12 | 12 | 0.04 | -230.721729271 | +1.74e-01 stable |
  | benzene | trah | 9 (7 macro) | 27 | 0.05 | -230.721729271 | +1.74e-01 stable |
  | benzene | diis+trah | 11 (5 macro) | 23 | 0.05 | -230.721729271 | +1.74e-01 stable |
  | benzene | cdiis+follow | 11 | 47 | 0.05 | -230.721729271 | +1.74e-01 stable |
  | gly10 | cdiis | 19 | 19 | 1.81 | -2144.284111689 | +2.42e-01 stable |
  | gly10 | ediis+cdiis | 20 | 20 | 1.97 | -2144.284111689 | +2.42e-01 stable |
  | gly10 | gdm | 18 | 18 | 3.78 | -2144.284111689 | +2.42e-01 stable |
  | gly10 | diis+gdm | 19 | 19 | 1.88 | -2144.284111689 | +2.42e-01 stable |
  | gly10 | trah | 14 (12 macro) | 49 | 5.49 | -2144.284111689 | +2.42e-01 stable |
  | gly10 | diis+trah | 16 (7 macro) | 37 | 4.27 | -2144.284111689 | +2.42e-01 stable |
  | gly10 | cdiis+follow | 19 | 271 | 44.29 | -2144.284111689 | +2.42e-01 stable |
  | f2 | cdiis | 15 | 15 | 0.02 | -198.380349697 | -1.16e-02 unstable |
  | f2 | ediis+cdiis | 10 | 10 | 0.11 | -198.404167576 | +1.19e-02 stable |
  | f2 | gdm | 10 | 10 | 0.02 | -198.404167576 | +1.19e-02 stable |
  | f2 | diis+gdm | 17 | 17 | 0.02 | -198.380349697 | -1.16e-02 unstable |
  | f2 | trah | 10 (8 macro) | 27 | 0.05 | -198.404167576 | +1.19e-02 stable |
  | f2 | diis+trah | 15 (5 macro) | 28 | 0.07 | -198.380349697 | -1.16e-02 unstable |
  | f2 | cdiis+follow | 45 (1 follow) | 93 | 0.05 | -198.404167576 | +1.19e-02 stable |
  | ethylene | cdiis | 52 | 52 | 0.06 | -77.867545824 | +3.44e-06 stable |
  | ethylene | ediis+cdiis | 52 | 52 | 0.17 | -77.867545824 | +3.44e-06 stable |
  | ethylene | gdm | 37 | 37 | 0.07 | -77.867545824 | +3.44e-06 stable |
  | ethylene | diis+gdm | 37 | 37 | 0.10 | -77.867545824 | +3.44e-06 stable |
  | ethylene | trah | 30 (21 macro) | 118 | 0.08 | -77.867545824 | +3.44e-06 stable |
  | ethylene | diis+trah | 32 (19 macro) | 114 | 0.08 | -77.867545824 | +3.44e-06 stable |
  | ethylene | cdiis+follow | 52 | 84 | 0.07 | -77.867545824 | +3.44e-06 stable |
  | n2 | cdiis | 11 | 11 | 0.01 | -107.994041490 | -3.12e-01 unstable |
  | n2 | ediis+cdiis | 11 | 11 | 0.08 | -107.994041490 | -3.12e-01 unstable |
  | n2 | gdm | 13 | 13 | 0.02 | -107.994041490 | -3.12e-01 unstable |
  | n2 | diis+gdm | 12 | 12 | 0.02 | -107.994041490 | -3.12e-01 unstable |
  | n2 | trah | 9 (7 macro) | 29 | 0.04 | -107.994041490 | -3.12e-01 unstable |
  | n2 | diis+trah | 11 (5 macro) | 24 | 0.13 | -107.994041490 | -3.12e-01 unstable |
  | n2 | cdiis+follow | 25 (1 follow) | 104 | 0.05 | -108.310026029 | +1.08e-10 stable |
  | c2 | cdiis | 10 | 10 | 0.01 | -75.054252564 | -1.69e-01 unstable |
  | c2 | ediis+cdiis | 9 | 9 | 0.07 | -75.054252564 | -1.69e-01 unstable |
  | c2 | gdm | 10 | 10 | 0.02 | -75.054252564 | -1.69e-01 unstable |
  | c2 | diis+gdm | 10 | 10 | 0.02 | -75.054252564 | -1.69e-01 unstable |
  | c2 | trah | 9 (7 macro) | 26 | 0.02 | -75.054252564 | -1.69e-01 unstable |
  | c2 | diis+trah | 10 (4 macro) | 19 | 0.02 | -75.054252564 | -1.69e-01 unstable |
  | c2 | cdiis+follow | 59 (2 follows) | 143 | 0.07 | -75.198574425 | +7.30e-10 stable |

  What it recommends, the defaults unchanged (`algorithm` and
  `accelerator` are the user's to change):
  - **A well-behaved closed shell** (water, benzene, gly10): the default
    `"cdiis"`. Every path reaches the same solution; GDM costs a turn or
    two, `"ediis+cdiis"` up to one and a few ms a turn for its solve, and
    TRAH about two to three times the passes.
  - **A soft mode** (ethylene at the MECI, the orbital Hessian's lowest
    eigenvalue 3.4e-6 Eh): `"diis+gdm"`, 37 passes against DIIS's 52 by
    either accelerator; TRAH takes the fewest builds, 30, but 118 passes.
  - **More than one RHF solution** (the stretched bonds): a first-order
    path converges to whichever stationary point its start leads to, so
    only `follow_instability` is sure of a minimum. On F2 `"ediis+cdiis"`,
    `"gdm"` and `"trah"` reach the lower one directly, in 10 builds; on N2
    and C2 every other path from SAD lands on one saddle point
    (lowest Ritz values −0.31 and −0.17 Eh, upper bounds the check stops
    at under `−tolerance`) and only the follow reaches the
    minimum, 316 and 144 mEh lower. Where the lowest RHF solution matters,
    turn the follow on; `"ediis+cdiis"` alone is not enough.
  - **gly10's stability check** converges its one default root in 63
    Davidson iterations (stable, +0.242 Eh); its next roots are a band
    within 0.9 mEh that three asked-for roots did not converge in 100
    (#2502). The follow's Davidson costs it 252 J/K passes, 30 s, after a
    1.8 s loop. The followed N2 and C2 solutions keep a zero mode (+1e-10
    and +7e-10 Eh), under the tolerance. One gly10 `trah` run printed no
    stamped converged line, so its loop time is "—".
- **The SCF's turn is gpu0's; there is one clique path.** A turn's J/K
  sums are reduced onto gpu0, which builds F, takes the DIIS step, solves
  and forms the next density, and the next pass broadcasts the occupied
  factor (`n_ao × n_occ`) to the other GPUs. `[scf] replicated`, which
  ran that work on every GPU from each one's own S, H, X and guess and
  all-reduced the sums onto every GPU, was removed (#2092): #2003
  measured it no faster. Per-turn stage times, two RTX A6000s,
  `[scf] stage_sync` (now `sync_stages`), the J/K sums reduced as one
  matrix:

  | ms a turn | broadcast | reduce / all-reduce | fock | diis | eigensolve | publish | jk |
  |---|---|---|---|---|---|---|---|
  | gly10, no-peer pair [0,2], gpu0 path | 0.2–0.3 | 9.5–11.1 | 7.6 | 1.7 | 30 | 8 | ~1395 |
  | gly10, no-peer pair [0,2], replicated | 0 | 9.3–12.0 | 8.2 | 1.7 | 30 | 8 | ~1400 |
  | gly20, NVLink pair [0,1], gpu0 path | 0.4 | 2.7 | 47.7 | 8.2 | 114 | 6.3 | ~15240 |
  | gly20, NVLink pair [0,1], replicated | 0 | 2.6–3.0 | 48 | 8.2 | 114 | 6.4 | ~15205 |

  The only transfer it removed was the factor's broadcast, 0.2 to 0.4 ms
  a turn; the all-reduce costs what the reduce does, both latency-bound
  at these sizes; the work after the pass was duplicated on every GPU,
  not divided; and every GPU held the SCF's and the orthogonalizer's
  scratch, about 1.2 GiB at gly30, rows of B a partly resident run could
  not keep. What would pay is dividing the work after the pass, a
  distributed eigensolve where its n³ grows or fewer collectives a turn,
  each its own issue.
- **With `[eri] fp32_copy` the SCF's first passes are fp32, its last
  fp64.** The loop builds J and K by the manager's fp32 pass until the
  DIIS error `‖e‖` is under `[scf] fp32_until` (default 1e-3), or for
  `[scf] max_fp32_iterations` turns (the cap, default 20), whichever
  comes first; then it resets DIIS at the residual's scale and every
  later pass is fp64. No fp32 turn is declared
  converged, so the converged orbitals, density and energy are the fp64
  loop's to its own tolerances; the log names the switch's iteration and
  rule, and `ScfOutput::fp32_iterations` and `scf.json` count the fp32
  turns. Without the key the loop is the fp64 one. The bar is set above
  the fp32 pass's floor in `‖e‖`, measured with the fp32 passes alone
  (the bar out of reach; cc-pVDZ over cc-pVDZ-JKFIT, SAD start, an RTX
  3080, release, one run each):

  | Molecule | AOs | Rows of B resident | `‖e‖` at the floor | First `‖e‖` < 1e-3 | Largest \|ΔE\| a turn, at the floor |
  |---|---|---|---|---|---|
  | water | 24 | 116 of 116 | 4e-6 to 1.5e-5 | iteration 5 | 5e-6 Eh |
  | benzene | 114 | 558 of 558 | 2.6e-4 to 3.8e-4 | 6 | 1.4e-5 Eh |
  | gly5 | 379 | 1861 of 1861 | 2.1e-4 to 3.1e-4 | 9 | 5e-5 Eh |
  | gly10 | 734 | 1679 of 3606 | 2.3e-4 to 3.3e-4 | 10 | 8e-5 Eh |

  The floor is a few 1e-4 from benzene up and does not grow with the
  molecule, so 1e-3 is three to five times it, and a bar of 1e-4 or less
  is never reached past water. There the cap switches. The turns to
  reach the default bar grow with the molecule, 5, 6, 9 and 10 above, so
  a cap of 10 would already bind at gly10; 20 is twice that. A late
  switch is cheap and an early one forgoes cheap turns: an fp32 turn
  costs about an eighth of an fp64 one (gly10's 0.33 s against 2.71 s
  below), so ten more fp32 turns at the floor cost about 1.2 fp64 turns.
  A switch early or late costs speed, never the converged result: only
  fp64 turns converge.

  What it bought on the RTX 3080 (release, one run each, the default
  bar, the fp64 run without the key; a turn is the mean time between two
  iteration lines, a phase's first turn left out):

  | Molecule | Rows of B resident | Loop | Iterations, fp32 + fp64 | fp32 turn | fp64 turn | \|E − fp64 run\| |
  |---|---|---|---|---|---|---|
  | gly5, fp64 | 1861 of 1861 | 6.95 s | 0 + 19 | | 0.353 s | |
  | gly5, mixed | 1861 of 1861 | 4.41 s | 10 + 10 | 0.053 s | 0.357 s | 1.3e-12 Eh |
  | gly10, fp64 | 2536 of 3606 | 53.2 s | 0 + 19 | | 2.71 s | |
  | gly10, mixed | 1672 of 3606 | 31.4 s | 10 + 10 | 0.330 s | 2.71 s | 9e-13 Eh |

  The fp32 turn is 6.7 times faster than the fp64 one at gly5, all of B
  resident, and 8.2 times at gly10, though the copy holds fewer rows
  resident at 12 bytes an element; the loop is 1.6 and 1.7 times faster,
  half its turns still fp64, one turn more than the fp64 loop's.
- **The localization is a gpu0 step under gpu0's lock whose sweep loop
  is plain code in `run`.** It reads the overlap's S and the SCF's C and
  orbital energies, and rotates each block of occupied columns by
  Pipek-Mezey sweeps on the population tensor; each turn reads `L`, the
  turn's orbitals `C U` and the sort key `diag(Uᵀ diag(ε) U)`, each
  column's `⟨i|F|i⟩`, through their downloads' joined `Pending`, the
  loop's turn read. The converged turn's columns are stably sorted by the key into
  the host copy. An open shell's two blocks, the doubly
  and the singly occupied columns, are each localized among itself and
  sorted by its own key, one after the other in the step's scratch, and
  `L` and the sweeps are summed over them.
- **The stability check is an all-GPU step after the SCF whose Davidson
  is `fb-scf`'s.** `[scf.stability]` plans `stability` after the SCF, under
  any run's method. `[scf.stability] kind` picks the operator:
  `"singlet"` (the default) the real singlet orbital Hessian `A + B` at
  the SCF's orbitals (RHF → RHF), `fb_scf::OrbitalHessian`'s M, the
  operator the Hessian's CPHF solves with; `"triplet"` the real triplet
  one (RHF → UHF), the same product at `OrbitalHessian::triplet_weights`,
  whose two-electron part is `−½ K` of the response density with no
  Coulomb term (a spin density has no Coulomb field), PySCF's
  `stability(external=True)` RHF → UHF product; `"both"` each in turn,
  the singlet's first, one Davidson after the other in the same scratch.
  It finds each one's lowest `roots` eigenvalues by
  `fb_recipes::davidson::Davidson`:
  M's product a block of `n_vir × n_occ` columns through one J/K pass
  over their left factors `2 C_v U` against C_o, at most the densities
  the ERI buffer holds a pass (the fitted manager's, every GPU over its
  rows of B); the preconditioner `(ε_a − ε_i)⁻¹` above the CPHF's pair
  floor; the projected eigenproblem on gpu0, by the recipes' one-warp
  Jacobi kernel at a subspace of at most 64 and by syevd above it (its
  work buffer and flag in the scratch only there, a nonzero flag
  `Numerical`; which is fixed by the subspace, not by the vectors it
  holds), so an iteration is one turn, its scalars (the norms, the
  corrections' Gram matrix, the Ritz values and that flag) read once
  after its last enqueue. Its vectors are its
  step scratch, at a subspace of eight a root and at least 24. `roots`
  defaults to 1: the verdict rests on the lowest root, and gly10's next
  roots are a band within 0.9 mEh that the gaps' preconditioner does not
  separate in 100 iterations (#2502). The Davidson starts from a block,
  `fb_orbital_opt::follow::davidson_start`'s: the unit vectors of the
  smallest gaps (the roots, at least three) and one all-pairs vector,
  `(ε_a − ε_i)⁻¹` off them, normalised. Nonzero on every pair, it
  overlaps every symmetry block, where unit vectors alone can miss the
  block of the lowest eigenvector: from one smallest-gap unit vector, F2
  at 3.0 Å's saddle point read stable (0.3507 Eh) against its −1.17e-2
  Eh mode. The block's extra pairs are search space, carried in the
  subspace and never reported or converged. The solution is stable when the
  lowest eigenvalue is above `−tolerance`, the Davidson's residual
  tolerance too, and unstable at once when the lowest Ritz value is under
  it: by Cauchy interlacing a Ritz value bounds the lowest eigenvalue
  from above, so the Davidson stops there; an unstable one is a warning, not an error, and
  `stability.json` holds the kind, and each kind's eigenvalues, residuals and verdict
  ([`step_files.md`](step_files.md), "Files"). The product and the
  Davidson take the J/K pass and the operator as functions, so the SCF's
  loop can run them on its own buffers.
  **At an open shell** `kind = "singlet"` is ROHF → ROHF: the lowest
  eigenvalues of ROHF's orbital Hessian `M_RO`,
  `fb_scf::OrbitalHessian::open`, the UHF Hessian restricted to the
  rotations both spins share, closed → open (beta's), closed → virtual
  (both spins', summed) and open → virtual (alpha's), PySCF's
  `newton_ah.gen_g_hop_rohf` product (`stability.rohf_internal`
  diagonalizes `2 M_RO`), with its gradient terms left out as there. A
  column is two densities, alpha's and beta's, each a left factor against
  the alpha orbitals so a pass shares one right factor; its spin Fock
  matrices are formed once from the SCF's Roothaan matrix and one J/K pass
  of `−½ K` of the open density; its preconditioner the orbital energies'
  estimate `fb_scf::open_gaps`. `kind = "triplet"` there is ROHF → UHF:
  the lowest eigenvalues of UHF's orbital Hessian `M_U` at the ROHF
  orbitals, `fb_scf::OrbitalHessian::external`, the same two densities a
  column and spin Fock matrices over every rotation of each spin on its
  own (alpha's then beta's), PySCF's `gen_g_hop_uhf` product at the
  solution taken as UHF's (`stability.uhf_internal` diagonalizes `2 M_U`;
  PySCF's `rohf_external` is not implemented), preconditioned by each
  spin's gaps, `fb_scf::external_gaps`. Its order differs from `M_RO`'s,
  so `"both"` there lays out each its own gaps, Ritz vectors and
  Davidson. UHF's own check waits for a UHF SCF. The same product is
  what open-shell GDM, TRAH and the follow would need; none is built.

### The EriManager

The density-fitted ERI is a shared product with state of its own: a ring
of buffers on every GPU, each with a `ForkStream` of its own, forked from
the GPU's stream and joined back into it as a batch goes round. That state lives in one
object, `fb_integrals::df_eri::EriManager` (the method code's module;
`fb-steps` holds the step and re-exports it), which is `eri`'s `Output`,
and its users call its methods. `build_jk(dims, basis, held, d, sums)` is
the one that works:
J and K for each density of `d`, summed as each of `sums` (`JkSum`)
weighs them, on gpu0, into the caller's matrices;
or on every GPU, for a caller that holds the density on each.

This section is the model's contract with it. Its mechanics are specified
beside the code, on the items' rustdoc pages, each with its figures
([`documentation.md`](documentation.md), "Diagrams and animations"):

| Page, under the site's `/api/fb_integrals/df_eri/` | Has |
|---|---|
| `struct.EriManager.html` | What the manager holds and where, B's two cuts (columns in the build, rows in a pass), the ERI buffer's tenants, and what `[eri] mem_per_gpu` gives |
| `struct.EriManager.html#method.build_jk` | A J/K pass: the densities' crossing, each GPU's share, the pass's ring, the contractions from D and from C, the reduction |
| `struct.EriManager.html#method.build` | B's build: the pair batches, the spherical kernel, the screen's bound, the build's ring and its launch order |

- **It is `eri`'s `Output`.** `eri`'s `mem_budget` allocates all of it: the
  metric's Cholesky factor L on every GPU, B's slab on the host heap, and
  on every GPU the ERI buffer, its pinned staging and its resident rows
  of B
  ([`memory.md`](memory.md), "The budget"). They are summed with every
  other `Output`, for the whole calculation. `eri`'s `run` factors the
  metric, builds B and fills the manager. With a generated aux set
  (`[eri] aux_basis = "acCD"`) it logs the factor's pivots `L_ii²` at
  `info`, read off L's diagonal with no second factorization: their
  ratio, max over min, is a lower bound on the metric's condition
  number, never the number itself (`EriManager::metric_pivots`).
- **Its readers declare it, like any `Output`.** The edge comes from the
  declaration. A reader that calls `build_jk` also declares the manager's
  lock and every GPU's, and the wrapper takes them, the manager's first.
  B and L are immutable after `eri`; the per-GPU state changes only under
  the manager's lock.
- **It never takes a lock.** The guards it uses come in `held`, taken by
  the wrapper, and it has no path to a GPU's `Mutex`. Its own state sits
  behind a `Mutex` that is only ever `try_lock`ed, under the manager's
  lock: a caller that did not declare that lock panics there, and fails
  the method's contract first in a debug build.
- **The caller owns its results.** `build_jk` writes the matrices it is
  passed, reads the densities it is passed, and keeps nothing of the
  caller's. A caller's own state (its DIIS, its Fock matrix) stays in the
  caller's scratch.
- **It takes a slice of densities.** DF-RHF passes one, and ROHF two,
  its alpha and beta factors, in one pass. A response solve, a Davidson
  or a state average would pass many. The buffers are sized for an open
  shell's two, a closed shell's one, from `Dims`, a contract of
  `build_jk`.
- **A density is D, a factor C of D = 2 C Cᵀ, or a left factor L
  against a right factor R of D = L Rᵀ + R Lᵀ** (`Density::Dense`,
  `Density::Occupied`, `Density::Shared`, every left factor of a pass
  against the same R, which B is half-transformed by once). K is cheaper
  from a factor, by `n_occ / n_ao`, so a caller that has one passes it:
  the SCF does on every pass, its first the guess's eigen-factor, and the
  Hessian's response passes its indefinite densities against C_o.
- **A pass is whole when `build_jk` returns.** Only the matrix given
  crosses to the other GPUs: downloaded from gpu0 once, and one host end
  uploaded to each of them under one `Pending`. The pass joins the manager's
  streams before it returns: the wrapper does not know them.
- **The fragments come back through the collectives library, never
  through the host.** Each GPU contracts each density's J and K straight
  into each sum the caller asked for, at its weights, on its stream, so
  it holds one matrix a sum and none a J or a K, and a closed shell's
  `J - K/2` crosses as one matrix and an open shell's `Fa - H` and
  `Fb - H` as two, where J and K were two and four. The sums are reduced into the
  caller's matrices on gpu0 by `fb_core_gpu::device::reduce` (NCCL on
  CUDA, RCCL on HIP), each GPU's half enqueued on that GPU's stream behind
  its contractions, with no host wait. It is an unordered reduce: the
  library fixes the sum's order, so each sum is within
  `n_gpus × ε × Σ_g |fragment_g|` an element of the sum in GPU order
  ("Reproducibility across placements"). It holds on three and on four
  RTX A6000s (NCCL 2.32.6), NVLink pairs (0, 1) and (2, 3) joined across a
  PCIe host bridge, so each ring mixes the pairs' peer path with shared
  memory between them: the reduce within its `ranks × ε × Σ|x|` bar onto
  the first GPU and the last (#2001). The run's clique, one rank per
  GPU, is made once, by the run's `Locks` when the run's devices are two
  or more and distinct, and each rank lives in its GPU's `GpuResources`,
  so a collective is reached only under the GPU locks a step's `Held`
  already carries; `reduce` takes every GPU's guard and issues every
  rank's half itself, in one group, so no step can issue one rank's and
  leave the others waiting. A run on one GPU makes no clique and calls
  nothing of the library. Logical GPUs sharing a device form none either
  (the library refuses a device listed twice): their fragments are summed
  on the host in gpu0's pinned staging, and that one host end uploaded to
  gpu0 or to every GPU, the tier 4 stand-in.
- **B is built over pairs and contracted over aux functions.** B's home
  is the host heap, for the rows that stream: on one GPU the build
  places the resident rows on the device, and the host never holds or
  touches them, its slab charged past them by the budget's final node
  ([`memory.md`](memory.md), "Heap past the placed rows"); on several
  the fill, which uploads each GPU's resident rows but its own columns
  from the host, gives their pages back, all of
  B's when every GPU holds its whole share ([`memory.md`](memory.md),
  "Heap given back"). Either is the plan's decision, printed in the
  budget table, and a replay builds into the same slab. With `[eri]
  write` or `load`, B on disk, neither happens: the slab is whole on any
  GPU count, charged all of B, the build places nothing on the device and
  lands every row on the host, the first reader filling the resident rows
  from it as after a load, and nothing is given back, so `b.npy` is written from the
  slab as it is and a load reads it there ([`step_files.md`](step_files.md),
  "B's layout"). No step
  reads the host B after a pass. `eri` builds it a batch of pair columns at a
  time, each GPU its own contiguous columns of every row; a J/K pass
  contracts it a batch of rows at a time, each GPU its own fixed share.
  No array in the DF-RHF chain has a Cartesian index.
- **A GPU keeps rows of B resident, as many as its memory leaves.** The
  first rows of its share, up to all of it, in a device buffer the
  manager holds for the calculation beside the ERI buffer. With `[eri]
  mem_per_gpu` set, both are within the one limit and both in `eri`'s
  row of the budget table: as many rows as the limit leaves beside the
  buffer. With the key unset, the buffer is within 2 GiB and the rows
  are the ledger's remainder: as many as the GPU's device cap leaves
  once every step is budgeted, granted by the budget's final node, the
  table's `remainder` row ([`memory.md`](memory.md), "The final node").
  What they take, later steps on that GPU do not get. A pass gathers a
  resident batch where it lies, with no host copy and no upload, and
  streams the rest through its ring. The build places each GPU's own
  columns of its resident rows on the device as it fits each batch, so
  those never cross the bus, and on one GPU that is the whole of them.
  On several, where a GPU's rows span columns the others built, the
  first reader of the resident rows after a build (a J/K pass, a
  gradient pass or a J/K derivative) fills the others' columns first,
  a run of each row before the GPU's own and one after, from the host
  through the GPU's pinned staging, with no peer copy, so a rebuilt B
  (a replay) is uploaded again, all but each GPU's own columns. Which rows are
  resident moves J and K only through where the aux batches are cut,
  rounding of the aux sum's order.
- **The build is Schwarz-screened.** `[eri] schwarz_threshold`, 1e-12 by
  default and at least 0, drops a shell pair whose
  summed record bounds, carried from the Cartesian functions to the
  spherical ones by a factor of the pair's class (1 through p, above 1
  from d), are under it: the pair has no cells and its columns of B are
  zero, each under the threshold unscreened, and every other column is
  the unscreened one.
  B and the ring stay at the unscreened bound `Dims` gives
  ([`memory.md`](memory.md), "Batched only"), so the budget does not
  depend on the threshold, and 0 is the unscreened build.
- **No derivative of B is stored.** The gradient, `EriManager::gradient`
  beside `build_jk` ([`gradient.md`](gradient.md), "The manager's
  call"), reads B's rows an aux batch at a time as a J/K pass
  does and solves its fit against the manager's L. It contracts each
  derivative integral with its weight where it is formed, so only the
  `n_atom × 3` result and the weights are arrays
  ([`gradient.md`](gradient.md), "Spherical throughout"). A Hessian is
  planned, not decided.
- **B's rows in an orbital basis are the caller's, on the host.**
  `EriManager::transform(dims, basis, held, left, right, slab)` carries
  every aux row into a left and a right block of orbital columns,
  `B_Q,pq = (C_leftᵀ B_Q C_right)_pq`, the blocks `n_ao × n_left` and
  `n_ao × n_right` on gpu0, and leaves them in a host slab the caller
  hands in. It is named by its blocks, not by what they are: a DF-MP2
  passes its active occupied orbitals and its virtuals, and a later
  method its own. It walks B as a J/K pass does, every GPU over its share
  of the rows, the resident ones gathered where they lie and the rest
  streamed from the host copy, an aux batch at a time: the gather into
  squares, two strided-batched gemms, the batch down and into the slab.
  The slab holds element `(Q, q, p)` at `Q + n_aux (q + n_right p)`, each
  left orbital's `n_aux × n_right` matrix one contiguous run, so a block
  of left orbitals is one slice; the GPUs' rows of it are disjoint, cut
  by `split_at_mut` before the fan-out. The batch is the widest the ERI
  buffer holds, and the call's least, `EriManager::transform_least`, is
  what the plan hands the manager; `EriManager::transform_fits` refuses a
  plan whose `[eri] mem_per_gpu` is under it, in `mem_budget`, before any
  device work. It keeps nothing of the caller's and releases nothing of
  the manager's: the resident rows stay held.
- **A three-index density meets B on the manager.**
  `EriManager::lambda(dims, basis, held, (slab, n_l), (factor, n_r), into)`
  contracts a caller's host slab over two blocks of orbitals with B's
  rows, one block's index back-transformed by its factor and the other
  left free: `Λ_ml = Σ_Q Σ_n B_Q,mn (Σ_r G_Q,rl F_nr)`, the slab
  `n_aux × n_r × n_l` with element `(Q, r, l)` at `Q + n_aux (r + n_r l)`,
  the factor `n_ao × n_r` on gpu0, and Λ `n_ao × n_l` left on the host.
  It is named by its blocks, as the transform is: the DF-MP2 Lagrangian
  calls it twice, with the blocks exchanged over a transposed copy of its
  slab ([`mp2_gradient.md`](mp2_gradient.md), "The Lagrangian"). It walks
  B as the transform does, an aux batch at a time: the gather into
  squares, the batch's rows of the slab up, a strided-batched gemm that
  back-transforms them and one gemm of the batch's squares against the
  result, added to the GPU's Λ; each GPU's Λ comes down once and the host
  adds them in GPU order. `EriManager::lambda_least` is what the plan
  hands the manager and `EriManager::lambda_fits` its refusal, as the
  transform's are. It releases nothing of the manager's.
- **A density's fitted Coulomb vector is the manager's.**
  `EriManager::coulomb_vector(dims, basis, held, density, into)` leaves
  `d = L⁻ᵀ B vec D` on the host, `n_aux`, for a density `n_ao × n_ao` on
  gpu0: the gradient pass's own d at its Coulomb density, and at any
  other the vector a Coulomb pair of `EriManager::three_center` takes
  ([`mp2_gradient.md`](mp2_gradient.md), "The store"). It walks B as the
  transform does, an aux batch at a time: the gather into squares and one
  gemv against `vec D` into the batch's rows of u; each GPU's rows come
  down once, the host adds them in GPU order, and gpu0 solves against its
  L. Its tenants are the ERI buffer's alone, so it takes no scratch of
  its caller's. `EriManager::coulomb_vector_least` is what the plan hands
  the manager and `EriManager::coulomb_vector_fits` its refusal. It
  releases nothing of the manager's.

### What the model covers

The layer runs the DF-RHF chain batched on one to four GPUs, with B on
the host. What follows is the argument that the same model carries the
rest of the C++ tree: each of its constraints, against what
`cpp-final:src` needs.
None of it past the chain is built.

| The model holds | What `cpp-final:src` needs |
|---|---|
| Every length is counted before anything runs | Already so: `cpp-final:src/pipeline/shape` and `footprint` size every step from its dimensions at plan time, AVAS included. A size known only at run time is allocated at its bound ([`memory.md`](memory.md), "Batched only") |
| One config table, one slot, one instance per step | The C++ step contract (`kTable`, `kKeys`). Two states' gradients for an MECI, or a QD pair's, live inside one step |
| Nothing is allocated in `run` | Steps sized from footprints already allocate up front |
| A library-using step holds its GPUs for its whole run | Two heavy steps on one GPU time-slice anyway |
| Every GPU step is batched and spans every GPU | A cost of each port, not a limit of the model |

**Repeated evaluations are replays.** Finite-difference gradients and
Hessians, geometry optimization, IRC, and molecular dynamics over a fixed
atom list, basis and active space run execute mode again at the same
`Dims`, in the same buffers, each from the orbitals of the evaluation
before. Displacements run one after another: every heavy step already
spans every GPU, so a serial replay leaves none idle. Concurrent replays
would need copies of the chain's buffers and pay only on molecules too
small to fill the GPUs; none is in scope.

**A calculation whose `Dims` change mid-run is a new DAG per segment**: a
QM/MM run whose QM region moves, an active space that changes along a
trajectory. Each segment pays setup and budget mode, seconds against its
run.

**The sum is bounded by batching.** Every O(N³) tensor is batched under a
step limit, so what stays alive as an `Output` is O(N²) matrices (32 MB
each at n_ao = 2000) and active-space tensors (a 3-RDM at 16 orbitals is
134 MB). A Hessian's per-perturbation response, 3 n_atom × n_ao × n_occ,
is its step's scratch, batched over perturbations, and does not stack. A
chain the sum refuses has a remedy within the model: `Output`s packed by
the same closure that packs scratch.

### What the chain measured

The prototype's numbers, of the design `fb-steps` ports: 4× RTX A6000
(CUDA), 2026-11-26, a release build, one run each, cc-pVDZ over
cc-pVDZ-JKFIT. They are measurements, not bars; the steps' tests hold the
energies ([`testing.md`](testing.md), "The steps' tests"). Since then the
SCF's first pass is from the guess's factor, not from D, and K's
update is a syrk ([`gpu_layer.md`](gpu_layer.md), "The runtime"),
so the `scf` column is an upper bound on today's.

**The glycine chains on 1, 2 and 4 GPUs.** 19 iterations every time, at
the default `mem_per_gpu` of 2 GiB. PySCF is its DF-RHF over the same two sets. The ERI buffer is what the plan
charges a GPU for it; the aux batches are 231 rows at gly5 and 62 at gly10,
what a 128 MiB staging buffer holds.

| Molecule | ERI buffer | GPUs | E, hartree | \|E − PySCF\| | Budget mode | `eri` | `scf` |
|---|---|---|---|---|---|---|---|
| gly5: 379 AOs, 1861 aux | 792 MiB | 1 | −1110.135779508227 | 3.9e-11 | 1.0 s | 1.1 s | 5.1 s |
| | | 2 | −1110.135779508228 | 3.8e-11 | 1.3 s | 0.7 s | 3.0 s |
| | | 4 | −1110.135779508227 | 3.9e-11 | 1.8 s | 0.5 s | 1.9 s |
| gly10: 734 AOs, 3606 aux | 881 MiB | 1 | −2144.284111689077 | 5.5e-11 | 5.7 s | 10.2 s | 58.3 s |
| | | 2 | −2144.284111689077 | 5.5e-11 | 6.0 s | 5.3 s | 29.9 s |
| | | 4 | −2144.284111689077 | 5.5e-11 | 6.5 s | 2.8 s | 15.6 s |

- **The energy does not depend on the GPU count**: the same to 1e-12 across
  each molecule's three runs, 5.5e-11 from PySCF at gly10, against the bar
  of 1e-9.
- **K from the occupied orbitals is what the SCF's time was.** gly10 has 155
  occupied orbitals of 734. From D, one GPU took 233.6 s for the 19 passes;
  from C it takes 58.3 s, of which the guess's pass, still from D, is about
  12 s.
- **The SCF scales with the GPUs**: 1.9× on two and 3.7× on four at gly10.
  At gly5, 1.7× and 2.6×.
- **The pass's ring hides the copies.** A pass uploads its GPU's whole share
  of B: at gly10, 7.27 GiB, about 0.45 s of host copy and 0.27 s of upload
  beside 2.5 s of contraction (timed apart, with a sync after each). Both
  run under the batch before's contraction, so there the pass took the
  contraction's time. The copies grow as
  n_aux × n_ao² and the contraction as that times n_occ, so they hide
  better as the molecule grows.
- **Where it does not hide: a contraction faster than the copies.** On two
  A100s, K from C by syrk, the streamed pass is twice its contraction:
  each GPU's thread spends most of the pass in the host copy. Resident
  rows of B take both copies out (`[scf] stage_sync`, now `sync_stages`,
  release, the `jk` stage a turn, now `contract` and the host's turn
  bookkeeping before it, the mean of the run's turns with the pass that fills the
  resident rows among them; gly30 from six turns' log times):

  | Molecule, GPUs | B per GPU | `mem_per_gpu` | Resident rows | `jk` a turn | `scf` |
  |---|---|---|---|---|---|
  | gly10, 2 | 3.63 GiB | 2 GiB | 976 of 3606 | 0.237 s | 4.93 s |
  | | | 32 GiB | all | 0.126 s | 2.80 s |
  | | | none resident (before) | 0 | 0.289 s | 5.92 s |
  | gly10, 1 | 7.27 GiB | 32 GiB | all | 0.242 s | 4.81 s |
  | | | none resident (before) | 0 | 0.512 s | 9.95 s |
  | gly20, 2 | 27.62 GiB | 32 GiB | all | 1.071 s | 21.24 s |
  | | | none resident (before) | 0 | 2.275 s | 44.11 s |
  | gly30, 2 | 91.6 GiB | 32 GiB | 3566 of 10586 | 7.16 s a turn | |
  | | | none resident (before) | 0 | 8.75 s a turn | |

  The energies are the streamed runs' to every digit printed at gly10
  and gly20, and within 1.5e-11 hartree (2e-15 of E) at the sixth turn of gly30, not yet converged, where the
  resident rows end inside an aux batch. Budget mode and the `eri` step
  take the same time either way (42.7 s and 13.7 s at gly20, against
  42.9 s and 13.3 s): the first pass fills the resident rows at a
  streamed pass's cost.
- **The key unset keeps B on two cards up to gly20.** With `[eri]
  mem_per_gpu` unset, two RTX A6000s (48 GB, release, 2026-11-30) keep
  every row of gly10 and gly20 resident, the device cap defaulted or
  written at 38 GiB (a 40 GB card's less the margin's 2 GiB floor then,
  4 GiB since #2473), and gly30 in part: 2291 and 2316 of 5293 rows a
  card at the cap the 2 GiB floor defaulted, 44.62 GiB, 1908 and 1933 at
  38 GiB. A dry budget at the written cap grants the
  run's rows wherever every row is resident; at gly30 it grants gpu0 1916,
  eight rows more, the solver's work buffer it counts as zero
  ([`memory.md`](memory.md), "The final node").
- **Where it does not hide: one batch.** A share that fits one aux batch
  has no batch before it to hide under. Benzene's iteration is 13.4 ms, of
  which about 2.7 ms is the copy of its 28 MiB of B up.
- **The build of B was the host's scatter, and now scales**: 1.9× on two and
  3.7× on four at gly10. Element by element the scatter was 14.2 s of the
  17.3 s build on one GPU, with the GPU idle behind it; in tiles it is 2.7 s,
  and the build waits on the device, whose time is the fit.
- **An aux batch is one upload.** Its width is capped at what the staging
  buffer holds, so no batch is split across buffers, and the ERI buffer
  stops growing with the limit: at gly10 the batch is 62 rows and the
  buffer 881 MiB, at 2 GiB and at any limit above.

**The step-end sync on the SCF iteration.** The loop is one step, so the
wrapper syncs once after it. `sync_stages`, a run-wide measurement off by
default, ends each stage of the turn in a sync of the streams it ran on,
so the stage scopes under the loop's `loop` scope are the device's time
(`docs/diagnostics.md`, "Scopes"; the binary's `scf: the loop by stage`
line, and the rows in `timing.json`): the J/K pass's broadcast of the
densities, its contractions and its reduce, each to the slowest GPU's
end; then F with its energy and residual, the DIIS step, the Roothaan
step, the next density on gpu0, and the turn's read. The stages are
consecutive scopes, so they sum to the loop's time less the host code
between them. They do not see inside the pass,
whose host copy, upload, gather and contraction overlap by design. The
table below was measured when the key's predecessor, `[scf] stage_sync`,
added three of these syncs, after the
J/K build, after F with its energy and residual, and after the DIIS step:
time per iteration, each run listed.

| Run | Iterations | As built | With the three syncs |
|---|---|---|---|
| Water | 11 | 3.47, 3.53, 3.51 ms | 3.61, 3.60, 3.58 ms |
| Ethylene | 54 | 2.98, 2.86, 2.87 ms | 3.10, 2.94, 2.98 ms |
| Benzene | 11 | 13.74, 13.44, 13.41 ms | 13.68, 13.55, 13.53 ms |
| gly5 | 19 | 268.4, 269.6, 270.0 ms | 268.3, 270.1, 270.2 ms |
| gly10 | 19 | 3.066, 3.075 s | 3.070, 3.076 s |
| gly10, four GPUs | 19 | 825.3, 822.2 ms | 824.2, 824.8 ms |

- **The sync costs nothing that shows above benzene's size**, and at water
  and ethylene about 0.1 ms of 3 ms: some 30 µs for each of the three, what
  a sync of an idle stream costs (the wrapper's own, after each step of the
  chain, took 40 to 110 µs with the lock release).
- **The iteration already waits for the GPU**, whatever the wrapper does:
  the pass's ring keeps the host at most two aux batches ahead of the
  device, the decision reads E and the residual on the host, and the
  eigensolver's call returns only when the stream has drained. At gly10 the
  20 stream syncs of the loop as built blocked for 0.13 s of its 58.3 s.
  With the three syncs, 1.44 s is spent in them, 0.07 s an iteration, and
  the loop takes the same time: the wait moved, from `syevd`'s call to the
  sync after the J/K build.
- **So the host is never far ahead of the device in this loop**, and a sync at
  a step's end takes nothing from it. A loop whose host work could overlap the
  device's is where it would cost; none of the DF-RHF chain's is.

### Vocabulary

Each word below means one thing in the step layer's sections of these
documents.

**The calculation**

| Word | Means |
|---|---|
| **step** | One node of the outer graph: a type with `mem_budget` and `run`, one config table and one slot. Something is its own step only if another step reads its `Output`, its `Output` carries over a replay, or it has a config table of its own. It has a name and an optional table under that name, holding `load` and `write`. Not built yet: a fixed set of files that determines its `Output`; it runs or it loads ([`step_files.md`](step_files.md), "The idea") |
| **load** | Not built yet: a step filling its `Output` from its files in a previous run's `input` directory in place of its work, by its table's `load` ([`step_files.md`](step_files.md), "Loading") |
| **inner task** | A unit of a step's own work inside `run`: one GPU's thread of a fan-out, one turn of its loop. Plain code, not a rustflow task, and not a step |
| **node** | A node of the outer graph; one per step, plus budget mode's final node |
| **wrapper** | The one generic function around every step's `mem_budget` and `run`: it makes the device current, takes the step's locks, calls the body, syncs, and releases |
| **`Output`** | What a step leaves on the MainBus: what other steps read, or what carries over a replay |
| **MainBus** | The one shared object: the config, `Dims`, the caps and counters, each GPU's `GpuResources`, and one slot per step |
| **slot** | A step's `RwLock<Option<Output>>` on the MainBus. Used only in this sense |
| **View** | What `run` receives in place of the bus: the shared setup and the `Output`s the step declared it reads, and nothing else |
| **`Dims`** | Every count setup makes: `n_atom`, `n_ao`, `n_aux`, `n_occ`, and every array length a step needs |
| **setup** | Before the DAG: parse the config, the geometry and the bases on the host, fill `Dims`, make each GPU's `GpuResources`. Not budgeted |
| **budget mode** | The DAG run once with each node calling `mem_budget`: count, check, allocate. Then the final node |
| **dry budget** | Budget mode with no buffer allocated: setup and budget mode, exact lengths and the budget table, and no execute mode. Over `Backing::Cards` the configured cards' handles are made and their caps and solvers' work buffers read, so the table is the run's; over `Backing::Dry` no device is behind it. What `--budget-only` asks for, on the cards where one is visible ([`memory.md`](memory.md), "The final node") |
| **final node** | The last node of budget mode: packs step scratch, checks the totals, prints the budget table, accepts or refuses |
| **execute mode** | The same DAG with each node calling `run`. Allocates nothing |
| **replay** | Execute mode again at the same `Dims` (a geometry optimization, AIMD), in the same buffers |

**Memory**

| Word | Means |
|---|---|
| **kind** | Where bytes live: **device** (a GPU's memory), **pinned** (page-locked host memory) or **heap** (ordinary host memory) |
| **counter** | The running total of one kind (per GPU for device and pinned), charged as steps allocate |
| **cap** | The most a kind may hold: from the config, or the machine's reading less a margin, always clamped to the machine |
| **margin** | What a defaulted cap leaves unpromised, for what the budget does not count |
| **step limit** | A step's own bound on its batch memory; it picks the batch width. The cap still admits or refuses. For `eri`, `[eri] mem_per_gpu` |
| **flag** | The shared over-budget flag: set by the first over-cap charge, read by the final node |
| **budget table** | One row per step and kind, plus the packed scratch, the lower bound, the handle workspace and the caps. Logged every run, printed whole on a refusal |
| **step scratch** | Memory a step uses during its `run` and nothing reads afterwards |
| **slab** | One allocation of one kind on one GPU (or the host): a `HeapSlab<T>`, an `Output`'s buffer, or the scratch slab the final node packs |
| **region** | One step's part of the scratch slab, at an offset fixed by the final node |
| **layout** | A step's function from `Dims` and its options to the offsets of its **tenants**, the pieces its region holds |
| **tenant** | One typed piece a region or an `Output`'s buffer holds, carved by a `Span` of a layout. Its type is named by kind, then home: a lease's are `DeviceScratch` and `PinnedScratch`, an `Output` buffer's `DeviceTenant` and `PinnedTenant`. Never called a part: a part is a borrowed run of a device slice (`Part`, `PartMut`) |
| **lease** | The borrow of its region that `run` receives, for the length of `run` |
| **closure** | The DAG's transitive closure: which steps a path orders. Two regions may overlap only if the closure orders their steps |
| **lower bound** | The heaviest set of mutually unordered scratch declarations: no packing does better |
| **sum, fold** | For a calculation: every buffer alive at once (sum), and the peak with bytes reused perfectly (fold) |
| **allocation record** | The global allocator's record of large heap allocations made during `run`, checked in the test tiers |

**GPUs**

| Word | Means |
|---|---|
| **GPU** | One device of the run, `gpu0` on: an index into `[resources] devices` |
| **gpu0** | The GPU that one-GPU steps run on and all-GPU results are reduced onto |
| **all-GPU step** | A step that uses every GPU, its data split across them |
| **logical GPU** | One of several GPU indices mapped onto one physical device, a test facility (`[resources] devices = [0, 0]`) |
| **the run's clique** | The collectives library's communicator over the run's GPUs, one rank per GPU kept in its `GpuResources`, made once by `Locks` on two or more distinct devices; `GpuResources::in_clique` |
| **`GpuResources`** | Per GPU, a `Mutex` around that GPU's stream, the BLAS and solver handles made on it, and the handle workspace |
| **the GPU's stream** | The stream inside `GpuResources`, used only by the holder of that GPU's lock |
| **a step's streams** | `StepStreams`: the `ForkStream`s the wrapper makes for a step, `STREAMS` on each GPU it spans (one by default), a `GpuStreams` per GPU; the step's kernels and copies go there |
| **guard** | A held lock: on a GPU's `GpuResources`, or on a manager |
| **handle set** | One GPU's BLAS and solver handles |
| **handle workspace** | The fixed 128 MiB per GPU the BLAS handle draws on, bound once |
| **work buffer** | A solver call's `work` argument, sized by its query, a slice of the caller's scratch |
| **recipe** | The tree's own dense routine in place of a vendor call (the blocked `trsm`, the Cholesky), a function of `fb-recipes` over a GPU's guard and the recipes' kernel library |
| **binding** | The layer's function over one C ABI call or kernel: it takes slices and checks their lengths before enqueueing |

**Density fitting**

| Word | Means |
|---|---|
| **aux basis** | The basis density fitting expands in, `[eri] aux_basis`, whose functions P index the metric (P\|Q) and B's rows: the aux functions, shells and primitives. Its partner is the **orbital basis**, `[basis] name`, whose functions are the AOs. "Fitted" is said of B and "the fit" of the solve, never of the basis |
| **B** | The fitted three-centre tensor B<sub>μν</sub><sup>P</sup>, built on the host heap; its rows that stream held there for the calculation, the resident rows never held there on one GPU and given back on several |
| **pair column** | One orbital shell-pair function index μν of B, in spherical functions. Not used bare |
| **pair batch** | A run of pair columns, the unit the build of B works in |
| **aux batch** | A run of aux functions P, the unit a J/K pass works in |
| **J/K pass** | One sweep over all of B building J and K for a set of densities |
| **`EriManager`** | `eri`'s `Output`: B, the metric's factor, and per GPU the ERI buffer, its streams and their events. Reached by its readers under its lock |
| **ERI buffer** | One device buffer per GPU within `[eri] mem_per_gpu`, owned by the `EriManager`: the build's ring of pair batches, then a pass's gather tables, a copy of each density's matrix, one matrix a sum, one aux batch's work and the pass's ring of aux batches |
| **resident rows** | The rows of B a GPU keeps in device memory between passes: the first of its share, each GPU's own columns of them placed by the build, and on several GPUs the other GPUs' columns filled from the host by the first reader after a build. With `[eri] mem_per_gpu` set, as many as it leaves beside the ERI buffer; unset, the ledger's remainder, as many as the GPU's device cap leaves once every step is budgeted ([`memory.md`](memory.md), "The final node"). The rest are streamed |
| **ring** | The buffers of the batches in flight: two by default (`[eri] ring`), one filling while the other is used. The build has one, of pair batches; a J/K pass has one, of aux batches |
| **staging buffer** | One pinned buffer that B passes through between a GPU and the host: a fitted pair batch on its way down, of at most 64 MiB, or an aux batch of B's rows on its way up, of at most 128 MiB. One per ring buffer |
| **records** | Per-primitive input data a kernel reads: centre, exponent, weighted coefficient |
| **work list** | Indices, one entry per unit of kernel work. `cells` is one of them, by name |

## CPU workers

A run's threads are few and fixed, and that is enforced rather than hoped
for, because the place a thread count gets out of hand is never the one that
was designed. The step DAG runs on rustflow's executor; the host integrals
run on one rayon pool; an all-GPU step's inner work runs on `fan_out`'s
scoped threads. No step opens a pool or a thread of its own.

**The host integrals run on rayon, and nothing else does.** The one-electron
matrices S, T and V and the density-fitting metric (P|Q) are built on the
host, not on a card ("The MainBus and its steps", above): each is a loop over shell pairs, one
rayon task per center writing a disjoint run of rows of a packed triangle.
They run on rayon's threads, called from inside one step, a second pool
beside the executor with a thread count of its own. Stealing there moves
no work between steps: the rayon tasks start and finish inside one step's
`run`, and each integral's
`the_thread_count_does_not_change_a_bit` holds the triangle bitwise the same
on one thread as on eight. One crate may name rayon, `fb-integrals-host`
under `integrals/`, and it splits the work in two. Its `pool` module
starts the threads: it holds `HostPool`. Its integral modules, `s_overlap`,
`t_kinetic`, `v_potential_en` and `df_metric`, only submit tasks, which
run on whichever pool they are called in, and none of them names the pool.
The crate links no library. A crate above it reaches rayon only through
it, never by an edge of its own, and no member depends on any other pool
crate but `fb-core-gpu` on rustflow (below). The integrals need the FMA
target feature, and so does the Boys function the metric and V call; the
crate refuses a build without it, and the workspace's
`.cargo/config.toml` sets it for every member, so a dependent built from
the repository root gets it. The pool is one `fb_integrals_host::pool::HostPool`, its
threads named `host-integrals-<i>`, which `fb-steps` ("The MainBus and
its steps") starts in setup with `[resources] host_compute_threads` threads: by
default the host's `available_parallelism` less `host_task_threads`,
floored at one, and 0 refused. Every host integral call
from a step runs inside its `install`, so rayon's global pool is never
built, and the pool's threads are joined when the bus drops. A run's
threads are then the executor's and the pool's beside the main thread,
which `steps/tests/steps_threads.rs` counts exactly after a device-free
run and again after the plan drops. Each integral writes its triangle into a
caller's slice (`overlap_into` and its kin), so a host step builds it in its
pinned staging and its `run` allocates nothing of its size
([`memory.md`](memory.md), "The budget").

**The executor, and its fan-out.** The step DAG runs on rustflow's
`Executor` ("Steps on rustflow"): one per process, its thread count fixed at init from the config,
a work-stealing scheduler whose stealing moves which thread runs a step,
never where it runs, since a step's GPUs are fixed before budget mode,
and `[resources] host_task_threads + G` workers wide, G the run's GPUs.
rustflow brings `crossbeam-deque`, the second exception to "no pool crate", after rayon: `fb-core-gpu` is the one member that names rustflow, and its `flow`
module re-exports `Executor`, so a crate above it reaches the executor only
through it. A device sync blocks the worker it runs on, so each GPU's
waiting step has a worker of the G beside the host tasks'
`host_task_threads`: a handful of threads. A step parked on a lock's
semaphore holds no worker ("Steps on rustflow"). An all-GPU
step's inner work across its GPUs is `fb_core_gpu::flow::fan_out`: one scoped
thread per GPU for the length of the fan-out, each making its device
current, joined before it returns, run inline for one GPU. Its threads block their
worker without corunning, which is safe under the semaphores; their move
onto a scoped task group of the executor is a later milestone's
([`step.tmp.md`](step.tmp.md), "The wrapper and the locks"). It is the one
place a step spawns, and the host integrals' rayon pool, called from a
step, is the other pool beside the executor. Outside the layer, the host-only
stamp generator `tools/stamps` runs each element's serial atomic SCF on scoped
threads of its own in its `compute`, as many as the CPU affinity allows,
joined before it returns: it has no executor, and no pool crate may serve
it.

**What is tested.** A run's threads are counted, which is the one check that
catches what a lint cannot see: a linked host library opening a pool of its
own at load, as a host BLAS does. One library's threads are known and
left alone: on a run with a clique ("The EriManager") the collectives
library keeps two service threads of its own per rank while the clique
lives, and one more that outlives it, kept for the process however many
cliques it makes (NCCL 2.32.6, on two ranks and on four); a run on one
GPU, and a device-free one, has none. `steps/tests/clique_threads.rs`
counts them exactly, a tier 5 case: water's run over every visible
device holds the executor's threads, the pool's and two per rank beside
the baseline and the kept one, twice, and after each run the kept one
alone. A HIP build links one, ROCm's host
OpenBLAS, through hipSOLVER: its load-time constructor starts one thread per
core before `main`, and no call of the tree runs on it. So the steps'
setup, before it starts a thread of its own, sets it to one thread
and joins that pool (`fb_core_gpu::device::single_thread_host_blas`, which finds
OpenBLAS's controls by name in the loaded objects and does nothing on a
build without one), and `steps/tests/steps_threads.rs`, which reads the `Threads:` line of
`/proc/self/status` after a device-free run, counts exactly the main
thread, the executor's and the pool's, and the main thread alone after the
plan drops, which is what notices when that slips.

## Capabilities are enforced by lints

Three things a step may not do are each held by named code: allocating is
a `Budget`'s, in `mem_budget` ([`memory.md`](memory.md), "The budget"),
spawning is `fb_core_gpu::flow`'s, and `unsafe` is a listed few crates'. Each is
a lint, in the manifest's `[lints]` table that
[`documentation.md`](documentation.md) ("Code: rustdoc") already uses for
`missing_docs` or at a crate's root, so a violation is a build failure in every invocation, the
gates and an editor alike, and not a convention a review has to remember.

**Spawning.** `std::thread` cannot be removed from the standard library, but
clippy's `disallowed_methods` makes calling it a compile error everywhere but
the modules with the `allow`:

```toml
# clippy.toml
disallowed-methods = [
  { path = "std::thread::spawn", reason = "workers belong to rustflow's executor (core::flow), or to an all-GPU step's fan-out (core::flow::fan_out)" },
  { path = "std::thread::scope", reason = "workers belong to rustflow's executor (core::flow), or to an all-GPU step's fan-out (core::flow::fan_out)" },
  { path = "std::thread::Builder::spawn", reason = "workers belong to rustflow's executor (core::flow), or to an all-GPU step's fan-out (core::flow::fan_out)" },
  { path = "std::thread::Builder::spawn_scoped", reason = "workers belong to rustflow's executor (core::flow), or to an all-GPU step's fan-out (core::flow::fan_out)" },
]
```

The allow is one module, `core::flow`'s `fan_out`, an all-GPU step's one
scoped thread per GPU ("CPU workers"), beside `fb-integrals-host`'s
`HostPool::new`, which starts the host integrals' threads once per run, and
the stamp generator `tools/stamps`' `compute`, which has no executor. rustflow's executor spawns its own
workers, out of clippy's sight, which is why the manifest holds it. The
manifest does the rest: rayon is a dependency of `fb-integrals-host`
alone, rustflow of `fb-core-gpu` alone ("CPU workers"), tokio and
every other pool crate of none, and a pool crate arriving later is a
`Cargo.toml` diff a review sees.

**`unsafe`.** The rebuild's `unsafe` is the FFI into `wwr-sys` and the
kernel libraries, and the code that wraps it. `unsafe_code` is rustc's own
lint, and `forbid` is the level that cannot be allowed back, so it is set
per crate: a crate on the list below leaves it at its default, and every
other crate forbids it with `#![forbid(unsafe_code)]` at its root. That is
an attribute rather than a manifest line because Cargo refuses a member that
inherits `[workspace.lints]` and adds a `[lints.rust]` table of its own.

An entry names a whole crate by its package name, or one top-level module
of a crate as `package::module`. A crate with a listed module does not
forbid `unsafe_code` at its root, since a module cannot allow back what
its root forbids; instead every other top-level module of it
(`src/<module>.rs` or `src/<module>/mod.rs`) carries
`#![forbid(unsafe_code)]` on a line of its own, and no source of the crate
outside its listed modules, the root included, holds `unsafe`. So `unsafe`
need not keep a crate of its own: a crate holding it may become a module
of a neighbour ([`testing.md`](testing.md), "Selection: the workspace
graph is the selection graph"), and the rest of the merged crate still
forbids it. The list is in two tiers:

- **Core:** `fb-core::log`, `fb-core-gpu::device`, `fb-core-gpu::budget`, `fb-core-gpu::bindings`.
- **Bindings:** `fb-integrals-sys`, `fb-localization-sys`, `fb-recipes::bindings`, `fb-recipes::launch`, `fb-mp2::bindings`, `fb-mp2::launch`.

The core modules hold the wrappers: `fb_core_gpu::device` over the `wwr-sys`
runtime, BLAS, dense-solver and collectives bindings, with the `unsafe impl Send` of the
handles a step carries between workers (`Stream` and `Event`, `Sync` as
well, on the runtime's thread safety; `GpuResources`, `Send` but never
`Sync`, since the libraries allow a handle on any thread one call at a
time); `fb_core_gpu::budget` over the raw allocations, with the slices' and
leases' marker impls; `fb_core_gpu::bindings`, the generated `extern "C"`
declarations of the runtime's own kernel library, `libfb_core_kernels.so`,
which `device` calls ([`gpu_layer.md`](gpu_layer.md), "The runtime"); and
the two `libc` calls in `fb_core::log`. Each impl
states its argument beside it. The binding crates declare a kernel
library's `extern "C"` functions, check its version at load, and wrap its
launches safely beside the bindings, over `fb_core_gpu::device`'s stream and
slices, each call uploading the indices its kernel trusts itself; the
recipes' are `fb-recipes`' `launch` module, functions over the guard
beside its generated `bindings`, the crate's two modules that hold
`unsafe` ([`gpu_layer.md`](gpu_layer.md), "The runtime"); the DIIS
solves' launches are a submodule of it, `launch::diis`, and the cursor
and ring over them, `fb_recipes::diis`, forbid `unsafe` as every other
top-level module does. `fb-mp2` is laid out the same way over
`libfb_mp2_kernels.so`: its generated `bindings` and its `launch`, the
pair energies' safe call, hold `unsafe`, and the pair phase's block walk
over them forbids it. There
was a third tier, the method crates, whose `unsafe` was a direct call into
their kernels' launchers, the BLAS or the solver; each such call has moved
into a safe wrapper in the core and binding crates, and a method crate that
needs a new one adds it there rather than joining the list.
`fb-doc-check`'s `tests/unsafe_code.rs` reads this list: a crate root that
neither forbids `unsafe_code` nor is listed fails it, and so does a listed
crate or module with no `unsafe` left, so the list only shrinks. In a
crate with a listed module it also fails a sibling top-level module that
lacks the forbid and `unsafe` anywhere outside the listed modules.

Where `unsafe` is
allowed, clippy's `undocumented_unsafe_blocks` requires a `// SAFETY:`
comment on every block, which turns the comment the crate already writes into
a rule and names the blocks that lack one, and
`multiple_unsafe_ops_per_block` keeps each block to one operation so the
comment justifies exactly one thing. Miri covers what a lint cannot,
where it can run: the weekly's Miri leg interprets the link-free crates'
tests and `fb-core-gpu`'s budget's host-only cases where they are, so it
reaches the budget's `unsafe` but not `device`'s, nor `fb_core::log`'s
`atexit`, a foreign call Miri cannot
make, which is compiled out under Miri; it does reach the logger's
`gettid`, through the cases that install the logger
([`testing.md`](testing.md), "Sanitizers"). The budget is not split out
of `fb-core-gpu` into a link-free crate for Miri (decided 2026-12-03,
#2448): `RawBuf` holds the device, pinned and host arms in one type and
the buffers implement `device`'s slice traits, so the seam is not clean,
and Miri never links, so it runs the budget's host-only cases in the
crate that links.

A library call reaches the crates above `core` through a safe wrapper, not
`wwr-sys`: `fb_core_gpu::device::GpuResources`' `gemm`, `dgmm` and `syevd`,
reached through the GPU's `Mutex` guard, take their operands as
`DeviceSlice`s (device memory with its length, which the budget's buffers
and leases implement) and check each extent against them in every build
(syevd's work against the solver's own query), `Stream::zero` zeroes
one on a stream, and `fb_core_gpu::device::reduce` sums every GPU's slice
onto one GPU through the collectives library, each length and the
clique's wholeness an always-on contract. A kernel library's launch is wrapped the same way in its
binding crate, beside the generated bindings: `fb-integrals-sys`'s
`mmd_records`, `three_center_spherical_class`,
`three_center_gradient_class`, `packed_gather` and `unpack_lower` take
`fb_core_gpu::device`'s slices, assert every length, check every index their
kernel follows on the host and upload it themselves (`packed_gather`'s
through the `GatherTables` that `gather_tables` checks and uploads), and map the launch
status through `fb_core_gpu::device::launch_status`; the recipes' launches are
`fb-recipes`' functions over the guard, on the same terms. The handle workspace, which
the library keeps beyond any borrow, is handed over by value instead: the
final node allocates it and `GpuResources::bind_workspace` owns it until
the handles are destroyed ([`gpu_layer.md`](gpu_layer.md), "The
runtime"). Every crate above the core and binding crates has nothing left
to call raw and forbids `unsafe`: `fb-steps` and `fb-integrals-host`
among them.

```toml
[workspace.lints.clippy]            # every member: [lints] workspace = true
disallowed_methods = "deny"
undocumented_unsafe_blocks = "deny"
multiple_unsafe_ops_per_block = "deny"
missing_panics_doc = "deny"
```

All four are on. `missing_panics_doc` holds part of the other half of
the `unsafe` rule: the length an `unsafe` call trusts is checked in every
build, and where that check is a body `assert!` the lint fails a public
function whose doc has no `# Panics` naming it. It does not see a
`#[requires]`, which rustdoc renders in `§ Contracts` instead
([`testing.md`](testing.md), "Contracts are part of the spec").

## Reproducibility across placements

The same DAG must give the same answer, to a declared tolerance, on one GPU
and on several. Where every reduce is ordered, that tolerance is zero and
the result is bitwise. Where a reduce is unordered, its declared tolerance
is the bar, and the test tier compares the one-GPU result against a
several-GPU one at that bar
([`testing.md`](testing.md), "Tiers: where a check lives", tiers 4 and 5).
Tolerances are fixed by analysis and never loosened to make a comparison
pass.

## Granularity

A step is the smallest unit with its own budget and no host sync inside its
`run`. A launch is below the line: a launch wrapper allocates nothing and
syncs nothing. A computation that must wait for part of itself on the host
is two steps, the wait the edge between them, which the wrapper's sync after
`run` provides. The exceptions are named, each an `allow` at its call: a
step reading a solver's flag after its last enqueue, a step's `write`
reading a device array for its file after the step's last enqueue (the
generic write's download, `steps/src/files.rs`), the `EriManager`'s
ring waiting on one ring buffer's copy, and a loop deciding on the host reading
its turn's scalars once per turn ([`rules.md`](rules.md), "Design"). A chain
of launches on one stream is not a sync, so it stays one step.

## Open questions

To discuss:

- **Several nodes.** The commitment is to one node's GPUs. Keeping several
  nodes open cheaply is one rule: work on different GPUs communicates only
  through the collectives layer. B on one host's heap is the first thing
  that rule would have to answer.
- **What is cleared between replays, and by whom**: a reset mode per step
  (as built), an explicit `on_replay`, or a node at the loop's entry or
  end.

And to measure or verify:

- **The blocking sync**: which scheduling flag makes a waiting worker
  sleep, on each backend.
- **The executor's width** against the GPU steps that can wait at once, on
  a sync or a lock.
- **An inner graph on rustflow**: none is built. The case to measure is a
  step whose inner work has independent host-heavy parts, which no step of
  the DF-RHF chain has.
- **Rebuilding only the records on a replay**, if the full rebuild costs.
- **Collectives on HIP**: whether RCCL minds a rank moving between
  streams. NCCL does not: on two A100s with no peer path (NCCL 2.32, its
  shared-memory transport), one clique's ranks issue a reduce on the
  GPUs' streams, then on streams made for one collective, twice, then on
  the GPUs' streams again, each sum at its bar
  (`core/gpu/src/device/ccl.rs`, its tier 5 case). RCCL is NCCL's port
  and no card here runs it across devices: the clique, `reduce` and a
  rank moving between streams wait for two AMD cards.
  What one card answers is checked, on a gfx1200 with ROCm 10.0.0 and its
  RCCL 2.30.4 (#2002): the `hip` preset configures with the collectives
  on, `libwwr_capi_ccl.so` builds against `librccl.so.1`, the test
  binaries link it, and the gate's tier 4 passes over every linking crate
  on the one device, which makes no communicator
  (`core/gpu/src/device/ccl/tests.rs::one_device_has_no_clique`); every
  `tier5_` case is listed as not run.
- **Idle workers**: what rustflow's parking costs while a run waits on the
  device.

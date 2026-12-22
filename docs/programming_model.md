# Rust rebuild: programming model

We design a feature as a DAG of steps before we write it as code. A node is
a step: one config table, the `Output` it owns, its `mem_budget` and its
`compute` ([`step.md`](step.md), "What a step is"). An edge is an `Output` one step produces and another reads. The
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

**A step is [`step.md`](step.md)'s**: what it is ("What a step
is"), its trait, item by item, `compute`, `load` and `write` among them
("The trait, item by item"), the declaration that is the edge ("The
unchanged items"), and the wrapper every body is entered and left by,
with the locks as rustflow semaphores on the step's task ("The wrapper
and the locks"). This section is the layer under them: the graph the
steps make and how it runs.

**One graph, two modes.** `Plan::budget` runs every step's `mem_budget`
over the DAG's edges on rustflow's `Executor`, then one final node,
`Ledger::finish` ([`memory.md`](memory.md), "The final node").
`Plan::execute` runs every step's wrapper, its `compute` or `load` and
its `write`, over the same edges, allocates nothing budgeted, and may be
called again: a replay computes into the same buffers and the same scratch
regions. A step's inner work is plain code inside its body: rustflow
schedules the outer graph and nothing inside a step.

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
  ([`step.md`](step.md), "Tables"). `[molecule]` and `[basis]`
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
  spelled table planning nothing. Every step acts on `load` and `write`
  ([`step_files.md`](step_files.md), "Config").
- **There is no `calculation` key**: one is refused by name at its line,
  the message naming the tables that replace its value. A table names no
  step, a table for a step the plan does not hold, a property the run's
  method does not implement and a property with no method table are each
  refused at the table's line (`InvalidConfig`;
  [`step.md`](step.md), "The four rules"). Setup
  checks each optional table set, at one point, before anything is
  allocated: a value of `[guess]`, `[eri]`, `[scf]` or `[scf.localization]`
  out of range, or `[gradient]` beside an open shell, is
  refused naming the key, the file and the table's line. The
  `free-breakfast` binary is `fb-steps`' own: a config through `fb_steps::run`, its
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
- **The SCF is one all-GPU step whose loop is plain code in `compute`.** The
  loop is its own crate's, `fb-scf` at `scf/gpu`, and `ScfStep` a thin
  wrapper over it, as `CoreHamiltonianStep` is over `fb-integrals-host`:
  the crate knows nothing of the bus, the config or another step, and the
  step keeps its table, its `Output`, its files, their load and the
  replay. The iteration, the open shell, the guess's factor and the
  options below are `fb_scf`'s crate doc; the keys are `ScfTable`'s.
- **`[scf] accelerator = "ediis+cdiis"` blends EDIIS into the DIIS
  step**: `fb_scf`'s crate doc and `fb_recipes::diis::ediis_solve`; the
  sweep that chose its defaults and its turns are in [`measured/scf.md`](measured/scf.md).
- **`[scf] algorithm = "gdm"` or `"diis+gdm"` minimises the energy
  directly**: `fb_scf`'s crate doc and `fb_orbital_opt::gdm`; its turns
  are in [`measured/scf.md`](measured/scf.md).
- **`[scf] algorithm = "trah"` or `"diis+trah"` is the trust-region
  augmented Hessian**: `fb_scf`'s crate doc and `fb_orbital_opt::trah`;
  its turns are in [`measured/scf.md`](measured/scf.md).
- **`[scf] follow_instability` follows an internal instability to the
  lower solution**: `fb_scf`'s crate doc and `fb_orbital_opt::follow`;
  its cases are in [`measured/scf.md`](measured/scf.md).
- **Which path for which case** is `tools/scf_hard_cases.py`'s table and
  its recommendation, in [`measured/scf.md`](measured/scf.md).
- **The SCF's turn is gpu0's; there is one clique path.** A turn's J/K
  sums are reduced onto gpu0, which builds F, takes the DIIS step, solves
  and forms the next density, and the next pass broadcasts the occupied
  factor (`n_ao × n_occ`) to the other GPUs. A replicated turn measured
  no faster ([`measured/scf.md`](measured/scf.md)).
- **With `[eri] fp32_copy` the SCF's first passes are fp32, its last
  fp64**: `fb_scf`'s crate doc and `ScfTable`'s `fp32_until` and
  `max_fp32_iterations`; the floor their defaults rest on is in [`measured/scf.md`](measured/scf.md).
- **The localization is a gpu0 step under gpu0's lock whose sweep loop
  is plain code in `compute`.** It reads the overlap's S and the SCF's C and
  orbital energies, and rotates each block of occupied columns by
  Pipek-Mezey sweeps on the population tensor; each turn reads `L`, the
  turn's orbitals `C U` and the sort key `diag(Uᵀ diag(ε) U)`, each
  column's `⟨i|F|i⟩`, through their downloads' joined `Pending`, the
  loop's turn read. The converged turn's columns are stably sorted by the key into
  the host copy. An open shell's two blocks, the doubly
  and the singly occupied columns, are each localized among itself and
  sorted by its own key, one after the other in the step's scratch, and
  `L` and the sweeps are summed over them. Under `livvo = true` a last
  block follows, the IAOs' span past the occupied columns, rotated first
  to diagonalize the Fock matrix within it from the SCF's virtual columns
  and energies, so the same key is each LIVVO's `⟨l|F|l⟩`; its rows
  carry the LIVVOs' IAO coefficients under them, so the turn read brings
  their populations down too, and the canonical virtuals' valence
  characters come down with the eigensolves' flags.
- **`[scf.localization] mode = "ibo"` localizes over the intrinsic atomic
  orbitals over MINAO** (Knizia's Appendix C, every occupied column's,
  both blocks of an open shell over one set): S12 and S2 blocks of the
  host overlap of the basis and MINAO side by side, MINAO's functions
  normalized, S1⁻¹ as `X X` over the orthogonalizer's X and S2⁻¹ and the
  two Löwdin roots by one floored eigensolve, then the Pipek-Mezey sweeps
  over `C_IAO = IAOᵀ S C`'s populations, `C U` written back. An unwritten
  `exponent` is the mode's, 4 under `"ibo"` and 2 under `"pipek_mezey"`,
  a written one kept; an element MINAO does not carry, or more occupied
  orbitals than MINAO functions, is refused `Unsupported` at the budget,
  naming the element. `livvo = true`, in either mode, also builds the
  localized intrinsic valence virtual orbitals (Derricotte and
  Evangelista): the IAOs of every occupied column (MINAO placed under
  `"pipek_mezey"` too, its refusals `"ibo"`'s), the zero eigenvectors of
  `P = C_IAO C_IAOᵀ` as the VVOs over the IAOs, rotated to diagonalize
  `Vᵀ F V`, read off the SCF's virtual columns and energies, then the
  Pipek-Mezey sweeps at exponent 4 whatever the occupied orbitals' over
  their IAO populations, sorted by each one's Fock expectation value;
  held in the `Output`'s `livvo` with each canonical virtual's valence
  character `t_val` (Y's row norms) and each LIVVO's IAO populations by
  atom and angular momentum, written as `localization.json`'s `livvo`
  object and `localization_livvo.molden`.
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

The density-fitted ERI is a shared product with state of its own, one
object, `fb_integrals::df_eri::EriManager` (`fb-steps` holds the step and
re-exports it), which is `eri`'s `Output`, and its users call its methods:
`build_jk` is the one that works, J and K for a slice of densities into
the caller's matrices. This section is the model's contract with it; its
mechanics are on the items' rustdoc pages, each with its figures
([`documentation.md`](documentation.md), "Diagrams and animations"):
`EriManager` (what it holds, the host copy, the ERI buffer, sizing),
`EriManager::build` (B's build and its screen) and `EriManager::build_jk`
(a J/K pass), and the `df_eri` module doc lists every other call.

- **It is `eri`'s `Output`.** `eri`'s `mem_budget` allocates all of it
  (`EriManager::new`), summed with every other `Output` for the whole
  calculation ([`memory.md`](memory.md), "The budget").
- **Its readers declare it, like any `Output`.** A reader that calls
  `build_jk` also declares the manager's lock and every GPU's, and the
  wrapper takes them, the manager's first (`LockId`).
- **It never takes a lock.** The guards it uses come in `held`; its own
  state is only ever `try_lock`ed, under the manager's lock.
- **The caller owns its results.** `build_jk` writes the matrices it is
  passed, reads the densities it is passed, and keeps nothing of the
  caller's; a caller's own state (its DIIS, its Fock matrix) stays in the
  caller's scratch.
- **It takes a slice of densities**, each D or a factor of it
  (`Density`), and leaves the weighted sums of their J and K the caller
  asks for (`JkSum`).
- **A pass is whole when `build_jk` returns.** It joins the manager's
  streams before it returns: the wrapper does not know them.
- **The fragments come back through the collectives library, never
  through the host** (`fb_core_gpu::device::reduce`, over the clique
  `Locks::new` makes): an unordered reduce ("Reproducibility across
  placements").
- **B is built over pairs and contracted over aux functions**, its home
  the host heap and as many rows resident on each GPU as its memory
  leaves ([`memory.md`](memory.md), "Batched only"). No array in the
  DF-RHF chain has a Cartesian index.
- **The build is Schwarz-screened** at `[eri] schwarz_threshold`
  (`EriTable::schwarz_threshold`), at the unscreened bound's budget.
- **No derivative of B is stored** (`EriManager::gradient`,
  [`gradient.md`](gradient.md), "The manager's call").
- **What else reads B is a call of the manager**: `transform`, `lambda`
  and `coulomb_vector`, each with the least its plan hands the manager and
  its refusal (`*_least`, `*_fits`).

### What the model covers

The same model carries the rest of the C++ tree's methods: every length
is counted before anything runs, and a size known only at run time is
allocated at its bound ([`memory.md`](memory.md), "Batched only").

- **Repeated evaluations are replays** (`Run::replay`).
- **A calculation whose `Dims` change mid-run is a new DAG per segment**:
  a QM/MM run whose QM region moves, an active space that changes along a
  trajectory. Each segment pays setup and budget mode.
- **The sum is bounded by batching.** Every O(N³) tensor is batched under
  a step limit, so what stays alive as an `Output` is O(N²) matrices and
  active-space tensors ([`memory.md`](memory.md), "Batched only"). A
  chain the sum refuses has a remedy within the model: `Output`s packed
  by the same closure that packs scratch.

The chain's measurements are in [`measured/df_rhf.md`](measured/df_rhf.md).

### Vocabulary

Each word below means one thing in the step layer's sections of these
documents.

**The calculation**

| Word | Means |
|---|---|
| **step** | One node of the outer graph: a type with `mem_budget`, `compute`, `load` and `write`, one config table and one slot; it computes or it loads its files ([`step.md`](step.md), "What a step is") |
| **load** | Not built yet: a step filling its `Output` from its files in a previous run's `input` directory in place of its work, by its table's `load` ([`step_files.md`](step_files.md), "Loading") |
| **inner task** | A unit of a step's own work inside its body: one GPU's thread of a fan-out, one turn of its loop. Plain code, not a rustflow task, and not a step |
| **node** | A node of the outer graph; one per step, plus budget mode's final node |
| **wrapper** | The one generic function around every step's body: it makes the device current, takes the step's locks, calls `compute` or `load`, then `write`, syncs, and releases ([`step.md`](step.md), "The wrapper and the locks") |
| **`Output`** | What a step leaves on the MainBus: what other steps read, or what carries over a replay |
| **MainBus** | The one shared object: the config, `Dims`, the caps and counters, each GPU's `GpuResources`, and one slot per step |
| **slot** | A step's `RwLock<Option<Output>>` on the MainBus. Used only in this sense |
| **View** | What the body receives in place of the bus: the shared setup and the `Output`s the step declared it reads, and nothing else |
| **`Dims`** | Every count setup makes: `n_atom`, `n_ao`, `n_aux`, `n_occ`, and every array length a step needs |
| **setup** | Before the DAG: parse the config, the geometry and the bases on the host, fill `Dims`, make each GPU's `GpuResources`. Not budgeted |
| **budget mode** | The DAG run once with each node calling `mem_budget`: count, check, allocate. Then the final node |
| **dry budget** | Budget mode with no buffer allocated: setup and budget mode, exact lengths and the budget table, and no execute mode. Over `Backing::Cards` the configured cards' handles are made and their caps and solvers' work buffers read, so the table is the run's; over `Backing::Dry` no device is behind it. What `--budget-only` asks for, on the cards where one is visible ([`memory.md`](memory.md), "The final node") |
| **final node** | The last node of budget mode: packs step scratch, checks the totals, prints the budget table, accepts or refuses |
| **execute mode** | The same DAG with each node calling `compute` or `load`, then `write`. Allocates nothing |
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
| **step scratch** | Memory a step uses during its body and nothing reads afterwards |
| **slab** | One allocation of one kind on one GPU (or the host): a `HeapBuf<T>`, an `Output`'s buffer, or the scratch slab the final node packs |
| **region** | One step's part of the scratch slab, at an offset fixed by the final node |
| **layout** | A step's function from `Dims` and its options to the offsets of its **tenants**, the pieces its region holds |
| **tenant** | One typed piece a region or an `Output`'s buffer holds, carved by a `Span` of a layout. Its type is named by kind, then home: a lease's are `DeviceScratch` and `PinnedScratch`, an `Output` buffer's `DeviceTenant` and `PinnedTenant`. Never called a part: a part is a borrowed run of a device slice (`Part`, `PartMut`) |
| **lease** | The borrow of its region that the body receives, for the length of the body |
| **closure** | The DAG's transitive closure: which steps a path orders. Two regions may overlap only if the closure orders their steps |
| **lower bound** | The heaviest set of mutually unordered scratch declarations: no packing does better |
| **sum, fold** | For a calculation: every buffer alive at once (sum), and the peak with bytes reused perfectly (fold) |
| **allocation record** | The global allocator's record of large heap allocations made during a body, checked in the test tiers and measured, report-only, in the binary |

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
| **ERI buffer** | One device buffer per GPU within `[eri] mem_per_gpu`, owned by the `EriManager`: the build's ring of pair batches, then a pass's gather tables, a copy of each density's matrix on several GPUs, one matrix a sum, one aux batch's work and the pass's ring of aux batches |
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
`compute`, and each integral's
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
pinned staging and its `compute` allocates nothing of its size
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
worker without corunning, which is safe under the semaphores, and they
stay scoped threads: no step's inner work is a graph of the executor, and
no step waits by corun ([`step.md`](step.md), "The wrapper and the
locks"). It is the one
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
- **Bindings:** `fb-integrals-sys`, `fb-localization-sys`, `fb-recipes::bindings`, `fb-recipes::launch`, `fb-mp2::bindings`, `fb-mp2::launch`, `fb-ci::bindings`, `fb-ci::launch`, `fb-cc::bindings`, `fb-cc::launch`.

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
top-level module does; the permute-add's launch is `launch::einsum`, and
the block and the contraction over it, `fb_recipes::einsum`, forbid it
too. `fb-mp2` is laid out the same way over
`libfb_mp2_kernels.so`: its generated `bindings` and its `launch`, the
pair energies' safe call, hold `unsafe`, and the pair phase's block walk
over them forbids it; and `fb-ci` over `libfb_ci_kernels.so`, its
generated `bindings` and its `launch`, one submodule a kernel family,
holding `unsafe`, and its `strings` and `sigma` forbidding it; and
`fb-cc` over `libfb_cc_kernels.so`, its generated `bindings` and its
`launch`, the unpack's and the dressing's safe calls, holding `unsafe`,
and its `ccsd` forbidding it. There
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
body ([`step.md`](step.md), "What a step is", which says why a
computation that waits on the host for part of itself is two steps). A
launch is below the line: a launch wrapper allocates nothing and syncs
nothing. The named exceptions are each an `allow` at its call: a step
reading a solver's flag after its last enqueue, a step's `write` reading a
device array for its file after the step's last enqueue (the generic
write's download, `steps/src/files.rs`), the `EriManager`'s ring waiting
on one ring buffer's copy, the eri build's screen reading its record
bounds once per build (`Records::form`), a loop deciding on the host
reading its turn's scalars once per turn, and `sync_stages`' sync at a
stage's end (`Scope::end`) ([`rules/core.md`](rules/core.md), "Design").

## Open questions

To discuss:

- **Several nodes.** The commitment is to one node's GPUs. Keeping several
  nodes open cheaply is one rule: work on different GPUs communicates only
  through the collectives layer. B on one host's heap is the first thing
  that rule would have to answer.
- **A width several steps share**: AVAS's `ncas` shapes the DAG, and no
  one step's limit fits it, as `fb_core_gpu::budget::widest` fits one
  step's ([`memory.md`](memory.md), "Adaptive widths"). The alternative
  weighed (#1602) is a choice the DAG's builder reads, the plan rebuilt
  at the next option when the budget refuses; a width that changes a
  summation order would need a declared tolerance and a test at two
  widths.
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

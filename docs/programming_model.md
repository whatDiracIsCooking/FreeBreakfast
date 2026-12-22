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
over the DAG's edges on rustflow's `Executor`, then
`Ledger::finish` once ([`memory.md`](memory.md), "Finish").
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
  ([`step.md`](step.md), "Tables"): `Config` and its tables' items, and
  `fb_steps::plan`, the requests' closure over `Reads`. A relative path
  a key names is read against the config file's directory, never the
  working directory (`Config::parse`, `BasisTable::name`,
  `EriTable::aux_basis`, whose `"acCD"` is no path).
- **There is no `calculation` key** (`Config`), and every option of a
  run is a key of the config, with one name and no override, so the
  config is the full record of a run: the `free-breakfast` binary's
  command line is the config's path and `--budget-only` (its `main.rs`).
- **`[guess]` chooses the guess's density, the SAD density when
  absent**: `GuessTable`.
- **`[molecule]` sets the charge and the multiplicity, and setup counts
  the occupations**: `MoleculeTable::occupations` and `Dims`.
- **Setup is the unbudgeted host phase, and it counts**:
  `MainBus::setup`, `Dims::count` and `fb_core_gpu::budget::Backing`.
- **A host step builds on the host and uploads**, taking no lock: the
  overlap's, the core Hamiltonian's, the metric's and the guess's module
  docs, and `fb_core_gpu::device::Pending::and_upload`.
- **A library step takes its GPU's lock and enqueues on the guard's
  stream**: `fb_scf::Orthogonalizer`, the orthogonalizer's.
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
  is plain code in `compute`**: `LocalizationStep`'s module doc and
  `fb_localization`'s crate doc.
- **`[scf.localization] mode = "ibo"` localizes over the intrinsic atomic
  orbitals over MINAO, and `livvo = true` adds the localized intrinsic
  valence virtual orbitals**: `LocalizationTable`, `fb_localization::iao`
  and `fb_localization::livvo`.
- **The stability check is an all-GPU step after the SCF whose Davidson
  is `fb-scf`'s**: `StabilityStep`, `StabilityTable`, `fb_scf::stability`
  and `fb_recipes::davidson`; the cases behind `roots`' default and the
  start's all-pairs vector are in [`measured/scf.md`](measured/scf.md).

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

Every other word is defined where it lives: a step's in
[`step.md`](step.md) and `fb_core_gpu::flow`'s items, the budget's in
[`memory.md`](memory.md), "Words", a GPU's in
`fb_core_gpu::device::GpuResources` and [`gpu_layer.md`](gpu_layer.md),
"The runtime", the ERI's in `fb_integrals::df_eri::EriManager`.

**The calculation**

| Word | Means |
|---|---|
| **inner task** | A unit of a step's own work inside its body: one GPU's thread of a fan-out, one turn of its loop. Plain code, not a rustflow task, and not a step |
| **slot** | A step's `RwLock<Option<Output>>` on the MainBus. Used only in this sense |

**Memory**

| Word | Means |
|---|---|
| **column** | Where bytes are counted: **device** (a GPU's memory), **pinned** (page-locked host memory) or **heap** (ordinary host memory), each a column of the budget table. Never a kind: `Kind` is the two kinds of scratch alone ([`memory.md`](memory.md), "Words") |
| **slab** | One of the ERI tensors, B, G or X, and nothing else. A heap buffer is a `HeapBuf`, and finish packs scratch into scratch pools |
| **scratch**, **tenant** | One typed piece carved by a `Span` of a layout: of a step's lease, scratch (`DeviceScratch`, `PinnedScratch`); of an `Output`'s buffer, a tenant (`DeviceTenant`, `PinnedTenant`). Never called a part: a part is a borrowed run of a device slice (`Part`, `PartMut`) |
| **sum, fold** | For a calculation: every buffer alive at once (sum), and the peak with bytes reused perfectly (fold) |

**Density fitting**

| Word | Means |
|---|---|
| **aux basis** | The basis density fitting expands in, `[eri] aux_basis`, whose functions P index the metric (P\|Q) and B's rows: the aux functions, shells and primitives. Its partner is the **orbital basis**, `[basis] name`, whose functions are the AOs. "Fitted" is said of B and "the fit" of the solve, never of the basis |
| **pair column** | One orbital shell-pair function index μν of B, in spherical functions. Not used bare |
| **J/K pass** | One sweep over all of B building J and K for a set of densities |
| **records** | Per-primitive input data a kernel reads: centre, exponent, weighted coefficient |
| **work list** | Indices, one entry per unit of kernel work. `cells` is one of them, by name |

## CPU workers

A run's threads are few and fixed, and that is enforced rather than hoped
for: the step DAG runs on rustflow's executor, the host integrals on one
rayon pool, and an all-GPU step's inner work on `fan_out`'s scoped
threads. No step opens a pool or a thread of its own.

- **The host integrals run on rayon, and nothing else does.** One crate
  names rayon, `fb-integrals-host`: its `pool` module starts the threads,
  `fb_integrals_host::pool::HostPool`, which `fb-steps` starts in setup
  (`ResourcesTable::host_compute_threads`) and every host step calls
  inside (`Shared::host_pool`); its integral modules only submit tasks,
  each bitwise the same on any thread count. The crate needs the FMA
  target feature, which `.cargo/config.toml` sets for every member and
  its root refuses a build without. A host step writes its triangle into
  its pinned staging (`overlap_into` and its kin), so its `compute`
  allocates nothing of its size ([`memory.md`](memory.md), "The budget").
- **The executor, and its fan-out.** One `fb_core_gpu::flow::Executor` per
  process, `host_task_threads` workers wide and one more per GPU, since a
  device sync blocks its worker (`fb_steps::run`); `fb-core-gpu` is the
  one member that names rustflow. An all-GPU step's inner work is
  `fb_core_gpu::flow::fan_out`, the one place a step spawns, and no
  step's inner work is a graph of the executor ([`step.md`](step.md),
  "The wrapper and the locks"). Outside the layer, the stamp generator
  `tools/stamps`, which has no executor, runs its atomic SCFs on scoped
  threads of its own (its `compute`).
- **What is tested.** A run's threads are counted, which catches what a
  lint cannot, a linked library's own threads: `steps/tests/steps_threads.rs`
  a device-free run, a HIP build's host OpenBLAS pool joined in setup
  (`fb_core_gpu::device::single_thread_host_blas`), and
  `steps/tests/clique_threads.rs` a run with a clique, beside the
  collectives library's service threads.

## Capabilities are enforced by lints

Three things a step may not do are each held by named code: allocating is
a `Budget`'s, in `mem_budget` ([`memory.md`](memory.md), "The budget"),
spawning is `fb_core_gpu::flow`'s, and `unsafe` is a listed few crates'.
Each is a lint, in `Cargo.toml`'s `[workspace.lints]` or at a crate's
root, so a violation is a build failure in every invocation, the gates
and an editor alike, and not a convention a review has to remember.

**Spawning.** `clippy.toml`'s `disallowed-methods` bans `std::thread`'s
spawns everywhere but the items that allow them: `fan_out` ("CPU
workers"), `HostPool::new`, and `tools/stamps`' `compute`. rustflow's
executor spawns its own workers, out of clippy's sight, so the manifest
holds the pool crates: rayon is `fb-integrals-host`'s alone, rustflow
`fb-core-gpu`'s, and no member reaches another
(`doc_check/tests/thread_pools.rs`).

**`unsafe`.** The rebuild's `unsafe` is the FFI into `wwr-sys` and the
kernel libraries, and the code that wraps it. A crate on the list below
leaves rustc's `unsafe_code` at its default, and every other crate forbids
it with `#![forbid(unsafe_code)]` at its root, an attribute because Cargo
refuses a member that inherits `[workspace.lints]` and adds a
`[lints.rust]` table of its own.

An entry names a whole crate by its package name, or one top-level module
of a crate as `package::module`. A crate with a listed module does not
forbid `unsafe_code` at its root, since a module cannot allow back what
its root forbids; instead every other top-level module of it
(`src/<module>.rs` or `src/<module>/mod.rs`) carries
`#![forbid(unsafe_code)]` on a line of its own, and no source of the crate
outside its listed modules, the root included, holds `unsafe`. So a crate
holding `unsafe` may become a module of a neighbour
([`testing.md`](testing.md), "Selection: the workspace graph is the
selection graph"). The list is in two tiers:

- **Core:** `fb-core::log`, `fb-core-gpu::device`, `fb-core-gpu::budget`, `fb-core-gpu::bindings`.
- **Bindings:** `fb-integrals-sys`, `fb-localization-sys`, `fb-recipes::bindings`, `fb-recipes::launch`, `fb-mp2::bindings`, `fb-mp2::launch`, `fb-ci::bindings`, `fb-ci::launch`, `fb-cc::bindings`, `fb-cc::launch`.

What each listed crate or module holds is its crate's doc. A method crate
that needs a new library call adds a safe wrapper in a core or binding
crate rather than joining the list. `doc_check/tests/unsafe_code.rs`
reads the list, and fails a listed crate or module with no `unsafe` left,
so the list only shrinks.

Where `unsafe` is allowed, clippy's `undocumented_unsafe_blocks` requires
a `// SAFETY:` comment on every block, and `multiple_unsafe_ops_per_block`
keeps each block to one operation. Miri covers what a lint cannot, where
it can run ([`testing.md`](testing.md), "Sanitizers").

A library call reaches the crates above `core` through a safe wrapper,
not `wwr-sys` ([`gpu_layer.md`](gpu_layer.md), "The safe wrapper", "The
runtime"), so every crate above the core and binding crates forbids
`unsafe`. The clippy lints are in `Cargo.toml`'s
`[workspace.lints.clippy]`; `missing_panics_doc` among them holds part of
the always-on half of the `unsafe` rule ([`testing.md`](testing.md),
"Contracts are part of the spec").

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

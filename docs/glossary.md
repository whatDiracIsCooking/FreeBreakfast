# Glossary

One word for each concept of the tree, and the section that defines it.
An entry here is a pointer: the page it cites, or the item it names, is
the definition, and this page adds only which word is kept where the
tree uses two. A GPU's words are `fb_core_gpu::device::GpuResources`'
and [`gpu_layer.md`](gpu_layer.md), "The runtime".

## The budget's words

The budget's words are [`memory.md`](memory.md), "Words", and are not
repeated here: **resident** and **streamed**, `Resident`, `HeapBuf` and
**host**, **slab**, `release_pages`, `Kind`, **column**, **scratch** and
**tenant**, **scratch pool**, **row** and **line**, **share**, **live
bytes**, **finish**, **open** and **sealed**, **cap** and **limit**,
**config table** and **budget table**, **gpu** and **physical**, **J/K
call**, **sweep** and **stage**, **exceeds**.

## The step

| Word | Means |
|---|---|
| **step** | One node of the run's DAG: a name, a config table, a slot on the bus, a budget and a body ([`step.md`](step.md), "What a step is") |
| **`Output`** | What a step leaves for its readers, outliving it behind its slot's lock: the owner writes, a reader reads ([`step.md`](step.md), "What a step is") |
| **slot** | A step's place on the MainBus, `fb_core_gpu::flow::Slot`: its `Output` behind a lock used plainly. Used only in this sense ([`step.md`](step.md), "The unchanged items") |
| **MainBus** | The run's bus: every step's slot, in `fb-steps`, so it names every `Output` with no dependency cycle ([`programming_model.md`](programming_model.md), "The MainBus and its steps") |
| **`Reads`** | The steps a step reads, as a type; the DAG's edges are those and nothing else ([`step.md`](step.md), "The unchanged items") |
| **body** | A step's `compute`, or its `load` in place of it; with `write`, all the wrapper runs of it in execute mode ([`step.md`](step.md), "compute, load and write") |
| **wrapper** | The one function every body is entered and left by: the device made current, the locks taken, the sync and the write ([`step.md`](step.md), "The wrapper and the locks") |
| **lease** | A step's scratch, `Lease`, carved again by the body from the layout `mem_budget` declared ([`memory.md`](memory.md), "Step scratch") |
| **placement** | Where a step runs: the host, gpu0 alone, or every GPU (`Step::placement`); a **host step**, a **gpu0 step**, an **all-GPU step** ([`step.md`](step.md), "What it needs") |
| **inner task** | A unit of a step's own work inside its body: one GPU's thread of a fan-out, one turn of its loop. Plain code, not a rustflow task and not a step ([`programming_model.md`](programming_model.md), "Steps on rustflow") |
| **fan-out** | `fb_core_gpu::flow::fan_out`: an all-GPU step's per-GPU work, one scoped thread a GPU, the one place the layer spawns ([`programming_model.md`](programming_model.md), "CPU workers") |
| **step kind** | `StepKind`, a constant on the step: a method's energy, a property's target, a bound step, or an intermediate. Always "step kind", since a bare `Kind` is scratch's ([`step.md`](step.md), "Targets and intermediates") |
| **target**, **intermediate**, **bound step** | What a user asks for; a step planned only by closure, so work can run beside others, be shared or be loaded; a step tied to one method's solution with fixed `Reads` ([`step.md`](step.md), "Targets and intermediates") |
| **method** | A means of computing properties: it names which properties exist for it and the step each ends at, and holds no data ([`step.md`](step.md), "What a step is") |
| **property** | A derivative a method may implement (`[gradient]`, `[hessian]`, `[nac]`, `[cubic]`), one generic step a property ([`derivatives.md`](derivatives.md), "The property steps") |
| **demand** | The least bytes, device and pinned, a reader needs of a step it reads, the largest over its calls (`Step::demands`) ([`step.md`](step.md), "Demands and requests") |
| **request** | What a reader may ask of a producer beyond bytes, the producer's `type Request` ([`step.md`](step.md), "Demands and requests") |
| **fold** | The planner's merge of the planned readers' requests by the type's own `Request::fold`, and of their demands by the largest. Not a budget word ([`step.md`](step.md), "Demands and requests") |

## The DAG and its phases

| Word | Means |
|---|---|
| **plan** | The planned steps and their DAG, made once: closure, demands, the budget (`Plan`) ([`step.md`](step.md), "Planning is one pass") |
| **closure** | The requested steps, the steps their `Reads` name, and the optional steps a planned reader's options request ([`step.md`](step.md), "Planning is one pass") |
| **setup** | The unbudgeted host phase before the plan, which counts the dimensions (`MainBus::setup`, `Dims::count`) ([`programming_model.md`](programming_model.md), "The MainBus and its steps") |
| **budget mode** | `Plan::budget`: every step's `mem_budget` over the DAG's edges, then finish ([`programming_model.md`](programming_model.md), "Steps on rustflow") |
| **execute mode** | `Plan::execute`: every step's wrapper over the same edges, allocating nothing budgeted ([`programming_model.md`](programming_model.md), "Steps on rustflow") |
| **replay** | Execute mode again, into the same buffers and scratch (`Run::replay`) ([`programming_model.md`](programming_model.md), "Steps on rustflow") |

## The ERI managers

| Word | Means |
|---|---|
| **ERI manager** | `eri`'s `Output`: the density-fitted `EriManager` by default, the `ConventionalManager` under `[eri] mode = "conventional"`, whose methods its readers call ([`programming_model.md`](programming_model.md), "The EriManager"; [`conventional_eri.md`](conventional_eri.md), "The mode") |
| **B** | The fitted three-index tensor of density fitting, built over pairs and contracted over aux functions. "Fitted" is said of B and "the fit" of the solve, never of a basis ([`programming_model.md`](programming_model.md), "The EriManager") |
| **J/K call** | One `build_jk`: one sweep of the manager's ERI tensors, B or the slabs, building J and K for a slice of densities. The kept word ([`memory.md`](memory.md), "Words"); the identifiers and the written `jk_passes` key keep the retired one |
| **sweep** | One streaming read of a tensor ([`memory.md`](memory.md), "Words"). A solver's turn (CPHF, PCG, a CASSCF inner loop) is a second sense, always qualified, "PCG sweep", never bare |
| **aux basis** | The basis density fitting expands in, `[eri] aux_basis`, whose functions P index the metric (P\|Q) and B's rows. Its partner is the **orbital basis**, `[basis] name`, whose functions are the AOs ([`programming_model.md`](programming_model.md), "The EriManager") |
| **pair column** | One orbital shell-pair function index μν of B, in spherical functions. Not used bare ([`step_files.md`](step_files.md), "B's layout") |
| **records** | Per-primitive input a kernel reads: centre, exponent, weighted coefficient ([`memory.md`](memory.md), "Step scratch") |
| **work list** | Indices, one entry a unit of kernel work; `cells` is one, by name ([`memory.md`](memory.md), "Step scratch") |

## Gates and tiers

| Word | Means |
|---|---|
| **tier** | Where a check lives: 1 compile time, 2 contract, 3 CPU only, 4 one GPU, 5 several GPUs ([`testing.md`](testing.md), "Tiers: where a check lives") |
| **level** | How much of the DAG a test covers: unit, integration, end to end ([`testing.md`](testing.md), "Levels: how much of the DAG a test covers") |
| **contract** | A check on a function's arguments or result: a debug contract where only correctness rests on it, always on where memory safety does ([`testing.md`](testing.md), "Contracts are part of the spec") |
| **device case** | A test marked `#[ignore = "tier 4: needs a GPU"]`, run only where a device is seen ([`testing.md`](testing.md), "Selecting GPU tiers in cargo") |
| **slow case** | A case that returns at once under `FREE_BREAKFAST_FAST_TESTS`, so a run without the switch, the nightly's, runs it whole ([`testing.md`](testing.md), "Slow cases") |
| **link-free** | A member whose graph declares no `links`, tested in CI with no library built; the other members **link** ([`build.md`](build.md), "Build and test") |
| **affected crates** | The crates a diff changes and their reverse dependents, which the push gate tests ([`testing.md`](testing.md), "Selection: the workspace graph is the selection graph") |
| **gate** | A run named by when it runs: CI's `lint` and `link-free`, the **push gate** (`test.py push`, tier 4 on a card); each check has one enforcing home, and a **mirror** enforces nothing ([`testing.md`](testing.md), "Gates") |
| **nightly**, **weekly** | The box's timed runs: every case unskipped; the sanitizers, Miri and the mutants ([`testing.md`](testing.md), "The nightly", "The weekly run") |
| **bar** | A test's tolerance, fixed by analysis and met in one run ([`testing.md`](testing.md), "Acceptance criteria: one run, a bar from analysis") |
| **trip case** | A `should_panic` case kept only as a rule's check ([`testing.md`](testing.md), "Trip cases") |
| **register** | The rules and their checks, a **register row** each, one file an area; never a bare "row", which is a tensor's ([`rules.md`](rules.md), "Reading the register") |

## Retired words

| Retired | Kept |
|---|---|
| **J/K pass** | **J/K call** ("The ERI managers", above) |
| **sum**, **fold** of a calculation's buffers | **live bytes** and their peak ([`memory.md`](memory.md), "Words"); "fold" is the planner's alone ("The step", above) |
| **part** for a slice of a lease or a buffer | **scratch**, **tenant** ([`memory.md`](memory.md), "Words"); a part is a borrowed run of a device slice, `Part`, `PartMut` ([`gpu_layer.md`](gpu_layer.md), "The runtime") |
| **home**, **placed**, **held** for rows | **resident** ([`memory.md`](memory.md), "Words") |

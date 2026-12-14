# Rust rebuild: a step

**This page is the step's home.** It was written before its code, as the
contract the refactor's second milestone (config and `Step`) was built
against, and states what a step is as built, and how to write one. Each
item carries its state:

- **built**: the item is on main as described, with the PR or issue that
  built it.
- **not built**: the item is not on main, and the page is its
  specification; the item names what is missing. The property traits and
  the moves that wait on them ("Targets and intermediates") are such
  items: the milestone that was to build them stopped short of them
  (GitHub milestone 63), and they may still be built;
  [`derivatives.md`](derivatives.md) is their specification.

The four pages that described the step before it cite it rather than
restate it: [`design.md`](design.md), "A step's design", for the questions
every feature answers; [`programming_model.md`](programming_model.md),
"Steps on rustflow", for the layer the steps run on, and "Granularity";
[`step_files.md`](step_files.md) for what each step writes and the rules
of a load; and [`testing.md`](testing.md), "The steps' tests", for the
facilities the steps' tests use. Each rule this page states has a row in
[`rules/steps.md`](rules/steps.md), "The step contract", with its check, or marked
unenforced naming the feature the rule waits for
([`rules.md`](rules.md), "Enforced at birth").

It is written for someone adding a step or converting one: the definition,
the design questions, the config tables, the trait item by item, what the
step owns against what its method crate owns, what `steps/` tests, and
the steps of writing one.

## What a step is

**A step is one node of the run's DAG: one name, one config table, one
slot on the bus, a budget and a body.** Its
`Output` is what outlives it, behind a lock used plainly: the owner
writes, a reader reads. The steps it reads are a type, `Reads`, and
the DAG's edges are those and nothing else. It runs or it loads its files,
and either way it ends with its `Output` filled for every reader and the
files it writes complete on disk.

**A feature is a step only if** another step reads its `Output`, its
`Output` carries over a replay, or it has a config table of its own.
Otherwise it is code inside the step that needs it, in that step's
module's crate, and the design questions are asked of that step.

**A step is the smallest unit with its own budget and no host sync inside
its body.** A computation that must wait on the host for part of itself
is two steps, the wait the edge between them, which the wrapper's sync
after the body provides. The named exceptions stand, each an `allow` at
its call ([`programming_model.md`](programming_model.md), "Granularity"):
a solver's flag read after the last enqueue, the ERI ring's wait on one
ring buffer's copy, and a loop's read of its turn's scalars. Beside the
first sits `write`'s read of a device array for its file ("compute, load
and write"). A chain of launches on one stream is not a sync, so it stays
one step.

**What a step is not:**

- **Not the numerics.** A step file is a wrapper: it reads its options,
  budgets, reads other steps' `Output`s, and calls its method crate. The
  equations, the loops and the launches are in the method crate, which
  knows nothing of steps ("The step's side and the method crate's").
- **Not a method.** A method is a means of computing properties: it names
  which properties exist for it and the step each one ends at, and holds
  no data. Everything a run computes lives in step `Output`s. The property
  traits are not built and no subject of this page; a step needs only two
  facts of a method, given under "Targets and intermediates".
- **Not a kernel, a launch or a recipe.** Those are below the line: they
  allocate nothing and sync nothing
  ([`gpu_layer.md`](gpu_layer.md), "The runtime").
- **Not a scheduler.** A step opens no thread and no pool, takes no lock,
  and never sees which other steps the plan holds.

## The design questions

A step's design is its answers to the questions below, written into the
issue that scopes it before the code
([`design.md`](design.md), "Where a design lives"). Each row has the
three parts every question in [`design.md`](design.md) has: what the step
answers, where the answer is recorded, and what checks it. The first table
is what a step needs to run at all, and
[`design.md`](design.md), "A step's design", asks the questions this page
does not repeat (what it computes, what it says about itself, what it
writes, what it documents). The second table is what a step can exploit.

### What it needs

| Question | A step answers | Recorded | Checked by |
|---|---|---|---|
| Placement | The host, gpu0 alone, or every GPU | `Step::placement` | A declared lock of a GPU the step does not run on is refused in budget mode |
| Locks and streams | Which library handles it reaches, so which GPUs' locks and whether the ERI manager's; how many streams of its own per GPU | `Budget::locks` in `mem_budget`; `Step::STREAMS` | The body reaches a handle only through a guard in its `Held`; the lock of a GPU it did not declare panics at the reach |
| Memory | Per kind, device, pinned and heap: what its `Output` owns and its scratch, each a function of the dimensions, its options and the caps | `mem_budget`, which allocates the `Output` through the `Budget` and declares scratch as one layout the body carves again | Only a `Budget` allocates; a carve past the declaration panics; the allocation record fails a body that takes 1 MiB from the plain heap; a dry budget pins the lengths |
| Batching | Mandatory over any O(N³) or O(N⁴) tensor: the axis, the limit that picks the width, the least bytes that hold one batch ([`memory.md`](memory.md), "Batched only") | The limit, a key of the step's table; the width in `mem_budget`; the least as the step's demand on the step it calls into ("Demands and requests") | The limit a byte under the least refused; forced batches at the bar; the width and pass count the step logs |
| Host threads | Whether it submits to the host integrals' rayon pool; it opens no pool or thread of its own ([`programming_model.md`](programming_model.md), "CPU workers") | The `install` call in the method crate's body | The spawn lints; the run's thread count, counted exactly |

### What it can exploit

Every row is answered for every step, and an answer is one of two things:
built, or declined with a reason. A blank is not an answer.

| Question | A step answers | Recorded | Checked by |
|---|---|---|---|
| Other steps beside it | Does it read nothing, or little, so the executor can run it during device work? Independent host work is its own step. `hessian_shell`, which reads nothing and builds beside the SCF, is the model | `Step::Reads`: the fewer it names, the earlier it is ready | The DAG's edges; the two steps' spans in `timing.json` overlapping, read once |
| Host compute beside its own device work | Is there host work inside the step that can proceed while launches are enqueued? | The body's order: enqueue first, host work after, one wait at the end | The step's time against the sum of its parts, measured once |
| Transfers beside compute | Can uploads, downloads or the reduce onto gpu0 overlap the next batch on a second stream? The ERI ring is the model | `Step::STREAMS` above 1, and the ring's width in the step's table | A ring of one against the default at the step's bar; the pass's time at both, measured once |
| Disk beside compute | Can its files be written while downstream steps run? Declined for every step: the write stays in the step ("compute, load and write") | Nothing: no step answers otherwise | The wrapper, which writes before it releases |
| More cards | If it runs on gpu0 alone, is that the algorithm or the first implementation? | `Step::placement`, and the reason in the step's doc comment where it is gpu0 for now | Review |
| Lower precision | If it iterates, can early turns run in fp32, and what floor forces the switch? The mixed-precision J/K pass is the model | A key of the step's table and the switch rule in the method crate's doc comment | The mixed run against the fp64 one at the step's bar |
| An inner graph | What are the stages of its multi-GPU work? Per-GPU work is `fan_out`, one scoped thread per GPU. Work with stages (broadcast, per-GPU, reduce) is its manager's own code around a fan-out, in order on the step's task: no step's inner work is a graph of the executor, and nothing waits by corun ("The wrapper and the locks"). The fan-out's threads take no lock: the step holds them all. Heavy host work stays on the rayon pool | The `fan_out` call, in the body or its manager's | One GPU against many at the bar; the fan-out's scopes, each tagged with its GPU (`ScopeTime::gpu`) |

Two rules keep the second table honest:

- **Every answer is built, or declined with a reason**, in the step's doc
  comment, one line a row.
- **A claimed overlap is measured once**, and the number is in the PR that
  claims it. An overlap is read off two steps' start and end times, which
  each step's row of `timing.json` holds; the row has no flag for a lock
  found held, since a step waits for a lock before it begins ("The
  wrapper and the locks").

## Targets and intermediates

State: built (#2924): the kind is `Entry::KIND`, a
`StepKind`, an intermediate unless the step sets another; closure planning
reads `Energy` for the run's method (`Config::method`), and the write
default (`Config::writes`) reads the kind.

- **A target step** is what a user asks for: a method's energy, a property
  of the run's method, or a step bound to one method's solution.
- **An intermediate step** exists so work can run beside other steps, be
  shared between readers, or be loaded. In a run with a method it is
  planned only by closure, because a planned step reads it.
- **A step's kind is a constant on the step**, one of four: a method's
  energy, a property's target, a bound step, or an intermediate. Closure
  planning and the write default read it; the spelling of a table marks
  nothing.
- **The write default follows the kind.** A method's energy step writes
  its files by default wherever it is planned, requested or not: the
  SCF's `scf.json`, orbitals and orbital energies stay written under
  `[mp2]`, and MP2's under a later method above it. A property's target
  and a bound step are planned only by request, and write by default. An
  intermediate writes by default only where it is itself the request, in
  a run with no method; planned by closure it does not. `write` in the
  step's table overrides any of them.

Two facts of a method are all a step needs:

- **A property's target step is named by the method's impl of that
  property.** `[gradient]` requests the gradient of the run's method, and
  the method says which step that is. There is one step type a property,
  generic over the method, with one bus slot and one file set, which holds
  because a run plans the properties of one method. That is not built.
  **Until the property traits exist, a flat property table
  maps to its target step in one function**, a `match` on the run's
  method: `[gradient]` to `gradient` under the SCF, to `mp2_gradient`
  under MP2 and to `casscf_gradient` under the CASSCF (`[casscf]`,
  #3067; its gradient #3087), `[hessian]` to `casscf_hessian` under the
  CASSCF (#3108; a state average's root #3380; a dynamically weighted one #3111), and `[nac]` to `casscf_nac` under the
  CASSCF alone (#3091). Under the CASCI (`[casci]`, #3064), which
  implements no property, under the CASSCF for every flat property
  table but `[gradient]`, `[hessian]` and `[nac]`, and under every other method for
  `[nac]`, the table is refused by the missing-property message.
- **A bound step has no trait.** `scf.stability` and `scf.localization`
  are bound to the SCF's solution: fixed `Reads` on their method's step,
  their own options, the same meaning under any run's method.

## Tables

State: built (#2922, #2924). The `calculation` key is
removed, and one is refused by name at its line, the message naming the
tables that replace its value. A config's tables are the request, and
`fb_steps::plan` is their closure over `Reads`, the tables mapped onto
requests by one function, `requests` in `steps/src/lib.rs`, with the flat
property tables' `match` on the run's method; `plan` then refuses, by
rule 4, every table the closure does not hold, `[mo_store]`'s among them.
`[multipoles]` under `[mp2]` is MP2's, `Mp2MultipolesStep`, beside the
MP2 energy alone too: its read of `mp2_response` plans the relaxed
density's chain, `mp2_density`, `mp2_lagrangian` and `mp2_response`, so
the moments are the run's method's, as the rule says. `[gradient]` beside
MP2's `[hessian]` requests MP2's gradient, which the Hessian's plan holds
already.

### The spelling

```toml
[mp2]                 # the method: MP2, and its energy
[gradient]            # the gradient of the run's method
terms = true

[scf]                 # optional under MP2: tunes the SCF. Alone, the SCF run
[scf.stability]       # the SCF's stability check, under any run's method
roots = 5

[orthogonalizer]      # optional: only to change the eigenvalue floor
[core_hamiltonian]    # optional: only to load it from .npy
load = true
```

```toml
[overlap]             # no method table: the overlap step alone, written by default
```

| Spelling | What it names | Examples |
|---|---|---|
| Method table | Selects the method and requests its energy. Never implied: an SCF run writes `[scf]` | `[scf]`, `[mp2]`, `[casci]`, `[casscf]` |
| Flat property table | A property of the run's method | `[gradient]`, `[hessian]`, `[cubic]`, `[multipoles]` |
| Dotted table | A step bound to that method's solution | `[scf.stability]`, `[scf.localization]` |
| Flat intermediate table | With a method table: tunes, loads or writes a step the plan already holds. With none: requests the step | `[eri]`, `[orthogonalizer]` |

- **The method is inferred.** The method tables present must form one
  chain by `Reads`, and the top of the chain is the run's method: `[scf]`
  with `[mp2]` is MP2 with the SCF tuned. Two method tables that form no
  chain are refused. There is no top-level `method` key and no default
  method: with no method table the run has no method.
- **A run below a method is its tables.** With no method table, each table
  present is a request, planned with its closure: `[overlap]` alone,
  `[guess]` alone, `[eri]` alone with the metric it reads. Every
  intermediate has that run with no code of its own.
- **One method a run.** A property table appears once, so two methods'
  gradients cannot be written, and no output file needs a method in its
  name.
- **A dotted table is a key of its method's table.** In TOML,
  `[scf.stability]` is the key `stability` inside `[scf]`, so it reads as
  an SCF option and is still the step's own table. `[stability]` and
  `[localization]` become `[scf.stability]` and `[scf.localization]`
  (built, #2920), and a top-level `[stability]` or `[localization]` is
  refused by name, the message giving the new spelling.
- **A step's table name is `TABLE`, equal to `NAME` unless the step sets
  a dotted one**, or is `casscf_nac`, whose `TABLE` is `nac` (a listed
  exception of rule 1, below). `NAME` stays the step's node and its row of the budget
  table and of `timing.json`; the step named `stability` sets `TABLE` to
  `scf.stability`, and `hessian_response`, an intermediate, to
  `scf.response`. The registry of steps ("The registry") lifts each
  dotted sub-table out before its method's table is parsed, since the
  method's table refuses unknown fields: a `TABLE` is at most one dot
  deep, its head a table the registry parses, and the lift is by
  `TABLE` alone, whatever the step's kind. A dotted table written makes
  its method's table, at its defaults where the document writes no
  key of it.
- **A flat property reports the run's method, no more and no less.**
  `[multipoles]` in an MP2 run writes the MP2 relaxed density's moments
  alone. Not built: `Mp2MultipolesStep` still writes the SCF's moments
  beside them, until the property impls, not built either, drop them.
- **ROHF is an option of `[scf]`, not a method.** The SCF is one solver,
  one table, one step and one slot; the molecule's multiplicity picks the
  closed or the open shell, with no key. A property that does not support
  a reference refuses it through its own check at planning, with the
  message shape of the missing-property refusal below.

### The four rules

1. **Every step has exactly one table, named as the step, and every table
   names exactly one step.** An absent table means every default.
2. **A target's table is a request, and the plan is the closure of the
   requests over `Reads`.**
   - The method tables present form one chain, and its top is the run's
     method; with none, the run has no method.
   - A method table requests its method's energy.
   - A flat property table requests the property of the run's method, and
     is refused where that method does not implement it or the run has no
     method.
   - A dotted table of a bound step requests that step, and is refused
     where its method is not in the chain. Any dotted table carries its
     method's table: `[scf.stability]` makes `scf`. The step's kind
     decides whether its table requests, never the dot: `[scf.response]`
     is the table of an intermediate, `hessian_response`, and falls under
     rule 3.
   - With no method table, every table present is a request.
3. **In a run with a method, an intermediate's table only tunes**, dotted
   or flat. It sets options, `load` and `write`, and plans nothing. A method table below
   the run's method does the same, since closure already holds its step.
   A tuning table never changes what a run computes.
4. **A table for a step the plan does not hold is refused**, at the
   table's line, naming the step. It binds only in a run with a method:
   with none, every table is a request and none is left over.

That is four refusals, each with its own message:

| Refusal | Rule | The message names |
|---|---|---|
| A table that names no step | 1 | The table, at its line: a typo |
| A table for a step the plan does not hold | 4 | The step, at the table's line: a leftover table |
| A property the run's method does not implement, or a reference the property does not support | 2 | The property, the method, and what the method lacks |
| A property with no method table | 2 | The property and the fix: add `[scf]` |

A config with no step's table at all requests nothing and is refused as
the last row is.

**Rule 1's listed exceptions**, each until the property traits are built:

- **A flat property table under MP2, the CASSCF or NEVPT2 requests a
  step that has a table of its own.** `[gradient]`, `[hessian]` and
  `[multipoles]` request `mp2_gradient`, `mp2_hessian` and
  `Mp2MultipolesStep` under MP2, `[gradient]` and `[hessian]` request
  `casscf_gradient` and `casscf_hessian` under the CASSCF, and
  `[gradient]` requests `casscf_gradient` under `[nevpt2]`, behind
  `nevpt2_response` in `casscf_response`'s place (#3327, #3530;
  [`nevpt2_gradient.md`](nevpt2_gradient.md), "Steps"), by the `match`
  above, so one table names a step of another name; that
  table gives the step `terms` alone, its `load` and `write` refused
  beside the method, the files being the step's own table's.
- **`[nac]` is the table of `casscf_nac`**, a property the CASSCF alone
  implements (#3091): the step's `TABLE` is `nac`, not its name, so the
  table holds its options, `states`, `mult_ediff` and `use_etfs`, and its
  `load` and `write`; `requests`' `match` maps it under `[casscf]`,
  and beside `[nevpt2] quasi_degenerate` to `nevpt2_nac`, whose own table
  is `[nevpt2_nac]` (#3334), and refuses it under every other method.
- **`MultipolesStep` and `Mp2MultipolesStep` stay two types under one
  name**, `multipoles`.
- **`[hessian] cross_pair_threshold`** stays in the sum's table though
  `df_hessian` reads it ("A key lives with its step").

**Every step has a table.** `one_electron_cubic`, `df_cubic` and
`cubic_response`, which had none, each have one, `load` and `write`
(built, #2906).

**A step's own refusals stay the step's.** The conventional mode's
refusal moves out of `plan`'s list into each step that needs the fitted
tensor's derivatives, in its `mem_budget`, with one message shape
([`conventional_eri.md`](conventional_eri.md), "What refuses the mode").
The open-shell refusals stay in `fb-steps`' `bus` module until the
property impls, not built, take them. Built (#2922): `df_gradient`,
`df_hessian`, `hessian_response` and `mp2_df_gradient` each return
`Config::refuse_conventional`'s one message first, and beside the mode
`hessian_response` asks for no MO store, which holds the fitted tensor's
blocks, so a Hessian's refusal is `df_gradient`'s.

### A key lives with its step

**A key lives in the table of the step that reads it.** A property's table
is a request, so a solver key in it could only be tuned by asking for the
property; a later run that tightens the CPHF without wanting a Hessian
would have to write the table that requests one. A key only one method's
step reads sits in that step's table, and rule 4 refuses the table where
the step is not planned.

`[hessian]` was the case: the sum step's table, it carried keys for
three steps before the refactor's second milestone, which moved them:

| Key of `[hessian]` before | Read by | Where it goes |
|---|---|---|
| `tolerance`, `max_iterations` | The response's CPHF | `[scf.response]` |
| `mo_store_product`, `explicit_orbital_hessian` | The response, which requests the MO store from them | `[scf.response]` |
| `moment_derivatives` | The response and the sum | `[scf.response]`; the sum reads the response's `Output` |
| `first_order_fock` | Set by the cubic run for the response | No key: the cubic's kept-parts request ("Demands and requests") |
| `one_electron_bytes` | `hessian_shell`, whose store it caps | `[hessian_shell]` |
| `cross_pair_threshold` | `df_hessian` | Stays in `[hessian]`, the one listed exception: its move to `[df_hessian]`, with the step redrawn, is not built |
| `terms`, `load`, `write` | The sum step | Stay in `[hessian]` |

- **The response's table is `[scf.response]`**, the `TABLE` of the step
  named `hessian_response`, so its keys are renamed once. A top-level
  `[hessian_response]` is refused by name, the message giving the new
  spelling. The dot says whose solution the step works on, the SCF's;
  the step stays an intermediate, so the table tunes and requests
  nothing, and its files are not written by default.
- **A moved key under its old table is refused by name**, the message
  saying where it went, not as an unknown field.
- **A key every step of a method reads is the method table's.** `[mp2]
  frozen_core` and `[mp2] mem_per_gpu` are read by each of MP2's steps
  and stay in `[mp2]`.
- **A key a sum step shares with one producer is the sum's**, handed down
  as a kept-parts request ("Demands and requests"): `terms` of
  `[gradient]` and of `[hessian]`, which the sum requests of
  `df_gradient` and `df_hessian`. `[cubic] terms` is the sum's alone.
- **`[mp2] response_tolerance` moves to `[mp2_response] tolerance`**, and
  is refused under `[mp2]` by name.
- **A default that depends on the method is a reader's request, never the
  options' default.** The response's tolerance defaults to 1e-6; the MP2
  Hessian and the cubic each request a ceiling of 1e-10 of it ("Demands
  and requests"), and a value the user set is kept. `Options` stays a
  plain `Default`.

**Built (#2923).** The three tables' `Options` are
`HessianResponseTable` (`[scf.response]`), `HessianShellTable`
(`[hessian_shell]`) and `Mp2ResponseTable` (`[mp2_response]`), each in
an `options` module beside its step; the sum reads the moments' order
from `HessianResponseOutput::highest`, and its budget, which has no
`Output` to read, from `[scf.response]`. A moved key is refused by
`fb-steps`' `bus` module from one list beside the retired keys', the
old table, the key and its new spelling, at the key's line:
`config:<line>: [hessian] tolerance is now [scf.response] tolerance`.
Where a calculation does not read a dotted table, its refusal names the
dotted table, not the head it made.

## The trait, item by item

A step implements two traits, split by what each may name, and no more.

- **`fb_core_gpu::flow::Step`** holds the items the wrapper and the
  planner call: `NAME`, `Output`, `Reads` with its optional read,
  `STREAMS`, `slot`, `placement`, `mem_budget`, `demands`, the request
  type, `compute`, `load` and `write`. It names no config, so `core/`
  stays self-contained ([`design.md`](design.md), "What it depends on,
  and what depends on it").
- **One trait of `fb-steps`** holds the items that name the config:
  `Options`, the file list, the kind, `TABLE` and the report. It is
  `Entry`, in `steps/src/registry.rs`, with `Options` (#2906).

**Signatures are the building PR's.** This page fixes each item's name,
what it is handed and what it promises, and each PR that built one
amended the page with what it settled: the optional read's
(`View::read_optional`, "Reads and the optional read"), `demands` and the
request's ("Demands and requests"), `Options`' ("Options"). An item not
yet built is settled the same way.

| Item | Trait | What it is | State |
|---|---|---|---|
| `NAME` | `flow::Step` | The step's name: its node and its row of the budget table and of `timing.json` | built |
| `Output` | `flow::Step` | What outlives the step: what other steps read, or what carries over a replay. `'static`, so it holds no lease | built |
| `Reads` | `flow::Step` | The steps whose `Output`s the step reads, a tuple of step types: the DAG's edges | built |
| `Option<S>` in `Reads` | `flow::Step` | An optional read | built (#2905, #2910) |
| `Options` | `fb-steps`' | The step's table as a type | built: `type Options: Table` on `Entry`, `StepTable` for the tables of `load` and `write` alone, every table with keys of its own its step's type, `[mp2]` the last (#2913) |
| `STREAMS` | `flow::Step` | The streams of its own on each GPU it spans, 1 by default | built |
| `slot` | `flow::Step` | The step's slot on the bus | built |
| `placement` | `flow::Step` | Host, gpu0 or every GPU; the host by default | built |
| `mem_budget` | `flow::Step` | Allocates the `Output`, declares scratch and locks | built; it reads the folded demand (#2908) and the folded request (#2919) from its `Budget` |
| `demands` | `flow::Step` | The least bytes the step needs of a step it reads, and its request of that step; nothing by default | the bytes built (#2908), every reader of `eri` declaring its own (#2914); the request built (#2919) |
| The request type | `flow::Step` | `type Request`: what a producer's readers may ask kept or tightened, with its fold; `()` for a producer with none | built (#2919): `hessian_response`'s `ResponseRequest`, `df_gradient`'s and `df_hessian`'s `Terms`, `()` every other step's |
| `compute` | `flow::Step` | The step's work | built (#2907) |
| `load` | `flow::Step` | Its files read in place of the work, into the same buffers | built (#2907), with no default (#2921) |
| `write` | `flow::Step` | Its files written from its `Output` | built (#2907), with no default (#2921) |
| The file list | `fb-steps`' | Each file's name, shape and accessor, declared once | built (#2907), `Entry::files`, a `File` each, with no default; the `eri` step's slabs declared as its own (`files::own`), every other step's walked by the generic load and write (#2921) |
| The kind | `fb-steps`' | A constant: a method's energy, a property's target, a bound step, or an intermediate | built: `const KIND: StepKind`, `StepKind::Intermediate` by default; closure planning reads `Energy` for the run's method and `Config::writes` reads the kind for the write default (#2924) |
| `TABLE` | `fb-steps`' | The step's table name, `NAME` unless the step sets a dotted one | built: `const TABLE: &'static str`, `Self::NAME` by default, which every step keeps but the bound steps, `"scf.stability"` and `"scf.localization"` (#2920), and `hessian_response`, `"scf.response"` (#2923), and `casscf_nac`, `"nac"` (#3091) |
| `lines`, `timed` | `fb-steps`' | What the step says after execute mode, from its `Output` and from its scope rows; nothing by default | built |

### The unchanged items

`NAME`, `Output`, `Reads`, `STREAMS`, `slot`, `placement` and `mem_budget`
kept the meaning they had before the refactor's second milestone. What
holds of them:

- **A `Step` is a unit struct named by value.**
- **The declaration is the edge.** `View::read` compiles only for a step
  in the reader's `Reads`. The builder makes the DAG's edges from those
  tuples and nothing else, so a read with no edge behind it does not
  build. A step the plan does not hold is not in the DAG, and `Dag::build`
  refuses a step that reads one, naming both, before anything is
  budgeted; so is a step added twice, and a cycle.
- **`mem_budget` reads the dimensions, the step's options and the caps**,
  never another step's `Output` and never the set of planned steps. It is
  the only item given a `Budget`, so the only one that allocates.
- **The body is handed the `Output`, a `View`, the guards the wrapper took
  (`Held`), its streams and its scratch (`Lease`)**, and no `Budget` and
  no bus, so it allocates nothing budgeted and takes no lock.

### Options

State: built (#2906) for the tables of `load` and `write` alone, the
three cubic part steps' among them, (#2912) for `[gradient]`,
`[hessian]` and `[cubic]`, (#2911) for `[guess]`, `[eri]`, `[scf]`,
`[scf.stability]`, `[scf.localization]` and `[multipoles]`, and (#2913) for
`[mp2]`: every table is its step's `Options`, and the optional tables'
registry in `bus` is gone.

`type Options` is the step's table: a serde type whose fields are the
step's keys, each documented with its default and unit, and whose
`Default` is the absent table. Rule 1 is then held by the type: a step
has one `Options`, and the config's tables are the steps' `Options` and
nothing else, so the registry of optional tables in `fb-steps`' `bus`
module goes. Every `Options` carries `load` and `write`
([`step_files.md`](step_files.md), "Config"); a step with no key of its
own has those two alone. The table sits in the step's file, beside the
step.

What #2906 settled:

- **`type Options: Table`** on `Entry`, `Table` the small trait of
  `steps/src/registry.rs` that gives the registry what every table has:
  `load(&self) -> bool`, `write(&self) -> Option<bool>` and a defaulted
  `check(&self, &Config, &Dims) -> Result<()>`, setup's refusal of a
  value out of range, whose message names the table's line. It requires
  `DeserializeOwned + Default + Clone + Debug + Send + Sync`; the type
  itself carries `deny_unknown_fields`. A step with `load` and `write`
  alone takes the one shared type, `StepTable`, rather than a copy of
  it.
- **The parse.** `Config` lifts each top-level table a registry row's
  `TABLE` names out of the document before the rest is parsed as
  `Config`'s own, and parses it into the row's `Options` (`Tables`): the
  defaults where the document has no such table, and for each whether it
  was written and its `<file>:<line>`. A top-level key no row and no
  field names is refused at its line, naming it, its list of what was
  expected naming the rows' tables too.
- **The accessors.** `shared.options::<S>() -> &S::Options` is the one a
  step reads; `config.written::<S>()` says whether the document had the
  table, which with the key gone is whether the config asks for it (the
  crate's `Config::method` the run's method from them); `Config::loads` and `Config::writes` read the row's `load` and
  `write`. A test that builds a config in code sets a table with
  `Config::set_table(table, keys)`, the keys parsed as the document's,
  and reads or changes a key of a parsed one with
  `Config::options::<S>()` and `Config::options_mut::<S>()`, which leave
  whether it was written as it was. `Entry` is public in a private
  module for that alone: no crate outside names it. `written` and
  `requests` are public for the same reason, a doc test or a test
  outside asking what an `Option` on `Config` answered by being there.
- **The table sits beside the step**, in the step's file, or where that
  file is at its length's ceiling (`doc_check/tests/step_file_length.rs`)
  in the module its family shares: `[hessian]` in `hessian/mod.rs`,
  `[cubic]` in `cubes.rs`; or, where the step's file has no such module
  beside it, in an `options` module of its own under the step's
  directory: `[eri]` in `eri/options.rs`, `[scf]` in `scf/options.rs`,
  `[scf.localization]` in `scf/localization/options.rs`, `[scf.stability]` in
  `scf/stability/options.rs`, `[multipoles]`, both multipoles types'
  `Options`, in `multipoles/options.rs`, and `[mp2]` in
  `mp2/options.rs`, since `energy.rs` and the family's `mod.rs` would
  each pass the cap with it. `[guess]` is in `guess.rs`.
- **`[mp2]` is the method's table.** `frozen_core` and `mem_per_gpu`,
  which every MP2 step reads, are `Mp2Step`'s `Options`, and the other
  steps read them through `shared.options::<Mp2Step>()`; their own
  tables hold `load` and `write` alone (`StepTable`).

### Reads and the optional read

State: built (#2905) for `mo_store` and (#2910) for `mp2`'s read of
`mp2_density`; the refusal of an unrequested table with the registry.

**An optional read is `Option<S>` in `Reads`.** `view.read_optional(S)`
reads it and returns an `Option`: the `Output` where `S` is planned,
`None` where it is not, its slot never budgeted; `view.read(S)` does not
compile for it, nor `read_optional` for a required read. `Dag::build`
makes its edge where `S` is planned and neither an edge nor an error
where it is not. Each element of `Reads` is a `Reading`, a step by a
blanket impl and `Option<S>` by one impl beside each bus, since
coherence refuses the second blanket impl in `fb_core_gpu::flow`, and
`ReadSet::names` reports each name with whether it is optional. It
replaces the planned-but-idle step `mo_store` was: planned wherever
`df_gradient` or the Hessian was, empty and unlocked where nothing
wanted it, its readers testing for an empty `Output`.

- **An optional read alone plans nothing.** `df_gradient` reads
  `Option<MoStoreStep>`: it takes the store's occupied block where another
  step had the store built, and runs its own first pass otherwise.
- **A reader requests the step from its own options, yes or no.**
  `hessian_response` requests the MO store from `mo_store_product` and
  `explicit_orbital_hessian`, so it knows whether the store is planned
  without asking the plan. The item is `fn requests(shared: &Shared) ->
  Vec<&'static str>` of `Entry`, the optional reads it asks for by name,
  none by default (#2922). `[mo_store]` setting `write` or `load`
  requests nothing. `casscf_df_gradient` and `casscf_df_hessian` request
  `casscf_response` from `[casscf] nroots` past one (#3088, #3380), so
  a state average's gradient and Hessian plan its z, and the steps after
  them read it as an optional read.
- **A table for an optional step no reader requested is refused**, by
  rule 4: `[mo_store]` with no requesting reader.
- **A reader budgets for the case without.** `mem_budget` does not learn
  whether an optional read is planned unless the step's own options
  requested it. `df_gradient` charges the same bytes either way; the
  store's block only skips a pass.
- **`mp2` reads `Option<Mp2DensityStep>`.** Where a gradient or Hessian
  chain plans `mp2_density`, whose pair walk yields the energy, `mp2`
  takes the energy and the pair energies from it; elsewhere it walks the
  pairs itself. `mp2` alone writes `mp2.json` and `pair_energies.npy`,
  and `mp2_density` stops writing them. So `[mp2]` requests its method's
  energy by rule 2 with no case in the planner, one pair walk and one
  writer of each file ([`mp2_gradient.md`](mp2_gradient.md), "Steps").
  `mp2_density`'s load reads no energy, so after it `mp2` walks the
  pairs itself, and `mp2` charges its pair phase's scratch either way.

### Demands and requests

State: the bytes built (#2908), every step that calls the ERI manager
declaring its own (#2914); the request type built (#2919). `eri`'s
`mem_budget` makes the manager at the folded demand alone.

**The signatures.** `fn demands(shared: &B::Shared, gpus: usize, on:
&mut Demands<'_, B, Self>)`, empty by default, and in it
`on.bytes(step, device, pinned)` once per producer, `step` the producer
for a required read and `Some(step)` for an optional one, bound by `Has`
as `View::read` is. The fold is a `fb_core_gpu::budget::Demand`: the
largest `device` and `pinned` bytes, each with the reader that set it
(`device_by`, `pinned_by`, `None` where no reader declared), which
`mem_budget` reads from `budget.demand()`. `Plan::demands` returns every
step's fold, for a test.

**A reader declares its demand.** `demands` is a defaulted item that
states, for a step in the reader's `Reads`, the least bytes, device and
pinned, the reader needs of it: the largest over the manager calls the
reader makes. It is a function of what setup filled and the GPU count,
as each least-batch function is, and it compiles only for a step in
`Reads`, by the bound `View::read` uses.

- **The planner folds, the producer reads.** The planner takes the largest
  demand over the planned readers and hands it to the producer in its
  `Budget`. `eri`'s `mem_budget` takes the folded least, refuses a
  `mem_per_gpu` under it, naming the reader that set it, and makes the
  manager. It imports no downstream module.
- **A demand belongs to the step that makes the call.** The explicit
  orbital Hessian's and the MO product's least are `hessian_response`'s
  calls, and `mo_store` declares its build's alone; the DF-MP2
  gradient's steps each declare their own calls', `mp2_lagrangian` and
  `mp2_df_gradient`. A basis past the derivative kernels' reach declares
  no derivative call's demand: the step refuses it.
- **An undeclared demand is caught on any molecule.** The ERI manager
  keeps the folded demand it was made at, and each of its calls compares
  its own least with it: a debug contract, so a reader that calls the
  manager without declaring fails on water in every gate. Without it the
  default buffer, 2 GiB at least, hides the omission on every test-sized
  molecule ([`memory.md`](memory.md), "Demands"). A derivative call,
  whose batch its caller picks, checks its least batch: one atom, one
  column, one GPU.

**A producer may define a request type**: what a reader may ask of it
beyond bytes. Stable Rust has no default for an associated type, so every
step writes the item, and a producer with nothing to ask writes
`type Request = ();`. A reader states its
request beside its bytes in `demands`; the planner folds the planned
readers' requests with the type's own fold; the producer reads the result
from its `Budget`. One request type a producer.

What #2919 settled:

- **`type Request: Request`** on `flow::Step`, `Request` the small trait
  of `fb_core_gpu::flow`: `Default + Clone + Send + Sync + 'static` and
  `fn fold(&mut self, other: Self)`, `()` implementing it. `Clone`, beyond
  this page's bound, because the producer reads its fold by value.
- **The reader's side**: `on.request(step, value)` in `demands`, `step`
  named as `on.bytes` names it and bound by `Has` the same way, `value`
  the producer's `Request`.
- **The producer's side**: `budget.request::<Self::Request>()` in
  `mem_budget`, the `Default` where no reader asked; and
  `on.requested()` in its own `demands`, the fold whole, since the planner
  calls every reader's `demands` before its producer's (the topological
  order reversed): a least that depends on what the producer keeps
  (`hessian_response`'s fitted passes) reads it there.
- **For a test**: `Plan::request(step)` returns a producer's fold, and
  `Dag::request(step, value)` adds a request by hand to a plan made by
  hand that holds the producer without the reader.
- **Files a request decides are not in `Entry::files`.** Setup checks a
  load's files before the plan exists, so `hessian_response`'s list is
  the set of no request, and its load and write walk the set of the
  request its `Output` was budgeted at.

| Request | Fold | Cases |
|---|---|---|
| Kept parts: named parts of the producer's `Output` a reader needs kept | Union | The separate terms a sum step with `terms` set asks of `df_gradient` and `df_hessian` (`Terms`); the whole MO stacks the MP2 Hessian's amplitudes and response ask of `hessian_response` and the first-order stacks the cubic's three readers of it ask (`ResponseRequest`); later the MO store's blocks |
| A tolerance ceiling | The tightest | The 1e-10 the MP2 Hessian and the cubic each ask of the response's CPHF, whose default is 1e-6; a value the user set is kept |

**No step sees the planned set.** Neither `mem_budget` nor `demands` is
handed it. A producer learns of its readers only through the folded
demand and request, and a reader of an optional step only through its
own options.

### compute, load and write

State: built (#2907, #2915, #2916, #2917, #2918, #2921). `load` and
`write` are items with no default (#2921), so a step without them does
not compile, as one without its file list does not; a step that never
loads or writes, a test's probe, says so in its own two items.
Converted:
`overlap`, `metric`, `core_hamiltonian`, `orthogonalizer`, `guess`,
`hessian_shell`, `one_electron_gradient`, `one_electron_hessian`
(#2907); `eri`, `scf`, `stability`, `localization`, both `multipoles`
types and `mo_store` (#2915); the cubic's four, `one_electron_cubic`,
`df_cubic`, `cubic_response` and `cubic` (#2917), the last's record a
`File::record` (#2921); MP2's eleven, `mp2_pairs`, `mp2`, the
gradient's five and the Hessian's four (#2918); and the DF-RHF
gradient's and Hessian's, `df_gradient`, `gradient`, `df_hessian`,
`hessian` and `hessian_response` (#2916); and `casci` and `casscf`, born
so (#3064, #3067), as are the CASSCF gradient's `casscf_df_gradient` and
`casscf_gradient` (#3087), `casscf_response` (#3088; its dynamically
weighted solves #3090) and `casscf_nac` (#3091), and the CASSCF
Hessian's `casscf_df_hessian` (#3107), `casscf_hessian_response` and
`casscf_hessian` (#3108). The bus says which
step loads and which writes (`Bus::loads`, `Bus::writes`, false by
default; the `MainBus` answers from `Shared::loads` and
`Config::writes`), so `flow` names no config.

**The wrapper picks `compute` or `load`.** On a plan's first execute a
step whose table sets `load` loads; any other step, and every step on a
replay, computes ([`step_files.md`](step_files.md), "Loading"). Both fill
the same buffers of the same `Output`, and a loaded `Output` equals the
computed one field for field. Both are handed the
`Output` by exclusive reference, the `View`, the held guards, the
streams and the scratch lease. A step never tests whether it loads.

**The wrapper calls `write` at the step's end**, when the step writes,
after `compute` or `load` has returned without error, under the step's
locks, before the step-end sync and the release. It is an item of the
trait and not a node of its own: a step runs or loads, and its files are
on disk before any reader starts. A `compute` or `load` that fails writes
nothing. A replay computes again and writes again.

- **`write` takes what `compute` took and nothing `compute` returns:** the
  `Output` by shared reference, the `View`, the held guards, the streams
  and the scratch lease. It writes what the `Output` holds. A loaded step
  therefore writes like one that ran.
- **A JSON record is built from the `Output`.** Every field of the SCF's
  `scf.json` is in the loop's outcome, which `ScfOutput` holds, or in the
  dimensions; `write` builds the record from them.
- **An array that lives only on a device is downloaded in `write`, and
  only then**, as the orthogonalizer's X is. The open shell's Fock
  matrix is on gpu0 in `ScfOutput`, and the SCF's `write` downloads it. A
  step that does not write downloads nothing. The wait on that download
  is a host sync inside the step, and is named as one: `write`'s read of
  a device array for its file, after the step's last enqueue, the same
  site as a solver's flag read after the last enqueue
  ([`gpu_layer.md`](gpu_layer.md), "The runtime").
- **`write` relies on nothing scratch held when `compute` returned.** The
  lease is its staging, no more: the wrapper leases the step's region
  again for it, nothing carved, so a write may carve what the body
  carved. What the body enqueued may still be in flight, so a write's
  device read first joins every stream of the step on that GPU into the
  one it reads on (the generic write's `end_stream`).
- **The GPUs are held through the write.** The default writes are n²
  arrays and small JSON; the big stores (`b.npy`, the MO store, the
  fitted pairs, the MP2 Γ) write only when asked.
- **The write is timed apart from the work**, a field of the step's
  timing row beside the body's and the sync's: `StepTime::write`, zero
  for a step that does not write, `write` in `timing.json`.

Why not a write node after the step: the `Output` would stay alive and
unmodified until written, raising the budget's peak exactly for the big
stores, whose writes are the slow ones; a device `Output`'s write needs
a download, so the node would take a GPU lock and a stream and contend
with the work it was meant to overlap; and a crash downstream could lose
a file the blocking write would have saved.

### The file list

State: built (#2907) for the list, `Entry::files` returning a
`steps::files::File` each, and the generic `files::load` and
`files::write`, which every step uses (#2921). The
`eri` step's files are its manager's slabs behind their lock, so it
declares them by name and shape too and keeps a `load` and a `write` of
its own over that list: its load is the manager's, which does the rest
of the build beside the file, and its write writes each slab whole as
it lies.
A `File` is one of: a host array of the `Output` (`File::host`, its two
accessors and its order, C or Fortran), written as held and read in
place; a device array (`File::device`, each GPU's copy from gpu0),
downloaded from gpu0 through the step's pinned staging when written and
uploaded to every copy when loaded, the staging declared by
`files::declare_staging` in the step's `mem_budget`; and a JSON record
(`File::record`, a function building the record from the `Output` and
the shared setup and one reading the parsed record back into the
`Output`), checked at setup for its presence alone, a field it lacks or
a record not the config's an `InvalidConfig` of the load naming the
step's table and the file; and a text report (`File::text`, a function
writing it from the `Output` and the shared setup into the generic
write's temporary file), written and never read back, so neither loaded
nor checked by a load: the localization's `localization.molden`; the MP2 steps' records are such, and the
SCF's, the stability check's, the localization's and the multipoles', while `cubic` declares `cubic.json` as its
own beside its arrays and its `load` and `write` read and write it after
the generic ones. A step whose load forms a part from what it read
(`mp2_response`'s relaxed density in the MO basis, the MP2 Hessian's
parts' sums) or runs the rest of its work on it (`mp2_hessian`'s
harmonic analysis, as `hessian`'s and `casscf_hessian`'s do, the
intensities from the dipole derivative it read) keeps a `load` body that calls
the generic one first; `hessian_response`'s rebuilds its J/K weights
before it. A file the `Output` holds only at a reader's request
(`hessian_response`'s whole stacks, and S^x and `F^[x]` the cubic
asks) is declared kept where the `Output`, which records the request it
was budgeted at, says it holds it (`File::kept`): the generic load and
write take it there alone, and setup's `check_load`, which sees no
request, passes it by, so the step's `mem_budget` checks it
(`files::check_kept`). The two gradient steps' `gradient.json` is one
builder's, `steps::gradient::record`, and a record's `set` reads its
fields through `files::read_back`. A step that loads its files beside
other pinned tenants of its own lays them out after the staging
(`files::staging_bytes`): the SCF's loop layout opens with the Fock
matrix's staging, which its load carves beside the loop's C, ε and D
before the loop rebuilds D from C.
A host-built step (`overlap`, `metric`, `core_hamiltonian`,
the SAD `guess`) declares its file as its host copy, kept when it
writes, and keeps a `load` body of its own, which packs the file's
triangle into its staging and uploads it: the rebuilt part. So does
`cubic`, whose `load` transforms the tensor it read into the normal
modes again. The cubic's three part steps' terms are host arrays in C
order (`cubes::cube_files`), so they write no `load` or `write` body
but the two calls of the generic ones.

**A step's files are one declarative list**: each file's name, its shape
from the dimensions and the options, and the accessor of the `Output`'s
part it holds. One generic load and one generic write walk it, in place
of each step's own. A step whose files are host arrays its `Output` holds
then writes no `load` or `write` body at all. What the list must cover:

- **A JSON record beside the arrays**, built from the `Output` and read
  back into it.
- **A set that depends on the options and requests**: the response's
  whole stacks only where a reader asked them kept, an open shell's
  `fock.npy`.
- **An array on a device**, downloaded for the write and uploaded by the
  load.

The rules of [`step_files.md`](step_files.md), "Writing", "Loading", stay:
all or nothing, sizes checked at setup from headers alone, each file
under a temporary name then renamed, no fsync.

The generic load and write are in `steps/src/files.rs`, not in
`steps/src/steps/mod.rs`: that file is under the 400-line cap ("The
step's side and the method crate's") with no ceiling of its own.

### The registry

State: built (#2904, #2906, #2913, #2922): the step list and the registry's rows, holding each step's
name, `TABLE`, kind, the names it reads, its report, which the run's
report reads (`REPORTS` is gone), and its table's parse, defaults,
`load`, `write` and check, which the config reads for the tables of
`load` and `write` alone (#2906) and every other table (#2913), and its
`Entry::requests` and its `add` into a DAG, which the closure reads
(#2922): `plan`'s `add` calls are gone, and it adds the closure's rows in
the list's order, so the list's order is the DAG's topological order, the
budget table's rows and the report's lines. The registry's tests hold
every step type of the sources to one row of the list and every planned
step to its row.

**One registry of steps, built from one step list**, replaces the three
lists, `REPORTS`, the optional tables' rows and `plan`'s `add` calls.
The two multipoles types, the listed exception, are two rows of one
name, and a lookup by name takes the one the plan holds, told apart by
the steps each reads. From each step's two impls it holds the step's `TABLE` and `Options` for
parsing, its kind for closure planning and the write default, its
`Reads` for the closure, its file list for setup's checks of a load, and
its `lines` and `timed` for the run's report. A new step is one entry in
the list, and a step in the list cannot be without its table, its files
or its report. The list and the registry are in `steps/src/registry.rs`,
outside the directory the 400-line cap scans.

**EOM-CCSD's three steps** ([`eom_ccsd.md`](eom_ccsd.md), "Steps";
`eom` built (#3546); not built: #3490, #3491) join the list after `ccsd` and `ccsd_lambda`,
in the chain's order `eom`, `eom_left`, `eom_transition`:

| Step | `TABLE` | Kind | Reads |
|---|---|---|---|
| `eom` | `eom`, a flat method table above `[ccsd]` (rule 1, no exception) | a method's energy: the run's method is EOM-CCSD | `scf`, `mo_store`, `ccsd` |
| `eom_left` | `eom_left`, `load` and `write` alone | an intermediate, planned by `[eom] properties = true`'s request | `ccsd`, `eom`, `mo_store` |
| `eom_transition` | `eom_transition`, `load` and `write` alone | an intermediate, planned by `[eom] properties = true`'s request | `scf`, `ccsd`, `ccsd_lambda`, `eom`, `eom_left` |

EOM-CCSD implements no flat property, so `requests`' `match` refuses
`[gradient]`, `[hessian]`, `[cubic]`, `[multipoles]` and `[nac]` beside
`[eom]` by the missing-property message, as under the CASCI, and rule 4
refuses `[eom_left]` and `[eom_transition]` where `properties` is not
true.

## Planning is one pass

State: built (#2905, #2909, #2922): `fb_steps::run` makes setup, the plan
and the budget once, the plan the closure of the requests; the refusal under an unset `[mp2] mem_per_gpu` names
the key and the value `fitting_mem_per_gpu`
(`steps/src/steps/mp2/hessian/mod.rs`) computes.

Planning is three stages, once:

1. **Closure and requests.** The requested steps, the steps their `Reads`
   name, and the optional steps a planned reader's options request.
2. **Demands.** Each planned reader's `demands` folded per producer: the
   largest bytes, and the request type's fold.
3. **The budget.** Every `mem_budget`, then the final node
   ([`memory.md`](memory.md), "The final node").

**There is no admission retry, and a default may refuse.**

- **`mo_store_product` is a plain boolean, default true.** A plan the host
  cap refuses with the store is refused at planning time, the message
  naming the key, the store's bytes and the cap.
- **An unset `[mp2] mem_per_gpu` is not lowered and planned again.** A
  plan a device cap refuses is refused at planning time, the message
  naming `[mp2] mem_per_gpu` and the most to set it to: the MP2 phases'
  grant lowered by the bytes the plan is over, where that holds each
  phase's least. A plan at that value is not promised to fit.

Both replans, `mo_store`'s default test and `mp2_hessian_response`'s
lowered grant went, and the passages that describe them are rewritten with
them: [`hessian.md`](hessian.md), "The CPHF's product from the MO store";
[`mp2_hessian.md`](mp2_hessian.md), "Config"; and
[`diagnostics.md`](diagnostics.md), "Allocation is a planning-time error".

## The wrapper and the locks

State: built (#2900, #2907).

Every body is entered and left by one function a step cannot skip,
inside its task's semaphores (`fb_core_gpu::flow`'s wrapper). Its order:

1. Make the step's device current: gpu0's for a GPU step, and each
   thread of a fan-out makes its own GPU's current.
2. Take the locks `mem_budget` declared, in rank order (`LockId`'s
   derived order: every manager, then the GPUs by index), each
   uncontended, and bind a GPU's handle workspace the first time its lock
   is taken.
3. In the ledger's NaN mode, fill the lease: its host regions, and its
   device regions on the step's first stream on each GPU, that stream
   joined into the GPU's stream when the step holds its lock and the
   step's other streams forked from it, with no host wait. A fill that
   fails is synchronized as in step 6 and the locks released before its
   error returns, so the lock's next holder finds nothing in flight.
4. Call `compute`, or `load`, with the held guards.
5. Call `write`, where the step writes and step 4 did not fail.
6. Join every stream the step has on a GPU into that GPU's stream when
   the step holds it, else into the step's first stream there, and
   synchronize that one stream: one host wait per GPU, failed or not.
7. Release the locks; the task then gives back their semaphores.

A step's streams are `ForkStream`s ([`gpu_layer.md`](gpu_layer.md), "The
runtime"), so its body orders them against each other and the GPU's
stream with the same fork and join. So a finished node is finished device
work and complete files, and the edges order everything between steps
with no event between them. Each execute records every step's
acquisitions in its `StepTime`: the locks in the order taken, and when it
held them all and when it began to release them, read off as `began`,
`held`, `released` and `ended`.

**Nothing takes a lock inside the body:** a step reaches a GPU's handles
only through the guards in its `Held`, and `Locks` gives no path to a
`Mutex`; its one locking method, `query`, takes a `Budget`, which only
`mem_budget` holds. A step that declares a GPU's lock it does not run on
is refused in budget mode.

**The locks are rustflow semaphores on the step's task.**

- **Declared on the task.** Each lock a step declared (`locks_of(step)`:
  the GPUs' and the managers') is a semaphore of one, and the step's
  task names them. The executor parks a step whose lock is taken, so no
  worker waits on a lock and no worker runs a step below a lock it holds.
- **All or none, in rank order.** A step that cannot take every one of
  its locks takes none.
- **The lock level is the step's.** The step's task holds its semaphores
  from before the NaN fill until after the step-end sync, and they are
  released after that sync, never before. The budget's packer counts on
  it: steps under one lock, a manager's or a GPU's, never run at once, so
  their scratch may share bytes
  ([`memory.md`](memory.md), "Step scratch"). Per-task locks inside a
  step are declined.
- **`Mutex<GpuResources>` stays**, for the exclusive access a handle
  needs, and is never contended: the semaphore is what orders steps. The
  wrapper's take is a `try_lock` that counts a contended take on the
  run's `Locks` (`Locks::contended_takes(&self) -> u64`), a hole in the
  semaphores, logs it and then blocks, and the count is zero.
- **`StepTime` has no `waited`**: the executor parks a step before it
  could find a lock held, so the flag would never be set. An overlap, or
  a wait, is read off two steps' start and end times.
- **The executor is `host_task_threads + G` workers wide**, G the run's
  GPUs. A device sync still blocks the worker it runs on, so each GPU's
  waiting step needs a worker beside the host tasks'.
- **No step waits by corun.** Every step is one task of the plan's
  `Taskflow`, and no step's inner work, a manager's per-GPU work among
  it, is a graph of the executor: nothing in the workspace coruns or
  opens a graph inside a task. A worker that waited by corun could run
  another ready task on its own stack, below the locks its step holds,
  and a task that then blocked on one of them would never return.

**An all-GPU step's inner work runs on `fan_out`'s scoped threads**: one
scoped thread per GPU, each making its own device current, joined before
`fan_out` returns, and run inline for one GPU. It is the step layer's one
spawn, and its `std::thread::scope` the one `clippy::disallowed_methods`
exception of `fb_core_gpu::flow`
([`programming_model.md`](programming_model.md), "Capabilities are
enforced by lints"). It is safe under the semaphores: the threads take
no lock, since the step's task holds every lock it declared for the
whole step, and the worker that fans out blocks on the join without
corunning, so it runs nothing else meanwhile. Staged work, a broadcast,
the per-GPU passes and a reduce onto gpu0, is the manager's own code
around a fan-out, in order on the step's task. The fan-out stays on
scoped threads; it does not move onto the executor.

## The step's side and the method crate's

State: the rule and the SCF's wrapper built, and the bodies the first
milestone (GitHub milestone 61) moved; every other body's move, the
cubic's bodies to `fb-scf` among them, is not built. One step per file
built (#2901, #2902, #2903), the 400-line cap and the copied-helper
check built (#2867).

**A step file holds only the wrapper:** `Options`, `Output`, the file
list, the kind, `mem_budget`, `demands`, and a `compute` that calls one
function in the method crate. `ScfStep` over `fb_scf::Loop` is the model
([`programming_model.md`](programming_model.md), "The MainBus and its
steps"). One `compute` calls two: the MP2 response's, with the
reference's solve between them.

| The step, in `fb-steps` | The body, in the method crate |
|---|---|
| The table: `Options`, its checks, every refusal that names the step or a key | A plain options struct of its own, filled by the step |
| `Reads` and every `view.read` | Slices and device buffers of what was read |
| `mem_budget`: the `Output`'s buffers, the scratch declared at the body's layout, the locks, the demand | The layout function both `mem_budget` and `compute` call, and the least-batch functions |
| The `Output` type and its accessors | The numbers written into the buffers it is handed |
| The file list, `load` and `write`, every path | Nothing of files |
| The step's log lines and report | Errors that name the quantity |
| Wiring: which manager call is the body's J/K pass or operator, handed as a function | The equations, the loop, the launches, the syncs the three exceptions allow |

**What a body is handed:** the guards (`Held`), the lease or buffers
carved from it, the manager, the basis, plain dimensions, slices of the
`Output`s the step read, and its own options struct. **Never** the
config, the bus's shared setup or its dimensions type, the bus, a step
type or a path. Where a body's message needs the step's name, the wrapper
passes it as a string.

**One step per file, grouped by method, the path mirroring the table.**
The MP2 gradient's density step is
`steps/src/steps/mp2/gradient/density.rs`. Each step has a file of its
own, the MP2 gradient's five under `steps/src/steps/mp2/gradient/` and
the MP2 Hessian's four under `steps/src/steps/mp2/hessian/`; a test's
probe step sits in the test module of the step it tests.

**A step file is at most 400 lines**, its in-file test module not
counted, and the computation a longer one would hold moves to its
method's crate. The check is a ratchet
(`doc_check/tests/step_file_length.rs`): each file over the cap is listed
with its length as its ceiling, which may shrink and not grow; a new file
has the cap from birth. A wrapper that cannot get under 400 is the case
to raise the number with.

**A helper is written once.** One free function's name and signature in
two files of non-test code fails `doc_check/tests/copied_helpers.rs`, a
ratchet over the copies it found, and a heuristic: a renamed copy passes. The
generic helpers a body calls (the staging, the uploads, the triangle's
length and unpack, the solver's work query) live in `fb-core-gpu`; BLAS
constants are private copies in each crate.

## What the steps crate tests

State: the split built as a rule; the first milestone (61) moved the
first numerics tests. Moving the rest, with the source check that holds
the split, is not built.

**`steps/` tests the step as a wrapper:**

- its budget: the pinned lengths of a dry budget, each refusal of a limit
  under its least;
- its locks and placement;
- its config: every refusal of its table, with the message;
- its files: the round trip through `common::round_trip`
  ([`step_files.md`](step_files.md), "The round-trip tests");
- its wiring: the DAG's edges, its demand reaching its producer;
- **one chain run per target at its bar.**

**Numerics against a reference live in the crate that computes them**,
fed from a fixture ([`testing.md`](testing.md), "Levels"). The fixture is
committed arrays: seeded ones with no molecule, or a molecule's committed
C and ε with a manager from `fb-integrals`, each data file with its
generator and its README row. A method crate takes no dev-dependency on
`fb-scf` to converge an SCF inside a test. A test file that runs a chain
through `fb_steps::run` belongs to `steps/`; one that calls a crate's API
directly belongs to that crate. A change to `fb-steps` alone then reruns
no method's numerics in the push gate.

**What done means for a PR of the refactor**, in one run on either card:

- every existing reference at its current bar, with no bar edited
  ([`testing.md`](testing.md), "Acceptance criteria");
- for a PR that only moves code: the dry budget's pinned lengths, the set
  of test names apart from the crate prefix, and the batch widths and
  pass counts the steps log, all unchanged;
- for a PR of milestone 2 or later that changes one on purpose: each
  changed pinned length, logged width or test name named in the PR with
  its reason.

Once a milestone, gly5's two chains, the DF-RHF Hessian and the DF-MP2
gradient, are timed per step from `timing.json` on one card
(`devtools/timing.py`): main at the milestone's first merge's parent,
the candidate, main again, each revision under its own copy of the
chain's config. A step's time is its body's, its write's and its sync's.
A step over 1 s fails where its candidate time is more than 10% above
both main runs; where the two main runs differ by more than 10% on a
step, that step's comparison is void and run again. A step in one run
and not another fails, unless the milestone added or dropped it on
purpose and the check names it (`--changed`, each name with its issue in
the PR).

## Writing a step

Each item names where its answer is recorded.

1. **Decide it is a step.** Another step reads its `Output`, the `Output`
   carries over a replay, or it has a table. If not, it is code in the
   step that needs it. If it must wait on the host for part of itself, it
   is two steps.
2. **Answer the design questions in the issue**, both tables above and
   the rest of [`design.md`](design.md), "A step's design", with the
   steps drawn as a DAG. Every exploit row is built or declined with a
   reason.
3. **Write the body in the method crate first**, as a function over
   guards, a lease, buffers, dimensions and its own options struct, with
   its layout function and its least-batch function beside it. Test its
   numerics there, from committed arrays, at a bar fixed by analysis.
4. **Name the step, its kind and its table.** A unit struct, `NAME`, the
   kind, and `Options` with `load`, `write` and the keys the step itself
   reads, each documented with default and unit; `TABLE` only for a
   bound step. A key another step reads goes in that step's table, a key
   every step of the method reads in the method's.
5. **Declare `Reads`**, as few steps as the body needs, `Option<S>` for a
   step it can use where present. If it requests an optional step, say
   from which of its options. Write `type Request`, `()` if readers ask
   nothing of it.
6. **Define the `Output`**: only what a reader, a replay or a file needs.
   Everything else is scratch. Give it accessors and no public fields.
7. **Write `placement`, `STREAMS` and `slot`**, and add the slot to the
   bus.
8. **Write `mem_budget`:** read the options, call the body's layout
   function, declare the scratch and the locks, read the folded demand
   and request if the step is a producer, allocate the `Output` through
   the `Budget`, refuse a limit under its least naming the key.
9. **Write `demands`** for each step it calls into: the largest least
   over its calls, and its request if the producer takes one.
10. **Declare the file list.** Add a `load` or `write` body only for what
    the generic ones cannot do: a download, a rebuilt part.
11. **Write `compute`:** read the `Output`s, carve the layout, call the
    body, log the step's result. No load branch, no write, no allocation,
    no thread, no lock, no sync beyond the named exceptions.
12. **Add the step to the step list**, its one entry in the registry, and
    write `lines` or `timed` if it has something to say after the run. A
    property's target also gets its arm of the property's `match` on the
    method.
13. **Test the wrapper in `steps/`:** the dry budget's lengths, the
    refusals, the round trip, and one chain run at the bar if the step is
    a target. Ship its run directory if a downstream case will load it
    ([`testing.md`](testing.md), "The steps' tests").
14. **Document it:** the step's and the `Output`'s doc comments, an
    example config that sets each new key, the step's row in
    [`crates/steps.md`](crates/steps.md), and a row in its area's file
    of the register ([`rules.md`](rules.md), "The areas") with its check
    for each rule the step states
    ([`documentation.md`](documentation.md), "Code: rustdoc").
15. **Check the file is under 400 lines** without its tests, and that it
    copied no helper.

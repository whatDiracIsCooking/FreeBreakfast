# Overview

The first page to read. It holds the model and nothing else: no edge
cases, no measurements, no history. Every section ends with where the
detail lives, and it writes the words [`glossary.md`](glossary.md) keeps.

## What it is

free-breakfast computes quantum-chemistry energies and their derivatives
on GPUs. It is written in Rust, with the GPU kernels in CUDA/HIP source
that Rust calls through a C interface. One source tree builds for either
an NVIDIA or an AMD card.

A user writes a config file and runs one binary:

```sh
free-breakfast examples/rhf.toml
```

The config's tables say what to compute. `[scf]` asks for a Hartree-Fock
energy; `[mp2]`, `[ccsd]`, `[casscf]` or `[nevpt2]` asks for that method
on top of it; adding `[gradient]`, `[hessian]`, `[nac]` or `[cubic]` asks
for that derivative of the method. There is no separate "calculation
type" key: the tables present are the request.

*Detail: [`examples.md`](examples.md), one config per calculation.*

## The one idea: a run is a graph of steps

Everything a run computes is produced by a **step**. A step is one node
of a directed acyclic graph, the run's DAG. It has:

- a **name** and a config table of the same name (`overlap`, `eri`, `scf`);
- an **`Output`**: the data that outlives it, which later steps read from
  its **slot** on the bus;
- **`Reads`**: the steps it reads, written as a type;
- a **budget**: a function that says what memory it needs;
- a **body**: the function that does the work, or loads the step's files
  in place of the work.

The steps a step reads are the DAG's edges, and there are no others. If
a step's code tries to read a step it did not declare, it does not
compile.

A small energy run looks like this:

```text
            ┌──> orthogonalizer ──┐
overlap ────┼──> guess ───────────┤
            └─────────────────────┤
core_hamiltonian ─────────────────┼──> scf
metric ──> eri ───────────────────┘
```

Asking for more adds nodes downstream. A gradient adds steps that read
`scf` and `eri`; a correlated method adds steps that read `scf`. The user
names what they want, and the **plan** is those steps and everything their
`Reads` reach.

*Detail: [`step.md`](step.md), "What a step is" and "Planning is one pass".*

## A run has three phases

1. **Setup.** Read the config, the geometry and the basis sets, and count
   every dimension the run will need (number of orbitals, of fitting
   functions, and so on). Nothing is budgeted yet.
2. **Budget mode.** Run every step's budget function. Each one allocates
   what its `Output` owns and declares the scratch it will need. Then one
   last action, **finish**, packs the scratch and checks the total
   against the **caps**. If the plan does not fit, the run stops here
   with a table of who asked for what. Nothing has been computed yet.
3. **Execute mode.** Run every step's body, in an order the DAG allows.
   Bodies allocate nothing: all memory was settled in phase 2.

This split is the design's main bet. A run either refuses at once with a
clear table, or it has all its memory and cannot run out halfway through
a long calculation.

Execute mode can run again over the same buffers, a **replay**, which is
how a geometry optimisation or a dynamics step would reuse a plan.

*Detail: [`programming_model.md`](programming_model.md), "Steps on rustflow".*

## Memory: three places, two lifetimes

Memory lives in one of three places: on a **GPU**, in **pinned** host
memory (page-locked, so it can be copied to a GPU asynchronously), or on
the ordinary host **heap**.

It has one of two lifetimes:

| | Lives for | Who can see it | Where |
|---|---|---|---|
| **An `Output`'s buffers** | the whole run | the step that owns it and its readers | any of the three |
| **Scratch** | one step's body | that step only | a GPU or pinned |

Scratch is the clever part. Two steps that can never run at the same time
share the same scratch bytes, so the run needs only the largest
overlap, not the sum. The DAG says which steps those are: one reaches the
other, or both take the same lock.

A tensor too large for a card lives on the host, and each GPU keeps as
many of its rows as fit. Those rows are **resident**; the rest are
**streamed** to the GPU every time the tensor is read.

Three rules follow, and most of the memory documentation is their
consequences:

- **Only the budget allocates.** A body is handed its scratch and its
  `Output`, and nothing it could allocate with.
- **Big tensors are always processed in batches.** Anything that grows
  as the cube or fourth power of the molecule's size is built and used a
  slice at a time, so a larger molecule needs more time, not a larger
  card. The batch width is chosen in budget mode from a **limit** the
  step owns.
- **A limit that cannot hold one batch is refused by name.** The error
  says which config key to raise and the bytes needed.

A cap is a ceiling of the machine or the config that the whole plan is
checked against. A limit is one step's own sizing ceiling. The two words
are never swapped.

*Detail: [`memory.md`](memory.md); its "Words" is the vocabulary.*

## Who does what in the code

There are three layers, and a feature usually touches all three.

| Layer | Where | Holds |
|---|---|---|
| **Step** | `steps/` (crate `fb-steps`) | A thin wrapper: read options, budget, read other steps' `Output`s, call the method code. No numerics |
| **Method** | one crate per area: `integrals/`, `scf/`, `mp2/`, `cc/`, `ci/`, `mcscf/` | The equations, the loops, the GPU calls. Knows nothing about steps |
| **Kernel** | `<area>/kernels/`, as `.cu` source | The code that runs on the GPU. Much of it is generated by a separate tool (FelizJueves) when the build is configured |

Under all of them, `core/` holds what every crate stands on: the budget,
the graph runner, the GPU wrappers, error types. BLAS and the dense
solvers come from the vendor libraries through a wrapper library
(WarpWraps); the tree does not reimplement them.

Two objects are shared across steps and worth knowing by name:

- **The ERI manager** is the `eri` step's `Output`. By default it owns
  the density-fitted integrals (the tensor called **B**), keeps as many
  of its rows resident on the GPUs as fit, and offers the operations
  every method needs on it: build J and K (one **J/K call**), transform
  to molecular orbitals, differentiate. Steps that call into it run
  under its lock. A second manager holds the unfitted integrals when the
  config asks for them.
- **The MainBus** holds one slot per step for its `Output`, plus what
  setup produced. It is how a step finds what it reads.

*Detail: [`crates.md`](crates.md) for every crate; [`gpu_layer.md`](gpu_layer.md) for the
boundary between Rust and the kernels.*

## One step, start to finish

`overlap` is the simplest real step (`steps/src/steps/overlap.rs`). It
computes the overlap matrix S.

- **Reads:** nothing. It is a root of the DAG.
- **Output:** S on the first GPU, `n × n`, and a host copy only if the
  run was asked to write it to disk.
- **Budget:** allocates S on the GPU, and declares pinned scratch large
  enough for S's lower triangle.
- **Body:** computes the triangle on the host CPU threads into the
  pinned scratch, uploads it, and expands it to the square matrix on the
  GPU.
- **Files:** `overlap.npy`. A later run can load that file in place of
  the computation, and ends with the same `Output`.

Every other step has this shape. A large one differs in how much its
method crate does, not in what the step file looks like.

*Detail: [`step.md`](step.md), "Writing a step", is the checklist for adding one.*

## How a change is checked

A rule in this tree comes with something that enforces it. In order of
preference:

1. **A type.** Misuse does not compile.
2. **A contract.** A precondition written as an attribute on the function
   (`#[requires(...)]`), checked at run time and shown in the generated
   API docs.
3. **A test.** Numerical results are compared with a reference program
   (usually PySCF) computing the same approximation, at a **bar**, a
   tolerance worked out in advance and written beside the test.

The **register** ([`rules.md`](rules.md)) lists every rule with the check that
holds it, and says so where a rule has none yet.

A check's **tier** is what it needs to run: the compiler alone, a
contract, a CPU, one GPU, several GPUs. A **gate** is when it runs.
Everything that needs no GPU runs on every pull request in CI. What
needs one runs on the developer's own card when they push, the push
gate. The slow cases run every night.

*Detail: [`testing.md`](testing.md), "Tiers: where a check lives" and "Gates".*

## Words

[`glossary.md`](glossary.md) has one word for each concept of the tree and the
section that defines it. Where the tree once used two words for one
thing, it says which is kept. This page uses only the kept ones.

## Where to go next

- To **add or change a step**: [`step.md`](step.md).
- To **understand a method's mathematics**: its page, e.g.
  [`gradient.md`](gradient.md), [`casscf.md`](casscf.md); [`derivatives.md`](derivatives.md) for how a
  method's derivatives are organised.
- To **work on memory or batching**: [`memory.md`](memory.md).
- To **add a GPU kernel**: [`gpu_layer.md`](gpu_layer.md).
- To **run the tests and read their output**: [`testing.md`](testing.md).
- To **build by hand**: [`build.md`](build.md).
- To **find a design page**: [`design.md`](design.md) indexes them.

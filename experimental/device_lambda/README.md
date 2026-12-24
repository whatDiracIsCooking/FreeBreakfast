# `device_lambda`: Λ on the device, sized, and the bars' drain as a device add

Milestone 100. The class walks backwards drain their bars on B_cv and
B_vc onto Λ's host rows (`docs/nevpt2_gradient.md`, "Λ is formed on the host
and is never whole on gpu0"): at L-RSB, on a GH200, 11.5 s of host scatter loops and about
6 s of transfer waits (`../step_redundancy/walks.md`), Srsi's and Sijrs' 10.6 s
of the 11.5 s. #5413 sized Λ on the card (`sizing.py`, [`sizing.md`](sizing.md):
GO at 80 GB, Λ whole at three seeds, a 49.29 GiB margin). #5417 prototypes
the drain of the two classes that lead, Srsi and Sijrs, as a device add onto
Λ's rows held on gpu0 (`src/bin/scatter.rs`, [`scatter.md`](scatter.md)). It
changes no workspace crate. #6013 asks the same of B in the MO basis, the
walks' source: `sizing.py` adds it, #5980's Λ and #5981's stores to the
table, and `src/bin/fetch.rs` times the walks' fetches and z^c's gathers
from B's rows resident on gpu0 ([`fetch.md`](fetch.md)).

| File | What |
|---|---|
| `sizing.py` | #5413, #6013: reads the carried step's plan (`free-breakfast --budget-only`, no card) and writes the table. Standard library only |
| [`sizing.md`](sizing.md) | #5413, #6013: the tables, the verdicts (Λ resident; every resident claim at once and which goes first) and the acceptance lines |
| `src/bin/scatter.rs` | #5417: Srsi's and Sijrs' drains at a frame's shapes, today's download and host scatter against the device add, in one process, and the check |
| [`scatter.md`](scatter.md) | #5417: the timings at L-RSB's and decapentaene's shapes on one H100 PCIe (x86), the check and the verdict |
| `src/bin/fetch.rs` | #6013: the walks' fetches of B_cv's and B_vc's runs and z^c's gathers of B's aux rows at L-RSB's shapes, today's pinned host end against B resident on gpu0, in one process, and the check |
| [`fetch.md`](fetch.md) | #6013: the timings on one H100 PCIe (x86), the check and the verdict on #4661 |

## Running the sizing

```sh
FB_RUST_BUILD_DIR=$PWD/build-cuda cargo build --release --locked -p fb-steps --bin free-breakfast
uv run python experimental/device_lambda/sizing.py --into <scratch dir>
```

No device run: the script hides every card (`CUDA_VISIBLE_DEVICES=""`), so
the plan is `Backing::Dry` (`docs/memory.md`, "A dry budget reads the cards
it names"): nothing allocated, nothing run, a defaulted device cap `none` and
a solver's work buffer counted as zero. The configs are L-RSB's carried step,
`../step_tolerances/carried_step.toml` (its xyz from `.temp/nevpt2/rsb/sim/`,
gitignored, copied by hand), and decapentaene's,
`../step_redundancy/step.toml`.

Both read the path's two earlier points (`input`, `[casscf] earlier_input`),
which `../step_redundancy/ledger.py run` makes, a full run each. Where they
are absent the script stages the config under `--into` with stand-ins: a
directory of zero-filled `.npy` files, one written at the shape each setup
refusal names until setup accepts. Setup checks a loaded file's presence and
shape alone, and the plan's bytes are a function of the dimensions, so the
stand-ins change no line of the table. `--into` also keeps each plan's text,
`<system>/plan.txt`.

## What is read off the plan, and what is a product of its counts

- The device, pinned and heap cells, per step, the scratch pool, the
  workspace, the remainder and the total: the plan's printed cells, two
  decimals (`fb_core_gpu::budget::bytes`). "Today" is the device 0 total,
  quoted as printed.
- Λ (`n_aux n_mo²` a seed, `nevpt2_response`'s `Output` holds one per
  gradient root and one for h_PQ's, so three in this step), its core–virtual
  corners, B in the MO basis, B_cv and the walks' slots
  (`fb_mcscf::nevpt2::integrals::streamed_scratch` at the tile cap): products
  of the plan's printed `n_ao` and `n_aux` and the config's frame (core from
  the xyz's electrons, the charge and the active space). The plan prints no
  per-tensor line, so these are named as products in the table.

## Running the drain prototype

After the CMake build (`cmake --preset cuda && cmake --build --preset cuda`,
or a warm `build-cuda/`), CUDA:

```sh
cd experimental/device_lambda
FB_RUST_BUILD_DIR=$PWD/../../build-cuda cargo build --release --locked
cd ../..
bash -c '. devtools/lib.sh && with_gpu_card cuda \
    experimental/device_lambda/target/release/scatter both'
```

`lrsb`, `decapentaene` or `both` (decapentaene's, then L-RSB's). No input
files: the frames' counts are typed in from `walks.md` (aux, core, active,
virtual, and each class's drains over the step), and the bars and Λ's
starting rows are seeded. It prints `scatter.md`'s tables. It holds 2.9 GiB
of device memory and as much heap at L-RSB, Λ's core rows at three seeds.

## How the drains are made

Regenerated at seeded random inputs of the walks' shapes, not captured from
a production walk: capturing would mean a hook in `StreamedBars`, a crate
edit. What sets a drain's cost is its shape, and the shapes are the walk's
own:

- **The slot.** A seed's bar slot is `streamed_scratch`'s doubles at the
  256 MiB tile cap, a third of them at the step's three seeds (6507 columns
  of B_cv a slot at L-RSB, so 2169 a seed's bar slot; 4929 and 1643 at
  decapentaene). `StreamedBars::open` moves it onto a run's rows from the
  run's start, as many first-orbital rows as it holds (every row where it
  holds the block), and a drain takes what it held: 24 rows of B_vc (87 core
  each) or 5 of B_cv (431 virtual each) at L-RSB.
- **Which slot.** Srsi's walk (`ExtBlock::Srsi`, the pair `[Vc, Va]`, Va
  resident) drains B_vc's slot alone; Sijrs' (`[Cv, Cv]`) B_cv's alone, its
  X's and Y's runs moving the one slot in turn.
- **How many.** Each class's count of drains in `walks.md`'s step (Srsi 963,
  Sijrs 648 at L-RSB; 34 and 12 at decapentaene), dealt round the three
  seeds, each seed's slot sweeping its block's rows from 0, a run at a time,
  and round again.
- **What is in them.** Four seeded slots a class, cycled; Λ's core rows
  (every row the two corners write: B_cv's `(i, r)` and B_vc's `(r, i)` at
  it) from one seeded start, a copy a seed on the host and on gpu0.

## What is timed

Each drain is played twice from the same device slot, all of the host path
first, then the device path:

- **Before**, `StreamedBars::drain` as it is: the slot down into a pinned
  end and synced (the drain's download and wait), then its own scatter loop
  onto Λ's host rows (the scatter), each timed by the host's clock.
- **After**, the add on gpu0: one `GpuResources::gemm_strided_batched` with
  beta 1 against an identity, onto Λ's device rows. B_cv's run is a batch
  over its rows of one `n_virt n_aux` column (B = [1]), which the wrapper
  runs as gemvs; B_vc's, a batch over its core index of an
  `n_aux × run` block at the slot's leading dimension `n_core n_aux`
  (B = I_run), a block contiguous in Λ's rows. The enqueue and a stream
  sync after each drain are timed apart; no download is left, so the
  drain's wait is gone, and the sync is the add's device time, which a
  stream-ordered walk would not wait on.

A product by 1 and the identity's adds of zero are exact, so each element
gets the host's one rounded add: the device rows should equal the host's
bitwise, and the check holds them to 1e-10 of Λ's largest element.

## Running the fetch prototype

Built as the drain prototype is, then, CUDA:

```sh
bash -c '. devtools/lib.sh && with_gpu_card cuda \
    experimental/device_lambda/target/release/fetch'
```

L-RSB's shapes alone, no input files: the frame and each class's fetch
count are typed in from `walks.md`, and B is seeded. It holds B twice, 5.40
GiB pinned and 5.40 GiB on gpu0, and prints `fetch.md`'s tables. Each
fetch is a run of the rows a seed's bar slot holds, 24 of B_vc or 5 of
B_cv, the class's block swept from row 0 and round again (as the drains
are above); z^c's batches are its own, 59 aux rows at the 256 MiB tile,
44 a pass, three passes. Each path's block is downloaded after its fetch,
untimed, and the two held to each other bitwise.

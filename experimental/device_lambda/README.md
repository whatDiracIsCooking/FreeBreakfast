# `device_lambda`: Λ on the device, sized against 80 and 96 GB

Milestone 100, #5413. The class walks backwards drain their bars on B_cv and
B_vc onto Λ's host rows (`docs/nevpt2_gradient.md`, "Λ is formed on the host
and is never whole on gpu0"): at L-RSB 11.5 s of host scatter loops and about
6 s of transfer waits (`../step_redundancy/walks.md`), Srsi's and Sijrs' 10.6 s
of the 11.5 s. Before a prototype keeps Λ on the card (#5417), this sizes it:
Λ's bytes a seed and at the step's three seeds, the walks' source and slots,
the step's declared device peak today and with Λ resident, against an 80 GB
and a 96 GB card, and what holds device memory beside the walks, by tenant.
It changes no workspace crate.

| File | What |
|---|---|
| `sizing.py` | Reads the carried step's plan (`free-breakfast --budget-only`, no card) and writes the table. Standard library only |
| [`sizing.md`](sizing.md) | The table, the verdict and the acceptance lines |

## Running it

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

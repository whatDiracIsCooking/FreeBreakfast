# The crates: steps

The rows of the steps. [`crates.md`](../crates.md) is the index: what the
workspace depends on, the other areas, and the crate graph.

## What is here

One row for each crate or module of one: what it is, and for a crate why
it is its own. The reference is each item's doc comment.

| Crate or module | What |
|---|---|
| `fb_steps` | The step layer: the config, the MainBus and every step's `mem_budget`, body, files and table, and the `free-breakfast` binary, in one crate so the bus names every `Output`; its own crate because its link footprint reaches every method's kernel library |

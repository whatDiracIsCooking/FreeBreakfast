# The crates: mp2

The rows of DF-MP2. [`crates.md`](../crates.md) is the index: what the
workspace depends on, the other areas, and the crate graph.

## What is here

One row for each crate or module of one: what it is, and for a crate why
it is its own. The reference is each item's doc comment.

| Crate or module | What |
|---|---|
| `fb_mp2` | The closed-shell DF-MP2 energy's pair phase and its gradient's pieces, on one GPU or dealt over several, over its own kernel library `libfb_mp2_kernels.so`; its own crate because it links that library |
| `fb_mp2::hessian` | The DF-MP2 Hessian's amplitudes' and response parts' pieces, the bodies of `fb-steps`' two steps |

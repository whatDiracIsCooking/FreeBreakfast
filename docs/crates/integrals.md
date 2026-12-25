# The crates: integrals

The rows of the integrals. [`crates.md`](../crates.md) is the index: what the
workspace depends on, the other areas, and the crate graph.

## What is here

One row for each crate or module of one: what it is, and for a crate why
it is its own. The reference is each item's doc comment.

| Crate or module | What |
|---|---|
| `fb_integrals_sys` | The raw FFI over `libfb_integrals_kernels.so` and the safe launches over it: the MMD records and their dressed bound, the three-center integrals and their derivatives, the conventional ERI's classes and passes, the packed gathers and the conventional ERI's summing pack; its own crate because it links that library |
| `fb_integrals_host` | The host integrals on one rayon pool, its `HostPool`: S, T, V, the metric, the overlap between two bases, the moments and plane waves, their nuclear derivatives and the DF gradient's and Hessian's host terms; its own crate for its dependents, the binary that reads it and the GPU integrals' tests that check against it, and it links nothing |
| `fb_integrals` | The integrals built on the GPUs: the density-fitted ERI's `EriManager` and the conventional ERI's `ConventionalManager`, their builds, J/K calls and derivatives; its own crate because it links the integral kernel library, where its host neighbour links none |

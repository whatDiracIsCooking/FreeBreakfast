# The crates: mcscf

The rows of the CI and the CASSCF. [`crates.md`](../crates.md) is the index: what the
workspace depends on, the other areas, and the crate graph.

## What is here

One row for each crate or module of one: what it is, and for a crate why
it is its own. The reference is each item's doc comment.

| Crate or module | What |
|---|---|
| `fb_ci` | The determinant CI over an active space from plain arrays: the strings, a singlet's pivot tables, the sigma, the Davidson roots and the RDMs, over its own kernel library `libfb_ci_kernels.so`; its own crate because it declares that library's `links` key |
| `fb_mcscf` | The CASSCF on one GPU's guard and what is built on it: the loop, the CASCI and RASCI bodies, the gradient's, coupling's, Hessian's and cubic's pieces, and the overlaps between two solutions' states, their orbitals in space or following the nuclei; its own crate because it links through `fb-core-gpu`, and `fb-orbital-opt` beside it has other dependents |

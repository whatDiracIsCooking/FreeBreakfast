# The crates: mrpt

The rows of the multireference perturbation theories. [`crates.md`](../crates.md) is the index: what the
workspace depends on, the other areas, and the crate graph.

## What is here

One row for each crate or module of one: what it is, and for a crate why
it is its own. The reference is each item's doc comment.

| Crate or module | What |
|---|---|
| `fb_mrpt` | NEVPT2 and CASPT2 over a reference of `fb-mcscf`'s, a CASCI's or a CASSCF's, on one GPU's guard; its own crate because its dependents differ from `fb-mcscf`'s: it depends on `fb-mcscf` and takes no edge back, so a PT2 push selects `fb-mrpt` and `fb-steps` and none of `fb-mcscf`'s cases |
| `fb_mrpt::nevpt2` | The DF-NEVPT2, strongly and partially contracted and quasi-degenerate: the energy, and the gradient's, coupling's, Hessian's and cubic's pieces |
| `fb_mrpt::caspt2` | The DF-CASPT2 energy, safe Rust over `nevpt2::integrals` and `canonical`: a state's or an average's Fock and E0, the coupled solve, and the state-specific and multistate results |

# The crates: mrpt

The rows of the multireference perturbation theories. [`crates.md`](../crates.md) is the index: what the
workspace depends on, the other areas, and the crate graph.

## What is here

One row for each crate or module of one: what it is, and for a crate why
it is its own. The reference is each item's doc comment.

| Crate or module | What |
|---|---|
| `fb_mrpt` | NEVPT2 and CASPT2 over a reference of `fb-mcscf`'s, a CASCI's or a CASSCF's, on one GPU's guard; its own crate because its dependents differ from `fb-mcscf`'s: it depends on `fb-mcscf` and takes no edge back, so a PT2 push selects `fb-mrpt` and `fb-steps` and none of `fb-mcscf`'s cases |
| `fb_mrpt::integrals` | What both theories read of the fitted B: its MO blocks, the active `h2e` and the external slabs, a batch at a time, and their adjoints |
| `fb_mrpt::intermediates` | The classes' RDM-only intermediates and the einsum they are written in |
| `fb_mrpt::class` | The eight excitation classes, a walk's batch, and a class's layout |
| `fb_mrpt::nevpt2` | The DF-NEVPT2, strongly and partially contracted and quasi-degenerate: the energy, and the gradient's, coupling's, Hessian's and cubic's pieces |
| `fb_mrpt::caspt2` | The DF-CASPT2 energy, safe Rust over `integrals`, `class` and `fb-mcscf`'s `canonical`: a state's or an average's Fock and E0, the coupled solve, the state-specific and multistate results, one state's adjoint, the Lagrangian over a one-root CASSCF, and the coupling's transition density |

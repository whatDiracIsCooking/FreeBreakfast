# The crates: scf

The rows of the SCF, its orbital optimiser and the localization. [`crates.md`](../crates.md) is the index: what the
workspace depends on, the other areas, and the crate graph.

## What is here

One row for each crate or module of one: what it is, and for a crate why
it is its own. The reference is each item's doc comment.

| Crate or module | What |
|---|---|
| `fb_localization_sys` | The raw FFI over `libfb_localization_kernels.so` and the safe Pipek-Mezey launches over it; its own crate because it links that library |
| `fb_localization` | The orbital localization on gpu0: the Pipek-Mezey block driver, the IAOs, their spin-resolved populations and charges, and the LIVVOs; its own crate by its link footprint, which reaches the localization's library where its host neighbours reach none |
| `fb_orbital_opt` | The orbitals' second-order and direct optimisation on gpu0 (GDM, TRAH and the instability follow's Davidson) under the SCF's loop; its own crate because its link footprint differs from `fb-scf`'s, never reaching the integral kernel library |
| `fb_scf` | The SCF's loop on the GPUs, the orthogonalizer, the orbital Hessian, the stability check and the CPHF's system; its own crate because its link footprint differs from `fb-steps`', which also reaches the localization's library, and from `fb-integrals`' |
| `fb_scf::hessian_response` | The closed-shell DF-RHF Hessian's response part on gpu0, the bodies of `fb-steps`' `hessian_response` and `response_hessian` steps |
| `fb_scf::cubic` | The closed-shell DF-RHF cubic force constants' bodies that are not the ERI manager's, under `fb-steps`' four cubic steps |

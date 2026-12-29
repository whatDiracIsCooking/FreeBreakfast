//! The multireference perturbation theories over a reference's orbitals
//! and roots, a CASSCF's or a CASCI's from `fb-mcscf`, density fitted
//! over the SCF's `EriManager` on gpu0: NEVPT2, strongly and partially
//! contracted and quasi-degenerate, with its gradient, couplings, Hessian
//! and cubic ([`nevpt2`]), and the internally contracted CASPT2 energy,
//! state-specific and multistate, RASPT2 inside it ([`caspt2`]).
//!
//! **It knows nothing of a step of the run's graph**, as `fb-mcscf` beside
//! it does not: it takes device slices and the reference's pieces, and its
//! scratch is the caller's lease, laid out in `mem_budget`.
//! **One crate, not a module of `fb-mcscf`** (`docs/testing.md`,
//! "Selection: the workspace graph is the selection graph"): a clearly
//! different set of dependents' cases. It depends on `fb-mcscf` and
//! nothing of `fb-mcscf` on it, so a change here selects this crate and
//! `fb-steps` and none of the CASSCF's cases.

#![forbid(unsafe_code)]

pub mod caspt2;
pub mod nevpt2;

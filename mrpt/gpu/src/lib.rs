//! The multireference perturbation theories over a reference's orbitals
//! and roots, a CASSCF's or a CASCI's from `fb-mcscf`, density fitted
//! over the SCF's `EriManager` on gpu0: NEVPT2, strongly and partially
//! contracted and quasi-degenerate, with its gradient, couplings, Hessian
//! and cubic ([`nevpt2`]), and the internally contracted CASPT2 energy,
//! state-specific and multistate, RASPT2 inside it ([`caspt2`]).
//!
//! **What the two share is the crate's top**, which names neither, nor does
//! either name the other (`docs/crates/mrpt.md`, "What the two theories
//! share"):
//!
//! - **The inputs** ([`inputs`]): one state's arrays the classes read,
//!   and the bars a reverse walk adds onto.
//! - **The integrals** ([`integrals`]): the MO blocks of the fitted B
//!   that the classes read, the active `h2e`, and the ten external
//!   four-index slabs, each built over a batch of its batch axis so no
//!   whole external block need exist.
//! - **The intermediates** ([`intermediates`]): the classes' RDM-only
//!   blocks, each the C++'s einsum strings lowered onto
//!   `fb_recipes::einsum`'s pairwise contraction, its slice-adds permutes
//!   into a strided block.
//! - **The classes** ([`class`]): the eight excitation classes, a walk's
//!   batch, and a class's layout in its contracted basis.
//! - **The class solve** ([`class_solve`]): a class's metric, its cut and
//!   its eigenbasis over a K the caller gives, its energy in it, a pair's
//!   coupling against a held ket, and H_eff's eigenpairs.
//! - **The functional** ([`functional`]): an energy's shape as E(h, B, c),
//!   where its Λ lies, its orbital source term, and the traces of dm3
//!   backwards.
//! - **The inactive multipliers** ([`zc`]): z^c, and Φ = ⟨z^c, f⟩'s
//!   adjoint, over [`functional`]'s shape alone.
//! - **The Lagrangian** ([`lagrangian`]): what follows any functional's
//!   adjoint, from z^c to the Z-vector and the symmetry gate.
//! - **The coupling** ([`coupling`]): two states' W^PQ and T^PQ, the sum of
//!   their nonadiabatic coupling, and what D^PT2 reads.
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
pub mod class;
pub mod class_solve;
pub mod coupling;
pub mod functional;
pub mod inputs;
pub mod integrals;
pub mod intermediates;
pub mod lagrangian;
pub mod nevpt2;
pub mod zc;

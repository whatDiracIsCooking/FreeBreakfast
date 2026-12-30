//! Computes QD-NEVPT2's second order, SC-QD's and PC-QD's: the
//! Hessian-vector product of the couplings' adjoint.
//!
//! It is the tangent of
//! [`sc_effective_hamiltonian_adjoint`](super::sc_adjoint::sc_effective_hamiltonian_adjoint)'s
//! bars along directions of every pair's inputs, forward over that reverse
//! pass at fixed multipliers. The port of `sc_effective_hamiltonian_hvp`
//! (`cpp-final:src/nevpt2/energy/reverse.cpp`; the energy README's "The
//! SC-QD Hessian-vector product"), for the QD Hessian
//! (`docs/nevpt2_hessian.md`, "The Hessian-vector product"):
//! [`sc_effective_hamiltonian_hvp_partnered`], with each direction's
//! [`QdEmptyReport`], and [`sc_effective_hamiltonian_hvp`], its no-partner
//! call, over the scratch [`sc_effective_hamiltonian_hvp_scratch`] sizes.
//! At one root and W = 1 they are
//! [`class_energies_hvp_partnered`](super::sc_hvp::class_energies_hvp_partnered)
//! and [`class_energies_hvp`](super::sc_hvp::class_energies_hvp). PC-QD's
//! is [`pc_effective_hamiltonian_hvp`], over
//! [`pc_effective_hamiltonian_hvp_scratch`]'s ("PC-QD" below).
//!
//! # Where each part is
//!
//! - `sc`: SC-QD's entries, and "The rounding report";
//! - `sc_walk`: their walk, "Exact by degree, not a difference" and "The walk";
//! - `multipliers`: "One finish for every coupling" and "The two terms";
//! - `empty`: "Empty perturbers";
//! - `pc`: "PC-QD", its product and the Schur lift on every model state;
//! - `pc_uniform`: the uniform space's product and its Schur lift;
//! - `walk_parts`: what the walks of more than one product take.

use super::sc_hvp;

mod empty;
mod multipliers;
mod pc;
mod pc_uniform;
mod sc;
mod sc_walk;
mod walk_parts;

pub use pc::{
    LiftBlock, PcQdLifts, pc_effective_hamiltonian_hvp, pc_effective_hamiltonian_hvp_scratch,
    pc_effective_hamiltonian_lifts, pc_effective_hamiltonian_lifts_scratch,
};
pub use pc_uniform::{
    pc_effective_hamiltonian_uniform_hvp, pc_effective_hamiltonian_uniform_hvp_pool,
    pc_effective_hamiltonian_uniform_hvp_scratch, pc_effective_hamiltonian_uniform_lifts,
    pc_effective_hamiltonian_uniform_lifts_scratch,
};
pub use sc::{
    QdEmptyReport, sc_effective_hamiltonian_hvp, sc_effective_hamiltonian_hvp_partnered,
    sc_effective_hamiltonian_hvp_pool, sc_effective_hamiltonian_hvp_pooled,
    sc_effective_hamiltonian_hvp_scratch,
};
pub(super) use walk_parts::{ZERO, pair_rungs_into, with_pair};

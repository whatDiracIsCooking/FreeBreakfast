//! Holds EOM-CCSD's phases over those of the converged amplitudes
//! (`docs/eom_ccsd.md`, "The phases"), written over the contraction of
//! `fb_recipes::einsum`.
//!
//! They are the right phase ([`right`]) a walk of tasks dealt over every GPU
//! as the amplitudes' phases are, and the transition densities
//! ([`transition`]) amplitude-sized contractions on gpu0 alone; the solve
//! over the right sigma's turn ([`solve`]), the `eom` step's body; and the
//! left solve over the Λ turn on its homogeneous switch with the left
//! vectors' biorthonormalisation ([`left`]), the `eom_left` step's.

#![forbid(unsafe_code)]

pub mod left;
pub mod right;
pub mod solve;
pub mod transition;

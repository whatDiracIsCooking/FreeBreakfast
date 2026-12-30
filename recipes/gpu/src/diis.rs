//! DIIS on the GPU: the cursor and ring an SCF loop extrapolates its Fock
//! matrix over, and the solves over the ring's history.
//!
//! [`DiisRing`] holds
//! the pairs, [`Diis`] the cursor over them, and a solve is a function of
//! the ring's Gram, not a type of its own: [`diis_solve`], the bordered
//! coefficient solve, and [`ediis_solve`], the EDIIS solve and its blend
//! with the CDIIS coefficients, both launches of the recipes library kept
//! in the crate's `launch` module (`docs/programming_model.md`,
//! "Capabilities are enforced by lints").
//!
//! `cpp-final:src/recipes/diis`, and the SCF driver's history of `cpp-final:src/scf`.

#![forbid(unsafe_code)]

mod ring;

pub use ring::{Diis, DiisRing, DiisTurn, EnergyRing, Spins};

pub use crate::bindings::{FB_DIIS_SOLVE_MAX_DIM, FB_EDIIS_SOLVE_MAX_HISTORY};
pub use crate::launch::diis::{diis_solve, ediis_solve};

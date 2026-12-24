//! Local internally contracted multireference CCSD energies on the host
//! (milestone 127): one singlet over a CASSCF reference, its CI vector
//! relaxed, over `fb-dlpno-ccsd` and `fb-dlpno-mp2` and checked against the
//! dense method. `README.md` beside the manifest is the map, `../README.md`
//! the method's digest, and `notes/<module>.md` each module's account.
//!
//! This file and the manifest are fixed by the crate's first issue (#6310):
//! a later module fills its own file and never edits this list.

#![forbid(unsafe_code)]

// Shared by every module.
pub mod goldens;
pub mod thresholds;

// The generated equations, and what runs them.
pub mod execute;
pub mod plan;

// The active space: its density matrices, and the metric over them.
pub mod active;
pub mod basis;

// The local orbitals, the region near the active space and the spaces.
pub mod first_order;
pub mod reference;
pub mod region;
pub mod spaces;

// The equations.
pub mod effective;
pub mod residual;
pub mod solve;

// The pipeline end to end.
pub mod energy;

//! Closed-shell DLPNO-CCSDT energies on the host (milestone 125): singles,
//! doubles and triples relaxed together, every term of the triples residual
//! kept, over `fb-dlpno-ccsd` and `fb-dlpno-mp2` and checked against
//! canonical DF-CCSDT and a dense oracle. `README.md` beside the manifest is
//! the map, `../README.md` the method's digest, and `notes/<module>.md` each
//! module's account.
//!
//! This file and the manifest are fixed by the crate's first issue (#6233):
//! a later module fills its own file and never edits this list.

#![forbid(unsafe_code)]

// Shared by every module.
pub mod goldens;
pub mod thresholds;

// The oracle: dense T1-dressed DF-CCSDT in any orthonormal orbitals.
pub mod dense;

// The triples, their spaces and their integrals.
pub mod blocks;
pub mod dress;
pub mod overlaps;
pub mod t0;
pub mod triples;

// The triples residual, a term each.
pub mod ladder;
pub mod pairs_coupling;
pub mod quadratic;
pub mod ring;
pub mod source_hole;
pub mod source_particle;

// The triples in the singles and doubles residuals.
pub mod feedback;

// The pipeline end to end, and its memory.
pub mod energy;
pub mod store;

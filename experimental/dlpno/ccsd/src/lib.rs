//! Closed-shell DLPNO-CCSD energies on the host (milestone 112), over
//! `fb-dlpno-mp2`'s machinery and checked against canonical DF-CCSD and a
//! dense oracle. `README.md` beside the manifest is the map, `../README.md`
//! the method's digest, and `notes/<module>.md` each module's account.
//!
//! This file and the manifest are fixed by the crate's first issue (#5731):
//! a later module fills its own file and never edits this list.

#![forbid(unsafe_code)]

// Shared by every module (#5731).
pub mod goldens;
pub mod linalg;
pub mod thresholds;

// The oracle: dense T1-dressed DF-CCSD in any orthonormal orbitals.
pub mod dense;

// The integrals and the pairs.
pub mod pairs;
pub mod pno_integrals;
pub mod transform_vv;

// The residual, a term each.
pub mod dress;
pub mod r1;
pub mod r2_fock;
pub mod r2_ladder;
pub mod r2_ring;

// The pipeline end to end.
pub mod energy;

//! Closed-shell DLPNO-MP2 energies on the host (milestone 105), each module
//! checked against canonical DF-MP2 or its own identities. `README.md`
//! beside the manifest is the map, `../README.md` the method's digest, and
//! `notes/<module>.md` each module's account.
//!
//! This file and the manifest are fixed by the crate's first issue (#5522):
//! a later module fills its own file and never edits this list.

#![forbid(unsafe_code)]

// Shared by every module (#5522).
pub mod linalg;
pub mod molecules;
pub mod thresholds;

// The pieces, each its own issue.
pub mod doi;
pub mod eri3;
pub mod localize;
pub mod pao;
pub mod pno;
pub mod residual;
pub mod sparse_map;

// Built over sparse_map.
pub mod domains;
pub mod local_fit;
pub mod prescreen;
pub mod transform;

// The pipeline end to end.
pub mod energy;

//! The relativistic milestone's prototypes (milestone 103): spin-free X2C
//! and spin-orbit coupling, on the host in plain Rust, each module checked
//! against a committed PySCF reference. `README.md` beside the manifest is
//! the map; `notes/<module>.md` is each module's account.
//!
//! This file and the manifest are fixed by the crate's first issue (#5447):
//! a later module fills its own file and never edits this list.

#![forbid(unsafe_code)]

pub mod linalg;
pub mod molecules;

pub mod pvp;
pub mod pvp_gradient;

pub mod atomic;
pub mod dlu;
pub mod dlu_gradient;
pub mod x2c;
pub mod x2c_gradient;

pub mod amfi;
pub mod so2e;
pub mod soc;
pub mod spin_rdm;
pub mod x2c_soc;

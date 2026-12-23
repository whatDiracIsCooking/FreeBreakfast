//! A density-fitted closed-shell SCF on the host (milestone 108): the
//! three-centre integrals `(μν|P)` and their nuclear derivatives, the fitted
//! J and K, the restricted Hartree-Fock from the SAD stamps by DIIS, a Fock
//! hook for a caller's density-dependent term, and the coupled-perturbed
//! solver, in plain Rust over the tree's device-free crates, each module
//! checked against a committed PySCF reference. `README.md` beside the
//! manifest is the map.
//!
//! This file and the manifest are fixed by the crate's first issue (#5657):
//! a later module fills its own file and never edits this list.

#![forbid(unsafe_code)]

pub mod linalg;
pub mod molecules;

pub mod three_center;
pub mod three_center_gradient;

pub mod jk;

pub mod rhf;

pub mod hook;

pub mod cphf;

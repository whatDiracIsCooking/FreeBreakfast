//! A density-fitted closed-shell SCF on the host (milestone 108): the
//! three-centre integrals `(μν|P)` and their nuclear derivatives, the fitted
//! J and K, the restricted Hartree-Fock from the SAD stamps by DIIS, a Fock
//! hook for a caller's density-dependent term, and the coupled-perturbed
//! solver, in plain Rust over the tree's device-free crates, each module
//! checked against a committed PySCF reference. `README.md` beside the
//! manifest is the map.
//!
//! Milestone 108 fixed this file and the manifest at its first issue
//! (#5657); milestone 110 adds the open shell and the gradients to the list,
//! each with its module, and leaves the manifest as it is.

#![forbid(unsafe_code)]

pub mod linalg;
pub mod molecules;

pub mod three_center;
pub mod three_center_cubic;
pub mod three_center_derivative;
pub mod three_center_gradient;
pub mod three_center_hessian;

pub mod directional;

pub mod jk;
pub mod jk_derivative;

pub mod one_electron_second;

pub mod rhf;

pub mod rhf_gradient;

pub mod two_electron_hessian;

pub mod two_electron_cubic;

pub mod rhf_hessian;

pub mod rhf_cubic;

pub mod uhf;

pub mod uhf_gradient;

pub mod hook;

pub mod cphf;

pub mod ucphf;

pub mod uhf_hessian;

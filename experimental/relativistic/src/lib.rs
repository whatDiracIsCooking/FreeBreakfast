//! The relativistic milestones' prototypes: spin-free X2C and spin-orbit
//! coupling (milestone 103), then heavy elements, Gaussian nuclei, second
//! derivatives, spin-orbit states and their derivatives, property picture
//! changes and the spin-free two-electron picture change (milestone 107),
//! then two-component X2C with its SCF and gradient, Gaussian-nucleus
//! derivatives and couplings over SA-CASSCF orbitals (milestone 122),
//! on the host in plain Rust, each module checked against a committed
//! PySCF reference. `README.md` beside the manifest is the map;
//! `notes/<module>.md` is each module's account.
//!
//! This file and the manifest are fixed by each round's first issue
//! (#5447, #5635, #6161): a later module fills its own file and never edits this
//! list.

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

// Milestone 107 (#5635): each file holds a one-line doc until its issue.
pub mod gaussian_nucleus;
pub mod pvp_hessian;

pub mod dlu_hessian;

pub mod state_interaction;
pub mod x2c_amfi;

pub mod soc_adjoint;
pub mod soc_integral_gradient;
pub mod soc_partials;
pub mod soc_tangent;

pub mod property;
pub mod pvp_property;

pub mod amf_x2c;
pub mod scalar2e;

// Milestone 122 (#6161): each file holds a one-line doc until its issue.
pub mod spinor_dlu;
pub mod spinor_dlu_gradient;
pub mod spinor_x2c;

pub mod ghf;
pub mod ghf_gradient;
pub mod spinor_ci;
pub mod spinor_jk;

pub mod soc_sa_adjoint;
pub mod soc_sa_tangent;

pub mod dlu_gaussian_derivatives;
pub mod gaussian_nucleus_gradient;
pub mod gaussian_nucleus_hessian;

//! Implicit solvation on the host (milestone 109): C-PCM, IEF-PCM, SS(V)PE
//! and COSMO on a switching/Gaussian cavity surface, as `pyscf.solvent.pcm`
//! discretizes them, over `experimental/host_scf`. The smeared surface
//! charges are s-type auxiliary functions, so the surface potential and the
//! Fock term are host_scf's three-centre contractions. Each module is
//! checked against a committed PySCF reference or a finite difference.
//! `README.md` beside the manifest is the map, and its "The scheme" the one
//! statement of every formula.
//!
//! This file and the manifest are fixed by each round's first issue (#5665,
//! #5896, #6395): a later module fills its own file and never edits this list. A
//! module that is one line is not built yet; the line names its issue.

#![forbid(unsafe_code)]

pub mod reference;

pub mod surface;

pub mod matrices;

pub mod esp;

pub mod energy;

pub mod scf;

pub mod surface_gradient;

pub mod esp_gradient;

pub mod gradient;

pub mod response;

pub mod nonequilibrium;

pub mod state_averaged_gradient;

pub mod matrix_free;

pub mod iterative;

pub mod walk;

pub mod surface_derivative;

pub mod surface_hessian;

pub mod double_layer_hessian;

pub mod esp_derivative;

pub mod esp_hessian;

pub mod hessian;

pub mod fock_derivative;

pub mod uhf;

pub mod uhf_gradient;

pub mod smd;

pub mod cds;

pub mod cds_gradient;

pub mod frame;

pub mod total_hessian;

pub mod stationary;

pub mod smd_gradient;

pub mod cds_hessian;

pub mod smd_hessian;

pub mod dynamics;

pub mod ks;

pub mod ks_gradient;

pub mod ks_response;

pub mod excitations;

pub mod ks_hessian;

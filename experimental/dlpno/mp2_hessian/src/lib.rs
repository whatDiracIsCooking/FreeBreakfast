//! The analytic nuclear Hessian of the closed-shell DLPNO-MP2 correlation
//! energy on the host (milestone 120): `../mp2_gradient`'s reverse pass at
//! frozen maps, differentiated forwards along one direction at a time, each
//! module checked against a finite difference of the function whose tangent
//! it is. `README.md` beside the manifest is the map, `../README.md`, "The
//! Hessian", the method, and `notes/<module>.md` each module's account.
//!
//! This file and the manifest are fixed by the crate's first issue (#6091):
//! a later module fills its own file and never edits this list.

#![forbid(unsafe_code)]

// The references and the converged points every check is taken at.
pub mod harness;

// The pair stage's pieces: forwards to first order, and their adjoints'
// tangents.
pub mod amplitudes;
pub mod domain;
pub mod domain_adjoint;
pub mod local_fit;
pub mod partials;
pub mod pno;
pub mod pno_adjoint;
pub mod subspace;

// The orbital stage's pieces, both ways, and the SCF's.
pub mod localize;
pub mod localize_adjoint;
pub mod orbital_response;
pub mod projector;
pub mod relax;
pub mod transform;

// The integrals' first derivatives along a direction, and the contracted
// second derivatives.
pub mod explicit;
pub mod fock;
pub mod geometry;

// The two stages' tangents, forwards and backwards, and the Hessian.
pub mod hessian;
pub mod hessian_vector;
pub mod interchange;
pub mod orbital_stage;
pub mod orbitals_adjoint;
pub mod pair_stage;
pub mod pairs_adjoint;

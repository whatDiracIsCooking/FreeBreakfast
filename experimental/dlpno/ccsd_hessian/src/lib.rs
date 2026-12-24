//! The analytic nuclear Hessian of the closed-shell DLPNO-CCSD correlation
//! energy on the host (milestone 131): `../ccsd_gradient`'s reverse pass
//! through the Λ Lagrangian at frozen choices, differentiated forwards along
//! one direction at a time, with `../mp2_hessian`'s tangents where the two
//! methods share a stage. Each module is checked against a finite difference
//! of the function whose tangent it is. `README.md` beside the manifest is
//! the map, `../README.md`, "The CCSD Hessian", the method, and
//! `notes/<module>.md` each module's account.
//!
//! This file and the manifest are fixed by the crate's first issue (#6573):
//! a later module fills its own file and never edits this list.

#![forbid(unsafe_code)]

// The canonical references, and the converged points every check is taken
// at.
pub mod goldens;
pub mod harness;

// The pair stage's pieces outside the residual, both ways.
pub mod blocks;
pub mod crude;
pub mod dress;
pub mod energy;
pub mod pno;
pub mod spaces;

// The residual to first order, a term each, then whole, both ways.
pub mod fock;
pub mod own_terms;
pub mod residual;
pub mod ring;
pub mod ring_adjoint;
pub mod singles;

// The two linear solves of a direction.
pub mod amplitudes;
pub mod lambda;

// The orbital stage's transformations to like pairs, and the two stages'
// tangents, forwards and backwards.
pub mod orbital_stage;
pub mod orbitals_adjoint;
pub mod pair_stage;
pub mod pairs_adjoint;
pub mod transform_vv;

// The Hessian: one direction, the matrix, and the matrix by interchange.
pub mod hessian;
pub mod hessian_vector;
pub mod interchange;

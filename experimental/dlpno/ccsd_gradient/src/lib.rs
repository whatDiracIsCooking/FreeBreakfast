//! The analytic nuclear gradient of the closed-shell DLPNO-CCSD
//! correlation energy on the host (milestone 123): `../ccsd`'s energy at
//! frozen maps, classes, ranks and counts, differentiated in reverse, with
//! `../mp2_gradient`'s pieces where the two methods share a stage. Each
//! module is checked against a finite difference of the forward function it
//! reverses. `README.md` beside the manifest is the map, `../README.md`,
//! "The CCSD gradient", the method, and `notes/<module>.md` each module's
//! account.
//!
//! This file and the manifest are fixed by the crate's first issue (#6196):
//! a later module fills its own file and never edits this list.

#![forbid(unsafe_code)]

// What every module accumulates into, what is differentiated, and the
// reference it is checked against.
pub mod adjoint;
pub mod frozen;
pub mod goldens;

// The pair stage's pieces outside the residual, each its own adjoint.
pub mod blocks;
pub mod dress;
pub mod energy;
pub mod pno;
pub mod spaces;

// The residual backwards, a term each, then whole.
pub mod fock;
pub mod own_terms;
pub mod residual;
pub mod ring;
pub mod singles;

// The orbital stage's transformations to like pairs, and the stage.
pub mod orbitals;
pub mod transform_vv;

// The multipliers, the pair stage backwards, the dropped pairs and the
// gradient.
pub mod crude;
pub mod gradient;
pub mod lambda;
pub mod pairs;

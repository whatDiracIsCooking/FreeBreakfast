//! The analytic nuclear gradient of the closed-shell DLPNO-MP2 correlation
//! energy on the host (milestone 113): `../mp2`'s energy at frozen maps,
//! differentiated in reverse, each module checked against a finite
//! difference of the forward function it reverses. `README.md` beside the
//! manifest is the map, `../README.md`, "The gradient", the method, and
//! `notes/<module>.md` each module's account.
//!
//! This file and the manifest are fixed by the crate's first issue (#5749):
//! a later module fills its own file and never edits this list.

#![forbid(unsafe_code)]

// What is differentiated, and the references it is checked against.
pub mod frozen;
pub mod harness;

// The pieces of the pair stage, each its own adjoint.
pub mod local_fit;
pub mod pao;
pub mod pno;
pub mod residual;

// The pieces of the orbital stage, and the Fock matrix's derivative.
pub mod boys;
pub mod fock_gradient;
pub mod localize;
pub mod transform;

// The reverse pass: the two stages, the geometry, the orbital response.
pub mod explicit;
pub mod gradient;
pub mod orbitals;
pub mod pairs;

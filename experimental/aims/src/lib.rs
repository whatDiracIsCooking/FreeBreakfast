//! Adiabatic multiple spawning on a two-state model cone, on the host.
//!
//! The dynamics sees electronic structure only through [`electronic::Electronic`];
//! [`electronic::Surrogate`] implements it over the closed-form model of
//! [`model`]. The working equations are in `experimental/dynamics/note.md`.

pub mod basis;
pub mod checkpoint;
pub mod crude;
pub mod electronic;
pub mod gaussian;
pub mod grid;
pub mod hessian;
pub mod initial;
pub mod model;
pub mod quadrature;
pub mod refine;
pub mod run;
pub mod selection;
pub mod spawn;
pub mod trajectory;

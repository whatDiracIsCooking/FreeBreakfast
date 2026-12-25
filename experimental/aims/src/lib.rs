//! Adiabatic multiple spawning on model surfaces, on the host.
//!
//! The dynamics sees electronic structure only through [`electronic::Electronic`];
//! [`electronic::Surrogate`] implements it over the closed-form two-state model of
//! [`model`], and [`lvc::LvcSurrogate`] over its linear-vibronic model of N states. The working equations are in `experimental/dynamics/note.md`.

pub mod basis;
pub mod boys;
pub mod checkpoint;
pub mod crude;
pub mod electronic;
pub mod field;
pub mod gaussian;
pub mod grid;
pub mod hessian;
pub mod initial;
pub mod lvc;
pub mod model;
pub mod pool;
pub mod quadrature;
pub mod refine;
pub mod run;
pub mod selection;
pub mod spawn;
pub mod trajectory;

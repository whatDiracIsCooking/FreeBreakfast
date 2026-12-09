//! The closed-shell DF-CCSD energy's phases (`docs/ccsd.md`, "The
//! phases"), each a walk of tasks dealt over every GPU, over the
//! contraction and kernels of the crate.

#![forbid(unsafe_code)]

pub mod density;
pub mod dress;
pub mod ladder;
pub mod lambda;
pub mod relaxation;
pub mod residual;

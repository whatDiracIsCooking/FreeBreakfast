//! The one-root body (`docs/nevpt2_cubic.md`, "One root, assembled"), by
//! its sides:
//!
//! - [`casscf`]: the CASSCF parts, the κ_oo rows and `multiplier_z`.
//! - [`functional`]: N's parts and `multiplier_zc`.

pub mod casscf;
pub mod functional;

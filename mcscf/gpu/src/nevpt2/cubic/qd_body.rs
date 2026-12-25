//! A QD state's body (`docs/nevpt2_cubic.md`, "A QD state", "One root,
//! assembled"): term (i)'s Lagrangian L\[W\]'s parts past k = 3 at one
//! symmetric W, by its sides, each `(3 n_atom)³` over the caller's
//! coordinates, unsummed.
//!
//! - [`casscf`]: E_ρ's places at ρ = diag W, the Z terms, the κ_oo rows,
//!   `multiplier_z` and ζ's Hessian shares at ζ^C.
//! - [`functional`]: E^corr\[W\] + Φ^SA's parts and `multiplier_zc`.

pub mod casscf;
pub mod functional;

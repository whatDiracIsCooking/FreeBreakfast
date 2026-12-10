//! EOM-CCSD's phases over the converged amplitudes' (`docs/eom_ccsd.md`,
//! "The phases"), each a walk of tasks dealt over every GPU as the
//! amplitudes' phases are, over the contraction of `fb_recipes::einsum`.

#![forbid(unsafe_code)]

pub mod right;
pub mod transition;

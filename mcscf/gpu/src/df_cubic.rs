//! The CASSCF cubic's step bodies (`docs/casscf_cubic.md`, "Steps"), each
//! the method crate's side of a step whose wrapper is `fb-steps`'
//! (`docs/step.md`, "The step's side and the method crate's"):
//!
//! - `casscf_cubic_response`'s state-specific group k = 2 at
//!   `∂_λ 𝔡_I·λ^z + 𝔡_I ∘ τ^z` ([`k2`](k2()), its layout [`K2Spans`], its
//!   inputs [`K2Inputs`] and the ERI buffer its calls take, [`k2_least`]);
//! - the `df_cubic` step's group k = 3, eq. exyz at a root's density less
//!   the moved term ([`k3`](k3()), its layout [`K3Spans`], its inputs
//!   [`K3Inputs`] and the ERI buffer its calls take, [`k3_least`]).

#![forbid(unsafe_code)]

mod k2;
mod k3;

pub use k2::{K2Inputs, K2Spans, K2Tenants, k2, k2_least};
pub use k3::{K3Inputs, K3Spans, k3, k3_least};

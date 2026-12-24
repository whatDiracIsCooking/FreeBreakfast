//! The CASSCF cubic's step bodies (`docs/casscf_cubic.md`, "Steps"), each
//! the method crate's side of a step whose wrapper is `fb-steps`'
//! (`docs/step.md`, "The step's side and the method crate's"):
//!
//! - `casscf_cubic_response`'s body, the groups k = 2, 1 and 0 each into
//!   its own accumulator, state-specific ([`response`](response())) and at
//!   a state average's root whose weights all differ
//!   ([`response_averaged`]), its layout [`ResponseSpans`] and its tenants
//!   [`ResponseTenants`], and the ERI buffer its calls take,
//!   [`response_least`]), and E_ρ's at a ρ of either sign with every
//!   pair's rotation a parameter ([`mixture`], `docs/nevpt2_cubic.md`, "A
//!   QD state"), over:
//! - `casscf_cubic_response`'s groups k = 1 and k = 0, state-specific and
//!   at a state average's root
//!   ([`k1`](k1()) and [`k0`](k0()), their layout [`K10Spans`] and its
//!   tenants [`K10Tenants`], their inputs [`K10Inputs`] and the ERI buffer
//!   their calls take, [`k10_least`]);
//! - `casscf_cubic_response`'s group k = 2 at
//!   `∂_λ 𝔡_I·λ^z + 𝔡_I ∘ τ^z`, and a state average's `𝔡_{z^z}`
//!   ([`k2`](k2()) and [`k2_averaged`], their layout [`K2Spans`], their
//!   inputs [`K2Inputs`] and [`K2Average`], and the ERI buffer their calls
//!   take, [`k2_least`]);
//! - the groups' terms that carry the multiplier alone, at a caller's z
//!   and z^x and any number of roots, one root of weight 1 included
//!   ([`k2_z`], [`k1_z`] and [`k0_z`]): the NEVPT2 cubic's Z terms and
//!   its multiplier term (`docs/nevpt2_cubic.md`, "One root, assembled");
//! - the `df_cubic` step's group k = 3, eq. exyz at a root's density less
//!   the moved term ([`k3`](k3()), its layout [`K3Spans`], its inputs
//!   [`K3Inputs`] and the ERI buffer its calls take, [`k3_least`]), and
//!   at a state average's root ([`k3_averaged`] and z's share
//!   [`K3Average`], formed from z by [`k3_average`] in its layout
//!   [`K3AverageSpans`], from [`K3AverageInputs`] into
//!   [`K3AverageInto`]);
//! - a dynamically weighted root's total, eq. dw over the bodies' runs a
//!   root at a time ([`dynamic`](dynamic())), host arithmetic.

#![forbid(unsafe_code)]

mod dynamic;
mod k10;
mod k2;
mod k3;
mod k3_average;
mod response;

pub use dynamic::dynamic;
pub use k2::{
    K2Average, K2Inputs, K2Spans, K2Tenants, k2, k2_averaged, k2_least, k2_z, k2_z_magnitude,
};
pub use k3::{K3Average, K3Inputs, K3Spans, k3, k3_averaged, k3_least};
pub use k3_average::{K3AverageInputs, K3AverageInto, K3AverageSpans, k3_average};
pub use k10::{K10Inputs, K10Spans, K10Tenants, k0, k0_z, k1, k1_z, k10_least};
pub use response::{
    ResponseSpans, ResponseTenants, mixture, response, response_averaged, response_least,
};

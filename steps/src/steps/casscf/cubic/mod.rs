//! The DF-CASSCF cubic after the Hessian (`docs/casscf_cubic.md`,
//! "Steps"), each step the wrapper of its body in
//! [`fb_mcscf::df_cubic`]: `DfCubic<Casscf>` ([`df_cubic`]), the group
//! k = 3 at the root's density, and `casscf_cubic_response`
//! ([`response`]), the groups k = 2, 1 and 0 of one root.

pub mod df_cubic;
pub mod response;

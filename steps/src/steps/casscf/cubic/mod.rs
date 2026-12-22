//! The DF-CASSCF cubic after the Hessian (`docs/casscf_cubic.md`,
//! "Steps"), each step the wrapper of its body in
//! [`fb_mcscf::df_cubic`]: `DfCubic<Casscf>` ([`df_cubic`]), the group
//! k = 3 at the root's density, `casscf_cubic_response`
//! ([`response`]), the groups k = 2, 1 and 0 of one root, and `Cubic<Casscf>`
//! ([`sum`]), their sum, its checks and its normal-mode constants.

pub mod df_cubic;
pub mod response;
pub mod sum;

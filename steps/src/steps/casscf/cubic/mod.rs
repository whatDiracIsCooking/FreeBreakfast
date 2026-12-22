//! The DF-CASSCF cubic after the Hessian (`docs/casscf_cubic.md`,
//! "Steps"), each step the wrapper of its body in
//! [`fb_mcscf::df_cubic`]: `DfCubic<Casscf>` ([`df_cubic`]), the group
//! k = 3 at the root's density.

pub mod df_cubic;

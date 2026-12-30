//! The SC- or PC-NEVPT2 cubic of a one-root CASSCF after the Hessian's
//! steps (`docs/nevpt2_cubic.md`, "Steps"), each step the wrapper of its
//! body in `fb_mrpt` or `fb_mcscf`: k = 3 is `DfCubic<Casscf>` beside `[nevpt2]`
//! (`crate::steps::casscf::cubic::df_cubic`), the CASSCF's group at the
//! Lagrangian's relaxed density, `nevpt2_cubic_skeleton` ([`skeleton`]),
//! ⟨N_I, I^ABC⟩ at `nevpt2_response`'s adjoint, and
//! `nevpt2_cubic_response` ([`response`]), b^A, the multiplier
//! responses along the Hessian's kept tangents and the parts past k = 3;
//! their sum is `Cubic<Casscf>`'s beside `[nevpt2]` ([`sum`]).
//!
//! **Its files** (`docs/step_files.md`, "Files"), off by default:
//! `nevpt2_cubic_skeleton.npy`, `(3 n_atom)³` in C order as held;
//! `nevpt2_cubic_response.json`, the solves' residuals, products and max
//! |z^c,A| and the product's raw asymmetry, `nevpt2_cubic_response_b.npy`,
//! `_zc.npy` and `_z.npy`, b^A, z^c,A and (Z, z)^A, `k ×` a coordinate's
//! rows in C order as held, and a `nevpt2_cubic_response_<part>.npy` for
//! each part, `(3 n_atom)³` in C order as held.

pub(crate) mod response;
pub(crate) mod skeleton;
pub(crate) mod sum;
mod tenants;
pub(crate) mod terms;

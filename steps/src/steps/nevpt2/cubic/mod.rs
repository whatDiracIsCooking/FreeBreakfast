//! The SC- or PC-NEVPT2 cubic of a one-root CASSCF after the Hessian's
//! steps (`docs/nevpt2_cubic.md`, "Steps"), each step the wrapper of its
//! body in `fb_mcscf`: k = 3 is `DfCubic<Casscf>` beside `[nevpt2]`
//! (`crate::steps::casscf::cubic::df_cubic`), the CASSCF's group at the
//! Lagrangian's relaxed density, and `nevpt2_cubic_skeleton`
//! ([`skeleton`]), ⟨N_I, I^ABC⟩ at `nevpt2_response`'s adjoint.
//!
//! **Its files** (`docs/step_files.md`, "Files"), off by default:
//! `nevpt2_cubic_skeleton.npy`, `(3 n_atom)³` in C order as held.

pub mod skeleton;

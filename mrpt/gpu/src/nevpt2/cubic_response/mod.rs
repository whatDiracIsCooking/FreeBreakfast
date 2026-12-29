//! The NEVPT2 cubic's multiplier responses (`docs/nevpt2_cubic.md`, "The
//! 2n+1 form"): b^A, z^c,A, ζ^A, (Z, z)^A and μ^A, one submodule a piece.

pub mod n_share;
pub mod qd_dynamic_solve;
pub mod qd_n_share;
pub mod qd_pairs_share;
pub mod qd_solve;
pub mod qd_source;
pub mod qd_weight_rows;
pub mod qd_weight_share;
pub mod qd_z_share;
pub mod rho_share;
pub mod solve;
pub mod source;
pub mod z_share;
pub mod zc_response;

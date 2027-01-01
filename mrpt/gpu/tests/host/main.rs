//! `fb-mrpt`' host cases, one module a former file of `tests/`, in one
//! binary: one process and one link (`docs/testing.md`, "Running on a
//! card: the process model").

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::float_cmp,
    clippy::panic_in_result_fn,
    reason = "a test binary"
)]
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "test sizes are literals"
)]

#[path = "../common/mod.rs"]
mod common;

mod caspt2_conditioning;
mod caspt2_core_excited_refusal;
mod caspt2_nac_coupling;
mod caspt2_xdw_weights;
mod caspt2_xms_rotation_adjoint;
mod nevpt2_cubic_dynamic;
mod nevpt2_cubic_eigenvalue;
mod nevpt2_cubic_koo;
mod nevpt2_divisions;
mod nevpt2_dynamic_weights;
mod nevpt2_eigenvector_response;
mod nevpt2_gate_scratch;
mod nevpt2_hessian_share;
mod nevpt2_hessian_tangents;
mod nevpt2_pc_degenerate_pairs;
mod nevpt2_plan_parity;
mod nevpt2_sc_hessian;
mod nevpt2_tile_cap;

//! `fb-mcscf`' host cases, one module a former file of `tests/`, in one
//! binary: one process and one link (`docs/testing.md`, "Running on a
//! card: the process model").

#![expect(clippy::unwrap_used, reason = "a test binary")]
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "test sizes are literals"
)]

#[path = "../common/mod.rs"]
mod common;

mod casscf_cubic_reference_guard;
mod cubic_dynamic;
mod cubic_rotation;
mod df_cubic_layouts;
mod dynamic_hessian;
mod dynamic_weights_third;
mod exy_spans;
mod fd_generator_contracts;
mod nevpt2_cubic_reference_guard;
mod nevpt2_hessian_references;
mod ras;

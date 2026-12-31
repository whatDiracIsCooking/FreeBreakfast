//! `fb-integrals-host`' host cases, one module a former file of `tests/`, in one
//! binary: one process and one link (`docs/testing.md`, "Running on a
//! card: the process model").

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::use_debug,
    reason = "a test binary"
)]
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "test sizes are literals"
)]

#[path = "../common/mod.rs"]
mod common;

mod df_metric_cubic;
mod gradient;
mod gradients;
mod hessian_store;
mod kinetic;
mod metric;
mod metric_hessian;
mod one_electron_cubic;
mod one_electron_derivative;
mod one_electron_hessian;
mod overlap;
mod overlap_half_gradient;
mod overlap_mixed;
mod overlap_rotated;
mod plane_wave;
mod potential_en;
mod r_moment;
mod r_moment_gradient;
mod r_moment_hessian;

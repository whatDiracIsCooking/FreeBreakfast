//! `fb-integrals-sys`' device cases, one module a former file of `tests/`, in one
//! binary: one process and one link (`docs/testing.md`, "Running on a
//! card: the process model").

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::float_cmp,
    clippy::let_underscore_must_use,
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

mod conventional;
mod pack_lower;
mod record_bound;
mod records_and_gather;
mod three_center_spherical;
mod transpose_squares;

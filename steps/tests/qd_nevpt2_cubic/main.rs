//! `fb-steps`' device cases of the SC-QD-NEVPT2 cubic's examples at fixed
//! weights and of PC's refusals in a cubic's run, in a binary of their
//! own: beside `device`'s cases, the slow cases' nightly run passes a
//! binary's deadline on both cards (`docs/testing.md`, "Running on a card:
//! the process model").

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::print_stderr,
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

mod qd_nevpt2_cubic_device;

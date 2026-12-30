//! `fb-steps`' device case of the PC-QD-NEVPT2 cubic's example at equal
//! weights, in a binary of its own: its chain beside another slow case
//! passes a binary's nightly deadline on the slower card
//! (`docs/testing.md`, "Running on a card: the process model").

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

mod qd_nevpt2_cubic_pc_equal_device;

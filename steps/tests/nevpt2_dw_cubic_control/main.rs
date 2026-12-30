//! `fb-steps`' device case of the dynamically weighted QD-NEVPT2 cubic's
//! control at no weight corrections, in a binary of its own: its two
//! chains beside another slow case pass a binary's nightly deadline on the
//! slower card (`docs/testing.md`, "Running on a card: the process model").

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

mod nevpt2_dw_cubic_control_device;

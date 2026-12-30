//! `fb-steps`' device cases of the open-shell NEVPT2 cubic, in a binary
//! of their own: beside the rest, the slow cases' nightly run passes a
//! binary's deadline on both cards, and one of the two has finished on no
//! night (`docs/testing.md`, "Running on a card: the process model").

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

mod nevpt2_open_shell_cubic_device;

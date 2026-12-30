//! `fb-mrpt`' device case of the QD body cubic at unequal weights under
//! PC, in a binary of its own: beside another of the body's cases, the
//! slow cases' nightly run passes a binary's deadline on the slower card
//! (`docs/testing.md`, "Running on a card: the process model").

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

mod nevpt2_cubic_qd_body_unequal_pc_device;

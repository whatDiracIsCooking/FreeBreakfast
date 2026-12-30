//! `fb-mrpt`' device case of the QD body cubic's CASSCF side in its
//! three groups, in a binary of its own: beside the rest, the slow cases'
//! nightly run passes a binary's deadline on the slower card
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

mod nevpt2_cubic_qd_body_casscf_parts_device;

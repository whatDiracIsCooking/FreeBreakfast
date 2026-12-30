//! `fb-mrpt`' device cases of the NEVPT2 cubic's one-root parts, the
//! probes the assembly sums, in a binary of their own: beside the rest,
//! the slow cases' nightly run passes a binary's deadline on the slower
//! card (`docs/testing.md`, "Running on a card: the process model").

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::use_debug,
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

mod nevpt2_cubic_cas_parts_device;
mod nevpt2_cubic_multiplier_z_device;
mod nevpt2_cubic_multiplier_zc_device;
mod nevpt2_cubic_n_parts_device;

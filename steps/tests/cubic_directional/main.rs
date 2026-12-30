//! `fb-steps`' device cases of the cubics held to a directional
//! difference, the state-averaged and dynamically weighted CASSCF's and
//! the NEVPT2 response's, in a binary of their own: beside the rest, the
//! slow cases' nightly run passes a binary's deadline on both cards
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

mod casscf_dw_cubic_directional_device;
mod casscf_sa_cubic_directional_device;
mod nevpt2_cubic_response_device;

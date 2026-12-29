//! `fb-mrpt`' device cases of the NEVPT2 cubic's one-root assembly and
//! the one-root body's functional side, in a binary of their own: beside
//! the rest, the slow cases' nightly run passes a binary's deadline on the
//! slower card (`docs/testing.md`, "Running on a card: the process
//! model").

#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "test sizes are literals"
)]

#[path = "../common/mod.rs"]
mod common;

mod nevpt2_cubic_assembly_device;
mod nevpt2_cubic_one_root_functional_device;

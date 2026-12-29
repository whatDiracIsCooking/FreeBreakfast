//! `fb-steps`' device cases of the stability check, in a binary of their
//! own: beside the rest, the slow cases' nightly run passes a binary's
//! deadline on both cards (`docs/testing.md`, "Running on a card: the
//! process model").

#[path = "../common/mod.rs"]
mod common;

mod stability_device;

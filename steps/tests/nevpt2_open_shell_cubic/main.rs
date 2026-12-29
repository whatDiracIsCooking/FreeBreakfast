//! `fb-steps`' device cases of the open-shell NEVPT2 cubic, in a binary
//! of their own: beside the rest, the slow cases' nightly run passes a
//! binary's deadline on both cards, and one of the two has finished on no
//! night (`docs/testing.md`, "Running on a card: the process model").

#[path = "../common/mod.rs"]
mod common;

mod nevpt2_open_shell_cubic_device;

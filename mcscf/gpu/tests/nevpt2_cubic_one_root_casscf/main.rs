//! `fb-mcscf`' device case of the NEVPT2 cubic's one-root body's CASSCF
//! side, in a binary of its own: beside the rest, the slow cases' nightly
//! run passes a binary's deadline on the slower card (`docs/testing.md`,
//! "Running on a card: the process model").

#[path = "../common/mod.rs"]
mod common;

mod nevpt2_cubic_one_root_casscf_device;

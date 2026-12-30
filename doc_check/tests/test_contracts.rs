//! The `test_*` experiment's outside half (`docs/testing.md`,
//! "Postconditions and invariants"; `fb_doc_check::contract_modes` has the
//! whole): an integration test is a crate of its own, linking the library
//! built without `cfg(test)`, as another crate's tests do. In a debug build
//! here the library's `#[debug_ensures]` fires and its `#[test_ensures]`
//! does not, so a `test_*` contract is off wherever the tree's
//! integration tests and device cases run, and the tree writes none.
//!
//! Tier 3: it calls two host functions and links nothing.

#![expect(clippy::let_underscore_must_use, reason = "a test binary")]
#![forbid(unsafe_code)]
#![cfg(debug_assertions)]

use fb_doc_check::contract_modes::{debug_ensures_probe, test_ensures_probe};

/// The finding: the library's broken `#[test_ensures]` is not checked
/// here, and the call returns what it computed.
#[test]
fn a_librarys_test_ensures_is_off_in_an_integration_test() {
    assert_eq!(test_ensures_probe(), 0);
}

/// The control: the same promise as a `#[debug_ensures]` is checked here,
/// so the build is a debug one and contracts reach this crate.
#[test]
#[should_panic(expected = "the debug probe returns one")]
fn a_librarys_debug_ensures_fires_in_an_integration_test() {
    let _ = debug_ensures_probe();
}

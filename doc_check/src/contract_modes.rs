//! The experiment behind the tree's answer to the `contracts` crate's
//! `test_*` attributes (`docs/testing.md`, "Postconditions and
//! invariants"): where does a library's `#[test_ensures]` fire?
//!
//! Two functions, alike but for the mode of the one postcondition each
//! breaks: [`test_ensures_probe`]'s is `#[test_ensures]`,
//! [`debug_ensures_probe`]'s `#[debug_ensures]`. Each returns 0 where its
//! postcondition promises 1, so its check panics wherever it is compiled
//! in. Three crates call them, each in a debug build:
//!
//! - this library's own unit tests, built with `cfg(test)`: both fire;
//! - its integration test, `tests/test_contracts.rs`, a crate of its own
//!   that links this library built without `cfg(test)`, as another
//!   crate's tests and a doctest do: only the debug one fires;
//! - the doctest below, the same way.
//!
//! `test_*` expands to a `debug_assert!` under `#[cfg(test)]`, and a `cfg`
//! is decided in the crate that defines the function, not in the one that
//! calls it. So a library's `test_*` contract is on in its unit tests
//! alone, and the tree writes none.
//!
//! ```
//! # #[cfg(debug_assertions)]
//! assert_eq!(fb_doc_check::contract_modes::test_ensures_probe(), 0);
//! ```

use contracts::{debug_ensures, test_ensures};

/// Returns 0, which breaks the test-only postcondition below.
#[must_use]
#[test_ensures(ret == 1, "the test-only probe returns one")]
pub fn test_ensures_probe() -> u32 {
    0
}

/// Returns 0, which breaks the debug postcondition below.
#[must_use]
#[debug_ensures(ret == 1, "the debug probe returns one")]
pub fn debug_ensures_probe() -> u32 {
    0
}

#[cfg(all(test, debug_assertions))]
#[expect(clippy::let_underscore_must_use, reason = "a test module")]
mod tests {
    use super::{debug_ensures_probe, test_ensures_probe};

    /// The positive control: under `cfg(test)`, in the crate that defines
    /// it, a `#[test_ensures]` is on, so the integration test's silence is
    /// the mode's, not a broken probe's.
    #[test]
    #[should_panic(expected = "the test-only probe returns one")]
    fn a_test_ensures_fires_in_its_own_crates_unit_tests() {
        let _ = test_ensures_probe();
    }

    #[test]
    #[should_panic(expected = "the debug probe returns one")]
    fn a_debug_ensures_fires_in_its_own_crates_unit_tests() {
        let _ = debug_ensures_probe();
    }
}

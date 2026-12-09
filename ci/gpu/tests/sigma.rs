//! `fb_ci::sigma::Sigma` with no device, under a dry budget: what `new`
//! refuses, and the sizes it declares to its caller's `mem_budget`.

#![allow(
    clippy::disallowed_macros,
    reason = "a test builds its ledger on the plain heap: the harness allocates, not a step's body"
)]

use fb_ci::sigma::{Layout, Sigma};
use fb_ci::strings::StringSet;
use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::{Backing, Caps, Ledger};

/// A dry ledger on one GPU: nothing is allocated or read.
fn ledger() -> Ledger {
    let caps = Caps::read(&[0], &[None], None, Backing::Dry).unwrap();
    Ledger::new(caps, Backing::Dry, vec![0], false)
}

/// Two sets over different orbital counts, sets over no orbitals, and
/// 48,620² determinants, past an `int32_t`, are each `InvalidConfig`.
#[test]
fn new_refuses_what_the_kernels_cannot_index() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let set = |n, e| StringSet::new(n, e).unwrap();
    for (alpha, beta) in [
        (set(4, 2), set(5, 2)),
        (set(0, 0), set(0, 0)),
        (set(18, 9), set(18, 9)),
    ] {
        let Err(err) = Sigma::new(&budget, 0, &alpha, &beta) else {
            panic!(
                "{} and {} orbitals accepted",
                alpha.n_orbitals(),
                beta.n_orbitals()
            );
        };
        assert_eq!(err.kind, ErrorKind::InvalidConfig, "{err}");
    }
}

/// CAS(6,6) over (3, 3): 400 determinants, 210 in the triangle, 21 pairs;
/// G for one vector's rows and D for every row, a chunk being wider than
/// either; the staging the contraction and the diagonal's terms.
#[test]
fn the_sizes_are_the_layouts() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let set = StringSet::new(6, 3).unwrap();
    let sigma = Sigma::new(&budget, 0, &set, &set).unwrap();
    assert_eq!(sigma.dim(Layout::Full), 400);
    assert_eq!(sigma.dim(Layout::Symmetric), 210);
    assert_eq!(sigma.scratch_len(Layout::Full), 400 * 22 + 400 * 21);
    assert_eq!(sigma.scratch_len(Layout::Symmetric), 210 * 22 + 210 * 21);
    assert_eq!(sigma.staging_len(), 21 * 22 + 6 + 2 * 36);
}

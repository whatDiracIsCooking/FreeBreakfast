//! `fb_ci::sigma::SigmaSpans` with no device: what `new` refuses, and the
//! sizes it lays out in its caller's `mem_budget`.

#![allow(
    clippy::disallowed_macros,
    reason = "a test builds its ledger on the plain heap: the harness allocates, not a step's body"
)]

use fb_ci::sigma::{Layout, SigmaSpans};
use fb_ci::strings::StringSet;
use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Layout as Scratch;

/// Two sets over different orbital counts, sets over no orbitals, and
/// 48,620² determinants, past an `int32_t`, are each `InvalidConfig`.
#[test]
fn new_refuses_what_the_kernels_cannot_index() {
    let set = |n, e| StringSet::new(n, e).unwrap();
    for (alpha, beta) in [
        (set(4, 2), set(5, 2)),
        (set(0, 0), set(0, 0)),
        (set(18, 9), set(18, 9)),
    ] {
        let Err(err) = SigmaSpans::new(&mut Scratch::new(), &alpha, &beta) else {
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
/// either; the staging the contraction and the diagonal's terms, and the
/// table it lays out as many doubles.
#[test]
fn the_sizes_are_the_layouts() {
    let set = StringSet::new(6, 3).unwrap();
    let mut device = Scratch::new();
    let sigma = SigmaSpans::new(&mut device, &set, &set).unwrap();
    assert_eq!(device.bytes(), sigma.staging_len() * size_of::<f64>());
    assert_eq!(sigma.dim(Layout::Full), 400);
    assert_eq!(sigma.dim(Layout::Symmetric), 210);
    assert_eq!(sigma.scratch_len(Layout::Full), 400 * 22 + 400 * 21);
    assert_eq!(sigma.scratch_len(Layout::Symmetric), 210 * 22 + 210 * 21);
    assert_eq!(sigma.staging_len(), 21 * 22 + 6 + 2 * 36);
}

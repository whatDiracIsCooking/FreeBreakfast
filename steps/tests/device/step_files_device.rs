//! A step's files on a card (tier 4): the overlap's round trip through
//! `common::round_trip` in water's one-electron chain, cc-pVDZ, and the
//! orthogonalizer downstream of the loaded S (`docs/step_files.md`, "The
//! round-trip tests").
//!
//! The bars are fixed by analysis, one run. S on gpu0 and its host copy
//! are bitwise: the loaded S is the bytes the first run wrote, its packed
//! triangle the build's own (S is exactly symmetric), uploaded and
//! unpacked by the same path. X, which the orthogonalizer recomputes on the
//! card from the loaded S, is held at its own test's bar, 1e-10 of its
//! largest element (`steps_device.rs`, whose analysis sets it), not
//! bitwise: a GPU step recomputes it.

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_steps::{OrthogonalizerStep, OverlapStep};

use common::{max_abs, max_abs_difference};

/// X's bar, relative to its largest element: `steps_device.rs`'s.
const X_BAR: f64 = 1e-10;

/// Whether `a` and `b` hold the same bits.
fn bitwise(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Water's chain to the orthogonalizer with the overlap written, then
/// loaded: S on gpu0 and its host copy bitwise, X at its bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_loaded_overlap_gives_the_same_x() {
    // With no method table the tables are the request: X beside S.
    let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                [orthogonalizer]\nwrite = false\n[overlap]\n";
    let (ran, loaded) = common::round_trip::<OverlapStep>(
        text,
        Backing::Real,
        "step_files_device_overlap",
        &["overlap.npy"],
    );
    let s = |run: &fb_steps::Run| common::download(0, run.plan.output(OverlapStep).s());
    assert!(bitwise(&s(&loaded), &s(&ran)), "S on gpu0");
    let host = |run: &fb_steps::Run| run.plan.output(OverlapStep).s_host().unwrap().to_vec();
    assert!(bitwise(&host(&loaded), &host(&ran)), "S's host copy");

    let x = |run: &fb_steps::Run| common::download(0, run.plan.output(OrthogonalizerStep).x());
    let (want, got) = (x(&ran), x(&loaded));
    let error = max_abs_difference(&got, &want) / max_abs(&want);
    println!("max |X_loaded - X| / max |X| = {error:.2e} (bar {X_BAR:e})");
    assert!(!error.is_nan() && error <= X_BAR, "{error:e} > {X_BAR:e}");
}

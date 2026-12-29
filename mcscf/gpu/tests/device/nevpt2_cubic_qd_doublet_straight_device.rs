//! `common::nevpt2_cubic::qd::straight` at the doublets (tier 4;
//! `docs/nevpt2_cubic.md`, "The correlation energy's third derivative", "A
//! QD state", "Open shells", "The bars"): N‴ along straight input lines at
//! the SA-3 of doublets' QD point, SC alone, its set `qd_doublet_straight`,
//! by `qd_equal_straight`'s array, steps, check (a), ladder and guard
//! (`nevpt2_cubic_qd_unequal_straight_device.rs`'s module doc), over
//! `qd_doublet_point.json`.
//!
//! - **Every line keeps the point's Cs**: a, b and c are the straight
//!   set's seeds' in-plane parts (`qd::b::in_plane`, not normalized, as the
//!   other `qd_doublet_*` sets take them), and each line its parts across
//!   the irreps zeroed (`qd::straight::across`: ḣ across the orbital
//!   irreps, each root's ċ over the other irrep's determinants, the θ of
//!   the pair across them among it). What is zeroed is the tangents' own
//!   solve: under [`SYMMETRIC`] of each line's largest part, asserted.
//! - **The steps**: `qd_unequal_straight`'s rule, SC's reach 4h under w /
//!   2, every 4h under [`REACH`], past which the SA-3 nears another
//!   minimum.
//! - **SC alone**: the point's PC state is built beside SC's, but neither
//!   its array nor its guard is written.
//! - **The guard** (`qd_doublet_straight.json`): the inputs' SHA-256s,
//!   `qd_doublet_point.json` among them, and the point's E^corr\[W^P\]
//!   under SC within 1e-9 Eh; its fast case fails it on a changed
//!   `qd_doublet_point.json` digest or energy.
//!
//! Slow: `the_qd_doublet_straight_guard_fails_on_a_changed_point` is its
//! fast representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::json;

use crate::common;
use crate::nevpt2_cubic_qd_unequal_straight_device::{BARS, check_a, step};
use crate::nevpt2_cubic_straight_device::{
    COLUMNS, name, rows, settled, the_guard_fails_on_a_changed_point_of,
};
use common::fd;
use common::nevpt2_cubic::qd::b::in_plane;
use common::nevpt2_cubic::qd::point::{Point, Qd};
use common::nevpt2_cubic::qd::straight;
use common::nevpt2_cubic::straight as one_root;
use common::nevpt2_cubic::straight::{SEEDS, TRIPLES};
use common::nevpt2_cubic::{self, Manifest};
use common::nevpt2_water::Contraction;

/// The set's files' prefix: the set is `qd_doublet_straight`, its point's
/// `qd_doublet_point`.
const PREFIX: &str = "qd_doublet_";
/// The reach past which the SA-3 nears another minimum, bohr.
const REACH: f64 = 6.25e-3;
/// A line's parts across the irreps, of its largest: the tangents' own
/// 1e-10 solve (`nevpt2_cubic_straight_device`'s rule).
const SYMMETRIC: f64 = 1e-10;

fn set() -> String {
    format!("{PREFIX}straight")
}

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::doublet();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

/// The directions a, b and c: each seed's in-plane part, each line's
/// parts across the irreps within [`SYMMETRIC`].
fn directions(p: &Point) -> [Vec<f64>; 3] {
    SEEDS.map(|seed| {
        let d = in_plane(p, &fd::direction(seed, p.coordinates()));
        let across = straight::across(p, &d);
        println!("seed {seed}: the line's parts across the irreps {across:.1e} of its largest");
        assert!(
            across <= SYMMETRIC,
            "seed {seed}: the line's parts across the irreps are {across:e} of its largest"
        );
        d
    })
}

/// SC's state at the point.
fn sc(p: &Point) -> &Qd {
    (p.qd.iter())
        .find(|qd| qd.contraction == Contraction::Sc)
        .expect("SC's state")
}

/// E^corr\[W^P\] at the point under SC.
fn guard(p: &Point) -> BTreeMap<String, Vec<f64>> {
    BTreeMap::from([("e_corr_sc".to_owned(), vec![sc(p).terms[2]])])
}

/// Every check at the point (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn qd_doublet_straight_thirds_are_the_difference_of_the_raw_hessian() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let p = point();
    let manifest = Manifest::read(&set());
    let moved = manifest.hold(&guard(&p), &BARS);
    println!("the guard moved {moved:.2e}");
    let steps = &manifest.doc["record"]["h"];
    let dirs = directions(&p);
    let qd = sc(&p);
    let tag = name(qd.contraction);
    let thirds = rows(PREFIX, qd.contraction);
    let scale = thirds.iter().fold(0.0_f64, |l, t| l.max(t.value.abs()));
    for (k, (triple, t)) in TRIPLES.iter().zip(&thirds).enumerate() {
        let [a, b, c] = triple.map(|k| &dirs[k][..]);
        let h = steps[tag][k].as_f64().expect("a step a triple");
        assert!(4.0 * h <= REACH, "{triple:?}: 4h {} past {REACH}", 4.0 * h);
        let start = std::time::Instant::now();
        let (product, own) = straight::pairing_difference(&p, qd, (a, b, c), h)
            .expect("SC's dropped counts are the point's");
        let (off, bar) = check_a(t, (product, own), scale);
        println!(
            "{tag} {triple:?} at h {h:e}: N‴ {:.10e} ± {:.1e} (ratio {:.3}, visibility {:.1}), \
             the raw Hessian's difference {product:.10e} ± {own:.1e}, off {:.1e} against \
             {bar:.1e} ({:.1} s)",
            t.value,
            t.error,
            t.ratio,
            t.value.abs() / t.error,
            off,
            start.elapsed().as_secs_f64()
        );
        assert!(
            settled(t, h),
            "{tag} {triple:?}: the ladder's ratio is {}",
            t.ratio
        );
        assert!(
            off <= bar,
            "{tag} {triple:?}: the raw Hessian's difference {product:e} misses N‴ {:e} by \
             {off:e}, past {bar:e}",
            t.value
        );
    }
}

/// The guard holds the committed manifest and fails it on a changed
/// `qd_doublet_point.json` or energy.
#[test]
fn the_qd_doublet_straight_guard_fails_on_a_changed_point() {
    the_guard_fails_on_a_changed_point_of(PREFIX);
}

/// The generator: SC's triples into `qd_doublet_straight_sc.npy` and the
/// manifest into `qd_doublet_straight.json`, refused off the ratio, the
/// reach or check (a).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let p = point();
    let dirs = directions(&p);
    let mut files = vec![nevpt2_cubic::path(&format!("{PREFIX}point.json"))];
    let qd = sc(&p);
    let tag = name(qd.contraction);
    let (mut all, mut hs, mut ws, mut checks) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for triple in TRIPLES {
        let [a, b, c] = triple.map(|k| &dirs[k][..]);
        let start = std::time::Instant::now();
        let (h, w, t, d) = step(&p, qd, (a, b, c));
        println!(
            "{tag} {triple:?} at h {h:e} (w {w:.3e}): {t:?}, visibility {:.1}; the raw \
             Hessian's difference {:.10e} ± {:.1e} ({:.1} s)",
            t.value.abs() / t.error,
            d.0,
            d.1,
            start.elapsed().as_secs_f64()
        );
        assert!(
            settled(&t, h),
            "{tag} {triple:?}: the ladder's ratio is {}",
            t.ratio
        );
        assert!(4.0 * h <= REACH, "{triple:?}: 4h {} past {REACH}", 4.0 * h);
        checks.push((t, d));
        all.extend([
            t.value,
            t.error,
            t.ratio,
            t.ladder[0],
            t.ladder[1],
            t.ladder[2],
        ]);
        hs.push(h);
        ws.push(w);
    }
    let scale = checks
        .iter()
        .fold(0.0_f64, |l, (t, _)| l.max(t.value.abs()));
    for ((t, d), triple) in checks.iter().zip(TRIPLES) {
        let (off, bar) = check_a(t, *d, scale);
        println!("{tag} {triple:?}: check (a) off {off:.2e} against {bar:.2e}");
        assert!(
            off <= bar,
            "{tag} {triple:?}: check (a) off {off:e}, past {bar:e}"
        );
    }
    let at = nevpt2_cubic::path(&format!("{PREFIX}straight_{tag}.npy"));
    fb_io::npy::write_npy_c(&at, &[TRIPLES.len(), COLUMNS.len()], &all).unwrap();
    println!("wrote {}", at.display());
    files.push(at);
    let record = json!({
        "case": p.case.name,
        "weights": p.weights,
        "h": { tag: hs },
        "sc_widths": {
            "of": "the least √(2 N / N″) over every root's own SC norms along the triple's \
                   lines and straight::spanned's",
            "w": ws,
        },
        "reach": REACH,
        "symmetric": SYMMETRIC,
        "rungs": one_root::RUNGS,
        "sigma_e": one_root::SIGMA_E,
        "epsilon_g": straight::EPSILON_G,
        "seeds": SEEDS,
        "directions": "each seed's in-plane part, not normalized",
        "triples": TRIPLES,
        "columns": COLUMNS,
        "files": [format!("{PREFIX}straight_sc.npy")],
    });
    Manifest::write(&set(), &files, &guard(&p), record);
}

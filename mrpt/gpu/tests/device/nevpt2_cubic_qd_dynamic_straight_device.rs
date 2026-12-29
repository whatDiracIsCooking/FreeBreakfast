//! `common::nevpt2_cubic::qd::straight` (tier 4; `docs/nevpt2_cubic.md`,
//! "The correlation energy's third derivative", "A QD state", "The
//! bars"): N‴ along straight input lines at the dynamic-weight QD point,
//! SC and PC, its set `qd_dynamic_straight`, by `qd_unequal_straight`'s
//! array, steps, check (a), ladder and guard
//! (`nevpt2_cubic_qd_unequal_straight_device.rs`'s module doc), over
//! `qd_dynamic_point.json`.
//!
//! - **The lines carry ω**: the weights are inputs at the dynamic point,
//!   so each line's third input is the roots' ċ, then the weight slot ẇ
//!   = W′ D_A E of `Point::along` (`qd::straight`'s module doc), F read at
//!   every weight ω along it, and the pairing's ω row F's p_r.
//! - **The guard** (`qd_dynamic_straight.json`): the inputs' SHA-256s,
//!   `qd_dynamic_point.json` among them, and the point's E^corr\[W^P\] under
//!   SC and PC within 1e-9 Eh; its fast case fails it on a changed
//!   `qd_dynamic_point.json` digest or energy.
//!
//! Slow: `the_qd_dynamic_straight_guard_fails_on_a_changed_point` is its
//! fast representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::json;

use crate::common;
use crate::nevpt2_cubic_qd_unequal_straight_device::{BARS, check_a, guard, step};
use crate::nevpt2_cubic_straight_device::{
    COLUMNS, name, rows, settled, the_guard_fails_on_a_changed_point_of,
};
use common::nevpt2_cubic::qd::straight::directions;

use common::fd;
use common::nevpt2_cubic::qd::point::Point;
use common::nevpt2_cubic::qd::straight;
use common::nevpt2_cubic::straight as one_root;
use common::nevpt2_cubic::straight::{SEEDS, TRIPLES};
use common::nevpt2_cubic::{self, Manifest};

/// The set's files' prefix: the set is `qd_dynamic_straight`, its point's
/// `qd_dynamic_point`.
const PREFIX: &str = "qd_dynamic_";

fn set() -> String {
    format!("{PREFIX}straight")
}

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::dynamic();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

/// Every check at the point (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn qd_dynamic_straight_thirds_are_the_difference_of_the_raw_hessian() {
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
    for qd in &p.qd {
        let tag = name(qd.contraction);
        let thirds = rows(PREFIX, qd.contraction);
        let scale = thirds.iter().fold(0.0_f64, |l, t| l.max(t.value.abs()));
        for (k, (triple, t)) in TRIPLES.iter().zip(&thirds).enumerate() {
            let [a, b, c] = triple.map(|k| &dirs[k][..]);
            let h = steps[tag][k].as_f64().expect("a step a triple");
            let start = std::time::Instant::now();
            let (product, own) =
                straight::pairing_difference(&p, qd, (a, b, c), h).unwrap_or_else(|| {
                    panic!("{tag} {triple:?}: PC's dropped counts moved at h {h:e}")
                });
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
}

/// The guard holds the committed manifest and fails it on a changed
/// `qd_dynamic_point.json` or energy.
#[test]
fn the_qd_dynamic_straight_guard_fails_on_a_changed_point() {
    the_guard_fails_on_a_changed_point_of(PREFIX);
}

/// The generator: each contraction's triples into
/// `qd_dynamic_straight_<sc|pc>.npy` and the manifest into
/// `qd_dynamic_straight.json`, refused off the ratio or check (a).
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
    let (mut steps, mut widths) = (BTreeMap::new(), BTreeMap::new());
    for qd in &p.qd {
        let tag = name(qd.contraction);
        let (mut all, mut hs, mut ws, mut checks) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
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
            ws.push(if w.is_finite() { json!(w) } else { json!(null) });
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
        steps.insert(tag, hs);
        widths.insert(tag, ws);
    }
    let record = json!({
        "case": p.case.name,
        "weights": p.weights,
        "h": steps,
        "sc_widths": {
            "of": "the least √(2 N / N″) over every root's own SC norms along the triple's \
                   lines and straight::spanned's",
            "w": widths["sc"],
        },
        "rungs": one_root::RUNGS,
        "sigma_e": one_root::SIGMA_E,
        "epsilon_g": straight::EPSILON_G,
        "seeds": SEEDS,
        "triples": TRIPLES,
        "columns": COLUMNS,
        "files": [format!("{PREFIX}straight_sc.npy"), format!("{PREFIX}straight_pc.npy")],
    });
    Manifest::write(&set(), &files, &guard(&p), record);
}

//! `common::nevpt2_cubic::qd::straight` (tier 4; `docs/nevpt2_cubic.md`,
//! "The correlation energy's third derivative", "A QD state", "The
//! bars"): N‴ along straight input lines at the unequal-weight QD point,
//! SC and PC, its set `qd_unequal_straight`.
//!
//! - **The array** (`qd_unequal_straight_<sc|pc>.npy`, the generator
//!   below): along the seeded unit directions a, b, c of the water's set
//!   (`nevpt2_cubic_straight_device`'s `SEEDS` and `TRIPLES`, full
//!   directions: the skew H₂CO is C₁) the triples (a, a, a), (a, a, b)
//!   and (a, b, c) of F = E^corr\[W^P\] + Φ^SA over raw straight lines,
//!   each row R, its error bar, the ratio and D(h), D(2h), D(4h)
//!   (`straight::Third`).
//! - **The steps**: the largest 2⁻ⁿ, 13 ≤ n ≤ 17, at which PC's dropped
//!   counts are the point's at every input of both stencils (raw lines move
//!   the roots' norms, and with them S's spectra, off the point's) and the
//!   ladder settles (below), under SC
//!   also its reach 4h under w / 2 (`qd_unequal_b`'s `sc_step`), w the
//!   least √(2 N / N″) over every root's own SC norms along the triple's
//!   lines and the lines its stencils lie on (`straight::spanned`,
//!   `straight::least_width`; `docs/nevpt2_cubic.md`, "The bars", SC's
//!   near-null perturbers). The record carries each triple's w and h; the
//!   generator holds check (a) on its own rows.
//! - **Check (a)**: each row's R against the first difference along t_c
//!   of the raw Hessian's ⟨t_a, H t_b⟩ (`straight::pairing_difference`, at
//!   the row's h), within twice the row's error bar plus the difference's
//!   own error bar plus 1e-7 of the set's largest |R|. The raw Hessian is
//!   the mixed five-point difference of ⟨t_a, ∇F⟩: the QD products are the
//!   Hessian in the root set's generators and take orthonormal roots only,
//!   which a raw line leaves.
//! - **The ladder**: each row's ratio within 4 ± a fifth, unless its
//!   spread is under D(h)'s rounding bound (`nevpt2_cubic_straight_device`'s
//!   `settled`); |R| over its error bar printed, the visibility.
//! - **The guard** (`qd_unequal_straight.json`, `nevpt2_cubic::Manifest`):
//!   the inputs' SHA-256s, `qd_unequal_point.json` among them, and the
//!   point's E^corr\[W^P\] under SC and PC within 1e-9 Eh. Its own case
//!   holds the committed manifest and fails it on a changed
//!   `qd_unequal_point.json` digest or energy.
//!
//! Slow: `the_qd_unequal_straight_guard_fails_on_a_changed_point` is its
//! fast representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::json;

use crate::common;
use crate::nevpt2_cubic_qd_unequal_b_device::sc_step;
use crate::nevpt2_cubic_straight_device::{
    COLUMNS, PRODUCT, name, rows, settled, the_guard_fails_on_a_changed_point_of,
};
use common::fd;
use common::nevpt2_cubic::qd::point::{Point, Qd};
use common::nevpt2_cubic::qd::straight;
use common::nevpt2_cubic::straight::{self as one_root, SEEDS, TRIPLES, Third};
use common::nevpt2_cubic::{self, Manifest};
use common::nevpt2_water::Contraction;

/// The set's files' prefix: the set is `qd_unequal_straight`, its point's
/// `qd_unequal_point`.
const PREFIX: &str = "qd_unequal_";
/// The steps are 2⁻ⁿ from n = 13, the water's PC step, down to n = 17.
const FROM: (i32, i32) = (13, 17);
/// The guard's bars by name.
pub(crate) const BARS: [(&str, f64); 2] = [("e_corr_pc", 1e-9), ("e_corr_sc", 1e-9)];

fn set() -> String {
    format!("{PREFIX}straight")
}

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::unequal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

/// The directions a, b and c: each seed's unit direction.
pub(crate) fn directions(p: &Point) -> [Vec<f64>; 3] {
    SEEDS.map(|seed| fd::direction(seed, p.coordinates()))
}

/// E^corr\[W^P\] at the point under each contraction.
pub(crate) fn guard(p: &Point) -> BTreeMap<String, Vec<f64>> {
    (p.qd.iter())
        .map(|qd| {
            (
                format!("e_corr_{}", name(qd.contraction)),
                vec![qd.terms[2]],
            )
        })
        .collect()
}

/// A triple's step under `qd`'s contraction (the module's "The steps"),
/// SC's least width along its lines (infinite under PC), its third and
/// check (a)'s difference there.
pub(crate) fn step(
    p: &Point,
    qd: &Qd,
    dirs: (&[f64], &[f64], &[f64]),
) -> (f64, f64, Third, (f64, f64)) {
    let (first, w) = match qd.contraction {
        Contraction::Pc => (2.0_f64.powi(-FROM.0), f64::INFINITY),
        Contraction::Sc => {
            let lines = straight::lines(p, dirs);
            let widths = straight::least_width(p, qd, &straight::spanned(&lines));
            let w = widths.iter().fold(f64::INFINITY, |l, w| l.min(w.0));
            (sc_step(w), w)
        }
    };
    let mut h = first;
    while h >= 2.0_f64.powi(-FROM.1) {
        let third = straight::straight_third(p, qd, dirs, h);
        let pairing = straight::pairing_difference(p, qd, dirs, h);
        match (third, pairing) {
            (Some(t), Some(d)) if settled(&t, h) => return (h, w, t, d),
            (Some(t), Some(_)) => println!(
                "{}: the ladder's ratio is {} at h {h:e}",
                name(qd.contraction),
                t.ratio
            ),
            _ => println!(
                "{}: PC's dropped counts move within the stencils at h {h:e}",
                name(qd.contraction)
            ),
        }
        h /= 2.0;
    }
    panic!(
        "{}: no step down to 2^-{} holds PC's dropped counts and settles the ladder",
        name(qd.contraction),
        FROM.1
    );
}

/// Check (a) on one row (the module's doc): its miss and its bar.
pub(crate) fn check_a(t: &Third, (product, own): (f64, f64), scale: f64) -> (f64, f64) {
    (
        (product - t.value).abs(),
        2.0 * t.error + own + PRODUCT * scale,
    )
}

/// Every check at the point (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn qd_unequal_straight_thirds_are_the_difference_of_the_raw_hessian() {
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
/// `qd_unequal_point.json` or energy.
#[test]
fn the_qd_unequal_straight_guard_fails_on_a_changed_point() {
    the_guard_fails_on_a_changed_point_of(PREFIX);
}

/// The generator: each contraction's triples into
/// `qd_unequal_straight_<sc|pc>.npy` and the manifest into
/// `qd_unequal_straight.json`, refused off the ratio or check (a).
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

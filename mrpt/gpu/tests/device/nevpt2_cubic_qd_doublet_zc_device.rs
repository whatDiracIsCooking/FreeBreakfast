//! `common::nevpt2_cubic::qd::zc` at the doublet (tier 4;
//! `docs/nevpt2_cubic.md`, "The 2n+1 form", eq. zcx, "A QD state", "Open
//! shells", "The bars"): the NEVPT2 cubic harness's z^c,A at the SA-3 of
//! doublets' QD point, SC alone, by the equal point's checks
//! (`nevpt2_cubic_qd_equal_zc_device`'s module doc) at f^SA, its set
//! `qd_doublet_zc` over `qd_doublet_point.json`:
//!
//! - **The array is the difference of the closed form** (check (a)), into
//!   `qd_doublet_zcx_sc.npy` and `qd_doublet_zc_ladder_sc.npy`, the water's
//!   layouts. **Each coordinate's line is its in-plane part**
//!   (`qd::b::in_plane` of e_A): the point is Cs, and SC's E_corr is not
//!   differentiable along an a′–a″ κ, which an out-of-plane move turns on;
//!   the array is z^c,A's in-plane share. **The step** ([`H`]) is set by
//!   z^c's rate along the path and the ratio's resolution, its reach
//!   4h under w / 2 along every line, w the least √(2 N / N″) over every
//!   root's own SC norms there, which the generator measures, holds and
//!   records, and 4h under the 6.25e-3 bohr past which the SA-3 nears
//!   another minimum.
//! - **The ladder's ratio and eq. zcx's premise** (the fast case, on the
//!   committed ladder: f^SA's off-diagonal inactive blocks' first
//!   difference zero within its bar), and the guard against a changed
//!   `qd_doublet_point.json`.
//! - **The closed form at the point** against the QD Lagrangian's z^c
//!   within 1e-10 of its largest element, and f^SA's off-diagonal inactive
//!   pairs there within [`CANONICAL`]; the guard (the slow case).
//!
//! Slow: `the_qd_doublet_committed_ladder_holds_and_the_guard_fails_on_a_changed_point`
//! is its fast representative.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::json;

use crate::common;
use crate::nevpt2_cubic_qd_unequal_b_device::{DELTA, unit};
use crate::nevpt2_cubic_zc_device::{WEIGHTS, guarded, ladder_of, premise, read};

use common::fd;
use common::nevpt2_cubic::qd::b::{self as qd_b, in_plane};
use common::nevpt2_cubic::qd::point::{Point, Qd};
use common::nevpt2_cubic::qd::zc as qd_zc;
use common::nevpt2_cubic::zc::{At, Ladder, STEPS};
use common::nevpt2_cubic::{self, Manifest};
use common::nevpt2_water::Contraction;
use fb_core::primitives::max_abs;

/// The set's files' prefix: the set is `qd_doublet_zc`, its point's
/// `qd_doublet_point`.
const PREFIX: &str = "qd_doublet_";
/// The ladder's least step, bohr: 2⁻¹⁰. At the doublet's one-root set's
/// 2⁻¹² one core pair's spreads |D(h) − D(2h)| and |D(2h) − D(4h)|, 1.4e-12
/// and 4.3e-12, stood within sixty times its rounding bound, 7.4e-14, and
/// read a ratio of 3.1; z^c's rate along the lines is slow enough that 4h
/// = 3.9e-3 bohr keeps the ratio's correction small, and it is under w / 2
/// (w at least 1.9e-2) and the 6.25e-3 reach.
const H: f64 = 1.0 / 1024.0;
/// The reach past which the SA-3 nears another minimum, bohr.
const REACH: f64 = 6.25e-3;
/// The closed form at the point against the Lagrangian's, of its largest.
const SAME: f64 = 1e-10;
/// f^SA's off-diagonal inactive pairs at the canonical point, hartree.
const CANONICAL: f64 = 1e-10;
/// The guard's bars by name.
const BARS: [(&str, f64); 1] = [("zc_sc", 1e-7)];

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::doublet();
    println!(
        "the doublets' QD point: {:.1} s",
        start.elapsed().as_secs_f64()
    );
    p
}

/// SC's state, the set's one.
fn sc(p: &Point) -> &Qd {
    let qd = &p.qd[0];
    assert_eq!(qd.contraction, Contraction::Sc, "SC is the point's first");
    qd
}

/// Coordinate `x`'s line: e_x's in-plane part.
fn line(p: &Point, x: usize) -> Vec<f64> {
    in_plane(p, &unit(p.coordinates(), x))
}

/// The least SC width along each coordinate's line, and its perturber.
pub(crate) fn widths(p: &Point) -> Vec<(f64, usize)> {
    let norms_at = |s: f64, e: &[f64]| {
        let (r, at) = qd_b::displaced(p, (s, e));
        qd_b::own_norms(p, &r, &[at])
            .pop()
            .expect("one input's norms")
    };
    let centre = norms_at(0.0, &line(p, 0));
    (0..p.coordinates())
        .map(|x| {
            let e = line(p, x);
            let norms = [norms_at(-DELTA, &e), centre.clone(), norms_at(DELTA, &e)];
            qd_b::least_width(&norms, DELTA)
        })
        .collect()
}

/// The closed form at the point's own inputs.
fn at_the_point(p: &Point) -> At {
    qd_zc::evaluate(p, sc(p), &[(&p.h_mo, &p.b_mo, &p.roots)])
        .pop()
        .expect("one")
}

/// The committed ladder's ratio and the premise, R and its bar against the
/// committed arrays, and the guard against a changed
/// `qd_doublet_point.json`.
#[test]
fn the_qd_doublet_committed_ladder_holds_and_the_guard_fails_on_a_changed_point() {
    let set = format!("{PREFIX}zc");
    let manifest = Manifest::read(&set);
    manifest.stale().unwrap();
    let (shape, v) = read(&set, &format!("{PREFIX}zc_ladder_sc.npy"));
    let ladder = ladder_of(&shape, &v, H);
    let (zshape, zcx) = read(&set, &format!("{PREFIX}zcx_sc.npy"));
    let (n3, m2) = (shape[1], zshape[2]);
    assert_eq!(zshape[..2], [2, n3], "zcx's layout");
    let (r, bar) = ladder.richardson();
    for x in 0..n3 {
        for c in 0..m2 {
            let (got, want) = (r[x * ladder.len + c], zcx[x * m2 + c]);
            let (got_bar, want_bar) = (bar[x * ladder.len + c], zcx[(n3 + x) * m2 + c]);
            assert!(
                got == want && got_bar == want_bar,
                "coordinate {x} component {c}: R {got} and bar {got_bar} from the ladder, {want} \
                 and {want_bar} committed"
            );
        }
    }
    let ratios = ladder.ratios(0..m2).unwrap_or_else(|e| panic!("sc: {e}"));
    let worst = premise(&ladder, m2).unwrap_or_else(|e| panic!("sc: {e}"));
    println!(
        "sc: {} components resolved, the ratio farthest from 4 {:.3}, visibility {:.1e}; f's \
         pairs at most {worst:.2} of twice their bar",
        ratios.resolved, ratios.worst, ratios.visibility
    );

    let mut doc = manifest.doc.clone();
    let point_json = (doc["inputs"].as_object().unwrap().keys())
        .find(|k| k.ends_with(&format!("nevpt2_cubic_point/{PREFIX}point.json")))
        .expect("point.json is an input")
        .clone();
    doc["inputs"][&point_json] = json!("0".repeat(64));
    let e = Manifest {
        set: set.clone(),
        doc,
    }
    .stale()
    .unwrap_err();
    assert!(
        e.contains(&nevpt2_cubic::command(&set)) && e.contains(&point_json),
        "the digest's message names point.json and the command: {e}"
    );
}

/// The closed form at the point against the Lagrangian's z^c, f^SA's
/// inactive blocks diagonal there, and the guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_doublet_closed_form_at_the_point_is_the_lagrangians() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let p = point();
    let at = at_the_point(&p);
    let want = &sc(&p).zc;
    let off = (at.zc.iter().zip(want)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
    let f_off = max_abs(&at.f_off);
    println!(
        "sc: the closed form against the Lagrangian's z^c: {:.2e} of max |z^c| {:.3e}; the \
         smallest inactive gap {:.3e}; f^SA's off-diagonal inactive pairs at most {f_off:.2e}",
        off / max_abs(want),
        max_abs(want),
        at.report.min_gap
    );
    assert!(
        off <= SAME * max_abs(want),
        "sc: the closed form misses the Lagrangian's z^c by {off:e}"
    );
    assert!(
        f_off <= CANONICAL,
        "sc: f^SA's inactive blocks are off diagonal by {f_off:e} at the canonical point"
    );
    let start = std::time::Instant::now();
    let one = qd_zc::zc_at(
        &p,
        sc(&p),
        H,
        &in_plane(&p, &fd::direction(WEIGHTS, p.coordinates())),
    );
    println!(
        "one evaluation along a direction: {:.2} s, max |z^c| {:.3e}",
        start.elapsed().as_secs_f64(),
        one.report.max_z
    );
    let guard = BTreeMap::from([("zc_sc".to_owned(), guarded(&at))]);
    let moved = Manifest::read(&format!("{PREFIX}zc")).hold(&guard, &BARS);
    println!("the guard moved {moved:.2e}");
}

/// The generator: each coordinate's least width held against the step,
/// then the ladder along every coordinate's in-plane line into
/// `qd_doublet_zc_ladder_sc.npy`, R and its bar into
/// `qd_doublet_zcx_sc.npy`, each checked first, and the manifest into
/// `qd_doublet_zc.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "the generator's refusals, then its ladder's files and the manifest that records them"
)]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let p = point();
    let n3 = p.coordinates();
    let m2 = p.h_mo.len();
    let start = std::time::Instant::now();
    let widths = widths(&p);
    println!(
        "SC's widths along the coordinates: {:.1} s",
        start.elapsed().as_secs_f64()
    );
    const { assert!(4.0 * H <= REACH, "4h reaches past the other minimum") };
    for (x, (w, k)) in widths.iter().enumerate() {
        println!("coordinate {x}: w {w:.3e} at perturber {k}");
        assert!(
            8.0 * H < *w,
            "coordinate {x}: the ladder's reach 4h = {:e} is past w / 2 = {:e} (perturber {k})",
            4.0 * H,
            0.5 * w
        );
    }

    let qd = sc(&p);
    let base = at_the_point(&p);
    let len = m2 + base.f_off.len();
    let mut rounding = base.rounding.clone();
    rounding.resize(len, base.f_rounding);
    let mut d = [Vec::new(), Vec::new(), Vec::new()];
    for x in 0..n3 {
        let start = std::time::Instant::now();
        let e = line(&p, x);
        for (j, step) in STEPS.into_iter().enumerate() {
            let s = step * H;
            let [plus, minus] = [s, -s].map(|s| qd_zc::zc_at(&p, qd, s, &e));
            let stack = |a: &At| [&a.zc[..], &a.f_off].concat();
            let (plus, minus) = (stack(&plus), stack(&minus));
            d[j].extend(plus.iter().zip(&minus).map(|(a, b)| (a - b) / (2.0 * s)));
        }
        println!("sc coordinate {x}: {:.1} s", start.elapsed().as_secs_f64());
    }
    let ladder = Ladder {
        h: H,
        len,
        d,
        rounding,
    };
    let ratios = ladder.ratios(0..m2).unwrap_or_else(|e| panic!("sc: {e}"));
    let worst = premise(&ladder, m2).unwrap_or_else(|e| panic!("sc: {e}"));
    let (r, bar) = ladder.richardson();
    let mut zcx = Vec::new();
    for of in [&r, &bar] {
        for x in 0..n3 {
            zcx.extend_from_slice(&of[x * len..x * len + m2]);
        }
    }
    let max_response = max_abs(&zcx[..n3 * m2]);
    let max_bar = max_abs(&zcx[n3 * m2..]);
    println!(
        "sc: max |z^c,A| {max_response:.3e}, its largest bar {max_bar:.2e}; {} components \
         resolved, the ratio farthest from 4 {:.3}, visibility {:.1e}; f's pairs at most \
         {worst:.2} of twice their bar",
        ratios.resolved, ratios.worst, ratios.visibility
    );
    let zcx_path = nevpt2_cubic::path(&format!("{PREFIX}zcx_sc.npy"));
    fb_io::npy::write_npy_c(&zcx_path, &[2, n3, m2], &zcx).unwrap();
    let mut all = Vec::new();
    for layer in &ladder.d {
        all.extend_from_slice(layer);
    }
    for _ in 0..n3 {
        all.extend_from_slice(&ladder.rounding);
    }
    let ladder_path = nevpt2_cubic::path(&format!("{PREFIX}zc_ladder_sc.npy"));
    fb_io::npy::write_npy_c(&ladder_path, &[4, n3, len], &all).unwrap();
    println!("wrote {} and {}", zcx_path.display(), ladder_path.display());
    let files = vec![
        nevpt2_cubic::path(&format!("{PREFIX}point.json")),
        zcx_path,
        ladder_path,
    ];
    let guard = BTreeMap::from([("zc_sc".to_owned(), guarded(&base))]);
    let record = json!({
        "sc": {
            "h": H,
            "state": qd.state,
            "max_zc": base.report.max_z,
            "max_zc_response": max_response,
            "max_bar": max_bar,
            "min_gap": base.report.min_gap,
            "resolved": ratios.resolved,
            "worst_ratio": ratios.worst,
            "visibility": ratios.visibility,
            "premise": worst,
        },
        "ladder": {"steps": STEPS, "lines": "each coordinate's in-plane part", "f_pairs": "core then virtual, p > q, symmetrized"},
        "sc_widths": {
            "delta": DELTA,
            "of": "the least √(2 N / N″) over every root's own SC norms along the coordinate's \
                   in-plane line, its perturber's index in QdMoved::own_norms' order",
            "w": widths.iter().map(|w| w.0).collect::<Vec<f64>>(),
            "perturber": widths.iter().map(|w| w.1).collect::<Vec<usize>>(),
        },
        "weights": WEIGHTS,
    });
    Manifest::write(&format!("{PREFIX}zc"), &files, &guard, record);
}

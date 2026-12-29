//! `common::nevpt2_cubic::qd::zc` (tier 4; `docs/nevpt2_cubic.md`, "The
//! 2n+1 form", eq. zcx, "A QD state", "The bars"): the NEVPT2 cubic
//! harness's z^c,A at the QD point at dynamic weights (β = 3), SC and PC, by the
//! water's checks (`nevpt2_cubic_zc_device`'s module doc) at f^SA, its set
//! `qd_dynamic_zc` over `qd_dynamic_point.json`:
//!
//! - **The array is the difference of the closed form** (check (a)), into
//!   `qd_dynamic_zcx_<sc|pc>.npy` and `qd_dynamic_zc_ladder_<sc|pc>.npy`,
//!   the water's layouts, each coordinate's line along (A, x^A) by
//!   `qd::zc::zc_at`, the weights riding it, ω = w + s ẇ^A (eq. dw3), so
//!   eq. zcx is taken at ε = diag f^SA(ω) and its premise is f^SA(ω)'s
//!   inactive blocks staying diagonal along the line, κ_oo^A the dynamic
//!   CP's. **The steps** ([`TAGS`]) are set by z^c's rate along
//!   the path, as the water's, and under SC by its near-null perturbers
//!   (`docs/nevpt2_cubic.md`, "The bars"): the ladder's reach 4h is under
//!   w / 2 along every coordinate's line, w the least √(2 N / N″) over
//!   every root's own SC norms there (`qd_unequal_b`'s
//!   `coordinate_widths`), which the generator measures, holds and
//!   records.
//! - **The ladder's ratio and eq. zcx's premise** (the fast case, on the
//!   committed ladders), and the guard against a changed
//!   `qd_dynamic_point.json`.
//! - **The closed form at the point** against the QD Lagrangian's z^c
//!   within 1e-10 of its largest element, and f^SA's off-diagonal inactive
//!   pairs there, rebuilt on the host, within [`CANONICAL`]; the guard
//!   (the slow case). And the control: along the coordinate of the
//!   largest ẇ^A, f^SA's off-diagonal inactive pairs' first difference
//!   at PC's step with the weights held at w (the generator's, recorded)
//!   is more than [`CONTROL`] times the riding weights', so the premise
//!   sees the weights' slot of t_A and κ_oo^A's share of it.
//!
//! Slow: `the_qd_dynamic_committed_ladders_hold_and_the_guard_fails_on_a_changed_point`
//! is its fast representative.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::json;

use crate::common;
use crate::nevpt2_cubic_qd_unequal_b_device::{coordinate_widths, sc_step, unit};
use crate::nevpt2_cubic_zc_device::{WEIGHTS, guarded, premise, the_committed_ladders_hold};

use common::fd;
use common::nevpt2_cubic::point::PC_FLOOR;
use common::nevpt2_cubic::qd::point::Point;
use common::nevpt2_cubic::qd::zc as qd_zc;
use common::nevpt2_cubic::zc::{At, Ladder, STEPS};
use common::nevpt2_cubic::{self, Manifest};
use common::nevpt2_water::Contraction;
use fb_core::primitives::max_abs;

/// The set's files' prefix: the set is `qd_dynamic_zc`, its point's
/// `qd_dynamic_point`.
const PREFIX: &str = "qd_dynamic_";
/// The contractions, in `qd::point::CONTRACTIONS`' order, their files'
/// tags and their ladders' smallest steps, bohr (the module's doc).
const TAGS: [(Contraction, &str, f64); 2] = [
    (Contraction::Sc, "sc", 1.0 / 16_384.0),
    (Contraction::Pc, "pc", 1.0 / 8192.0),
];
/// The closed form at the point against the Lagrangian's, of its largest.
const SAME: f64 = 1e-10;
/// f^SA's off-diagonal inactive pairs at the canonical point, hartree.
const CANONICAL: f64 = 1e-10;
/// The control's difference with the weights held is at least this many
/// times the riding weights'.
const CONTROL: f64 = 100.0;
/// The guard's bars by name.
const BARS: [(&str, f64); 2] = [("zc_pc", 1e-7), ("zc_sc", 1e-7)];

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::dynamic();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

/// The closed form at the point's own inputs under `TAGS[k]`.
fn at_the_point(p: &Point, k: usize) -> At {
    qd_zc::evaluate(p, &p.qd[k], &[(&p.h_mo, &p.b_mo, &p.roots)])
        .pop()
        .expect("one")
}

/// The committed ladders' ratio and the premise, R and its bar against
/// the committed arrays, and the guard against a changed
/// `qd_dynamic_point.json`.
#[test]
fn the_qd_dynamic_committed_ladders_hold_and_the_guard_fails_on_a_changed_point() {
    the_committed_ladders_hold(PREFIX, TAGS);
}

/// The closed form at the point against the Lagrangian's z^c, f^SA's
/// inactive blocks diagonal there, and the guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_dynamic_closed_form_at_the_point_is_the_lagrangians() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let p = point();
    let mut guard = BTreeMap::new();
    for (k, (contraction, tag, _)) in TAGS.into_iter().enumerate() {
        assert_eq!(
            p.qd[k].contraction, contraction,
            "TAGS is in CONTRACTIONS' order"
        );
        let at = at_the_point(&p, k);
        let want = &p.qd[k].zc;
        let off = (at.zc.iter().zip(want)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
        let f_off = max_abs(&at.f_off);
        println!(
            "{tag}: the closed form against the Lagrangian's z^c: {:.2e} of max |z^c| {:.3e}; the \
             smallest inactive gap {:.3e}; f^SA's off-diagonal inactive pairs at most {f_off:.2e}",
            off / max_abs(want),
            max_abs(want),
            at.report.min_gap
        );
        assert!(
            off <= SAME * max_abs(want),
            "{tag}: the closed form misses the Lagrangian's z^c by {off:e}"
        );
        assert!(
            f_off <= CANONICAL,
            "{tag}: f^SA's inactive blocks are off diagonal by {f_off:e} at the canonical point"
        );
        guard.insert(format!("zc_{tag}"), guarded(&at));
    }
    let start = std::time::Instant::now();
    let one = qd_zc::zc_at(
        &p,
        &p.qd[0],
        TAGS[0].2,
        &fd::direction(WEIGHTS, p.coordinates()),
    );
    println!(
        "one evaluation along a direction: {:.2} s, max |z^c| {:.3e}",
        start.elapsed().as_secs_f64(),
        one.report.max_z
    );
    let moved = Manifest::read(&format!("{PREFIX}zc")).hold(&guard, &BARS);
    println!("the guard moved {moved:.2e}");

    let control = &Manifest::read(&format!("{PREFIX}zc")).doc["record"]["control"];
    let read = |k: &str| control[k].as_f64().expect("the committed control");
    let (riding, fixed) = (read("riding"), read("fixed"));
    println!(
        "coordinate {}: f^SA's off-diagonal inactive pairs' first difference {riding:.2e} with \
         the weights riding, {fixed:.2e} held at w",
        control["coordinate"]
    );
    assert!(
        fixed > CONTROL * riding,
        "with the weights held f^SA's pairs move by only {fixed:e}, under {CONTROL} times the \
         riding weights' {riding:e}"
    );
}

/// The generator: under SC each coordinate's least width held against the
/// step, then each contraction's ladder along every coordinate into
/// `qd_dynamic_zc_ladder_<tag>.npy`, R and its bar into
/// `qd_dynamic_zcx_<tag>.npy`, each checked first, and the manifest into
/// `qd_dynamic_zc.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "the widths, the ladder, its checks, then the files, in order"
)]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let p = point();
    let n3 = p.coordinates();
    let m2 = p.h_mo.len();
    let start = std::time::Instant::now();
    let widths = coordinate_widths(&p);
    println!(
        "SC's widths along the coordinates: {:.1} s",
        start.elapsed().as_secs_f64()
    );
    for (x, (w, k)) in widths.iter().enumerate() {
        assert!(
            TAGS[0].2 <= sc_step(*w),
            "coordinate {x}: SC's step {:e} reaches past w / 2 = {:e} (perturber {k})",
            TAGS[0].2,
            0.5 * w
        );
    }

    let mut files = vec![nevpt2_cubic::path(&format!("{PREFIX}point.json"))];
    let mut guard = BTreeMap::new();
    let mut record = serde_json::Map::new();
    for (k, (_, tag, h)) in TAGS.into_iter().enumerate() {
        let qd = &p.qd[k];
        let base = at_the_point(&p, k);
        let len = m2 + base.f_off.len();
        let mut rounding = base.rounding.clone();
        rounding.resize(len, base.f_rounding);
        let mut d = [Vec::new(), Vec::new(), Vec::new()];
        for x in 0..n3 {
            let start = std::time::Instant::now();
            let e = unit(n3, x);
            for (j, step) in STEPS.into_iter().enumerate() {
                let s = step * h;
                let [plus, minus] = [s, -s].map(|s| qd_zc::zc_at(&p, qd, s, &e));
                let stack = |a: &At| [&a.zc[..], &a.f_off].concat();
                let (plus, minus) = (stack(&plus), stack(&minus));
                d[j].extend(plus.iter().zip(&minus).map(|(a, b)| (a - b) / (2.0 * s)));
            }
            println!(
                "{tag} coordinate {x}: {:.1} s",
                start.elapsed().as_secs_f64()
            );
        }
        let ladder = Ladder {
            h,
            len,
            d,
            rounding,
        };
        let ratios = ladder
            .ratios(0..m2)
            .unwrap_or_else(|e| panic!("{tag}: {e}"));
        let worst = premise(&ladder, m2).unwrap_or_else(|e| panic!("{tag}: {e}"));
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
            "{tag}: max |z^c,A| {max_response:.3e}, its largest bar {max_bar:.2e}; {} components \
             resolved, the ratio farthest from 4 {:.3}, visibility {:.1e}; f's pairs at most \
             {worst:.2} of twice their bar",
            ratios.resolved, ratios.worst, ratios.visibility
        );
        let zcx_path = nevpt2_cubic::path(&format!("{PREFIX}zcx_{tag}.npy"));
        fb_io::npy::write_npy_c(&zcx_path, &[2, n3, m2], &zcx).unwrap();
        let mut all = Vec::new();
        for layer in &ladder.d {
            all.extend_from_slice(layer);
        }
        for _ in 0..n3 {
            all.extend_from_slice(&ladder.rounding);
        }
        let ladder_path = nevpt2_cubic::path(&format!("{PREFIX}zc_ladder_{tag}.npy"));
        fb_io::npy::write_npy_c(&ladder_path, &[4, n3, len], &all).unwrap();
        println!("wrote {} and {}", zcx_path.display(), ladder_path.display());
        files.extend([zcx_path, ladder_path]);
        guard.insert(format!("zc_{tag}"), guarded(&base));
        record.insert(
            tag.to_owned(),
            json!({
                "h": h,
                "state": qd.state,
                "max_zc": base.report.max_z,
                "max_zc_response": max_response,
                "max_bar": max_bar,
                "min_gap": base.report.min_gap,
                "resolved": ratios.resolved,
                "worst_ratio": ratios.worst,
                "visibility": ratios.visibility,
                "premise": worst,
            }),
        );
    }
    record.insert(
        "ladder".to_owned(),
        json!({"steps": STEPS, "f_pairs": "core then virtual, p > q, symmetrized"}),
    );
    record.insert(
        "sc_widths".to_owned(),
        json!({
            "of": "the least √(2 N / N″) over every root's own SC norms along the coordinate's \
                   line, its perturber's index in QdMoved::own_norms' order",
            "w": widths.iter().map(|w| w.0).collect::<Vec<f64>>(),
            "perturber": widths.iter().map(|w| w.1).collect::<Vec<usize>>(),
        }),
    );
    // The control: along the coordinate whose ẇ is largest, f^SA's
    // off-diagonal inactive pairs' first difference with the weights held
    // at w, which the premise's riding weights cancel.
    let (n3, nr) = (p.coordinates(), p.weights.len());
    let x = (0..n3)
        .max_by(|&a, &b| {
            let size = |x: usize| {
                (p.tangents.w_dot[x * nr..(x + 1) * nr].iter()).fold(0.0_f64, |l, v| l.max(v.abs()))
            };
            size(a).total_cmp(&size(b))
        })
        .expect("a coordinate");
    let (e, h) = (unit(n3, x), TAGS[1].2);
    let t = p.along(&e);
    let qd = &p.qd[1];
    let held = |s: f64| {
        let r: Vec<f64> = e.iter().map(|v| s * v).collect();
        let scale = |v: &[f64]| v.iter().map(|v| s * v).collect::<Vec<f64>>();
        let at = p.inputs_at(&r, (&scale(&t.kappa), &scale(&t.c_dot)));
        qd_zc::evaluate_weighted(&p, qd, &[(&at.h_mo, &at.b_mo, &at.root, &p.weights)])
            .pop()
            .expect("one")
    };
    let first = |plus: &At, minus: &At| {
        (plus.f_off.iter().zip(&minus.f_off))
            .fold(0.0_f64, |l, (a, b)| l.max(((a - b) / (2.0 * h)).abs()))
    };
    let riding = first(&qd_zc::zc_at(&p, qd, h, &e), &qd_zc::zc_at(&p, qd, -h, &e));
    let fixed = first(&held(h), &held(-h));
    println!(
        "coordinate {x}: f^SA's off-diagonal inactive pairs' first difference {riding:.2e} with \
         the weights riding, {fixed:.2e} held at w"
    );
    assert!(
        fixed > CONTROL * riding,
        "coordinate {x}: with the weights held f^SA's pairs move by only {fixed:e}, under \
         {CONTROL} times the riding weights' {riding:e}"
    );
    record.insert(
        "control".to_owned(),
        json!({"coordinate": x, "h": h, "riding": riding, "fixed": fixed}),
    );
    record.insert("weights".to_owned(), json!(WEIGHTS));
    record.insert("pc_floor".to_owned(), json!(PC_FLOOR));
    Manifest::write(
        &format!("{PREFIX}zc"),
        &files,
        &guard,
        serde_json::Value::Object(record),
    );
}

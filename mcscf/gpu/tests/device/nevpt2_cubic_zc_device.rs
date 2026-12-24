//! `common::nevpt2_cubic::zc` (tier 4; `docs/nevpt2_cubic.md`, "The 2n+1
//! form", eq. zcx, "The bars"): the NEVPT2 cubic harness's z^c,A at the
//! point's skew water, SC and PC.
//!
//! - **The array is the difference of the closed form** (check (a)): the
//!   generator below writes z^c,A = D_A z^c along (A, x^A) for every
//!   Cartesian coordinate, the Richardson central difference of
//!   `zc::zc_at` at h, 2h and 4h, into
//!   `nevpt2_cubic_point/zcx_<sc|pc>.npy` (`[2][3 n_atom][n_mo²]`: R(h)
//!   column-major per coordinate, then its error bar) and the ladder into
//!   `zc_ladder_<sc|pc>.npy` (`[4][3 n_atom][n_mo² + n_f]`: D(h), D(2h),
//!   D(4h) of z^c and of f's n_f off-diagonal inactive pairs, then one
//!   evaluation's rounding bound on each). **The step** is set by z^c's rate
//!   along the path, ρ = max |z^c,A| / max |z^c|: 37 per bohr under PC,
//!   κ_oo's (1 / the 3.0e-3 Eh gap), and 212 under SC, its own. The ratio's
//!   correction is of order (ρ 4h)², so ρ 4h ≤ 0.04 keeps it near 1e-3 of
//!   the 0.8 it is allowed: h = 2⁻¹² under PC and 2⁻¹⁵ under SC. At SC's
//!   2⁻¹², (ρ 4h)² = 0.04, the small components' ratios fell to 0.7–3.
//! - **The ladder's ratio** (the fast case, on the committed ladders):
//!   (D(2h) − D(4h)) / (D(h) − D(2h)) within 4 ± 0.8 for every z^c
//!   component whose spread is past ten times its rounding bound, and some
//!   component so resolved; R and its bar recomputed from the ladder are
//!   the committed array's.
//! - **Eq. zcx's premise** (the same case): along every coordinate's path
//!   f's off-diagonal inactive pairs' Richardson first difference is zero
//!   within twice its own error bar.
//! - **The closed form at the point** (the slow case): `zc::evaluate` at
//!   the point's own inputs against the point's Lagrangian's z^c
//!   (`nevpt2_response`'s solve, Λ streamed onto the host), within 1e-10 of
//!   its largest element, the same terms summed in another order.
//! - **The guard** (`zc.json`, `nevpt2_cubic::Manifest`): its inputs'
//!   SHA-256s, `point.json` and this set's arrays among them, and z^c at the
//!   point on fixed random weights with max |z^c|, within 1e-7: z^c =
//!   −A / 2Δε over the 3.0e-3 Eh gap, A moved about 1e-10 between two
//!   solves converged to 1e-11. The fast case fails it on a changed
//!   `point.json`, the message naming the command.
//!
//! Slow: `the_committed_ladders_hold_and_the_guard_fails_on_a_changed_point`
//! is its fast representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::json;

use crate::common;

use common::fd;
use common::nevpt2_cubic::point::{self, Point};
use common::nevpt2_cubic::zc::{self, At, Ladder, STEPS};
use common::nevpt2_cubic::{self, Manifest};
use common::water::Contraction;

/// The set's files' prefix: the water's set is `zc`, its point's `point`.
const PREFIX: &str = "";
/// The guard's projections' seed.
pub(crate) const WEIGHTS: u64 = 52_690;
/// The closed form at the point against the Lagrangian's, of its largest.
const SAME: f64 = 1e-10;
/// The guard's bars by name.
const BARS: [(&str, f64); 2] = [("zc_pc", 1e-7), ("zc_sc", 1e-7)];
/// The contractions, their files' tags and their ladders' smallest
/// steps, bohr (the module's doc).
const TAGS: [(Contraction, &str, f64); 2] = [
    (Contraction::Sc, "sc", 1.0 / 32_768.0),
    (Contraction::Pc, "pc", 1.0 / 4096.0),
];

/// z^c's guard values: its projections on three seeded weights, then
/// max |z^c|.
pub(crate) fn guarded(at: &At) -> Vec<f64> {
    let mut v: Vec<f64> = (0..3)
        .map(|k| {
            let weight = fd::direction(WEIGHTS + k, at.zc.len());
            at.zc.iter().zip(&weight).map(|(a, b)| a * b).sum()
        })
        .collect();
    v.push(at.report.max_z);
    v
}

pub(crate) fn largest(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |l, x| l.max(x.abs()))
}

/// The committed `file` of `set`, its shape and its values in C order.
pub(crate) fn read(set: &str, file: &str) -> (Vec<usize>, Vec<f64>) {
    let at = nevpt2_cubic::path(file);
    let again = |e: &dyn std::fmt::Display| -> ! {
        panic!(
            "{}: {e}; write it with `{}`",
            at.display(),
            nevpt2_cubic::command(set)
        )
    };
    let shape = fb_io::npy::read_npy_shape(&at).unwrap_or_else(|e| again(&e));
    let mut v = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(&at, &shape, &mut v).unwrap_or_else(|e| again(&e));
    (shape, v)
}

/// The ladder `[4][n3][len]` as written: D(h), D(2h), D(4h), the rounding.
pub(crate) fn ladder_of(shape: &[usize], v: &[f64], h: f64) -> Ladder {
    let (n3, len) = (shape[1], shape[2]);
    let layer = |k: usize| v[k * n3 * len..(k + 1) * n3 * len].to_vec();
    Ladder {
        h,
        len,
        d: [layer(0), layer(1), layer(2)],
        rounding: layer(3)[..len].to_vec(),
    }
}

/// The premise on `ladder`'s f components (past n_mo²): every
/// coordinate's largest |R_f| over twice its bar; the worst.
pub(crate) fn premise(ladder: &Ladder, m2: usize) -> std::result::Result<f64, String> {
    let (r, bar) = ladder.richardson();
    let mut worst = 0.0_f64;
    for (c, (r, bar)) in r.iter().zip(&bar).enumerate() {
        if c % ladder.len < m2 {
            continue;
        }
        let over = 0.5 * r.abs() / bar;
        if over > 1.0 {
            return Err(format!(
                "f's pair {} along coordinate {} moves by {r:e} at first order, past twice its \
                 bar {bar:e}",
                c % ladder.len - m2,
                c / ladder.len
            ));
        }
        worst = worst.max(over);
    }
    Ok(worst)
}

/// The two points, timed.
fn points() -> [Point; 2] {
    TAGS.map(|(contraction, _, _)| {
        let start = std::time::Instant::now();
        let p = Point::build(contraction);
        println!(
            "the {contraction:?} point: {:.1} s",
            start.elapsed().as_secs_f64()
        );
        p
    })
}

/// The closed form at the point's own inputs.
fn at_the_point(p: &Point) -> At {
    zc::evaluate(p, &[(&p.h_mo, &p.b_mo, &p.root)])
        .pop()
        .expect("one")
}

/// The committed ladders' ratio and the premise, R and its bar against
/// the committed arrays, and the guard against a changed `point.json`.
#[test]
fn the_committed_ladders_hold_and_the_guard_fails_on_a_changed_point() {
    the_committed_ladders_hold(PREFIX, TAGS);
}

/// The fast case over the set `<prefix>zc` and its point's
/// `<prefix>point.json`, each contraction's ladder at its step in `tags`.
///
/// # Panics
/// If a check fails.
pub(crate) fn the_committed_ladders_hold(prefix: &str, tags: [(Contraction, &str, f64); 2]) {
    let set = format!("{prefix}zc");
    let manifest = Manifest::read(&set);
    manifest.stale().unwrap();
    for (_, tag, h) in tags {
        let (shape, v) = read(&set, &format!("{prefix}zc_ladder_{tag}.npy"));
        let ladder = ladder_of(&shape, &v, h);
        let (zshape, zcx) = read(&set, &format!("{prefix}zcx_{tag}.npy"));
        let m2 = zshape[2];
        assert_eq!(zshape[..2], [2, shape[1]], "{tag}: zcx's layout");
        let (r, bar) = ladder.richardson();
        let n3 = shape[1];
        for x in 0..n3 {
            for c in 0..m2 {
                let (got, want) = (r[x * ladder.len + c], zcx[x * m2 + c]);
                let (got_bar, want_bar) = (bar[x * ladder.len + c], zcx[(n3 + x) * m2 + c]);
                assert!(
                    got == want && got_bar == want_bar,
                    "{tag}: coordinate {x} component {c}: R {got} and bar {got_bar} from the \
                     ladder, {want} and {want_bar} committed"
                );
            }
        }
        let ratios = ladder
            .ratios(0..m2)
            .unwrap_or_else(|e| panic!("{tag}: {e}"));
        let worst = premise(&ladder, m2).unwrap_or_else(|e| panic!("{tag}: {e}"));
        println!(
            "{tag}: {} components resolved, the ratio farthest from 4 {:.3}, visibility {:.1e}; \
             f's pairs at most {worst:.2} of twice their bar",
            ratios.resolved, ratios.worst, ratios.visibility
        );
    }

    let mut doc = manifest.doc.clone();
    let point_json = (doc["inputs"].as_object().unwrap().keys())
        .find(|k| k.ends_with(&format!("nevpt2_cubic_point/{prefix}point.json")))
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

/// The closed form at each point against its Lagrangian's z^c, and the
/// guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_closed_form_at_the_point_is_the_lagrangians() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_closed_form_is_the_lagrangians_at(PREFIX, &points(), TAGS);
}

/// The slow case over the set `<prefix>zc` at `points`, under `tags`.
///
/// # Panics
/// If a check fails.
pub(crate) fn the_closed_form_is_the_lagrangians_at(
    prefix: &str,
    points: &[Point; 2],
    tags: [(Contraction, &str, f64); 2],
) {
    let mut guard = BTreeMap::new();
    for (p, (_, tag, _)) in points.iter().zip(tags) {
        let at = at_the_point(p);
        let want = &p.multipliers.zc;
        let off = (at.zc.iter().zip(want)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
        println!(
            "{tag}: the closed form against the Lagrangian's z^c: {:.2e} of max |z^c| {:.3e}; the \
             smallest inactive gap {:.3e}",
            off / largest(want),
            largest(want),
            at.report.min_gap
        );
        assert!(
            off <= SAME * largest(want),
            "{tag}: the closed form misses the Lagrangian's z^c by {off:e}"
        );
        guard.insert(format!("zc_{tag}"), guarded(&at));
    }
    let start = std::time::Instant::now();
    let one = zc::zc_at(
        &points[0],
        tags[0].2,
        &fd::direction(WEIGHTS, points[0].coordinates()),
    );
    println!(
        "one evaluation along a direction: {:.2} s, max |z^c| {:.3e}",
        start.elapsed().as_secs_f64(),
        one.report.max_z
    );
    let moved = Manifest::read(&format!("{prefix}zc")).hold(&guard, &BARS);
    println!("the guard moved {moved:.2e}");
}

/// The generator: each point's ladder along every coordinate into
/// `zc_ladder_<tag>.npy`, R and its bar into `zcx_<tag>.npy`, each checked
/// first, and the manifest into `zc.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    generator::writes_the_difference_references(PREFIX, &points(), TAGS, |_, e| e.to_vec());
}

/// The generator cases' shared body, so the stencil stays in a generator.
pub(crate) mod generator {
    use super::{
        At, BTreeMap, Contraction, Ladder, Manifest, Point, STEPS, WEIGHTS, at_the_point, guarded,
        json, largest, nevpt2_cubic, point, premise, zc,
    };

    /// The generator over the set `<prefix>zc` at `points`, under `tags`, each
    /// coordinate's line along `along(p, e_A)`.
    ///
    /// # Panics
    /// If a check fails or a file cannot be written.
    #[allow(
        clippy::too_many_lines,
        reason = "the ladder, its checks, then the files, in order"
    )]
    pub(crate) fn writes_the_difference_references(
        prefix: &str,
        points: &[Point; 2],
        tags: [(Contraction, &str, f64); 2],
        along: impl Fn(&Point, &[f64]) -> Vec<f64>,
    ) {
        let mut files = vec![nevpt2_cubic::path(&format!("{prefix}point.json"))];
        let mut guard = BTreeMap::new();
        let mut record = serde_json::Map::new();
        for (p, (_, tag, h)) in points.iter().zip(tags) {
            let n3 = p.coordinates();
            let m2 = p.h_mo.len();
            let base = at_the_point(p);
            let len = m2 + base.f_off.len();
            let mut rounding = base.rounding.clone();
            rounding.resize(len, base.f_rounding);
            let mut d = [Vec::new(), Vec::new(), Vec::new()];
            for x in 0..n3 {
                let start = std::time::Instant::now();
                let e: Vec<f64> = (0..n3).map(|y| f64::from(u8::from(x == y))).collect();
                let e = along(p, &e);
                for (k, step) in STEPS.into_iter().enumerate() {
                    let s = step * h;
                    let [plus, minus] = [s, -s].map(|s| zc::zc_at(p, s, &e));
                    let stack = |a: &At| [&a.zc[..], &a.f_off].concat();
                    let (plus, minus) = (stack(&plus), stack(&minus));
                    d[k].extend(plus.iter().zip(&minus).map(|(a, b)| (a - b) / (2.0 * s)));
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
            let max_response = largest(&zcx[..n3 * m2]);
            let max_bar = largest(&zcx[n3 * m2..]);
            println!(
                "{tag}: max |z^c,A| {max_response:.3e}, its largest bar {max_bar:.2e}; {} components \
                 resolved, the ratio farthest from 4 {:.3}, visibility {:.1e}; f's pairs at most \
                 {worst:.2} of twice their bar",
                ratios.resolved, ratios.worst, ratios.visibility
            );
            let zcx_path = nevpt2_cubic::path(&format!("{prefix}zcx_{tag}.npy"));
            fb_io::npy::write_npy_c(&zcx_path, &[2, n3, m2], &zcx).unwrap();
            let mut all = Vec::new();
            for layer in &ladder.d {
                all.extend_from_slice(layer);
            }
            for _ in 0..n3 {
                all.extend_from_slice(&ladder.rounding);
            }
            let ladder_path = nevpt2_cubic::path(&format!("{prefix}zc_ladder_{tag}.npy"));
            fb_io::npy::write_npy_c(&ladder_path, &[4, n3, len], &all).unwrap();
            println!("wrote {} and {}", zcx_path.display(), ladder_path.display());
            files.extend([zcx_path, ladder_path]);
            guard.insert(format!("zc_{tag}"), guarded(&base));
            record.insert(
                tag.to_owned(),
                json!({
                    "h": h,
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
        record.insert("weights".to_owned(), json!(WEIGHTS));
        record.insert("pc_floor".to_owned(), json!(point::PC_FLOOR));
        Manifest::write(
            &format!("{prefix}zc"),
            &files,
            &guard,
            serde_json::Value::Object(record),
        );
    }
}

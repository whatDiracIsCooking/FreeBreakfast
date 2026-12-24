//! `common::nevpt2_cubic::qd::lx` (tier 4; `docs/nevpt2_cubic.md`, "A
//! QD state", "The bars"): L[W^P]_x at the unequal-weight QD point, SC and
//! PC, its set `qd_unequal_lx`.
//!
//! - **L_x at the point is the Z-vector's residual**: at R₀, every
//!   block's norm (κ_nr, the roots, Θ, κ_oo) at or under the recorded
//!   unreduced residual plus [`AT_POINT`].
//! - **L_x at a moved point is the difference** (check (a)), term by
//!   term: at R = 2⁻¹² d (d the seeded coordinate [`COORDINATE`]'s unit
//!   direction, the inputs moved along (d, x^d)), along two seeded unit
//!   parameter directions v ([`DIRECTIONS`], the roots' part a singlet),
//!   each of L's six terms' share of L_x · v against the committed
//!   five-point difference of that term alone, V_nn in E_cas, within
//!   [`BAR`] of that term's largest share over the directions. The six
//!   shares sum to L_x within [`SUM`]. Each term takes the step its own
//!   ladder settles ([`STEP_OF`]): E_corr 2⁻¹⁵, where 2t is under SC's
//!   near-null width w along both directions (`docs/nevpt2_cubic.md`,
//!   "The bars"; 1.31e-4 bohr along 56074, and along 56071 under 2⁻¹³,
//!   where SC's difference first falls faster than t⁴ from 2⁻¹⁴ to
//!   2⁻¹⁵), its rounding on |E_corr|; the rest 2⁻¹¹, whose rounding on
//!   E_cas's 114 Eh sets it. The record carries every step's difference,
//!   each term's ladder estimate and rounding at its step, and SC's
//!   truncation estimate A t⁴ / (30 w³) along 56074.
//! - **The guard** (`qd_unequal_lx.json`, `nevpt2_cubic::Manifest`): the
//!   point set's manifest among the inputs, and L's terms at R within
//!   1e-9 Eh; its fast case holds the committed manifest and fails it on a
//!   changed term, the message naming the command.
//!
//! Slow: `the_qd_unequal_lx_guard_fails_on_a_changed_term` is its fast
//! representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use fb_ci::strings::StringSet;
use serde_json::json;

use crate::common;

use common::fd;
use common::nevpt2_cubic::qd::lx;
use common::nevpt2_cubic::qd::point::{CONTRACTIONS, Point, Qd};
use common::nevpt2_cubic::{self, Manifest};
use common::water::Contraction;

/// The set.
const SET: &str = "qd_unequal_lx";
/// Half the displacement R = 2 H d, bohr, and d's seed.
const H: f64 = 1.0 / 8192.0;
const COORDINATE: u64 = 56_070;
/// The parameter directions' seeds.
pub(crate) const DIRECTIONS: [u64; 2] = [56_071, 56_074];
/// The ladder's steps: 2⁻¹¹, 2⁻¹², 2⁻¹⁴ and 2⁻¹⁵.
const STEPS: [f64; 4] = [
    0.000_488_281_25,
    0.000_244_140_625,
    0.000_061_035_156_25,
    0.000_030_517_578_125,
];
/// Each term's step in [`STEPS`] (E_cas, E_corr, Z, z, Θ ζ, z^c), and the
/// ladder's next one, its estimate.
const STEP_OF: [(usize, usize); 6] = [(0, 1), (3, 2), (0, 1), (0, 1), (0, 1), (0, 1)];
/// L's terms, `QdTerms::all`'s order.
const TERMS: [&str; 7] = ["L", "e_cas", "e_corr", "orbital", "ci", "pairs", "phi"];
/// A term's share against its difference, of its largest share.
const BAR: f64 = 1e-7;
/// The shares' sum against L_x, of the shares' largest row: the same
/// terms added otherwise.
const SUM: f64 = 1e-12;
/// L_x at the point past the residual: the rows' rounding, ε over the
/// Fock builds' sums of about n_mo² terms of order the core's 20 Eh.
pub(crate) const AT_POINT: f64 = 1e-11;
/// The guard's bars: L's terms at R, Eh.
const GUARD: f64 = 1e-9;
/// SC's near-null feature at the point along 56074
/// (`docs/measured/nevpt2_cubic.md`): its curvature amplitude in E_corr
/// and its least width w, bohr.
const FEATURE: (f64, f64) = (8e-4, 1.31e-4);
const STENCIL: [(f64, f64); 4] = [(-2.0, 1.0), (-1.0, -8.0), (1.0, 8.0), (2.0, -1.0)];

/// The contraction's prefix.
pub(crate) fn key(c: Contraction) -> &'static str {
    match c {
        Contraction::Sc => "sc",
        Contraction::Pc => "pc",
    }
}

/// The unit parameter directions, the roots' part a singlet.
pub(crate) fn directions(p: &Point) -> Vec<Vec<f64>> {
    let w = &p.water;
    let (alpha, beta) = (
        StringSet::new(w.n_act, w.electrons.0).unwrap(),
        StringSet::new(w.n_act, w.electrons.1).unwrap(),
    );
    let [count, len, _, _] = lx::blocks(p);
    DIRECTIONS
        .map(|seed| {
            let mut v = fd::direction(seed, lx::n_param(p));
            let ci = common::singlet(&alpha, &beta, &v[count..count + len]);
            v[count..count + len].copy_from_slice(&ci);
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            v.into_iter().map(|x| x / norm).collect()
        })
        .to_vec()
}

/// R and its inputs `(c, roots)`.
fn displaced(p: &Point) -> (Vec<f64>, (Vec<f64>, Vec<f64>)) {
    let d = fd::direction(COORDINATE, p.coordinates());
    let r: Vec<f64> = d.iter().map(|x| 2.0 * H * x).collect();
    let x = p.along(&d);
    let scale = |v: &[f64]| v.iter().map(|y| 2.0 * H * y).collect::<Vec<f64>>();
    let at = p.inputs_at(&r, (&scale(&x.kappa), &scale(&x.c_dot)));
    (r, (at.c, at.root))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn largest(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |l, x| l.max(x.abs()))
}

/// L's terms at R, a contraction's, under its prefix.
fn guard(terms: &[(Contraction, [f64; 7])]) -> BTreeMap<String, Vec<f64>> {
    (terms.iter())
        .map(|(c, t)| (format!("{}_terms", key(*c)), t.to_vec()))
        .collect()
}

fn bars() -> Vec<(String, f64)> {
    CONTRACTIONS
        .iter()
        .map(|c| (format!("{}_terms", key(*c)), GUARD))
        .collect()
}

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::unequal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

/// L_x and its shares at R, and L's terms there.
fn at_r(p: &Point, qd: &Qd) -> (lx::Evaluated, [f64; 7]) {
    let (r, (c, roots)) = displaced(p);
    let zero = (vec![0.0; lx::n_param(p)], 0.0);
    let start = std::time::Instant::now();
    let e = lx::evaluate(p, qd, &r, (&c, &roots), &[zero]);
    println!(
        "{}: L_x at R, its shares: {:.1} s",
        key(qd.contraction),
        start.elapsed().as_secs_f64()
    );
    let terms = e.values[0];
    (e, terms)
}

/// Every check over L_x (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_lagrangian_gradient_is_the_difference_term_by_term() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let p = point();
    let manifest = Manifest::read(SET);
    let vs = directions(&p);
    let blocks = lx::blocks(&p);
    let mut terms = Vec::new();
    for qd in &p.qd {
        let at = key(qd.contraction);

        // At R₀: the Z-vector's residual.
        let e = lx::evaluate(
            &p,
            qd,
            &vec![0.0; p.coordinates()],
            (&p.water.c, &p.roots),
            &[],
        );
        let mut from = 0;
        for (k, len) in blocks.iter().enumerate() {
            let b = &e.gradient[from..from + len];
            from += len;
            let norm = dot(b, b).sqrt();
            println!(
                "{at}: L_x at the point, block {k}: ‖‖ {norm:.3e}, against the residual {:.3e}",
                qd.residual
            );
            assert!(
                norm <= qd.residual + AT_POINT,
                "{at}: L_x's block {k} at the point is {norm:e}, past the residual {:e}",
                qd.residual
            );
        }

        // At R: each term's share against its difference.
        let (e, t) = at_r(&p, qd);
        terms.push((qd.contraction, t));
        let sum: Vec<f64> = (0..e.gradient.len())
            .map(|i| e.shares.iter().map(|s| s[i]).sum::<f64>())
            .collect();
        let off = (sum.iter().zip(&e.gradient)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
        let scale = e.shares.iter().fold(0.0_f64, |l, s| l.max(largest(s)));
        println!(
            "{at}: the shares' sum off L_x by {:.2e} of their largest",
            off / scale
        );
        assert!(
            off <= SUM * scale,
            "{at}: the shares do not sum to L_x: {off:e}"
        );
        let record = &manifest.doc["record"][at]["differences"];
        let shares: Vec<Vec<f64>> = (vs.iter())
            .map(|v| e.shares.iter().map(|s| dot(s, v)).collect())
            .collect();
        for (k, &(step, _)) in STEP_OF.iter().enumerate() {
            let of = shares.iter().fold(0.0_f64, |l, s| l.max(s[k].abs()));
            for (j, seed) in DIRECTIONS.into_iter().enumerate() {
                let want = record[j][step][k + 1]
                    .as_f64()
                    .expect("the committed difference");
                let off = (shares[j][k] - want).abs() / of;
                println!(
                    "{at} {}: along {seed} at {:.3e}, share {:.10e}, difference {want:.10e}, \
                     off {off:.2e} of {of:.3e}",
                    TERMS[k + 1],
                    STEPS[step],
                    shares[j][k]
                );
                assert!(
                    off <= BAR,
                    "{at}: {}'s share along {seed} misses its difference by {off:e}",
                    TERMS[k + 1]
                );
            }
        }
    }
    let all = bars();
    let named: Vec<(&str, f64)> = all.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    let moved = manifest.hold(&guard(&terms), &named);
    println!("the guard moved {moved:.2e}");
}

/// The guard holds the committed manifest and fails it on a changed term.
#[test]
fn the_qd_unequal_lx_guard_fails_on_a_changed_term() {
    let manifest = Manifest::read(SET);
    manifest.stale().unwrap();
    let recorded: BTreeMap<String, Vec<f64>> = (manifest.doc["guard"].as_object().unwrap().iter())
        .map(|(k, v)| {
            let v = (v.as_array().unwrap().iter())
                .map(|x| x.as_f64().unwrap())
                .collect();
            (k.clone(), v)
        })
        .collect();
    let all = bars();
    let named: Vec<(&str, f64)> = all.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    assert_eq!(manifest.moved(&recorded, &named), Ok(0.0));
    let point = nevpt2_cubic::path("qd_unequal_point.json");
    let rel = point
        .strip_prefix(env!("CARGO_MANIFEST_DIR"))
        .unwrap()
        .to_string_lossy()
        .into_owned();
    assert!(
        manifest.doc["inputs"].get(&rel).is_some(),
        "the point set's manifest is an input"
    );
    let mut changed = recorded.clone();
    changed.get_mut("sc_terms").unwrap()[2] += 2e-9;
    let e = manifest.moved(&changed, &named).unwrap_err();
    assert!(
        e.contains(&nevpt2_cubic::command(SET)),
        "the term's message names the command: {e}"
    );
}

/// The generator: each contraction's five-point differences of L's terms
/// along each direction at every step of the ladder, and the manifest
/// into `qd_unequal_lx.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let p = point();
    let vs = directions(&p);
    let (r, (c, roots)) = displaced(&p);
    let mut record = serde_json::Map::new();
    let mut terms = Vec::new();
    for qd in &p.qd {
        let mut moves = vec![(vec![0.0; lx::n_param(&p)], 0.0)];
        for v in &vs {
            for t in STEPS {
                moves.extend(STENCIL.iter().map(|&(o, _)| (v.clone(), o * t)));
            }
        }
        let start = std::time::Instant::now();
        let e = lx::evaluate(&p, qd, &r, (&c, &roots), &moves);
        println!(
            "{}: {} moves, {:.1} s",
            key(qd.contraction),
            moves.len(),
            start.elapsed().as_secs_f64()
        );
        terms.push((qd.contraction, e.values[0]));
        let mut values = e.values[1..].chunks(STENCIL.len());
        let mut differences = Vec::new();
        let mut estimates = Vec::new();
        let mut rounding = Vec::new();
        for _ in &vs {
            let per: Vec<Vec<f64>> = STEPS
                .iter()
                .map(|&t| {
                    let at = values.next().expect("a step's stencil");
                    (0..7)
                        .map(|k| {
                            (STENCIL.iter().zip(at))
                                .map(|((_, w), v)| w * v[k])
                                .sum::<f64>()
                                / (12.0 * t)
                        })
                        .collect()
                })
                .collect();
            estimates.push(
                (STEP_OF.iter().enumerate())
                    .map(|(k, &(s, next))| (per[s][k + 1] - per[next][k + 1]).abs())
                    .collect::<Vec<f64>>(),
            );
            rounding.push(
                (STEP_OF.iter().enumerate())
                    .map(|(k, &(s, _))| {
                        // 18 ε |value| / (12 t), the value the term's at R.
                        18.0 * f64::EPSILON * e.values[0][k + 1].abs() / (12.0 * STEPS[s])
                    })
                    .collect::<Vec<f64>>(),
            );
            differences.push(per);
        }
        let (a, w) = FEATURE;
        let t = STEPS[STEP_OF[1].0];
        record.insert(
            key(qd.contraction).to_owned(),
            json!({
                "differences": differences,
                "ladder_estimate": estimates,
                "rounding": rounding,
                "e_corr_truncation": if qd.contraction == Contraction::Sc {
                    json!({"along": DIRECTIONS[1], "a": a, "w": w, "t": t, "value": a * t.powi(4) / (30.0 * w.powi(3))})
                } else {
                    json!(null)
                },
            }),
        );
    }
    let case = p.case;
    let record = json!({
        "case": case.name,
        "displacement": {"seed": COORDINATE, "h": H, "r": "2 h d"},
        "directions": DIRECTIONS,
        "steps": STEPS,
        "step_of": STEP_OF.map(|(s, _)| STEPS[s]),
        "of": "L's terms, QdTerms::all's order: [direction][step][term]",
        "sc": record["sc"],
        "pc": record["pc"],
    });
    let mut files = case.inputs();
    files.push(nevpt2_cubic::path("qd_unequal_point.json"));
    Manifest::write(SET, &files, &guard(&terms), record);
}

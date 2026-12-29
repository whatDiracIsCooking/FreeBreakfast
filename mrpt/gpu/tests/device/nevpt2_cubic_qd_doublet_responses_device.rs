//! `common::nevpt2_cubic::qd::responses` at the doublet (tier 4;
//! `docs/nevpt2_cubic.md`, "The 2n+1 form", eqs. zx, zcx and zetax, "A QD
//! state", "Open shells", "The bars"): the multiplier responses at the SA-3
//! of doublets' QD point, SC alone, its set `qd_doublet_responses`, by
//! `qd_equal_responses`' operator check (c), solve, first line, ζ^A,
//! denominators, visibility and guard
//! (`nevpt2_cubic_qd_equal_responses_device.rs`'s module doc) over
//! `qd_doublet_point.json`, `qd_doublet_b.json` and `qd_doublet_zc.json`:
//! the solve's space κ_nr's in-irrep pairs and each root's S = ½ states
//! off every root from its own irrep's determinants alone
//! (`qd::responses::basis`, `qd::b::cross_irrep`), so check (c)'s
//! directions, in that space, keep the point's irreps; the pair across the
//! irreps has b^A_θ zero, and so ζ^A, with a zero bar.
//!
//! Slow: `the_committed_qd_doublet_responses_hold_and_the_guard_fails_on_a_changed_input`
//! is its fast representative.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::common;
use crate::nevpt2_cubic_qd_unequal_responses_device::{operator, phi, quadratics, solved};
use crate::nevpt2_cubic_responses_device::{
    DIRECTIONS, T, WEIGHTS, committed, directions, first_line, guarded, numbers, read, residuals,
    symmetry, visibility,
};

use common::fd;
use common::nevpt2_cubic::qd::b::cross_irrep;
use common::nevpt2_cubic::qd::lx;
use common::nevpt2_cubic::qd::point::Point;
use common::nevpt2_cubic::qd::responses;
use common::nevpt2_cubic::{self, Manifest};
use fb_core::primitives::max_abs;

/// The set's files' prefix: the set is `qd_doublet_responses`, its
/// point's `qd_doublet_point`.
const PREFIX: &str = "qd_doublet_";
const SET: &str = "qd_doublet_responses";
/// The one contraction.
const TAG: &str = "sc";
/// The guard's bar: `qd_unequal_responses`' SC one.
const BARS: [(&str, f64); 1] = [("sc", 1e-6)];
/// eq. zetax's denominator against ∂⟨c_s|H|c_r⟩/∂θ_sr, relative: the two
/// are one quantity, E_s − E_r at the solve's 1e-12 gradient, by the
/// point's own energies and by L's pairs' share.
const DENOMINATOR: f64 = 1e-9;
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

/// The committed arrays: the first line against z^c,A, (Z, {z_r})^A and
/// ζ^A visible over their bars; the guard against a changed input.
#[test]
fn the_committed_qd_doublet_responses_hold_and_the_guard_fails_on_a_changed_input() {
    let manifest = Manifest::read(SET);
    manifest.stale().unwrap();
    let c = committed(PREFIX, TAG);
    let (_, from) = read(PREFIX, &format!("responses_zcx_from_b_{TAG}.npy"));
    let half = from.len() / 2;
    let worst = first_line(TAG, (&from[..half], &from[half..]), &c);
    for (what, file) in [("(Z, {z_r})^A", "zx"), ("ζ^A", "zetax")] {
        let (_, v) = read(PREFIX, &format!("responses_{file}_{TAG}.npy"));
        let half = v.len() / 2;
        let seen = visibility(&v[..half], &v[half..]);
        println!("{TAG}: {what} visible at {seen:.1e} bars");
        assert!(
            seen > 10.0,
            "{TAG}: no component of {what} is ten bars clear"
        );
    }
    println!("{TAG}: the first line at most {worst:.1e} of twice the bars");
    let command = nevpt2_cubic::command(SET);
    for input in ["point.json", "b.json", "zc.json"].map(|f| format!("{PREFIX}{f}")) {
        let mut doc = manifest.doc.clone();
        let key = (doc["inputs"].as_object().unwrap().keys())
            .find(|k| k.ends_with(&format!("nevpt2_cubic_point/{input}")))
            .unwrap_or_else(|| panic!("{input} is an input"))
            .clone();
        doc["inputs"][&key] = json!("0".repeat(64));
        let e = Manifest {
            set: SET.to_owned(),
            doc,
        }
        .stale()
        .unwrap_err();
        assert!(
            e.contains(&command) && e.contains(&key),
            "the digest's message names {input} and the command: {e}"
        );
    }
}

/// Each pair's ∂⟨c_s|H|c_r⟩/∂θ_sr against E_s − E_r (the module's
/// "ζ^A"): the worst miss over its bar.
fn denominators(p: &Point) -> f64 {
    let gradients = responses::pair_gradients(p);
    let [count, len, _, _] = lx::blocks(p);
    let nr = p.weights.len();
    let pairs = (0..nr).flat_map(|r| (r + 1..nr).map(move |s| (r, s)));
    let mut worst = 0.0_f64;
    for (k, ((r, s), g)) in pairs.zip(&gradients).enumerate() {
        let (got, want) = (g[count + len + k], p.energies[s] - p.energies[r]);
        let off = (got - want).abs() / (DENOMINATOR * want.abs());
        println!(
            "pair ({r}, {s}): ∂⟨c_s|H|c_r⟩/∂θ_sr {got:.12e}, E_s − E_r {want:.12e}, off {off:.2e} \
             of the bar"
        );
        worst = worst.max(off);
    }
    worst
}

/// Check (c), the solve from the committed arrays, and the guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_doublet_operator_is_the_hessian_and_the_solve_holds() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let manifest = Manifest::read(SET);
    let want = numbers(&manifest.doc["record"]["check_c"]["difference"]);
    let p = point();
    let dense = operator(&p);
    let vs = directions(&dense);
    symmetry("sa", &dense, &vs);
    quadratics(&dense, &vs, &want);
    let phi = phi(&p);
    let s = solved(&p, &dense, &committed(PREFIX, TAG), &phi);
    residuals(TAG, &s);
    let guard = BTreeMap::from([(TAG.to_owned(), guarded(&dense, &vs, &s))]);
    let moved = manifest.hold(&guard, &BARS);
    println!("the guard moved {moved:.2e}");
}

/// The generator: the operator, check (c)'s difference, each contraction's
/// solve and first line, checked, into the arrays and
/// `qd_doublet_responses.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(clippy::too_many_lines, reason = "the checks, then the files")]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let p = point();
    let denominator = denominators(&p);
    assert!(
        denominator <= 1.0,
        "eq. zetax's denominator misses ∂⟨c_s|H|c_r⟩/∂θ_sr by {denominator} of its bar"
    );
    let dense = operator(&p);
    let vs = directions(&dense);
    let skew = symmetry("sa", &dense, &vs);

    // ⟨a, A a⟩ against the five-point second difference of E_SA.
    let n_param = lx::n_param(&p);
    let mut moves = Vec::new();
    for a in &vs {
        let mut v = a.clone();
        v.resize(n_param, 0.0);
        for t in [T, 2.0 * T] {
            moves.extend([-2.0, -1.0, 0.0, 1.0, 2.0].map(|o| (v.clone(), o * t)));
        }
    }
    let start = std::time::Instant::now();
    let e = responses::e_rho(&p, &p.weights, &moves);
    println!(
        "E_SA at {} moves: {:.1} s",
        moves.len(),
        start.elapsed().as_secs_f64()
    );
    let second: Vec<[f64; 2]> = e
        .chunks(10)
        .map(|e| {
            [T, 2.0 * T].map(|t| {
                let k = if t == T { 0 } else { 5 };
                let e = &e[k..k + 5];
                // Stays: over (12 h) h, not `SECOND_5.accumulate`'s 12 h², other last bits.
                (-e[0] + 16.0 * e[1] - 30.0 * e[2] + 16.0 * e[3] - e[4]) / (12.0 * t * t)
            })
        })
        .collect();
    for (k, d) in second.iter().enumerate() {
        println!(
            "direction {}: the difference {:.10e} at t, {:.10e} at 2t",
            DIRECTIONS[k], d[0], d[1]
        );
    }
    let want: Vec<f64> = second.iter().map(|d| d[0]).collect();
    quadratics(&dense, &vs, &want);

    let phi = phi(&p);
    let mut files: Vec<_> = [
        "qd_doublet_point.json",
        "qd_doublet_b.json",
        "qd_doublet_zc.json",
    ]
    .map(nevpt2_cubic::path)
    .to_vec();
    let (mut guard, mut record) = (BTreeMap::new(), serde_json::Map::new());
    let tag = TAG;
    let c = committed(PREFIX, tag);
    for file in [
        format!("{PREFIX}b_{tag}.npy"),
        format!("{PREFIX}b_{tag}_error_bar.npy"),
        format!("{PREFIX}zcx_{tag}.npy"),
    ] {
        files.push(nevpt2_cubic::path(&file));
    }
    let s = solved(&p, &dense, &c, &phi);
    residuals(tag, &s);
    let (from, from_bar) = responses::zcx_from_b(&p, (&c.b, &c.b_bar));
    let worst = first_line(tag, (&from, &from_bar), &c);
    let seen = visibility(&s.value, &s.bar);
    let (zeta, zeta_bar) = responses::zeta_from_b(&p, (&c.b, &c.b_bar));
    let zeta_seen = visibility(&zeta, &zeta_bar);
    println!(
        "{tag}: max |ζ^A| {:.3e}, largest bar {:.2e}, visible at {zeta_seen:.1e} bars",
        max_abs(&zeta),
        max_abs(&zeta_bar)
    );
    assert!(
        zeta_seen > 10.0,
        "{tag}: no component of ζ^A is ten bars clear"
    );
    println!(
        "{tag}: max |(Z, {{z_r}}, Θ)^A| {:.3e}, largest bar {:.2e}, visible at {seen:.1e} \
         bars; the first line at most {worst:.1e} of twice the bars",
        max_abs(&s.value),
        max_abs(&s.bar)
    );
    assert!(
        seen > 10.0,
        "{tag}: no component of (Z, {{z_r}}, Θ)^A is ten bars clear"
    );
    let n3 = p.coordinates();
    let rows = dense.basis[0].len();
    let m2 = p.h_mo.len();
    for (file, shape, halves) in [
        (
            format!("{PREFIX}responses_zx_{tag}.npy"),
            [2, n3, rows],
            [&s.value, &s.bar],
        ),
        (
            format!("{PREFIX}responses_zcx_from_b_{tag}.npy"),
            [2, n3, m2],
            [&from, &from_bar],
        ),
        (
            format!("{PREFIX}responses_zetax_{tag}.npy"),
            [2, n3, zeta.len() / n3],
            [&zeta, &zeta_bar],
        ),
    ] {
        let at = nevpt2_cubic::path(&file);
        fb_io::npy::write_npy_c(&at, &shape, &[&halves[0][..], &halves[1][..]].concat()).unwrap();
        println!("wrote {}", at.display());
        files.push(at);
    }
    guard.insert(tag.to_owned(), guarded(&dense, &vs, &s));
    record.insert(
        tag.to_owned(),
        json!({
            "max_response": max_abs(&s.value),
            "max_bar": max_abs(&s.bar),
            "visibility": seen,
            "residual": max_abs(&s.residual),
            "outside": max_abs(&s.outside),
            "max_phi": s.phi_largest,
            "first_line": worst,
            "max_zeta": max_abs(&zeta),
            "max_zeta_bar": max_abs(&zeta_bar),
            "zeta_visibility": zeta_seen,
        }),
    );
    record.insert(
        "operator".to_owned(),
        json!({
            "inverse_norm": dense.inverse_norm,
            "asymmetry": dense.asymmetry,
            "symmetry_over_bar": skew,
            "basis": dense.basis.len(),
            "rows": dense.basis[0].len(),
        }),
    );
    record.insert(
        "check_c".to_owned(),
        json!({"directions": DIRECTIONS, "t": T, "difference": want, "at_2t": second.iter().map(|d| d[1]).collect::<Vec<f64>>()}),
    );
    record.insert(
        "layout".to_owned(),
        json!({
            "zx": "[2][3 n_atom][n_cas]: value, then bar; kappa_nr in Pairs' order, each root's full layout (no pair rotates), the rows across the irreps zero",
            "zcx_from_b": "[2][3 n_atom][n_mo²] as qd_doublet_zcx",
            "zetax": "[2][3 n_atom][3]: value, then bar; the pairs r < s in order",
            "guard": "inverse_norm, <a, A a> per direction, zx on three seeded weights",
        }),
    );
    record.insert(
        "denominator".to_owned(),
        json!({"bar": DENOMINATOR, "worst": denominator}),
    );
    record.insert("weights".to_owned(), json!(WEIGHTS));
    record.insert("contractions".to_owned(), json!([TAG]));
    let cross = cross_irrep(&p);
    record.insert(
        "cross_irrep_rows".to_owned(),
        json!((0..cross.len()).filter(|&i| cross[i]).collect::<Vec<_>>()),
    );
    Manifest::write(SET, &files, &guard, Value::Object(record));
}

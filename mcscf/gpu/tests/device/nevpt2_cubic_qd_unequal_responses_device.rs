//! `common::nevpt2_cubic::qd::responses` (tier 4; `docs/nevpt2_cubic.md`,
//! "The 2n+1 form", eqs. zx and zcx, "A QD state", "The residuals", "The
//! bars"): the NEVPT2 cubic harness's (Z, {z_r}, Θ)^A by a dense solve on
//! the state average's operator at the unequal-weight QD point, SC and PC,
//! and ‖A⁻¹‖, its set `qd_unequal_responses`. The water's checks
//! (`nevpt2_cubic_responses_device`'s module doc) at the state average:
//!
//! - **The operator is the Hessian of E_SA** (check (c)): A_SA, one for
//!   both contractions, symmetric, ⟨a, A b⟩ against ⟨b, A a⟩ at two seeded
//!   unit vectors of the solve's space within 1e-10 of the larger of the
//!   two sums' largest term; ⟨a, A a⟩ against the committed five-point
//!   second central difference of E_SA along a (`qd::responses::e_rho` at w, at
//!   t = 1/128; `record.check_c`) within 1e-7 of the largest term.
//! - **The solve** (the generator, and the slow case again from the
//!   committed b^A and z^c,A): every coordinate's residual under 1e-12 of
//!   its right-hand side's norm. `qd_unequal_responses_zx_<sc|pc>.npy`,
//!   `[2][3 n_atom][n_cas]` C order: (Z, {z_r}, Θ)^A over the CAS rows
//!   (`qd::responses::cas_rows`, `lx::n_param`'s first three blocks), then
//!   each column's error bar, ‖A⁻¹‖ times the right-hand side's bar plus
//!   the residual.
//! - **Eq. zcx's first line** (the fast case, on the committed arrays):
//!   `qd_unequal_responses_zcx_from_b_<sc|pc>.npy`, `[2][3 n_atom][n_mo²]`
//!   as `qd_unequal_zcx_<sc|pc>.npy`, against the zc set's z^c,A within
//!   twice the sum of both bars, every inactive pair.
//! - **Visibility**: some component of (Z, {z_r}, Θ)^A past ten times its
//!   bar.
//! - **The guard** (`qd_unequal_responses.json`, `nevpt2_cubic::Manifest`):
//!   the digests of `qd_unequal_point.json`, `qd_unequal_b.json`,
//!   `qd_unequal_zc.json`, their arrays and this set's; ‖A⁻¹‖, ⟨a, A a⟩
//!   and (Z, {z_r}, Θ)^A on seeded weights within [`BARS`]. The fast case
//!   fails it on a changed `qd_unequal_point.json`, `qd_unequal_b.json` or
//!   `qd_unequal_zc.json`, the message naming the command.
//!
//! Slow: `the_committed_qd_unequal_responses_hold_and_the_guard_fails_on_a_changed_input`
//! is its fast representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::common;
use crate::nevpt2_cubic_responses_device::{
    BAR, Committed, DIRECTIONS, SCHEMES, T, WEIGHTS, committed, directions, first_line, guarded,
    numbers, quadratic, residuals, symmetry,
    the_committed_responses_hold_and_the_guard_fails_on_a_changed_input_of, visibility,
};

use common::fd;
use common::nevpt2_cubic::qd::lx;
use common::nevpt2_cubic::qd::point::Point;
use common::nevpt2_cubic::qd::responses;
use common::nevpt2_cubic::responses::{Dense, Solved};
use common::nevpt2_cubic::{self, Manifest};
use fb_core::primitives::max_abs;

/// The set's files' prefix: the set is `qd_unequal_responses`, its
/// point's `qd_unequal_point`.
const PREFIX: &str = "qd_unequal_";
const SET: &str = "qd_unequal_responses";
/// The guard's bars by name: the point re-solved to |g| 1e-11 moves A by
/// about 1e-10, ‖A⁻¹‖ by ‖A⁻¹‖² of that, 1.3e-7 at ‖A⁻¹‖ 36, and (Z,
/// {z_r}, Θ)^A and ⟨a, A a⟩ by less.
pub(crate) const BARS: [(&str, f64); 2] = [("pc", 1e-6), ("sc", 1e-6)];

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::unequal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

/// The point's dense operator, timed.
pub(crate) fn operator(p: &Point) -> Dense {
    let start = std::time::Instant::now();
    let dense = responses::dense_operator(p);
    println!(
        "A_SA's {} products: {:.1} s; ‖A⁻¹‖ {:.4e}, asymmetry {:.2e} of max |A|, {} rows solved \
         of {}",
        dense.full.len().isqrt(),
        start.elapsed().as_secs_f64(),
        dense.inverse_norm,
        dense.asymmetry,
        dense.basis.len(),
        dense.basis[0].len()
    );
    dense
}

/// f_xᵀ at every inactive pair, timed.
pub(crate) fn phi(p: &Point) -> Vec<Vec<f64>> {
    let start = std::time::Instant::now();
    let phi = responses::phi_gradient(p, &responses::pair_units(p));
    println!(
        "f_xᵀ over {} pairs: {:.1} s",
        phi.len(),
        start.elapsed().as_secs_f64()
    );
    phi
}

pub(crate) fn solved(p: &Point, dense: &Dense, c: &Committed, phi: &[Vec<f64>]) -> Solved {
    responses::responses(p, dense, (&c.b, &c.b_bar), (&c.zcx, &c.zcx_bar), phi)
}

/// The committed arrays: the first line against z^c,A, (Z, {z_r}, Θ)^A
/// visible over its bar; the guard against a changed input.
#[test]
fn the_committed_qd_unequal_responses_hold_and_the_guard_fails_on_a_changed_input() {
    the_committed_responses_hold_and_the_guard_fails_on_a_changed_input_of(PREFIX);
}

/// ⟨a, A a⟩ against `want`, the committed difference.
pub(crate) fn quadratics(dense: &Dense, vs: &[Vec<f64>], want: &[f64]) {
    for (k, a) in vs.iter().enumerate() {
        let (got, term) = quadratic(dense, a);
        let bar = BAR * term;
        println!(
            "direction {}: ⟨a, A a⟩ {got:.10e}, the difference {:.10e}, off {:.2e} (bar {bar:.2e}, \
             largest term {term:.3e})",
            DIRECTIONS[k],
            want[k],
            (got - want[k]).abs()
        );
        assert!(
            (got - want[k]).abs() <= bar,
            "⟨a, A a⟩ along {} misses the difference by {:e}",
            DIRECTIONS[k],
            (got - want[k]).abs()
        );
    }
}

/// Check (c), the solve from the committed arrays, and the guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_unequal_operator_is_the_hessian_and_the_solve_holds() {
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
    let mut guard = BTreeMap::new();
    for (_, tag) in SCHEMES {
        let s = solved(&p, &dense, &committed(PREFIX, tag), &phi);
        residuals(tag, &s);
        guard.insert(tag.to_owned(), guarded(&dense, &vs, &s));
    }
    let moved = manifest.hold(&guard, &BARS);
    println!("the guard moved {moved:.2e}");
}

/// The generator: the operator, check (c)'s difference, each contraction's
/// solve and first line, checked, into the arrays and
/// `qd_unequal_responses.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(clippy::too_many_lines, reason = "the checks, then the files")]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let p = point();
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
        "qd_unequal_point.json",
        "qd_unequal_b.json",
        "qd_unequal_zc.json",
    ]
    .map(nevpt2_cubic::path)
    .to_vec();
    let (mut guard, mut record) = (BTreeMap::new(), serde_json::Map::new());
    for (_, tag) in SCHEMES {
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
        ] {
            let at = nevpt2_cubic::path(&file);
            fb_io::npy::write_npy_c(&at, &shape, &[&halves[0][..], &halves[1][..]].concat())
                .unwrap();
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
            }),
        );
    }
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
            "zx": "[2][3 n_atom][n_cas]: value, then bar; kappa_nr in Pairs' order, each root's full layout, each rotating pair",
            "zcx_from_b": "[2][3 n_atom][n_mo²] as qd_unequal_zcx",
            "guard": "inverse_norm, <a, A a> per direction, zx on three seeded weights",
        }),
    );
    record.insert("weights".to_owned(), json!(WEIGHTS));
    Manifest::write(SET, &files, &guard, Value::Object(record));
}

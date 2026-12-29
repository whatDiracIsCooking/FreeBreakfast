//! `common::nevpt2_cubic::qd::responses` (tier 4; `docs/nevpt2_cubic.md`,
//! "The 2n+1 form", eqs. zx and zcx, "Dynamic weights", eq. muA, "The
//! bars"): the NEVPT2 cubic harness's (Z, {z_r}, Θ)^A and μ^A at the QD
//! point at dynamic weights, SC and PC, its set `qd_dynamic_responses`, by
//! `qd_unequal_responses`' checks (`nevpt2_cubic_qd_unequal_responses_device.rs`'s
//! module doc) over `qd_dynamic_point.json`, `qd_dynamic_b.json` and
//! `qd_dynamic_zc.json`, and:
//!
//! - **The solve** on Jᵀ = A_SAᵀ + G W′ᵀ Gᵀ, dense on the host
//!   (`qd::responses::dynamic_operator`), the right-hand side −(b^A_x +
//!   f_xᵀ z^c,A + G W′ᵀ (b^A_ω + p^Φ[z^c,A])), b^A_ω = ṗ^A + z·D_A g its
//!   ω rows, each column's bar ‖J⁻ᵀ‖ times its right-hand side's bar plus
//!   the residual.
//! - **G** (the generator, and the slow case again from the record):
//!   g_r·a against the five-point first central difference of E_r along
//!   each of check (c)'s directions a (`qd::responses::e_rho` at root r
//!   alone, at t = 1/128; `record.check_g`) within 1e-7 of the largest
//!   term.
//! - **μ^A** by eq. muA (`qd::responses::responses_dynamic`):
//!   `qd_dynamic_responses_mu_<sc|pc>.npy`, `[3][3 n_atom][roots]` C
//!   order, the value, its bar and the value with its z^A·g_r term
//!   dropped, which misses μ^A by more than ten bars on some coordinate
//!   (the fast case).
//! - **The guard** (`qd_dynamic_responses.json`): `qd_unequal_responses`'
//!   values, then ‖J⁻ᵀ‖ and μ^A on seeded weights, within [`BARS`].
//!
//! Slow: `the_committed_qd_dynamic_responses_hold_and_the_guard_fails_on_a_changed_input`
//! is its fast representative.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::common;
use crate::nevpt2_cubic_qd_unequal_responses_device::{phi, quadratics};
use crate::nevpt2_cubic_responses_device::{
    BAR, Committed, DIRECTIONS, SCHEMES, T, WEIGHTS, committed, directions, dot, first_line,
    guarded, numbers, read, residuals, symmetry,
    the_committed_responses_hold_and_the_guard_fails_on_a_changed_input_of, visibility,
};
use fb_core::primitives::max_abs;

use common::fd;
use common::nevpt2_cubic::qd::lx;
use common::nevpt2_cubic::qd::point::Point;
use common::nevpt2_cubic::qd::responses::{self, Dynamic, Mu};
use common::nevpt2_cubic::responses::Solved;
use common::nevpt2_cubic::{self, Manifest};

/// The set's files' prefix: the set is `qd_dynamic_responses`, its
/// point's `qd_dynamic_point`.
const PREFIX: &str = "qd_dynamic_";
const SET: &str = "qd_dynamic_responses";
/// The guard's bars by name: the point re-solved to |g| 1e-11 moves A by
/// about 1e-10, ‖J⁻ᵀ‖ by ‖J⁻ᵀ‖² of that, 1.3e-7 at 36, and (Z, {z_r},
/// Θ)^A, μ^A and ⟨a, A a⟩ by less.
const BARS: [(&str, f64); 2] = [("pc", 1e-6), ("sc", 1e-6)];

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::dynamic();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

/// The point's operators, timed.
fn operator(p: &Point) -> Dynamic {
    let start = std::time::Instant::now();
    let d = responses::dynamic_operator(p);
    println!(
        "A_SA's {} products and G: {:.1} s; ‖A⁻¹‖ {:.4e}, ‖J⁻ᵀ‖ {:.4e}, asymmetry {:.2e} of max \
         |A|, {} rows solved of {}",
        d.dense.full.len().isqrt(),
        start.elapsed().as_secs_f64(),
        d.dense.inverse_norm,
        d.inverse_norm,
        d.dense.asymmetry,
        d.dense.basis.len(),
        d.dense.basis[0].len()
    );
    d
}

fn solved(p: &Point, d: &Dynamic, c: &Committed, phi: &[Vec<f64>]) -> (Solved, Mu) {
    responses::responses_dynamic(p, d, (&c.b, &c.b_bar), (&c.zcx, &c.zcx_bar), phi)
}

/// g_r·a against `want`, the committed first differences, `[direction][root]`.
fn gradients(d: &Dynamic, vs: &[Vec<f64>], want: &[f64]) {
    let nr = d.gradients.len();
    for (k, a) in vs.iter().enumerate() {
        for (r, g) in d.gradients.iter().enumerate() {
            let terms: Vec<f64> = g.iter().zip(a).map(|(x, y)| x * y).collect();
            let (got, bar) = (terms.iter().sum::<f64>(), BAR * max_abs(&terms));
            let off = (got - want[k * nr + r]).abs();
            println!(
                "direction {}, root {r}: g_r·a {got:.10e}, the difference {:.10e}, off {off:.2e} \
                 (bar {bar:.2e})",
                DIRECTIONS[k],
                want[k * nr + r]
            );
            assert!(
                off <= bar,
                "g_{r}·a along {} misses the difference by {off:e}",
                DIRECTIONS[k]
            );
        }
    }
}

/// The largest |μ^A − μ^A with z^A·g_r dropped| over μ^A's bar.
fn mu_visibility(value: &[f64], bar: &[f64], dropped: &[f64]) -> f64 {
    let term: Vec<f64> = value.iter().zip(dropped).map(|(v, d)| v - d).collect();
    visibility(&term, bar)
}

/// The guard's values: `guarded`'s, then ‖J⁻ᵀ‖ and μ^A on three seeded
/// weights.
fn guard_of(d: &Dynamic, vs: &[Vec<f64>], s: &Solved, mu: &Mu) -> Vec<f64> {
    let mut v = guarded(&d.dense, vs, s);
    v.push(d.inverse_norm);
    v.extend((0..3).map(|k| dot(&mu.value, &fd::direction(WEIGHTS + 3 + k, mu.value.len()))));
    v
}

/// The committed arrays: the first line against z^c,A, (Z, {z_r}, Θ)^A
/// visible over its bar, μ^A's z^A·g_r term ten bars clear; the guard
/// against a changed input.
#[test]
fn the_committed_qd_dynamic_responses_hold_and_the_guard_fails_on_a_changed_input() {
    the_committed_responses_hold_and_the_guard_fails_on_a_changed_input_of(PREFIX);
    for (_, tag) in SCHEMES {
        let (_, mu) = read(PREFIX, &format!("responses_mu_{tag}.npy"));
        let third = mu.len() / 3;
        let seen = mu_visibility(&mu[..third], &mu[third..2 * third], &mu[2 * third..]);
        println!("{tag}: μ^A's z^A·g_r term visible at {seen:.1e} bars");
        assert!(
            seen > 10.0,
            "{tag}: μ^A with its z^A·g_r term dropped misses it by no ten bars"
        );
    }
}

/// Check (c), G, the solve from the committed arrays, and the guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_dynamic_operator_is_the_hessian_and_the_solve_holds() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let manifest = Manifest::read(SET);
    let record = &manifest.doc["record"];
    let p = point();
    let d = operator(&p);
    let vs = directions(&d.dense);
    symmetry("sa", &d.dense, &vs);
    quadratics(&d.dense, &vs, &numbers(&record["check_c"]["difference"]));
    gradients(&d, &vs, &numbers(&record["check_g"]["difference"]));
    let phi = phi(&p);
    let mut guard = BTreeMap::new();
    for (_, tag) in SCHEMES {
        let (s, mu) = solved(&p, &d, &committed(PREFIX, tag), &phi);
        residuals(tag, &s);
        guard.insert(tag.to_owned(), guard_of(&d, &vs, &s, &mu));
    }
    let moved = manifest.hold(&guard, &BARS);
    println!("the guard moved {moved:.2e}");
}

/// The generator: the operators, check (c)'s and G's differences, each
/// contraction's solve, first line and μ^A, checked, into the arrays and
/// `qd_dynamic_responses.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(clippy::too_many_lines, reason = "the checks, then the files")]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let p = point();
    let d = operator(&p);
    let vs = directions(&d.dense);
    let skew = symmetry("sa", &d.dense, &vs);
    let nr = p.weights.len();
    // The five-point second (`second`) or first central difference at t
    // of `e` at t·(−2, −1, 0, 1, 2).
    let stencil = |e: &[f64], t: f64, second: bool| -> f64 {
        if second {
            (-e[0] + 16.0 * e[1] - 30.0 * e[2] + 16.0 * e[3] - e[4]) / (12.0 * t * t)
        } else {
            (e[0] - 8.0 * e[1] + 8.0 * e[3] - e[4]) / (12.0 * t)
        }
    };

    // E_SA and each E_r at t (−2, −1, 0, 1, 2) along each direction, and
    // E_SA at 2t too.
    let n_param = lx::n_param(&p);
    let line = |t: f64| -> Vec<(Vec<f64>, f64)> {
        vs.iter()
            .flat_map(|a| {
                let mut v = a.clone();
                v.resize(n_param, 0.0);
                [-2.0, -1.0, 0.0, 1.0, 2.0].map(move |o| (v.clone(), o * t))
            })
            .collect()
    };
    let start = std::time::Instant::now();
    let sa = responses::e_rho(&p, &p.weights, &[line(T), line(2.0 * T)].concat());
    let half = sa.len() / 2;
    let roots: Vec<Vec<f64>> = (0..nr)
        .map(|r| {
            let mut mix = vec![0.0; nr];
            mix[r] = 1.0;
            responses::e_rho(&p, &mix, &line(T))
        })
        .collect();
    println!(
        "E_SA and each E_r along {} directions: {:.1} s",
        vs.len(),
        start.elapsed().as_secs_f64()
    );
    let second: Vec<[f64; 2]> = (0..vs.len())
        .map(|k| [(0, T), (half, 2.0 * T)].map(|(o, t)| stencil(&sa[o + 5 * k..][..5], t, true)))
        .collect();
    let want: Vec<f64> = second.iter().map(|d| d[0]).collect();
    quadratics(&d.dense, &vs, &want);
    let first: Vec<f64> = (0..vs.len())
        .flat_map(|k| (roots.iter()).map(move |e| stencil(&e[5 * k..5 * k + 5], T, false)))
        .collect();
    gradients(&d, &vs, &first);

    let phi = phi(&p);
    let mut files: Vec<_> = [
        "qd_dynamic_point.json",
        "qd_dynamic_b.json",
        "qd_dynamic_zc.json",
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
        let (s, mu) = solved(&p, &d, &c, &phi);
        residuals(tag, &s);
        let (from, from_bar) = responses::zcx_from_b(&p, (&c.b, &c.b_bar));
        let worst = first_line(tag, (&from, &from_bar), &c);
        let seen = visibility(&s.value, &s.bar);
        let mu_seen = mu_visibility(&mu.value, &mu.bar, &mu.dropped);
        println!(
            "{tag}: max |(Z, {{z_r}}, Θ)^A| {:.3e}, largest bar {:.2e}, visible at {seen:.1e} \
             bars; the first line at most {worst:.1e} of twice the bars; max |μ^A| {:.3e}, \
             largest bar {:.2e}, its z^A·g_r term visible at {mu_seen:.1e} bars",
            max_abs(&s.value),
            max_abs(&s.bar),
            max_abs(&mu.value),
            max_abs(&mu.bar)
        );
        assert!(
            seen > 10.0,
            "{tag}: no component of (Z, {{z_r}}, Θ)^A is ten bars clear"
        );
        let n3 = p.coordinates();
        let rows = d.dense.basis[0].len();
        let m2 = p.h_mo.len();
        for (file, shape, parts) in [
            (
                format!("{PREFIX}responses_zx_{tag}.npy"),
                vec![2, n3, rows],
                vec![&s.value, &s.bar],
            ),
            (
                format!("{PREFIX}responses_zcx_from_b_{tag}.npy"),
                vec![2, n3, m2],
                vec![&from, &from_bar],
            ),
            (
                format!("{PREFIX}responses_mu_{tag}.npy"),
                vec![3, n3, nr],
                vec![&mu.value, &mu.bar, &mu.dropped],
            ),
        ] {
            let at = nevpt2_cubic::path(&file);
            let data: Vec<f64> = parts.into_iter().flatten().copied().collect();
            fb_io::npy::write_npy_c(&at, &shape, &data).unwrap();
            println!("wrote {}", at.display());
            files.push(at);
        }
        guard.insert(tag.to_owned(), guard_of(&d, &vs, &s, &mu));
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
                "max_mu": max_abs(&mu.value),
                "max_mu_bar": max_abs(&mu.bar),
                "mu_term_visibility": mu_seen,
            }),
        );
    }
    record.insert(
        "operator".to_owned(),
        json!({
            "inverse_norm": d.dense.inverse_norm,
            "j_inverse_norm": d.inverse_norm,
            "asymmetry": d.dense.asymmetry,
            "symmetry_over_bar": skew,
            "basis": d.dense.basis.len(),
            "rows": d.dense.basis[0].len(),
        }),
    );
    record.insert(
        "check_c".to_owned(),
        json!({"directions": DIRECTIONS, "t": T, "difference": want, "at_2t": second.iter().map(|d| d[1]).collect::<Vec<f64>>()}),
    );
    record.insert(
        "check_g".to_owned(),
        json!({"directions": DIRECTIONS, "t": T, "difference": first}),
    );
    record.insert(
        "layout".to_owned(),
        json!({
            "zx": "[2][3 n_atom][n_cas]: value, then bar; kappa_nr in Pairs' order, each root's full layout, each rotating pair",
            "zcx_from_b": "[2][3 n_atom][n_mo²] as qd_dynamic_zcx",
            "mu": "[3][3 n_atom][roots]: value, bar, value with z^A·g_r dropped",
            "check_g": "[direction][root]",
            "guard": "inverse_norm, <a, A a> per direction, zx on three seeded weights, J's inverse_norm, mu on three seeded weights",
        }),
    );
    record.insert("weights".to_owned(), json!(WEIGHTS));
    Manifest::write(SET, &files, &guard, Value::Object(record));
}

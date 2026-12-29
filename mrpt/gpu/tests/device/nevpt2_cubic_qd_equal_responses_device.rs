//! `common::nevpt2_cubic::qd::responses` (tier 4; `docs/nevpt2_cubic.md`,
//! "The 2n+1 form", eqs. zx, zcx and zetax, "A QD state", "The bars"):
//! the NEVPT2 cubic harness's multiplier responses at the equal-weight QD
//! point, SC and PC, its set `qd_equal_responses`, by
//! `qd_unequal_responses`' operator check (c), solve, first line,
//! visibility and guard (`nevpt2_cubic_qd_unequal_responses_device.rs`'s
//! module doc) over `qd_equal_point.json`, `qd_equal_b.json` and
//! `qd_equal_zc.json`:
//!
//! - **No pair rotates**: A_SA's rows are (κ_nr, {ξ_r}) alone
//!   (`qd::responses::cas_rows`), the equal pairs' θ no row of it, so
//!   `qd_equal_responses_zx_<sc|pc>.npy` is (Z, {z_r})^A, `[2][3
//!   n_atom][n_cas]`.
//! - **ζ^A** (eq. zetax, `qd::responses::zeta_from_b`): from the
//!   committed b^A's θ rows, `qd_equal_responses_zetax_<sc|pc>.npy`, `[2][3
//!   n_atom][3]`, value then bar, the pairs r < s in order; its gradient
//!   Σ ζ^A_sr ∇⟨c_s|H|c_r⟩ in the right-hand side. The generator holds each
//!   pair's ∂⟨c_s|H|c_r⟩/∂θ_sr, the θ row of `qd::responses::pair_gradients`,
//!   to the denominator E_s − E_r within 1e-9 of it; ζ^A's largest
//!   is ten bars clear, there and in the fast case.
//!
//! Slow: `the_committed_qd_equal_responses_hold_and_the_guard_fails_on_a_changed_input`
//! is its fast representative.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::common;
use crate::nevpt2_cubic_qd_unequal_responses_device::{BARS, operator, phi, quadratics, solved};
use crate::nevpt2_cubic_responses_device::{
    DIRECTIONS, SCHEMES, T, WEIGHTS, committed, directions, first_line, guarded, numbers,
    residuals, symmetry, the_committed_responses_hold_and_the_guard_fails_on_a_changed_input_of,
    visibility,
};

use common::fd;
use common::nevpt2_cubic::qd::lx;
use common::nevpt2_cubic::qd::point::Point;
use common::nevpt2_cubic::qd::responses;
use common::nevpt2_cubic::{self, Manifest};
use fb_core::primitives::max_abs;

/// The set's files' prefix: the set is `qd_equal_responses`, its point's
/// `qd_equal_point`.
const PREFIX: &str = "qd_equal_";
const SET: &str = "qd_equal_responses";
/// eq. zetax's denominator against ∂⟨c_s|H|c_r⟩/∂θ_sr, relative: the two
/// are one quantity, E_s − E_r at the solve's 1e-12 gradient, by the
/// point's own energies and by L's pairs' share.
const DENOMINATOR: f64 = 1e-9;
/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::equal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

/// The committed arrays: the first line against z^c,A, (Z, {z_r}, Θ)^A
/// visible over its bar; the guard against a changed input.
#[test]
fn the_committed_qd_equal_responses_hold_and_the_guard_fails_on_a_changed_input() {
    the_committed_responses_hold_and_the_guard_fails_on_a_changed_input_of(PREFIX);
    for (_, tag) in SCHEMES {
        let at = nevpt2_cubic::path(&format!("{PREFIX}responses_zetax_{tag}.npy"));
        let shape = fb_io::npy::read_npy_shape(&at).unwrap();
        let mut v = vec![0.0; shape.iter().product()];
        fb_io::npy::read_npy_c_into(&at, &shape, &mut v).unwrap();
        let half = v.len() / 2;
        let seen = visibility(&v[..half], &v[half..]);
        println!("{tag}: ζ^A visible at {seen:.1e} bars");
        assert!(seen > 10.0, "{tag}: no component of ζ^A is ten bars clear");
    }
}

/// Each equal pair's ∂⟨c_s|H|c_r⟩/∂θ_sr against E_s − E_r (the module's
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
fn the_qd_equal_operator_is_the_hessian_and_the_solve_holds() {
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
/// `qd_equal_responses.json`.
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
    let mut files: Vec<_> = ["qd_equal_point.json", "qd_equal_b.json", "qd_equal_zc.json"]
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
                "max_zeta": max_abs(&zeta),
                "max_zeta_bar": max_abs(&zeta_bar),
                "zeta_visibility": zeta_seen,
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
            "zx": "[2][3 n_atom][n_cas]: value, then bar; kappa_nr in Pairs' order, each root's full layout (no pair rotates)",
            "zcx_from_b": "[2][3 n_atom][n_mo²] as qd_equal_zcx",
            "zetax": "[2][3 n_atom][3]: value, then bar; the pairs r < s in order",
            "guard": "inverse_norm, <a, A a> per direction, zx on three seeded weights",
        }),
    );
    record.insert(
        "denominator".to_owned(),
        json!({"bar": DENOMINATOR, "worst": denominator}),
    );
    record.insert("weights".to_owned(), json!(WEIGHTS));
    Manifest::write(SET, &files, &guard, Value::Object(record));
}

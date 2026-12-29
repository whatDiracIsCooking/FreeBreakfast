//! `common::nevpt2_cubic::responses` (tier 4; `docs/nevpt2_cubic.md`,
//! "The 2n+1 form", eqs. zx and zcx, "The residuals", "The bars"): the
//! NEVPT2 cubic harness's (Z, z)^A by a dense solve at the point's skew
//! water, SC and PC, and ‖A⁻¹‖.
//!
//! - **The operator is the Hessian of E_cas** (check (c)): A_cas is
//!   symmetric, ⟨a, A b⟩ against ⟨b, A a⟩ at two seeded unit vectors of
//!   the solve's space within 1e-10 of the larger of the two sums'
//!   largest term (the products' summation order); ⟨a, A a⟩ against the
//!   committed five-point second central difference of
//!   `water::Moved::lagrangian`'s E_cas along a (C e^{t K_a}, the root on
//!   the sphere, at t = [`T`]; `responses.json`'s `record.check_c`, the
//!   generator below) within 1e-7 of the largest term
//!   (`docs/nevpt2_hessian.md`, "The bars", first row).
//! - **The solve** (the generator, and the slow case again from the
//!   committed b^A and z^c,A): every coordinate's residual under 1e-12 of
//!   its right-hand side's norm. `responses_zx_<sc|pc>.npy`,
//!   `[2][3 n_atom][count + dim]` C order: (Z, z)^A over (κ_nr, c), the
//!   Z-vector's layout, then each column's error bar, ‖A⁻¹‖ times the
//!   right-hand side's bar and the residual (`responses::responses`).
//!   Under SC the cross-irrep κ_nr rows are zero, unsolved.
//! - **Eq. zcx's first line** (the fast case, on the committed arrays):
//!   `responses_zcx_from_b_<sc|pc>.npy`, `[2][3 n_atom][n_mo²]` as
//!   `zcx_<scheme>.npy`, against the zc set's z^c,A within twice the sum of
//!   both bars, every pair b^A holds (under SC the in-irrep ones: a
//!   cross-irrep row of b^A is zero with a zero bar).
//! - **Visibility**: some component of (Z, z)^A past ten times its bar.
//! - **The guard** (`responses.json`, `nevpt2_cubic::Manifest`): the
//!   digests of `point.json`, `b.json`, `zc.json`, their arrays and this
//!   set's; ‖A⁻¹‖, ⟨a, A a⟩ and (Z, z)^A on seeded weights within
//!   [`BARS`]. The fast case fails it on a changed `point.json`, `b.json`
//!   or `zc.json`, the message naming the command.
//!
//! Slow: `the_committed_responses_hold_and_the_guard_fails_on_a_changed_input`
//! is its fast representative.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::common;

use common::fd;
use common::nevpt2_cubic::point::{self, Case, Point, WATER};
use common::nevpt2_cubic::responses::{self, Dense, Solved};
use common::nevpt2_cubic::{self, Manifest, b};
use common::nevpt2_water::Contraction;
use fb_core::primitives::max_abs;

/// The set, its files' prefix: the water's set is `responses`, its point's
/// `point`.
const SET: &str = "responses";
const PREFIX: &str = "";
/// Check (c)'s directions' seeds, and the guard's weights'.
pub(crate) const DIRECTIONS: [u64; 2] = [52_730, 52_731];
pub(crate) const WEIGHTS: u64 = 52_732;
/// Check (c)'s step along a.
pub(crate) const T: f64 = 1.0 / 128.0;
/// ⟨a, A b⟩ against ⟨b, A a⟩, and ⟨a, A a⟩ against the difference, of
/// the largest term.
pub(crate) const SYMMETRY: f64 = 1e-10;
pub(crate) const BAR: f64 = 1e-7;
/// The solve's residual, of its right-hand side's norm.
pub(crate) const RESIDUAL: f64 = 1e-12;
/// The guard's bars by name: the point re-solved to |g| 1e-11 moves A by
/// about 1e-10, ‖A⁻¹‖ by ‖A⁻¹‖² of that, 4e-7 at ‖A⁻¹‖ 66, and (Z, z)^A
/// and ⟨a, A a⟩ by less.
const BARS: [(&str, f64); 2] = [("pc", 1e-6), ("sc", 1e-6)];
pub(crate) const SCHEMES: [(Contraction, &str); 2] =
    [(Contraction::Sc, "sc"), (Contraction::Pc, "pc")];

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// The committed `<prefix><file>`, its shape and its values in C order.
pub(crate) fn read(prefix: &str, file: &str) -> (Vec<usize>, Vec<f64>) {
    let at = nevpt2_cubic::path(&format!("{prefix}{file}"));
    let again = |e: &dyn std::fmt::Display| -> ! {
        panic!(
            "{}: {e}; write it with `{}`",
            at.display(),
            nevpt2_cubic::command(&format!("{prefix}{SET}"))
        )
    };
    let shape = fb_io::npy::read_npy_shape(&at).unwrap_or_else(|e| again(&e));
    let mut v = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(&at, &shape, &mut v).unwrap_or_else(|e| again(&e));
    (shape, v)
}

/// The committed b^A, z^c,A and their bars of `tag`.
pub(crate) struct Committed {
    pub(crate) b: Vec<f64>,
    pub(crate) b_bar: Vec<f64>,
    pub(crate) zcx: Vec<f64>,
    pub(crate) zcx_bar: Vec<f64>,
}

pub(crate) fn committed(prefix: &str, tag: &str) -> Committed {
    let (_, b) = read(prefix, &format!("b_{tag}.npy"));
    let (_, b_bar) = read(prefix, &format!("b_{tag}_error_bar.npy"));
    let (_, zcx) = read(prefix, &format!("zcx_{tag}.npy"));
    let half = zcx.len() / 2;
    Committed {
        b,
        b_bar,
        zcx: zcx[..half].to_vec(),
        zcx_bar: zcx[half..].to_vec(),
    }
}

/// `case`'s point and its dense operator, timed.
fn operator(case: &'static Case, contraction: Contraction) -> (Point, Dense) {
    let start = std::time::Instant::now();
    let got = responses::dense_operator(case, contraction);
    println!(
        "the {contraction:?} point and its {} products: {:.1} s",
        got.1.full.len().isqrt(),
        start.elapsed().as_secs_f64()
    );
    got
}

/// (Z, z)^A from the committed arrays, timed.
fn solved(p: &Point, dense: &Dense, c: &Committed) -> Solved {
    let start = std::time::Instant::now();
    let phi = responses::phi_gradient(p, &responses::pair_units(p));
    let got = responses::responses(p, dense, (&c.b, &c.b_bar), (&c.zcx, &c.zcx_bar), &phi);
    println!(
        "f_xᵀ over {} pairs and the solve: {:.1} s",
        phi.len(),
        start.elapsed().as_secs_f64()
    );
    got
}

/// Check (c)'s directions: seeded over the (κ_nr, c) rows, in the solve's
/// space (B Bᵀ v), unit.
pub(crate) fn directions(dense: &Dense) -> Vec<Vec<f64>> {
    let n = dense.basis[0].len();
    DIRECTIONS
        .map(|seed| {
            let v = dense.expand(&dense.reduce(&fd::direction(seed, n)));
            let norm = dot(&v, &v).sqrt();
            v.into_iter().map(|x| x / norm).collect()
        })
        .to_vec()
}

/// ⟨a, A a⟩ and its largest term.
pub(crate) fn quadratic(dense: &Dense, a: &[f64]) -> (f64, f64) {
    let aa = dense.apply(a);
    let terms: Vec<f64> = a.iter().zip(&aa).map(|(x, y)| x * y).collect();
    (terms.iter().sum(), max_abs(&terms))
}

/// Check (c)'s symmetry: the worst |⟨a, A b⟩ − ⟨b, A a⟩| over its bar.
pub(crate) fn symmetry(tag: &str, dense: &Dense, vs: &[Vec<f64>]) -> f64 {
    let (a, b) = (&vs[0], &vs[1]);
    let (ab, ba) = (dense.apply(b), dense.apply(a));
    let scale =
        |u: &[f64], w: &[f64]| max_abs(&u.iter().zip(w).map(|(x, y)| x * y).collect::<Vec<_>>());
    let bar = SYMMETRY * scale(a, &ab).max(scale(b, &ba));
    let off = (dot(a, &ab) - dot(b, &ba)).abs();
    println!(
        "{tag}: ⟨a, A b⟩ {:.12e}, ⟨b, A a⟩ {:.12e}, off {off:.2e} (bar {bar:.2e})",
        dot(a, &ab),
        dot(b, &ba)
    );
    assert!(
        off <= bar,
        "{tag}: A_cas is not symmetric: {off:e} past {bar:e}"
    );
    off / bar
}

/// The residuals under [`RESIDUAL`].
pub(crate) fn residuals(tag: &str, s: &Solved) {
    let worst = max_abs(&s.residual);
    println!(
        "{tag}: the solve's residual at most {worst:.2e} of the right-hand side, its part off the \
         basis at most {:.2e}, max |f_xᵀ z^c,A| {:.3e}",
        max_abs(&s.outside),
        s.phi_largest
    );
    assert!(
        worst <= RESIDUAL,
        "{tag}: the solve's residual is {worst:e}"
    );
}

/// The largest |value| over its bar.
pub(crate) fn visibility(value: &[f64], bar: &[f64]) -> f64 {
    (value.iter().zip(bar))
        .filter(|(_, e)| **e > 0.0)
        .fold(0.0_f64, |l, (v, e)| l.max(v.abs() / e))
}

/// Eq. zcx's first line against z^c,A: the worst |off| over twice the
/// sum of both bars, over the pairs `from`'s bar holds.
pub(crate) fn first_line(tag: &str, (from, from_bar): (&[f64], &[f64]), c: &Committed) -> f64 {
    let mut worst = 0.0_f64;
    for (k, (&v, &e)) in from.iter().zip(from_bar).enumerate() {
        if e == 0.0 {
            continue;
        }
        let bar = 2.0 * (e + c.zcx_bar[k]);
        let over = (v - c.zcx[k]).abs() / bar;
        assert!(
            over <= 1.0,
            "{tag}: component {k}: eq. zcx's first line {v:e} against z^c,A {:e}, past twice the \
             bars' sum {bar:e}",
            c.zcx[k]
        );
        worst = worst.max(over);
    }
    worst
}

/// The guard's values: ‖A⁻¹‖, ⟨a, A a⟩ along each direction and (Z, z)^A
/// on three seeded weights.
pub(crate) fn guarded(dense: &Dense, vs: &[Vec<f64>], s: &Solved) -> Vec<f64> {
    let mut v = vec![dense.inverse_norm];
    v.extend(vs.iter().map(|a| quadratic(dense, a).0));
    v.extend((0..3).map(|k| dot(&s.value, &fd::direction(WEIGHTS + k, s.value.len()))));
    v
}

/// The committed arrays: the first line against z^c,A, (Z, z)^A visible
/// over its bar; the guard against a changed input.
#[test]
fn the_committed_responses_hold_and_the_guard_fails_on_a_changed_input() {
    the_committed_responses_hold_and_the_guard_fails_on_a_changed_input_of(PREFIX);
}

/// The fast case's checks over the set `<prefix>responses`, whose inputs
/// are `<prefix>point.json`, `<prefix>b.json` and `<prefix>zc.json`.
///
/// # Panics
/// If a check fails.
pub(crate) fn the_committed_responses_hold_and_the_guard_fails_on_a_changed_input_of(prefix: &str) {
    let set = format!("{prefix}{SET}");
    let manifest = Manifest::read(&set);
    manifest.stale().unwrap();
    for (_, tag) in SCHEMES {
        let c = committed(prefix, tag);
        let (_, from) = read(prefix, &format!("responses_zcx_from_b_{tag}.npy"));
        let half = from.len() / 2;
        let worst = first_line(tag, (&from[..half], &from[half..]), &c);
        let (_, zx) = read(prefix, &format!("responses_zx_{tag}.npy"));
        let half = zx.len() / 2;
        let seen = visibility(&zx[..half], &zx[half..]);
        println!(
            "{tag}: the first line at most {worst:.1e} of twice the bars; (Z, z)^A visible at \
             {seen:.1e} bars"
        );
        assert!(
            seen > 10.0,
            "{tag}: no component of (Z, z)^A is ten bars clear"
        );
    }
    let command = nevpt2_cubic::command(&set);
    for input in ["point.json", "b.json", "zc.json"].map(|f| format!("{prefix}{f}")) {
        let mut doc = manifest.doc.clone();
        let key = (doc["inputs"].as_object().unwrap().keys())
            .find(|k| k.ends_with(&format!("nevpt2_cubic_point/{input}")))
            .unwrap_or_else(|| panic!("{input} is an input"))
            .clone();
        doc["inputs"][&key] = json!("0".repeat(64));
        let e = Manifest {
            set: set.clone(),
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

pub(crate) fn numbers(v: &Value) -> Vec<f64> {
    (v.as_array().expect("an array").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

/// Check (c), the solve from the committed arrays, and the guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_operator_is_the_hessian_and_the_solve_holds() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_operator_is_the_hessian_and_the_solve_holds_at(PREFIX, &WATER);
}

/// The slow case's checks over the set `<prefix>responses` at `case`'s
/// points.
///
/// # Panics
/// If a check fails.
pub(crate) fn the_operator_is_the_hessian_and_the_solve_holds_at(
    prefix: &str,
    case: &'static Case,
) {
    let manifest = Manifest::read(&format!("{prefix}{SET}"));
    let check = &manifest.doc["record"]["check_c"]["difference"];
    let mut guard = BTreeMap::new();
    for (contraction, tag) in SCHEMES {
        let (p, dense) = operator(case, contraction);
        let vs = directions(&dense);
        symmetry(tag, &dense, &vs);
        let want = numbers(&check[tag]);
        for (k, a) in vs.iter().enumerate() {
            let (got, term) = quadratic(&dense, a);
            let bar = BAR * term;
            println!(
                "{tag}: direction {}: ⟨a, A a⟩ {got:.10e}, the difference {:.10e}, off {:.2e} \
                 (bar {bar:.2e})",
                DIRECTIONS[k],
                want[k],
                (got - want[k]).abs()
            );
            assert!(
                (got - want[k]).abs() <= bar,
                "{tag}: ⟨a, A a⟩ along {} misses the difference by {:e}",
                DIRECTIONS[k],
                (got - want[k]).abs()
            );
        }
        let s = solved(&p, &dense, &committed(prefix, tag));
        residuals(tag, &s);
        guard.insert(tag.to_owned(), guarded(&dense, &vs, &s));
    }
    let moved = manifest.hold(&guard, &BARS);
    println!("the guard moved {moved:.2e}");
}

/// The generator: each scheme's operator, check (c)'s difference, the
/// solve and the first line, checked, into the arrays and `responses.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    generator::writes_the_difference_references(PREFIX, &WATER);
}

/// The generator cases' shared body, so the stencil stays in a generator.
pub(crate) mod generator {
    use super::{
        BAR, BTreeMap, Case, DIRECTIONS, Manifest, SCHEMES, SET, T, Value, WEIGHTS, b, committed,
        directions, first_line, guarded, json, max_abs, nevpt2_cubic, operator, point, quadratic,
        residuals, responses, solved, symmetry, visibility,
    };

    /// The generator over the set `<prefix>responses` at `case`'s points:
    /// each scheme's operator, check (c)'s difference, the solve and the
    /// first line, checked, into the arrays and `<prefix>responses.json`.
    ///
    /// # Panics
    /// If a check fails or a file cannot be written.
    #[expect(clippy::too_many_lines, reason = "the checks, then the files")]
    pub(crate) fn writes_the_difference_references(prefix: &str, case: &'static Case) {
        let mut files: Vec<_> = ["point.json", "b.json", "zc.json"]
            .map(|f| nevpt2_cubic::path(&format!("{prefix}{f}")))
            .to_vec();
        let mut guard = BTreeMap::new();
        let mut record = serde_json::Map::new();
        let mut check = serde_json::Map::new();
        for (contraction, tag) in SCHEMES {
            let (p, dense) = operator(case, contraction);
            let c = committed(prefix, tag);
            for file in [
                format!("{prefix}b_{tag}.npy"),
                format!("{prefix}b_{tag}_error_bar.npy"),
                format!("{prefix}zcx_{tag}.npy"),
            ] {
                files.push(nevpt2_cubic::path(&file));
            }
            let vs = directions(&dense);
            let skew = symmetry(tag, &dense, &vs);

            // ⟨a, A a⟩ against the five-point second difference of E_cas.
            let n_param = b::n_param(&p);
            let zeros = vec![0.0; p.coordinates()];
            let mut second = Vec::new();
            for (k, a) in vs.iter().enumerate() {
                let mut v = a.clone();
                v.resize(n_param, 0.0);
                let mut ladder = Vec::new();
                for t in [T, 2.0 * T] {
                    let moves: Vec<(Vec<f64>, f64)> = [-2.0, -1.0, 0.0, 1.0, 2.0]
                        .map(|o| (v.clone(), o * t))
                        .to_vec();
                    let at = b::evaluate(&[&p], (0.0, &zeros), point::PC_FLOOR, &moves);
                    let e: Vec<f64> = at[0].values.iter().map(|terms| terms[1]).collect();
                    // Stays: over (12 h) h, not `SECOND_5.accumulate`'s 12 h², other last bits.
                    ladder.push(
                        (-e[0] + 16.0 * e[1] - 30.0 * e[2] + 16.0 * e[3] - e[4]) / (12.0 * t * t),
                    );
                }
                let (got, term) = quadratic(&dense, a);
                let bar = BAR * term;
                println!(
                    "{tag}: direction {}: ⟨a, A a⟩ {got:.10e}, the difference {:.10e} at t, {:.10e} \
                 at 2t, off {:.2e} (bar {bar:.2e}, largest term {term:.3e})",
                    DIRECTIONS[k],
                    ladder[0],
                    ladder[1],
                    (got - ladder[0]).abs()
                );
                assert!(
                    (got - ladder[0]).abs() <= bar,
                    "{tag}: ⟨a, A a⟩ along {} misses the difference by {:e}",
                    DIRECTIONS[k],
                    (got - ladder[0]).abs()
                );
                second.push(ladder[0]);
            }
            check.insert(tag.to_owned(), json!(second));

            let s = solved(&p, &dense, &c);
            residuals(tag, &s);
            let (from, from_bar) = responses::zcx_from_b(&p, (&c.b, &c.b_bar));
            let worst = first_line(tag, (&from, &from_bar), &c);
            let seen = visibility(&s.value, &s.bar);
            println!(
                "{tag}: ‖A⁻¹‖ {:.4e}, asymmetry {:.2e} of max |A|, {} rows solved of {}; max \
             |(Z, z)^A| {:.3e}, largest bar {:.2e}, visible at {seen:.1e} bars; the first line at \
             most {worst:.1e} of twice the bars",
                dense.inverse_norm,
                dense.asymmetry,
                dense.basis.len(),
                dense.basis[0].len(),
                max_abs(&s.value),
                max_abs(&s.bar)
            );
            assert!(
                seen > 10.0,
                "{tag}: no component of (Z, z)^A is ten bars clear"
            );

            let n3 = p.coordinates();
            let rows = dense.basis[0].len();
            let m2 = p.h_mo.len();
            for (file, shape, halves) in [
                (
                    format!("{prefix}responses_zx_{tag}.npy"),
                    [2, n3, rows],
                    [&s.value, &s.bar],
                ),
                (
                    format!("{prefix}responses_zcx_from_b_{tag}.npy"),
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
                    "inverse_norm": dense.inverse_norm,
                    "asymmetry": dense.asymmetry,
                    "symmetry_over_bar": skew,
                    "basis": dense.basis.len(),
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
            "check_c".to_owned(),
            json!({"directions": DIRECTIONS, "t": T, "difference": check}),
        );
        record.insert(
        "layout".to_owned(),
        json!({
            "zx": "[2][3 n_atom][count + dim]: value, then bar; kappa_nr in Pairs' order, the root's full layout",
            "zcx_from_b": "[2][3 n_atom][n_mo²] as zcx",
            "guard": "inverse_norm, <a, A a> per direction, zx on three seeded weights",
        }),
    );
        record.insert("weights".to_owned(), json!(WEIGHTS));
        Manifest::write(
            &format!("{prefix}{SET}"),
            &files,
            &guard,
            Value::Object(record),
        );
    }
}

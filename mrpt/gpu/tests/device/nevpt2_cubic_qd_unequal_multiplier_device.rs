//! `common::nevpt2_cubic::qd::multiplier` (tier 4; `docs/nevpt2_cubic.md`,
//! "The 2n+1 form", eq. cubic's second sum, "A QD state", "The bars"): the
//! NEVPT2 cubic harness's multiplier term Σ_(AB|C) λ^C·D_AB g at the
//! unequal-weight QD point, SC and PC, its set `qd_unequal_multiplier`;
//! the one-root set's (`nevpt2_cubic_multiplier_device`) over term (i)'s
//! constraints.
//!
//! - **The array** (`qd_unequal_multiplier_<sc|pc>.npy`, the generator
//!   below): along the straight set's seeded directions and triples (full
//!   directions: the skew H₂CO is C₁) each triple (a, b, c)'s λ^c·D_ab g +
//!   λ^a·D_bc g + λ^b·D_ac g, λ^d = Σ_C d_C λ^C with (Z, {z_r}, Θ)^C from
//!   `qd_unequal_responses_zx_<sc|pc>.npy` and z^c,C from
//!   `qd_unequal_zcx_<sc|pc>.npy`, its g_cas share (Z·g_SA + the roots'
//!   and the pairs' rows) and its f share (⟨z^c, f^SA⟩) apart, in the
//!   one-root set's columns: each with its error bar, the Richardson bar
//!   plus the multipliers' bars, Σ_C |d_C| times each column's, through
//!   |R_ab g| row by row; beside them the sum's bar without the
//!   multipliers' (the difference's own), its ladder ratio and D(h),
//!   D(2h), D(4h). D_ab g is one array for both contractions, g being none
//!   of the contraction's.
//! - **The step**: h = 2⁻⁹ bohr ([`H`]), the one-root set's. No
//!   perturber's norm and no PC walk enters g, so neither SC's widths nor
//!   PC's dropped counts bound it.
//! - **The rows at the point** (the generator): ⟨λ, g⟩'s shares at R₀ at
//!   each contraction's own multipliers against L's Z·g_SA + CI + pairs
//!   terms and its ⟨z^c, f^SA⟩ (`Qd::terms`), within [`SAME`].
//! - **The ladder**: the sum's ratio within 4 ± a fifth wherever its
//!   spread is past ten times its rounding (the one-root's `settled`), or
//!   nothing is written; |R| over its bar and over the difference's own
//!   bar recorded, the visibilities. The fast case holds every row's term
//!   past ten times the difference's own bar.
//! - **The path is the CP path** (check (a), the generator): along each
//!   direction a, the Richardson first central difference of g along (a,
//!   x^a) at h and 2h, contracted with the contraction's own multipliers
//!   and with λ^a, each share zero within its spread plus 1.5 σ ‖λ‖₁ / h
//!   plus 1e-8 of the terms' largest (the one-root's `STATIONARY`); each
//!   direction's worst over its bar recorded.
//! - **The guard** (`qd_unequal_multiplier.json`, `nevpt2_cubic::Manifest`):
//!   the digests of `qd_unequal_point.json`, `qd_unequal_responses.json`,
//!   `qd_unequal_zc.json`, their arrays and this set's; g's blocks at R₀
//!   and at one corner (`qd::multiplier`, "The sets' guard"), which the
//!   slow case takes again, within `qd::multiplier::BARS`. The fast case
//!   fails it on a change of any one block and on a changed
//!   `qd_unequal_point.json` or `qd_unequal_responses.json`, the message
//!   naming the command.
//!   `writes_the_guard` writes it alone.
//!
//! Slow: `the_committed_qd_unequal_terms_hold_and_the_guard_fails_on_a_changed_input`
//! is its fast representative.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::HashMap;

use common::fd;
use common::nevpt2_cubic::multiplier::{Along, RUNGS, Second, Term, pairs};
use common::nevpt2_cubic::qd::multiplier::{self as qd_multiplier, BARS, as_multipliers};
use common::nevpt2_cubic::qd::point::{Point, Qd};
use common::nevpt2_cubic::qd::responses;
use common::nevpt2_cubic::qd::second::fails_on_a_changed_share;
use common::nevpt2_cubic::qd::straight::directions;
use common::nevpt2_cubic::straight::{SEEDS, TRIPLES};
use common::nevpt2_cubic::{self, Manifest, read_in};
use common::nevpt2_water::{Contraction, Multipliers};
use fb_core::testing::fd::extrapolated;
use serde_json::json;

use crate::common;
use crate::nevpt2_cubic_multiplier_device::{COLUMNS, SCHEMES, STATIONARY, row, settled};

/// The set.
const SET: &str = "qd_unequal_multiplier";
/// The step, bohr: 2⁻⁹.
pub(crate) const H: f64 = 1.0 / 512.0;
/// ⟨λ, g⟩'s shares at the point against L's terms, hartree: both near
/// zero there (the point is stationary), the same sums by another plan.
pub(crate) const SAME: f64 = 1e-10;

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::unequal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

pub(crate) fn tag(c: Contraction) -> &'static str {
    SCHEMES.iter().find(|s| s.0 == c).expect("a scheme").1
}

/// λ^d = Σ_C d_C λ^C and its bar Σ_C |d_C| bar^C over the committed
/// columns of `tag` ((Z, {z_r}, Θ)^C and z^c,C, each `[2][3 n_atom][rows]`,
/// value then bar).
fn along(p: &Point, tag: &str, d: &[f64]) -> Along {
    let zx = read_in(SET, &format!("qd_unequal_responses_zx_{tag}.npy")).1;
    let zcx = read_in(SET, &format!("qd_unequal_zcx_{tag}.npy")).1;
    let [count, len, pairs] = responses::cas_rows(p);
    let (n3, m2) = (p.coordinates(), p.h_mo.len());
    let combine = |from: &[f64], rows: usize, half: usize, abs: bool| {
        let mut out = vec![0.0; rows];
        for (x, w) in d.iter().enumerate() {
            let w = if abs { w.abs() } else { *w };
            let at = half * n3 * rows + x * rows;
            out.iter_mut()
                .zip(&from[at..at + rows])
                .for_each(|(o, v)| *o += w * v);
        }
        out
    };
    let cas = count + len + pairs;
    let (zx_value, zx_bar) = (combine(&zx, cas, 0, false), combine(&zx, cas, 1, true));
    Along {
        z_o: zx_value[..count].to_vec(),
        z_c: zx_value[count..].to_vec(),
        zc: combine(&zcx, m2, 0, false),
        bar: [
            zx_bar[..count].to_vec(),
            zx_bar[count..].to_vec(),
            combine(&zcx, m2, 1, true),
        ],
    }
}

/// Each triple's Σ_(AB|C) λ^C·D_AB g (the module's "The array").
pub(crate) fn triples(seconds: &HashMap<(usize, usize), Second>, along: &[Along]) -> Vec<Term> {
    let second = |i: usize, j: usize| &seconds[&(i.min(j), i.max(j))];
    (TRIPLES.iter())
        .map(|&[i, j, k]| {
            [(i, j, k), (j, k, i), (i, k, j)]
                .iter()
                .map(|&(a, b, c)| second(a, b).term(&along[c].value(), Some(&along[c].bar())))
                .fold(Term::default(), |s, t| s.plus(&t))
        })
        .collect()
}

/// The committed arrays: their shapes and every row's term past ten times
/// the difference's own bar; the guard against a changed block of g
/// (`qd::second::fails_on_a_changed_share`) and a changed input.
#[test]
fn the_committed_qd_unequal_terms_hold_and_the_guard_fails_on_a_changed_input() {
    let manifest = Manifest::read(SET);
    fails_on_a_changed_share(&manifest, &BARS);
    for (_, tag) in SCHEMES {
        let (shape, v) = read_in(SET, &format!("{SET}_{tag}.npy"));
        assert_eq!(shape, [TRIPLES.len(), COLUMNS.len()], "{tag}'s shape");
        let resolved = (v.chunks(COLUMNS.len()))
            .map(|r| r[0].abs() / r[2])
            .fold(f64::INFINITY, f64::min);
        assert!(
            resolved > 10.0,
            "{tag}: a triple's term is within ten of its difference's own bar"
        );
    }
    let command = nevpt2_cubic::command(SET);
    for input in ["qd_unequal_point.json", "qd_unequal_responses.json"] {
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

/// The guard: the point rebuilt and g's blocks at R₀ and at the corner
/// (`qd::multiplier::guard`) against the recorded ones.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_unequal_terms_hold_their_guard() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let manifest = Manifest::read(SET);
    let mut p = point();
    let dirs = directions(&p);
    let start = std::time::Instant::now();
    let guard = qd_multiplier::guard(&mut p, [&dirs[0], &dirs[1]], H);
    println!(
        "g at the guard's points: {:.1} s",
        start.elapsed().as_secs_f64()
    );
    let moved = manifest.hold(&guard, &BARS);
    println!("the guard moved {moved:.2e}");
}

/// The guard alone, over the committed arrays
/// (`qd::multiplier::write_guard`).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_guard() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let mut p = point();
    let dirs = directions(&p);
    let guard = qd_multiplier::guard(&mut p, [&dirs[0], &dirs[1]], H);
    qd_multiplier::write_guard(SET, &guard);
}

/// The path's first difference `g` contracted with each of `multipliers`,
/// within its bar (the module's "The path is the CP path"); the worst
/// over its bar.
pub(crate) fn stationary(
    g: &[nevpt2_cubic::multiplier::Constraint; 2],
    multipliers: (&Multipliers<'_>, &Multipliers<'_>),
    scale: f64,
    (t, a): (&str, usize),
) -> f64 {
    let sigma = g[0].rounding;
    let mut worst = 0.0_f64;
    for (name, l) in [("own", multipliers.0), ("lambda^a", multipliers.1)] {
        let v: Vec<[f64; 2]> = g.iter().map(|g| g.shares(l)).collect();
        let norm = (l.z_o.iter().chain(l.z_c).chain(l.zc))
            .map(|x| x.abs())
            .sum::<f64>();
        for share in [0, 1] {
            let (d1, d2) = (v[0][share], v[1][share]);
            // Two rungs, the bar |D(h) − D(2h)| plus the propagated terms: not fd's ladder.
            let r = extrapolated(d1, d2);
            let bar = (d1 - d2).abs() + 1.5 * sigma * norm / H + STATIONARY * scale;
            println!(
                "{t} direction {a} {name} share {share}: D_a ⟨λ, g⟩ {r:.3e} (D(h) {d1:.3e}, D(2h) \
                 {d2:.3e}), bar {bar:.2e}"
            );
            assert!(
                r.abs() <= bar,
                "{t}: along direction {a} the path's first difference of {name}'s share {share} is \
                 {r:e}, past {bar:e}"
            );
            worst = worst.max(r.abs() / bar);
        }
    }
    worst
}

/// The rows at the point against L's terms (the module's doc).
pub(crate) fn the_rows_are_the_terms(p: &Point, qd: &Qd, g: &nevpt2_cubic::multiplier::Constraint) {
    let own = qd_multiplier::own(p, qd);
    let [cas, f] = g.shares(&as_multipliers(&own));
    let want = [qd.terms[3] + qd.terms[4] + qd.terms[5], qd.terms[6]];
    println!(
        "{}: ⟨λ, g⟩ at the point {cas:e}, {f:e} against L's terms {want:?}",
        tag(qd.contraction)
    );
    for (got, want) in [cas, f].iter().zip(want) {
        assert!(
            (got - want).abs() <= SAME,
            "{}: ⟨λ, g⟩'s share {got:e} at the point is not L's {want:e}",
            tag(qd.contraction)
        );
    }
}

/// The generator: D_ab g once, each contraction's triples, refused off the
/// ratio or the path, into `qd_unequal_multiplier_<sc|pc>.npy`, and the
/// manifest into `qd_unequal_multiplier.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let start = std::time::Instant::now();
    let mut p = point();
    let dirs = directions(&p);
    let begun = std::time::Instant::now();
    let at = qd_multiplier::constraints_at(&p, &[vec![0.0; p.coordinates()]]);
    println!("g at the point: {:.1} s", begun.elapsed().as_secs_f64());
    for qd in &p.qd {
        the_rows_are_the_terms(&p, qd, &at[0]);
    }
    let mut seconds = HashMap::new();
    for (i, j) in pairs() {
        let begun = std::time::Instant::now();
        seconds.insert((i, j), qd_multiplier::second(&p, (&dirs[i], &dirs[j]), H));
        println!(
            "D_ab g along ({i}, {j}): {:.1} s",
            begun.elapsed().as_secs_f64()
        );
    }
    let firsts: Vec<_> = dirs
        .iter()
        .map(|d| qd_multiplier::first(&p, d, H))
        .collect();
    let mut files: Vec<_> = ([
        "qd_unequal_point.json",
        "qd_unequal_responses.json",
        "qd_unequal_zc.json",
    ]
    .iter())
    .map(|f| nevpt2_cubic::path(f))
    .collect();
    let mut record = serde_json::Map::new();
    for qd in &p.qd {
        let t = tag(qd.contraction);
        for file in [
            format!("qd_unequal_responses_zx_{t}.npy"),
            format!("qd_unequal_zcx_{t}.npy"),
        ] {
            files.push(nevpt2_cubic::path(&file));
        }
        let along: Vec<Along> = dirs.iter().map(|d| along(&p, t, d)).collect();
        let terms = triples(&seconds, &along);
        let (mut all, mut seen) = (Vec::new(), Vec::new());
        for (triple, term) in TRIPLES.iter().zip(&terms) {
            let r = row(term);
            println!(
                "{t} {triple:?}: Σ λ·D g {:.10e} ± {:.1e}, the difference's {:.1e} (g_cas {:.6e} ± \
                 {:.1e}, f {:.6e} ± {:.1e}), ratio {:.3}, visibility {:.1}, ladder {:?}",
                r[0],
                r[1],
                r[2],
                r[3],
                r[4],
                r[5],
                r[6],
                r[7],
                r[0].abs() / r[1],
                &r[8..]
            );
            assert!(
                settled(term),
                "{t} {triple:?}: the ladder's ratio is {}",
                r[7]
            );
            seen.push([r[0].abs() / r[1], r[0].abs() / r[2]]);
            all.extend(r);
        }
        let file = nevpt2_cubic::path(&format!("{SET}_{t}.npy"));
        fb_io::npy::write_npy_c(&file, &[TRIPLES.len(), COLUMNS.len()], &all).unwrap();
        println!("wrote {}", file.display());
        files.push(file);
        let scale = (all.chunks(COLUMNS.len())).fold(0.0_f64, |l, r| l.max(r[0].abs()));
        let own = qd_multiplier::own(&p, qd);
        let path: Vec<f64> = (firsts.iter().zip(&along).enumerate())
            .map(|(a, (g, l))| stationary(g, (&as_multipliers(&own), &l.value()), scale, (t, a)))
            .collect();
        record.insert(
            t.to_owned(),
            json!({"h": H, "visibility": seen, "path_over_bar": path}),
        );
    }
    record.insert(
        "layout".to_owned(),
        json!({
            "rows": "the straight set's triples",
            "columns": COLUMNS,
            "seeds": SEEDS,
            "triples": TRIPLES,
            "rungs": RUNGS,
            "guard": qd_multiplier::GUARD,
        }),
    );
    let guard = qd_multiplier::guard(&mut p, [&dirs[0], &dirs[1]], H);
    Manifest::write(SET, &files, &guard, serde_json::Value::Object(record));
    println!("the generator: {:.1} s", start.elapsed().as_secs_f64());
}

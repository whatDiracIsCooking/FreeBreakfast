//! `common::nevpt2_cubic::qd::third` (tier 4; `docs/nevpt2_cubic.md`,
//! "The 2n+1 form", "The one parametrization at third order", "A QD
//! state", "The bars"): L[W^P]'s third derivative at fixed multipliers
//! along the one parametrization at the unequal-weight QD point, each term
//! apart, SC and PC, its set `qd_unequal_third`.
//!
//! - **The array** (`qd_unequal_third_<sc|pc>.npy`, the generator below):
//!   along the straight set's seeded directions and triples (its `SEEDS`
//!   and `TRIPLES`, full directions: the skew H₂CO is C₁) each term's row
//!   R(h), its error bar |R(h) − R(2h)| + 1.375 σ / h³
//!   (`skeleton::Ladder`, σ `qd::third::rounding`), the ratio (D(2h) −
//!   D(4h)) / (D(h) − D(2h)) and D(h), D(2h), D(4h), `[3 triples][7
//!   terms][6]` C order, the terms in `qd::third::TERMS`' order.
//! - **The steps** ([`steps`]; the record's `h`, `[triple][term]` under
//!   each contraction): E^corr\[W^P\] and L under SC the largest 2⁻ⁿ, n ≥
//!   13, whose reach 4h is under w / 2 (`qd_unequal_b`'s `sc_step`), w
//!   the least √(2 N / N″) over every root's own SC norms along each line
//!   a corner of the triple lies on (`qd::b::least_width`;
//!   `docs/nevpt2_cubic.md`, "The bars", SC's near-null perturbers), the
//!   record carrying each triple's w; under PC [`H_PC`]. The CAS terms and
//!   ⟨z^c, f^SA⟩, which no perturber's norm enters, take [`H_CAS`], whose
//!   rounding bound on E_ρ's 114 Eh is what a smaller step multiplies by
//!   1 / h³, as far as PC's dropped counts allow.
//! - **Check (a)** (in the generator, its worst over its bar recorded):
//!   the path's first central difference of L along (d, x^d), d the first
//!   two directions, R(h) at L's step of the triple (a, a, b) against state
//!   P's QD-NEVPT2 nuclear gradient along d (`Qd::gradient`, the point's
//!   own), within its error bar |R(h) − R(2h)| + 1.5 σ / h and [`SOLVES`].
//! - **The ladder**: each row's ratio within 4 ± a fifth wherever its
//!   spread |D(h) − D(2h)| is past `skeleton::RESOLVED` times its rounding
//!   (1 + 1/8) σ / h³ (the third-difference rule, `docs/nevpt2_cubic.md`,
//!   "The bars"); |R| over the error bar is recorded, the visibility.
//! - **The guard** (`qd_unequal_third.json`, `nevpt2_cubic::Manifest`):
//!   `qd_unequal_point.json` by SHA-256 and L's terms at the point under
//!   SC and PC within [`GUARD`], which the slow case holds. The fast case
//!   holds the committed rows to their ladders and fails the guard on a
//!   changed `qd_unequal_point.json` or term.
//!
//! Slow: `the_qd_unequal_third_ladders_hold_and_the_guard_fails_on_a_changed_point`
//! is its fast representative.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::common;
use crate::nevpt2_cubic_qd_unequal_b_device::{DELTA, numbers, sc_step};
use crate::nevpt2_cubic_straight_device::name;
use common::fd;
use common::nevpt2_cubic::qd::b as qd_b;
use common::nevpt2_cubic::qd::point::{Point, Qd};
use common::nevpt2_cubic::qd::straight::directions;
use common::nevpt2_cubic::qd::third::{self, Corners, TERMS};
use common::nevpt2_cubic::skeleton::{self, Ladder, RUNGS};
use common::nevpt2_cubic::straight::{SEEDS, TRIPLES};
use common::nevpt2_cubic::{self, Manifest};
use common::nevpt2_water::Contraction;

/// The set.
const SET: &str = "qd_unequal_third";
/// PC's step on L and E^corr, bohr: 2⁻¹¹.
pub(crate) const H_PC: f64 = 1.0 / 2048.0;
/// The step of the terms no perturber's norm enters (E_ρ, Z·g_SA, the
/// roots' and the pairs' terms, ⟨z^c, f^SA⟩), bohr: 2⁻⁹, the one-root
/// set's, PC's dropped counts the point's at 4h along a + b + c.
pub(crate) const H_CAS: f64 = 1.0 / 512.0;
/// The ladder's ratio, 4 within a fifth.
const RATIO: (f64, f64) = (4.0, 0.8);
/// The gradient's own error beside the difference's, hartree/bohr: the
/// Lagrangian's solves.
pub(crate) const SOLVES: f64 = 1e-8;
/// L's terms at the point against the point's own, hartree: the same
/// evaluation by another plan.
pub(crate) const SAME: f64 = 1e-9;
/// The guard's bar on each term at the point, hartree: the point's
/// Lagrangian re-solved moves its multipliers by about 1e-10.
pub(crate) const GUARD: f64 = 1e-8;
/// A row's columns.
pub(crate) const COLUMNS: [&str; 6] = ["value", "error", "ratio", "d_h", "d_2h", "d_4h"];
/// The terms SC's near-null perturbers enter: L and E^corr.
pub(crate) const PERTURBED: [usize; 2] = [0, 2];

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::unequal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

/// The lines a triple's corners lie on, u = a ± b ± c (the corners being
/// ±s u), the coincident ones once.
pub(crate) fn corner_lines(dirs: [&[f64]; 3]) -> Vec<Vec<f64>> {
    let mut out: Vec<Vec<f64>> = Vec::new();
    for (sb, sc) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
        let u: Vec<f64> = (0..dirs[0].len())
            .map(|i| dirs[0][i] + sb * dirs[1][i] + sc * dirs[2][i])
            .collect();
        let minus: Vec<f64> = u.iter().map(|x| -x).collect();
        if !out.iter().any(|v| *v == u || *v == minus) {
            out.push(u);
        }
    }
    out
}

/// The least SC width over `lines`, in each line's own parameter s (R₀ +
/// s u).
pub(crate) fn least_width(p: &Point, lines: &[Vec<f64>]) -> f64 {
    let norms_at = |s: f64, u: &[f64]| {
        let (r, at) = qd_b::displaced(p, (s, u));
        qd_b::own_norms(p, &r, &[at])
            .pop()
            .expect("one input's norms")
    };
    let centre = norms_at(0.0, &lines[0]);
    (lines.iter())
        .map(|u| {
            let norms = [norms_at(-DELTA, u), centre.clone(), norms_at(DELTA, u)];
            qd_b::least_width(&norms, DELTA).0
        })
        .fold(f64::INFINITY, f64::min)
}

/// Each term's step along a triple under `c` (the module's "The steps"),
/// SC's least width over its corners' lines `w`.
fn steps(c: Contraction, w: f64) -> [f64; 7] {
    let mut out = [H_CAS; 7];
    for t in PERTURBED {
        out[t] = match c {
            Contraction::Pc => H_PC,
            Contraction::Sc => sc_step(w),
        };
    }
    out
}

/// A row: R(h), its error bar, the ratio and the ladder.
pub(crate) fn row(ladder: &Ladder) -> [f64; 6] {
    let (value, error) = ladder.richardson();
    let [d1, d2, d4] = ladder.d.clone().map(|d| d[0]);
    [value[0], error[0], (d2 - d4) / (d1 - d2), d1, d2, d4]
}

/// Whether a row's ratio holds where its spread resolves (the module's
/// "The ladder"), its rounding `sigma` at the step `h`.
pub(crate) fn settled(row: &[f64], sigma: f64, h: f64) -> bool {
    let resolved = (row[3] - row[4]).abs() > skeleton::RESOLVED * 1.125 * sigma / h.powi(3);
    !resolved || (row[2] - RATIO.0).abs() <= RATIO.1
}

/// The guard's names, `<term>_<sc|pc>`.
fn guard_name(term: &str, c: Contraction) -> String {
    format!("{term}_{}", name(c))
}

fn guard(p: &Point, at: &[[f64; 7]; 2]) -> BTreeMap<String, Vec<f64>> {
    let mut out = BTreeMap::new();
    for (qd, at) in p.qd.iter().zip(at) {
        for (t, v) in TERMS.iter().zip(at) {
            out.insert(guard_name(t, qd.contraction), vec![*v]);
        }
    }
    out
}

fn bars() -> Vec<(String, f64)> {
    ([Contraction::Sc, Contraction::Pc].iter())
        .flat_map(|c| TERMS.iter().map(|t| (guard_name(t, *c), GUARD)))
        .collect()
}

fn named(all: &[(String, f64)]) -> Vec<(&str, f64)> {
    all.iter().map(|(k, v)| (k.as_str(), *v)).collect()
}

/// L's terms at the point under each contraction, timed.
fn at_point(p: &Point) -> [[f64; 7]; 2] {
    let zero = vec![0.0; p.coordinates()];
    [0, 1].map(|k| {
        let start = std::time::Instant::now();
        let at = third::terms_at(p, &p.qd[k], &zero);
        println!(
            "{}: L's terms at the point {at:?} ({:.1} s)",
            name(p.qd[k].contraction),
            start.elapsed().as_secs_f64()
        );
        at
    })
}

/// Check (a): the first difference of L along each of the first two of
/// `dirs` at the step `h` against state P's gradient (the module's doc);
/// the worst over its bar.
pub(crate) fn the_first_difference_is_the_gradient(
    p: &Point,
    qd: &Qd,
    dirs: &[Vec<f64>; 3],
    (sigma, h): (f64, f64),
) -> f64 {
    let mut worst = 0.0_f64;
    for d in &dirs[..2] {
        let start = std::time::Instant::now();
        let [d1, d2, d4] = third::first(p, qd, d, h);
        let (r, bar) = fb_core::testing::fd::Ladder {
            d: [&[d1], &[d2], &[d4]],
            h,
            derivative: 1,
            sigma: &[sigma],
        }
        .richardson();
        let (r1, error) = (r[0], bar[0]);
        let want: f64 = qd.gradient.iter().zip(d).map(|(g, d)| g * d).sum();
        let off = (r1 - want).abs();
        println!(
            "{}: D_d L {r1:+.12e} ± {error:.1e} against the gradient {want:+.12e}, off {off:.1e} \
             ({:.1} s)",
            name(qd.contraction),
            start.elapsed().as_secs_f64()
        );
        assert!(
            off <= error + SOLVES,
            "{}: the path's first difference {r1:e} misses the gradient {want:e} by {off:e}, past \
             {:e}",
            name(qd.contraction),
            error + SOLVES
        );
        worst = worst.max(off / (error + SOLVES));
    }
    worst
}

/// The committed rows of `c`'s array, `[triple][term][column]` flat.
fn rows(c: Contraction) -> Vec<f64> {
    let at = nevpt2_cubic::path(&format!("{SET}_{}.npy", name(c)));
    let again = |e: &dyn std::fmt::Display| -> ! {
        panic!(
            "{}: {e}; write it with `{}`",
            at.display(),
            nevpt2_cubic::command(SET)
        )
    };
    let shape = fb_io::npy::read_npy_shape(&at).unwrap_or_else(|e| again(&e));
    assert_eq!(
        shape,
        [TRIPLES.len(), TERMS.len(), COLUMNS.len()],
        "{}'s shape",
        at.display()
    );
    let mut v = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(&at, &shape, &mut v).unwrap_or_else(|e| again(&e));
    v
}

/// The guard's committed values.
pub(crate) fn recorded(manifest: &Manifest) -> BTreeMap<String, Vec<f64>> {
    (manifest.doc["guard"].as_object().unwrap().iter())
        .map(|(k, v)| (k.clone(), numbers(v)))
        .collect()
}

/// L's terms at the point hold the guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_unequal_terms_at_the_point_hold_the_guard() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let manifest = Manifest::read(SET);
    let p = point();
    let at = at_point(&p);
    let moved = manifest.hold(&guard(&p, &at), &named(&bars()));
    println!("the guard moved {moved:.2e}");
}

/// The committed rows are their ladders' R, error and ratio, every
/// resolved row's ratio holds, and the guard fails on a changed
/// `qd_unequal_point.json` or term.
#[test]
fn the_qd_unequal_third_ladders_hold_and_the_guard_fails_on_a_changed_point() {
    let manifest = Manifest::read(SET);
    manifest.stale().unwrap();
    let record = &manifest.doc["record"];
    for c in [Contraction::Sc, Contraction::Pc] {
        let t = name(c);
        let v = rows(c);
        for (r, row) in v.chunks(COLUMNS.len()).enumerate() {
            let (triple, term) = (r / TERMS.len(), r % TERMS.len());
            let sigma = record["sigma"][t][term].as_f64().expect("a recorded σ");
            let h = record["h"][t][triple][term]
                .as_f64()
                .expect("a recorded step");
            let ladder = Ladder {
                h,
                d: [3, 4, 5].map(|k| vec![row[k]]),
                sigma,
            };
            let want = self::row(&ladder);
            for (k, column) in COLUMNS.iter().enumerate().take(3) {
                assert!(
                    (want[k] - row[k]).abs() <= 1e-12 * want[k].abs().max(1.0),
                    "{t} row {r}: the committed {column} {:e} is not its ladder's {:e}",
                    row[k],
                    want[k]
                );
            }
            assert!(
                settled(row, sigma, h),
                "{t} triple {triple} term {}: the ladder's ratio is {}",
                TERMS[term],
                row[2]
            );
        }
    }
    let got = recorded(&manifest);
    let bars = bars();
    assert_eq!(manifest.moved(&got, &named(&bars)), Ok(0.0));
    let command = nevpt2_cubic::command(SET);
    let mut changed = got.clone();
    changed.get_mut("l_sc").unwrap()[0] += 2.0 * GUARD;
    let e = manifest.moved(&changed, &named(&bars)).unwrap_err();
    assert!(
        e.contains(&command),
        "the term's message names the command: {e}"
    );
    let point = (manifest.doc["inputs"].as_object().unwrap().keys())
        .find(|k| k.ends_with("nevpt2_cubic_point/qd_unequal_point.json"))
        .expect("qd_unequal_point.json is an input")
        .clone();
    let mut doc = manifest.doc.clone();
    doc["inputs"][&point] = json!("0".repeat(64));
    let e = Manifest {
        set: SET.to_owned(),
        doc,
    }
    .stale()
    .unwrap_err();
    assert!(
        e.contains(&command) && e.contains(&point),
        "the digest's message names qd_unequal_point.json and the command: {e}"
    );
}

/// The generator: check (a), then each contraction's triples into
/// `qd_unequal_third_<sc|pc>.npy` and the manifest into
/// `qd_unequal_third.json`, refused off the ratio or check (a).
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "the generator's refusals, then its files and the manifest that records them"
)]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let start = std::time::Instant::now();
    let p = point();
    let at = at_point(&p);
    for (qd, at) in p.qd.iter().zip(&at) {
        for ((t, a), o) in TERMS.iter().zip(at).zip(qd.terms) {
            assert!(
                (a - o).abs() <= SAME,
                "{}: {t} at the point {a:e} is not the point's {o:e}",
                name(qd.contraction)
            );
        }
    }
    let dirs = directions(&p);
    let mut files = vec![nevpt2_cubic::path("qd_unequal_point.json")];
    let mut record: BTreeMap<&str, serde_json::Map<String, Value>> = BTreeMap::new();
    for (qd, at) in p.qd.iter().zip(&at) {
        let t = name(qd.contraction);
        let sigma = third::rounding(&p, qd, at);
        let (mut all, mut hs, mut ws, mut visible) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut check = None;
        for triple in TRIPLES {
            let [a, b, c] = triple.map(|k| &dirs[k][..]);
            let begun = std::time::Instant::now();
            let w = match qd.contraction {
                Contraction::Sc => least_width(&p, &corner_lines([a, b, c])),
                Contraction::Pc => f64::INFINITY,
            };
            let h = steps(qd.contraction, w);
            if triple == TRIPLES[1] {
                check = Some(the_first_difference_is_the_gradient(
                    &p,
                    qd,
                    &dirs,
                    (sigma[0], h[0]),
                ));
            }
            let mut corners = Corners::default();
            let mut thirds: Vec<third::Third> = Vec::new();
            for step in h {
                if !thirds.iter().any(|x| x.h == step) {
                    thirds.push(third::third(&p, qd, (a, b, c), step, &mut corners));
                }
            }
            for (term, tn) in TERMS.iter().enumerate() {
                let of = thirds.iter().find(|x| x.h == h[term]).expect("its step");
                let row = row(&of.ladder(term, sigma[term]));
                println!(
                    "{t} {triple:?} {tn} at h {:e}: {:+.10e} ± {:.1e}, ratio {:.3}, visibility \
                     {:.1}",
                    h[term],
                    row[0],
                    row[1],
                    row[2],
                    row[0].abs() / row[1]
                );
                assert!(
                    settled(&row, sigma[term], h[term]),
                    "{t} {triple:?} {tn}: the ladder's ratio is {}",
                    row[2]
                );
                visible.push(
                    json!({"triple": triple, "term": tn, "over_error": row[0].abs() / row[1]}),
                );
                all.extend(row);
            }
            println!(
                "{t} {triple:?} (w {w:.3e}): {} evaluations, {:.1} s",
                corners.len(),
                begun.elapsed().as_secs_f64()
            );
            hs.push(h);
            ws.push(if w.is_finite() { json!(w) } else { json!(null) });
        }
        let file = nevpt2_cubic::path(&format!("{SET}_{t}.npy"));
        fb_io::npy::write_npy_c(&file, &[TRIPLES.len(), TERMS.len(), COLUMNS.len()], &all).unwrap();
        println!("wrote {}", file.display());
        files.push(file);
        for (key, v) in [
            ("sigma", json!(sigma)),
            ("h", json!(hs)),
            ("sc_widths", json!(ws)),
            ("check_a_over_its_bar", json!(check)),
            ("visibility", json!(visible)),
        ] {
            record.entry(key).or_default().insert(t.to_owned(), v);
        }
    }
    let mut record = json!(record);
    for (key, v) in [
        ("rungs", json!(RUNGS)),
        ("terms", json!(TERMS)),
        ("seeds", json!(SEEDS)),
        ("triples", json!(TRIPLES)),
        ("columns", json!(COLUMNS)),
        (
            "files",
            json!([format!("{SET}_sc.npy"), format!("{SET}_pc.npy")]),
        ),
    ] {
        record[key] = v;
    }
    Manifest::write(SET, &files, &guard(&p, &at), record);
    println!("the generator: {:.1} s", start.elapsed().as_secs_f64());
}

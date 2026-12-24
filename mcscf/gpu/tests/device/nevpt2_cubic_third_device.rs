//! `common::nevpt2_cubic::third` (tier 4; `docs/nevpt2_cubic.md`, "The
//! 2n+1 form", "The one parametrization at third order", "The bars"): L's
//! third derivative at fixed multipliers along the one parametrization at
//! the harness's point, each term apart, SC and PC.
//!
//! - **The array** (`nevpt2_cubic_point/third_<sc|pc>.npy`, the generator
//!   below): along the straight set's directions and triples (its
//!   `directions` and `TRIPLES`: seeds 52270–52272, under SC in the
//!   molecule's plane, so x^d keeps the Cs symmetry and SC's E_corr is
//!   differentiable along it) each term's row R(h), its error bar
//!   |R(h) − R(2h)| + 1.375 σ / h³ (`skeleton::Ladder`, σ `third::rounding`),
//!   the ratio (D(2h) − D(4h)) / (D(h) − D(2h)) and D(h), D(2h), D(4h),
//!   `[3 triples][6 terms][6]` C order, the terms in `third::TERMS`' order.
//!   Under SC x^d's κ across the irreps (`b::cross_irrep`) is asserted
//!   zero, within [`SYMMETRIC`] of its largest.
//! - **The step**: h = 2⁻⁹ bohr ([`H`]), the multiplier set's.
//! - **Check (a)** ([`the_first_difference_is_the_gradient`], in the
//!   generator, its worst over its bar recorded): the path's first central
//!   difference of L along (d, x^d), d the first two directions, R(h)
//!   against the point's NEVPT2 nuclear gradient along d
//!   (`point_lagrangian`'s pass and sum, the point's own), within its error
//!   bar |R(h) − R(2h)| + 1.5 σ / h and [`SOLVES`].
//! - **The ladder**: each term above ten times its error bar has its ratio
//!   within 4 ± a fifth; |R| over the error bar is printed, the
//!   visibility.
//! - **The guard** (`third.json`, `nevpt2_cubic::Manifest`): the inputs'
//!   SHA-256s, `point.json` among them, and L's terms at the point under SC
//!   and PC within [`GUARD`], which the slow case holds. The fast case
//!   holds the committed arrays' rows to their ladders and fails the guard
//!   on a changed `point.json`.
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
use crate::nevpt2_cubic_straight_device::{TRIPLES, directions};

use common::fd;
use common::nevpt2_cubic::b;
use common::nevpt2_cubic::point::{Case, DOUBLET, Point, WATER};
use common::nevpt2_cubic::skeleton::{self, RUNGS};
use common::nevpt2_cubic::third::{self, TERMS};
use common::nevpt2_cubic::{self, Manifest};
use common::water::Contraction;

/// A set of L's third differences: its name, its case and its point's
/// files' prefix (`<prefix>point.json`), its evaluation
/// (`third::terms_at`, or along κ_nr alone `third::terms_at_nr` and
/// `third::terms_at_nr_own`), differenced by `third::third_by` and
/// `third::first_by`, and its ladder's first step, bohr.
pub(crate) struct Set {
    name: &'static str,
    case: &'static Case,
    prefix: &'static str,
    at: fn(&Point, &[f64]) -> [f64; 6],
    h: f64,
    /// Whether a row's ratio is checked where its spread is resolved
    /// (`skeleton::Ladder::ratios`' rule) rather than where its value is
    /// visible.
    resolved: bool,
}

/// The set (the module's doc).
pub(crate) const THIRD: Set = Set {
    name: "third",
    case: &WATER,
    prefix: "",
    at: third::terms_at,
    h: 1.0 / 512.0,
    resolved: false,
};

/// `third_nr`, the same along κ_nr alone in the global form
/// (`nevpt2_cubic_third_nr_device`).
pub(crate) const THIRD_NR: Set = Set {
    name: "third_nr",
    case: &WATER,
    prefix: "",
    at: third::terms_at_nr,
    h: 1.0 / 512.0,
    resolved: true,
};

/// `third_nr_own`, `third_nr`'s along κ_nr alone in the own frame
/// (`nevpt2_cubic_third_nr_device`).
pub(crate) const THIRD_NR_OWN: Set = Set {
    name: "third_nr_own",
    case: &WATER,
    prefix: "",
    at: third::terms_at_nr_own,
    h: 1.0 / 512.0,
    resolved: true,
};

/// `doublet_third`, the set at `point::DOUBLET`'s point
/// (`nevpt2_cubic_doublet_third_device`), at the water's step: at 2⁻⁸
/// SC's E_corr ladder leaves 4 (ratio 9.0, the near-null perturbers'
/// width, `docs/nevpt2_cubic.md`, "The bars"). Its rows are rounding-bound
/// where the terms cancel, so a ratio is checked where its spread
/// resolves.
pub(crate) const DOUBLET_THIRD: Set = Set {
    name: "doublet_third",
    case: &DOUBLET,
    prefix: "doublet_",
    at: third::terms_at,
    h: 1.0 / 512.0,
    resolved: true,
};
/// The ladder's ratio, 4 within a fifth, checked past ten error bars.
const RATIO: (f64, f64) = (4.0, 0.8);
const VISIBLE: f64 = 10.0;
/// The gradient's own error beside the difference's, hartree/bohr: the
/// Lagrangian's solves.
const SOLVES: f64 = 1e-8;
/// SC's κ across the irreps, of its largest: the tangents' 1e-10 solve.
const SYMMETRIC: f64 = 1e-9;
/// A set's terms at the point against the own frame's, relative to the
/// larger of the term and one hartree (Z·g is zero there): the same terms,
/// at K = 0 the same sums.
const SAME: f64 = 1e-12;
/// The guard's bar on each term at the point, hartree: two Lagrangian
/// solves' multipliers move about 1e-10.
const GUARD: f64 = 1e-8;
/// A row's columns.
const COLUMNS: [&str; 6] = ["value", "error", "ratio", "d_h", "d_2h", "d_4h"];
/// The contractions and their files' tags.
const TAGS: [(Contraction, &str); 2] = [(Contraction::Sc, "sc"), (Contraction::Pc, "pc")];

fn tag(c: Contraction) -> &'static str {
    TAGS.iter().find(|t| t.0 == c).expect("a tag").1
}

/// `case`'s two points, timed.
fn points(case: &'static Case) -> [Point; 2] {
    TAGS.map(|(contraction, _)| {
        let start = std::time::Instant::now();
        let p = Point::on(case, contraction, &[]).0;
        println!(
            "the {contraction:?} point: {:.1} s",
            start.elapsed().as_secs_f64()
        );
        p
    })
}

/// The guard's names, `<term>_<tag>`.
fn guard_name(term: &str, c: Contraction) -> String {
    format!("{term}_{}", tag(c))
}

/// L's terms at each point, timed.
fn at_points(set: &Set, points: &[Point; 2]) -> [[f64; 6]; 2] {
    let n3 = points[0].coordinates();
    [0, 1].map(|k| {
        let start = std::time::Instant::now();
        let at = (set.at)(&points[k], &vec![0.0; n3]);
        println!(
            "{:?}: L's terms at the point {at:?} ({:.1} s)",
            points[k].contraction,
            start.elapsed().as_secs_f64()
        );
        at
    })
}

fn guard(points: &[Point; 2], at: &[[f64; 6]; 2]) -> BTreeMap<String, Vec<f64>> {
    let mut out = BTreeMap::new();
    for (p, at) in points.iter().zip(at) {
        for (name, v) in TERMS.iter().zip(at) {
            out.insert(guard_name(name, p.contraction), vec![*v]);
        }
    }
    out
}

fn bars() -> Vec<(String, f64)> {
    (TAGS.iter())
        .flat_map(|(c, _)| TERMS.iter().map(|t| (guard_name(t, *c), GUARD)))
        .collect()
}

/// Under SC, x^d's largest κ across the irreps along each of `dirs`, of
/// its largest: zero where the directions keep the symmetry.
pub(crate) fn across_irreps(p: &Point, dirs: &[Vec<f64>; 3]) -> f64 {
    let cross = b::cross_irrep(p);
    let (m, dim) = (p.water.n_mo, p.root.len());
    let w = &p.water;
    let pairs =
        fb_mcscf::orbital_pairs::Pairs::new(m, w.n_core, w.n_act).expect("the point's pairs");
    let inactive = b::inactive_pairs(m, (w.n_core, w.n_act));
    let (mut across, mut largest) = (0.0_f64, 0.0_f64);
    for d in dirs {
        let k = p.along(d).kappa;
        for q in 0..m {
            for pp in q + 1..m {
                let row = (pairs.position(pp, q)).or_else(|| {
                    (inactive.iter().position(|&x| x == (pp, q))).map(|i| pairs.count() + dim + i)
                });
                let x = k[pp + m * q].abs();
                largest = largest.max(x);
                if row.is_some_and(|r| cross[r]) {
                    across = across.max(x);
                }
            }
        }
    }
    across / largest
}

/// Check (a): the first difference of L along each of the first two of
/// `dirs` against `p`'s gradient (the module's doc); the worst over its bar.
fn the_first_difference_is_the_gradient(
    set: &Set,
    p: &Point,
    dirs: &[Vec<f64>; 3],
    at: &[f64; 6],
) -> f64 {
    let sigma = third::rounding(p, at)[0];
    let mut worst = 0.0_f64;
    for d in &dirs[..2] {
        let start = std::time::Instant::now();
        let [d1, d2, d4] = third::first_by(p, d, set.h, set.at);
        let (r1, r2) = ((4.0 * d1 - d2) / 3.0, (4.0 * d2 - d4) / 3.0);
        let want: f64 = p.nuclear_gradient.iter().zip(d).map(|(g, d)| g * d).sum();
        let error = (r1 - r2).abs() + 1.5 * sigma / set.h;
        let off = (r1 - want).abs();
        println!(
            "{:?}: D_d L {r1:+.12e} ± {error:.1e} against the gradient {want:+.12e}, off \
             {off:.1e} ({:.1} s)",
            p.contraction,
            start.elapsed().as_secs_f64()
        );
        assert!(
            off <= error + SOLVES,
            "{:?}: the path's first difference {r1:e} misses the gradient {want:e} by {off:e}, \
             past {:e}",
            p.contraction,
            error + SOLVES
        );
        worst = worst.max(off / (error + SOLVES));
    }
    worst
}

/// A row's ratio check in `set` (the module's "The ladder"), its term's
/// rounding `sigma`: whether it is visible, and whether it holds where
/// it is checked, at a visible row or, in a resolved set, where the
/// spread D(h) − D(2h) is past `skeleton::RESOLVED` times its rounding
/// `(1 + 1/8) σ / h³`.
fn settled(set: &Set, row: &[f64], sigma: f64) -> (bool, bool) {
    let visible = row[0].abs() > VISIBLE * row[1];
    let checked = match set.resolved {
        false => visible,
        true => (row[3] - row[4]).abs() > skeleton::RESOLVED * 1.125 * sigma / set.h.powi(3),
    };
    (visible, !checked || (row[2] - RATIO.0).abs() <= RATIO.1)
}

/// The committed rows of `c`'s array in `set`, `[triple][term][column]`
/// flat.
pub(crate) fn rows(set: &Set, c: Contraction) -> Vec<f64> {
    let at = nevpt2_cubic::path(&format!("{}_{}.npy", set.name, tag(c)));
    let again = |e: &dyn std::fmt::Display| -> ! {
        panic!(
            "{}: {e}; write it with `{}`",
            at.display(),
            nevpt2_cubic::command(set.name)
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
fn recorded(manifest: &Manifest) -> BTreeMap<String, Vec<f64>> {
    (manifest.doc["guard"].as_object().unwrap().iter())
        .map(|(k, v)| {
            let v = (v.as_array().unwrap().iter())
                .map(|x| x.as_f64().unwrap())
                .collect();
            (k.clone(), v)
        })
        .collect()
}

/// L's terms at the two points hold the guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_terms_at_the_points_hold_the_guard() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_terms_at_the_points_hold_the_guard_of(&THIRD);
}

/// The slow case's checks over `set`.
pub(crate) fn the_terms_at_the_points_hold_the_guard_of(set: &Set) {
    let manifest = Manifest::read(set.name);
    let points = points(set.case);
    let at = at_points(set, &points);
    let bars = bars();
    let bars: Vec<(&str, f64)> = bars.iter().map(|(n, b)| (n.as_str(), *b)).collect();
    let moved = manifest.hold(&guard(&points, &at), &bars);
    println!("the guard moved {moved:.2e}");
}

/// The committed rows are their ladders' R, error and ratio, every visible
/// row's ratio holds, and the guard fails on a changed `point.json` or
/// term.
#[test]
fn the_committed_ladders_hold_and_the_guard_fails_on_a_changed_point() {
    the_committed_ladders_hold_and_the_guard_fails_on_a_changed_point_of(&THIRD);
}

/// The fast case's checks over `set`.
pub(crate) fn the_committed_ladders_hold_and_the_guard_fails_on_a_changed_point_of(set: &Set) {
    let manifest = Manifest::read(set.name);
    manifest.stale().unwrap();
    let sigma = &manifest.doc["record"]["sigma"];
    for (c, t) in TAGS {
        let v = rows(set, c);
        for (r, row) in v.chunks(COLUMNS.len()).enumerate() {
            let term = r % TERMS.len();
            let s = sigma[t][term].as_f64().expect("a recorded σ");
            let ladder = third::Third {
                h: set.h,
                d: [0, 1, 2].map(|k| {
                    let mut d = [0.0; 6];
                    d[term] = row[3 + k];
                    d
                }),
            }
            .ladder(term, s);
            let (value, error) = ladder.richardson();
            let ratio = (row[4] - row[5]) / (row[3] - row[4]);
            for (name, want, got) in [
                ("value", value[0], row[0]),
                ("error", error[0], row[1]),
                ("ratio", ratio, row[2]),
            ] {
                assert!(
                    (want - got).abs() <= 1e-12 * want.abs().max(1.0),
                    "{t} row {r}: the committed {name} {got:e} is not its ladder's {want:e}"
                );
            }
            let (_, holds) = settled(set, row, s);
            assert!(
                holds,
                "{t} triple {} term {}: the ladder's ratio is {}",
                r / TERMS.len(),
                TERMS[term],
                row[2]
            );
        }
    }
    let got = recorded(&manifest);
    let bars = bars();
    let bars: Vec<(&str, f64)> = bars.iter().map(|(n, b)| (n.as_str(), *b)).collect();
    assert_eq!(manifest.moved(&got, &bars), Ok(0.0));
    let command = nevpt2_cubic::command(set.name);
    let mut changed = got.clone();
    changed.get_mut("l_sc").unwrap()[0] += 2.0 * GUARD;
    let e = manifest.moved(&changed, &bars).unwrap_err();
    assert!(
        e.contains(&command),
        "the term's message names the command: {e}"
    );
    let point = (manifest.doc["inputs"].as_object().unwrap().keys())
        .find(|k| k.ends_with(&format!("nevpt2_cubic_point/{}point.json", set.prefix)))
        .expect("point.json is an input")
        .clone();
    let mut doc = manifest.doc.clone();
    doc["inputs"][&point] = json!("0".repeat(64));
    let e = Manifest {
        set: set.name.to_owned(),
        doc,
    }
    .stale()
    .unwrap_err();
    assert!(
        e.contains(&command) && e.contains(&point),
        "the digest's message names point.json and the command: {e}"
    );
}

/// The generator: check (a), then each contraction's triples into
/// `third_<sc|pc>.npy` and the manifest into `third.json`, refused off the
/// ratio.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    writes_the_difference_references_of(&THIRD);
}

/// The generator over `set`: as [`writes_the_difference_references`],
/// into `<set>_<sc|pc>.npy` and `<set>.json`, its terms at the point first
/// held to the own frame's (`third::terms_at`), the global form's being
/// those at K = 0.
pub(crate) fn writes_the_difference_references_of(set: &Set) {
    if !fd::writing() {
        return;
    }
    let start = std::time::Instant::now();
    let points = points(set.case);
    let at = at_points(set, &points);
    for (p, at) in points.iter().zip(&at) {
        let own = third::terms_at(p, &vec![0.0; p.coordinates()]);
        for ((name, a), o) in TERMS.iter().zip(at).zip(own) {
            assert!(
                (a - o).abs() <= SAME * o.abs().max(1.0),
                "{:?}: {name} at the point {a:e} is not the own frame's {o:e}",
                p.contraction
            );
        }
    }
    let mut files = vec![nevpt2_cubic::path(&format!("{}point.json", set.prefix))];
    let mut record_sigma = serde_json::Map::new();
    let mut record_check = serde_json::Map::new();
    let mut record_visible = serde_json::Map::new();
    for (p, at) in points.iter().zip(&at) {
        let t = tag(p.contraction);
        let dirs = directions(p);
        if p.contraction == Contraction::Sc {
            let across = across_irreps(p, &dirs);
            println!("SC's κ across the irreps: {across:.1e} of its largest");
            assert!(
                across <= SYMMETRIC,
                "SC's directions break the symmetry: {across:e}"
            );
        }
        let worst = the_first_difference_is_the_gradient(set, p, &dirs, at);
        record_check.insert(t.to_owned(), json!(worst));
        let sigma = third::rounding(p, at);
        let mut all = Vec::new();
        let mut visible = Vec::new();
        for triple in TRIPLES {
            let [a, b, c] = triple.map(|k| &dirs[k][..]);
            let begun = std::time::Instant::now();
            let third = third::third_by(p, (a, b, c), set.h, set.at);
            for (term, name) in TERMS.iter().enumerate() {
                let ladder = third.ladder(term, sigma[term]);
                let (value, error) = ladder.richardson();
                let [d1, d2, d4] = [0, 1, 2].map(|k| third.d[k][term]);
                let row = [value[0], error[0], (d2 - d4) / (d1 - d2), d1, d2, d4];
                let (seen, holds) = settled(set, &row, sigma[term]);
                println!(
                    "{t} {triple:?} {name}: {:+.10e} ± {:.1e}, ratio {:.3}, visibility {:.1}",
                    row[0],
                    row[1],
                    row[2],
                    row[0].abs() / row[1]
                );
                assert!(
                    holds,
                    "{t} {triple:?} {name}: the ladder's ratio is {}",
                    row[2]
                );
                visible.push(json!({"triple": triple, "term": name, "visible": seen,
                    "over_error": row[0].abs() / row[1]}));
                all.extend(row);
            }
            println!("{t} {triple:?}: {:.1} s", begun.elapsed().as_secs_f64());
        }
        let at_file = nevpt2_cubic::path(&format!("{}_{t}.npy", set.name));
        fb_io::npy::write_npy_c(&at_file, &[TRIPLES.len(), TERMS.len(), COLUMNS.len()], &all)
            .unwrap();
        println!("wrote {}", at_file.display());
        files.push(at_file);
        record_sigma.insert(t.to_owned(), json!(sigma));
        record_visible.insert(t.to_owned(), json!(visible));
    }
    let record = json!({
        "h": set.h,
        "rungs": RUNGS,
        "terms": TERMS,
        "triples": TRIPLES,
        "columns": COLUMNS,
        "sigma": record_sigma,
        "check_a_over_its_bar": record_check,
        "visibility": record_visible,
        "files": TAGS.map(|(_, t)| format!("{}_{t}.npy", set.name)),
    });
    Manifest::write(set.name, &files, &guard(&points, &at), record);
    println!("the generator: {:.1} s", start.elapsed().as_secs_f64());
}

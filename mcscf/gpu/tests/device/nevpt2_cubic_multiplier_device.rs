//! `common::nevpt2_cubic::multiplier` (tier 4; `docs/nevpt2_cubic.md`, "The
//! 2n+1 form", eq. cubic's second sum, "The bars"): the NEVPT2 cubic
//! harness's multiplier term Σ_(AB|C) λ^C·D_AB g at one root, SC and PC, at
//! the harness's point.
//!
//! - **The array** (`multiplier_<sc|pc>.npy`, the generator below): along
//!   the straight set's unit directions and triples
//!   (`nevpt2_cubic_straight_device`'s; under SC in the molecule's plane, so
//!   no κ has an a′–a″ part), each triple (a, b, c)'s
//!   λ^c·D_ab g + λ^a·D_bc g + λ^b·D_ac g, λ^d = Σ_C d_C λ^C with (Z, z)^C
//!   from `responses_zx_<scheme>.npy` and z^c,C from `zcx_<scheme>.npy`, and
//!   its g_cas share (Z·g_orb + z·g_ci) and f share (⟨z^c, f⟩) apart. Each
//!   with its error bar: the Richardson bar (`multiplier::Term::richardson`)
//!   plus the multipliers' bars, Σ_C |d_C| times each column's, through
//!   |R_ab g| row by row; beside them the sum's bar without the
//!   multipliers' (the difference's own), its ladder ratio and D(h),
//!   D(2h), D(4h) ([`COLUMNS`]).
//! - **The step** (`MULTIPLIER`'s `h`): h = 2⁻⁹ bohr under both contractions. The mixed
//!   second difference's rounding bound is σ / s² of g's (σ about 1e-12 a
//!   row), 5e-5 at 2⁻¹³ against terms of order 0.1; at 2⁻⁹ it is 2e-7 and
//!   the ladder still settles at 4 (κ_oo^A's 37 a bohr bends f's inactive
//!   blocks on a scale of 1/37 bohr, past 4h = 7.8e-3).
//! - **The ladder**: the sum's ratio within 4 ± a fifth wherever its
//!   spread is past ten times its rounding, or nothing is written; |R|
//!   over its bar and over the difference's own bar printed and recorded,
//!   the visibilities. The fast case holds every row's term past ten times
//!   the difference's own bar; the whole bar is the multipliers' at PC
//!   (`responses`' norm bound on (Z, z)^C), the visibility recorded.
//! - **The path is the CP path** (the generator, `multiplier::first`):
//!   along each direction a, the first central difference of g along
//!   (a, x^a) at h and 2h, Richardson's (4 D(h) − D(2h)) / 3, contracted
//!   with the point's own multipliers and with the array's λ^a: zero to
//!   its bar, the ladder's spread plus 1.5 σ / h, plus the CP columns' and
//!   the Lagrangian's residuals' share ([`STATIONARY`] of the terms'
//!   largest); each direction's worst over its bar recorded.
//! - **The guard** (`multiplier.json`, `nevpt2_cubic::Manifest`): the
//!   digests of `point.json`, `responses.json`, `zc.json`, their arrays and
//!   this set's; the point's own multiplier term λ·D_ab g along the first
//!   pair (0, 1) at the step's ladder, each share, within [`BARS`], which
//!   the slow case recomputes. The fast case fails the guard on a changed `point.json` or
//!   `responses.json`, the message naming the command.
//!
//! Slow: `the_committed_terms_hold_and_the_guard_fails_on_a_changed_input`
//! is its fast representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::{BTreeMap, HashMap};

use serde_json::json;

use crate::common;

use common::fd;
use common::nevpt2_cubic::multiplier::{self, Second, Term};
use common::nevpt2_cubic::point::{Case, DOUBLET, Point, WATER};
use common::nevpt2_cubic::responses;
use common::nevpt2_cubic::{self, Manifest};
use common::water::{Contraction, Multipliers};

use super::nevpt2_cubic_straight_device::{SEEDS, TRIPLES, directions};

/// A set of multiplier terms: its name, its case and its point's files'
/// prefix (`<prefix>point.json`, `<prefix>responses.json`,
/// `<prefix>zc.json` and their arrays), and its ladder's least step,
/// bohr, SC's and PC's.
pub(crate) struct Set {
    name: &'static str,
    case: &'static Case,
    prefix: &'static str,
    h: (f64, f64),
}

/// The set (the module's doc).
pub(crate) const MULTIPLIER: Set = Set {
    name: "multiplier",
    case: &WATER,
    prefix: "",
    h: (1.0 / 512.0, 1.0 / 512.0),
};

/// `doublet_multiplier`, the set at `point::DOUBLET`'s point
/// (`nevpt2_cubic_doublet_multiplier_device`), at the water's step: the
/// doublet's κ_oo is far smaller, and every ladder settles at 4.
pub(crate) const DOUBLET_MULTIPLIER: Set = Set {
    name: "doublet_multiplier",
    case: &DOUBLET,
    prefix: "doublet_",
    h: (1.0 / 512.0, 1.0 / 512.0),
};

impl Set {
    pub(crate) fn step(&self, c: Contraction) -> f64 {
        match c {
            Contraction::Sc => self.h.0,
            Contraction::Pc => self.h.1,
        }
    }
}
/// The ladder's ratio, 4 within a fifth.
pub(crate) const RATIO: (f64, f64) = (4.0, 0.8);
/// A row's columns.
pub(crate) const COLUMNS: [&str; 11] = [
    "value",
    "error",
    "difference_error",
    "cas",
    "cas_error",
    "f",
    "f_error",
    "ratio",
    "d_h",
    "d_2h",
    "d_4h",
];
/// The path's first difference, of the term's scale, past its own bar:
/// the CP columns' and the Z-vector's 1e-10 residuals through g's
/// Jacobian.
pub(crate) const STATIONARY: f64 = 1e-8;
/// The guard's bars by name: the point re-solved to |g| 1e-11 moves its
/// multipliers and the path by about 1e-10 of their size, the term by
/// less than its rounding over h².
pub(crate) const BARS: [(&str, f64); 2] = [("pc", 1e-6), ("sc", 1e-6)];
pub(crate) const SCHEMES: [(Contraction, &str); 2] =
    [(Contraction::Sc, "sc"), (Contraction::Pc, "pc")];

/// The water's step under `c` (the module's doc).
pub(crate) fn step(c: Contraction) -> f64 {
    MULTIPLIER.step(c)
}

/// The committed `file`, its shape and its values in C order.
pub(crate) fn read(file: &str) -> (Vec<usize>, Vec<f64>) {
    read_in(MULTIPLIER.name, file)
}

/// [`read`], a missing file's message naming `set`'s command.
pub(crate) fn read_in(set: &str, file: &str) -> (Vec<usize>, Vec<f64>) {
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

/// λ^d and its bar along the Cartesian direction `d`, owned.
pub(crate) struct Along {
    pub(crate) z_o: Vec<f64>,
    pub(crate) z_c: Vec<f64>,
    pub(crate) zc: Vec<f64>,
    pub(crate) bar: [Vec<f64>; 3],
}

impl Along {
    pub(crate) fn value(&self) -> Multipliers<'_> {
        Multipliers {
            z_o: &self.z_o,
            z_c: &self.z_c,
            zc: &self.zc,
        }
    }

    pub(crate) fn bar(&self) -> Multipliers<'_> {
        Multipliers {
            z_o: &self.bar[0],
            z_c: &self.bar[1],
            zc: &self.bar[2],
        }
    }
}

/// λ^C's committed columns of `tag` at the point of the files' `prefix`:
/// (Z, z)^C and z^c,C, each `[2][3 n_atom][rows]`, value then bar.
pub(crate) struct Columns {
    zx: Vec<f64>,
    zcx: Vec<f64>,
}

pub(crate) fn columns(prefix: &str, tag: &str) -> Columns {
    Columns {
        zx: read(&format!("{prefix}responses_zx_{tag}.npy")).1,
        zcx: read(&format!("{prefix}zcx_{tag}.npy")).1,
    }
}

impl Columns {
    /// λ^d = Σ_C d_C λ^C, its bar Σ_C |d_C| bar^C.
    pub(crate) fn along(&self, p: &Point, d: &[f64]) -> Along {
        let (count, dim) = responses::cas_rows(p);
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
        let (zx, zx_bar) = (
            combine(&self.zx, count + dim, 0, false),
            combine(&self.zx, count + dim, 1, true),
        );
        Along {
            z_o: zx[..count].to_vec(),
            z_c: zx[count..].to_vec(),
            zc: combine(&self.zcx, m2, 0, false),
            bar: [
                zx_bar[..count].to_vec(),
                zx_bar[count..].to_vec(),
                combine(&self.zcx, m2, 1, true),
            ],
        }
    }
}

/// The point's own multipliers.
fn own(p: &Point) -> Multipliers<'_> {
    let m = &p.multipliers;
    Multipliers {
        z_o: &m.z_o,
        z_c: &m.z_c,
        zc: &m.zc,
    }
}

/// `case`'s point under `c`, timed.
fn point(case: &'static Case, c: Contraction) -> Point {
    let start = std::time::Instant::now();
    let p = Point::on(case, c, &[]).0;
    println!("the {c:?} point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

/// The pairs the triples take, each once, as index pairs i ≤ j.
pub(crate) fn pairs() -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for [i, j, k] in TRIPLES {
        for pair in [(i, j), (j, k), (i, k)] {
            let pair = (pair.0.min(pair.1), pair.0.max(pair.1));
            if !out.contains(&pair) {
                out.push(pair);
            }
        }
    }
    out
}

/// Each triple's Σ_(AB|C) λ^C·D_AB g (the module's "The array").
fn triples(
    p: &Point,
    seconds: &HashMap<(usize, usize), Second>,
    dirs: &[Vec<f64>; 3],
    cols: &Columns,
) -> Vec<Term> {
    let along: Vec<Along> = dirs.iter().map(|d| cols.along(p, d)).collect();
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

/// Whether the sum's ladder settles at 4 within a fifth, or its spread is
/// under ten times its rounding (the module's "The ladder").
pub(crate) fn settled(t: &Term) -> bool {
    let (ratio, resolved) = t.ratio(2);
    !resolved || (ratio - RATIO.0).abs() <= RATIO.1
}

/// A term's row of [`COLUMNS`].
pub(crate) fn row(t: &Term) -> Vec<f64> {
    let (value, error) = t.richardson(2);
    let (cas, cas_error) = t.richardson(0);
    let (f, f_error) = t.richardson(1);
    let ladder = [0, 1, 2].map(|k| t.ladder[0][k] + t.ladder[1][k]);
    let difference = Term {
        propagated: [0.0; 2],
        ..*t
    };
    vec![
        value,
        error,
        difference.richardson(2).1,
        cas,
        cas_error,
        f,
        f_error,
        t.ratio(2).0,
        ladder[0],
        ladder[1],
        ladder[2],
    ]
}

/// The guard's values: the point's own term along (0, 1), each share's R.
pub(crate) fn guarded(t: &Term) -> Vec<f64> {
    vec![t.richardson(0).0, t.richardson(1).0]
}

/// The committed arrays: their shapes, every row's ladder settled and
/// some row visible past ten bars; the guard against a changed input.
#[test]
fn the_committed_terms_hold_and_the_guard_fails_on_a_changed_input() {
    the_committed_terms_hold_and_the_guard_fails_on_a_changed_input_of(&MULTIPLIER);
}

/// The fast case's checks over `set`.
pub(crate) fn the_committed_terms_hold_and_the_guard_fails_on_a_changed_input_of(set: &Set) {
    let manifest = Manifest::read(set.name);
    manifest.stale().unwrap();
    for (_, tag) in SCHEMES {
        let (shape, v) = read_in(set.name, &format!("{}_{tag}.npy", set.name));
        assert_eq!(shape, [TRIPLES.len(), COLUMNS.len()], "{tag}'s shape");
        let rows: Vec<&[f64]> = v.chunks(COLUMNS.len()).collect();
        let seen = rows
            .iter()
            .map(|r| r[0].abs() / r[1])
            .fold(0.0_f64, f64::max);
        let resolved = (rows.iter())
            .map(|r| r[0].abs() / r[2])
            .fold(f64::INFINITY, f64::min);
        println!(
            "{tag}: the terms visible at {seen:.1e} bars, the difference's alone at {resolved:.1e} \
             at least"
        );
        assert!(
            resolved > 10.0,
            "{tag}: a triple's term is within ten of its difference's own bar"
        );
    }
    let command = nevpt2_cubic::command(set.name);
    for input in ["point.json", "responses.json"] {
        let mut doc = manifest.doc.clone();
        let key = (doc["inputs"].as_object().unwrap().keys())
            .find(|k| k.ends_with(&format!("nevpt2_cubic_point/{}{input}", set.prefix)))
            .unwrap_or_else(|| panic!("{input} is an input"))
            .clone();
        doc["inputs"][&key] = json!("0".repeat(64));
        let e = Manifest {
            set: set.name.to_owned(),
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

/// The guard: the points rebuilt and the point's own term along (0, 1)
/// against the recorded one.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_terms_hold_their_guard() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_terms_hold_their_guard_of(&MULTIPLIER);
}

/// The slow case's checks over `set`.
pub(crate) fn the_terms_hold_their_guard_of(set: &Set) {
    let manifest = Manifest::read(set.name);
    let mut guard = BTreeMap::new();
    for (contraction, tag) in SCHEMES {
        let p = point(set.case, contraction);
        let dirs = directions(&p);
        let start = std::time::Instant::now();
        let h = set.step(contraction);
        let t = multiplier::multiplier_term(&p, (&dirs[0], &dirs[1]), &own(&p), h);
        println!(
            "{tag}: the guard's pair (0, 1): {:.1} s",
            start.elapsed().as_secs_f64()
        );
        guard.insert(tag.to_owned(), guarded(&t));
    }
    let moved = manifest.hold(&guard, &BARS);
    println!("the guard moved {moved:.2e}");
}

/// The path's first difference along `d` contracted with each of
/// `multipliers`, within its bar (the module's "The path is the CP path").
fn stationary(
    (p, h): (&Point, f64),
    d: &[f64],
    multipliers: (&Multipliers<'_>, &Multipliers<'_>),
    scale: f64,
    tag: &str,
    a: usize,
) -> f64 {
    let g = multiplier::first(p, d, h);
    let sigma = g[0].rounding;
    let mut worst = 0.0_f64;
    for (name, l) in [("own", multipliers.0), ("lambda^a", multipliers.1)] {
        let v: Vec<[f64; 2]> = g.iter().map(|g| g.shares(l)).collect();
        let norm = l
            .z_o
            .iter()
            .chain(l.z_c)
            .chain(l.zc)
            .map(|x| x.abs())
            .sum::<f64>();
        for share in [0, 1] {
            let (d1, d2) = (v[0][share], v[1][share]);
            let r = (4.0 * d1 - d2) / 3.0;
            let bar = (d1 - d2).abs() + 1.5 * sigma * norm / h + STATIONARY * scale;
            println!(
                "{tag} direction {a} {name} share {share}: D_a ⟨λ, g⟩ {r:.3e} (D(h) {d1:.3e}, \
                 D(2h) {d2:.3e}), bar {bar:.2e}"
            );
            assert!(
                r.abs() <= bar,
                "{tag}: along direction {a} the path's first difference of {name}'s share {share} \
                 is {r:e}, past {bar:e}"
            );
            worst = worst.max(r.abs() / bar);
        }
    }
    worst
}

/// The generator: each contraction's triples, refused off the ratio, into
/// `multiplier_<sc|pc>.npy`, and the manifest into `multiplier.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    writes_the_difference_references_of(&MULTIPLIER);
}

/// The generator over `set`: as [`writes_the_difference_references`],
/// into `<set>_<sc|pc>.npy` and `<set>.json`.
pub(crate) fn writes_the_difference_references_of(set: &Set) {
    if !fd::writing() {
        return;
    }
    let prefix = set.prefix;
    let mut files: Vec<_> = (["point.json", "responses.json", "zc.json"].iter())
        .map(|f| nevpt2_cubic::path(&format!("{prefix}{f}")))
        .collect();
    let mut guard = BTreeMap::new();
    let mut record = serde_json::Map::new();
    for (contraction, tag) in SCHEMES {
        let p = point(set.case, contraction);
        let h = set.step(contraction);
        for file in [
            format!("{prefix}responses_zx_{tag}.npy"),
            format!("{prefix}zcx_{tag}.npy"),
        ] {
            files.push(nevpt2_cubic::path(&file));
        }
        let dirs = directions(&p);
        let cols = columns(prefix, tag);
        let mut seconds = HashMap::new();
        for (i, j) in pairs() {
            let start = std::time::Instant::now();
            seconds.insert((i, j), multiplier::second(&p, (&dirs[i], &dirs[j]), h));
            println!(
                "{tag}: D_ab g along ({i}, {j}): {:.1} s",
                start.elapsed().as_secs_f64()
            );
        }
        let terms = triples(&p, &seconds, &dirs, &cols);
        let mut all = Vec::new();
        let mut seen = Vec::new();
        for (triple, t) in TRIPLES.iter().zip(&terms) {
            let r = row(t);
            println!(
                "{tag} {triple:?}: Σ λ·D g {:.10e} ± {:.1e}, the difference's {:.1e} (g_cas {:.6e} ± {:.1e}, f {:.6e} ± \
                 {:.1e}), ratio {:.3}, visibility {:.1}, ladder {:?}",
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
                settled(t),
                "{tag} {triple:?}: the ladder's ratio is {}",
                r[7]
            );
            seen.push([r[0].abs() / r[1], r[0].abs() / r[2]]);
            all.extend(r);
        }
        let at = nevpt2_cubic::path(&format!("{}_{tag}.npy", set.name));
        fb_io::npy::write_npy_c(&at, &[TRIPLES.len(), COLUMNS.len()], &all).unwrap();
        println!("wrote {}", at.display());
        files.push(at);
        let scale = (all.chunks(COLUMNS.len())).fold(0.0_f64, |l, r| l.max(r[0].abs()));
        let mut path = Vec::new();
        for (a, d) in dirs.iter().enumerate() {
            let along = cols.along(&p, d);
            path.push(stationary(
                (&p, h),
                d,
                (&own(&p), &along.value()),
                scale,
                tag,
                a,
            ));
        }
        guard.insert(
            tag.to_owned(),
            guarded(&seconds[&(0, 1)].term(&own(&p), None)),
        );
        record.insert(
            tag.to_owned(),
            json!({"h": h, "visibility": seen, "path_over_bar": path}),
        );
    }
    record.insert(
        "layout".to_owned(),
        json!({
            "rows": "the straight set's triples",
            "columns": COLUMNS,
            "seeds": SEEDS,
            "triples": TRIPLES,
            "rungs": multiplier::RUNGS,
            "guard": "the point's own multipliers along the pair (0, 1): g_cas's share, f's",
        }),
    );
    Manifest::write(set.name, &files, &guard, serde_json::Value::Object(record));
}

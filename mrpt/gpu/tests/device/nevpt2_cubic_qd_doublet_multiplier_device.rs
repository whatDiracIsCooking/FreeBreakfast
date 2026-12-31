//! `common::nevpt2_cubic::qd::multiplier` at the doublet (tier 4;
//! `docs/nevpt2_cubic.md`, "The 2n+1 form", eq. cubic's second sum, "A QD
//! state", "Open shells", "The bars"): the multiplier term Σ_(AB|C)
//! λ^C·D_AB g at the SA-3 of doublets' QD point, SC alone, its set
//! `qd_doublet_multiplier`, by `qd_equal_multiplier`'s array, rows at the
//! point, ladder, path, check (a) and guard
//! (`nevpt2_cubic_qd_equal_multiplier_device.rs`'s module doc), over
//! `qd_doublet_point.json`, `qd_doublet_responses.json` and
//! `qd_doublet_zc.json`:
//!
//! - **In the plane**: a, b and c the seeds' in-plane parts
//!   (`qd::b::in_plane`), λ^d from `qd_doublet_responses_{zx,zetax}_sc.npy`
//!   and `qd_doublet_zcx_sc.npy`, whose rows across the irreps are zero.
//! - **The step**: the largest 2⁻ⁿ, n ≥ 9, whose every corner R₀ ± 4h
//!   (a ± b) of the pairs D_ab g is taken along stays within 6.25e-3 bohr,
//!   the SA-3's reach; the record's `h` and `reach`.
//!
//! Slow: `the_committed_qd_doublet_terms_hold_and_the_guard_fails_on_a_changed_input`
//! is its fast representative.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::HashMap;

use common::fd;
use common::nevpt2_cubic::multiplier::{Along, RUNGS, Second, Term, pairs};
use common::nevpt2_cubic::qd::b::in_plane;
use common::nevpt2_cubic::qd::multiplier::{self as qd_multiplier, as_multipliers};
use common::nevpt2_cubic::qd::point::{Point, Qd};
use common::nevpt2_cubic::qd::responses;
use common::nevpt2_cubic::qd::second::fails_on_a_changed_share;
use common::nevpt2_cubic::straight::{SEEDS, TRIPLES};
use common::nevpt2_cubic::{self, Manifest, read_in};
use common::nevpt2_water::{Contraction, Multipliers};
use fb_core::testing::fd::extrapolated;
use serde_json::json;

use crate::common;
use crate::nevpt2_cubic_multiplier_device::{COLUMNS, STATIONARY, row, settled};

/// The set.
const SET: &str = "qd_doublet_multiplier";
/// The one contraction.
const TAG: &str = "sc";
/// The guard's bars by name, `qd::multiplier::BARS`' analysis at this point's
/// ‖A⁻¹‖ = 210 (`qd_doublet_responses.json`'s `inverse_norm`): the solves'
/// and the columns' 3e-11 leave the state off by 6.3e-9.
///
/// - `orbital`, `ci` and `pairs`: 3e-11 itself, and the 6.3e-9 through A's
///   change over the corner, within [`REACH`], under 0.05 Eh: 3.2e-10.
/// - `f`: 6.3e-9 times 2 ‖f^SA‖ = 42 Eh.
/// - `energy`: `qd_doublet_point`'s guard's.
const BARS: [(&str, f64); 5] = [
    ("ci", 4e-10),
    ("energy", 1e-9),
    ("f", 3e-7),
    ("orbital", 4e-10),
    ("pairs", 4e-10),
];
/// The reach past which the SA-3 nears another minimum, bohr.
const REACH: f64 = 6.25e-3;
/// The steps are 2⁻ⁿ from n = 9 down (the module's doc).
const FROM: i32 = 9;
/// ⟨λ, g⟩'s shares at the point against L's terms, hartree: both near
/// zero there (the point is stationary), the same sums by another plan.
const SAME: f64 = 1e-10;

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

/// SC's state, the set's one.
fn sc(p: &Point) -> &Qd {
    let qd = &p.qd[0];
    assert_eq!(qd.contraction, Contraction::Sc, "SC is the point's first");
    qd
}

/// The directions a, b and c: each seed's in-plane part.
fn directions(p: &Point) -> [Vec<f64>; 3] {
    SEEDS.map(|seed| in_plane(p, &fd::direction(seed, p.coordinates())))
}

/// The step (the module's "The step") and its farthest corner, bohr.
fn step(dirs: &[Vec<f64>; 3]) -> (f64, f64) {
    let far = (pairs().into_iter())
        .flat_map(|(i, j)| {
            [1.0, -1.0].map(|s| {
                (dirs[i].iter().zip(&dirs[j]))
                    .map(|(a, b)| (a + s * b).powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
        })
        .fold(0.0_f64, f64::max);
    let mut n = FROM;
    while RUNGS[2] * 2.0_f64.powi(-n) * far > REACH {
        n += 1;
    }
    let h = 2.0_f64.powi(-n);
    (h, RUNGS[2] * h * far)
}

/// λ^d = Σ_C d_C λ^C and its bar Σ_C |d_C| bar^C over the committed
/// columns of `tag` ((Z, {z_r})^C, ζ^C and z^c,C, each `[2][3
/// n_atom][rows]`, value then bar).
fn along(p: &Point, tag: &str, d: &[f64]) -> Along {
    let zx = read_in(SET, &format!("qd_doublet_responses_zx_{tag}.npy")).1;
    let zetax = read_in(SET, &format!("qd_doublet_responses_zetax_{tag}.npy")).1;
    let zcx = read_in(SET, &format!("qd_doublet_zcx_{tag}.npy")).1;
    let [count, len, rotating] = responses::cas_rows(p);
    assert_eq!(rotating, 0, "no pair rotates at equal weights");
    let pairs = p.qd[0].zeta.len();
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
    let cas = count + len;
    let mut z_c = combine(&zx, cas, 0, false).split_off(count);
    z_c.extend(combine(&zetax, pairs, 0, false));
    let mut z_c_bar = combine(&zx, cas, 1, true).split_off(count);
    z_c_bar.extend(combine(&zetax, pairs, 1, true));
    Along {
        z_o: combine(&zx, cas, 0, false)[..count].to_vec(),
        z_c,
        zc: combine(&zcx, m2, 0, false),
        bar: [
            combine(&zx, cas, 1, true)[..count].to_vec(),
            z_c_bar,
            combine(&zcx, m2, 1, true),
        ],
    }
}

/// Each triple's Σ_(AB|C) λ^C·D_AB g (`qd_unequal_multiplier`'s "The
/// array").
fn triples(seconds: &HashMap<(usize, usize), Second>, along: &[Along]) -> Vec<Term> {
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
fn the_committed_qd_doublet_terms_hold_and_the_guard_fails_on_a_changed_input() {
    let manifest = Manifest::read(SET);
    fails_on_a_changed_share(&manifest, &BARS);
    let (shape, v) = read_in(SET, &format!("{SET}_{TAG}.npy"));
    assert_eq!(shape, [TRIPLES.len(), COLUMNS.len()], "{TAG}'s shape");
    let resolved = (v.chunks(COLUMNS.len()))
        .map(|r| r[0].abs() / r[2])
        .fold(f64::INFINITY, f64::min);
    assert!(
        resolved > 10.0,
        "{TAG}: a triple's term is within ten of its difference's own bar"
    );
    let command = nevpt2_cubic::command(SET);
    for input in ["qd_doublet_point.json", "qd_doublet_responses.json"] {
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
fn the_qd_doublet_terms_hold_their_guard() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let manifest = Manifest::read(SET);
    let mut p = point();
    let dirs = directions(&p);
    let h = manifest.doc["record"][TAG]["h"]
        .as_f64()
        .expect("the recorded step");
    let start = std::time::Instant::now();
    let guard = qd_multiplier::guard(&mut p, [&dirs[0], &dirs[1]], h);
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
    let h = step(&dirs).0;
    let guard = qd_multiplier::guard(&mut p, [&dirs[0], &dirs[1]], h);
    qd_multiplier::write_guard(SET, &guard);
}

/// The path's first difference `g` contracted with each of `multipliers`,
/// within its bar (the module's "The path is the CP path"); the worst
/// over its bar.
fn stationary(
    g: &[nevpt2_cubic::multiplier::Constraint; 2],
    multipliers: (&Multipliers<'_>, &Multipliers<'_>),
    (scale, h): (f64, f64),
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
            let bar = (d1 - d2).abs() + 1.5 * sigma * norm / h + STATIONARY * scale;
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

/// The rows at the point against L's terms (`qd_unequal_multiplier`'s
/// "The rows at the point").
fn the_rows_are_the_terms(p: &Point, qd: &Qd, g: &nevpt2_cubic::multiplier::Constraint) {
    let own = qd_multiplier::own(p, qd);
    let [cas, f] = g.shares(&as_multipliers(&own));
    let want = [qd.terms[3] + qd.terms[4] + qd.terms[5], qd.terms[6]];
    println!("{TAG}: ⟨λ, g⟩ at the point {cas:e}, {f:e} against L's terms {want:?}");
    for (got, want) in [cas, f].iter().zip(want) {
        assert!(
            (got - want).abs() <= SAME,
            "{TAG}: ⟨λ, g⟩'s share {got:e} at the point is not L's {want:e}"
        );
    }
}

/// The generator: D_ab g once, each contraction's triples, refused off the
/// ratio or the path, into `qd_doublet_multiplier_sc.npy`, and the
/// manifest into `qd_doublet_multiplier.json`.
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
    let mut p = point();
    let dirs = directions(&p);
    let (h, reach) = step(&dirs);
    println!("h {h:e}, the farthest corner {reach:.3e} bohr");
    let begun = std::time::Instant::now();
    let at = qd_multiplier::constraints_at(&p, &[vec![0.0; p.coordinates()]]);
    println!("g at the point: {:.1} s", begun.elapsed().as_secs_f64());
    the_rows_are_the_terms(&p, sc(&p), &at[0]);
    let mut seconds = HashMap::new();
    for (i, j) in pairs() {
        let begun = std::time::Instant::now();
        seconds.insert((i, j), qd_multiplier::second(&p, (&dirs[i], &dirs[j]), h));
        println!(
            "D_ab g along ({i}, {j}): {:.1} s",
            begun.elapsed().as_secs_f64()
        );
    }
    let firsts: Vec<_> = dirs
        .iter()
        .map(|d| qd_multiplier::first(&p, d, h))
        .collect();
    let mut files: Vec<_> = ([
        "qd_doublet_point.json",
        "qd_doublet_responses.json",
        "qd_doublet_zc.json",
    ]
    .iter())
    .map(|f| nevpt2_cubic::path(f))
    .collect();
    let mut record = serde_json::Map::new();
    for qd in [sc(&p)] {
        let t = TAG;
        for file in [
            format!("qd_doublet_responses_zx_{t}.npy"),
            format!("qd_doublet_responses_zetax_{t}.npy"),
            format!("qd_doublet_zcx_{t}.npy"),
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
            .map(|(a, (g, l))| {
                stationary(g, (&as_multipliers(&own), &l.value()), (scale, h), (t, a))
            })
            .collect();
        record.insert(
            t.to_owned(),
            json!({"h": h, "reach": {"bar": REACH, "largest": reach}, "visibility": seen, "path_over_bar": path}),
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
    let guard = qd_multiplier::guard(&mut p, [&dirs[0], &dirs[1]], h);
    Manifest::write(SET, &files, &guard, serde_json::Value::Object(record));
    println!("the generator: {:.1} s", start.elapsed().as_secs_f64());
}

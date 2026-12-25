//! `fb_mcscf::nevpt2::cubic::qd_body::functional`'s N side at the
//! unequal-weight QD point (tier 4; `docs/nevpt2_cubic.md`, "A QD
//! state", "One root, assembled", "The bars"), SC and PC, along
//! `qd_unequal_total`'s rows (a, b, v) and (b, c, v), its set
//! `qd_unequal_invariant_n` over `qd_unequal_point.json`:
//!
//! - **The array** (the generator): k = 3 at N's adjoint
//!   (`qd::skeleton::Functionals::adjoint`) along each row, into
//!   `nevpt2_cubic_point/qd_unequal_invariant_n_adjoint_<sc|pc>.npy`,
//!   `[5][rows]` as `qd_unequal_skeleton`'s: R(h), its bar |R(h) − R(2h)|
//!   + 1.375 σ / h³, D(h), D(2h), D(4h).
//! - **The step**: each row's own, `qd::skeleton::Grid::balanced` at σ
//!   the adjoint's measured evaluation error (`Grid::adjoint_noise` along
//!   a, b, c and v at [`DELTA`], the largest of orders [`ORDERS`], which
//!   must agree within [`PLATEAU`]) and at most the longest step whose
//!   every corner R₀ ± 4h (a ± b ± v) stays within [`REACH`]. The record
//!   holds σ's table, each row's longest step, c, whether it resolved,
//!   and h.
//! - **Check (a)** (the slow case): `skeleton_second` + `rotation` +
//!   `product` (`nevpt2_cubic_qd_body_functional_device`'s probe)
//!   contracted along the row, plus the array's R, against the harness's
//!   `e_corr` + `phi`, `qd_unequal_total.json`'s ladders of the row,
//!   within twice their bars plus the array's. Each row prints its miss
//!   in bars, and beside it the stencil's relative miss of the rotation
//!   part and, under PC, ε / kept of the parts' largest through ‖a‖₁ ‖b‖₁
//!   ‖v‖₁, which the bar does not take.
//! - **The fast case**, on the committed arrays: R and its bar recomputed
//!   from the ladder are the committed ones, the ratio within 4 ± 0.8
//!   wherever a row's spread is resolved, and every bar at most
//!   [`TARGET`] unless its step is the longest the reach allows and the
//!   rounding there, 1.375 σ / h³, is itself past it, so that no step
//!   within the reach reaches the target; the guard
//!   (`nevpt2_cubic::Manifest`) fails on a changed `qd_unequal_point.json`.
//!   The slow case holds the adjoint at R₀
//!   within [`BARS`].
//!
//! Slow: `the_committed_n_adjoint_holds_and_the_guard_fails_on_a_changed_point`
//! is its fast representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;
use std::time::Instant;

use serde_json::{Value, json};

use crate::common;
use crate::nevpt2_cubic_qd_body_functional_device::{contract, probe, stacks};
use crate::nevpt2_cubic_qd_unequal_straight_device::directions;
use common::fd;
use common::nevpt2_cubic::qd::point::{CONTRACTIONS, Point};
use common::nevpt2_cubic::qd::skeleton::{Functionals, Grid, NOISE_POINTS};
use common::nevpt2_cubic::skeleton::{Ladder, RATIO, RESOLVED, RUNGS};
use common::nevpt2_cubic::straight::PAIRS;
use common::nevpt2_cubic::total::Reference;
use common::nevpt2_cubic::{self, Manifest, read_in};
use common::water::Contraction;

/// The set, the rows' set and the point's prefix.
const SET: &str = "qd_unequal_invariant_n";
const ROWS: &str = "qd_unequal_total";
const PREFIX: &str = "qd_unequal_";
/// The reach past which a corner is not taken, bohr: the doublet's, kept
/// here so the two points' steps answer one rule.
const REACH: f64 = 6.25e-3;
/// The noise's spacing along a line, bohr: f's fifth difference there is
/// about f⁽⁵⁾ δ⁵, far under the noise.
const DELTA: f64 = 1.0 / 16384.0;
/// The orders σ is read at, and how far apart they may lie.
const ORDERS: std::ops::RangeInclusive<usize> = 5..=7;
const PLATEAU: f64 = 2.0;
/// The bar the array's rows are to meet.
const TARGET: f64 = 1e-4;
/// The guard's bars: `qd_unequal_skeleton`'s on the adjoint.
const BARS: [(&str, f64); 2] = [("adjoint_pc", 1e-8), ("adjoint_sc", 1e-8)];

fn tag(c: Contraction) -> &'static str {
    match c {
        Contraction::Sc => "sc",
        Contraction::Pc => "pc",
    }
}

fn floats(v: &Value) -> Vec<f64> {
    (v.as_array().expect("an array").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

/// The point, timed.
fn point() -> Point {
    let start = Instant::now();
    let p = Point::unequal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

/// a, b, c and v under `c`, a, b and c the rows' set's directions and v
/// its v, each checked against `qd_unequal_total.json`'s record.
fn lines(p: &Point, c: Contraction) -> [Vec<f64>; 4] {
    let [a, b, x] = directions(p);
    let v = Reference::read_case(PREFIX, c).direction;
    let at = &Manifest::read(ROWS).doc["record"][tag(c)];
    let committed: Vec<Vec<f64>> = (at["directions"].as_array().expect("the directions").iter())
        .map(floats)
        .collect();
    let off = (committed
        .iter()
        .flatten()
        .zip([&a, &b, &x].into_iter().flatten()))
    .chain(floats(&at["v"]).iter().zip(&v))
    .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()));
    assert!(
        off <= 1e-15,
        "{c:?}: the rows' directions are off {ROWS}'s by {off:e}"
    );
    [a, b, x, v]
}

/// Row `r`'s triple over `lines`: `PAIRS[r]`, then v.
fn triple(lines: &[Vec<f64>; 4], r: usize) -> [&[f64]; 3] {
    let (i, j) = PAIRS[r];
    [&lines[i], &lines[j], &lines[3]]
}

/// The longest step whose every corner ±4h (a ± b ± c) of `t` stays within
/// [`REACH`].
fn largest(t: [&[f64]; 3]) -> f64 {
    let far = (0..8)
        .map(|s: i32| {
            let sign = |bit: i32| if s & bit == 0 { 1.0 } else { -1.0 };
            (0..t[0].len())
                .map(|x| (t[0][x] + sign(1) * t[1][x] + sign(2) * t[2][x]).powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .fold(0.0_f64, f64::max);
    REACH / (RUNGS[2] * far)
}

/// Contraction `k`'s σ: [`Grid::adjoint_noise`] along each line, the
/// largest over [`ORDERS`], refused off [`PLATEAU`]; and the table.
fn sigma(
    grid: &mut Grid<'_, '_>,
    k: usize,
    lines: &[Vec<f64>; 4],
) -> (f64, Vec<[f64; NOISE_POINTS]>) {
    let table: Vec<[f64; NOISE_POINTS]> = (lines.iter())
        .map(|u| grid.adjoint_noise(k, u, DELTA))
        .collect();
    for (u, orders) in table.iter().enumerate() {
        let at = &orders[ORDERS.start() - 1..*ORDERS.end()];
        let (lo, hi) = at
            .iter()
            .fold((f64::INFINITY, 0.0_f64), |(l, h), &x| (l.min(x), h.max(x)));
        let shown: Vec<String> = orders.iter().map(|x| format!("{x:.3e}")).collect();
        println!("contraction {k}, line {u}: σ by order {}", shown.join(" "));
        assert!(
            hi <= PLATEAU * lo,
            "contraction {k}, line {u}: the noise's orders {ORDERS:?} spread {lo:e} to {hi:e}, \
             past {PLATEAU}: f's smooth part has not died away at δ = {DELTA:e}"
        );
    }
    let s = (table.iter())
        .flat_map(|o| o[ORDERS.start() - 1..*ORDERS.end()].iter().copied())
        .fold(0.0_f64, f64::max);
    (s, table)
}

/// One row's committed ladder: `[5][rows]`'s column `row` at `h`, σ.
fn ladder(v: &[f64], rows: usize, row: usize, (h, sigma): (f64, f64)) -> Ladder {
    Ladder {
        h,
        d: [2, 3, 4].map(|i| vec![v[i * rows + row]]),
        sigma,
    }
}

/// The committed array: R and its bar recomputed from each row's ladder
/// are the committed ones, the ratio within the window where resolved,
/// every bar at most [`TARGET`] or its rounding floor past it; the guard
/// fails on a changed point.
#[test]
fn the_committed_n_adjoint_holds_and_the_guard_fails_on_a_changed_point() {
    let manifest = Manifest::read(SET);
    manifest.stale().unwrap();
    let record = &manifest.doc["record"];
    for c in CONTRACTIONS {
        let t = tag(c);
        let (shape, v) = read_in(SET, &format!("{SET}_adjoint_{t}.npy"));
        assert_eq!(shape, [5, PAIRS.len()], "{t}'s shape");
        let sigma = record[t]["sigma"].as_f64().expect("σ");
        for row in 0..PAIRS.len() {
            let h = record[t]["rows"][row]["h"].as_f64().expect("the row's h");
            let l = ladder(&v, PAIRS.len(), row, (h, sigma));
            let (r, bar) = l.richardson();
            let (want, want_bar) = (v[row], v[PAIRS.len() + row]);
            assert!(
                (r[0] == want || (r[0] - want).abs() <= 1e-15 * want.abs())
                    && (bar[0] - want_bar).abs() <= 1e-12 * want_bar,
                "{t} row {row}: R {} ± {} from the ladder, committed {want} ± {want_bar}",
                r[0],
                bar[0]
            );
            let (s1, s2) = (l.d[0][0] - l.d[1][0], l.d[1][0] - l.d[2][0]);
            if s1.abs() > RESOLVED * 1.125 * sigma / h.powi(3) {
                assert!(
                    (s2 / s1 - RATIO.0).abs() <= RATIO.1,
                    "{t} row {row}: the ladder's ratio is {}",
                    s2 / s1
                );
            }
            let longest = record[t]["rows"][row]["longest"]
                .as_f64()
                .expect("the row's longest step");
            let floor = 1.375 * sigma / longest.powi(3);
            assert!(
                want_bar <= TARGET || (h == longest && floor > TARGET),
                "{t} row {row}: the bar {want_bar:e} is past {TARGET:e}, and the rounding at \
                 the longest step {longest:e} is {floor:e}"
            );
        }
    }
    let mut doc = manifest.doc.clone();
    let key = (doc["inputs"].as_object().unwrap().keys())
        .find(|k| k.ends_with("nevpt2_cubic_point/qd_unequal_point.json"))
        .expect("the point is an input")
        .clone();
    doc["inputs"][&key] = json!("0".repeat(64));
    let e = Manifest {
        set: SET.to_owned(),
        doc,
    }
    .stale()
    .unwrap_err();
    assert!(
        e.contains(&nevpt2_cubic::command(SET)) && e.contains(&key),
        "the digest's message names the point and the command: {e}"
    );
}

/// The guard: each contraction's adjoint at R₀.
fn guarded(grid: &mut Grid<'_, '_>, n: usize) -> BTreeMap<String, Vec<f64>> {
    let at = grid.values(&vec![0.0; n]);
    (CONTRACTIONS.iter().enumerate())
        .map(|(k, &c)| (format!("adjoint_{}", tag(c)), vec![at[k]]))
        .collect()
}

/// The generator: σ, each row's step and ladder, refused off the ratio,
/// into `qd_unequal_invariant_n_adjoint_<sc|pc>.npy`, and the manifest.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(
    clippy::too_many_lines,
    reason = "each contraction's σ, then each row's step, ladder and record"
)]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let start = Instant::now();
    let p = point();
    let f = Functionals::new(&p);
    let mut grid = Grid::new(&f);
    let mut files = vec![
        nevpt2_cubic::path("qd_unequal_point.json"),
        common::nevpt2_cubic::total::reference_path("directional.json"),
    ];
    let mut record = serde_json::Map::new();
    for (k, c) in CONTRACTIONS.into_iter().enumerate() {
        let t = tag(c);
        let lines = lines(&p, c);
        let (sigma, table) = sigma(&mut grid, k, &lines);
        println!(
            "{t}: σ {sigma:.3e}, {} geometries, {:.1} s",
            grid.evaluations,
            start.elapsed().as_secs_f64()
        );
        let mut d: [Vec<f64>; 5] = Default::default();
        let mut rows = Vec::new();
        for row in 0..PAIRS.len() {
            let tr = triple(&lines, row);
            let longest = largest(tr);
            let b = grid.balanced(k, tr, sigma, longest);
            let l = &b.ladder;
            let (r, bar) = l.richardson();
            let [d1, d2, d4] = [0, 1, 2].map(|i| l.d[i][0]);
            let (s1, s2) = (d1 - d2, d2 - d4);
            let resolved = s1.abs() > RESOLVED * 1.125 * sigma / l.h.powi(3);
            let rounding = 1.375 * sigma / l.h.powi(3);
            println!(
                "{t} row {row}: h {:.4e} (longest {longest:.4e}, c {:.3e} resolved {}), R \
                 {:+.10e} ± {:.2e} (rounding {rounding:.2e}, spread {:.2e}), ratio {:.3} \
                 (resolved {resolved}), {:.1} s",
                l.h,
                b.c,
                b.resolved,
                r[0],
                bar[0],
                bar[0] - rounding,
                s2 / s1,
                start.elapsed().as_secs_f64()
            );
            assert!(
                !resolved || (s2 / s1 - RATIO.0).abs() <= RATIO.1,
                "{t} row {row}: the ladder's ratio is {}",
                s2 / s1
            );
            for (column, x) in d.iter_mut().zip([r[0], bar[0], d1, d2, d4]) {
                column.push(x);
            }
            let probe: Vec<f64> = (0..3).map(|i| b.probe.d[i][0]).collect();
            rows.push(json!({
                "h": l.h, "longest": longest, "c": b.c, "c_resolved": b.resolved,
                "probe": probe, "ratio": s2 / s1, "resolved": resolved,
                "rounding": rounding,
            }));
        }
        let all: Vec<f64> = d.concat();
        let file = nevpt2_cubic::path(&format!("{SET}_adjoint_{t}.npy"));
        fb_io::npy::write_npy_c(&file, &[5, PAIRS.len()], &all).unwrap();
        println!("wrote {}", file.display());
        files.push(file);
        record.insert(
            t.to_owned(),
            json!({"sigma": sigma, "noise": table, "rows": rows}),
        );
    }
    record.insert(
        "layout".to_owned(),
        json!({
            "rows": "qd_unequal_total's: PAIRS over the straight set's directions, then v",
            "pairs": PAIRS,
            "columns": ["value", "error", "d_h", "d_2h", "d_4h"],
            "rungs": RUNGS,
            "reach": REACH,
            "delta": DELTA,
            "orders": [ORDERS.start(), ORDERS.end()],
            "geometries": grid.evaluations,
            "seconds": start.elapsed().as_secs_f64(),
        }),
    );
    let guard = guarded(&mut grid, p.coordinates());
    Manifest::write(SET, &files, &guard, Value::Object(record));
    println!("the generator: {:.1} s", start.elapsed().as_secs_f64());
}

/// The harness's `e_corr` + `phi` along row `row` under `t`, and the sum
/// of their bars, from `qd_unequal_total.json`'s ladders.
fn harness(record: &Value, t: &str, row: usize) -> (f64, f64) {
    let ladders = record[t]["rows"][row]["ladders"]
        .as_array()
        .expect("the row's ladders");
    ["e_corr", "phi"].iter().fold((0.0, 0.0), |(v, e), name| {
        let at = (ladders.iter())
            .find(|l| l["term"] == *name)
            .unwrap_or_else(|| panic!("{t} row {row}: no {name} ladder"));
        let d = floats(&at["d"]);
        let l = Ladder {
            h: at["h"].as_f64().expect("h"),
            d: [0, 1, 2].map(|i| vec![d[i]]),
            sigma: at["sigma"].as_f64().expect("σ"),
        };
        let (r, b) = l.richardson();
        (v + r[0], e + b[0])
    })
}

/// Check (a) (the module's doc), SC and PC, and the guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(
    clippy::too_many_lines,
    reason = "the plan, then each row's sides, bar and report"
)]
fn the_n_side_meets_the_harnesss_e_corr_and_phi_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = Instant::now();
    let manifest = Manifest::read(SET);
    let p = point();
    {
        let f = Functionals::new(&p);
        let mut grid = Grid::new(&f);
        let moved = manifest.hold(&guarded(&mut grid, p.coordinates()), &BARS);
        println!("the guard moved {moved:.2e}");
    }
    let rows = Manifest::read(ROWS).doc["record"].clone();
    let tangents = stacks(&p);
    let one = |x: &[f64]| x.iter().map(|v| v.abs()).sum::<f64>();
    let largest = |t: &[f64]| t.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
    let mut past = Vec::new();
    for (qd, c) in p.qd.iter().zip(CONTRACTIONS) {
        let t = tag(c);
        let lines = lines(&p, c);
        let ([skeleton, rotation, product, _], stencil) = probe(&p, qd, PREFIX, &tangents);
        println!("{t}: the plan, {:.1} s", start.elapsed().as_secs_f64());
        let (_, k3) = read_in(SET, &format!("{SET}_adjoint_{t}.npy"));
        let kept = match c {
            Contraction::Sc => 0.0,
            Contraction::Pc => {
                let least = Reference::read_case(PREFIX, c)
                    .least_kept
                    .expect("PC's kept span");
                let parts = [&skeleton, &rotation, &product]
                    .iter()
                    .map(|x| largest(x))
                    .sum::<f64>();
                f64::EPSILON / least * parts
            }
        };
        for row in 0..PAIRS.len() {
            let tr = triple(&lines, row);
            let parts = [&skeleton, &rotation, &product].map(|x| contract(x, tr));
            let (adjoint, adjoint_bar) = (k3[row], k3[PAIRS.len() + row]);
            let mine = parts.iter().sum::<f64>() + adjoint;
            let (want, want_bar) = harness(&rows, t, row);
            let bar = 2.0 * want_bar + adjoint_bar;
            let miss = mine - want;
            let beside = stencil * parts[1].abs() + kept * one(tr[0]) * one(tr[1]) * one(tr[2]);
            println!(
                "{t} row {row}: the N side {mine:+.10e} (skeleton_second {:+.6e}, rotation \
                 {:+.6e}, product {:+.6e}, adjoint k3 {adjoint:+.10e} ± {adjoint_bar:.2e}) \
                 against e_corr + phi {want:+.10e} ± {want_bar:.2e}; miss {miss:+.3e}, {:.3} \
                 bars of {bar:.3e}; the stencil's and kept span's {beside:.2e} beside",
                parts[0],
                parts[1],
                parts[2],
                miss.abs() / bar,
            );
            if miss.abs() > bar {
                past.push(format!(
                    "{t} row {row}: the N side {mine:e} against e_corr + phi {want:e}, off \
                     {miss:e}, {:.2} bars of {bar:e}",
                    miss.abs() / bar
                ));
            }
        }
    }
    println!("done in {:.1} s", start.elapsed().as_secs_f64());
    assert!(past.is_empty(), "past their bars: {past:#?}");
}

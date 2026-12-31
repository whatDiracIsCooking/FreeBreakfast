//! The set `qd_unequal_invariant_n` and the check over it: N's side of
//! `fb_mrpt::nevpt2::cubic::qd_body::functional` at the unequal-weight QD
//! point along `qd_unequal_total`'s rows (a, b, v) and (b, c, v)
//! (`docs/nevpt2_cubic.md`, "A QD state", "The bars"). The set is
//! `nevpt2_cubic_qd_unequal_invariant_n_device`'s, which writes it; the
//! check is `nevpt2_cubic_qd_body_functional_device`'s, whose plan makes
//! the parts.
//!
//! - **The guard** ([`guard`]): the set's inputs unchanged and N's
//!   adjoint at R₀ within [`BARS`].
//! - **The lines** ([`lines`]): the rows' directions are
//!   `qd_unequal_total.json`'s within 1e-15.
//! - **The rows** ([`rows`]): `skeleton_second` + `rotation` + `product`
//!   contracted along the row, plus the array's k = 3, against the
//!   harness's `e_corr` + `phi`, `qd_unequal_total.json`'s ladders of the
//!   row, within twice their bars plus the array's. Each row prints its
//!   miss in bars, and beside it, under PC, ε / kept of the parts' largest
//!   through ‖a‖₁ ‖b‖₁ ‖v‖₁, which the bar does not take.

use std::collections::BTreeMap;

use serde_json::Value;

use super::super::skeleton::Ladder;
use super::super::straight::PAIRS;
use super::super::total::Reference;
use super::super::{Manifest, read_in};
use super::body_functional::contract;
use super::body_probe::tag;
use super::point::{CONTRACTIONS, Point};
use super::skeleton::{Functionals, Grid};
use super::straight::directions;
use crate::common::nevpt2_water::Contraction;

/// The set, the rows' set and the point's prefix.
pub(crate) const SET: &str = "qd_unequal_invariant_n";
const ROWS: &str = "qd_unequal_total";
pub(crate) const PREFIX: &str = "qd_unequal_";
/// The guard's bars: `qd_unequal_skeleton`'s on the adjoint.
const BARS: [(&str, f64); 2] = [("adjoint_pc", 1e-8), ("adjoint_sc", 1e-8)];

fn floats(v: &Value) -> Vec<f64> {
    (v.as_array().expect("an array").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

/// a, b, c and v under `c`, a, b and c the rows' set's directions and v
/// its v, each checked against `qd_unequal_total.json`'s record.
///
/// # Panics
/// If one is off the record's by more than 1e-15.
pub(crate) fn lines(p: &Point, c: Contraction) -> [Vec<f64>; 4] {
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
pub(crate) fn triple(lines: &[Vec<f64>; 4], r: usize) -> [&[f64]; 3] {
    let (i, j) = PAIRS[r];
    [&lines[i], &lines[j], &lines[3]]
}

/// The guard's values: each contraction's adjoint at R₀.
pub(crate) fn guarded(grid: &mut Grid<'_, '_>, n: usize) -> BTreeMap<String, Vec<f64>> {
    let at = grid.values(&vec![0.0; n]);
    (CONTRACTIONS.iter().enumerate())
        .map(|(k, &c)| (format!("adjoint_{}", tag(c)), vec![at[k]]))
        .collect()
}

/// The set's guard at `p` (the module's "The guard").
///
/// # Panics
/// `Manifest::hold`'s.
pub(crate) fn guard(p: &Point) {
    let f = Functionals::new(p);
    let mut grid = Grid::new(&f);
    let moved = Manifest::read(SET).hold(&guarded(&mut grid, p.coordinates()), &BARS);
    println!("{SET}: the guard moved {moved:.2e}");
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

/// The rows (the module's "The rows") of `parts`, `functional`'s
/// `skeleton_second`, `rotation` and `product` at `p` under `c`, `kept`
/// the contraction's ε / kept: each row past its bar, named.
///
/// # Panics
/// [`lines`]'.
pub(crate) fn rows(p: &Point, c: Contraction, parts: [&[f64]; 3], kept: f64) -> Vec<String> {
    let t = tag(c);
    let lines = lines(p, c);
    let record = Manifest::read(ROWS).doc["record"].clone();
    let (_, k3) = read_in(SET, &format!("{SET}_adjoint_{t}.npy"));
    let one = |x: &[f64]| x.iter().map(|v| v.abs()).sum::<f64>();
    let largest = |t: &[f64]| t.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
    let kept = kept * parts.iter().map(|x| largest(x)).sum::<f64>();
    let mut past = Vec::new();
    for row in 0..PAIRS.len() {
        let tr = triple(&lines, row);
        let along = parts.map(|x| contract(x, tr));
        let (adjoint, adjoint_bar) = (k3[row], k3[PAIRS.len() + row]);
        let mine = along.iter().sum::<f64>() + adjoint;
        let (want, want_bar) = harness(&record, t, row);
        let bar = 2.0 * want_bar + adjoint_bar;
        let miss = mine - want;
        let over = miss.abs() / bar;
        let beside = kept * one(tr[0]) * one(tr[1]) * one(tr[2]);
        println!(
            "{t} row {row}: the N side {mine:+.10e} (skeleton_second {:+.6e}, rotation {:+.6e}, \
             product {:+.6e}, adjoint k3 {adjoint:+.10e} ± {adjoint_bar:.2e}) against e_corr + \
             phi {want:+.10e} ± {want_bar:.2e}; miss {miss:+.3e}, {over:.3} bars of {bar:.3e}; \
             the kept span's {beside:.2e} beside",
            along[0], along[1], along[2],
        );
        if miss.abs() > bar {
            past.push(format!(
                "{t} row {row}: the N side {mine:e} against e_corr + phi {want:e}, off {miss:e}, \
                 {over:.2} bars of {bar:e}"
            ));
        }
    }
    past
}

//! `common::nevpt2_cubic::qd::third` (tier 4; `docs/nevpt2_cubic.md`,
//! "The 2n+1 form", "The one parametrization at third order", "A QD
//! state", "Dynamic weights", "The bars"): L[W^P]'s third derivative at
//! fixed multipliers along the one parametrization at the QD point at
//! dynamic weights, each term apart, SC and PC, its set
//! `qd_dynamic_third`, by `qd_unequal_third`'s array, steps, check (a),
//! ladder and guard (`nevpt2_cubic_qd_unequal_third_device.rs`'s module
//! doc), over `qd_dynamic_point.json`:
//!
//! - **Eight terms** (`qd::third::TERMS_DYNAMIC`): the fixed-weight seven,
//!   L with the weights' term, then the weights' term μ·(ω − w(E)), ω
//!   riding the path (`qd::third::terms_at_dynamic`), `[3 triples][8
//!   terms][6]` C order. The weights' term enters no perturber's norm, so
//!   it takes `H_CAS`; its rounding is `qd::third::rounding_dynamic`'s.
//! - **Check (a)**: L's first difference with the weights' term, against
//!   state P's QD-NEVPT2 nuclear gradient at the dynamic weights.
//!
//! Slow: `the_qd_dynamic_third_ladders_hold_and_the_guard_fails_on_a_changed_point`
//! is its fast representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::common;
use crate::nevpt2_cubic_qd_unequal_b_device::sc_step;
use crate::nevpt2_cubic_qd_unequal_straight_device::directions;
use crate::nevpt2_cubic_qd_unequal_third_device::{
    COLUMNS, GUARD, H_CAS, H_PC, PERTURBED, SAME, corner_lines, least_width, recorded, row,
    settled, the_first_difference_is_the_gradient,
};
use crate::nevpt2_cubic_straight_device::name;
use common::fd;
use common::nevpt2_cubic::qd::point::Point;
use common::nevpt2_cubic::qd::third::{self, Corners, TERMS_DYNAMIC as TERMS};
use common::nevpt2_cubic::skeleton::{Ladder, RUNGS};
use common::nevpt2_cubic::straight::{SEEDS, TRIPLES};
use common::nevpt2_cubic::{self, Manifest};
use common::nevpt2_water::Contraction;

/// The set.
const SET: &str = "qd_dynamic_third";

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::dynamic();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

/// Each term's step along a triple under `c` (`qd_unequal_third`'s "The
/// steps"), SC's least width over its corners' lines `w`.
fn steps(c: Contraction, w: f64) -> [f64; 8] {
    let mut out = [H_CAS; 8];
    for t in PERTURBED {
        out[t] = match c {
            Contraction::Pc => H_PC,
            Contraction::Sc => sc_step(w),
        };
    }
    out
}

/// The guard's names, `<term>_<sc|pc>`.
fn guard_name(term: &str, c: Contraction) -> String {
    format!("{term}_{}", name(c))
}

fn guard(p: &Point, at: &[[f64; 8]; 2]) -> BTreeMap<String, Vec<f64>> {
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
fn at_point(p: &Point) -> [[f64; 8]; 2] {
    let zero = vec![0.0; p.coordinates()];
    [0, 1].map(|k| {
        let start = std::time::Instant::now();
        let at = third::terms_at_dynamic(p, &p.qd[k], &zero);
        println!(
            "{}: L's terms at the point {at:?} ({:.1} s)",
            name(p.qd[k].contraction),
            start.elapsed().as_secs_f64()
        );
        at
    })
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

/// L's terms at the point hold the guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_dynamic_terms_at_the_point_hold_the_guard() {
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
/// `qd_dynamic_point.json` or term.
#[test]
fn the_qd_dynamic_third_ladders_hold_and_the_guard_fails_on_a_changed_point() {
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
    changed.get_mut("weights_sc").unwrap()[0] += 2.0 * GUARD;
    let e = manifest.moved(&changed, &named(&bars)).unwrap_err();
    assert!(
        e.contains(&command),
        "the term's message names the command: {e}"
    );
    let point = (manifest.doc["inputs"].as_object().unwrap().keys())
        .find(|k| k.ends_with("nevpt2_cubic_point/qd_dynamic_point.json"))
        .expect("qd_dynamic_point.json is an input")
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
        "the digest's message names qd_dynamic_point.json and the command: {e}"
    );
}

/// The generator: check (a), then each contraction's triples into
/// `qd_dynamic_third_<sc|pc>.npy` and the manifest into
/// `qd_dynamic_third.json`, refused off the ratio or check (a).
#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(clippy::too_many_lines, reason = "the checks, then the files")]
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
        assert!(
            at[7].abs() <= SAME,
            "{}: the weights' term at the point is {:e}",
            name(qd.contraction),
            at[7]
        );
    }
    let dirs = directions(&p);
    let mut files = vec![nevpt2_cubic::path("qd_dynamic_point.json")];
    let mut record: BTreeMap<&str, serde_json::Map<String, Value>> = BTreeMap::new();
    for (qd, at) in p.qd.iter().zip(&at) {
        let t = name(qd.contraction);
        let sigma = third::rounding_dynamic(&p, qd, at);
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
            let mut corners = Corners::<8>::default();
            let mut thirds: Vec<third::Third<8>> = Vec::new();
            for step in h {
                if !thirds.iter().any(|x| x.h == step) {
                    thirds.push(third::third_dynamic(&p, qd, (a, b, c), step, &mut corners));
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

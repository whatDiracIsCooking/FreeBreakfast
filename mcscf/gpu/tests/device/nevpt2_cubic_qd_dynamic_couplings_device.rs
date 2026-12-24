//! `common::nevpt2_cubic::qd::couplings` (tier 4; `docs/nevpt2_cubic.md`,
//! "A QD state", eqs. qd3 and hab, "Dynamic weights", "The bars"): the
//! NEVPT2 cubic harness's couplings at the QD point at dynamic weights (β
//! = 3), SC and PC, its set `qd_dynamic_couplings` over
//! `qd_dynamic_point.json`, by `nevpt2_cubic_qd_unequal_couplings_device`'s
//! arrays, steps, bars, checks and guard at this point: every re-solve at
//! its own dynamic weights w(E) (`couplings::at`, the weights following
//! R), check (a) against the pairs' dynamic Lagrangians' numerators
//! (`couplings::numerators`, `Tenants::qd_lagrangian_dynamic`) and state
//! P's dynamic QD-NEVPT2 gradient.
//!
//! - **The control** (the generator, after the shared one): h^AB_PQ's
//!   ladders again at each contraction's `h_second` with the weights held
//!   at R₀'s converged ones (`couplings::held`), into
//!   `qd_dynamic_couplings_control_<sc|pc>.npy` (the `_second_` layout),
//!   R(h) and its bar at the set's σ scaled by the held re-solves'
//!   largest ‖g_SA‖ over the following ones' where it is larger; the
//!   record's `control` holds, under each contraction, its step and the
//!   largest |R_held − R| over the sum of the two bars across the Q ≠ P
//!   elements, [`SEPARATION`] its acceptance (the weights' terms
//!   resolved), and `separated` whether it is past it.
//! - **The fast case** also reads the control back and holds its
//!   recorded separation, the miss a cubic with the weights' terms
//!   dropped is to show.
//!
//! Slow: `the_qd_dynamic_couplings_ladders_hold_and_the_guard_fails_on_a_changed_point`
//! is its fast representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::json;

use crate::common;
use crate::nevpt2_cubic_qd_unequal_couplings_device::{
    directions, generate, the_couplings_are_the_numerators,
    the_ladders_hold_and_the_guard_fails_on_a_changed_point,
};
use crate::nevpt2_cubic_straight_device::name;

use common::fd;
use common::nevpt2_cubic::qd::couplings::{self, Couplings, Geometry, PAIRS};
use common::nevpt2_cubic::qd::point::{CONTRACTIONS, Point};
use common::nevpt2_cubic::skeleton::RUNGS;
use common::nevpt2_cubic::{self, Manifest};
use common::water::Contraction;

/// The set's files' prefix: the set is `qd_dynamic_couplings`, its
/// point's `qd_dynamic_point`.
const PREFIX: &str = "qd_dynamic_";
/// The set.
const SET: &str = "qd_dynamic_couplings";
/// The control's least separation from h^AB_PQ, in the two bars' sum.
const SEPARATION: f64 = 10.0;

/// The record's floats at `key` under `record`.
fn floats(record: &serde_json::Value, key: &str) -> Vec<f64> {
    (record[key].as_array().expect("an array").iter())
        .map(|x| x.as_f64().expect("a float"))
        .collect()
}

/// One contraction's h^AB_PQ ladder `d` at step `h` and σ `sigma`: R(h)
/// and its bar.
fn second(d: &[Vec<f64>; 3], h: f64, sigma: &[f64]) -> couplings::Richardson {
    couplings::richardson(d, (h, 2), sigma).unwrap_or_else(|e| panic!("h^AB's {e}"))
}

/// The largest |a − b| / (bar_a + bar_b) over the Q ≠ P elements, P
/// `state`.
fn separation(a: &couplings::Richardson, b: &couplings::Richardson, state: usize) -> f64 {
    let n = a.value.len() / PAIRS.len();
    (0..a.value.len())
        .filter(|at| at % n != state)
        .map(|at| (a.value[at] - b.value[at]).abs() / (a.bar[at] + b.bar[at]))
        .fold(0.0, f64::max)
}

/// The committed ladder `<SET>_<order>_<c>.npy`, a rung each.
fn ladder(order: &str, c: Contraction) -> [Vec<f64>; 3] {
    let at = nevpt2_cubic::path(&format!("{SET}_{order}_{}.npy", name(c)));
    let shape = fb_io::npy::read_npy_shape(&at).unwrap_or_else(|e| {
        panic!(
            "{}: {e}; write it with `{}`",
            at.display(),
            nevpt2_cubic::command(SET)
        )
    });
    let mut all = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(&at, &shape, &mut all).unwrap();
    let per = all.len() / RUNGS.len();
    std::array::from_fn(|k| all[k * per..(k + 1) * per].to_vec())
}

/// The control's separation from the committed h^AB_PQ under `c`.
fn committed_separation(manifest: &Manifest, c: Contraction) -> f64 {
    let record = &manifest.doc["record"];
    let one = &record[name(c)];
    let h = one["h_second"].as_f64().expect("the second's step");
    let state = one["state"].as_u64().expect("state P") as usize;
    let control = &record["control"][name(c)];
    let (want, held) = (
        second(&ladder("second", c), h, &floats(one, "sigma_second")),
        second(&ladder("control", c), h, &floats(control, "sigma")),
    );
    separation(&want, &held, state)
}

/// The control (the module's doc), then the manifest again with its
/// arrays and record beside the shared generator's.
fn control(p: &Point) {
    let manifest = Manifest::read(SET);
    let dirs = directions(p);
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files: Vec<_> = (manifest.doc["inputs"].as_object().expect("inputs").keys())
        .map(|k| root.join(k))
        .collect();
    let mut record = manifest.doc["record"].clone();
    let mut controls = serde_json::Map::new();
    let mut by_step: Vec<(f64, Vec<Geometry>)> = Vec::new();
    for (c, qd) in CONTRACTIONS.into_iter().zip(&p.qd) {
        let one = &record[name(c)];
        let h = one["h_second"].as_f64().expect("the second's step");
        if !by_step.iter().any(|(x, _)| *x == h) {
            let start = std::time::Instant::now();
            let all = couplings::corners(&dirs, h);
            let geometries: Vec<Geometry> = all.iter().map(|r| couplings::held(p, r)).collect();
            println!(
                "the control at h {h:e}: {} geometries in {:.1} s",
                all.len(),
                start.elapsed().as_secs_f64()
            );
            by_step.push((h, geometries));
        }
        let geometries = &by_step.iter().find(|(x, _)| *x == h).expect("taken").1;
        assert!(
            geometries.iter().all(Geometry::matched),
            "{}: a held-weight root is not R₀'s",
            name(c)
        );
        assert!(
            c != Contraction::Pc || geometries.iter().all(|g| g.holds(p)),
            "PC's dropped counts move with the weights held"
        );
        let stop = geometries
            .iter()
            .fold(0.0_f64, |l, g| l.max(g.gradient_norm));
        let scale = (stop / floats(one, "largest_gradient_norm")[1]).max(1.0);
        let sigma: Vec<f64> = (floats(one, "sigma_second").iter())
            .map(|s| s * scale)
            .collect();
        let ms: Vec<Vec<f64>> = geometries.iter().map(|g| g.projected(qd)).collect();
        let d = Couplings::from(&dirs, h, &ms, qd.state).second;
        let at = nevpt2_cubic::path(&format!("{SET}_control_{}.npy", name(c)));
        let n = qd.eigenvalues.len();
        let flat: Vec<f64> = d.iter().flatten().copied().collect();
        fb_io::npy::write_npy_c(&at, &[RUNGS.len(), PAIRS.len(), n], &flat).unwrap();
        println!("wrote {}", at.display());
        files.push(at);
        let (want, held) = (
            second(&ladder("second", c), h, &floats(one, "sigma_second")),
            second(&d, h, &sigma),
        );
        let apart = separation(&want, &held, qd.state);
        println!(
            "{}: the control's largest separation {apart:.1} bars (h^AB {:?}, held {:?})",
            name(c),
            want.value,
            held.value
        );
        controls.insert(
            name(c).to_owned(),
            json!({"h": h, "sigma": sigma, "largest_gradient_norm": stop, "separation": apart, "separated": apart > SEPARATION}),
        );
    }
    record["control"] = serde_json::Value::Object(controls);
    let guard: BTreeMap<String, Vec<f64>> =
        (manifest.doc["guard"].as_object().expect("a guard").iter())
            .map(|(k, v)| {
                let v = (v.as_array().expect("an array").iter())
                    .map(|x| x.as_f64().expect("a float"))
                    .collect();
                (k.clone(), v)
            })
            .collect();
    Manifest::write(SET, &files, &guard, record);
}

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::dynamic();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

#[test]
fn the_qd_dynamic_couplings_ladders_hold_and_the_guard_fails_on_a_changed_point() {
    the_ladders_hold_and_the_guard_fails_on_a_changed_point(PREFIX);
    let manifest = Manifest::read(SET);
    for c in CONTRACTIONS {
        let recorded = &manifest.doc["record"]["control"][name(c)];
        let apart = committed_separation(&manifest, c);
        println!("{}: the control is {apart:.1} bars from h^AB_PQ", name(c));
        let want = recorded["separation"].as_f64().expect("a separation");
        assert!(
            (apart - want).abs() <= 1e-9 * want.abs(),
            "{}: the control's separation {apart} is not the record's {want}",
            name(c)
        );
        assert_eq!(
            recorded["separated"].as_bool(),
            Some(apart > SEPARATION),
            "{}: the record's `separated`",
            name(c)
        );
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_dynamic_couplings_are_the_numerators() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_couplings_are_the_numerators(PREFIX, &point());
}

/// The generator: the ladders into `qd_dynamic_couplings_<second|first>_<sc|pc>.npy`,
/// the control into `qd_dynamic_couplings_control_<sc|pc>.npy` and the
/// manifest into `qd_dynamic_couplings.json`, refused off the ratio or
/// check (a).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let p = point();
    generate(PREFIX, &p);
    control(&p);
}

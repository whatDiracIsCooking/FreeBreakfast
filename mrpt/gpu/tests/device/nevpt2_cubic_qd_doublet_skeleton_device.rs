//! `common::nevpt2_cubic::qd::skeleton` at the doublets (tier 4;
//! `docs/nevpt2_cubic.md`, "The correlation energy's third derivative", "A
//! QD state", "Open shells", "The bars"): the NEVPT2 cubic harness's k = 3
//! references at the SA-3 of doublets' QD point, SC alone, its set
//! `qd_doublet_skeleton` over `qd_doublet_point.json`, by
//! `qd_unequal_skeleton`'s functionals, rows, steps, arrays, ladder
//! checks, check (a) and guard
//! (`nevpt2_cubic_qd_unequal_skeleton_device.rs`'s module doc).
//!
//! - **The open shell**: the functionals read each vector's spin-summed γ
//!   and Γ, the sum of its α and β densities (`fb_ci::rdm::rdm12` over the
//!   point's N_α = 3, N_β = 2 strings). Every pair is an equal one, so the
//!   pairs' coefficient is ζ_sr alone, as at the equal point.
//! - **The directions keep the point's Cs**: a, b and c are the straight
//!   set's seeds' in-plane parts and v `directional.json`'s `qd_doublet_sc`
//!   in-plane part (`qd::b::in_plane`, not normalized, as the other
//!   `qd_doublet_*` sets take them). The one parametrization at zero
//!   parameters moves no κ and no root, so no a′–a″ component enters.
//! - **SC alone**: the point's PC state is built beside SC's, but neither
//!   its arrays nor its guard are written; the root share is checked for
//!   both.
//! - **The guard** (`qd_doublet_skeleton.json`): `qd_doublet_point.json`
//!   among the inputs; the fast case fails it on a changed
//!   `qd_doublet_point.json`.
//!
//! Slow: `the_qd_doublet_ladders_hold_and_the_guard_fails_on_a_changed_point`
//! is its fast representative.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use serde_json::{Value, json};

use crate::common;
use crate::common::nevpt2_cubic::straight::SEEDS;
use crate::nevpt2_cubic_qd_unequal_skeleton_device::{
    BARS, H, VISIBLE, guarded, tag, the_root_share_is_e_rho, the_sum_is_the_gradient, visible,
};
use common::nevpt2_cubic::qd::skeleton::TRIPLES;

use common::fd;
use common::nevpt2_cubic::qd::b::in_plane;
use common::nevpt2_cubic::qd::point::Point;
use common::nevpt2_cubic::qd::skeleton::{Functionals, Grid};
use common::nevpt2_cubic::skeleton::{ARRAYS, Ladder};
use common::nevpt2_cubic::total;
use common::nevpt2_cubic::{self, Manifest};
use common::nevpt2_water::Contraction;

/// The set.
const SET: &str = "qd_doublet_skeleton";
/// The set's contraction, the point's first.
const CONTRACTIONS: [Contraction; 1] = [Contraction::Sc];

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::doublet();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    assert_eq!(
        p.qd[0].contraction, CONTRACTIONS[0],
        "SC is the point's first"
    );
    p
}

/// a, b, c and v under `c` at `p`, their in-plane parts (the module's
/// "The directions").
fn lines(p: &Point, c: Contraction) -> [Vec<f64>; 4] {
    let text = std::fs::read_to_string(total::reference_path("directional.json"));
    let doc: Value = serde_json::from_str(&text.expect("directional.json")).unwrap();
    let v: Vec<f64> = (doc["cases"][format!("qd_doublet_{}", tag(c))]["direction"].as_array())
        .expect("the point's direction")
        .iter()
        .map(|x| x.as_f64().expect("a float"))
        .collect();
    assert_eq!(v.len(), p.coordinates(), "v is the point's");
    let [a, b, c] = SEEDS.map(|seed| in_plane(p, &fd::direction(seed, p.coordinates())));
    [a, b, c, in_plane(p, &v)]
}

/// The committed `file`, its shape and its values in C order.
fn read(file: &str) -> (Vec<usize>, Vec<f64>) {
    let at = nevpt2_cubic::path(file);
    let again = |e: &dyn std::fmt::Display| -> ! {
        panic!(
            "{}: {e}; write it with `{}`",
            at.display(),
            nevpt2_cubic::command(SET)
        )
    };
    let shape = fb_io::npy::read_npy_shape(&at).unwrap_or_else(|e| again(&e));
    let mut v = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(&at, &shape, &mut v).unwrap_or_else(|e| again(&e));
    (shape, v)
}

/// The committed ladders' ratio, R and its bar against the committed
/// arrays, each array visible, and the guard against a changed
/// `qd_doublet_point.json`.
#[test]
fn the_qd_doublet_ladders_hold_and_the_guard_fails_on_a_changed_point() {
    let manifest = Manifest::read(SET);
    manifest.stale().unwrap();
    let record = &manifest.doc["record"];
    for c in CONTRACTIONS {
        for array in ARRAYS {
            let name = format!("{array}_{}", tag(c));
            let (shape, v) = read(&format!("{SET}_{name}.npy"));
            assert_eq!(shape, [5, TRIPLES.len()], "{name}: the layout");
            let layer = |k: usize| v[k * TRIPLES.len()..(k + 1) * TRIPLES.len()].to_vec();
            let ladder = Ladder {
                h: record[&name]["h"].as_f64().expect("h"),
                d: [layer(2), layer(3), layer(4)],
                sigma: record[&name]["sigma"].as_f64().expect("σ"),
            };
            let (r, bar) = ladder.richardson();
            // σ comes back through the manifest's decimal, to its last bit.
            let same_bar = (bar.iter().zip(&layer(1))).all(|(a, b)| (a - b).abs() <= 1e-12 * b);
            assert!(
                r == layer(0) && same_bar,
                "{name}: R and its bar from the ladder are not the committed ones"
            );
            let ratios = ladder.ratios().unwrap_or_else(|e| panic!("{name}: {e}"));
            let seen = visible(&r, &bar);
            println!(
                "{name}: {} rows resolved, the ratio farthest from 4 {:.3}; R {r:?}, bars \
                 {bar:?}, {seen} rows past ten bars",
                ratios.resolved, ratios.worst
            );
            assert!(seen > 0, "{name}: no row is past {VISIBLE} times its bar");
        }
    }

    let mut doc = manifest.doc.clone();
    let point_json = (doc["inputs"].as_object().unwrap().keys())
        .find(|k| k.ends_with("nevpt2_cubic_point/qd_doublet_point.json"))
        .expect("qd_doublet_point.json is an input")
        .clone();
    doc["inputs"][&point_json] = json!("0".repeat(64));
    let e = Manifest {
        set: SET.to_owned(),
        doc,
    }
    .stale()
    .unwrap_err();
    assert!(
        e.contains(&nevpt2_cubic::command(SET)) && e.contains(&point_json),
        "the digest's message names qd_doublet_point.json and the command: {e}"
    );
}

/// The functionals at the point against the guard, and the root share
/// against E_ρ.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_doublet_functionals_at_the_point_hold_the_guard() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let p = point();
    let f = Functionals::new(&p);
    let mut grid = Grid::new(&f);
    let start = std::time::Instant::now();
    let mut got = guarded(&mut grid, p.coordinates());
    println!(
        "one geometry's functionals {:.2} s",
        start.elapsed().as_secs_f64()
    );
    the_root_share_is_e_rho(&p, &got);
    got.retain(|k, _| k.ends_with("_sc"));
    let moved = Manifest::read(SET).hold(&got, &BARS);
    println!("the guard moved {moved:.2e}");
}

/// The generator: the point, check (a), the arrays along the rows, each
/// ladder checked first, into `qd_doublet_skeleton_<array>_<tag>.npy` and
/// the manifest into `qd_doublet_skeleton.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let start = std::time::Instant::now();
    let mut files = vec![
        nevpt2_cubic::path("qd_doublet_point.json"),
        total::reference_path("directional.json"),
    ];
    let (mut record, mut arrays, mut failed) = (serde_json::Map::new(), Vec::new(), Vec::new());
    let p = point();
    let f = Functionals::new(&p);
    let mut grid = Grid::new(&f);
    let timed = std::time::Instant::now();
    let mut guard = guarded(&mut grid, p.coordinates());
    println!(
        "one geometry's functionals {:.2} s",
        timed.elapsed().as_secs_f64()
    );
    the_root_share_is_e_rho(&p, &guard);
    guard.retain(|k, _| k.ends_with("_sc"));
    for (k, c) in CONTRACTIONS.iter().enumerate() {
        let tag = tag(*c);
        let dirs = lines(&p, *c);
        let gradient = the_sum_is_the_gradient(&mut grid, &p, k, &[&dirs[0], &dirs[1]]);
        let triples: Vec<[&[f64]; 3]> = (TRIPLES.iter())
            .map(|t| t.map(|i| dirs[i].as_slice()))
            .collect();
        let ladders = grid.along(k, &triples, H);
        for (array, ladder) in ARRAYS.iter().zip(ladders) {
            let name = format!("{array}_{tag}");
            let (r, bar) = ladder.richardson();
            let ratios = match ladder.ratios() {
                Ok(ratios) => ratios,
                Err(e) => {
                    println!("{name}: {e}; R {r:?}, bars {bar:?}");
                    failed.push(format!("{name}: {e}"));
                    continue;
                }
            };
            let seen = visible(&r, &bar);
            println!(
                "{name}: h {:.3e}, σ {:.2e}, {} rows resolved, the ratio farthest from 4 {:.3}; \
                 R {r:?}, bars {bar:?}, {seen} rows past ten bars",
                ladder.h, ladder.sigma, ratios.resolved, ratios.worst
            );
            let mut all = [r, bar].concat();
            for layer in &ladder.d {
                all.extend_from_slice(layer);
            }
            arrays.push((nevpt2_cubic::path(&format!("{SET}_{name}.npy")), all));
            record.insert(
                name,
                json!({
                    "h": ladder.h,
                    "sigma": ladder.sigma,
                    "resolved": ratios.resolved,
                    "worst_ratio": ratios.worst,
                    "visible": seen,
                }),
            );
        }
        record.insert(
            format!("directions_{tag}"),
            json!({"lines": dirs, "gradient_over_its_bar": gradient}),
        );
    }
    assert!(failed.is_empty(), "the ratio check failed: {failed:?}");
    for (path, all) in arrays {
        fb_io::npy::write_npy_c(&path, &[5, TRIPLES.len()], &all).unwrap();
        files.push(path);
    }
    record.insert(
        "layout".to_owned(),
        json!("[5][rows] C order: R(h), its bar, D(h), D(2h), D(4h); a row a triple"),
    );
    record.insert("triples".to_owned(), json!(TRIPLES));
    record.insert(
        "rows".to_owned(),
        json!("TRIPLES over (a, b, c, v): the in-plane parts of the straight set's seeded a, b, c, then v"),
    );
    record.insert("seeds".to_owned(), json!(SEEDS));
    record.insert("geometries".to_owned(), json!(grid.evaluations));
    record.insert(
        "seconds".to_owned(),
        json!(start.elapsed().as_secs_f64().round()),
    );
    Manifest::write(SET, &files, &guard, Value::Object(record));
}

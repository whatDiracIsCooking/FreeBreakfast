//! `common::nevpt2_cubic::skeleton` at its doublet (tier 4;
//! `docs/nevpt2_cubic.md`, "The correlation energy's third derivative",
//! "One root, assembled", "Open shells", "The bars"): the NEVPT2 cubic
//! harness's k = 3 references at `point::DOUBLET`'s point, SC and PC, its
//! own set `doublet_skeleton` over `doublet_point.json`, along chosen
//! triples alone ([`skeleton::Grid::along`]), not the whole tensor.
//!
//! - **The directions**: the straight set's seeded a, b, c
//!   (`common::nevpt2_cubic::straight::directions`, under SC in the
//!   molecule's plane) and v, the doublet's one-root directional
//!   reference's (`tests/data/nevpt2_cubic/directional.json`'s
//!   `doublet_<sc|pc>`, under SC its in-plane part, `total::in_plane`).
//!   Under SC, x^d's κ across the irreps along each is asserted under
//!   [`SYMMETRIC`] of its largest. The rows ([`TRIPLES`]): the straight
//!   set's (a, a, a), (a, a, b) and (a, b, c), then the total's pairs
//!   with v, (a, b, v) and (b, c, v).
//! - **The arrays** (the generator): each of `skeleton::ARRAYS` along each
//!   row, into `nevpt2_cubic_point/doublet_skeleton_<array>_<sc|pc>.npy`,
//!   `[5][rows]`: R(h) = (4 D(h) − D(2h)) / 3, its bar |R(h) − R(2h)| +
//!   1.375 σ / h³ (`skeleton::Ladder`), D(h), D(2h), D(4h), at [`H`]. The
//!   relaxed functional reads the doublet's spin-summed γ and Γ, the sum
//!   of its α and β densities (`fb_ci::rdm::rdm12` over N_α = 3, N_β = 2).
//! - **The ladder's ratio** (the fast case, on the committed ladders):
//!   within 4 ± 0.8 wherever a row's spread is past ten times its rounding
//!   (`skeleton::Ladder::ratios`), and R and its bar recomputed from the
//!   ladder are the committed ones; each array visible, a row's |R| past
//!   ten times its bar.
//! - **Check (a)** (the generator, first): the first central difference
//!   of the adjoint's and the relaxed functional's sum, V_nn included,
//!   along a and b against the point's NEVPT2 gradient along them, within
//!   twice its ladder's spread plus [`SOLVES`].
//! - **The guard** (`doublet_skeleton.json`, `nevpt2_cubic::Manifest`):
//!   the inputs' SHA-256s, `doublet_point.json`, `directional.json` and
//!   the arrays among them, and each functional at R₀ within [`BARS`]. The
//!   fast case fails it on a changed `doublet_point.json`. The slow case
//!   holds the values, and the root share against the point's E_cas
//!   within [`SAME`] of it.
//!
//! The functionals are polynomials in the integrals at fixed multipliers,
//! so no SC class energy is differenced and the near-null perturbers'
//! step rule (`docs/nevpt2_cubic.md`, "The bars") does not bind here.
//!
//! Slow: `the_doublets_ladders_hold_and_the_guard_fails_on_a_changed_point`
//! is its fast representative.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::common;
use fb_core::testing::fd::extrapolated;

use crate::nevpt2_cubic_third_device::across_irreps;
use common::fd;
use common::nevpt2_cubic::point::{DOUBLET, Point};
use common::nevpt2_cubic::skeleton::{ARRAYS, Functionals, Grid, Ladder, RUNGS};
use common::nevpt2_cubic::straight::directions;
use common::nevpt2_cubic::total::{self, in_plane};
use common::nevpt2_cubic::{self, Manifest};
use common::nevpt2_water::Contraction;

/// The set.
const SET: &str = "doublet_skeleton";
/// The ladders' least steps, bohr: the adjoint's, then the others'.
const H: (f64, f64) = (1.0 / 4096.0, 1.0 / 128.0);
/// The rows, as indices into a, b, c and v.
const TRIPLES: [[usize; 3]; 5] = [[0, 0, 0], [0, 0, 1], [0, 1, 2], [0, 1, 3], [1, 2, 3]];
/// The contractions and their files' tags.
const TAGS: [(Contraction, &str); 2] = [(Contraction::Sc, "sc"), (Contraction::Pc, "pc")];
/// The guard's bars by name: h̄ and Λ, and Z and z, move about 1e-10
/// between two Lagrangian solves, over integrals of order 10.
const BARS: [(&str, f64); 6] = [
    ("adjoint_pc", 1e-8),
    ("adjoint_sc", 1e-8),
    ("relaxed_pc", 1e-8),
    ("relaxed_sc", 1e-8),
    ("root_pc", 1e-8),
    ("root_sc", 1e-8),
];
/// The root share against E_cas, relative: the same terms summed in
/// another order.
const SAME: f64 = 1e-12;
/// The gradient's own error beside the difference's spread, hartree/bohr:
/// R(h)'s rounding and the solves' 1e-10.
const SOLVES: f64 = 1e-8;
/// SC's κ across the irreps along the directions, of its largest: the
/// tangents' 1e-10 solve.
const SYMMETRIC: f64 = 1e-9;
/// A visible row: |R| past ten times its bar.
const VISIBLE: f64 = 10.0;

/// The point under `contraction`, timed.
fn point(contraction: Contraction) -> Point {
    let start = std::time::Instant::now();
    let p = Point::on(&DOUBLET, contraction, &[]).0;
    println!(
        "the {contraction:?} point: {:.1} s",
        start.elapsed().as_secs_f64()
    );
    p
}

/// a, b, c and v at `p` (the module's "The directions").
fn lines(p: &Point, tag: &str) -> [Vec<f64>; 4] {
    let text = std::fs::read_to_string(total::reference_path("directional.json"));
    let doc: Value = serde_json::from_str(&text.expect("directional.json")).unwrap();
    let v: Vec<f64> = (doc["cases"][format!("doublet_{tag}")]["direction"].as_array())
        .expect("the doublet's direction")
        .iter()
        .map(|x| x.as_f64().expect("a float"))
        .collect();
    let [a, b, c] = directions(p);
    let v = match p.contraction {
        Contraction::Sc => in_plane(p, &v),
        Contraction::Pc => v,
    };
    if p.contraction == Contraction::Sc {
        for dirs in [[&a, &b, &c], [&a, &b, &v]] {
            let across = across_irreps(p, &dirs.map(Clone::clone));
            assert!(
                across <= SYMMETRIC,
                "SC's directions cross the irreps: {across:e}"
            );
        }
    }
    [a, b, c, v]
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

/// The rows whose |R| is past [`VISIBLE`] times their bar.
fn visible(r: &[f64], bar: &[f64]) -> usize {
    r.iter()
        .zip(bar)
        .filter(|(r, b)| r.abs() > VISIBLE * **b)
        .count()
}

/// The functionals at R₀ under `tag`: f, the relaxed functional, its
/// root share.
fn guarded(grid: &mut Grid<'_, '_>, n3: usize, tag: &str) -> BTreeMap<String, Vec<f64>> {
    let values = grid.values(&vec![0.0; n3]);
    ["adjoint", "relaxed", "root"]
        .iter()
        .zip(values)
        .map(|(name, v)| (format!("{name}_{tag}"), vec![v]))
        .collect()
}

/// The committed ladders' ratio, R and its bar against the committed
/// arrays, each array visible, and the guard against a changed
/// `doublet_point.json`.
#[test]
fn the_doublets_ladders_hold_and_the_guard_fails_on_a_changed_point() {
    let manifest = Manifest::read(SET);
    manifest.stale().unwrap();
    let record = &manifest.doc["record"];
    for (_, tag) in TAGS {
        for array in ARRAYS {
            let name = format!("{array}_{tag}");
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
        .find(|k| k.ends_with("nevpt2_cubic_point/doublet_point.json"))
        .expect("doublet_point.json is an input")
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
        "the digest's message names doublet_point.json and the command: {e}"
    );
}

/// The functionals at the points against the guard, and the root share
/// against E_cas.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_doublets_functionals_at_the_point_hold_the_guard() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let mut guard = BTreeMap::new();
    for (c, tag) in TAGS {
        let p = point(c);
        let f = Functionals::new(&[&p]);
        let mut grid = Grid::new(&f);
        let start = std::time::Instant::now();
        let got = guarded(&mut grid, p.coordinates(), tag);
        println!(
            "{c:?}: one geometry's functionals {:.2} s",
            start.elapsed().as_secs_f64()
        );
        let root = got[&format!("root_{tag}")][0];
        let off = (root - p.e_cas).abs();
        println!(
            "{c:?}: the root share {root:+.12e} against E_cas {:+.12e}, {off:.2e}",
            p.e_cas
        );
        assert!(
            off <= SAME * p.e_cas.abs(),
            "{c:?}: the root share misses E_cas by {off:e}"
        );
        guard.extend(got);
    }
    let moved = Manifest::read(SET).hold(&guard, &BARS);
    println!("the guard moved {moved:.2e}");
}

/// Check (a): the first difference of the adjoint's and the relaxed
/// functional's sum along each of `dirs` against `p`'s gradient along it,
/// within twice its ladder's spread and [`SOLVES`]; the worst over its bar.
fn the_sum_is_the_gradient(grid: &mut Grid<'_, '_>, p: &Point, dirs: &[&[f64]]) -> f64 {
    let mut worst = 0.0_f64;
    for (n, dir) in dirs.iter().enumerate() {
        let mut d = [0.0; 3];
        for (d, step) in d.iter_mut().zip(RUNGS) {
            let [plus, minus] = [step * H.0, -step * H.0].map(|s| {
                let r: Vec<f64> = dir.iter().map(|x| s * x).collect();
                let v = grid.values(&r);
                v[0] + v[1]
            });
            *d = (plus - minus) / (2.0 * step * H.0);
        }
        // Its bar is twice the spread plus the solves', not fd's rounding term.
        let (r1, r2) = (extrapolated(d[0], d[1]), extrapolated(d[1], d[2]));
        let want: f64 = dir
            .iter()
            .zip(&p.nuclear_gradient)
            .map(|(a, b)| a * b)
            .sum();
        let off = (r1 - want).abs();
        let allowed = 2.0 * (r1 - r2).abs() + SOLVES;
        println!(
            "{:?}: direction {n}: the sum's first difference {r1:+.12e} against the gradient \
             {want:+.12e}, {off:.2e} of {allowed:.2e}",
            p.contraction
        );
        assert!(
            off <= allowed,
            "{:?}: direction {n}: the sum's first difference {r1:e} misses the gradient {want:e} \
             by {off:e}, past {allowed:e}",
            p.contraction
        );
        worst = worst.max(off / allowed);
    }
    worst
}

/// The generator: each point, check (a), the arrays along the rows, each
/// ladder checked first, into `doublet_skeleton_<array>_<tag>.npy` and
/// the manifest into `doublet_skeleton.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let start = std::time::Instant::now();
    let mut files = vec![
        nevpt2_cubic::path("doublet_point.json"),
        total::reference_path("directional.json"),
    ];
    let (mut guard, mut record) = (BTreeMap::new(), serde_json::Map::new());
    let (mut arrays, mut failed) = (Vec::new(), Vec::new());
    let mut geometries = 0;
    for (c, tag) in TAGS {
        let p = point(c);
        let dirs = lines(&p, tag);
        let f = Functionals::new(&[&p]);
        let mut grid = Grid::new(&f);
        let n3 = p.coordinates();
        guard.extend(guarded(&mut grid, n3, tag));
        let gradient = the_sum_is_the_gradient(&mut grid, &p, &[&dirs[0], &dirs[1]]);
        grid.clear();
        let triples: Vec<[&[f64]; 3]> = (TRIPLES.iter())
            .map(|t| t.map(|i| dirs[i].as_slice()))
            .collect();
        let ladders = grid.along(&triples, H);
        geometries += grid.evaluations;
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
        json!("TRIPLES over (a, b, c, v): the straight set's seeded a, b, c, then v"),
    );
    record.insert("geometries".to_owned(), json!(geometries));
    record.insert(
        "seconds".to_owned(),
        json!(start.elapsed().as_secs_f64().round()),
    );
    Manifest::write(SET, &files, &guard, Value::Object(record));
}

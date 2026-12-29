//! `common::nevpt2_cubic::qd::skeleton` (tier 4; `docs/nevpt2_cubic.md`,
//! "The correlation energy's third derivative", "A QD state", "The
//! bars"): the NEVPT2 cubic harness's k = 3 references at the
//! unequal-weight QD point, SC and PC, its set `qd_unequal_skeleton` over
//! `qd_unequal_point.json`, along chosen triples alone
//! ([`skeleton::Grid::along`]), not the whole tensor.
//!
//! - **The directions**: the straight set's seeded a, b, c
//!   (`nevpt2_cubic_straight_device`'s `SEEDS`, `fd::direction`) and v,
//!   the point's directional reference's
//!   (`tests/data/nevpt2_cubic/directional.json`'s `qd_unequal_<sc|pc>`),
//!   whole under SC too: the skew H₂CO is C₁. The rows ([`TRIPLES`]): the
//!   straight set's `TRIPLES`, (a, a, a), (a, a, b) and (a, b, c), then
//!   (a, b, v) and (b, c, v).
//! - **The arrays** (the generator): each of `skeleton::ARRAYS` along each
//!   row, into `nevpt2_cubic_point/qd_unequal_skeleton_<array>_<sc|pc>.npy`,
//!   `[5][rows]`: R(h) = (4 D(h) − D(2h)) / 3, its bar |R(h) − R(2h)| +
//!   1.375 σ / h³ (`skeleton::Ladder`), D(h), D(2h), D(4h), at [`H`].
//! - **The ladder's ratio** (the fast case, on the committed ladders):
//!   within 4 ± 0.8 wherever a row's spread is past ten times its rounding
//!   (`skeleton::Ladder::ratios`), and R and its bar recomputed from the
//!   ladder are the committed ones; each array visible, a row's |R| past
//!   ten times its bar.
//! - **Check (a)** (the generator, first): the first central difference
//!   of the adjoint's and the relaxed functional's sum, V_nn included,
//!   along a and b against state P's QD-NEVPT2 gradient along them,
//!   within twice its ladder's spread plus [`SOLVES`].
//! - **The guard** (`qd_unequal_skeleton.json`, `nevpt2_cubic::Manifest`):
//!   the inputs' SHA-256s, `qd_unequal_point.json`, `directional.json` and
//!   the arrays among them, and each functional at R₀ within [`BARS`]. The
//!   fast case fails it on a changed `qd_unequal_point.json`. The slow case
//!   holds the values, and the root share against E_ρ = Σ_r ρ_r E_r within
//!   [`SAME`] of it.
//!
//! The functionals are polynomials in the integrals at fixed multipliers,
//! so no SC class energy is differenced and the near-null perturbers'
//! step rule (`docs/nevpt2_cubic.md`, "The bars") does not bind here.
//!
//! Slow: `the_qd_unequal_ladders_hold_and_the_guard_fails_on_a_changed_point`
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

use common::fd;
use common::nevpt2_cubic::qd::point::{CONTRACTIONS, Point};
use common::nevpt2_cubic::qd::skeleton::{Functionals, Grid};
use common::nevpt2_cubic::skeleton::{ARRAYS, Ladder, RUNGS};
use common::nevpt2_cubic::straight::{SEEDS, TRIPLES as STRAIGHT};
use common::nevpt2_cubic::{self, Manifest, total};
use common::nevpt2_water::Contraction;

/// The set.
const SET: &str = "qd_unequal_skeleton";
/// The ladders' least steps, bohr: the adjoint's, then the others'. At
/// the doublet's 2⁻¹² the adjoint's rounding bound 1.375 σ / h³ (σ about
/// 2e-13) is about 0.02, past every row's spread; from 2⁻⁸ its ladder
/// along (a, a, a) is off h² (ratio 2.5, spread 22).
pub(crate) const H: (f64, f64) = (1.0 / 2048.0, 1.0 / 128.0);
/// The rows, as indices into a, b, c and v: the straight set's, then two
/// with v.
pub(crate) const TRIPLES: [[usize; 3]; 5] =
    [STRAIGHT[0], STRAIGHT[1], STRAIGHT[2], [0, 1, 3], [1, 2, 3]];
/// The guard's bars by name: h̄ and Λ, and the multipliers, move about
/// 1e-10 between two Lagrangian solves, over integrals of order 10.
pub(crate) const BARS: [(&str, f64); 6] = [
    ("adjoint_pc", 1e-8),
    ("adjoint_sc", 1e-8),
    ("relaxed_pc", 1e-8),
    ("relaxed_sc", 1e-8),
    ("root_pc", 1e-8),
    ("root_sc", 1e-8),
];
/// The root share against E_ρ, relative: the same terms summed in
/// another order.
const SAME: f64 = 1e-12;
/// The gradient's own error beside the difference's spread, hartree/bohr:
/// R(h)'s rounding and the solves' 1e-10.
const SOLVES: f64 = 1e-8;
/// A visible row: |R| past ten times its bar.
pub(crate) const VISIBLE: f64 = 10.0;

pub(crate) fn tag(c: Contraction) -> &'static str {
    match c {
        Contraction::Sc => "sc",
        Contraction::Pc => "pc",
    }
}

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::unequal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

/// a, b, c and v under `c` at `p` (the module's "The directions").
fn lines(p: &Point, c: Contraction) -> [Vec<f64>; 4] {
    let text = std::fs::read_to_string(total::reference_path("directional.json"));
    let doc: Value = serde_json::from_str(&text.expect("directional.json")).unwrap();
    let v: Vec<f64> = (doc["cases"][format!("qd_unequal_{}", tag(c))]["direction"].as_array())
        .expect("the point's direction")
        .iter()
        .map(|x| x.as_f64().expect("a float"))
        .collect();
    assert_eq!(v.len(), p.coordinates(), "v is the point's");
    let [a, b, c] = SEEDS.map(|seed| fd::direction(seed, p.coordinates()));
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
pub(crate) fn visible(r: &[f64], bar: &[f64]) -> usize {
    r.iter()
        .zip(bar)
        .filter(|(r, b)| r.abs() > VISIBLE * **b)
        .count()
}

/// The functionals at R₀ by name: each contraction's f, relaxed
/// functional and root share.
pub(crate) fn guarded(grid: &mut Grid<'_, '_>, n3: usize) -> BTreeMap<String, Vec<f64>> {
    let values = grid.values(&vec![0.0; n3]);
    let n = CONTRACTIONS.len();
    let mut out = BTreeMap::new();
    for (f, name) in ["adjoint", "relaxed", "root"].iter().enumerate() {
        for (k, c) in CONTRACTIONS.iter().enumerate() {
            out.insert(format!("{name}_{}", tag(*c)), vec![values[f * n + k]]);
        }
    }
    out
}

/// The committed ladders' ratio, R and its bar against the committed
/// arrays, each array visible, and the guard against a changed
/// `qd_unequal_point.json`.
#[test]
fn the_qd_unequal_ladders_hold_and_the_guard_fails_on_a_changed_point() {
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
        .find(|k| k.ends_with("nevpt2_cubic_point/qd_unequal_point.json"))
        .expect("qd_unequal_point.json is an input")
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
        "the digest's message names qd_unequal_point.json and the command: {e}"
    );
}

/// The root share at R₀ against E_ρ = Σ_r ρ_r E_r, each contraction's.
pub(crate) fn the_root_share_is_e_rho(p: &Point, got: &BTreeMap<String, Vec<f64>>) {
    for (k, c) in CONTRACTIONS.iter().enumerate() {
        let qd = &p.qd[k];
        let nr = p.weights.len();
        let e_rho: f64 = (0..nr).map(|r| qd.w[r + nr * r] * p.energies[r]).sum();
        let root = got[&format!("root_{}", tag(*c))][0];
        let off = (root - e_rho).abs();
        println!("{c:?}: the root share {root:+.12e} against E_ρ {e_rho:+.12e}, {off:.2e}");
        assert!(
            off <= SAME * e_rho.abs(),
            "{c:?}: the root share misses E_ρ by {off:e}"
        );
    }
}

/// The functionals at the point against the guard, and the root share
/// against E_ρ.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_unequal_functionals_at_the_point_hold_the_guard() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let p = point();
    let f = Functionals::new(&p);
    let mut grid = Grid::new(&f);
    let start = std::time::Instant::now();
    let got = guarded(&mut grid, p.coordinates());
    println!(
        "one geometry's functionals {:.2} s",
        start.elapsed().as_secs_f64()
    );
    the_root_share_is_e_rho(&p, &got);
    let moved = Manifest::read(SET).hold(&got, &BARS);
    println!("the guard moved {moved:.2e}");
}

/// Check (a): the first difference of contraction `k`'s adjoint's and
/// relaxed functional's sum along each of `dirs` against state P's
/// gradient along it, within twice its ladder's spread and [`SOLVES`];
/// the worst over its bar.
pub(crate) fn the_sum_is_the_gradient(
    grid: &mut Grid<'_, '_>,
    p: &Point,
    k: usize,
    dirs: &[&[f64]],
) -> f64 {
    let n = CONTRACTIONS.len();
    let mut worst = 0.0_f64;
    for (e, dir) in dirs.iter().enumerate() {
        let mut d = [0.0; 3];
        for (d, step) in d.iter_mut().zip(RUNGS) {
            let [plus, minus] = [step * H.0, -step * H.0].map(|s| {
                let r: Vec<f64> = dir.iter().map(|x| s * x).collect();
                let v = grid.values(&r);
                v[k] + v[n + k]
            });
            *d = (plus - minus) / (2.0 * step * H.0);
        }
        // Its bar is twice the spread plus the solves', not fd's rounding term.
        let (r1, r2) = (extrapolated(d[0], d[1]), extrapolated(d[1], d[2]));
        let want: f64 = dir.iter().zip(&p.qd[k].gradient).map(|(a, b)| a * b).sum();
        let off = (r1 - want).abs();
        let allowed = 2.0 * (r1 - r2).abs() + SOLVES;
        let c = CONTRACTIONS[k];
        println!(
            "{c:?}: direction {e}: the sum's first difference {r1:+.12e} against the gradient \
             {want:+.12e}, {off:.2e} of {allowed:.2e}"
        );
        assert!(
            off <= allowed,
            "{c:?}: direction {e}: the sum's first difference {r1:e} misses the gradient {want:e} \
             by {off:e}, past {allowed:e}"
        );
        worst = worst.max(off / allowed);
    }
    worst
}

/// The generator: the point, check (a), the arrays along the rows, each
/// ladder checked first, into `qd_unequal_skeleton_<array>_<tag>.npy` and
/// the manifest into `qd_unequal_skeleton.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let start = std::time::Instant::now();
    let mut files = vec![
        nevpt2_cubic::path("qd_unequal_point.json"),
        total::reference_path("directional.json"),
    ];
    let (mut record, mut arrays, mut failed) = (serde_json::Map::new(), Vec::new(), Vec::new());
    let p = point();
    let f = Functionals::new(&p);
    let mut grid = Grid::new(&f);
    let n3 = p.coordinates();
    let timed = std::time::Instant::now();
    let guard = guarded(&mut grid, n3);
    println!(
        "one geometry's functionals {:.2} s",
        timed.elapsed().as_secs_f64()
    );
    the_root_share_is_e_rho(&p, &guard);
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
        json!("TRIPLES over (a, b, c, v): the straight set's seeded a, b, c, then v"),
    );
    record.insert("seeds".to_owned(), json!(SEEDS));
    record.insert("geometries".to_owned(), json!(grid.evaluations));
    record.insert(
        "seconds".to_owned(),
        json!(start.elapsed().as_secs_f64().round()),
    );
    Manifest::write(SET, &files, &guard, Value::Object(record));
}

//! `common::nevpt2_cubic::skeleton` (tier 4; `docs/nevpt2_cubic.md`, "The
//! correlation energy's third derivative", "One root, assembled", "The
//! bars"): the NEVPT2 cubic harness's k = 3 references at the point's skew
//! water, SC and PC.
//!
//! - **The arrays** (the generator): the mixed third central difference
//!   of each functional along every triple of Cartesian coordinates, the
//!   eight corners at h, 2h and 4h ([`H_ADJOINT`], [`H_RELAXED`]), into
//!   `nevpt2_cubic_point/k3_<array>_<sc|pc>.npy`, `[5][3 n_atom]³` C
//!   order: R(h) = (4 D(h) − D(2h)) / 3, its error bar |R(h) − R(2h)| +
//!   1.375 σ / h³ (σ one evaluation's rounding at R₀, 64 ε times f's
//!   terms' magnitudes, ⟨|h̄|, |h_MO|⟩ + ⟨|Λ|, |B_MO|⟩, for `adjoint`, whose
//!   value is a small difference of them, and 64 ε (|F − V_nn| + V_nn)
//!   for the energies; twice it for `relaxed` and `root`, each a
//!   difference of two), then D(h), D(2h) and D(4h).
//!   `adjoint` is ⟨N_I, I^ABC⟩, `relaxed` k = 3 at the relaxed density
//!   (the moved term already taken out), `relaxed_moved` the moved term;
//!   `root` and `root_moved` the same of the relaxed functional's root
//!   share, z and Z at zero: `DfCubic<Casscf>`'s k = 3 at a state-specific
//!   CASSCF.
//! - **The ladder's ratio** (the fast case, on the committed ladders):
//!   (D(2h) − D(4h)) / (D(h) − D(2h)) within 4 ± 0.8 wherever the spread
//!   is past ten times its rounding, and R and its bar recomputed from the
//!   ladder are the committed ones.
//! - **Check (a), an independent difference** (the same case): each
//!   tensor contracted on three seeded unit directions u, v, w ([`SEEDS`])
//!   against the committed directional difference along them (corners off
//!   the coordinates' grid, its own ladder), within twice the sum of the
//!   two error bars. A polarized stencil is symmetric by construction, so
//!   the tensor's symmetry is no independent check here.
//! - **The sum over atoms** on each index, translational invariance's
//!   zero, printed and not gated.
//! - **The guard** (`skeleton.json`, `nevpt2_cubic::Manifest`): its
//!   inputs' SHA-256s, `point.json` and the arrays among them, and each
//!   functional at R₀ ([`BARS`]: h̄ and Λ, and Z and z, move about 1e-10
//!   between two Lagrangian solves, over integrals of order 10²). The fast
//!   case fails it on a changed `point.json`, the message naming the
//!   command. The slow case holds the values and the relaxed functional's
//!   root share against the point's E_cas; the generator first
//!   holds the first difference of the functionals' sum to
//!   the point's NEVPT2 gradient ([`the_sum_is_the_gradient`]).
//!
//! Slow: `the_committed_ladders_hold_and_the_guard_fails_on_a_changed_point`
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
use common::nevpt2_cubic::point::Point;
use common::nevpt2_cubic::skeleton::{Functionals, Grid, Ladder, RUNGS};
use common::nevpt2_cubic::{self, Manifest};
use common::nevpt2_water::Contraction;
use fb_core::primitives::max_abs;

/// The set.
const SET: &str = "skeleton";
/// The ladders' smallest steps, bohr: the adjoint's, whose ladder's ratio
/// at 2⁻¹⁰ is 3.1 (the oxygen's (y, y, y)), past the s² regime, and the
/// relaxed functional's and the moved term's, smooth to 4h = 2⁻⁵ and
/// rounded a hundred times the adjoint (|F| 85 hartree against 0.5): at
/// 2⁻¹⁰ no element's spread clears ten times its rounding.
const H_ADJOINT: f64 = 1.0 / 4096.0;
const H_RELAXED: f64 = 1.0 / 128.0;
/// Check (a)'s directions' seeds.
const SEEDS: [u64; 3] = [52_720, 52_721, 52_722];
/// The contractions and their files' tags.
const TAGS: [(Contraction, &str); 2] = [(Contraction::Sc, "sc"), (Contraction::Pc, "pc")];
/// The arrays.
const ARRAYS: [&str; 5] = ["adjoint", "relaxed", "relaxed_moved", "root", "root_moved"];
/// The guard's bars by name.
const BARS: [(&str, f64); 6] = [
    ("adjoint_pc", 1e-8),
    ("adjoint_sc", 1e-8),
    ("relaxed_pc", 1e-8),
    ("relaxed_sc", 1e-8),
    ("root_pc", 1e-8),
    ("root_sc", 1e-8),
];
/// The root share against E_cas, hartree: the same terms summed
/// in another order.
const SAME: f64 = 1e-9;

/// The Lagrangian's gradient's own error beside the difference's spread,
/// hartree/bohr: R(h)'s rounding (σ / h, 1e-9) and the solves' 1e-10.
const SOLVES: f64 = 1e-8;

/// One evaluation's rounding, 64 ε times its scale.
fn rounding(f: f64) -> f64 {
    64.0 * f64::EPSILON * f.abs()
}

/// The two points, timed.
fn points() -> [&'static Point; 2] {
    TAGS.map(|(contraction, _)| {
        let start = std::time::Instant::now();
        let p = Point::build(contraction);
        println!(
            "the {contraction:?} point: {:.1} s",
            start.elapsed().as_secs_f64()
        );
        p
    })
}

/// Check (a)'s unit directions.
fn directions(n3: usize) -> [Vec<f64>; 3] {
    SEEDS.map(|seed| fd::direction(seed, n3))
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

/// `t` (`n³`, C order) contracted on `u`, `v`, `w`, and `bar` on their
/// magnitudes.
fn contracted(t: &[f64], bar: &[f64], [u, v, w]: &[Vec<f64>; 3]) -> (f64, f64) {
    let n = u.len();
    let (mut value, mut error) = (0.0, 0.0);
    for (x, ux) in u.iter().enumerate() {
        for (y, vy) in v.iter().enumerate() {
            for (z, wz) in w.iter().enumerate() {
                let (at, weight) = ((x * n + y) * n + z, ux * vy * wz);
                value += t[at] * weight;
                error += bar[at] * weight.abs();
            }
        }
    }
    (value, error)
}

/// The largest sum over the atoms on one index of `t` (`n³`), each axis.
fn atom_sums(t: &[f64], n: usize) -> f64 {
    let mut worst = 0.0_f64;
    for index in 0..3 {
        for rest in 0..n * n {
            let (i, j) = (rest / n, rest % n);
            for axis in 0..3 {
                let sum: f64 = (0..n / 3)
                    .map(|atom| {
                        let k = 3 * atom + axis;
                        let [x, y, z] = match index {
                            0 => [k, i, j],
                            1 => [i, k, j],
                            _ => [i, j, k],
                        };
                        t[(x * n + y) * n + z]
                    })
                    .sum();
                worst = worst.max(sum.abs());
            }
        }
    }
    worst
}

/// The functionals at R₀: each point's f, its relaxed functional and its
/// root share.
fn guarded(grid: &mut Grid<'_, '_>, n3: usize) -> BTreeMap<String, Vec<f64>> {
    let values = grid.values(&vec![0.0; n3]);
    let mut guard = BTreeMap::new();
    for (k, (_, tag)) in TAGS.iter().enumerate() {
        guard.insert(format!("adjoint_{tag}"), vec![values[k]]);
        guard.insert(format!("relaxed_{tag}"), vec![values[TAGS.len() + k]]);
        guard.insert(format!("root_{tag}"), vec![values[2 * TAGS.len() + k]]);
    }
    guard
}

/// The committed ladders' ratio, R and its bar against the committed
/// arrays, check (a) against the committed directional differences, the
/// sums over atoms, and the guard against a changed `point.json`.
#[test]
fn the_committed_ladders_hold_and_the_guard_fails_on_a_changed_point() {
    let manifest = Manifest::read(SET);
    manifest.stale().unwrap();
    let record = &manifest.doc["record"];
    for (_, tag) in TAGS {
        for array in ARRAYS {
            let name = format!("{array}_{tag}");
            let (shape, v) = read(&format!("k3_{name}.npy"));
            let n3 = shape[1];
            let len = n3.pow(3);
            assert_eq!(shape, [5, n3, n3, n3], "{name}: the layout");
            let layer = |k: usize| v[k * len..(k + 1) * len].to_vec();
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
            let directional = &record[&name]["directional"];
            let (want, want_bar) = (
                directional["value"].as_f64().expect("a value"),
                directional["bar"].as_f64().expect("a bar"),
            );
            let (got, got_bar) = contracted(&r, &bar, &directions(n3));
            let off = (got - want).abs();
            let allowed = 2.0 * (want_bar + got_bar);
            println!(
                "{name}: {} elements resolved, the ratio farthest from 4 {:.3}; max |R| {:.3e}, \
                 its largest bar {:.2e}, {} elements past ten bars; along (u, v, w) {got:+.9e} \
                 against {want:+.9e}, {off:.2e} of {allowed:.2e}; the largest sum over atoms \
                 {:.2e}",
                ratios.resolved,
                ratios.worst,
                max_abs(&r),
                max_abs(&bar),
                r.iter()
                    .zip(&bar)
                    .filter(|(r, b)| r.abs() > 10.0 * **b)
                    .count(),
                atom_sums(&r, n3)
            );
            assert!(
                off <= allowed,
                "{name}: the tensor along (u, v, w) misses the directional difference by {off:e}, \
                 past twice the two bars' sum {allowed:e}"
            );
        }
    }

    let mut doc = manifest.doc.clone();
    let point_json = (doc["inputs"].as_object().unwrap().keys())
        .find(|k| k.ends_with("nevpt2_cubic_point/point.json"))
        .expect("point.json is an input")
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
        "the digest's message names point.json and the command: {e}"
    );
}

/// The functionals at the points against the guard, and the relaxed
/// functional's root share against E_cas.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_functionals_at_the_point_hold_the_guard() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let points = points();
    let f = Functionals::new(&points);
    let n3 = points[0].coordinates();
    let mut grid = Grid::new(&f);
    let guard = guarded(&mut grid, n3);
    for (k, p) in points.iter().enumerate() {
        let root = guard[&format!("root_{}", TAGS[k].1)][0];
        let off = (root - p.e_cas).abs();
        println!(
            "{:?}: the root share {root:+.12e} against E_cas, {off:.2e}; the relaxed \
             functional {:+.12e}",
            p.contraction,
            guard[&format!("relaxed_{}", TAGS[k].1)][0]
        );
        assert!(off <= SAME, "the root share misses E_cas by {off:e}");
    }
    let moved = Manifest::read(SET).hold(&guard, &BARS);
    println!("the guard moved {moved:.2e}");
}

/// The first difference of the functionals' sum against
/// each point's NEVPT2 gradient, within twice its ladder's spread and
/// [`SOLVES`]: every multiplier's convention in one check. The worst
/// over its bar, each point's.
fn the_sum_is_the_gradient(grid: &mut Grid<'_, '_>, points: &[&Point; 2]) -> Vec<f64> {
    let n3 = points[0].coordinates();
    let mut worsts = Vec::new();
    for (k, p) in points.iter().enumerate() {
        let mut worst = 0.0_f64;
        for x in 0..n3 {
            let mut d = [0.0; 3];
            for (d, step) in d.iter_mut().zip(RUNGS) {
                let mut r = vec![0.0; n3];
                let [plus, minus] = [step * H_ADJOINT, -step * H_ADJOINT].map(|s| {
                    r[x] = s;
                    let v = grid.values(&r);
                    v[k] + v[TAGS.len() + k]
                });
                *d = (plus - minus) / (2.0 * step * H_ADJOINT);
            }
            // Its bar is twice the spread plus the solves', not fd's rounding term.
            let (r1, r2) = (extrapolated(d[0], d[1]), extrapolated(d[1], d[2]));
            let off = (r1 - p.nuclear_gradient[x]).abs();
            let allowed = 2.0 * (r1 - r2).abs() + SOLVES;
            worst = worst.max(off / allowed);
            assert!(
                off <= allowed,
                "{:?}: coordinate {x}: the sum's first difference {r1:e} misses the \
                 Lagrangian's gradient {:e} by {off:e}, past {allowed:e}",
                p.contraction,
                p.nuclear_gradient[x]
            );
        }
        println!(
            "{:?}: the sum's first difference against the Lagrangian's gradient, at most {worst:.2} \
             of its bar",
            p.contraction
        );
        worsts.push(worst);
    }
    worsts
}

/// Every functional's third difference over the coordinates' triples, x
/// ≤ y ≤ z filled by symmetry, then along check (a)'s directions, at step
/// `s`, and each point's moved term the same way when `moved`:
/// `[functional]` ([`Grid::values`]' order) and `[moved term]`
/// ([`Grid::moved`]'s).
fn rung(
    grid: &mut Grid<'_, '_>,
    s: f64,
    dirs: &[Vec<f64>; 3],
    moved: bool,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let n3 = dirs[0].len();
    let k = TAGS.len();
    let e = |x: usize| -> Vec<f64> { (0..n3).map(|y| f64::from(u8::from(x == y))).collect() };
    let units: Vec<Vec<f64>> = (0..n3).map(e).collect();
    let mut full = vec![vec![0.0; n3.pow(3) + 1]; 3 * k];
    let mut terms = vec![vec![0.0; n3.pow(3) + 1]; if moved { 2 * k } else { 0 }];
    let mut take = |at: &[usize], d: [&[f64]; 3], grid: &mut Grid<'_, '_>| {
        for (to, v) in full.iter_mut().zip(grid.third(s, d)) {
            at.iter().for_each(|&e| to[e] = v);
        }
        if moved {
            for (to, v) in terms.iter_mut().zip(grid.moved(s, d)) {
                at.iter().for_each(|&e| to[e] = v);
            }
        }
    };
    for x in 0..n3 {
        let start = std::time::Instant::now();
        for y in x..n3 {
            for z in y..n3 {
                let at: Vec<usize> = [
                    (x, y, z),
                    (x, z, y),
                    (y, x, z),
                    (y, z, x),
                    (z, x, y),
                    (z, y, x),
                ]
                .iter()
                .map(|&(a, b, c)| (a * n3 + b) * n3 + c)
                .collect();
                take(&at, [&units[x], &units[y], &units[z]], grid);
            }
        }
        println!(
            "s {s:.3e}, x {x}: {:.1} s, {} geometries so far",
            start.elapsed().as_secs_f64(),
            grid.evaluations
        );
    }
    take(&[n3.pow(3)], [&dirs[0], &dirs[1], &dirs[2]], grid);
    grid.clear();
    (full, terms)
}

/// The generator: the points, the sum's gradient check, every array's
/// ladder over the coordinates and along (u, v, w), each checked first,
/// into `k3_<array>_<tag>.npy` and the manifest into `skeleton.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "the generator's points and refusals, then its files and the manifest that records them"
)]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let start = std::time::Instant::now();
    let points = points();
    let off = (points[0].water.c.iter().zip(&points[1].water.c))
        .fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
    println!("the points' C₀ differ by {off:.2e}");
    assert!(off <= 1e-8, "the points' C₀ differ by {off:e}");
    let f = Functionals::new(&points);
    let n3 = points[0].coordinates();
    let dirs = directions(n3);
    let mut grid = Grid::new(&f);
    let guard = guarded(&mut grid, n3);
    let at_r0 = grid.inputs(&vec![0.0; n3]);
    let scales: Vec<f64> = (0..TAGS.len()).map(|k| f.adjoint_scale(k, at_r0)).collect();
    let e_nuc = at_r0.e_nuc;
    println!("f's terms' magnitudes {scales:?}");
    let gradient = the_sum_is_the_gradient(&mut grid, &points);
    grid.clear();
    // The adjoint's rungs, then the relaxed functional's.
    let steps: Vec<f64> = (RUNGS.iter().map(|r| r * H_ADJOINT))
        .chain(RUNGS.iter().map(|r| r * H_RELAXED))
        .collect();
    let rungs: Vec<_> = (steps.iter())
        .map(|&s| rung(&mut grid, s, &dirs, s >= H_RELAXED))
        .collect();

    let len = n3.pow(3);
    let k = TAGS.len();
    let mut files = vec![nevpt2_cubic::path("point.json")];
    let mut record = serde_json::Map::new();
    let (mut arrays, mut failed) = (Vec::new(), Vec::new());
    for (a, array) in ARRAYS.iter().enumerate() {
        for (p, (_, tag)) in TAGS.iter().enumerate() {
            let name = format!("{array}_{tag}");
            let energy = |f: f64| (f - e_nuc).abs() + e_nuc;
            let (h, scale, from) = match a {
                0 => (H_ADJOINT, scales[p], 0),
                1 | 2 => (
                    H_RELAXED,
                    energy(guard[&format!("relaxed_{tag}")][0]),
                    RUNGS.len(),
                ),
                _ => (
                    H_RELAXED,
                    energy(guard[&format!("root_{tag}")][0]),
                    RUNGS.len(),
                ),
            };
            let sigma = match a {
                1 | 3 => 2.0 * rounding(scale),
                _ => rounding(scale),
            };
            let layers = |range: std::ops::Range<usize>| -> [Vec<f64>; 3] {
                [0, 1, 2].map(|r| {
                    let (full, moved) = &rungs[from + r];
                    match a {
                        0 => full[p][range.clone()].to_vec(),
                        1 => (range.clone())
                            .map(|e| full[k + p][e] - moved[p][e])
                            .collect(),
                        2 => moved[p][range.clone()].to_vec(),
                        3 => (range.clone())
                            .map(|e| full[2 * k + p][e] - moved[k + p][e])
                            .collect(),
                        _ => moved[k + p][range.clone()].to_vec(),
                    }
                })
            };
            let ladder = Ladder {
                h,
                d: layers(0..len),
                sigma,
            };
            let ratios = match ladder.ratios() {
                Ok(ratios) => ratios,
                Err(e) => {
                    println!("{name}: {e}");
                    failed.push(format!("{name}: {e}"));
                    continue;
                }
            };
            let (r, bar) = ladder.richardson();
            let along = Ladder {
                h,
                d: layers(len..len + 1),
                sigma,
            };
            let (dr, dbar) = along.richardson();
            let visible = r
                .iter()
                .zip(&bar)
                .filter(|(r, b)| r.abs() > 10.0 * **b)
                .count();
            println!(
                "{name}: h {h:.3e}, σ {sigma:.2e}, {} elements resolved, the ratio farthest from \
                 4 {:.3}; max |R| {:.3e}, its largest bar {:.2e}, {visible} elements past ten \
                 bars; along (u, v, w) {:+.9e} ± {:.2e}; the largest sum over atoms {:.2e}",
                ratios.resolved,
                ratios.worst,
                max_abs(&r),
                max_abs(&bar),
                dr[0],
                dbar[0],
                atom_sums(&r, n3)
            );
            let mut all = [r, bar].concat();
            for layer in &ladder.d {
                all.extend_from_slice(layer);
            }
            arrays.push((nevpt2_cubic::path(&format!("k3_{name}.npy")), all));
            record.insert(
                name,
                json!({
                    "h": h,
                    "sigma": sigma,
                    "resolved": ratios.resolved,
                    "worst_ratio": ratios.worst,
                    "visible": visible,
                    "directional": {"value": dr[0], "bar": dbar[0]},
                }),
            );
        }
    }
    assert!(failed.is_empty(), "the ratio check failed: {failed:?}");
    for (path, all) in arrays {
        fb_io::npy::write_npy_c(&path, &[5, n3, n3, n3], &all).unwrap();
        files.push(path);
    }
    record.insert(
        "layout".to_owned(),
        json!(
            "[5][3 n_atom]³ C order: R(h), its bar, D(h), D(2h), D(4h); (x 3 n_atom + y) \
             3 n_atom + z"
        ),
    );
    record.insert("gradient_over_its_bar".to_owned(), json!(gradient));
    record.insert("seeds".to_owned(), json!(SEEDS));
    record.insert("geometries".to_owned(), json!(grid.evaluations));
    record.insert(
        "seconds".to_owned(),
        json!(start.elapsed().as_secs_f64().round()),
    );
    Manifest::write(SET, &files, &guard, Value::Object(record));
}

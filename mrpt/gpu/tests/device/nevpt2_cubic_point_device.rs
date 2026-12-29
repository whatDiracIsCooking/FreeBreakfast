//! `common::nevpt2_cubic::point` (tier 4; `docs/nevpt2_cubic.md`, "The one
//! parametrization at third order", "The bars"): the NEVPT2 cubic
//! harness's physical point, the skew water's one-root DF-CASSCF in
//! cc-pVDZ, under SC and PC.
//!
//! - **t_A is the difference of the one parametrization** (check (a)):
//!   t_d = Σ_A d_A t_A along two seeded unit directions d
//!   (`fd::direction`) against the committed five-point central difference
//!   of `Point::inputs_at(s d, s x^d)` (`nevpt2_cubic_point/point_fd.npy`,
//!   the generator below), h_MO, B_MO in the gauge and the root each
//!   within 1e-7 of its block's largest element (`docs/nevpt2_hessian.md`,
//!   "The bars", first row). The step is 2⁻¹³ bohr, set by κ_oo: the
//!   smallest inactive gap, 3.0e-3 Eh, makes max |κ_oo| 37 per bohr, so
//!   f⁽⁵⁾ along the path is up to about 37⁵ |f| ≈ 2e9 with |f| ≈ 33, and
//!   the stencil's truncation h⁴ f⁽⁵⁾ / 30 is 2e-8 hartree, a tenth of the
//!   bar on the largest element, 19; its rounding, about 1.5 ε |f| / h, is
//!   9e-11. At 1e-3 bohr the truncation's 1e-7 of the largest element was
//!   seen.
//! - **Stationarity**: the Lagrangian's Z-vector residual at or under
//!   `water::TOLERANCE` and its gate's six blocks under 1e-8, SC and PC.
//! - **At R₀ and no parameter move** `inputs_at` is the point's h_MO,
//!   B_MO and root within 1e-12 of each block's largest: the host's
//!   transform against the solve's.
//! - **The guard** (`point.json`, `nevpt2_cubic::Manifest`): the inputs'
//!   SHA-256s, and E_cas, E_corr under SC and PC within 1e-9 Eh (two
//!   independently converged solves, `docs/nevpt2_cubic.md`, "The bars"),
//!   ‖g‖ and the Lagrangians' residuals within 1e-10 (both converged under
//!   it), and t_A's projections on fixed random weights within 1e-7 (the
//!   CP columns' 1e-10 residual over projections of order 10²). Its own
//!   case (`the_guard_fails_on_a_changed_input`) holds the committed
//!   manifest and fails it on a changed digest or energy, the message
//!   naming the command.
//!
//! Slow: `the_guard_fails_on_a_changed_input` is its fast representative.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::json;

use crate::common;

use common::fd;
use common::nevpt2_cubic::point::{self, Point};
use common::nevpt2_cubic::{self, Manifest};
use common::nevpt2_water::{self as water, Contraction};
use fb_core::primitives::max_abs;
use fb_core::stencil::FIRST_5;

/// The set.
const SET: &str = "point";
/// The difference's step, bohr, and its directions' seeds.
const H: f64 = 1.0 / 8192.0;
const DIRECTIONS: [u64; 2] = [52_080, 52_081];
/// The guard's projections' seed.
const WEIGHTS: u64 = 52_082;
/// Each block of t_d against the difference, of its largest element.
const BAR: f64 = 1e-7;
/// The inputs at R₀ against the point's, of each block's largest: the
/// host's transform against the solve's.
const ZERO: f64 = 1e-12;
/// The gate's blocks.
const GATE: f64 = 1e-8;
/// The guard's bars by name.
const BARS: [(&str, f64); 7] = [
    ("e_cas", 1e-9),
    ("e_corr_pc", 1e-9),
    ("e_corr_sc", 1e-9),
    ("gradient_norm", 1e-10),
    ("projections", 1e-7),
    ("residual_pc", 1e-10),
    ("residual_sc", 1e-10),
];

/// The guard's values at the two points.
fn guard(sc: &Point, pc: &Point) -> BTreeMap<String, Vec<f64>> {
    let t = &sc.tangents;
    let n3 = sc.coordinates();
    let mut projections = Vec::new();
    for (k, of) in [&t.h_dot, &t.b_dot, &t.kappa, &t.c_dot]
        .into_iter()
        .enumerate()
    {
        let per = of.len() / n3;
        let weight = fd::direction(WEIGHTS + k as u64, per);
        projections.extend((0..n3).map(|x| {
            (of[x * per..(x + 1) * per].iter().zip(&weight))
                .map(|(a, b)| a * b)
                .sum::<f64>()
        }));
    }
    [
        ("e_cas", vec![sc.e_cas]),
        ("e_corr_sc", vec![sc.multipliers.report.energies.total]),
        ("e_corr_pc", vec![pc.multipliers.report.energies.total]),
        ("gradient_norm", vec![sc.gradient_norm]),
        ("residual_sc", vec![sc.multipliers.report.residual]),
        ("residual_pc", vec![pc.multipliers.report.residual]),
        ("projections", projections),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v))
    .collect()
}

/// h_MO, B_MO and the root, one after the other.
fn stacked(h: &[f64], b: &[f64], c: &[f64]) -> Vec<f64> {
    [h, b, c].concat()
}

/// The five-point central difference of the inputs along (d, x^d).
// Each term over W H as it lands, not `accumulate`'s one division.
fn difference(p: &Point, d: &[f64]) -> Vec<f64> {
    let x = p.along(d);
    let mut out: Vec<f64> = Vec::new();
    for &(o, weight) in FIRST_5.points() {
        let (o, weight) = (f64::from(o), f64::from(weight));
        let s = o * H;
        let scale = |v: &[f64]| v.iter().map(|x| s * x).collect::<Vec<f64>>();
        let at = p.inputs_at(&scale(d), (&scale(&x.kappa), &scale(&x.c_dot)));
        let v = stacked(&at.h_mo, &at.b_mo, &at.root);
        out.resize(v.len(), 0.0);
        for (o, v) in out.iter_mut().zip(v) {
            *o += weight * v / (f64::from(FIRST_5.denominator()) * H);
        }
    }
    out
}

/// The two points, timed.
fn points() -> (&'static Point, &'static Point) {
    let start = std::time::Instant::now();
    let sc = Point::build(Contraction::Sc);
    println!("the SC point: {:.1} s", start.elapsed().as_secs_f64());
    let start = std::time::Instant::now();
    let pc = Point::build(Contraction::Pc);
    println!("the PC point: {:.1} s", start.elapsed().as_secs_f64());
    (sc, pc)
}

/// Each block of `t` against `want`, of its largest element; the worst.
fn blocks(t: &[f64], want: &[f64], lens: [usize; 3]) -> [f64; 3] {
    let mut at = 0;
    lens.map(|len| {
        let (t, w) = (&t[at..at + len], &want[at..at + len]);
        at += len;
        let off = t
            .iter()
            .zip(w)
            .fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
        println!(
            "  a block of {len}: max |t| {:.3e}, max |difference| {:.3e}",
            max_abs(t),
            max_abs(w)
        );
        off / max_abs(w)
    })
}

/// Every check over the two points (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_point_is_stationary_and_its_tangents_are_the_difference() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let (sc, pc) = points();
    stationary_and_the_difference(SET, sc, pc);
}

/// The module's checks over a case's two points, against the set `set`'s
/// manifest and its `<set>_fd.npy`.
///
/// # Panics
/// If one fails.
pub(crate) fn stationary_and_the_difference(set: &str, sc: &Point, pc: &Point) {
    let manifest = Manifest::read(set);
    let moved = manifest.hold(&guard(sc, pc), &BARS);
    println!("the guard moved {moved:.2e}");

    for p in [sc, pc] {
        let r = &p.multipliers.report;
        println!(
            "{:?}: E_cas {:.12}, E_corr {:.12}, ‖g‖ {:.1e}; the Z-vector: {} products, residual \
             {:.1e}; the gate's blocks {:?}; max |z^c| {:.3e}, the smallest inactive gap {:.3e}",
            p.contraction,
            p.e_cas,
            r.energies.total,
            p.gradient_norm,
            r.products,
            r.residual,
            r.asymmetry,
            r.multipliers.max_z,
            r.multipliers.min_gap
        );
        assert!(
            r.residual <= water::TOLERANCE,
            "{:?}: the Z-vector's residual is {:e}",
            p.contraction,
            r.residual
        );
        for (block, value) in r.asymmetry.iter().enumerate() {
            assert!(
                *value < GATE,
                "{:?}: the gate's block {block} is {value:e}",
                p.contraction
            );
        }
    }

    let fd_path = nevpt2_cubic::path(&format!("{set}_fd.npy"));
    let again = |e: &dyn std::fmt::Display| -> ! {
        panic!(
            "{}: {e}; write it with `{}`",
            fd_path.display(),
            nevpt2_cubic::command(set)
        )
    };
    let shape = fb_io::npy::read_npy_shape(&fd_path).unwrap_or_else(|e| again(&e));
    let mut want = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(&fd_path, &shape, &mut want).unwrap_or_else(|e| again(&e));
    let n3 = sc.coordinates();
    let len = want.len() / DIRECTIONS.len();
    let zero = vec![0.0; sc.tangents.kappa.len() / n3];
    let at = sc.inputs_at(&vec![0.0; n3], (&zero, &vec![0.0; sc.root.len()]));
    let off = blocks(
        &stacked(&at.h_mo, &at.b_mo, &at.root),
        &stacked(&sc.h_mo, &sc.b_mo, &sc.root),
        [sc.h_mo.len(), sc.b_mo.len(), sc.root.len()],
    );
    println!(
        "the inputs at R₀ against the point's, of their largest: {:.1e}, {:.1e}, {:.1e}",
        off[0], off[1], off[2]
    );
    assert!(
        off.iter().all(|&x| x <= ZERO),
        "the inputs at R₀ are not the point's"
    );
    for (k, seed) in DIRECTIONS.into_iter().enumerate() {
        let t = sc.along(&fd::direction(seed, n3));
        let lens = [t.h_dot.len(), t.b_dot.len(), t.c_dot.len()];
        assert_eq!(lens.iter().sum::<usize>(), len, "the difference's layout");
        let off = blocks(
            &stacked(&t.h_dot, &t.b_dot, &t.c_dot),
            &want[k * len..(k + 1) * len],
            lens,
        );
        println!(
            "direction {seed}: h_MO, B_MO and the root off by {:.2e}, {:.2e}, {:.2e} of their largest",
            off[0], off[1], off[2]
        );
        for (name, off) in ["h_MO", "B_MO", "the root"].into_iter().zip(off) {
            assert!(
                off <= BAR,
                "direction {seed}: {name}'s t misses the difference by {off:e}"
            );
        }
    }
}

/// The guard holds the committed manifest and fails it on a changed input.
#[test]
fn the_guard_fails_on_a_changed_input() {
    assert_eq!(
        fd::sha256(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "FIPS 180-4's example"
    );
    the_guard_holds_and_fails_on_a_changed_input(SET);
}

/// The set `set`'s guard holds its committed manifest and fails it on a
/// changed energy and a changed input's digest.
///
/// # Panics
/// If it does not.
pub(crate) fn the_guard_holds_and_fails_on_a_changed_input(set: &str) {
    let manifest = Manifest::read(set);
    manifest.stale().unwrap();
    let recorded: BTreeMap<String, Vec<f64>> = (manifest.doc["guard"].as_object().unwrap().iter())
        .map(|(k, v)| {
            let v = v
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect();
            (k.clone(), v)
        })
        .collect();
    assert_eq!(manifest.moved(&recorded, &BARS), Ok(0.0));
    let command = nevpt2_cubic::command(set);

    let mut changed = recorded.clone();
    changed.get_mut("e_cas").unwrap()[0] += 2e-9;
    let e = manifest.moved(&changed, &BARS).unwrap_err();
    assert!(
        e.contains(&command),
        "the energy's message names the command: {e}"
    );

    let mut doc = manifest.doc.clone();
    let first = doc["inputs"]
        .as_object()
        .unwrap()
        .keys()
        .next()
        .unwrap()
        .clone();
    doc["inputs"][&first] = json!("0".repeat(64));
    let e = Manifest {
        set: set.to_owned(),
        doc,
    }
    .stale()
    .unwrap_err();
    assert!(
        e.contains(&command) && e.contains(&first),
        "the digest's message names the input and the command: {e}"
    );
}

/// The generator: the two points, the difference along each direction
/// into `point_fd.npy` and the manifest into `point.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let (sc, pc) = points();
    write(SET, sc, pc, serde_json::Map::new());
}

/// The set `set`'s generator over a case's two points: the difference
/// along each direction into `<set>_fd.npy` and the manifest into
/// `<set>.json`, `more` in its record beside the module's.
///
/// # Panics
/// If a file cannot be written.
pub(crate) fn write(
    set: &str,
    sc: &Point,
    pc: &Point,
    more: serde_json::Map<String, serde_json::Value>,
) {
    let n3 = sc.coordinates();
    let mut all = Vec::new();
    for seed in DIRECTIONS {
        let start = std::time::Instant::now();
        all.extend(difference(sc, &fd::direction(seed, n3)));
        println!("direction {seed}: {:.1} s", start.elapsed().as_secs_f64());
    }
    let fd_file = format!("{set}_fd.npy");
    let fd_path = nevpt2_cubic::path(&fd_file);
    let shape = [DIRECTIONS.len(), all.len() / DIRECTIONS.len()];
    fb_io::npy::write_npy_c(&fd_path, &shape, &all).unwrap();
    println!("wrote {}", fd_path.display());
    let r = (&sc.multipliers.report, &pc.multipliers.report);
    let case = sc.case;
    let mut record = json!({
        "case": case.name,
        "start": case.start,
        "bases": [case.bases.0, case.bases.1],
        "pc_floor": point::PC_FLOOR,
        "difference": {"file": fd_file, "h": H, "directions": DIRECTIONS, "layout": ["h_mo", "b_mo", "root"]},
        "projections": {"seed": WEIGHTS, "of": ["h_dot", "b_dot", "kappa", "c_dot"]},
        "products": {"sc": r.0.products, "pc": r.1.products},
        "max_zc": {"sc": r.0.multipliers.max_z, "pc": r.1.multipliers.max_z},
        "min_gap": r.0.multipliers.min_gap,
        "max_kappa_oo": sc.tangents.max_kappa_oo,
        "nuclear_gradient": {"sc": sc.nuclear_gradient, "pc": pc.nuclear_gradient},
    });
    record.as_object_mut().expect("an object").extend(more);
    let mut files = case.inputs();
    files.push(fd_path);
    Manifest::write(set, &files, &guard(sc, pc), record);
}

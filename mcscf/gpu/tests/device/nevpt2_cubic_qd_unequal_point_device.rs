//! `common::nevpt2_cubic::qd::point` (tier 4; `docs/nevpt2_cubic.md`, "A
//! QD state", "The one parametrization at third order", "The bars"): the
//! NEVPT2 cubic harness's SA-3 QD point at fixed unequal weights, the skew
//! H₂CO's CAS(4,3) at (0.5, 0.3, 0.2) in cc-pVDZ, its set
//! `qd_unequal_point`.
//!
//! - **t_A is the difference of the one parametrization** (check (a)):
//!   t_d = Σ_A d_A t_A along two seeded unit directions d
//!   (`fd::direction`, the one-root point's seeds) against the committed
//!   five-point central difference of `Point::inputs_at(s d, s x^d)`
//!   (`nevpt2_cubic_point/qd_unequal_point_fd.npy`, the generator below),
//!   h_MO, B_MO in the gauge (its rows p ≤ q) and every root each within
//!   1e-7 of its block's largest element (`docs/nevpt2_hessian.md`, "The
//!   bars", first row), at the one-root point's step, 2⁻¹³ bohr, which
//!   max |κ_oo| sets: 26 per bohr here against the water's 37, so the
//!   truncation is under the water's 2e-8 of |f|. The tangents are the
//!   inputs' and take no contraction, so one point serves SC and PC, and
//!   the skew H₂CO is C₁, so the directions are full.
//! - **Stationarity**: the SA solve's ‖g_SA‖ under
//!   `water::SA_POINT_TOL_GRAD`, every CP column's unreduced residual at
//!   or under `water::TOLERANCE`; the inputs at R₀ the point's within
//!   1e-12 of each block's largest.
//! - **The guard** (`qd_unequal_point.json`, `nevpt2_cubic::Manifest`):
//!   the inputs' SHA-256s, the committed start's among them; the weights
//!   exactly; the roots' energies, V_nn included, within 1e-9 Eh (two
//!   independently converged solves); ‖g_SA‖ and the largest CP residual
//!   within 1e-10 (both converged under it); t_A's projections on fixed
//!   random weights within 1e-7. Its fast case holds the committed
//!   manifest and fails it on a changed energy or digest, the message
//!   naming the command.
//! - **The start** (`writes_the_start`): `nevpt2_points/`'
//!   `scf_h2co_skew_ccpvdz_core6_cas3_2a2b_w0.5-0.3-0.2`, the tree's own
//!   SA-3 from `scf.json`'s `h2co_skew_ccpvdz` to |g| < 1e-11
//!   (`nevpt2_reference`'s writer, under `common::fd`'s guard); the point's
//!   solve from it converges at once, and its digest is the manifest's.
//!
//! Slow: `the_qd_unequal_guard_fails_on_a_changed_input` is its fast
//! representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::json;

use crate::common;
use crate::nevpt2_reference::{self, Ask, Reference, System};

use common::fd;
use common::nevpt2_cubic::qd::point::{Point, UNEQUAL};
use common::nevpt2_cubic::{self, Manifest};
use common::water;

/// The set.
const SET: &str = "qd_unequal_point";
/// The difference's step, bohr, and its directions' seeds: the one-root
/// point's.
const H: f64 = 1.0 / 8192.0;
const DIRECTIONS: [u64; 2] = [52_080, 52_081];
/// The guard's projections' seed.
const WEIGHTS: u64 = 56_050;
/// Each block of t_d against the difference, of its largest element.
const BAR: f64 = 1e-7;
/// The inputs at R₀ against the point's, of each block's largest.
const ZERO: f64 = 1e-12;
/// The guard's bars by name.
const BARS: [(&str, f64); 5] = [
    ("energies", 1e-9),
    ("gradient_norm", 1e-10),
    ("projections", 1e-7),
    ("residual", 1e-10),
    ("weights", 0.0),
];

/// The guard's values at the point.
fn guard(p: &Point) -> BTreeMap<String, Vec<f64>> {
    let t = &p.tangents;
    let n3 = p.coordinates();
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
    let residual = (p.responses.residuals.iter()).fold(0.0_f64, |l, r| l.max(*r));
    [
        ("energies", p.energies.clone()),
        ("gradient_norm", vec![p.gradient_norm]),
        ("projections", projections),
        ("residual", vec![residual]),
        ("weights", p.weights.clone()),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v))
    .collect()
}

/// h_MO, B_MO's rows p ≤ q (B_Q is symmetric in its orbital pair, so they
/// are the whole of it, and the committed difference fits the hook's cap)
/// and the roots, one after the other.
fn stacked(h: &[f64], b: &[f64], c: &[f64]) -> Vec<f64> {
    let m = h.len().isqrt();
    let q = b.len() / h.len();
    let rows = (0..m).flat_map(|p| (p..m).map(move |r| p * m + r));
    let upper = rows.flat_map(|row| b[row * q..(row + 1) * q].iter().copied());
    h.iter()
        .copied()
        .chain(upper)
        .chain(c.iter().copied())
        .collect()
}

/// The stacked blocks' lengths at `n_mo²` h and `n_aux n_mo²` B.
fn lens(h: usize, b: usize, c: usize) -> [usize; 3] {
    let m = h.isqrt();
    [h, b / h * m * (m + 1) / 2, c]
}

/// The five-point central difference of the inputs along (d, x^d).
fn difference(p: &Point, d: &[f64]) -> Vec<f64> {
    let x = p.along(d);
    let mut out: Vec<f64> = Vec::new();
    for (o, weight) in [(-2.0, 1.0), (-1.0, -8.0), (1.0, 8.0), (2.0, -1.0)] {
        let s = o * H;
        let scale = |v: &[f64]| v.iter().map(|x| s * x).collect::<Vec<f64>>();
        let at = p.inputs_at(&scale(d), (&scale(&x.kappa), &scale(&x.c_dot)));
        let v = stacked(&at.h_mo, &at.b_mo, &at.root);
        out.resize(v.len(), 0.0);
        for (o, v) in out.iter_mut().zip(v) {
            *o += weight * v / (12.0 * H);
        }
    }
    out
}

fn largest(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |l, x| l.max(x.abs()))
}

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::unequal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

/// Each block of `t` against `want`, of its largest element.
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
            largest(t),
            largest(w)
        );
        off / largest(w)
    })
}

/// Every check over the point (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_unequal_point_is_stationary_and_its_tangents_are_the_difference() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let p = point();
    let manifest = Manifest::read(SET);
    let moved = manifest.hold(&guard(&p), &BARS);
    println!("the guard moved {moved:.2e}");

    let residual = (p.responses.residuals.iter()).fold(0.0_f64, |l, r| l.max(*r));
    println!(
        "E {:?}, ‖g_SA‖ {:.1e}; the CP solve: products {:?}, largest residual {residual:.1e}; max \
         |κ_oo| {:.3e}, max |Θ| {:.3e}",
        p.energies,
        p.gradient_norm,
        p.responses.products,
        p.tangents.max_kappa_oo,
        largest(&p.responses.theta)
    );
    assert!(
        p.gradient_norm <= water::SA_POINT_TOL_GRAD,
        "‖g_SA‖ is {:e}",
        p.gradient_norm
    );
    assert!(
        residual <= water::TOLERANCE,
        "a CP column's residual is {residual:e}"
    );

    let fd_path = nevpt2_cubic::path(&format!("{SET}_fd.npy"));
    let again = |e: &dyn std::fmt::Display| -> ! {
        panic!(
            "{}: {e}; write it with `{}`",
            fd_path.display(),
            nevpt2_cubic::command(SET)
        )
    };
    let shape = fb_io::npy::read_npy_shape(&fd_path).unwrap_or_else(|e| again(&e));
    let mut want = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(&fd_path, &shape, &mut want).unwrap_or_else(|e| again(&e));
    let n3 = p.coordinates();
    let len = want.len() / DIRECTIONS.len();
    let zero = vec![0.0; p.tangents.kappa.len() / n3];
    let at = p.inputs_at(&vec![0.0; n3], (&zero, &vec![0.0; p.roots.len()]));
    let off = blocks(
        &stacked(&at.h_mo, &at.b_mo, &at.root),
        &stacked(&p.h_mo, &p.b_mo, &p.roots),
        lens(p.h_mo.len(), p.b_mo.len(), p.roots.len()),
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
        let t = p.along(&fd::direction(seed, n3));
        let lens = lens(t.h_dot.len(), t.b_dot.len(), t.c_dot.len());
        assert_eq!(lens.iter().sum::<usize>(), len, "the difference's layout");
        let off = blocks(
            &stacked(&t.h_dot, &t.b_dot, &t.c_dot),
            &want[k * len..(k + 1) * len],
            lens,
        );
        println!(
            "direction {seed}: h_MO, B_MO and the roots off by {:.2e}, {:.2e}, {:.2e} of their \
             largest",
            off[0], off[1], off[2]
        );
        for (name, off) in ["h_MO", "B_MO", "the roots"].into_iter().zip(off) {
            assert!(
                off <= BAR,
                "direction {seed}: {name}'s t misses the difference by {off:e}"
            );
        }
    }
}

/// The guard holds the committed manifest and fails it on a changed energy
/// and a changed input's digest.
#[test]
fn the_qd_unequal_guard_fails_on_a_changed_input() {
    let manifest = Manifest::read(SET);
    manifest.stale().unwrap();
    let recorded: BTreeMap<String, Vec<f64>> = (manifest.doc["guard"].as_object().unwrap().iter())
        .map(|(k, v)| {
            let v = (v.as_array().unwrap().iter())
                .map(|x| x.as_f64().unwrap())
                .collect();
            (k.clone(), v)
        })
        .collect();
    assert_eq!(manifest.moved(&recorded, &BARS), Ok(0.0));
    assert_eq!(recorded["weights"], UNEQUAL, "the set's weights");
    let command = nevpt2_cubic::command(SET);

    let mut changed = recorded.clone();
    changed.get_mut("energies").unwrap()[2] += 2e-9;
    let e = manifest.moved(&changed, &BARS).unwrap_err();
    assert!(
        e.contains(&command),
        "the energy's message names the command: {e}"
    );

    let start = "tests/data/nevpt2_points/scf_h2co_skew_ccpvdz_core6_cas3_2a2b_w0.5-0.3-0.2_c.npy";
    assert!(
        manifest.doc["inputs"].get(start).is_some(),
        "the start's digest is an input"
    );
    let mut doc = manifest.doc.clone();
    doc["inputs"][start] = json!("0".repeat(64));
    let e = Manifest {
        set: SET.to_owned(),
        doc,
    }
    .stale()
    .unwrap_err();
    assert!(
        e.contains(&command) && e.contains(start),
        "the digest's message names the input and the command: {e}"
    );
}

/// The start's generator: the SA-3 from `scf.json`'s row, written under
/// `nevpt2_points/` by `nevpt2_reference`'s CASSCF under the guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_start() {
    if !fd::writing() {
        return;
    }
    let answer = nevpt2_reference::run(Ask {
        system: System::scf("h2co_skew_ccpvdz", (3, 4)),
        reference: Reference::Casscf {
            roots: UNEQUAL.len(),
            weights: UNEQUAL.to_vec(),
            beta: None,
        },
        variants: Vec::new(),
        qd: false,
    });
    println!("the start's energies {:?}", answer.energies);
}

/// The generator: the point, the difference along each direction into
/// `qd_unequal_point_fd.npy` and the manifest into `qd_unequal_point.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let p = point();
    let n3 = p.coordinates();
    let mut all = Vec::new();
    for seed in DIRECTIONS {
        let start = std::time::Instant::now();
        all.extend(difference(&p, &fd::direction(seed, n3)));
        println!("direction {seed}: {:.1} s", start.elapsed().as_secs_f64());
    }
    let fd_file = format!("{SET}_fd.npy");
    let fd_path = nevpt2_cubic::path(&fd_file);
    let shape = [DIRECTIONS.len(), all.len() / DIRECTIONS.len()];
    fb_io::npy::write_npy_c(&fd_path, &shape, &all).unwrap();
    println!("wrote {}", fd_path.display());
    let case = p.case;
    let record = json!({
        "case": case.name,
        "start": case.start,
        "bases": [case.bases.0, case.bases.1],
        "weights": p.weights,
        "difference": {"file": fd_file, "h": H, "directions": DIRECTIONS, "layout": ["h_mo", "b_mo rows p <= q", "roots"]},
        "projections": {"seed": WEIGHTS, "of": ["h_dot", "b_dot", "kappa", "c_dot"]},
        "products": p.responses.products,
        "max_kappa_oo": p.tangents.max_kappa_oo,
        "max_theta": largest(&p.responses.theta),
    });
    let mut files = case.inputs();
    files.push(fd_path);
    Manifest::write(SET, &files, &guard(&p), record);
}

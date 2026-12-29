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
//! - **The QD state and L[W^P]** (SC and PC, PC at `point::PC_FLOOR`):
//!   the Z-vector's unreduced residual at or under `water::TOLERANCE`; L
//!   at the point within `water::TOLERANCE` of E_P, H_eff's eigenvalue
//!   (V_nn included): E[W^P] is E_P, and each multiplier's term is its
//!   multiplier times a constraint the SA solve holds to ‖g_SA‖ about
//!   1e-13; and L stationary (check (a) on the multipliers): the committed
//!   five-point difference of `Point::lagrangian` along two seeded
//!   parameter directions (κ over every pair, ċ the roots' part of a
//!   seeded x^u) at or under 1e-7 of ‖(b_o, b_c, b_Θ)‖, at the step
//!   2⁻¹⁴. PC's truncation sets it: at `point::PC_FLOOR` its modes near
//!   the floor make L's fifth derivative large, and its difference along
//!   56060 fell as h⁴ from 3.1e-5 at 2⁻¹¹ to 9.1e-8 at 2⁻¹³ and 4.7e-9 at
//!   2⁻¹⁴ (SC's 1.5e-10 there), each L rounded to about 1e-14 of its 114
//!   Eh, so the difference to about 1e-9. PC's dropped counts are the
//!   point's at every stencil point (`Point::lagrangian` refuses another).
//! - **The guard** (`qd_unequal_point.json`, `nevpt2_cubic::Manifest`):
//!   the inputs' SHA-256s, the committed start's among them; the weights
//!   exactly; the roots' energies, V_nn included, within 1e-9 Eh (two
//!   independently converged solves); ‖g_SA‖ and the largest CP residual
//!   within 1e-10 (both converged under it); t_A's projections on fixed
//!   random weights within 1e-7; each contraction's H_eff, its
//!   eigenvalues, L at the point and state P's gap within 1e-9 Eh, state
//!   P and PC's dropped counts exactly, the Z-vector's residual within
//!   1e-10 and state P's gradient within 1e-8 Eh/bohr. Its fast case
//!   holds the committed manifest, state P and its gap recorded, and fails
//!   it on a changed energy or digest, the message naming the command.
//! - **The start** (`writes_the_start`): `nevpt2_points/`'
//!   `scf_h2co_skew_ccpvdz_core6_cas3_2a2b_w0.5-0.3-0.2`, the tree's own
//!   SA-3 from `scf.json`'s `h2co_skew_ccpvdz` to |g| < 1e-11
//!   (`nevpt2_reference`'s writer, under `common::fd`'s guard); the point's
//!   solve from it converges at once, and its digest is the manifest's.
//!
//! Slow: `the_qd_unequal_guard_fails_on_a_changed_input` is its fast
//! representative.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::json;

use crate::common;
use crate::nevpt2_reference::{self, Ask, Reference, System};

use common::fd;
use common::nevpt2_cubic::qd::point::{CONTRACTIONS, Point, UNEQUAL, turned};
use common::nevpt2_cubic::{self, Manifest};
use common::nevpt2_water::{self as water, Contraction};
use fb_core::primitives::max_abs;
use fb_core::primitives::triangle_len;
use fb_core::stencil::FIRST_5;

/// The set.
const SET: &str = "qd_unequal_point";
/// The difference's step, bohr, and its directions' seeds: the one-root
/// point's.
pub(crate) const H: f64 = 1.0 / 8192.0;
pub(crate) const DIRECTIONS: [u64; 2] = [52_080, 52_081];
/// The guard's projections' seed.
pub(crate) const WEIGHTS: u64 = 56_050;
/// Each block of t_d against the difference, of its largest element.
pub(crate) const BAR: f64 = 1e-7;
/// The inputs at R₀ against the point's, of each block's largest.
pub(crate) const ZERO: f64 = 1e-12;
/// The guard's bars by name: the point's, then each contraction's
/// ([`QD_BARS`]) under its prefix.
const BARS: [(&str, f64); 5] = [
    ("energies", 1e-9),
    ("gradient_norm", 1e-10),
    ("projections", 1e-7),
    ("residual", 1e-10),
    ("weights", 0.0),
];
/// A contraction's: H_eff, its eigenvalues and L at the point as the
/// energies (Eh), state P exactly, its gap as an energy, the Z-vector's
/// residual as the CP solve's, state P's gradient (Eh/bohr) and PC's
/// dropped counts exactly.
const QD_BARS: [(&str, f64); 7] = [
    ("dropped", 0.0),
    ("eigenvalues", 1e-9),
    ("gradient", 1e-8),
    ("h_eff", 1e-9),
    ("lagrangian", 1e-9),
    ("residual", 1e-10),
    ("state", 1e-9),
];
/// The stationarity difference's step, 2⁻¹⁴, and its parameter
/// directions' seeds: κ's at the seed, ċ's coordinate weights at the
/// seed + 1.
const STEP: f64 = 0.000_061_035_156_25;
pub(crate) const PARAMETERS: [u64; 2] = [56_060, 56_062];
/// L's derivative along a parameter direction, of the source's norm.
pub(crate) const STATIONARY: f64 = 1e-7;
/// L at the point against E_P, Eh: the multipliers' terms at the SA
/// solve's ‖g_SA‖ and the roots' residuals, under the Z-vector's
/// tolerance.
pub(crate) const AT_E_P: f64 = water::TOLERANCE;

/// Every bar by name.
pub(crate) fn bars() -> Vec<(String, f64)> {
    let mut all: Vec<(String, f64)> = BARS.iter().map(|(k, v)| ((*k).to_owned(), *v)).collect();
    for c in CONTRACTIONS {
        all.extend(QD_BARS.iter().map(|(k, v)| (format!("{}_{k}", key(c)), *v)));
    }
    all
}

/// The contraction's prefix.
pub(crate) fn key(c: Contraction) -> &'static str {
    match c {
        Contraction::Sc => "sc",
        Contraction::Pc => "pc",
    }
}

/// The guard's values at the point.
pub(crate) fn guard(p: &Point) -> BTreeMap<String, Vec<f64>> {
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
    let mut guard: BTreeMap<String, Vec<f64>> = [
        ("energies", p.energies.clone()),
        ("gradient_norm", vec![p.gradient_norm]),
        ("projections", projections),
        ("residual", vec![residual]),
        ("weights", p.weights.clone()),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v))
    .collect();
    for qd in &p.qd {
        let at = key(qd.contraction);
        let counts = qd.dropped.iter().map(|&d| d as f64).collect();
        for (k, v) in [
            ("dropped", counts),
            ("eigenvalues", qd.eigenvalues.clone()),
            ("gradient", qd.gradient.clone()),
            ("h_eff", qd.h_eff.clone()),
            ("lagrangian", vec![qd.terms[0]]),
            ("residual", vec![qd.residual]),
            ("state", vec![qd.state as f64, qd.gap]),
        ] {
            guard.insert(format!("{at}_{k}"), v);
        }
    }
    guard
}

/// A parameter direction at the point: κ `seed`'s antisymmetric `n_mo²`
/// of unit Frobenius norm over every pair, and ċ the roots' part of x^u,
/// u `seed + 1`'s coordinate weights, of unit norm: a seeded combination
/// of the CP columns' root tangents, singlets that turn every pair.
pub(crate) fn parameter(p: &Point, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let m = p.water.n_mo;
    let v = fd::direction(seed, m * m);
    let mut k = vec![0.0; m * m];
    for q in 0..m {
        for pp in q + 1..m {
            k[pp + m * q] = v[pp + m * q];
            k[q + m * pp] = -v[pp + m * q];
        }
    }
    let unit = |x: Vec<f64>| {
        let norm = x.iter().map(|x| x * x).sum::<f64>().sqrt();
        x.into_iter().map(|x| x / norm).collect::<Vec<f64>>()
    };
    let c_dot = p.along(&fd::direction(seed + 1, p.coordinates())).c_dot;
    (unit(k), unit(c_dot))
}

/// The point moved by `t` along `(kappa, c_dot)`: C₀ e^{t κ} and
/// e^{t 𝒦} over the roots (`turned`).
pub(crate) fn moved_by(
    p: &Point,
    (kappa, c_dot): (&[f64], &[f64]),
    t: f64,
) -> (Vec<f64>, Vec<f64>) {
    let (m, n) = (p.water.n_mo, p.water.c.len() / p.water.n_mo);
    let scaled: Vec<f64> = c_dot.iter().map(|x| t * x).collect();
    (
        common::rotated(&p.water.c, n, m, kappa, t),
        turned(&p.roots, p.weights.len(), &scaled),
    )
}

/// h_MO, B_MO's rows p ≤ q (B_Q is symmetric in its orbital pair, so they
/// are the whole of it, and the committed difference fits the hook's cap)
/// and the roots, one after the other.
pub(crate) fn stacked(h: &[f64], b: &[f64], c: &[f64]) -> Vec<f64> {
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
pub(crate) fn lens(h: usize, b: usize, c: usize) -> [usize; 3] {
    let m = h.isqrt();
    [h, b / h * triangle_len(m), c]
}

/// The five-point central difference of the inputs along (d, x^d).
pub(crate) fn difference(p: &Point, d: &[f64]) -> Vec<f64> {
    let x = p.along(d);
    let mut out: Vec<f64> = Vec::new();
    // Each term over W h as it lands, not accumulate's one division.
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

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::unequal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

/// Each block of `t` against `want`, of its largest element.
pub(crate) fn blocks(t: &[f64], want: &[f64], lens: [usize; 3]) -> [f64; 3] {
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

/// Every check over the point (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "every check over the one point, which is the case's whole cost"
)]
fn the_qd_unequal_point_is_stationary_and_its_tangents_are_the_difference() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let p = point();
    let manifest = Manifest::read(SET);
    let all = bars();
    let named: Vec<(&str, f64)> = all.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    let moved = manifest.hold(&guard(&p), &named);
    println!("the guard moved {moved:.2e}");

    let residual = (p.responses.residuals.iter()).fold(0.0_f64, |l, r| l.max(*r));
    println!(
        "E {:?}, ‖g_SA‖ {:.1e}; the CP solve: products {:?}, largest residual {residual:.1e}; max \
         |κ_oo| {:.3e}, max |Θ| {:.3e}",
        p.energies,
        p.gradient_norm,
        p.responses.products,
        p.tangents.max_kappa_oo,
        max_abs(&p.responses.theta)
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

    // Each contraction's state and its Lagrangian.
    let record = &manifest.doc["record"]["stationarity"];
    for qd in &p.qd {
        let at = key(qd.contraction);
        let e_p = qd.eigenvalues[qd.state];
        println!(
            "{at}: H_eff's eigenvalues {:?}, state P {} (gap {:.4e}); the Z-vector: residual \
             {:.1e} in {} products, the gate's blocks {:?}, τ {:.1e}; L {:.12} against E_P {e_p:.12} \
             ({:.1e}), terms {:?}, ‖b‖ {:.3e}, Θ {:?}, dropped {:?}; state P's gradient {:?}",
            qd.eigenvalues,
            qd.state,
            qd.gap,
            qd.residual,
            qd.products,
            qd.asymmetry,
            qd.tau,
            qd.terms[0],
            qd.terms[0] - e_p,
            qd.terms,
            qd.norm,
            qd.theta,
            qd.dropped,
            qd.gradient
        );
        assert!(
            qd.residual <= water::TOLERANCE,
            "{at}: the Z-vector's residual is {:e}",
            qd.residual
        );
        assert!(
            (qd.terms[0] - e_p).abs() <= AT_E_P,
            "{at}: L at the point is {} off E_P",
            qd.terms[0] - e_p
        );
        let differences = record[at]
            .as_array()
            .expect("the committed stationarity difference");
        assert_eq!(
            differences.len(),
            PARAMETERS.len(),
            "a difference a direction"
        );
        for (seed, d) in PARAMETERS.into_iter().zip(differences) {
            let d = d[0].as_f64().expect("L's difference");
            let off = d.abs() / qd.norm;
            println!("{at}: along {seed}, dL {d:.3e}, of ‖b‖ {off:.2e}");
            assert!(
                off <= STATIONARY,
                "{at}: L is not stationary along {seed}: dL {d:e}, ‖b‖ {:e}",
                qd.norm
            );
        }
    }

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
    let all = bars();
    let named: Vec<(&str, f64)> = all.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    assert_eq!(manifest.moved(&recorded, &named), Ok(0.0));
    assert_eq!(recorded["weights"], UNEQUAL, "the set's weights");
    for c in CONTRACTIONS {
        let state = &recorded[&format!("{}_state", key(c))];
        assert!(
            state[0] < UNEQUAL.len() as f64 && state[1] > 0.0,
            "{}'s state P and its smallest gap are recorded: {state:?}",
            key(c)
        );
    }
    let command = nevpt2_cubic::command(SET);

    let mut changed = recorded.clone();
    changed.get_mut("energies").unwrap()[2] += 2e-9;
    let e = manifest.moved(&changed, &named).unwrap_err();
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
    let zero = vec![0.0; n3];
    let mut stationarity = serde_json::Map::new();
    for qd in &p.qd {
        let start = std::time::Instant::now();
        let mut per = Vec::new();
        for seed in PARAMETERS {
            let (kappa, c_dot) = parameter(&p, seed);
            let stencil = FIRST_5.points();
            let at: Vec<(Vec<f64>, Vec<f64>)> = (stencil.iter())
                .map(|&(o, _)| moved_by(&p, (&kappa, &c_dot), f64::from(o) * STEP))
                .collect();
            let values = p.lagrangian(qd, &zero, &at);
            let mut d = [0.0; 7];
            // Each term over W h as it lands, not accumulate's one division.
            for (&(_, weight), v) in stencil.iter().zip(&values) {
                for (d, v) in d.iter_mut().zip(v) {
                    *d += f64::from(weight) * v / (f64::from(FIRST_5.denominator()) * STEP);
                }
            }
            per.push(d.to_vec());
        }
        println!(
            "{}: the stationarity differences {per:?}, {:.1} s",
            key(qd.contraction),
            start.elapsed().as_secs_f64()
        );
        stationarity.insert(key(qd.contraction).to_owned(), json!(per));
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
        "max_theta": max_abs(&p.responses.theta),
        "stationarity": {"step": STEP, "parameters": PARAMETERS, "of": "L's terms, QdTerms::all's order", "sc": stationarity["sc"], "pc": stationarity["pc"]},
        "states": p.qd.iter().map(|qd| json!({
            "contraction": key(qd.contraction),
            "h_eff": qd.h_eff,
            "eigenvalues": qd.eigenvalues,
            "eigenvectors": qd.eigenvectors,
            "state": qd.state,
            "gap": qd.gap,
            "residual": qd.residual,
            "tau": qd.tau,
            "products": qd.products,
            "asymmetry": qd.asymmetry,
            "gradient_norm": p.gradient_norm,
            "dropped": qd.dropped,
            "gradient": qd.gradient,
        })).collect::<Vec<_>>(),
    });
    let mut files = case.inputs();
    files.push(fd_path);
    Manifest::write(SET, &files, &guard(&p), record);
}

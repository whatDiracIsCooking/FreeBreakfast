//! `common::nevpt2_cubic::qd::point` (tier 4; `docs/nevpt2_cubic.md`, "A
//! QD state", "Dynamic weights", "The bars"): the NEVPT2 cubic harness's
//! SA-3 QD point at dynamic weights, the skew H₂CO's CAS(4,3) in cc-pVDZ
//! at `dynamic_weights_beta = 3` (`qd::point::DYNAMIC`), its set
//! `qd_dynamic_point`, with the unequal point's checks, bars and seeds
//! (`nevpt2_cubic_qd_unequal_point_device.rs`):
//!
//! - **t_A is the difference of the one parametrization** (check (a)):
//!   t_d along the two seeded directions against the committed five-point
//!   difference of `Point::inputs_at(s d, s x^d)`
//!   (`nevpt2_cubic_point/qd_dynamic_point_fd.npy`), h_MO, B_MO in the
//!   gauge (its rows p ≤ q) and every root each within 1e-7 of its
//!   block's largest, at 2⁻¹³ bohr. x^d is the dynamically weighted CP's
//!   (`reference_point::Physical::run_dynamic`): the weights follow the
//!   roots' energies, and t_d's κ_oo the canonical core and virtuals over
//!   f^SA(w(E)), ω^d = ẇ^d = W′ D_d E among it; the weight slot each
//!   coordinate's sums to zero over the roots.
//! - **Stationarity**: ‖g_SA‖ under `water::SA_POINT_TOL_GRAD`, every CP
//!   column's residual at or under `water::TOLERANCE`, the inputs at R₀
//!   the point's within 1e-12.
//! - **The QD state and L[W^P]** (SC and PC, PC at `point::PC_FLOOR`): the
//!   dynamic Lagrangian's (`Tenants::qd_lagrangian_dynamic`, μ_r = −b_r)
//!   Z-vector residual at or under `water::TOLERANCE`, L at the point
//!   within it of E_P, and L, every weight read at w(E) of the moved
//!   roots' energies (`QdMoved::lagrangian_dynamic`), stationary along the
//!   two seeded parameter directions at or under 1e-7 of ‖(b_o, b_c,
//!   b_Θ)‖ at the unequal point's step 2⁻¹⁴, its truncation and rounding
//!   that point's (the same molecule and floor; w(E) is smooth in E at β
//!   = 3, its derivatives of order β^k); PC's dropped counts the point's
//!   at every stencil point.
//! - **The guard** (`qd_dynamic_point.json`): the unequal point's, the
//!   committed start's digest among the inputs, the energies within 1e-9
//!   Eh, and the weights w(E) within 3e-9, the energies' bar through W′:
//!   |∂w_r/∂E_s| ≤ β/4 = 0.75 per Eh over three roots; and ẇ's
//!   projections, as t_A's, within 1e-7. Its fast case holds the committed
//!   manifest and fails it on a changed energy or digest, the message
//!   naming the command.
//! - **The start**: [`H2CO`]'s, the unequal point's committed SA-3 at (0.5,
//!   0.3, 0.2), as the equal point's; the point's solve at its own dynamic
//!   weights goes on from it to `water::SA_POINT_TOL_GRAD`.
//!
//! Slow: `the_qd_dynamic_guard_fails_on_a_changed_input` is its fast
//! representative.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::json;

use crate::common;
use crate::nevpt2_cubic_qd_unequal_point_device::{
    AT_E_P, BAR, DIRECTIONS, H, PARAMETERS, STATIONARY, WEIGHTS, ZERO, bars as fixed_bars, blocks,
    difference, guard as fixed_guard, key, lens, moved_by, parameter, stacked,
};

use common::nevpt2_cubic::point::H2CO;
use common::nevpt2_cubic::qd::point::{CONTRACTIONS, DYNAMIC, Point};
use common::nevpt2_cubic::{self, Manifest};
use common::water;
use fb_core::stencil::FIRST_5;

/// The set.
const SET: &str = "qd_dynamic_point";
/// The stationarity difference's step, 2⁻¹⁴, the unequal point's.
const STEP: f64 = 0.000_061_035_156_25;
/// The weights w(E) against the stored ones: the energies' 1e-9 Eh
/// through |∂w_r/∂E_s| ≤ β/4 over three roots.
const WEIGHTS_BAR: f64 = 3e-9;
/// ẇ's projections, as t_A's.
const W_DOT_BAR: f64 = 1e-7;
/// Each coordinate's ẇ sums to zero over the roots, of its largest.
const SUMS: f64 = 1e-12;

/// Every bar by name: the unequal point's, the weights at
/// [`WEIGHTS_BAR`] and ẇ's projections.
fn bars() -> Vec<(String, f64)> {
    let mut all = fixed_bars();
    for (k, v) in &mut all {
        if k == "weights" {
            *v = WEIGHTS_BAR;
        }
    }
    all.push(("w_dot".to_owned(), W_DOT_BAR));
    all
}

/// The guard's values: the unequal point's, and ẇ's projections on the
/// fixed random weights of the seed past t_A's four.
fn guard(p: &Point) -> BTreeMap<String, Vec<f64>> {
    let mut guard = fixed_guard(p);
    let (w_dot, n3) = (&p.tangents.w_dot, p.coordinates());
    let per = w_dot.len() / n3;
    let weight = common::fd::direction(WEIGHTS + 4, per);
    let projections = (0..n3)
        .map(|x| {
            (w_dot[x * per..(x + 1) * per].iter().zip(&weight))
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect();
    guard.insert("w_dot".to_owned(), projections);
    guard
}

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::dynamic();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

/// Every check over the point (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "every check over the one point, which is the case's whole cost"
)]
fn the_qd_dynamic_point_is_stationary_and_its_tangents_are_the_difference() {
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
        "w(E) {:?}, E {:?}, ‖g_SA‖ {:.1e}; the CP solve: products {:?}, largest residual \
         {residual:.1e}; max |κ_oo| {:.3e}",
        p.weights, p.energies, p.gradient_norm, p.responses.products, p.tangents.max_kappa_oo,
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
    let nr = p.weights.len();
    assert_eq!(
        p.tangents.w_dot.len(),
        nr * p.coordinates(),
        "a weight slot a root and coordinate"
    );
    for (x, w) in p.tangents.w_dot.chunks(nr).enumerate() {
        let largest = w.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        let sum: f64 = w.iter().sum();
        assert!(
            sum.abs() <= SUMS * largest.max(f64::MIN_POSITIVE),
            "coordinate {x}'s ẇ {w:?} sums to {sum:e}"
        );
    }
    println!("ẇ, a coordinate a row: {:?}", p.tangents.w_dot);

    let record = &manifest.doc["record"]["stationarity"];
    for qd in &p.qd {
        let at = key(qd.contraction);
        let e_p = qd.eigenvalues[qd.state];
        println!(
            "{at}: H_eff's eigenvalues {:?}, state P {} (gap {:.4e}); the Z-vector: residual \
             {:.1e} in {} products, τ {:.1e}; L {:.12} against E_P {e_p:.12} ({:.1e}), terms \
             {:?}, ‖b‖ {:.3e}, the mix {:?}, dropped {:?}; state P's gradient {:?}",
            qd.eigenvalues,
            qd.state,
            qd.gap,
            qd.residual,
            qd.products,
            qd.tau,
            qd.terms[0],
            qd.terms[0] - e_p,
            qd.terms,
            qd.norm,
            qd.mix,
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
        let t = p.along(&common::fd::direction(seed, n3));
        let lens = lens(t.h_dot.len(), t.b_dot.len(), t.c_dot.len());
        assert_eq!(lens.iter().sum::<usize>(), len, "the difference's layout");
        let off = blocks(
            &stacked(&t.h_dot, &t.b_dot, &t.c_dot),
            &want[k * len..(k + 1) * len],
            lens,
        );
        println!(
            "direction {seed}: h_MO, B_MO and the roots off by {:.2e}, {:.2e}, {:.2e} of their \
             largest; ẇ {:?}",
            off[0], off[1], off[2], t.w_dot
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
fn the_qd_dynamic_guard_fails_on_a_changed_input() {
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
    assert_eq!(
        manifest.doc["record"]["beta"].as_f64(),
        Some(DYNAMIC),
        "the set's β"
    );
    let weights = &recorded["weights"];
    assert!(
        weights.len() == 3 && (weights.iter().sum::<f64>() - 1.0).abs() <= 1e-12,
        "the point's weights w(E) are three and an average: {weights:?}"
    );
    for c in CONTRACTIONS {
        let state = &recorded[&format!("{}_state", key(c))];
        assert!(
            state[0] < weights.len() as f64 && state[1] > 0.0,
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

    let start = format!("tests/data/{}_c.npy", H2CO.start);
    assert!(
        manifest.doc["inputs"].get(&start).is_some(),
        "the start's digest is an input"
    );
    let mut doc = manifest.doc.clone();
    doc["inputs"][&start] = json!("0".repeat(64));
    let e = Manifest {
        set: SET.to_owned(),
        doc,
    }
    .stale()
    .unwrap_err();
    assert!(
        e.contains(&command) && e.contains(&start),
        "the digest's message names the input and the command: {e}"
    );
}

/// The generator: the point, the difference along each direction into
/// `qd_dynamic_point_fd.npy` and the manifest into `qd_dynamic_point.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !common::fd::writing() {
        return;
    }
    let p = point();
    let n3 = p.coordinates();
    let mut all = Vec::new();
    for seed in DIRECTIONS {
        let start = std::time::Instant::now();
        all.extend(difference(&p, &common::fd::direction(seed, n3)));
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
        "beta": DYNAMIC,
        "weights": p.weights,
        "difference": {"file": fd_file, "h": H, "directions": DIRECTIONS, "layout": ["h_mo", "b_mo rows p <= q", "roots"]},
        "projections": {"seed": WEIGHTS, "of": ["h_dot", "b_dot", "kappa", "c_dot", "w_dot"]},
        "products": p.responses.products,
        "max_kappa_oo": p.tangents.max_kappa_oo,
        "total": p.responses.total,
        "w_dot": p.tangents.w_dot,
        "stationarity": {"step": STEP, "parameters": PARAMETERS, "of": "L's terms, QdTerms::all's order", "sc": stationarity["sc"], "pc": stationarity["pc"]},
        "states": p.qd.iter().map(|qd| json!({
            "contraction": key(qd.contraction),
            "h_eff": qd.h_eff,
            "eigenvalues": qd.eigenvalues,
            "eigenvectors": qd.eigenvectors,
            "state": qd.state,
            "gap": qd.gap,
            "mix": qd.mix,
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

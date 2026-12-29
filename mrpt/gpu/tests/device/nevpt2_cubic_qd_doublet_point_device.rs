//! `common::nevpt2_cubic::qd::point` at the doublet (tier 4;
//! `docs/nevpt2_cubic.md`, "A QD state", "Open shells", "The one
//! parametrization at third order", "The bars"): the NEVPT2 cubic
//! harness's SA-3 of doublets, `qd::point::DOUBLET_SA3`'s skew water cation
//! CAS(5,4) at N_α = 3, N_β = 2 in STO-3G at (⅓, ⅓, ⅓), under SC alone (as
//! `tests/data/nevpt2_cubic/`'s doublet QD reference takes it), its set
//! `qd_doublet_point`, with the equal-weight point's checks, bars and seeds
//! (`nevpt2_cubic_qd_equal_point_device.rs`):
//!
//! - **The point is Cs**: the active orbitals are symmetry-adapted
//!   (`point::Case::water`), the three roots each of one irrep (two of
//!   one, one of the other: `qd::b::cross_irrep`), so every direction
//!   below keeps the irreps: a coordinate direction is its in-plane part
//!   (`qd::b::in_plane`), a parameter direction has its rows across the
//!   irreps zeroed, κ's a′–a″ pairs, each root's components over the other
//!   irrep's determinants and the rotation of two roots of different
//!   irreps.
//! - **t_A is the difference of the one parametrization** (check (a)):
//!   t_d along the in-plane parts of the two seeded directions against the
//!   committed five-point difference of `Point::inputs_at(s d, s x^d)`
//!   (`nevpt2_cubic_point/qd_doublet_point_fd.npy`), each block within
//!   1e-7 of its largest, at 2⁻¹³ bohr.
//! - **Stationarity**: ‖g_SA‖ under `water::SA_POINT_TOL_GRAD`, every CP
//!   column's residual at or under `water::TOLERANCE`, the inputs at R₀
//!   the point's within 1e-12; each root its S = ½ part within [`SPIN`].
//! - **A minimum**: the coupled orbital-CI Hessian of E_SA at the point
//!   (`Point::on_with`'s products on every unit vector of (κ_nr, {c_r}),
//!   root r's CI rows scaled by 2 w_r, symmetrized) over κ_nr's pairs and
//!   each root's tangent off every root has its least eigenvalue over
//!   [`MINIMUM`], the open-shell Hessian reference's gate on the same SA-3
//!   (`tests/data/README.md`'s `nevpt2_hessian_open_shell/` row), its
//!   asymmetry under [`SYMMETRIC`] of its largest element.
//! - **The QD state and L[W^P]** under SC: the Z-vector's residual at or
//!   under `water::TOLERANCE`, L at the point within it of E_P, and L
//!   stationary along the two seeded parameter directions at or under
//!   1e-7 of ‖(b_o, b_c)‖ at [`STEP`].
//! - **The guard** (`qd_doublet_point.json`): the equal point's names and
//!   bars, SC's alone, the committed start's digest among the inputs; the
//!   record carries the coupled Hessian's least eigenvalue and each root's
//!   irrep. Its fast case holds it and fails it on a changed energy or
//!   digest.
//! - **The start**: `nevpt2_points/`' SA-3 of the doublet's DF-ROHF at
//!   equal weights, `nevpt2_open_shell_device`'s, the tree's own solve to
//!   |g| < 1e-11; the point's solve goes on from it to
//!   `water::SA_POINT_TOL_GRAD`.
//!
//! Slow: `the_qd_doublet_guard_fails_on_a_changed_input` is its fast
//! representative.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use fb_ci::strings::StringSet;
use fb_core::dense::jacobi;
use fb_core::stencil::FIRST_5;
use fb_mcscf::orbital_pairs::Pairs;
use serde_json::json;

use crate::common;
use crate::nevpt2_cubic_qd_unequal_point_device::{
    AT_E_P, BAR, DIRECTIONS, H, PARAMETERS, STATIONARY, WEIGHTS, ZERO, bars, blocks, difference,
    guard as both, key, lens, moved_by, parameter, stacked,
};

use common::fd;
use common::nevpt2_cubic::qd::b::{cross_irrep, in_plane, orbital_irreps};
use common::nevpt2_cubic::qd::point::{DOUBLET_SA3, EQUAL, Point};
use common::nevpt2_cubic::{self, Manifest};
use common::nevpt2_water::{self as water, Contraction};

/// The set.
const SET: &str = "qd_doublet_point";
/// The stationarity difference's step, bohr-free: 2⁻¹⁴, the unequal
/// point's.
const STEP: f64 = 0.000_061_035_156_25;
/// The coupled Hessian's least eigenvalue's floor, hartree: the open-shell
/// Hessian reference's.
const MINIMUM: f64 = 1e-4;
/// The coupled Hessian's asymmetry over the basis, of its largest element.
const SYMMETRIC: f64 = 1e-12;
/// A root against its S = ½ part, by component: the CASCI's residual on a
/// unit vector.
const SPIN: f64 = 1e-10;

/// The point and the coupled operator's products on every unit vector of
/// (κ_nr, {c_r}), timed.
fn point_and_products() -> (Point, Vec<Vec<f64>>) {
    let start = std::time::Instant::now();
    let w = DOUBLET_SA3.water();
    let n = Pairs::new(w.n_mo, w.n_core, w.n_act)
        .expect("the point's pairs")
        .count()
        + EQUAL.len()
            * StringSet::new(w.n_act, w.electrons.0).unwrap().count()
            * StringSet::new(w.n_act, w.electrons.1).unwrap().count();
    let units: Vec<Vec<f64>> = (0..n)
        .map(|j| (0..n).map(|i| f64::from(u8::from(i == j))).collect())
        .collect();
    let got = Point::on_with(&DOUBLET_SA3, &EQUAL, &units);
    println!(
        "the doublets' QD point and its products on {n} units: {:.1} s",
        start.elapsed().as_secs_f64()
    );
    got
}

/// The guard's values at the point: the equal point's, SC's alone.
fn guard(p: &Point) -> BTreeMap<String, Vec<f64>> {
    let mut g = both(p);
    g.retain(|k, _| !k.starts_with("pc_"));
    g
}

/// SC's state, the set's one.
fn sc(p: &Point) -> &common::nevpt2_cubic::qd::point::Qd {
    let qd = &p.qd[0];
    assert_eq!(qd.contraction, Contraction::Sc, "SC is the point's first");
    qd
}

/// A seeded in-plane coordinate direction.
fn direction(p: &Point, seed: u64) -> Vec<f64> {
    in_plane(p, &fd::direction(seed, p.coordinates()))
}

/// A parameter direction that keeps the irreps: `parameter`'s κ with its
/// pairs across the irreps zeroed, and ċ the roots' part of x^u along the
/// in-plane part of `seed + 1`'s coordinate weights, its components
/// across the irreps zeroed, each of unit norm.
fn kept_parameter(p: &Point, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let m = p.water.n_mo;
    let irrep = orbital_irreps(p);
    let (mut kappa, _) = parameter(p, seed);
    for q in 0..m {
        for r in 0..m {
            if irrep[q] != irrep[r] {
                kappa[q + m * r] = 0.0;
            }
        }
    }
    let mut c_dot = p.along(&direction(p, seed + 1)).c_dot;
    let cross = cross_irrep(p);
    let count = Pairs::new(m, p.water.n_core, p.water.n_act)
        .expect("the point's pairs")
        .count();
    for (k, c) in c_dot.iter_mut().enumerate() {
        if cross[count + k] {
            *c = 0.0;
        }
    }
    let unit = |x: Vec<f64>| {
        let norm = x.iter().map(|x| x * x).sum::<f64>().sqrt();
        x.into_iter().map(|x| x / norm).collect::<Vec<f64>>()
    };
    (unit(kappa), unit(c_dot))
}

/// Each root's irrep, the parity [`cross_irrep`] gives it, as 0 or 1 by
/// the first root's.
fn root_irreps(p: &Point) -> Vec<usize> {
    let cross = cross_irrep(p);
    let w = &p.water;
    let count = Pairs::new(w.n_mo, w.n_core, w.n_act)
        .expect("the point's pairs")
        .count();
    let nr = p.weights.len();
    let len = p.roots.len();
    // The pair rows follow the roots' rows: (0, 1), (0, 2), (1, 2).
    let pairs = &cross[count + len..count + len + nr * (nr - 1) / 2];
    (0..nr)
        .map(|r| if r == 0 { 0 } else { usize::from(pairs[r - 1]) })
        .collect()
}

/// The coupled Hessian's least eigenvalue and its asymmetry, from
/// `products` on the unit vectors of (κ_nr, {c_r}) at `p` (the module's
/// "A minimum").
fn least_curvature(p: &Point, products: &[Vec<f64>]) -> (f64, f64) {
    let nr = p.weights.len();
    let len = p.roots.len();
    let dim = len / nr;
    let n = products.len();
    let count = n - len;
    // A, column-major: the orbital rows as they are, root r's CI rows
    // scaled by 2 w_r.
    let a: Vec<f64> = (products.iter())
        .flat_map(|column| {
            (column.iter().enumerate()).map(move |(i, y)| match i < count {
                true => *y,
                false => 2.0 * p.weights[(i - count) / dim] * y,
            })
        })
        .collect();
    // The basis: κ_nr's units, then each root's CI units projected off
    // every root and orthonormalized.
    let mut basis: Vec<Vec<f64>> = (0..count)
        .map(|j| (0..n).map(|i| f64::from(u8::from(i == j))).collect())
        .collect();
    let roots: Vec<Vec<f64>> = (0..nr)
        .map(|r| p.roots[r * dim..(r + 1) * dim].to_vec())
        .collect();
    for r in 0..nr {
        let mut ci = roots.clone();
        for j in 0..dim {
            let mut u: Vec<f64> = (0..dim).map(|i| f64::from(u8::from(i == j))).collect();
            for _ in 0..2 {
                for v in &ci {
                    let along: f64 = u.iter().zip(v).map(|(a, b)| a * b).sum();
                    u.iter_mut().zip(v).for_each(|(a, b)| *a -= along * b);
                }
            }
            let norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > 1e-6 {
                u.iter_mut().for_each(|x| *x /= norm);
                ci.push(u);
            }
        }
        basis.extend(ci[nr..].iter().map(|u| {
            let mut v = vec![0.0; n];
            v[count + r * dim..count + (r + 1) * dim].copy_from_slice(u);
            v
        }));
    }
    let k = basis.len();
    assert_eq!(k, n - nr * nr, "each root's tangent spans dim − n_roots");
    let apply = |u: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; n];
        for (j, x) in u.iter().enumerate() {
            if *x != 0.0 {
                out.iter_mut()
                    .zip(&a[j * n..(j + 1) * n])
                    .for_each(|(o, y)| *o += x * y);
            }
        }
        out
    };
    let mut reduced = vec![0.0; k * k];
    for (j, u) in basis.iter().enumerate() {
        let y = apply(u);
        for (i, v) in basis.iter().enumerate() {
            reduced[i + k * j] = v.iter().zip(&y).map(|(a, b)| a * b).sum();
        }
    }
    let largest = reduced.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
    let skew = (0..k * k).fold(0.0_f64, |l, at| {
        l.max((reduced[at] - reduced[at / k + k * (at % k)]).abs())
    });
    for i in 0..k {
        for j in 0..i {
            let mean = 0.5 * (reduced[i + k * j] + reduced[j + k * i]);
            (reduced[i + k * j], reduced[j + k * i]) = (mean, mean);
        }
    }
    let mut vectors = vec![0.0; k * k];
    jacobi(&mut reduced, &mut vectors, k);
    let least = (0..k).fold(f64::INFINITY, |l, i| l.min(reduced[i + k * i]));
    (least, skew / largest)
}

/// The minimum gate (the module's "A minimum").
fn minimum((least, asymmetry): (f64, f64)) {
    println!("the coupled Hessian: least eigenvalue {least:.4e}, asymmetry {asymmetry:.1e}");
    assert!(
        asymmetry <= SYMMETRIC,
        "the coupled Hessian's asymmetry is {asymmetry:e}"
    );
    assert!(
        least > MINIMUM,
        "the SA-3 is no minimum: the coupled Hessian's least eigenvalue is {least:e}"
    );
}

/// Each root against its S = ½ part, the largest by component.
fn spin(p: &Point) -> f64 {
    let w = &p.water;
    let (alpha, beta) = (
        StringSet::new(w.n_act, w.electrons.0).unwrap(),
        StringSet::new(w.n_act, w.electrons.1).unwrap(),
    );
    let kept = common::singlet(&alpha, &beta, &p.roots);
    (kept.iter().zip(&p.roots)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()))
}

/// Every check over the point (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "every check over the one point, which is the case's whole cost"
)]
fn the_qd_doublet_point_is_a_stationary_minimum_and_its_tangents_are_the_difference() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let (p, products) = point_and_products();
    let manifest = Manifest::read(SET);
    let all = bars();
    let named: Vec<(&str, f64)> = all.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    let moved = manifest.hold(&guard(&p), &named);
    println!("the guard moved {moved:.2e}");
    minimum(least_curvature(&p, &products));
    let off = spin(&p);
    println!(
        "the roots against their S = ½ parts: {off:.1e}; irreps {:?}",
        root_irreps(&p)
    );
    assert!(off <= SPIN, "a root's S = ½ part misses it by {off:e}");

    let residual = (p.responses.residuals.iter()).fold(0.0_f64, |l, r| l.max(*r));
    println!(
        "E {:?}, ‖g_SA‖ {:.1e}; the CP solve: products {:?}, largest residual {residual:.1e}; max \
         |κ_oo| {:.3e}",
        p.energies, p.gradient_norm, p.responses.products, p.tangents.max_kappa_oo,
    );
    assert!(
        p.responses.theta.is_empty(),
        "no pair rotates at equal weights"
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

    let record = &manifest.doc["record"]["stationarity"];
    let qd = sc(&p);
    let at = key(qd.contraction);
    let e_p = qd.eigenvalues[qd.state];
    println!(
        "{at}: H_eff's eigenvalues {:?}, state P {} (gap {:.4e}); the Z-vector: residual {:.1e} \
         in {} products, τ {:.1e}; L {:.12} against E_P {e_p:.12} ({:.1e}), terms {:?}, ‖b‖ \
         {:.3e}, ζ {:?}; state P's gradient {:?}",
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
        qd.zeta,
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
    let at0 = p.inputs_at(&vec![0.0; n3], (&zero, &vec![0.0; p.roots.len()]));
    let off = blocks(
        &stacked(&at0.h_mo, &at0.b_mo, &at0.root),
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
        let t = p.along(&direction(&p, seed));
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
fn the_qd_doublet_guard_fails_on_a_changed_input() {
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
    assert_eq!(recorded["weights"], EQUAL, "the set's weights");
    assert!(
        !recorded.keys().any(|k| k.starts_with("pc_")),
        "the set is SC's alone"
    );
    let state = &recorded["sc_state"];
    assert!(
        state[0] < EQUAL.len() as f64 && state[1] > 0.0,
        "SC's state P and its smallest gap are recorded: {state:?}"
    );
    let least = manifest.doc["record"]["coupled_hessian"]["least"]
        .as_f64()
        .expect("the least eigenvalue is recorded");
    assert!(
        least > MINIMUM,
        "the recorded least eigenvalue is {least:e}"
    );
    let command = nevpt2_cubic::command(SET);

    let mut changed = recorded.clone();
    changed.get_mut("energies").unwrap()[2] += 2e-9;
    let e = manifest.moved(&changed, &named).unwrap_err();
    assert!(
        e.contains(&command),
        "the energy's message names the command: {e}"
    );

    let start = format!("tests/data/{}_c.npy", DOUBLET_SA3.start);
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

/// The generator: the point and its gate, the difference along each
/// direction into `qd_doublet_point_fd.npy` and the manifest into
/// `qd_doublet_point.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let (p, products) = point_and_products();
    let curvature = least_curvature(&p, &products);
    minimum(curvature);
    let off = spin(&p);
    assert!(off <= SPIN, "a root's S = ½ part misses it by {off:e}");
    let n3 = p.coordinates();
    let mut all = Vec::new();
    for seed in DIRECTIONS {
        let start = std::time::Instant::now();
        all.extend(difference(&p, &direction(&p, seed)));
        println!("direction {seed}: {:.1} s", start.elapsed().as_secs_f64());
    }
    let zero = vec![0.0; n3];
    let qd = sc(&p);
    let start = std::time::Instant::now();
    let mut per = Vec::new();
    for seed in PARAMETERS {
        let (kappa, c_dot) = kept_parameter(&p, seed);
        let stencil = FIRST_5.points();
        let at: Vec<(Vec<f64>, Vec<f64>)> = (stencil.iter())
            .map(|&(o, _)| moved_by(&p, (&kappa, &c_dot), f64::from(o) * STEP))
            .collect();
        if per.is_empty() {
            let one = std::time::Instant::now();
            drop(p.lagrangian(qd, &zero, &at[..1]));
            println!("one L: {:.2} s", one.elapsed().as_secs_f64());
        }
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
        "sc: the stationarity differences {per:?}, {:.1} s",
        start.elapsed().as_secs_f64()
    );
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
        "contractions": ["sc"],
        "difference": {"file": fd_file, "h": H, "directions": DIRECTIONS, "in_plane": true, "layout": ["h_mo", "b_mo rows p <= q", "roots"]},
        "projections": {"seed": WEIGHTS, "of": ["h_dot", "b_dot", "kappa", "c_dot"]},
        "products": p.responses.products,
        "max_kappa_oo": p.tangents.max_kappa_oo,
        "root_irreps": root_irreps(&p),
        "spin": off,
        "coupled_hessian": {"least": curvature.0, "asymmetry": curvature.1, "floor": MINIMUM},
        "stationarity": {"step": STEP, "parameters": PARAMETERS, "kept_irreps": true, "of": "L's terms, QdTerms::all's order", "sc": per},
        "states": [json!({
            "contraction": key(qd.contraction),
            "h_eff": qd.h_eff,
            "eigenvalues": qd.eigenvalues,
            "eigenvectors": qd.eigenvectors,
            "state": qd.state,
            "gap": qd.gap,
            "zeta": qd.zeta,
            "residual": qd.residual,
            "tau": qd.tau,
            "products": qd.products,
            "asymmetry": qd.asymmetry,
            "gradient_norm": p.gradient_norm,
            "gradient": qd.gradient,
        })],
    });
    let mut files = case.inputs();
    files.push(fd_path);
    Manifest::write(SET, &files, &guard(&p), record);
}

//! `fb_mcscf::nevpt2::cubic::qd_dynamic::casscf` (tier 4;
//! `docs/nevpt2_cubic.md`, "Dynamic weights", "The bars"), SC, at the
//! harness's dynamic-weight QD point (`qd::point::Point::dynamic`).
//!
//! **Check (a)** along the straight set's seeded triples: the eight parts,
//! symmetrized and contracted along the triple, plus the library's k = 3,
//! `k3_averaged` at the mix v = ρ + W′ᵀ b and the Lagrangian's z, against
//! `qd_dynamic_third_sc`'s e_rho, orbital, ci, pairs and weights rows plus
//! `qd_dynamic_multiplier_sc`'s g_cas share (`cas`, the weights' constraint
//! in it). `qd_dynamic_skeleton_relaxed_sc` is no k = 3 here: it holds
//! μ·(ω − w(E)) whole, W″ and W‴ with it, which are `dynamic_third`'s; its
//! difference from the library's is printed. The bar is
//! `nevpt2_cubic_qd_body_casscf_device`'s over these sets, S at ‖J⁻ᵀ‖,
//! without the k = 3 row's. **The controls**, from the same call: the sum
//! without the cross terms and without `dynamic_third`, each past the bar
//! at a triple. Both terms are small here, 9e-3 and 2e-2 hartree/bohr³ at
//! the largest against bars of 4e-3 and more, so neither misses by ten
//! bars; the exact model of `test_nevpt2_cubic_dynamic_formula.py` is what
//! sees each a thousand bars off.
//!
//! **Inputs**, the fixtures' own and these runs':
//! - D_A E_s, D_AB E_s and D_AB a_r by `df_hessian::root_path` at the
//!   Lagrangian's (Z, {z_r}, Θ) ([`scalars`]);
//! - D_A g_r by `rho_share` at ρ = e_r along every t_A ([`moved`]);
//! - the k = 3 by `casscf_dw_plan::MixThirdS`, in that plan;
//! - g_r the plan's, b = −μ the point's, and μ^C
//!   `qd_dynamic_responses_mu_sc`'s.
//!
//! **The phases**: the root paths' plan re-solves the CASSCF, whose c_r may
//! be −1 times the point's, z_r and Θ_sr odd in it. With a root planted at
//! the other phase the scalars and the k = 3 are the same.
//!
//! Slow: the point's plan, the root paths' and the probe's.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::time::Instant;

use fb_core::primitives::max_abs;
use fb_core::testing::max_abs_diff;
use fb_core_gpu::device::part_mut;
use fb_mcscf::df_hessian::path_hessian;
use fb_mcscf::nevpt2::cubic_response::rho_share::{rho_share, rho_share_scratch};

use crate::casscf_dw_plan::{
    At, MixThirdS, ZS, gradients_through_lambda, hessian, paths_on, root_bodies, root_paths,
};
use crate::common;
use crate::nevpt2_cubic_qd_body_casscf_parts_device::seen_in;
use crate::nevpt2_cubic_qd_n_share_device::{at_point, functional};
use crate::nevpt2_cubic_qd_unequal_straight_device::directions;

use common::nevpt2_cubic::qd::b_shares;
use common::nevpt2_cubic::qd::body_probe::{self, Rates, Side, along};
use common::nevpt2_cubic::qd::point::{DYNAMIC, Point};
use common::nevpt2_cubic::qd::rows_bar::rows_bar_of;
use common::nevpt2_cubic::straight::TRIPLES;
use common::nevpt2_cubic::{Manifest, read_in};
use common::nevpt2_water::Contraction;

/// The eight parts, in `casscf`'s order.
const NAMES: [&str; 8] = [
    "e_rho_2",
    "e_rho_1",
    "e_rho_0",
    "z_terms",
    "koo_rows",
    "multiplier_z",
    "cross",
    "dynamic_third",
];
/// `qd_dynamic_third`'s rows the parts are, of its eight terms, each value
/// then its bar.
const ROWS: [(usize, &str); 5] = [
    (1, "e_rho"),
    (3, "orbital"),
    (4, "ci"),
    (5, "pairs"),
    (7, "weights"),
];
const TERMS: usize = 8;
const COLUMNS: usize = 6;
/// `qd_dynamic_multiplier`'s row: its g_cas share, the difference's own
/// error, and the row's length.
const CAS: (usize, usize, usize) = (3, 2, 11);
/// The response's residual τ, every column's.
const TAU: f64 = 1e-10;
/// What a control misses by, in bars.
const CONTROL: f64 = 1.0;
/// The planted phase's bar, relative: one CP solve against another, each
/// at a residual of 1e-10.
const PHASE: f64 = 1e-8;
/// The fit's rounding, ε κ(M), κ(M) = 2e6 for the JKFIT metric.
const FIT: f64 = f64::EPSILON * 2e6;
/// The roots' energies against the point's, hartree: one SA solution.
const ENERGY_BAR: f64 = 1e-8;

/// The root paths' per-root scalars at the point, in `dynamic::Roots`'
/// layouts, and g_r.
struct Scalars {
    energies: Vec<f64>,
    total: Vec<f64>,
    second: Vec<f64>,
    a_second: Vec<f64>,
    gradients: Vec<f64>,
    /// The k = 3 at the mix, `(3 n_atom)³`.
    third: Vec<f64>,
}

/// [`Scalars`] at `z` = (Z, {z_r}, Θ) with z^C = 0 and at the roots' mix
/// `mix`, a root of the plan's planted at the other phase.
fn scalars(p: &Point, z: [Vec<f64>; 3], mix: &[f64], flipped: Option<usize>) -> Scalars {
    let w = &p.water;
    let start = Instant::now();
    let plan = paths_on(
        At {
            molecule: w.molecule.clone(),
            basis: p.case.bases.0,
            orbitals: (w.n_mo, w.n_core, w.n_act),
            electrons: w.electrons.0,
            c: w.c.clone(),
            ci: p.roots.clone(),
            weights: p.weights.clone(),
            z: Some(z),
            flipped,
            mix: Some(mix.to_vec()),
        },
        DYNAMIC,
    );
    println!(
        "the root paths' plan: {:.1} s",
        start.elapsed().as_secs_f64()
    );
    let got = &plan.output(ZS).got;
    let off =
        (got.energies.iter().zip(&p.energies)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
    assert!(
        off <= ENERGY_BAR,
        "the plan's roots are the point's: {off:e}"
    );
    let (n, r) = (p.coordinates(), p.weights.len());
    let (n2, n_y) = (n * n, 2 * n);
    let (bodies, paths) = (root_bodies(&plan), root_paths(&plan));
    let zero = vec![0.0; n2];
    let (mut second, mut a_second) = (vec![0.0; r * n2], vec![0.0; r * n2]);
    for root in 0..r {
        let e0 = hessian(&plan, &bodies[2 * root].body, &zero);
        let ez = hessian(&plan, &bodies[2 * root + 1].body, &zero);
        // z^C = 0: the terms over Λ alone.
        let mut terms = paths[root].terms.clone();
        for column in terms[0].chunks_mut(n_y) {
            column[n..].fill(0.0);
        }
        for (y, column) in terms[3].chunks_mut(n_y).enumerate() {
            column[if y < n { n } else { 0 }..].fill(0.0);
        }
        path_hessian(
            root,
            (&e0, &ez),
            terms.each_ref().map(Vec::as_slice),
            (&vec![0.0; r * n], &vec![0.0; n]),
            [&mut second, &mut a_second, &mut vec![0.0; r * n]],
        );
    }
    let (through, _) = gradients_through_lambda(&plan);
    Scalars {
        energies: got.energies.clone(),
        total: (0..r * n).map(|at| through[at % r][at / r]).collect(),
        second,
        a_second,
        gradients: got.gradients.clone(),
        third: plan.output(MixThirdS).e3.clone(),
    }
}

/// `rho_share`'s rows at each ρ = e_r along every t_A, root 0's first.
fn moved(p: &Point, k: usize) -> Vec<f64> {
    let start = Instant::now();
    let f = functional(p);
    let (n, nr, ny) = (p.coordinates(), p.weights.len(), p.roots.len());
    let (mut h_dot, mut b_dot, mut c_dot) = (Vec::new(), Vec::new(), Vec::new());
    for x in 0..n {
        let mut e = vec![0.0; n];
        e[x] = 1.0;
        let t = p.along(&e);
        h_dot.extend(t.h_dot);
        b_dot.extend(t.b_dot);
        c_dot.extend(t.c_dot);
    }
    let rows = at_point(p, &p.qd[k], ny, |card| {
        let (need, pinned) = rho_share_scratch(card.spans, f.counts.act, nr);
        let mut b_line = vec![0.0; p.b_mo.len()];
        let mut scratch = card.budget.device::<f64>(0, need);
        let mut host = Some(card.budget.pinned::<f64>(0, pinned));
        let mut rows = Vec::new();
        for root in 0..nr {
            let mut rho = vec![0.0; nr];
            rho[root] = 1.0;
            let share = rho_share(
                card.gpu,
                &f,
                (&p.h_mo, &p.b_mo),
                ((&p.roots, ny / nr), &rho),
                (&h_dot, &b_dot, &c_dot),
                (&mut *card.sigma, card.sets),
                (&mut part_mut(&mut scratch, 0, need), &mut b_line),
                &mut host,
            )?;
            rows.extend(share.rows);
        }
        fb_core::error_handling::Result::Ok(rows)
    });
    println!("each root's rows: {:.1} s", start.elapsed().as_secs_f64());
    rows.expect("each root's rows")
}

/// The roots' weights in the relaxed density of `p`'s state `k`, v = ρ +
/// W′ᵀ b.
fn mix(p: &Point, k: usize) -> Vec<f64> {
    let (qd, r) = (&p.qd[k], p.weights.len());
    let w1 = (p.dynamic.expect("a point at dynamic weights")).jacobian(&p.energies);
    (0..r)
        .map(|s| {
            let back: f64 = (0..r).map(|q| w1[q + r * s] * p.mu[k][q]).sum();
            qd.w[s + r * s] - back
        })
        .collect()
}

/// `p`'s state `k`'s call (the module's "Inputs") at `seen`.
fn side(p: &Point, k: usize, seen: &Scalars) -> Side {
    let (n, r) = (p.coordinates(), p.weights.len());
    let t = ["sc", "pc"][k];
    let mu = read_in(
        "qd_dynamic_responses",
        &format!("qd_dynamic_responses_mu_{t}.npy"),
    )
    .1;
    let mut side = body_probe::sides(p, "qd_dynamic")[k].clone();
    side.rates = Some(Rates {
        weights: p.dynamic.expect("a point at dynamic weights"),
        energies: seen.energies.clone(),
        total: seen.total.clone(),
        second: seen.second.clone(),
        b: p.mu[k].iter().map(|m| -m).collect(),
        a_second: seen.a_second.clone(),
        p_dot: mu[..n * r].iter().map(|m| -m).collect(),
        a_dot: vec![0.0; n * r],
        gradients: seen.gradients.clone(),
        moved: moved(p, k),
    });
    side
}

/// `p`'s state `k`'s CASSCF call at dynamic weights and its k = 3 at the
/// mix, `(3 n_atom)³` (the module's "Inputs").
pub(crate) fn dynamic_side(p: &Point, k: usize) -> (Side, Vec<f64>) {
    let qd = &p.qd[k];
    let z = [qd.z_o.clone(), qd.z_c.clone(), qd.theta.clone()];
    let seen = scalars(p, z, &mix(p, k), None);
    (side(p, k, &seen), seen.third)
}

/// Check (a) and the controls (the module's doc), SC.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(
    clippy::too_many_lines,
    reason = "the inputs, then each triple's sum and controls"
)]
fn the_qd_casscf_side_is_the_whole_paths_at_dynamic_weights_sc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = Instant::now();
    let p = Point::dynamic();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    let k = 0;
    assert_eq!(p.qd[k].contraction, Contraction::Sc, "SC is the first");
    let qd = &p.qd[k];
    let r = p.weights.len();
    let mix = mix(&p, k);
    let z = || [qd.z_o.clone(), qd.z_c.clone(), qd.theta.clone()];
    let seen = scalars(&p, z(), &mix, None);
    for root in 0..r {
        let other = scalars(&p, z(), &mix, Some(root));
        for (name, a, b) in [
            ("D_AB E_s", &seen.second, &other.second),
            ("D_AB a_r", &seen.a_second, &other.a_second),
            ("k = 3", &seen.third, &other.third),
        ] {
            let (off, largest) = (max_abs_diff(a, b), max_abs(a));
            println!("root {root} at the other phase: {name} {off:.1e} off, of {largest:.1e}");
            assert!(off <= PHASE * largest, "root {root}: {name} is {off:e} off");
        }
    }
    let side = side(&p, k, &seen);
    let calls = vec![side];
    let got = body_probe::run(&p, calls, Vec::new());
    println!("the probe: {:.1} s", start.elapsed().as_secs_f64());
    let dim = p.roots.len() / r;
    for (root, (mine, theirs)) in got.roots.chunks(dim).zip(p.roots.chunks(dim)).enumerate() {
        let overlap: f64 = mine.iter().zip(theirs).map(|(u, v)| u * v).sum();
        assert!(
            (overlap - 1.0).abs() < 1e-8,
            "root {root}: the plan's is not the point's, overlap {overlap}"
        );
    }

    let inverse_norm =
        Manifest::read("qd_dynamic_responses").doc["record"]["operator"]["j_inverse_norm"]
            .as_f64()
            .expect("‖J⁻ᵀ‖");
    let multiplier_doc = Manifest::read("qd_dynamic_multiplier").doc["record"].clone();
    let (_, third) = read_in("qd_dynamic_third", "qd_dynamic_third_sc.npy");
    let (_, multiplier) = read_in("qd_dynamic_multiplier", "qd_dynamic_multiplier_sc.npy");
    let (shape, relaxed) = read_in("qd_dynamic_skeleton", "qd_dynamic_skeleton_relaxed_sc.npy");
    assert_eq!(shape[0], 5, "the skeleton set's columns");
    let shares = b_shares::read_parts::<5>("qd_dynamic_b_shares", Contraction::Sc);
    let shares_bar = rows_bar_of(&p, k, &shares.bar[1..]);
    let dirs = directions(&p);
    let (mut past, mut counted) = (Vec::new(), 0);
    let mut controls = [0.0_f64; 2];
    for (row, triple) in TRIPLES.iter().enumerate() {
        let d = triple.map(|i| &dirs[i][..]);
        let parts: Vec<f64> = (got.parts[0][..6].iter().chain(&got.dynamic[0]))
            .map(|part| along(part, d))
            .collect();
        let k3 = along(&seen.third, d);
        let k3_bar = FIT * k3.abs();
        let at = |term: usize, column: usize| third[(row * TERMS + term) * COLUMNS + column];
        let (cas, cas_error) = (
            multiplier[row * CAS.2 + CAS.0],
            multiplier[row * CAS.2 + CAS.1],
        );
        let want = ROWS.iter().map(|&(t, _)| at(t, 0)).sum::<f64>() + cas;
        let sum = k3 + parts.iter().sum::<f64>();
        let rows_error = ROWS.iter().map(|&(t, _)| at(t, 1)).sum::<f64>();
        let s = inverse_norm * TAU * parts[5].abs().max(cas.abs());
        let abs_d = d.map(|v| v.iter().map(|x| x.abs()).collect::<Vec<f64>>());
        let koo_bar = along(&shares_bar, [&abs_d[0][..], &abs_d[1][..], &abs_d[2][..]]);
        let bar = 2.0 * (rows_error + cas_error) + k3_bar + koo_bar + s;
        let miss = (sum - want).abs();
        println!(
            "SC {triple:?}: k3 {k3:+.8e} (the relaxed row less it {:+.4e}), {}; sum {sum:+.10e} against {want:+.10e} (cas \
             {cas:+.6e}); miss {miss:.3e}, {:.3} of the bar {bar:.3e} (rows {rows_error:.1e}, \
             cas {cas_error:.1e}, k3 {k3_bar:.1e}, κ_oo rows {koo_bar:.1e}, S {s:.1e})",
            relaxed[row] - k3,
            (NAMES.iter().zip(&parts))
                .map(|(name, v)| format!("{name} {v:+.6e}"))
                .collect::<Vec<_>>()
                .join(", "),
            miss / bar
        );
        let seen = (ROWS.iter())
            .map(|(_, term)| seen_in("qd_dynamic_third", "sc", term, *triple))
            .chain(multiplier_doc["sc"]["visibility"][row][0].as_f64())
            .fold(f64::INFINITY, f64::min);
        if seen <= 1.0 {
            println!("SC {triple:?}: visibility {seen:.1}, not counted");
            continue;
        }
        counted += 1;
        for (control, part) in controls.iter_mut().zip(&parts[6..]) {
            let without = (sum - part - want).abs() / bar;
            println!("SC {triple:?}: without it {without:.1} bars");
            *control = control.max(without);
        }
        if miss > bar {
            past.push(format!(
                "SC {triple:?}: the CASSCF side {sum:e} against {want:e}, off {miss:e}, past {bar:e}"
            ));
        }
    }
    println!("done in {:.1} s", start.elapsed().as_secs_f64());
    assert!(counted > 0, "no triple is visible");
    assert!(past.is_empty(), "past their bars: {past:#?}");
    for (name, control) in NAMES[6..].iter().zip(controls) {
        assert!(control > CONTROL, "without {name}: {control:.1} bars off");
    }
}

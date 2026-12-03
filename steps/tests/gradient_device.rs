//! `calculation = "gradient"` on a card (tier 4): the whole DF-RHF
//! gradient, term by term, against PySCF's `df.grad.rhf` over the same
//! documents and geometry, the `df_rhf` cases of `tests/data/gradient.json`
//! (the C++ tree's reference
//! `cpp-final:test/gtest/data/gradient/gradient.json`, its provenance
//! inside, written by `tools/emit/gradient_reference.py`):
//! H₂O, NH₄⁺ and a distorted H₂O in cc-pVDZ / cc-pVDZ-JKFIT, H₂O in
//! cc-pVDZ / cc-pVDZ-acCD and in cc-pVTZ / cc-pVTZ-JKFIT. Each runs the
//! calculation's plan, `[gradient] terms = true`, the SCF converged to
//! 1e-12 Eh and a commutator of 1e-10, no Schwarz screen
//! (`schwarz_threshold = 0`), `[eri]` otherwise at its defaults.
//!
//! **The bars, one run, the C++ `df_rhf` test's.** Every component of
//! each of the six terms and of the total within 1e-8 hartree/bohr of
//! PySCF's, set by the SCF's tolerance: a term is not stationary in the
//! orbitals, so it moves at first order in their residual, a commutator of
//! 1e-10 through derivative integrals of a few hartree/bohr, and the two
//! integral codes agree to about 1e-12. The total's sum over the atoms,
//! per axis, within 1e-9: zero by translational invariance in exact
//! arithmetic, the terms' residual errors cancelling but for the
//! three-center term's, whose aux centre is derived on its own
//! (`docs/gradient.md`, "Which centre is derived"). Water's fused pass,
//! `terms = false`, is held to the same total at the same bar, once.
//!
//! **The defaults.** Two cases hold the gradient where `[eri]` and `[scf]`
//! keep their defaults, on a stretched water dimer whose default screen
//! drops shell pairs: at the default `schwarz_threshold` against 0, the SCF
//! tight in both, and at the default `[scf]` tolerances against the tight
//! ones, the screen at its default in both. Each bar is an analytic bound,
//! first order in what moves, from the runs' own quantities: each SCF's
//! final commutator, the CPHF's U of the tight run, a Hessian
//! ([`AtDefaults::u`]), the dropped columns' bound the build measures, the
//! energy's and the Fock matrix's sensitivity to those columns formed from
//! the unscreened run's B and D ([`column_sensitivities`]), C's norms and
//! the molecule's extent. Both measured differences are in
//! `docs/gradient.md`, "The screen".
//!
//! NaN-filled, under the allocation record every test binary of the steps
//! installs (`tests/common`).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's run"
)]

mod common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_integrals::df_eri::{EriDims, pair_columns};
use fb_steps::{
    Calculation, EriStep, GradientStep, GradientTable, HessianResponseStep, HessianTable, ScfStep,
    ScfTable, run,
};
use serde_json::{Value, json};

use common::max_abs_difference;

/// The bar on each component of a term and of the total, hartree/bohr.
const TERM_BAR: f64 = 1e-8;
/// The bar on the total's sum over the atoms, per axis, hartree/bohr.
const SUM_BAR: f64 = 1e-9;

/// The case `name` of `tests/data/gradient.json`'s `df_rhf`, a singlet.
fn case(name: &str) -> Value {
    let json: Value =
        serde_json::from_str(&std::fs::read_to_string(common::data("gradient.json")).unwrap())
            .unwrap();
    let mut case = json["df_rhf"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("{name} is in the reference"))
        .clone();
    // The closed shell the reference does not write.
    case["multiplicity"] = 1.into();
    case
}

/// An `n_atom × 3` reference, its rows in turn.
fn rows(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect()
}

/// What a gradient calculation left: the total, the terms by name, and the
/// SCF's energy less PySCF's.
struct Found {
    total: Vec<f64>,
    terms: Vec<(&'static str, Vec<f64>)>,
    de: f64,
}

/// The gradient calculation of `case`, its terms apart when `terms`, run.
fn gradient(case: &Value, terms: bool) -> Found {
    let mut config = common::reference_config(case, "gradient_");
    config.calculation = Some(Calculation::Gradient);
    let mut table = GradientTable::default();
    table.terms = terms;
    config.gradient = Some(table);
    config.eri.as_mut().unwrap().schwarz_threshold = 0.0;
    let scf = config.scf.as_mut().unwrap();
    scf.max_iterations = 200;
    scf.energy_tolerance = 1e-12;
    scf.commutator_tolerance = 1e-10;
    let run = run(config, Backing::Real).expect("the gradient calculation runs");
    let scf = run.plan.output(ScfStep);
    assert!(scf.converged());
    let de = scf.energy() - case["energy"].as_f64().unwrap();
    let out = run.plan.output(GradientStep);
    let found = out.terms().map(|(name, t)| (name, t.to_vec())).collect();
    Found {
        total: out.total().to_vec(),
        terms: found,
        de,
    }
}

/// `case`'s six terms and total against PySCF's within [`TERM_BAR`], and
/// the total's sum over the atoms within [`SUM_BAR`]; with `fused`, the
/// fused pass's total at the same bar too.
fn check(name: &str, fused: bool) {
    let case = case(name);
    let Found { total, terms, de } = gradient(&case, true);
    let n_atom = case["atoms"].as_array().unwrap().len();
    assert_eq!(total.len(), 3 * n_atom, "n_atom × 3");
    assert!(total.iter().all(|g| g.is_finite()), "{total:?}");
    assert_eq!(terms.len(), 6, "six terms: {:?}", terms.iter().map(|t| t.0));
    let mut report = format!("{name}: E - E_pyscf = {de:.1e}");
    let mut worst_all = 0.0_f64;
    let mut held = Vec::from([("total", total.clone(), rows(&case["total"]))]);
    for (key, got) in terms {
        held.push((key, got, rows(&case["terms"][key])));
    }
    if fused {
        held.push((
            "total (fused)",
            gradient(&case, false).total,
            rows(&case["total"]),
        ));
    }
    for (key, got, want) in &held {
        assert_eq!(got.len(), want.len(), "{key}: n_atom × 3");
        let worst = max_abs_difference(got, want);
        report += &format!(", {key} {worst:.1e}");
        worst_all = worst_all.max(worst);
    }
    let drift = (0..3)
        .map(|k| (0..n_atom).map(|a| total[3 * a + k]).sum::<f64>().abs())
        .fold(0.0, f64::max);
    report += &format!("; sum over atoms {drift:.1e}");
    println!("{report}");
    assert!(worst_all <= TERM_BAR, "{report}");
    assert!(drift <= SUM_BAR, "{report}");
}

/// Water in cc-pVDZ / cc-pVDZ-JKFIT, split and fused.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_in_cc_pvdz_matches_pyscf() {
    check("h2o_ccpvdz", true);
}

/// The ammonium cation in cc-pVDZ / cc-pVDZ-JKFIT: a charge, five atoms.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ammonium_in_cc_pvdz_matches_pyscf() {
    check("nh4_ccpvdz", false);
}

/// A distorted water in cc-pVDZ / cc-pVDZ-JKFIT: no symmetry to hide a
/// sign.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn distorted_water_in_cc_pvdz_matches_pyscf() {
    check("h2o_distorted_ccpvdz", false);
}

/// Water in cc-pVDZ over the generated cc-pVDZ-acCD aux set.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_over_cc_pvdz_accd_matches_pyscf() {
    check("h2o_ccpvdz_accd", false);
}

/// Water in cc-pVTZ / cc-pVTZ-JKFIT: f orbital shells.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_in_cc_pvtz_matches_pyscf() {
    check("h2o_ccpvtz", false);
}

/// The tight commutator, the PySCF cases' above.
const TIGHT_COMMUTATOR: f64 = 1e-10;

/// The largest reduced exponent `ab / (a + b)` of the most diffuse
/// primitives of two cc-pVDZ shells that can fall under the screen, 1/bohr²:
/// every contracted shell of H and O carries a diffuse primitive but the
/// polarization ones, H's p at 0.727 and O's d at 1.185, whose own pair is
/// 0.59; taken at 0.6.
const REDUCED_EXPONENT: f64 = 0.6;

/// A stretched water dimer in cc-pVDZ / cc-pVDZ-JKFIT, bohr: the PySCF
/// water beside the distorted water moved by (1.3, 5.2, 7.6), its O 9.3
/// bohr and its nearest H 8.6 bohr from the first molecule's atoms, so the
/// default screen drops the polarization pairs across the gap.
fn stretched_dimer() -> Value {
    let a = case("h2o_ccpvdz");
    let b = case("h2o_distorted_ccpvdz");
    let shift = [1.3, 5.2, 7.6];
    let mut atoms = a["atoms"].as_array().unwrap().clone();
    for atom in b["atoms"].as_array().unwrap() {
        let mut atom = atom.clone();
        for (k, s) in shift.iter().enumerate() {
            atom["coord"][k] = (atom["coord"][k].as_f64().unwrap() + s).into();
        }
        atoms.push(atom);
    }
    json!({
        "name": "water_dimer_stretched",
        "charge": 0,
        "multiplicity": 1,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
        "atoms": atoms,
    })
}

/// The dimer's gradient at the default `[eri]` and `[scf]` but for an
/// explicit `schwarz` threshold and the tight commutator when `tight`: its
/// total, the pairs the build dropped and their bound
/// (`EriManager::dropped_bound`), the SCF's final commutator and its
/// energy; B (`n_aux` rows of `n_col`), each of its columns' AO pair and
/// weight ([`pair_columns`]), D, and C's occupied and virtual blocks'
/// spectral norms, bounded; and, from a Hessian run, U's largest column.
struct AtDefaults {
    total: Vec<f64>,
    dropped: usize,
    dropped_bound: f64,
    residual: f64,
    energy: f64,
    b: Vec<f64>,
    columns: Vec<(usize, usize, f64)>,
    d: Vec<f64>,
    /// `‖C_o‖₂ ‖C_v‖₂`, each `‖C_p‖₂² = λ_max(C_pᵀ C_p)` at most its
    /// largest absolute row sum (Gershgorin).
    c_norms: f64,
    /// The largest Frobenius norm over the coordinates x of the CPHF's
    /// `U^x` (`HessianResponseOutput::u`), the run a Hessian; 0 otherwise.
    u: f64,
}

/// [`AtDefaults`] of the stretched dimer, run, a Hessian when `hessian`
/// (its gradient the same step's) and a gradient otherwise.
fn at_defaults(schwarz: Option<f64>, tight: bool, hessian: bool) -> AtDefaults {
    let mut config = common::reference_config(&stretched_dimer(), "gradient_");
    config.calculation = Some(if hessian {
        Calculation::Hessian
    } else {
        Calculation::Gradient
    });
    config.gradient = Some(GradientTable::default());
    if hessian {
        config.hessian = Some(HessianTable::default());
    }
    let eri = config.eri.as_mut().unwrap();
    if let Some(t) = schwarz {
        eri.schwarz_threshold = t;
    }
    if tight {
        let scf = config.scf.as_mut().unwrap();
        scf.max_iterations = 200;
        scf.energy_tolerance = 1e-12;
        scf.commutator_tolerance = TIGHT_COMMUTATOR;
    }
    let run = run(config, Backing::Real).expect("the gradient calculation runs");
    let scf = run.plan.output(ScfStep);
    assert!(scf.converged());
    let n_occ = run.plan.bus().shared().dims.n_beta;
    let total = run.plan.output(GradientStep).total().to_vec();
    assert!(total.iter().all(|g| g.is_finite()), "{total:?}");
    let eri = run.plan.output(EriStep);
    let shared = run.plan.bus().shared();
    let dims = EriDims::count(&shared.basis, shared.aux.as_ref());
    let mut columns = vec![(0, 0, 0.0); eri.n_col()];
    pair_columns(&dims, &shared.basis, |c, m, n, w| {
        columns[c] = (m as usize, n as usize, w);
    });
    let c = scf.c();
    let n = scf.epsilon().len();
    let gershgorin = |cols: std::ops::Range<usize>| -> f64 {
        cols.clone()
            .map(|p| {
                cols.clone()
                    .map(|q| {
                        (0..n)
                            .map(|k| c[k + n * p] * c[k + n * q])
                            .sum::<f64>()
                            .abs()
                    })
                    .sum::<f64>()
            })
            .fold(0.0, f64::max)
    };
    let c_norms = (gershgorin(0..n_occ) * gershgorin(n_occ..n)).sqrt();
    let u = if hessian {
        let response = run.plan.output(HessianResponseStep);
        let rows = (n - n_occ) * n_occ;
        response
            .u()
            .chunks(rows)
            .map(|x| x.iter().map(|v| v * v).sum::<f64>().sqrt())
            .fold(0.0, f64::max)
    } else {
        0.0
    };
    AtDefaults {
        total,
        dropped: eri.dropped_pairs(),
        dropped_bound: eri.dropped_bound(),
        residual: scf.residual(),
        energy: scf.energy(),
        b: eri.b_whole().expect("B is read back").0,
        columns,
        d: scf.d().to_vec(),
        c_norms,
        u,
    }
}

/// The largest sensitivities, over the columns of B the screen zeroes, of
/// the energy and of the Fock matrix to a column, at the unscreened run's
/// B and D (`none`), each per unit 2-norm of the column, hartree; the
/// zeroed columns are those all zero in `screened`'s B and not in `none`'s.
///
/// Every zeroed column is an off-diagonal pair's, weight 2: with `B_Q` row
/// `Q` of B as a symmetric square matrix (each column at `(m, n)` and
/// `(n, m)`), zeroing column `b` moves each `B_Q` by `-b_Q E`,
/// `E = e_m e_nᵀ + e_n e_mᵀ`. In `E = ½ Σ γ_Q² - ¼ Σ tr(B_Q D B_Q D)`,
/// `γ_Q = tr(B_Q D)`, the energy's derivative in the column is
/// `2 γ_Q D_mn - (D B_Q D)_mn`, whose 2-norm over Q is the first, read
/// whole. In `F = h + J - ½ K`, `J = Σ B_Q γ_Q` moves by
/// `-E (b · γ) - 2 D_mn Σ b_Q B_Q`, at most `‖b‖ (√2 ‖γ‖ + 2 |D_mn| ‖B‖_F)`
/// in the Frobenius norm, `‖B‖_F² = Σ_Q ‖B_Q‖_F²`; and `K = Σ B_Q D B_Q`
/// by `-Σ b_Q (E D B_Q + B_Q D E)`, each `‖E D B_Q‖_F` at most the 2-norms
/// of rows m and n of `D B_Q`, so `½ K` by at most `‖b‖ (R_m + R_n)`,
/// `R_m² = Σ_Q ‖(D B_Q)_{m,:}‖²`: the second, their sum.
fn column_sensitivities(none: &AtDefaults, screened: &AtDefaults) -> (f64, f64) {
    let n_col = none.columns.len();
    let n_aux = none.b.len() / n_col;
    let n = (none.d.len() as f64).sqrt().round() as usize;
    assert_eq!(n * n, none.d.len());
    let zero = |b: &[f64], c: usize| (0..n_aux).all(|q| b[q * n_col + c] == 0.0);
    let zeroed: Vec<usize> = (0..n_col)
        .filter(|&c| zero(&screened.b, c) && !zero(&none.b, c))
        .collect();
    assert!(!zeroed.is_empty(), "the screen zeroes a column");
    let d = |i: usize, j: usize| none.d[i + n * j];
    // Each B_Q square, γ, ‖B‖_F and, for each zeroed column's m and n,
    // D B_Q's rows.
    let mut b_q = vec![0.0; n * n];
    let mut gamma = vec![0.0; n_aux];
    let mut b_f2 = 0.0;
    let mut rows = vec![0.0; n_aux * n * n];
    for q in 0..n_aux {
        b_q.fill(0.0);
        for (c, &(m, k, w)) in none.columns.iter().enumerate() {
            let v = none.b[q * n_col + c];
            b_q[m + n * k] = v;
            b_q[k + n * m] = v;
            gamma[q] += w * v * d(m, k);
        }
        b_f2 += b_q.iter().map(|v| v * v).sum::<f64>();
        // D B_Q, row-major: rows[q][i][l].
        for i in 0..n {
            for l in 0..n {
                rows[(q * n + i) * n + l] = (0..n).map(|k| d(i, k) * b_q[k + n * l]).sum();
            }
        }
    }
    let gamma_norm = gamma.iter().map(|g| g * g).sum::<f64>().sqrt();
    let r = |i: usize| -> f64 {
        (0..n_aux)
            .map(|q| {
                (0..n)
                    .map(|l| rows[(q * n + i) * n + l].powi(2))
                    .sum::<f64>()
            })
            .sum::<f64>()
            .sqrt()
    };
    let (mut energy, mut fock) = (0.0_f64, 0.0_f64);
    for &c in &zeroed {
        let (m, k, w) = none.columns[c];
        assert_eq!(w, 2.0, "a zeroed column is an off-diagonal pair's");
        let de: f64 = (0..n_aux)
            .map(|q| {
                let dbd: f64 = (0..n).map(|l| rows[(q * n + m) * n + l] * d(l, k)).sum();
                (2.0 * gamma[q] * d(m, k) - dbd).powi(2)
            })
            .sum::<f64>()
            .sqrt();
        energy = energy.max(de);
        fock = fock.max(
            std::f64::consts::SQRT_2 * gamma_norm + 2.0 * d(m, k).abs() * b_f2.sqrt() + r(m) + r(k),
        );
    }
    (energy, fock)
}

/// The stretched dimer's largest distance between two of its atoms, bohr:
/// the farthest a shell pair's centres lie apart.
fn largest_distance() -> f64 {
    let atoms = stretched_dimer()["atoms"].as_array().unwrap().clone();
    let at = |a: &Value| -> Vec<f64> { (0..3).map(|k| a["coord"][k].as_f64().unwrap()).collect() };
    let mut r = 0.0_f64;
    for a in &atoms {
        for b in &atoms {
            let (a, b) = (at(a), at(b));
            r = r.max((0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt());
        }
    }
    r
}

/// The convergence error of a gradient whose SCF stopped at a commutator
/// `r = ‖Xᵀ(FDS - SDF)X‖_F`, per component, hartree/bohr, `u` the largest
/// `‖U^x‖_F` ([`AtDefaults::u`]). The analytic formula omits the orbital
/// response, so it moves at first order in the orbitals' distance κ from
/// the stationary point, `δg_x = (∂²E/∂x∂κ) · κ`. The energy's orbital
/// gradient is `w = 4 F_ov`, in the MO basis, its Hessian `4 M` (M the
/// CPHF's, `docs/hessian.md`, "The equations"), so `κ = (4 M)⁻¹ w`;
/// and `∂²E/∂x∂κ = -4 B^x = -4 M U^x`. M symmetric, `δg_x = -U^x · w`,
/// with no gap and no derivative scale: at most `‖U^x‖_F ‖w‖_F`, and
/// `r = 2√2 ‖F_ov‖_F`, so `‖w‖_F = √2 r`: `√2 u r`.
fn convergence_error(r: f64, u: f64) -> f64 {
    std::f64::consts::SQRT_2 * u * r
}

/// The default screen against none, each SCF at the tight commutator, the
/// unscreened run a Hessian for its U.
///
/// **The bar,** per component: the two runs' convergence errors, each
/// `convergence_error` at its own final commutator, and the screen's own.
/// The dropped columns of B are zero, their 2-norms summing to at most the
/// build's measured `dropped_bound` `β` (the fit a projection, each pair's
/// bound at least its every `sqrt((mn|mn))`). The gradient moves by their
/// explicit derivative, `‖∂B/∂x‖ <= 2 μR ‖B‖` from the Gaussian product
/// `exp(-μR²)`, μ at most [`REDUCED_EXPONENT`] and R at most the dimer's
/// largest interatomic distance, through the energy's sensitivity to a
/// column `S_E`; and by the orbitals' response to the dropped columns, the
/// Fock matrix moved by up to `S_F` times a column's norm in the AO basis,
/// its MO block `C_vᵀ δF C_o` by at most `‖C_o‖₂ ‖C_v‖₂` times that, the
/// orbital gradient `4` times it, and so, as [`convergence_error`] has it,
/// the gradient by `‖U^x‖_F` times that; `S_E` and `S_F` the largest over
/// the zeroed columns ([`column_sensitivities`]). Together,
/// `β (2 μ R S_E + 4 u ‖C_o‖₂ ‖C_v‖₂ S_F)`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_default_screen_keeps_the_gradient() {
    let none = at_defaults(Some(0.0), true, true);
    let screened = at_defaults(None, true, false);
    assert_eq!(none.dropped, 0, "threshold 0 drops nothing");
    assert!(screened.dropped >= 1, "the default screen drops a pair");
    assert_eq!(none.dropped_bound, 0.0, "nothing dropped, nothing bound");
    let u = none.u;
    let (s_e, s_f) = column_sensitivities(&none, &screened);
    let explicit = 2.0 * REDUCED_EXPONENT * largest_distance() * s_e;
    let response = 4.0 * u * none.c_norms * s_f;
    let bar = screened.dropped_bound * (explicit + response)
        + convergence_error(none.residual, u)
        + convergence_error(screened.residual, u);
    let miss = max_abs_difference(&screened.total, &none.total);
    println!(
        "water dimer: the default screen drops {} shell pairs, their columns' bound \
         {:.1e}; sensitivities {s_e:.1e} (energy) and {s_f:.1e} (Fock) Eh; \
         ‖C_o‖‖C_v‖ {:.1e}; commutators {:.1e} and {:.1e}; max ‖U^x‖ {u:.2e}; \
         |ΔE| = {:.1e}; max |Δg| = {miss:.1e} hartree/bohr, bar {bar:.1e}",
        screened.dropped,
        screened.dropped_bound,
        none.c_norms,
        none.residual,
        screened.residual,
        (screened.energy - none.energy).abs()
    );
    assert!(miss <= bar, "max |Δg| = {miss:e} over {bar:e}");
}

/// The default `[scf]` tolerances against the tight ones, the screen at its
/// default in both, the tight run a Hessian for its U.
///
/// **The bar,** per component: the two runs' convergence errors, each
/// `convergence_error` at its own final commutator (at most 1e-7 and
/// 1e-10) through the tight run's U; the energy tolerance, 1e-10 between
/// builds, binds the orbitals less than the commutator does.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_default_scf_tolerances_keep_the_gradient() {
    let tight = at_defaults(None, true, true);
    let default = at_defaults(None, false, false);
    let u = tight.u;
    assert!(default.residual <= ScfTable::default().commutator_tolerance);
    assert!(tight.residual <= TIGHT_COMMUTATOR);
    let bar = convergence_error(default.residual, u) + convergence_error(tight.residual, u);
    let miss = max_abs_difference(&default.total, &tight.total);
    println!(
        "water dimer: default [scf] against tight; commutators {:.1e} and {:.1e}; \
         max ‖U^x‖ {u:.2e}; |ΔE| = {:.1e}; max |Δg| = {miss:.1e} hartree/bohr, bar {bar:.1e}",
        default.residual,
        tight.residual,
        (default.energy - tight.energy).abs()
    );
    assert!(miss <= bar, "max |Δg| = {miss:e} over {bar:e}");
}

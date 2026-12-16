//! `[scf]` with `[hessian]` on a card (tier 4): the whole DF-RHF
//! Hessian, term by term, against PySCF's `df.hessian.rhf` (auxbasis
//! response 2) over the same documents, fitting set and geometry
//! (`data/hessian_reference.py`, its CPHF column by column to 1e-12): a
//! skew water and a skew formaldehyde (no symmetry to hide a sign) in
//! cc-pVDZ / cc-pVDZ-JKFIT, the skew water in cc-pVTZ / cc-pVTZ-JKFIT,
//! f shells on the oxygen and g in the fitting set, and a skew ZnH₂ in
//! cc-pVTZ / cc-pVTZ-acCD-6-6, g shells on the zinc and l = 7 and 8 in its
//! fitting set, each a slow case (`docs/testing.md`, "Slow cases";
//! `the_skew_water_in_cc_pvdz_matches_pyscf` is their representative). Each runs the calculation's plan, `[hessian]
//! terms = true`, the SCF converged to 1e-12 Eh and a commutator of 1e-10,
//! no Schwarz screen, `[eri]` otherwise at its defaults, NaN-filled, under
//! the allocation record every test binary of the steps installs
//! (`tests/common`). The SCF is loaded from the case's run directory under
//! `tests/data/runs`, written at those tolerances (`common::loaded`), but
//! for the skew water in cc-pVDZ, the family's representative, and the
//! difference's generator's gradients, which run the whole chain.
//!
//! **The bars, one run, by analysis** (`docs/hessian.md`, "The bars").
//!
//! - **The total and each of the five terms within 1e-7 hartree/bohr²** of
//!   PySCF's: the response part carries the two CPHF tolerances (here the
//!   1e-6 default on the full-chain skew water, whose stationary forms
//!   leave `4 τ² / λ_min(M)`, and `common::TIGHT_CPHF`, 1e-10, on the
//!   loaded cases; 1e-12 there) through B, whose elements are a few
//!   hartree/bohr, over the orbital gap of about half a hartree; the explicit terms move
//!   at first order in the SCF's commutator of 1e-10 through second
//!   derivative integrals of a few to ten hartree/bohr², and the two codes'
//!   fits differ by their solves' rounding at the JKFIT metric's
//!   conditioning, about 1e-10 (`df_hessian_device.rs`). The water's fused
//!   pass, `terms = false`, is held to the same total at the same bar. The
//!   ZnH₂'s Coulomb term and total are held to [`fit_conditioning_bar`],
//!   1.0e-6, its acCD metric conditioned at 3.5e7.
//! - **The terms' sum asymmetric by under 1e-10 of max |H|** before it is
//!   symmetrized: every explicit term is symmetric but for rounding and
//!   the response part is `R + Rᵀ`, so what is left is the explicit
//!   passes' rounding, about `√N ε` of the largest element over N added
//!   cells, far under the bar.
//! - **The translational sum rule within 1e-8** hartree/bohr²: zero in
//!   exact arithmetic, since every coordinate is solved; its residual is
//!   the CPHF's, through the response part's sums over the atoms of B, a
//!   few hartree/bohr, over the gap: second order in the tolerance in the
//!   stationary forms, `4 τ² / λ_min(M)`, at the full chain's 1e-6 as at
//!   the loaded cases' 1e-10.
//!
//! **Every GPU and forced batches**, the skew water in cc-pVDZ: two logical
//! GPUs of one card (and two devices, tier 5), plain and at the least
//! `[eri] mem_per_gpu` on a ring of one (one atom a response batch, the
//! cross terms a walk per pair of atoms, narrow aux batches), and one GPU
//! at that limit, each against the plain one-GPU run within 1e-10 of its
//! largest element (`docs/hessian.md`, "The bars"): the same arithmetic but
//! for the order of the sums across GPUs and batches, about `√N ε` of the
//! largest element, and the CPHF's path, which stops within its tolerance
//! of 1e-10 (these cases load the SCF, `common::TIGHT_CPHF`), a change in
//! H of the tolerance through B over the gap, about 1e-11 of the largest
//! element.
//!
//! Beside them, what the run writes holds the frequencies of every
//! internal mode, `3 n_atom − 6`, whatever the gradient (here not
//! stationary); and where `data/dipole_derivative.json` has the case, the
//! dipole derivative within 1e-8 e of PySCF's and **the static
//! polarizability within [`polarizability_bar`]** of its dense solve of the
//! same CPHF (`docs/hessian.md`, "Intensities").
//!
//! **Against the tree itself and at a minimum** (`docs/hessian.md`, "The
//! bars"), each by one run:
//!
//! - **The skew water's Hessian against a central difference of
//!   `[scf]` with `[gradient]` within 1e-5 hartree/bohr²**, at h = 1e-3
//!   bohr, along two seeded random unit directions v of all the atoms at
//!   once, `H v` against `(g(+h v) - g(-h v)) / 2h`, each displaced
//!   gradient a full SCF at the same tolerances: the step model has no
//!   nested rerun. The difference's truncation is `h²/6` times the
//!   gradient's third derivative, the energy's fourth, along v: water's
//!   largest along a coordinate is its O–H stretch's, `14 D a⁴` of a Morse
//!   curve at D ≈ 0.2 Eh and a ≈ 1.2 bohr⁻¹, about 6 hartree/bohr⁴, and
//!   the bar allows ten times that, 60, for the cross derivatives the
//!   Morse curve does not see and a unit direction mixes in:
//!   `1e-6 / 6 · 60 = 1e-5`. Each gradient moves at first order in its
//!   SCF's commutator, 1e-10, through derivative integrals of a few
//!   hartree/bohr, so the difference carries a few 1e-10 over `2h`, about
//!   1e-7, far under it. The difference is not taken here:
//!   `writes_the_difference_references` takes it once, five gradient
//!   calculations, and commits it with the gradient at the undisplaced
//!   geometry beside it to `tests/data/hessian_device_fd.json`
//!   (`docs/testing.md`, "Finite-difference references are generated, not
//!   recomputed"). The check holds the Hessian run's own gradient, its SCF
//!   loaded, to that copy first, the guard, within 1e-8 hartree/bohr, the
//!   gradient's own bar against PySCF: two SCFs at these tolerances along
//!   different paths give gradients a few 1e-10 apart, and a change to the
//!   chain past that is one the reference has not seen.
//! - **Water's frequencies at its DF-RHF/cc-pVDZ minimum within 1e-3
//!   cm⁻¹ of PySCF's** (`data/frequencies.json`, `thermo.harmonic_analysis`
//!   at `COMMON_ISOTOPE_MASSES`): the Hessian's 1e-7 hartree/bohr² against
//!   PySCF's, through the mass-weighting `1 / m_H ≈ 1 Da⁻¹` onto a mode
//!   carried by the hydrogens, moves an eigenvalue λ by about 1e-7, and
//!   the wavenumber ν by `ν δλ / 2λ`: at the bend, 1776 cm⁻¹ and λ ≈ 0.12
//!   hartree/(bohr² Da), 7e-4 cm⁻¹, the stretches less; the two codes'
//!   CODATA years move ν by 1e-8 of itself, 4e-5. **The six rigid motions'
//!   eigenvalues of the mass-weighted Hessian under 1e-6 of the bend's**,
//!   about 1.2e-7 hartree/(bohr² Da): zero at a stationary point in exact
//!   arithmetic, the translations' left by the sum rule, 1e-8, and the
//!   rotations' by the gradient, this tree's within 1e-8 of PySCF's
//!   minimum, over a hydrogen's distance from the centre, about 1.8 bohr,
//!   and its mass, each a few 1e-8 at most.
//!
//! **At the default screen** (`docs/hessian.md`, "The bars"): the stretched
//! water dimer's Hessian at the default `[eri] schwarz_threshold` against
//! the unscreened one, and the unscreened run's U summed over the atoms,
//! each at a bar derived in the case from the runs' own quantities.
//!
//! **The first-order Fock matrix** (`docs/hessian.md`, "What it holds"):
//! where the cubic requests them, the skew water's kept F^[x] and S^x,
//! the vir-occ block against the CPHF's residual and every block's
//! translational sum, at the bars the case derives.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;
use fb_steps::Scf;
use std::marker::PhantomData;

use fb_basis::molecule::atom::Element;
use fb_core::constants::{ELECTRON_MASSES_PER_DALTON, WAVENUMBERS_PER_HARTREE};
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{
    Config, EriManager, EriStep, Gradient, GradientTable, Hessian, HessianResponseStep,
    HessianTable, MainBus, ScfStep, run,
};
use serde_json::{Value, json};

use common::dimer::{
    AtDefaults, REDUCED_EXPONENT, at_defaults, column_sensitivities, largest_distance,
    orbital_hessian_bounds,
};
use common::{fast_tests, fd, max_abs, max_abs_difference};

/// The bar on each element of a term and of the total, hartree/bohr².
const TERM_BAR: f64 = 1e-7;
/// The condition number of cc-pVTZ-acCD-6-6's metric on the skew ZnH₂,
/// as `data/hessian_reference.py` measured it (the JKFIT sets' on the
/// water are 2.5e6). The reference's Coulomb term, and so its total, is
/// held to [`fit_conditioning_bar`] rather than [`TERM_BAR`].
const ACCD_METRIC_CONDITION: f64 = 3.5e7;
/// The bar on the terms' sum's asymmetry, of its largest element.
const ASYMMETRY_BAR: f64 = 1e-10;
/// The bar on the translational sum rule, hartree/bohr².
const SUM_RULE_BAR: f64 = 1e-8;
/// The bar of two GPUs and forced batches against the plain one-GPU run, of
/// its largest element.
const SAME_BAR: f64 = 1e-10;
/// The central difference's step, bohr.
const STEP: f64 = 1e-3;
/// The bar of the Hessian against the central difference, hartree/bohr².
const DIFFERENCE_BAR: f64 = 1e-5;
/// The guard's bar on the gradient against the reference's, hartree/bohr.
const GUARD_BAR: f64 = 1e-8;
/// The seeds of the two directions the difference is taken along.
const DIRECTIONS: [u64; 2] = [0x2506_0001, 0x2506_0002];
/// This file's reference, `tests/data/hessian_device_fd.json`.
const TEST: &str = "hessian_device";
/// What the reference was taken at: no Γ, the whole calculation.
const TAKEN: fd::Taken = fd::Taken {
    h: STEP,
    seed: 0,
    directions: DIRECTIONS,
};
/// The bar on each frequency against PySCF's, cm⁻¹.
const FREQUENCY_BAR: f64 = 1e-3;
/// The bar on each rigid motion's mass-weighted eigenvalue, of the bend's.
const RIGID_BAR: f64 = 1e-6;
/// The bar on each element of the dipole derivative against PySCF's, e.
const DIPOLE_BAR: f64 = 1e-8;
/// The bar on each IR intensity against PySCF's, km/mol.
const INTENSITY_BAR: f64 = 1e-2;

/// The case `name` of `data/dipole_derivative.json`.
fn dipole_case(name: &str) -> Value {
    let json: Value = serde_json::from_str(
        &std::fs::read_to_string(common::data("dipole_derivative.json")).unwrap(),
    )
    .unwrap();
    json["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("{name} is in the dipole reference"))
        .clone()
}

/// The floats of a JSON array, its rows' flattened.
fn flattened(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .flat_map(|x| match x.as_array() {
            Some(row) => row.iter().map(|e| e.as_f64().unwrap()).collect(),
            None => Vec::from([x.as_f64().unwrap()]),
        })
        .collect()
}

/// The case `name` of `data/hessian.json`.
fn case(name: &str) -> Value {
    let json: Value =
        serde_json::from_str(&std::fs::read_to_string(common::data("hessian.json")).unwrap())
            .unwrap();
    json["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("{name} is in the reference"))
        .clone()
}

/// The `.npy` the case's `key` names, its flat data row-major.
fn array(case: &Value, key: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&common::data(case[key].as_str().unwrap()))
        .unwrap()
        .data
}

/// What a Hessian calculation left.
struct Found {
    total: Vec<f64>,
    gradient: Vec<f64>,
    terms: Vec<(&'static str, Vec<f64>)>,
    asymmetry: f64,
    sum_rule: f64,
    frequencies: Vec<f64>,
    dipole_derivative: Vec<f64>,
    /// The quadrupole's and the octupole's, empty unless asked for.
    higher: [Vec<f64>; 2],
    intensities: Vec<f64>,
    /// `hessian_response`'s, three rows of three, and the dipole's
    /// columns' largest residual.
    polarizability: Vec<f64>,
    dipole_residual: f64,
    de: f64,
}

/// The run directory of the reference case `case`, under `tests/data/runs`.
fn fixture(case: &Value) -> &'static str {
    match case["name"].as_str().unwrap() {
        "h2o" => "h2o_skew_ccpvdz",
        "h2co" => "h2co_skew_ccpvdz",
        "h2o_tz" => "h2o_skew_ccpvtz",
        "znh2_tz" => "znh2_ccpvtz_accd",
        "h2o_minimum" => "h2o_minimum_ccpvdz",
        name => panic!("{name} has no run directory"),
    }
}

/// The Hessian calculation's config of `case`: its SCF loaded from the
/// case's run directory ([`common::loaded`]), or with `full` the whole
/// chain at [`tight`]'s tolerances, the run directory's.
fn config(case: &Value, full: bool) -> Config {
    if !full {
        return common::loaded(fixture(case), "[hessian]\n");
    }
    // FULL CHAIN: the family's representative, the Hessian on the chain
    // from the SAD guess.
    let mut config = common::reference_config(case, "hessian_");
    config.set_table("hessian", "").unwrap();
    *config.options_mut::<fb_steps::Hessian<fb_steps::Scf>>() = HessianTable::default();
    *config.options_mut::<fb_steps::Gradient<fb_steps::Scf>>() = GradientTable::default();
    tight(&mut config);
    config
}

/// The Hessian calculation of `case`, its terms apart when `terms`, its
/// SCF loaded, run.
fn hessian(case: &Value, terms: bool) -> Found {
    hessian_on(config(case, false), case, terms, &[0], None, 2).0
}

/// [`hessian`] of `config`, `case`'s, on `devices`, at `[eri]
/// mem_per_gpu` `mem` (unset for `None`) and `ring`; and the atoms a batch
/// of `hessian_response`.
fn hessian_on(
    mut config: Config,
    case: &Value,
    terms: bool,
    devices: &[i32],
    mem: Option<u64>,
    ring: usize,
) -> (Found, usize) {
    config.resources.devices = devices.to_vec();
    let eri = config.options_mut::<EriStep>();
    eri.mem_per_gpu = mem;
    eri.ring = ring;
    config
        .options_mut::<fb_steps::Hessian<fb_steps::Scf>>()
        .terms = terms;
    config
        .options_mut::<fb_steps::Gradient<fb_steps::Scf>>()
        .terms = terms;
    let run = run(config, Backing::Real).expect("the Hessian calculation runs");
    for line in run.report() {
        println!("{line}");
    }
    let scf = run.plan.output(ScfStep);
    assert!(scf.converged());
    // NaN for a case with no reference energy.
    let de = scf.energy() - case["energy"].as_f64().unwrap_or(f64::NAN);
    let response = run.plan.output(HessianResponseStep);
    let atoms = response.atoms();
    let out = run.plan.output(Hessian::<Scf>(PhantomData));
    let found = Found {
        total: out.total().to_vec(),
        gradient: run
            .plan
            .output(Gradient::<Scf>(PhantomData))
            .total()
            .to_vec(),
        terms: out.terms().map(|(name, t)| (name, t.to_vec())).collect(),
        asymmetry: out.asymmetry(),
        sum_rule: out.sum_rule(),
        frequencies: out.frequencies().to_vec(),
        dipole_derivative: out.dipole_derivative().to_vec(),
        higher: [2, 3].map(|order| out.moment_derivative(order).to_vec()),
        intensities: out.intensities().to_vec(),
        polarizability: response.polarizability().to_vec(),
        dipole_residual: max_abs(response.moment_residuals(1)),
        de,
    };
    (found, atoms)
}

/// `config` with no Schwarz screen and its SCF converged to 1e-12 Eh and a
/// commutator of 1e-10.
fn tight(config: &mut Config) {
    config.options_mut::<EriStep>().schwarz_threshold = 0.0;
    let scf = config.options_mut::<ScfStep>();
    scf.max_iterations = 200;
    scf.energy_tolerance = 1e-12;
    scf.commutator_tolerance = 1e-10;
}

/// `name`'s total and five terms against PySCF's within [`TERM_BAR`], its
/// asymmetry within [`ASYMMETRY_BAR`] of the largest element, its sum rule
/// within [`SUM_RULE_BAR`], and its frequencies one per internal mode; with
/// `fused`, the fused run's total at the same bar too; each run the whole
/// chain with `full`, else its SCF loaded.
fn check(name: &str, fused: bool, full: bool) {
    let case = case(name);
    let found = hessian_on(config(&case, full), &case, true, &[0], None, 2).0;
    let n_atom = case["atoms"].as_array().unwrap().len();
    let x = 3 * n_atom;
    assert_eq!(found.total.len(), x * x, "3 n_atom square");
    assert!(
        found.total.iter().all(|h| h.is_finite()),
        "{:?}",
        found.total
    );
    assert_eq!(found.terms.len(), 5, "five terms");
    let mut report = format!("{name}: E - E_pyscf = {:.1e}", found.de);
    let mut held = Vec::from([("total", found.total.clone(), array(&case, "total"))]);
    for (key, got) in &found.terms {
        held.push((key, got.clone(), array(&case, key)));
    }
    if fused {
        held.push((
            "total (fused)",
            hessian_on(config(&case, full), &case, false, &[0], None, 2)
                .0
                .total,
            array(&case, "total"),
        ));
    }
    // The Coulomb term and the total of a case whose fit is conditioned
    // past the JKFIT sets' carry the reference's own rounding.
    let fit_bar = (name == "znh2_tz").then(|| fit_conditioning_bar(&case));
    let mut over = Vec::new();
    for (key, got, want) in &held {
        assert_eq!(got.len(), want.len(), "{key}: 3 n_atom square");
        let worst = max_abs_difference(got, want);
        let bar = match fit_bar {
            Some(bar) if matches!(*key, "total" | "coulomb") => bar,
            _ => TERM_BAR,
        };
        report += &format!(", {key} {worst:.1e}");
        if worst > bar {
            over.push(format!("{key} over {bar:.1e}"));
        }
    }
    if let Some(bar) = fit_bar {
        report += &format!(" (coulomb and total held to {bar:.1e})");
    }
    let largest = max_abs(&found.total);
    report += &format!(
        "; max |H| {largest:.4}, asymmetry {:.1e} of it, sum rule {:.1e}, {} frequencies",
        found.asymmetry / largest,
        found.sum_rule,
        found.frequencies.len()
    );
    // The dipole derivative and the polarizability, where the dipole
    // reference has the case.
    let dipole = (!matches!(name, "h2o_tz" | "znh2_tz")).then(|| {
        let reference = dipole_case(name);
        let want = flattened(&reference["dipole_derivative"]);
        assert_eq!(found.dipole_derivative.len(), want.len(), "3 n_atom × 3");
        let alpha = flattened(&reference["polarizability"]);
        assert_eq!(found.polarizability.len(), 9, "three rows of three");
        (
            max_abs_difference(&found.dipole_derivative, &want),
            max_abs_difference(&found.polarizability, &alpha),
            polarizability_bar(&reference, found.dipole_residual),
        )
    });
    if let Some((worst, alpha, bar)) = dipole {
        report += &format!(", ∂μ/∂x {worst:.1e} off PySCF's, α {alpha:.1e} (bar {bar:.1e})");
    }
    println!("{report}");
    assert!(
        dipole.is_none_or(|(w, a, bar)| w <= DIPOLE_BAR && a <= bar),
        "{report}"
    );
    assert!(over.is_empty(), "{over:?}: {report}");
    assert!(found.asymmetry <= ASYMMETRY_BAR * largest, "{report}");
    assert!(found.sum_rule <= SUM_RULE_BAR, "{report}");
    assert_eq!(found.frequencies.len(), x - 6, "{report}");
}

/// The bar on each element of the static polarizability against
/// `reference`'s, bohr³, at the dipole's columns' largest residual
/// `residual`. The stationary form leaves the solve's error at second
/// order, `4 ‖r_Z‖² / λ_min`. The orbitals are each code's SCF's, both at
/// a commutator of 1e-10 ([`tight`]; the run directories' and PySCF's
/// `conv_tol_grad`): a rotation of about `1e-10 / λ_min`, which moves
/// `α = 4 μ_vo·M⁻¹ μ_vo` at first order through μ_vo and through M, each
/// about `8 ‖μ_vo‖² / λ_min` per unit of rotation, an estimate: `16
/// ‖μ_vo‖² 1e-10 / λ_min²` for the two codes' two channels, with
/// `‖μ_vo‖` and `λ_min` the reference's (`moment_vo_norms`, `lambda_min`).
/// 2.4e-8 bohr³ for the skew water, 2.3e-7 for the skew formaldehyde.
fn polarizability_bar(reference: &Value, residual: f64) -> f64 {
    let lambda = reference["lambda_min"].as_f64().unwrap();
    let mu_vo = reference["moment_vo_norms"][0].as_f64().unwrap();
    16.0 * mu_vo * mu_vo * 1e-10 / (lambda * lambda) + 4.0 * residual * residual / lambda
}

/// The bar on the Coulomb term and the total against a reference whose fit
/// is conditioned at [`ACCD_METRIC_CONDITION`], hartree/bohr²:
/// `κ ε √n_aux` times the reference Coulomb term's largest element. Both
/// codes solve with the metric's Cholesky factor, whose solve carries a
/// relative error of about `κ ε` per column, accumulated over `n_aux`
/// rows of rounding of random sign, `√n_aux`, onto a term of that size;
/// every other term reads no fit, or reads it only through exchange's
/// small product, and keeps [`TERM_BAR`]. For the skew ZnH₂, `3.5e7 ·
/// 2.2e-16 · √680 · 5.07`, 1.0e-6. It is no tighter than the reference's
/// own error: the same script rerun on another host moved its Coulomb term
/// by 2.0e-7, and PySCF's own Coulomb term breaks the translational sum
/// rule by 1.05e-7, where the device's whole Hessian is held to 1e-8
/// ([`SUM_RULE_BAR`]).
fn fit_conditioning_bar(case: &Value) -> f64 {
    let n_aux = case["naux"].as_u64().unwrap() as f64;
    ACCD_METRIC_CONDITION * f64::EPSILON * n_aux.sqrt() * max_abs(&array(case, "coulomb"))
}

/// The skew water in cc-pVDZ / cc-pVDZ-JKFIT, split and fused: the
/// family's representative, the whole chain.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_water_in_cc_pvdz_matches_pyscf() {
    check("h2o", true, true);
}

/// The skew formaldehyde in cc-pVDZ / cc-pVDZ-JKFIT: two heavy atoms,
/// twelve coordinates.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"; #4250):
/// `the_skew_water_in_cc_pvdz_matches_pyscf` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_formaldehyde_in_cc_pvdz_matches_pyscf() {
    if fast_tests() {
        return;
    }
    check("h2co", false, false);
}

/// The skew water in cc-pVTZ / cc-pVTZ-JKFIT: f shells, g in the fitting
/// set. Slow: the whole calculation over the larger sets.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_water_in_cc_pvtz_matches_pyscf() {
    if fast_tests() {
        return;
    }
    check("h2o_tz", false, false);
}

/// A skew ZnH₂ in cc-pVTZ / cc-pVTZ-acCD-6-6: g shells on the zinc, l = 7
/// and 8 in the fitting set, the first through the second derivative
/// integrals. Slow: the whole calculation over the larger sets.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_zinc_hydride_in_cc_pvtz_matches_pyscf() {
    if fast_tests() {
        return;
    }
    check("znh2_tz", false, false);
}

/// The least `[eri] mem_per_gpu` the skew water's calculation runs at on a
/// ring of `ring`: the SCF's, a derivative J/K run of one atom's and the
/// cross terms' batch of one occupied column, whichever is largest, so the
/// response's batches are one atom each, the cross terms walk once per
/// column at most and the passes' aux batches are narrow.
fn forced(case: &Value, ring: usize) -> u64 {
    let config = common::reference_config(case, "hessian_dims_");
    let bus = MainBus::setup(config, Backing::Dry).unwrap();
    let shared = bus.shared();
    let (dims, aux) = (&shared.dims, shared.aux.as_ref().unwrap());
    let run = EriManager::jk_derivative_least(&dims.eri, aux, dims.n_beta, 1);
    let cross = EriManager::hessian_least(&dims.eri, aux, dims.n_beta, 1);
    EriStep::least_mem_per_gpu(dims, ring)
        .max(run.0 as u64)
        .max(cross.0 as u64)
}

/// The skew water's Hessian on `devices`, plain and at forced batches on a
/// ring of one, each against the plain run on one GPU within 1e-10 of its
/// largest element; the forced runs one atom a batch.
fn across(devices: &[i32]) {
    let case = case("h2o");
    let (plain, _) = hessian_on(config(&case, false), &case, false, &[0], None, 2);
    let largest = max_abs(&plain.total);
    let mem = forced(&case, 1);
    let mut report = format!("h2o on {devices:?}, against one GPU of max |H| {largest:.4}:");
    for (what, on, mem, ring) in [
        ("plain", devices, None, 2),
        ("forced, ring 1", devices, Some(mem), 1),
        ("forced on one GPU, ring 1", &[0][..], Some(mem), 1),
    ] {
        let (found, atoms) = hessian_on(config(&case, false), &case, false, on, mem, ring);
        let off = max_abs_difference(&found.total, &plain.total);
        report += &format!(" {what} ({atoms} atoms a batch) {:.1e};", off / largest);
        assert!(off <= SAME_BAR * largest, "{report}");
        if mem.is_some() {
            assert_eq!(atoms, 1, "{report}");
        }
    }
    println!("{report}");
}

/// Two logical GPUs of one card, plain and at forced batches on a ring of
/// one, and one GPU at forced batches, each against the plain one-GPU run.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `the_skew_water_in_cc_pvdz_matches_pyscf` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_gpus_of_one_card_and_forced_batches_give_one_gpus_hessian() {
    if fast_tests() {
        return;
    }
    across(&[0, 0]);
}

/// The same on two devices.
#[test]
#[ignore = "tier 5: needs two GPUs"]
fn tier5_two_devices_give_one_gpus_hessian() {
    across(&[0, 1]);
}

/// The gradient calculation of `case`, at [`tight`]'s tolerances, run: its
/// total, `n_atom × 3`.
fn gradient(case: &Value) -> Vec<f64> {
    // FULL CHAIN: a displaced geometry, which no run directory holds.
    let mut config = common::reference_config(case, "hessian_difference_");
    config.set_table("gradient", "").unwrap();
    *config.options_mut::<fb_steps::Gradient<fb_steps::Scf>>() = GradientTable::default();
    tight(&mut config);
    let run = run(config, Backing::Real).expect("the gradient calculation runs");
    assert!(run.plan.output(ScfStep).converged());
    run.plan
        .output(Gradient::<Scf>(PhantomData))
        .total()
        .to_vec()
}

/// `case` with its atoms moved by `by` along `v`, bohr, named `name`.
fn displaced(case: &Value, by: f64, v: &[f64], name: &str) -> Value {
    let mut moved = case.clone();
    for (x, step) in v.iter().enumerate() {
        let coord = &mut moved["atoms"][x / 3]["coord"][x % 3];
        *coord = (coord.as_f64().unwrap() + by * step).into();
    }
    moved["name"] = name.into();
    moved
}

/// The skew water in cc-pVDZ / cc-pVDZ-JKFIT along each direction against
/// the committed central difference of `[scf]` with `[gradient]` at
/// h = [`STEP`], within [`DIFFERENCE_BAR`], after the gradient's guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_water_matches_a_central_difference_of_the_gradient() {
    let case = case("h2o");
    let reference = fd::read(TEST, &TAKEN, "h2o");
    let found = hessian(&case, false);
    let moved_by = fd::guard(TEST, &reference, &found.gradient, GUARD_BAR);
    let n = 3 * case["atoms"].as_array().unwrap().len();
    assert_eq!(found.total.len(), n * n, "3 n_atom square");
    let mut worst = 0.0_f64;
    for (&seed, want) in DIRECTIONS.iter().zip(&reference.difference) {
        let v = fd::direction(seed, n);
        worst = worst.max(max_abs_difference(&fd::along(&found.total, &v), want));
    }
    let report = format!(
        "h2o along {DIRECTIONS:#x?} against the central difference at h = {STEP:e}: guard moved \
         {moved_by:.1e} of {GUARD_BAR:e}, {worst:.1e} hartree/bohr², max |H| {:.4}",
        max_abs(&found.total)
    );
    println!("{report}");
    assert!(worst <= DIFFERENCE_BAR, "{report}");
}

/// The generator (`docs/testing.md`, "Finite-difference references are
/// generated, not recomputed"): `[scf]` with `[gradient]` at the skew
/// water, the guard's value, and its central difference along each
/// direction, `(g(+h v) - g(-h v)) / 2h`, each displaced gradient the
/// whole chain, written to `tests/data/hessian_device_fd.json`. It runs
/// only under `FB_WRITE_FD_REFERENCES=1` (`fd::command`); otherwise it
/// returns at once, so no gate takes a difference.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let case = case("h2o");
    let n = 3 * case["atoms"].as_array().unwrap().len();
    let difference = DIRECTIONS
        .iter()
        .enumerate()
        .map(|(d, &seed)| {
            let v = fd::direction(seed, n);
            let [plus, minus] = [1.0, -1.0].map(|sign: f64| {
                let side = if sign > 0.0 { "plus" } else { "minus" };
                gradient(&displaced(
                    &case,
                    sign * STEP,
                    &v,
                    &format!("h2o_{d}_{side}"),
                ))
            });
            plus.iter()
                .zip(&minus)
                .map(|(p, m)| (p - m) / (2.0 * STEP))
                .collect()
        })
        .collect();
    let cases = std::collections::BTreeMap::from([(
        "h2o".to_owned(),
        fd::Case {
            value: gradient(&case),
            difference,
        },
    )]);
    fd::write(TEST, &TAKEN, &cases);
}

/// The eigenvalues of the symmetric `n × n` `a`, column-major, by cyclic
/// Jacobi to round-off.
fn eigenvalues(mut a: Vec<f64>, n: usize) -> Vec<f64> {
    for _ in 0..100 {
        let off: f64 = (0..n)
            .flat_map(|j| (0..j).map(move |i| (i, j)))
            .map(|(i, j)| a[i + n * j] * a[i + n * j])
            .sum();
        if off < 1e-40 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p + n * q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (a[q + n * q] - a[p + n * p]) / (2.0 * apq);
                let t = if theta == 0.0 {
                    1.0
                } else {
                    theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[k + n * p], a[k + n * q]);
                    a[k + n * p] = c * akp - s * akq;
                    a[k + n * q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p + n * k], a[q + n * k]);
                    a[p + n * k] = c * apk - s * aqk;
                    a[q + n * k] = s * apk + c * aqk;
                }
            }
        }
    }
    (0..n).map(|i| a[i + n * i]).collect()
}

/// Water at PySCF's DF-RHF/cc-pVDZ/cc-pVDZ-JKFIT minimum: its three
/// frequencies within [`FREQUENCY_BAR`] of PySCF's, and the six rigid
/// motions' eigenvalues of the mass-weighted Hessian, at PySCF's masses,
/// under [`RIGID_BAR`] of the bend's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_frequencies_at_its_minimum_match_pyscfs() {
    let json: Value =
        serde_json::from_str(&std::fs::read_to_string(common::data("frequencies.json")).unwrap())
            .unwrap();
    let reference = json["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "h2o")
        .expect("h2o is in the reference");
    let floats = |v: &Value| -> Vec<f64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    let atoms: Vec<(u8, Vec<f64>)> = reference["atoms"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| (a["z"].as_u64().unwrap() as u8, floats(&a["bohr"])))
        .collect();
    let case = json!({
        "name": "h2o_minimum",
        "atoms": atoms
            .iter()
            .map(|(z, r)| json!({"symbol": Element::from_z(*z).unwrap().symbol(), "coord": r}))
            .collect::<Vec<_>>(),
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
        "charge": 0,
        "multiplicity": 1,
    });
    let found = hessian(&case, false);
    let want = floats(&reference["frequencies"]);
    let worst = max_abs_difference(&found.frequencies, &want);
    let mut report = format!(
        "h2o at its minimum: frequencies {:?} cm⁻¹, {worst:.1e} off PySCF's; H {:.1e} off PySCF's",
        found.frequencies,
        max_abs_difference(&found.total, &floats(&reference["hessian"]))
    );
    assert_eq!(found.frequencies.len(), want.len(), "{report}");
    let dipole = dipole_case("h2o_minimum");
    let dipole_worst = max_abs_difference(
        &found.dipole_derivative,
        &flattened(&dipole["dipole_derivative"]),
    );
    let intensities = flattened(&dipole["intensities"]);
    let intensity_worst = max_abs_difference(&found.intensities, &intensities);
    report += &format!(
        "; ∂μ/∂x {dipole_worst:.1e} off PySCF's; intensities {:?} km/mol, {intensity_worst:.1e} off \
         PySCF's",
        found.intensities
    );
    assert_eq!(found.intensities.len(), intensities.len(), "{report}");

    // The rigid motions, orthonormal in mass-weighted coordinates: the
    // translations √m e_k, then the rotations √m (e_k × r) about the centre
    // of mass, by Gram-Schmidt twice.
    let masses = floats(&reference["masses"]);
    let n = 3 * atoms.len();
    let total: f64 = masses.iter().sum();
    let centre: Vec<f64> = (0..3)
        .map(|k| {
            atoms
                .iter()
                .zip(&masses)
                .map(|((_, r), m)| m * r[k])
                .sum::<f64>()
                / total
        })
        .collect();
    let mut q: Vec<Vec<f64>> = Vec::new();
    for motion in 0..6 {
        let mut v = vec![0.0; n];
        for (i, ((_, r), m)) in atoms.iter().zip(&masses).enumerate() {
            let p: Vec<f64> = (0..3).map(|k| r[k] - centre[k]).collect();
            let e = match motion {
                0..3 => {
                    let mut e = [0.0; 3];
                    e[motion] = 1.0;
                    e
                }
                3 => [0.0, -p[2], p[1]],
                4 => [p[2], 0.0, -p[0]],
                _ => [-p[1], p[0], 0.0],
            };
            for k in 0..3 {
                v[3 * i + k] = m.sqrt() * e[k];
            }
        }
        for _ in 0..2 {
            for u in &q {
                let dot: f64 = u.iter().zip(&v).map(|(a, b)| a * b).sum();
                v.iter_mut().zip(u).for_each(|(e, u)| *e -= dot * u);
            }
        }
        let norm = v.iter().map(|e| e * e).sum::<f64>().sqrt();
        q.push(v.iter().map(|e| e / norm).collect());
    }
    // Qᵀ H_m Q, H_m = M^(−1/2) H M^(−1/2).
    let sqrt_mass = |i: usize| masses[i / 3].sqrt();
    let h_m = |i: usize, j: usize| found.total[i * n + j] / (sqrt_mass(i) * sqrt_mass(j));
    let mut block = vec![0.0; 36];
    for a in 0..6 {
        for b in 0..6 {
            block[a + 6 * b] = (0..n)
                .flat_map(|i| (0..n).map(move |j| (i, j)))
                .map(|(i, j)| q[a][i] * h_m(i, j) * q[b][j])
                .sum();
        }
    }
    let rigid = eigenvalues(block, 6);
    let bend =
        (found.frequencies[0] / WAVENUMBERS_PER_HARTREE).powi(2) * ELECTRON_MASSES_PER_DALTON;
    let largest = max_abs(&rigid);
    report += &format!(
        "; rigid eigenvalues {:?}, the largest {:.1e} of the bend's {bend:.4}",
        rigid.iter().map(|l| format!("{l:.1e}")).collect::<Vec<_>>(),
        largest / bend
    );
    println!("{report}");
    assert!(worst <= FREQUENCY_BAR, "{report}");
    assert!(largest <= RIGID_BAR * bend, "{report}");
    assert!(dipole_worst <= DIPOLE_BAR, "{report}");
    assert!(intensity_worst <= INTENSITY_BAR, "{report}");
}

/// The default screen against none on the stretched water dimer of
/// `gradient_device.rs` (`tests/common/dimer.rs`), whose default screen
/// drops shell pairs, each SCF at the tight commutator; and the unscreened
/// run's U summed over the atoms. A Hessian of the dimer is about two
/// seconds on the card.
///
/// **The bar on the screen,** per element, first order in what moves, from
/// the two runs' quantities, as the gradient's
/// (`gradient_device.rs::the_default_screen_keeps_the_gradient`) one
/// derivative on. β is the dropped columns' bound the build measures, `S_E`
/// and `S_F` the energy's and the Fock matrix's sensitivity to a dropped
/// column (`column_sensitivities`), μ [`REDUCED_EXPONENT`], R the dimer's
/// largest distance, u the largest `‖U^x‖_F`, `‖C‖` `‖C_o‖₂ ‖C_v‖₂`, and
/// `λ_min`, `λ_max` the floor and the ceiling of the CPHF's M
/// (`orbital_hessian_bounds`).
///
/// The bar is an estimate, not a proven bound. Like the gradient's, it
/// leaves out the kept columns' term,
/// `T_x = Σ_Q tr(ω_Q · C_oᵀ Bˣ_Q C_o)` one derivative on, which needs the
/// fitted Bˣ's occupied-occupied block and `‖B^{xy}‖`, neither read back;
/// and its `2 μ R` and `4 μ² R²` factors leave out the Gaussian's own
/// shift.
///
/// - **The dropped columns' second derivative** through the energy's
///   sensitivity: `∂²/∂x∂y` of the Gaussian product `exp(−μR²)` is
///   `(4 μ² R_x R_y − 2 μ δ)` of it, so `S_E (4 μ² R² + 2 μ) β`.
/// - **Their first derivative through the response part**: it moves the
///   skeleton Fock derivative by `S_F 2 μ R β`, so `B^x` by `‖C‖` times
///   that, and `−2 (B^x·U^y + B^y·U^x)` by `4 (δB^x·U^y + δB^y·U^x)`
///   (`B^x·δU^y = U^x·δB^y`, M symmetric): `8 u ‖C‖ S_F 2 μ R β`.
/// - **Each CPHF's tolerance**: a computed `U^y` is off by `M⁻¹ r^y`, so
///   `B^x·U^y` by `U^x·r^y`, and the response part by at most
///   `4 u r_max`, `r_max` the run's largest true residual.
/// - **The orbitals' rotation**: the screen's Fock change, `‖C‖ S_F β` in
///   the MO block, turns them by at most that over `λ_min`, and each SCF's
///   final commutator r by `√2 r / 4 λ_min` (`κ = (4 M)⁻¹ w`,
///   `convergence_error`). How far a turn of `‖κ‖` moves the Hessian needs
///   the third derivative, which no step forms; it is taken as `Λ ‖κ‖`,
///   `Λ = 4 Σ max |explicit term| + (8 + 4 λ_max / λ_min) max |response|`:
///   each explicit term a product of at most four orbital factors, each
///   moved by `‖κ‖` of itself, and the response part `−2 B^x M⁻¹ B^y`
///   four in its two B and `M⁻¹`'s turn, at most `4 ‖κ‖ λ_max / λ_min`.
///   That scale is an estimate too.
///
/// **The bar on U's sum over the atoms**, per axis k, in the Frobenius
/// norm: the right-hand sides' sum `Σ_A B^(3A+k)` is zero by translational
/// invariance at any orbitals, so the solutions' sum solves M against the
/// residuals' sum and the right-hand sides' rounding: at most
/// `(Σ_A r_A + √N ε Σ_A (λ_max ‖U^A‖ + r_A)) / λ_min`, N = `n_aux n_ao²`
/// the terms a derivative J/K element sums.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `gradient_device.rs`' `the_default_screen_keeps_the_gradient`, over the
/// same two runs, is its representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_default_screen_keeps_the_hessian_and_u_sums_to_zero_over_the_atoms() {
    if fast_tests() {
        return;
    }
    let none = at_defaults(Some(0.0), true, true);
    let screened = at_defaults(None, true, true);
    assert_eq!(none.dropped, 0, "threshold 0 drops nothing");
    assert!(screened.dropped >= 1, "the default screen drops a pair");
    let (s_e, s_f) = column_sensitivities(none, screened);
    let (lambda_min, lambda_max) = orbital_hessian_bounds(none);
    let (mu, r, beta) = (REDUCED_EXPONENT, largest_distance(), screened.dropped_bound);
    let u = none.u.max(screened.u);
    let largest_residual = |run: &AtDefaults| max_abs(&run.cphf_residuals);
    let explicit = s_e * (4.0 * mu * mu * r * r + 2.0 * mu) * beta;
    let first = 8.0 * u * none.c_norms * s_f * 2.0 * mu * r * beta;
    let cphf = 4.0 * u * (largest_residual(none) + largest_residual(screened));
    let term_max = |name: &str| max_abs(&none.terms.iter().find(|t| t.0 == name).unwrap().1);
    let scale = 4.0
        * ["one_electron", "nuclear_repulsion", "coulomb", "exchange"]
            .iter()
            .map(|t| term_max(t))
            .sum::<f64>()
        + (8.0 + 4.0 * lambda_max / lambda_min) * term_max("response");
    let turn = (none.c_norms * s_f * beta
        + std::f64::consts::SQRT_2 * (none.residual + screened.residual) / 4.0)
        / lambda_min;
    let bar = explicit + first + cphf + scale * turn;
    let miss = max_abs_difference(&screened.hessian, &none.hessian);

    // U's sum over the atoms, the unscreened run's.
    let n = none.epsilon.len();
    let rows = (n - none.n_occ) * none.n_occ;
    let n_atom = none.cphf_residuals.len() / 3;
    let n_aux = none.b.len() / none.columns.len();
    let rounding = ((n_aux * n * n) as f64).sqrt() * f64::EPSILON;
    let (mut drift, mut drift_bar) = (0.0_f64, f64::INFINITY);
    for k in 0..3 {
        let mut sum = vec![0.0; rows];
        let (mut residuals, mut rhs) = (0.0, 0.0);
        for a in 0..n_atom {
            let x = 3 * a + k;
            let col = &none.u_all[x * rows..(x + 1) * rows];
            sum.iter_mut().zip(col).for_each(|(s, v)| *s += v);
            let norm = col.iter().map(|v| v * v).sum::<f64>().sqrt();
            residuals += none.cphf_residuals[x];
            rhs += lambda_max * norm + none.cphf_residuals[x];
        }
        let norm = sum.iter().map(|v| v * v).sum::<f64>().sqrt();
        let bound = (residuals + rounding * rhs) / lambda_min;
        if norm - bound > drift - drift_bar || k == 0 {
            (drift, drift_bar) = (norm, bound);
        }
    }

    let report = format!(
        "water dimer Hessian: the default screen drops {} shell pairs, bound {beta:.1e}; \
         S_E {s_e:.1e}, S_F {s_f:.1e} Eh; ‖C‖ {:.1e}; max ‖U^x‖ {u:.2e}; M in \
         [{lambda_min:.3}, {lambda_max:.1}]; commutators {:.1e} and {:.1e}; CPHF residuals \
         {:.1e} and {:.1e}; bar {explicit:.1e} explicit + {first:.1e} first + {cphf:.1e} \
         CPHF + {:.1e} turn (scale {scale:.1}) = {bar:.1e}; max |ΔH| = {miss:.1e} \
         hartree/bohr² of max |H| {:.3}; ‖Σ_A U‖ {drift:.1e}, bar {drift_bar:.1e}",
        screened.dropped,
        none.c_norms,
        none.residual,
        screened.residual,
        largest_residual(none),
        largest_residual(screened),
        scale * turn,
        max_abs(&none.hessian),
    );
    println!("{report}");
    assert!(miss <= bar, "{report}");
    assert!(drift <= drift_bar, "{report}");
}

/// What a Hessian run left for the CPHF's default against a tight solve:
/// the response part H_resp and the moments' derivatives through
/// `[scf.response] moment_derivatives`, the largest coordinate residual and
/// each order's moments' largest, the most sweeps a batch took, and the
/// singlet orbital Hessian's lowest eigenvalue less its Davidson
/// residual, when the run checked its stability; at `[scf.response]
/// tolerance`. And what the bar's rounding reads: `√(n_aux n_ao²)`, the
/// length of the J/K pass's sums behind each element of `M U`; `n_vir
/// n_occ`, a column's; the largest `‖U^x‖`; the largest `ε_a − ε_i`, M's
/// diagonal, which estimates `‖M‖`; and each order's largest `‖M_e,vo‖`.
struct Solved {
    tolerance: f64,
    response: Vec<f64>,
    derivatives: Vec<Vec<f64>>,
    residual: f64,
    moment_residuals: Vec<f64>,
    sweeps: usize,
    floor: Option<f64>,
    sums: f64,
    vo: f64,
    u: f64,
    lambda_max: f64,
    norms: Vec<f64>,
}

/// The skew water's Hessian at `[scf.response] tolerance` `tolerance`, or at
/// its default for `None`, and `[scf.response] moment_derivatives` `highest`,
/// its SCF loaded, with the stability check when `stability`.
fn solved_at(tolerance: Option<f64>, highest: usize, stability: bool) -> Solved {
    let case = case("h2o");
    let mut config = common::loaded(fixture(&case), "[hessian]\n");
    // A Hessian alone requests no ceiling: the default, 1e-6, where unset.
    let tolerance = fb_steps::ResponseRequest::default().tolerance(tolerance);
    let table = config.options_mut::<fb_steps::HessianResponseStep>();
    table.tolerance = Some(tolerance);
    table.moment_derivatives = highest;
    if stability {
        config.set_table("scf.stability", "").unwrap();
    }
    let run = run(config, Backing::Real).expect("the Hessian calculation runs");
    let response = run.plan.output(HessianResponseStep);
    let out = run.plan.output(Hessian::<Scf>(PhantomData));
    let shared = run.plan.bus().shared();
    let dims = &shared.dims;
    let (n, o) = (dims.n_ao, dims.n_beta);
    let vo = (n - o) * o;
    let scf = run.plan.output(ScfStep);
    let (eps, c) = (scf.epsilon(), scf.c());
    let u = response
        .u()
        .chunks(vo)
        .map(|x| x.iter().map(|v| v * v).sum::<f64>().sqrt())
        .fold(0.0, f64::max);
    // ‖M_e,vo‖ = ‖C_vᵀ M_e C_o‖_F, M_e about the xyz frame's origin as
    // the step takes it, each order's largest.
    let norms = (1..=highest)
        .map(|order| {
            let nc = (order + 1) * (order + 2) / 2;
            let mut moments = vec![0.0; nc * n * n];
            fb_integrals_host::r_moment::moment_into(&shared.basis, [0.0; 3], order, &mut moments);
            moments
                .chunks_exact(n * n)
                .map(|m| {
                    let mut sum = 0.0;
                    for i in 0..o {
                        let t: Vec<f64> = (0..n)
                            .map(|p| (0..n).map(|q| m[p + n * q] * c[q + n * i]).sum())
                            .collect();
                        for a in o..n {
                            let v: f64 = (0..n).map(|p| c[p + n * a] * t[p]).sum();
                            sum += v * v;
                        }
                    }
                    sum.sqrt()
                })
                .fold(0.0, f64::max)
        })
        .collect();
    let floor = stability.then(|| {
        let check = run.plan.output(fb_steps::StabilityStep);
        let singlet = check.singlet().expect("the singlet check ran");
        singlet.eigenvalues()[0] - singlet.residuals()[0]
    });
    Solved {
        tolerance,
        response: run
            .plan
            .output(fb_steps::ResponseHessianStep)
            .response()
            .to_vec(),
        derivatives: (1..=highest)
            .map(|order| out.moment_derivative(order).to_vec())
            .collect(),
        residual: max_abs(response.residuals()),
        moment_residuals: (1..=highest)
            .map(|order| max_abs(response.moment_residuals(order)))
            .collect(),
        sweeps: response.sweeps(),
        floor,
        sums: ((dims.eri.n_aux * n * n) as f64).sqrt(),
        vo: vo as f64,
        u,
        lambda_max: eps[n - 1] - eps[0],
        norms,
    }
}

/// **The CPHF at its default tolerance against a tight solve** (#2484,
/// #2662, `docs/hessian.md`, "The bars"): the skew water's response part
/// H_resp and dipole derivative with `[scf.response] tolerance` at its default
/// against the same at [`common::TIGHT_CPHF`], one run each. They are what
/// reads the tolerance: the other four terms and the dipole derivative's
/// host terms take no U, and the explicit pass's atomic sums move them
/// from run to run by more than this bar (2 to 8e-12 hartree/bohr² of the
/// total on the gfx1200, #2662), which `SAME_BAR` holds elsewhere. The bar
/// is two parts.
///
/// - **The solves' error.** A solution off by `e = −M⁻¹ r`, r its true
///   residual (each column's absolute Euclidean norm, which the stop and
///   the bound both take), moves the response term
///   `−2 (B̃^x·U^y + B̃^y·U^x)` by `4 r^x·M⁻¹ r^y`, at most
///   `4 ‖r^x‖ ‖r^y‖ / λ_min(M)`, and the dipole derivative's `−4 d^x_c` by
///   `4 r_Z^c·M⁻¹ r^x`; both runs' errors add. λ_min is floored by the
///   stability check's lowest singlet eigenvalue of the same M less its
///   residual.
/// - **Each run's rounding**, which the difference of two whole response
///   calculations carries twice. The stationary form reads the computed
///   `r = B − M U` at first order (`B̃ = B + r`), so the rounding of `M U`
///   and of B enters unreduced: each element sums `√(n_aux n_ao²)` terms'
///   worth through the J/K passes, each about `‖M‖ ‖U‖`, so
///   `‖δr‖ ≈ 2 √(n_aux n_ao²) ε λ_max ‖U‖`, through `4 ‖U‖` into H_resp;
///   the closing product `B̃ᵀ U` adds `4 √(n_vir n_occ) ε λ_max ‖U‖²`. The
///   dipole's `Z·r` takes the same δr through `4 ‖Z‖ ≤ 4 ‖μ_vo‖ / λ_min`,
///   and `μ·U` adds `4 √(n_vir n_occ) ε ‖μ_vo‖ ‖U‖`. `‖M‖` is estimated by
///   M's largest diagonal element, the largest `ε_a − ε_i`.
///
/// A first-order form would miss by `‖B‖ ‖r‖ / λ_min`, a few 1e-6 here,
/// orders over the bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_default_cphf_tolerance_keeps_a_tight_solves_hessian_and_dipole_derivative() {
    let loose = solved_at(None, 1, true);
    let tight = solved_at(Some(common::TIGHT_CPHF), 1, false);
    let lambda = loose.floor.unwrap();
    assert!(lambda > 0.0, "M is positive definite: floor {lambda:e}");
    let eps = f64::EPSILON;
    let (sums, vo, u, lambda_max, mu) = (
        tight.sums,
        tight.vo,
        tight.u,
        tight.lambda_max,
        tight.norms[0],
    );
    let (loose_dipole, tight_dipole) = (loose.moment_residuals[0], tight.moment_residuals[0]);
    let solves_h = 4.0 * (loose.residual.powi(2) + tight.residual.powi(2)) / lambda;
    let rounding_h = 2.0 * 4.0 * eps * lambda_max * u * u * (2.0 * sums + vo.sqrt());
    let h_bar = solves_h + rounding_h;
    let solves_d = 4.0 * (loose_dipole * loose.residual + tight_dipole * tight.residual) / lambda;
    let rounding_d = 2.0 * 4.0 * eps * mu * u * (2.0 * sums * lambda_max / lambda + vo.sqrt());
    let d_bar = solves_d + rounding_d;
    let h_off = max_abs_difference(&loose.response, &tight.response);
    let d_off = max_abs_difference(&loose.derivatives[0], &tight.derivatives[0]);
    let report = format!(
        "skew water: CPHF at {:e}, {} sweeps, residuals {:.1e} (dipole {:.1e}); at \
         {:e}, {} sweeps, residuals {:.1e} (dipole {:.1e}); λ_min(M) ≥ {lambda:.3}, \
         λ_max ≈ {lambda_max:.1}, max ‖U‖ {u:.2}, max ‖μ_vo‖ {mu:.2}; max |ΔH_resp| {h_off:.1e} \
         against {h_bar:.1e} ({solves_h:.1e} solves + {rounding_h:.1e} rounding) \
         hartree/bohr²; max |Δ∂μ/∂x| {d_off:.1e} against {d_bar:.1e} ({solves_d:.1e} + \
         {rounding_d:.1e}) e",
        loose.tolerance,
        loose.sweeps,
        loose.residual,
        loose_dipole,
        tight.tolerance,
        tight.sweeps,
        tight.residual,
        tight_dipole,
    );
    println!("{report}");
    assert!(!h_off.is_nan() && h_off <= h_bar, "{report}");
    assert!(!d_off.is_nan() && d_off <= d_bar, "{report}");
}

/// The skew water's quadrupole and octupole derivatives, `[scf.response]
/// moment_derivatives = 3`, its SCF loaded and the CPHF at
/// [`common::TIGHT_CPHF`], against PySCF's
/// (`data/dipole_derivative_reference.py`), and their translational sum
/// rule (`docs/hessian.md`, "Intensities", "The bars"). By analysis, one
/// run: past the dipole the response term reads U at first order, off by
/// `4 ‖M_e,vo‖ ‖r^x‖ / λ_min(M)`, at the CPHF's tolerance and the
/// reference's `moment_vo_norms` and `lambda_min` (its M's, the same
/// approximation's) 2.7e-9 e bohr and 7.3e-9 e bohr²; beside it the
/// dipole's own [`DIPOLE_BAR`], whose terms (the orbitals' at the SCF's
/// commutator, the explicit integrals' and the fit's rounding) each go
/// through the moment integrals and so scale by the order's `‖M_e,vo‖`
/// over the dipole's: 1.7e-8 and 4.7e-8. The sum `Σ_A ∂M_e/∂R_Ak` is
/// `e_k M_(e − 1_k)`, the order below's moment, PySCF's, within
/// [`SUM_RULE_BAR`] plus U's first-order error summed over the atoms, `4
/// ‖M_e,vo‖ √n_atom τ / λ_min`. The dipole derivative is held at its own
/// bar beside them, and the key leaves it the dipole's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_waters_quadrupole_and_octupole_derivatives_match_pyscf() {
    let case = case("h2o");
    let reference = dipole_case("h2o");
    let mut config = config(&case, false);
    config
        .options_mut::<fb_steps::HessianResponseStep>()
        .moment_derivatives = 3;
    let found = hessian_on(config, &case, false, &[0], None, 2).0;
    let n_atom = case["atoms"].as_array().unwrap().len();
    let norms = flattened(&reference["moment_vo_norms"]);
    let lambda = reference["lambda_min"].as_f64().unwrap();
    let first_order = |order: usize| 4.0 * norms[order - 1] * common::TIGHT_CPHF / lambda;
    let dipole = max_abs_difference(
        &found.dipole_derivative,
        &flattened(&reference["dipole_derivative"]),
    );
    let mut report = format!("h2o: ∂μ/∂x {dipole:.1e} off PySCF's");
    let mut over = Vec::new();
    if dipole > DIPOLE_BAR {
        over.push("dipole".to_owned());
    }
    // The order below's moments, PySCF's: the dipole, the quadrupole.
    let below = [
        flattened(&reference["dipole"]),
        flattened(&reference["quadrupole"]),
    ];
    let powers = |order: usize| fb_integrals_host::r_moment::components(order);
    for (order, key) in [(2, "quadrupole_derivative"), (3, "octupole_derivative")] {
        let got = &found.higher[order - 2];
        let want = flattened(&reference[key]);
        let nc = powers(order).len();
        assert_eq!(got.len(), 3 * n_atom * nc, "{key}: 3 n_atom × {nc}");
        let worst = max_abs_difference(got, &want);
        let bar = DIPOLE_BAR * (norms[order - 1] / norms[0]).max(1.0) + first_order(order);
        // Σ_A ∂M_e/∂R_Ak against e_k M_(e − 1_k).
        let lower = powers(order - 1);
        let mut drift = 0.0_f64;
        for k in 0..3 {
            for (c, e) in powers(order).into_iter().enumerate() {
                let sum: f64 = (0..n_atom).map(|a| got[nc * (3 * a + k) + c]).sum();
                let want = if e[k] == 0 {
                    0.0
                } else {
                    let mut lowered = e;
                    lowered[k] -= 1;
                    let at = lower.iter().position(|p| *p == lowered).unwrap();
                    e[k] as f64 * below[order - 2][at]
                };
                drift = drift.max((sum - want).abs());
            }
        }
        let sum_bar = SUM_RULE_BAR + first_order(order) * (n_atom as f64).sqrt();
        report += &format!(
            ", {key} {worst:.1e} (bar {bar:.1e}), sum rule {drift:.1e} (bar {sum_bar:.1e})"
        );
        if worst > bar || drift > sum_bar {
            over.push(key.to_owned());
        }
    }
    println!("{report}");
    assert!(over.is_empty(), "{over:?}: {report}");
}

/// **The quadrupole's and the octupole's derivatives at the CPHF's
/// default against a tight solve** (#2699, `docs/hessian.md`,
/// "Intensities", "The bars"): the skew water's, `[scf.response]
/// moment_derivatives = 3`, its SCF loaded, at the default `[scf.response]
/// tolerance` against the same at [`common::TIGHT_CPHF`], one run each.
/// Each order's moments are response columns of their own, read in the
/// stationary form as the dipole's are, so the bar is the dipole's of
/// [`the_default_cphf_tolerance_keeps_a_tight_solves_hessian_and_dipole_derivative`]
/// at each order's own residuals and moment integrals:
///
/// - **the solves' error**, `4 (‖r_Z^e‖ ‖r^x‖ + the tight run's) /
///   λ_min(M)`, `r_Z^e` the order's columns' largest residual, λ_min
///   floored by the stability check's lowest singlet eigenvalue less its
///   residual;
/// - **each run's rounding**, the computed `r = B − M U` read at first
///   order through `4 ‖Z^e‖ ≤ 4 ‖M_e,vo‖ / λ_min`, and `M_e·U`'s `4
///   √(n_vir n_occ) ε ‖M_e,vo‖ ‖U‖`, twice.
///
/// The host terms take no U and the same loaded D. U read at first order,
/// as before #2699, would miss by `4 ‖M_e,vo‖ ‖r^x‖ / λ_min`, about 7e-5
/// e bohr² for the octupole here, orders over this bar.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"; #4250): two runs,
/// a tight solve beside the default;
/// `the_default_cphf_tolerance_keeps_a_tight_solves_hessian_and_dipole_derivative`,
/// the same two runs' dipole order, is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_default_cphf_tolerance_keeps_a_tight_solves_quadrupole_and_octupole_derivatives() {
    if fast_tests() {
        return;
    }
    let loose = solved_at(None, 3, true);
    let tight = solved_at(Some(common::TIGHT_CPHF), 3, false);
    let lambda = loose.floor.unwrap();
    assert!(lambda > 0.0, "M is positive definite: floor {lambda:e}");
    let eps = f64::EPSILON;
    let (sums, vo, u, lambda_max) = (tight.sums, tight.vo, tight.u, tight.lambda_max);
    let mut report = format!(
        "skew water: CPHF at {:e}, {} sweeps, residual {:.1e}; at {:e}, {} sweeps, residual \
         {:.1e}; λ_min(M) ≥ {lambda:.3}, λ_max ≈ {lambda_max:.1}, max ‖U‖ {u:.2}",
        loose.tolerance,
        loose.sweeps,
        loose.residual,
        tight.tolerance,
        tight.sweeps,
        tight.residual,
    );
    let mut over = Vec::new();
    for (order, name) in [(2, "quadrupole"), (3, "octupole")] {
        let at = order - 1;
        let norm = tight.norms[at];
        let (r_loose, r_tight) = (loose.moment_residuals[at], tight.moment_residuals[at]);
        let solves = 4.0 * (r_loose * loose.residual + r_tight * tight.residual) / lambda;
        let rounding = 2.0 * 4.0 * eps * norm * u * (2.0 * sums * lambda_max / lambda + vo.sqrt());
        let bar = solves + rounding;
        let off = max_abs_difference(&loose.derivatives[at], &tight.derivatives[at]);
        report += &format!(
            "; {name}: residuals {r_loose:.1e} and {r_tight:.1e}, max ‖M_e,vo‖ {norm:.2}, \
             max |Δ∂M/∂x| {off:.1e} against {bar:.1e} ({solves:.1e} solves + {rounding:.1e} \
             rounding)"
        );
        if off.is_nan() || off > bar {
            over.push(name);
        }
    }
    println!("{report}");
    assert!(over.is_empty(), "{over:?}: {report}");
}

/// The bar on each element of `Σ_A F^[3A+k]` and `Σ_A S^(3A+k)`,
/// hartree/bohr and 1/bohr.
const TRANSLATION_BAR: f64 = 1e-9;

/// The bar on each element of the vir-occ block's CPHF condition past the
/// column's true residual: the rounding of the carries.
const CARRY_BAR: f64 = 1e-10;

/// **The first-order Fock matrix kept** (#2797, `docs/hessian.md`, "What
/// it holds"): the skew water, its SCF loaded and the CPHF at
/// [`common::TIGHT_CPHF`], the response's chain with the first-order
/// stacks asked of it by hand as the cubic asks them, one run.
///
/// - **The vir-occ block meets the CPHF.** `F^[x]_ai − ε_i S^x_ai +
///   (ε_a − ε_i) U^x_ai` is `M U^x − B^x`, the solve's residual `−r^x_ai`,
///   whose every element the column's true residual norm bounds; past it,
///   [`CARRY_BAR`] for the rounding: G(D^x) comes from a fitted J/K pass
///   and the solve's `M U` from the MO store's blocks
///   (`explicit_orbital_hessian = false`), the same fitted
///   tensor, each element a sum of about `√(n_aux n_ao²)` terms of the
///   size of the elements, some 1e-13 here.
/// - **The translational sum, every block.** `Σ_A S^(3A+k)` is zero term
///   by term, the integrals' derivatives summed over their centres, and
///   `Σ_A F^[3A+k]` the skeleton's likewise plus `G(Σ_A D^(3A+k))`, the
///   first-order density's sum, which solves M against the residuals' sum:
///   three columns of at most 1e-10 over λ_min(M), about 0.5 hartree, then
///   through G's contraction of a few, under [`TRANSLATION_BAR`].
/// - **Both symmetric**, within `n_ao ε` of their largest element, the
///   carries' rounding: `Cᵀ X C` of a symmetric X.
/// - **The files**: `first_order_fock_whole_mo.npy` and
///   `overlap_derivative_whole_mo.npy` read back to the `Output`'s
///   stacks exactly.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_first_order_fock_matrix_meets_the_cphf_and_sums_to_zero_over_the_atoms() {
    let dir = common::fresh_output("hessian_device_first_order");
    let mut config = common::loaded(fixture(&case("h2o")), "[hessian]\n");
    config.output = Some(dir.clone());
    let keys = config.options_mut::<HessianResponseStep>();
    // The MO store's products, not the triangle the unset key takes.
    (keys.write, keys.explicit_orbital_hessian) = (Some(true), Some(false));
    let mut dag = fb_core_gpu::flow::Dag::new();
    dag.add(fb_steps::OverlapStep)
        .add(fb_steps::CoreHamiltonianStep)
        .add(fb_steps::GuessStep)
        .add(fb_steps::OrthogonalizerStep)
        .add(fb_steps::MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(fb_steps::MoStoreStep)
        .add(fb_steps::HessianShellStep)
        .add(HessianResponseStep)
        .request(
            HessianResponseStep,
            fb_steps::ResponseRequest {
                first_order: true,
                ..Default::default()
            },
        );
    let executor = fb_core_gpu::flow::Executor::new(config.resources.host_task_threads);
    let plan = dag
        .build(MainBus::setup(config, Backing::Real).unwrap())
        .unwrap();
    plan.budget(&executor).unwrap();
    std::fs::create_dir(&dir).unwrap();
    plan.execute(&executor).expect("the response's chain runs");
    let shared = plan.bus().shared();
    let dims = &shared.dims;
    let (n, o, x, n_atom) = (dims.n_ao, dims.n_beta, 3 * dims.n_atom, dims.n_atom);
    let (v, n2) = (n - o, n * n);
    let eps = plan.output(ScfStep).epsilon().to_vec();
    let response = plan.output(HessianResponseStep);
    let [s, f] = response.first_order();
    assert_eq!((s.len(), f.len()), (n2 * x, n2 * x));
    let (u, residuals) = (response.u(), response.residuals());

    // The vir-occ block against the CPHF's residual.
    let mut condition = (0.0_f64, 0, 0.0);
    for c in 0..x {
        let worst = (0..o)
            .flat_map(|i| (0..v).map(move |a| (i, a)))
            .map(|(i, a)| {
                let at = c * n2 + (o + a) + n * i;
                (f[at] - eps[i] * s[at] + (eps[o + a] - eps[i]) * u[a + v * i + v * o * c]).abs()
            })
            .fold(0.0, f64::max);
        if worst - residuals[c] > condition.0 - condition.2 || c == 0 {
            condition = (worst, c, residuals[c]);
        }
    }

    // The translational sum of each axis, every element.
    let mut sums = [0.0_f64; 2];
    for (sum, stack) in sums.iter_mut().zip([f, s]) {
        for k in 0..3 {
            for e in 0..n2 {
                let total: f64 = (0..n_atom).map(|a| stack[(3 * a + k) * n2 + e]).sum();
                *sum = sum.max(total.abs());
            }
        }
    }

    // Symmetry.
    let asymmetry = |stack: &[f64]| {
        (0..x)
            .flat_map(|c| (0..n).flat_map(move |p| (0..n).map(move |q| (c, p, q))))
            .map(|(c, p, q)| (stack[c * n2 + p + n * q] - stack[c * n2 + q + n * p]).abs())
            .fold(0.0, f64::max)
    };
    let symmetry_bar = |stack: &[f64]| n as f64 * f64::EPSILON * max_abs(stack);

    let report = format!(
        "skew water, F^[x] and S^x kept: the vir-occ condition's largest element {:.1e} at \
         coordinate {} against its residual {:.1e} + {CARRY_BAR:e}; max |Σ_A F^[x]| {:.1e}, \
         max |Σ_A S^x| {:.1e} (bar {TRANSLATION_BAR:e}); asymmetry F^[x] {:.1e} (bar {:.1e}), \
         S^x {:.1e} (bar {:.1e}); max |F^[x]| {:.2}",
        condition.0,
        condition.1,
        condition.2,
        sums[0],
        sums[1],
        asymmetry(f),
        symmetry_bar(f),
        asymmetry(s),
        symmetry_bar(s),
        max_abs(f),
    );
    println!("{report}");
    assert!(
        !condition.0.is_nan() && condition.0 <= condition.2 + CARRY_BAR,
        "{report}"
    );
    assert!(
        sums.iter().all(|m| !m.is_nan() && *m <= TRANSLATION_BAR),
        "{report}"
    );
    assert!(asymmetry(f) <= symmetry_bar(f), "{report}");
    assert!(asymmetry(s) <= symmetry_bar(s), "{report}");

    for (file, stack) in [
        ("overlap_derivative_whole_mo.npy", s),
        ("first_order_fock_whole_mo.npy", f),
    ] {
        let mut read = vec![f64::NAN; n2 * x];
        fb_io::npy::read_npy_c_into(&dir.join(file), &[x, n, n], &mut read).unwrap();
        assert_eq!(read, stack, "{file} holds the Output's stack");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

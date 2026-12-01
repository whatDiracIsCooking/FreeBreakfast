//! `calculation = "hessian"` on a card (tier 4): the whole DF-RHF
//! Hessian, term by term, against PySCF's `df.hessian.rhf` (auxbasis
//! response 2) over the same documents, fitting set and geometry
//! (`data/hessian_reference.py`, its CPHF column by column to 1e-12): a
//! skew water and a skew formaldehyde (no symmetry to hide a sign) in
//! cc-pVDZ / cc-pVDZ-JKFIT, and the skew water in cc-pVTZ / cc-pVTZ-JKFIT,
//! f shells on the oxygen and g in the fitting set, a slow case
//! (`docs/testing.md`, "Slow cases"; `the_skew_water_in_cc_pvdz_matches_pyscf`
//! is its representative). Each runs the calculation's plan, `[hessian]
//! terms = true`, the SCF converged to 1e-12 Eh and a commutator of 1e-10,
//! no Schwarz screen, `[eri]` otherwise at its defaults, NaN-filled, under
//! the allocation record every test binary of the steps installs
//! (`tests/common`).
//!
//! **The bars, one run, by analysis** (`docs/hessian.md`, "The bars").
//!
//! - **The total and each of the five terms within 1e-7 hartree/bohr²** of
//!   PySCF's: the response part carries the two CPHF tolerances (1e-10
//!   here, 1e-12 there) through B, whose elements are a few hartree/bohr,
//!   over the orbital gap of about half a hartree; the explicit terms move
//!   at first order in the SCF's commutator of 1e-10 through second
//!   derivative integrals of a few to ten hartree/bohr², and the two codes'
//!   fits differ by their solves' rounding at the JKFIT metric's
//!   conditioning, about 1e-10 (`df_hessian_device.rs`). The water's fused
//!   pass, `terms = false`, is held to the same total at the same bar.
//! - **The terms' sum asymmetric by under 1e-10 of max |H|** before it is
//!   symmetrized: every explicit term is symmetric but for rounding and
//!   the response part is `R + Rᵀ`, so what is left is the explicit
//!   passes' rounding, about `√N ε` of the largest element over N added
//!   cells, far under the bar.
//! - **The translational sum rule within 1e-8** hartree/bohr²: zero in
//!   exact arithmetic, since every coordinate is solved; its residual is
//!   the CPHF tolerance, 1e-10, through the response part's sums over the
//!   atoms of B, a few hartree/bohr, over the gap.
//!
//! **Every GPU and forced batches**, the skew water in cc-pVDZ: two logical
//! GPUs of one card (and two devices, tier 5), plain and at the least
//! `[eri] mem_per_gpu` on a ring of one (one atom a response batch, the
//! cross terms a walk per pair of atoms, narrow aux batches), and one GPU
//! at that limit, each against the plain one-GPU run within 1e-10 of its
//! largest element (`docs/hessian.md`, "The bars"): the same arithmetic but
//! for the order of the sums across GPUs and batches, about `√N ε` of the
//! largest element, and the CPHF's path, which stops within its tolerance
//! of 1e-10, a change in H of the tolerance through B over the gap, about
//! 1e-11 of the largest element.
//!
//! Beside them, what the run writes holds the frequencies of every
//! internal mode, `3 n_atom − 6`, whatever the gradient (here not
//! stationary).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's run"
)]

mod common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{
    Calculation, EriManager, EriStep, GradientTable, HessianResponseStep, HessianStep,
    HessianTable, MainBus, ScfStep, run,
};
use serde_json::Value;

use common::{fast_tests, max_abs, max_abs_difference};

/// The bar on each element of a term and of the total, hartree/bohr².
const TERM_BAR: f64 = 1e-7;
/// The bar on the terms' sum's asymmetry, of its largest element.
const ASYMMETRY_BAR: f64 = 1e-10;
/// The bar on the translational sum rule, hartree/bohr².
const SUM_RULE_BAR: f64 = 1e-8;
/// The bar of two GPUs and forced batches against the plain one-GPU run, of
/// its largest element.
const SAME_BAR: f64 = 1e-10;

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
    terms: Vec<(&'static str, Vec<f64>)>,
    asymmetry: f64,
    sum_rule: f64,
    frequencies: usize,
    de: f64,
}

/// The Hessian calculation of `case`, its terms apart when `terms`, run.
fn hessian(case: &Value, terms: bool) -> Found {
    hessian_on(case, terms, &[0], None, 2).0
}

/// [`hessian`] on `devices`, at `[eri] mem_per_gpu` `mem` (unset for
/// `None`) and `ring`; and the atoms a batch of `hessian_response`.
fn hessian_on(
    case: &Value,
    terms: bool,
    devices: &[i32],
    mem: Option<u64>,
    ring: usize,
) -> (Found, usize) {
    let mut config = common::reference_config(case, "hessian_");
    config.resources.devices = devices.to_vec();
    let eri = config.eri.as_mut().unwrap();
    eri.mem_per_gpu = mem;
    eri.ring = ring;
    config.calculation = Some(Calculation::Hessian);
    let mut table = HessianTable::default();
    table.terms = terms;
    config.hessian = Some(table);
    let mut gradient = GradientTable::default();
    gradient.terms = terms;
    config.gradient = Some(gradient);
    config.eri.as_mut().unwrap().schwarz_threshold = 0.0;
    let scf = config.scf.as_mut().unwrap();
    scf.max_iterations = 200;
    scf.energy_tolerance = 1e-12;
    scf.commutator_tolerance = 1e-10;
    let run = run(config, Backing::Real).expect("the Hessian calculation runs");
    for line in run.report() {
        println!("{line}");
    }
    let scf = run.plan.output(ScfStep);
    assert!(scf.converged());
    let de = scf.energy() - case["energy"].as_f64().unwrap();
    let atoms = run.plan.output(HessianResponseStep).atoms();
    let out = run.plan.output(HessianStep);
    let found = Found {
        total: out.total().to_vec(),
        terms: out.terms().map(|(name, t)| (name, t.to_vec())).collect(),
        asymmetry: out.asymmetry(),
        sum_rule: out.sum_rule(),
        frequencies: out.frequencies().len(),
        de,
    };
    (found, atoms)
}

/// `name`'s total and five terms against PySCF's within [`TERM_BAR`], its
/// asymmetry within [`ASYMMETRY_BAR`] of the largest element, its sum rule
/// within [`SUM_RULE_BAR`], and its frequencies one per internal mode; with
/// `fused`, the fused run's total at the same bar too.
fn check(name: &str, fused: bool) {
    let case = case(name);
    let found = hessian(&case, true);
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
            hessian(&case, false).total,
            array(&case, "total"),
        ));
    }
    let mut worst_all = 0.0_f64;
    for (key, got, want) in &held {
        assert_eq!(got.len(), want.len(), "{key}: 3 n_atom square");
        let worst = max_abs_difference(got, want);
        report += &format!(", {key} {worst:.1e}");
        worst_all = worst_all.max(worst);
    }
    let largest = max_abs(&found.total);
    report += &format!(
        "; max |H| {largest:.4}, asymmetry {:.1e} of it, sum rule {:.1e}, {} frequencies",
        found.asymmetry / largest,
        found.sum_rule,
        found.frequencies
    );
    println!("{report}");
    assert!(worst_all <= TERM_BAR, "{report}");
    assert!(found.asymmetry <= ASYMMETRY_BAR * largest, "{report}");
    assert!(found.sum_rule <= SUM_RULE_BAR, "{report}");
    assert_eq!(found.frequencies, x - 6, "{report}");
}

/// The skew water in cc-pVDZ / cc-pVDZ-JKFIT, split and fused.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_water_in_cc_pvdz_matches_pyscf() {
    check("h2o", true);
}

/// The skew formaldehyde in cc-pVDZ / cc-pVDZ-JKFIT: two heavy atoms,
/// twelve coordinates.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_formaldehyde_in_cc_pvdz_matches_pyscf() {
    check("h2co", false);
}

/// The skew water in cc-pVTZ / cc-pVTZ-JKFIT: f shells, g in the fitting
/// set. Slow: the whole calculation over the larger sets.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_water_in_cc_pvtz_matches_pyscf() {
    if fast_tests() {
        return;
    }
    check("h2o_tz", false);
}

/// The least `[eri] mem_per_gpu` the skew water's calculation runs at on a
/// ring of `ring`: the SCF's, a derivative J/K run of one atom's and the
/// cross terms' two atom blocks', whichever is largest, so the response's
/// batches are one atom each, the cross terms walk once per pair of atoms
/// and the passes' aux batches are narrow.
fn forced(case: &Value, ring: usize) -> u64 {
    let config = common::reference_config(case, "hessian_dims_");
    let bus = MainBus::setup(config, Backing::Dry).unwrap();
    let shared = bus.shared();
    let (dims, aux) = (&shared.dims, shared.aux.as_ref().unwrap());
    let run = EriManager::jk_derivative_least(&dims.eri, aux, dims.n_beta, 1);
    let cross = EriManager::hessian_least(&dims.eri, aux, dims.n_beta, 2);
    EriStep::least_mem_per_gpu(dims, ring)
        .max(run.0 as u64)
        .max(cross.0 as u64)
}

/// The skew water's Hessian on `devices`, plain and at forced batches on a
/// ring of one, each against the plain run on one GPU within 1e-10 of its
/// largest element; the forced runs one atom a batch.
fn across(devices: &[i32]) {
    let case = case("h2o");
    let (plain, _) = hessian_on(&case, false, &[0], None, 2);
    let largest = max_abs(&plain.total);
    let mem = forced(&case, 1);
    let mut report = format!("h2o on {devices:?}, against one GPU of max |H| {largest:.4}:");
    for (what, on, mem, ring) in [
        ("plain", devices, None, 2),
        ("forced, ring 1", devices, Some(mem), 1),
        ("forced on one GPU, ring 1", &[0][..], Some(mem), 1),
    ] {
        let (found, atoms) = hessian_on(&case, false, on, mem, ring);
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
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_gpus_of_one_card_and_forced_batches_give_one_gpus_hessian() {
    across(&[0, 0]);
}

/// The same on two devices.
#[test]
#[ignore = "tier 5: needs two GPUs"]
fn tier5_two_devices_give_one_gpus_hessian() {
    across(&[0, 1]);
}

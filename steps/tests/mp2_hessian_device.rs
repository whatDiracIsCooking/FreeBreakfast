//! `calculation = "mp2_hessian"` on a card (tier 4, `docs/mp2_hessian.md`,
//! "The bars"): the closed-shell DF-MP2 Hessian through the calculation's
//! own plan, `mp2_hessian` after the three parts, against the generated
//! Richardson references of `data/mp2_hessian.json`
//! (`data/mp2_hessian_reference.py`, central differences of the dense
//! script's analytic gradient over PySCF's integrals, the same fit and the
//! tree's own basis documents).
//!
//! The SCF is loaded from the case's committed run directory
//! (`common::loaded`), converged to 1e-12 Eh and a commutator of 1e-10:
//! water's from `h2o_skew_ccpvdz`, the references' skew geometry, and
//! carbon monoxide's from `co_ccpvtz`. The skew ammonium has no run
//! directory, so its case runs the chain at those tolerances. The CPHF
//! runs at the calculation's default, 1e-10.
//!
//! **The bars, by analysis, one run.**
//!
//! - **The Hessian against the Richardson reference, 1e-7 hartree/bohr² an
//!   element**: the reference's own error, the dense gradient's 1e-10 over
//!   h = 1e-3 bohr and the residual fourth-order truncation, the page's
//!   bar; the CPHF's first-order error at 1e-10, 3e-12, under it by four
//!   orders.
//! - **The sum's asymmetry, 1e-10 of max |H|**: the explicit part is
//!   symmetric term by term and the amplitudes' and response parts'
//!   asymmetries cancel at exact amplitudes and U, so what is left is the
//!   rounding and the solves' residuals through first-order forms.
//! - **The sum over the atoms per axis, 1e-8**, the solves' tolerances
//!   over the second index.
//! - **The frequencies within 1e-2 cm⁻¹ of the reference's**, the
//!   Hessian's 1e-7 through the mass-weighting (`docs/hessian.md`, "The
//!   bars").
//! - **The dipole derivative against the Richardson reference, 1e-6 e an
//!   element**: the reference's own error, the dense dipole's 1e-10 over
//!   h = 1e-3 bohr with the difference's residual truncation; the CPHF's
//!   first-order error at 1e-10, 0.12 τ = 1.2e-11 e, under it by five
//!   orders.
//! - **On the waters, the dipole derivative against the dense script's
//!   analytic one (`data/mp2_hessian_terms.json`), 1e-8 e**: the three
//!   solves' tolerances over the gap, through dipole integrals of a few
//!   bohr, the bar `docs/hessian.md` holds the DF-RHF dipole derivative
//!   to; the fixtures' SCF commutator, 1e-10, through `4 ‖μ_vo‖`, under it.
//! - **The IR intensities within 0.1 km/mol of the reference's**:
//!   `2 K ‖∂μ/∂Q‖ δ(∂μ/∂Q)` at the dipole derivative's 1e-6 and the
//!   modes' turn by the Hessian's 1e-7 (`docs/hessian.md`, "The bars",
//!   its intensities' row at ten times the Hessian's error).
//! - **The dipole derivative's sum over the atoms per axis, the charge
//!   times the identity within 1e-8 e**: translational invariance, the
//!   solves' tolerances over the atoms.
//! - **`[hessian] terms` on water: the three parts sum to the
//!   unsymmetrized total within 1e-12**, the adds' rounding.
//! - **The narrowest batches and two logical GPUs against the plain run,
//!   1e-10 of the largest element**, the Hessian's and the dipole
//!   derivative's: the same arithmetic but for the order of the sums. No
//!   bitwise check.
//!
//! NaN-filled, under the allocation record every test binary of the steps
//! installs (`tests/common`).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own configs, outside any step's run"
)]

mod common;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Plan};
use fb_steps::{
    Calculation, Config, HessianResponseStep, MainBus, Mp2DfHessianStep, Mp2HessianAmplitudesStep,
    Mp2HessianResponseStep, Mp2HessianStep, ScfStep, StepTable,
};
use serde_json::Value;

/// The bar on an element against the Richardson reference,
/// hartree/bohr².
const REFERENCE_BAR: f64 = 1e-7;
/// The bar on the sum's asymmetry, of max |H|.
const ASYMMETRY_BAR: f64 = 1e-10;
/// The bar on the sum over the atoms, an axis.
const SUM_BAR: f64 = 1e-8;
/// The bar on a frequency, cm⁻¹.
const FREQUENCY_BAR: f64 = 1e-2;
/// The bar on a dipole derivative's element against the Richardson
/// reference, e.
const DIPOLE_REFERENCE_BAR: f64 = 1e-6;
/// The bar on a dipole derivative's element against the dense script's
/// analytic one, e.
const DIPOLE_DENSE_BAR: f64 = 1e-8;
/// The bar on an intensity, km/mol.
const INTENSITY_BAR: f64 = 0.1;
/// The bar on the dipole derivative's sum over the atoms, an axis, e.
const DIPOLE_SUM_BAR: f64 = 1e-8;
/// The bar on the parts' sum against the total.
const TERMS_BAR: f64 = 1e-12;
/// The bar on a placement against the plain run, of the largest element.
const PLACEMENT_BAR: f64 = 1e-10;

/// The reference case `name` of `mp2_hessian.json`.
fn case(name: &str) -> Value {
    let text = std::fs::read_to_string(common::data("mp2_hessian.json")).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    all["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"))
        .clone()
}

/// `value`'s numbers, rows flattened.
fn floats(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|v| match v.as_array() {
            Some(row) => row.iter().map(|x| x.as_f64().unwrap()).collect(),
            None => Vec::from([v.as_f64().unwrap()]),
        })
        .collect()
}

/// The config over the run directory `fixture`, its SCF loaded.
fn loaded(fixture: &str, frozen: usize) -> Config {
    common::mp2_hessian(common::loaded(fixture, Calculation::Hessian), frozen)
}

/// The skew ammonium's config, its SCF run at the fixtures' tolerances,
/// unscreened, every electron correlated.
// FULL CHAIN: the references' skew ammonium has no run directory; its SCF runs at the fixtures' tolerances, 1e-12 Eh and a commutator of 1e-10, unscreened.
fn ammonium() -> Config {
    let mut reference = case("nh4_ccpvdz");
    reference["multiplicity"] = 1.into();
    let mut config = common::reference_config(&reference, "mp2_hessian_");
    let scf = config.scf.as_mut().unwrap();
    (
        scf.max_iterations,
        scf.energy_tolerance,
        scf.commutator_tolerance,
    ) = (200, 1e-12, 1e-10);
    config.eri.as_mut().unwrap().schwarz_threshold = 0.0;
    common::mp2_hessian(config, 0)
}

/// The plan's Hessian against the reference case `name`: every element
/// within [`REFERENCE_BAR`], the asymmetry within [`ASYMMETRY_BAR`] of
/// max |H|, the sum rule within [`SUM_BAR`] and the frequencies within
/// [`FREQUENCY_BAR`].
fn check(name: &str, plan: &Plan<MainBus>) {
    let case = case(name);
    let h = plan.output(Mp2HessianStep);
    let reference = floats(&case["hessian"]);
    assert_eq!(h.total().len(), reference.len(), "{name}: 3 n_atom square");
    assert!(h.total().iter().all(|x| x.is_finite()), "{name}: finite");
    let off = common::max_abs_difference(h.total(), &reference);
    let largest = common::max_abs(&reference);
    let want = floats(&case["frequencies"]);
    let frequencies = h.frequencies();
    println!(
        "{name}: max |H| {largest:.3e}, {off:.2e} off the Richardson reference; asymmetry \
         {:.2e} ({:.2e} of max |H|), sum rule {:.2e}; CPHF {} sweeps, residual {:.1e}; \
         frequencies {frequencies:?}, the reference's {want:?}",
        h.asymmetry(),
        h.asymmetry() / largest,
        h.sum_rule(),
        plan.output(HessianResponseStep).sweeps(),
        common::max_abs(plan.output(HessianResponseStep).residuals()),
    );
    assert!(off <= REFERENCE_BAR, "{name}: {off:e} off the reference");
    assert!(
        h.asymmetry() <= ASYMMETRY_BAR * largest,
        "{name}: asymmetry {:e}",
        h.asymmetry()
    );
    assert!(
        h.sum_rule() <= SUM_BAR,
        "{name}: sum rule {:e}",
        h.sum_rule()
    );
    assert_eq!(frequencies.len(), want.len(), "{name}: the internal modes");
    let worst = common::max_abs_difference(frequencies, &want);
    println!("{name}: frequencies {worst:.2e} cm⁻¹ off the reference's");
    assert!(worst <= FREQUENCY_BAR, "{name}: frequencies {worst:e} off");

    // The dipole derivative and the intensities.
    let dmu = h.dipole_derivative();
    let reference = floats(&case["dipole_derivative"]);
    assert_eq!(dmu.len(), reference.len(), "{name}: 3 n_atom × 3");
    let off = common::max_abs_difference(dmu, &reference);
    let charge = case["charge"].as_f64().unwrap();
    let sum = (0..3)
        .flat_map(|k| (0..3).map(move |c| (k, c)))
        .map(|(k, c)| {
            let total: f64 = (k..dmu.len() / 3).step_by(3).map(|x| dmu[3 * x + c]).sum();
            (total - if k == c { charge } else { 0.0 }).abs()
        })
        .fold(0.0, f64::max);
    let (got, want) = (h.intensities(), floats(&case["intensities"]));
    assert_eq!(got.len(), want.len(), "{name}: an intensity a mode");
    let worst = common::max_abs_difference(got, &want);
    println!(
        "{name}: dipole derivative {off:.2e} e off the Richardson reference (max {:.3e}), its \
         sum over the atoms {sum:.2e} off the charge; intensities {got:?}, {worst:.2e} km/mol \
         off the reference's",
        common::max_abs(&reference)
    );
    assert!(
        off <= DIPOLE_REFERENCE_BAR,
        "{name}: dipole derivative {off:e} off"
    );
    assert!(
        sum <= DIPOLE_SUM_BAR,
        "{name}: dipole sum over atoms {sum:e}"
    );
    assert!(worst <= INTENSITY_BAR, "{name}: intensities {worst:e} off");
}

/// The water's dipole derivative at `frozen` frozen orbitals against the
/// dense script's analytic one within [`DIPOLE_DENSE_BAR`].
fn check_dense(frozen: usize, plan: &Plan<MainBus>) {
    let text = std::fs::read_to_string(common::data("mp2_hessian_terms.json")).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    let case = all["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["frozen"] == frozen)
        .unwrap();
    let want = floats(&case["dipole_derivative"]);
    let got = plan.output(Mp2HessianStep).dipole_derivative().to_vec();
    let off = common::max_abs_difference(&got, &want);
    println!("frozen {frozen}: dipole derivative {off:.2e} e off the dense script's");
    assert!(
        off <= DIPOLE_DENSE_BAR,
        "dipole derivative {off:e} off the dense"
    );
}

/// Water in cc-pVDZ at the skew geometry, every electron correlated.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_hessian_matches_the_reference() {
    let _card = common::hold_the_card();
    let plan = common::planned_and_run(loaded("h2o_skew_ccpvdz", 0));
    check("h2o_ccpvdz", &plan);
    check_dense(0, &plan);
}

/// Water in cc-pVDZ at the skew geometry, oxygen's 1s frozen.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_hessian_with_its_core_frozen_matches_the_reference() {
    let _card = common::hold_the_card();
    let plan = common::planned_and_run(loaded("h2o_skew_ccpvdz", 1));
    check("h2o_ccpvdz_fc", &plan);
    check_dense(1, &plan);
}

/// The skew ammonium cation in cc-pVDZ, every electron correlated.
///
/// Slow (`docs/testing.md`, "Slow cases"): the chain over five atoms from
/// the SCF; `waters_hessian_matches_the_reference` is its family's
/// representative.
// FULL CHAIN: the references' skew ammonium has no run directory; its SCF runs here at the fixtures' tolerances.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ammoniums_hessian_matches_the_reference() {
    if common::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let plan = common::planned_and_run(ammonium());
    assert!(plan.output(ScfStep).converged(), "ammonium's SCF converges");
    check("nh4_ccpvdz", &plan);
}

/// Carbon monoxide in cc-pVTZ, f shells reached, both 1s cores frozen.
///
/// Slow (`docs/testing.md`, "Slow cases"): cc-pVTZ's f shells through
/// every derivative call; `waters_hessian_matches_the_reference` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn carbon_monoxides_hessian_matches_the_reference() {
    if common::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    check(
        "co_ccpvtz",
        &common::planned_and_run(loaded("co_ccpvtz", 2)),
    );
}

/// `[hessian] terms` on water with its core frozen: the three parts by
/// name, each its step's, sum to the unsymmetrized total within
/// [`TERMS_BAR`], and the total is the reference's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_three_parts_sum_to_the_total() {
    let _card = common::hold_the_card();
    let mut config = loaded("h2o_skew_ccpvdz", 1);
    config.hessian.as_mut().unwrap().terms = true;
    let plan = common::planned_and_run(config);
    let h = plan.output(Mp2HessianStep);
    let names: Vec<&str> = h.terms().map(|(name, _)| name).collect();
    assert_eq!(names, ["explicit", "amplitudes", "response"]);
    let steps = [
        plan.output(Mp2DfHessianStep).total().to_vec(),
        plan.output(Mp2HessianAmplitudesStep).rows().to_vec(),
        plan.output(Mp2HessianResponseStep).total().to_vec(),
    ];
    let x = (h.total().len() as f64).sqrt() as usize;
    let mut sum = vec![0.0; h.total().len()];
    for ((name, term), step) in h.terms().zip(&steps) {
        assert_eq!(term, &step[..], "{name}: the step's part");
        sum.iter_mut().zip(term).for_each(|(s, t)| *s += t);
    }
    // The total is the sum symmetrized: each pair's mean.
    let symmetrized: Vec<f64> = (0..x * x)
        .map(|i| 0.5 * (sum[i] + sum[(i % x) * x + i / x]))
        .collect();
    let off = common::max_abs_difference(&symmetrized, h.total());
    println!("terms: their sum, symmetrized, {off:.1e} off the total");
    assert!(off <= TERMS_BAR, "the parts' sum, {off:e}");
    check("h2o_ccpvdz_fc", &plan);
}

/// Water with its core frozen at the narrowest batches, the least `[eri]
/// mem_per_gpu` and the least `[mp2] mem_per_gpu` (the density phase's or
/// one atom a batch of the amplitudes' loop), and at the plain limits on two logical GPUs of one card, each
/// against the plain run within [`PLACEMENT_BAR`] of the largest element.
///
/// Slow (`docs/testing.md`, "Slow cases"): the chain three times;
/// `waters_hessian_matches_the_reference` is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_narrowest_batches_and_two_gpus_give_the_plain_hessian() {
    if common::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let plain = common::planned_and_run(loaded("h2o_skew_ccpvdz", 1));
    let want = plain.output(Mp2HessianStep).total().to_vec();
    let want_dipole = plain.output(Mp2HessianStep).dipole_derivative().to_vec();
    let mut narrow = loaded("h2o_skew_ccpvdz", 1);
    narrow.eri.as_mut().unwrap().mem_per_gpu = Some(common::mp2_hessian_least_eri(&narrow, 1));
    let (q, a, v) = {
        let d = &plain.bus().shared().dims;
        (d.eri.n_aux, d.n_beta - 1, d.n_ao - d.n_beta)
    };
    narrow.mp2.as_mut().unwrap().mem_per_gpu = Some(common::mp2_hessian_least_mp2(q, a, v));
    let mut two = loaded("h2o_skew_ccpvdz", 1);
    two.resources.devices = vec![0, 0];
    for (what, config) in [("the narrowest batches", narrow), ("two GPUs", two)] {
        let plan = common::planned_and_run(config);
        let got = plan.output(Mp2HessianStep).total().to_vec();
        let (off, largest) = (
            common::max_abs_difference(&got, &want),
            common::max_abs(&want),
        );
        println!("{what}: {off:.2e} off the plain run, of {largest:.3e}");
        assert!(got.iter().all(|x| x.is_finite()), "{what}: finite");
        assert!(off <= PLACEMENT_BAR * largest, "{what}: {off:e}");
        let got = plan.output(Mp2HessianStep).dipole_derivative().to_vec();
        let (off, largest) = (
            common::max_abs_difference(&got, &want_dipole),
            common::max_abs(&want_dipole),
        );
        println!("{what}: dipole derivative {off:.2e} off the plain run's, of {largest:.3e}");
        assert!(off <= PLACEMENT_BAR * largest, "{what}: dipole {off:e}");
    }
}

/// The files `hessian_response` writes under the calculation beside the
/// eight of every plan: what the chain reads past them.
const KEPT_FILES: [&str; 7] = [
    "overlap_derivative_whole_mo.npy",
    "fock_derivative_whole_mo.npy",
    "first_order_two_electron_whole_mo.npy",
    "frozen_active_orbital_response.npy",
    "field_orbital_response.npy",
    "dipole_whole_mo.npy",
    "field_two_electron_whole_mo.npy",
];

/// Water with its core frozen, `hessian_response` written under the
/// calculation, then loaded from that run's directory: the loaded step's
/// U, whole stacks, frozen-active block and field bitwise the first run's,
/// the Hessian within [`PLACEMENT_BAR`] of max |H|, one run against
/// another of the tree (the chain's other steps run again on the card,
/// their sums in another order), and the reference's; and
/// each of [`KEPT_FILES`] missing is refused at a dry setup.
///
/// Slow (`docs/testing.md`, "Slow cases"): the chain twice;
/// `waters_hessian_with_its_core_frozen_matches_the_reference` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_loaded_hessian_response_gives_the_same_hessian() {
    if common::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let dir = common::fresh_output("mp2_hessian_device_response");
    let mut config = loaded("h2o_skew_ccpvdz", 1);
    config.output = Some(dir.clone());
    config.hessian_response = Some(StepTable {
        load: false,
        write: Some(true),
    });
    let ran = fb_steps::run(config, Backing::Real).expect("the run writing the response");
    for file in KEPT_FILES {
        assert!(dir.join(file).is_file(), "{file} is written");
    }

    // The SCF from the first run's files, which it wrote from the fixture's.
    let loading = || {
        let mut config = loaded("h2o_skew_ccpvdz", 1);
        config.input = Some(dir.clone());
        config.output = None;
        config.hessian_response = Some(StepTable {
            load: true,
            write: None,
        });
        config
    };
    let again = fb_steps::run(loading(), Backing::Real).expect("the run loading the response");
    assert!(again.loaded("hessian_response"), "the response is loaded");
    let (a, b) = (
        ran.plan.output(HessianResponseStep),
        again.plan.output(HessianResponseStep),
    );
    let bitwise = |x: &[f64], y: &[f64]| {
        x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits())
    };
    assert!(!a.frozen_active().is_empty(), "a block of the frozen core");
    for (what, got, want) in [
        ("U", b.u(), a.u()),
        ("S^x", b.stacks()[0], a.stacks()[0]),
        ("F^(x)", b.stacks()[1], a.stacks()[1]),
        ("G(D^x)", b.stacks()[2], a.stacks()[2]),
        (
            "the frozen-active block",
            b.frozen_active(),
            a.frozen_active(),
        ),
        ("U^F", b.field()[0], a.field()[0]),
        ("μ", b.field()[1], a.field()[1]),
        ("G(D^F)", b.field()[2], a.field()[2]),
    ] {
        assert!(bitwise(got, want), "the loaded {what}");
    }
    let (want, got) = (
        ran.plan.output(Mp2HessianStep),
        again.plan.output(Mp2HessianStep),
    );
    let largest = common::max_abs(want.total());
    let off = common::max_abs_difference(got.total(), want.total());
    println!(
        "water, response loaded: max |H_loaded - H| = {off:.2e} of max |H| {largest:.4} \
         (bar {PLACEMENT_BAR:e} of it)"
    );
    assert!(!off.is_nan() && off <= PLACEMENT_BAR * largest, "{off:e}");
    check("h2o_ccpvdz_fc", &again.plan);

    for file in KEPT_FILES {
        let (path, aside) = (dir.join(file), dir.join(format!("{file}.aside")));
        std::fs::rename(&path, &aside).unwrap();
        let refused = fb_steps::run(loading(), Backing::Dry);
        std::fs::rename(&aside, &path).unwrap();
        let Err(error) = refused else {
            panic!("a load without {file} is refused at setup");
        };
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{}", error.message);
        assert!(
            error.message.starts_with("[hessian_response] load = true")
                && error.message.contains(file),
            "{}",
            error.message
        );
    }
}

/// Water with its core frozen at the calculation's defaults, whose CPHF
/// takes the explicit orbital Hessian's products where the host holds the
/// triangle (`docs/mp2_hessian.md`, "Config"), against `[hessian]
/// explicit_orbital_hessian = false`, the MO store's products: the
/// Hessian and the dipole derivative within [`PLACEMENT_BAR`] of their
/// largest elements, each run's CPHF at 1e-10 entering both first order,
/// 2.9e-2 τ and 0.12 τ an element; and the default's the reference's.
///
/// Slow (`docs/testing.md`, "Slow cases"): the chain twice;
/// `waters_hessian_with_its_core_frozen_matches_the_reference` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_default_triangle_gives_the_mo_store_s_hessian() {
    if common::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let triangle = common::planned_and_run(loaded("h2o_skew_ccpvdz", 1));
    let held = |plan: &Plan<MainBus>| {
        let config = &plan.bus().shared().config;
        config.hessian.as_ref().unwrap().explicit_orbital_hessian
    };
    assert_eq!(
        held(&triangle),
        Some(true),
        "the default takes the triangle"
    );
    check("h2o_ccpvdz_fc", &triangle);
    let mut config = loaded("h2o_skew_ccpvdz", 1);
    config.hessian.as_mut().unwrap().explicit_orbital_hessian = Some(false);
    let store = common::planned_and_run(config);
    assert_eq!(held(&store), Some(false));
    let [want, got] = [&triangle, &store].map(|p| p.output(Mp2HessianStep));
    for (what, want, got) in [
        ("Hessian", want.total(), got.total()),
        (
            "dipole derivative",
            want.dipole_derivative(),
            got.dipole_derivative(),
        ),
    ] {
        let (off, largest) = (common::max_abs_difference(got, want), common::max_abs(want));
        println!("{what}: the MO store's {off:.2e} off the triangle's, of {largest:.3e}");
        assert!(off <= PLACEMENT_BAR * largest, "{what}: {off:e}");
    }
}

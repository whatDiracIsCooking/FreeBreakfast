//! `[gradient]` beside `[caspt2]` for one root of a state average, on a
//! card (tier 4), from the config on skewed H₂CO (cc-pVDZ / cc-pVDZ-JKFIT,
//! CAS(4,3), three roots) at each kind of weights: equal, where ζ turns the
//! roots, fixed and unequal, where Θ does, and dynamic, where every root's
//! Z-vector joins the mix (`docs/caspt2_gradient.md`, "One root of a state
//! average"). The Lagrangian's own numbers are `fb-mrpt`'s
//! (`mrpt/gpu/tests/device/caspt2_root_lagrangian_device.rs`); these hold
//! what the step hands the derivative pass and its files.
//!
//! **The bars** are [`super::caspt2_gradient_device`]'s, against the
//! committed differences of the same root's energy at the same weights.

use std::path::Path;

use fb_core_gpu::budget::Backing;
use fb_steps::{
    Caspt2ResponseReport, Caspt2ResponseStep, Caspt2Step, Casscf, CasscfStep, Config, Gradient,
    Run, run,
};
use serde_json::Value;

use super::caspt2_gradient_device::{RESPONSE_FILES, an_example_holds, hold, reference};
use crate::common;

/// Each of `roots` of the skewed H₂CO's three, `keys` after `[casscf]`,
/// over the run directory `case`, against that root of `file`'s
/// state-specific differences: the gradient, the energy, the `[caspt2]`
/// step's total of the root and the diagnostics at the module's bars, with
/// the record's `root`; each run's response report back. At `beta` the
/// CASSCF at those dynamic weights is iterated from the loaded SCF, its
/// files in no run directory.
fn roots_hold(
    file: &str,
    case: &str,
    keys: &str,
    beta: Option<f64>,
    roots: &[usize],
) -> Vec<(Caspt2ResponseReport, Value)> {
    let reference = reference(file, "ss");
    let config = |last: &str| {
        let casscf = "[casscf]\nncas = 3\nnelecas = 4\nnroots = 3\nconv_tol = 1e-12\n\
                      conv_tol_grad = 1e-10\n";
        let mut config = common::loaded(case, &format!("{casscf}{keys}[caspt2]\n{last}"));
        if beta.is_some() {
            let options = config.options_mut::<CasscfStep>();
            (options.dynamic_weights_beta, options.load) = (beta, false);
        }
        config
    };
    let alone = run(config(""), Backing::Real).expect("the energy's run");
    let alone = alone.plan.output(Caspt2Step);
    let mut found = Vec::new();
    for &root in roots {
        let started = std::time::Instant::now();
        let mut config = config(&format!("[gradient]\nroot = {root}\n"));
        let output = common::fresh_output(&format!("{}_{root}", file.replace('/', "_")));
        config.output = Some(output.clone());
        let tolerance = config.options::<CasscfStep>().response_tolerance;
        let ran = run(config, Backing::Real).expect("the gradient's run");
        let report = ran.plan.output(Caspt2ResponseStep).report().clone();
        println!("root {root}: {report:?}");
        assert!(report.residual <= tolerance && report.products > 0);
        assert!(report.solves.iter().all(|r| *r <= 1e-10), "{report:?}");
        assert!(report.asymmetry.iter().all(|b| *b < 1e-8), "{report:?}");

        let gradient = ran
            .plan
            .output(Gradient::<Casscf>(std::marker::PhantomData));
        hold(gradient.total(), &reference, root);
        let energy = gradient.casscf().expect("the CASSCF's record").energy(0);
        let golden = (reference["energies"][root].as_f64()).expect("the root's energy");
        let want = alone.results()[root].total;
        let (miss, apart) = ((energy - golden).abs(), (energy - want).abs());
        println!("E {energy:.12}: |d| {miss:.1e} of the reference's, {apart:.1e} of [caspt2]'s");
        assert!(miss <= 1e-8, "|d| = {miss:e}");
        assert!(apart <= 1e-10, "|d| = {apart:e}");
        let text = std::fs::read_to_string(output.join("gradient.json")).expect("the record");
        let record: Value = serde_json::from_str(&text).expect("the record parses");
        assert_eq!(record["root"], root);
        for (key, said) in [("max_zeta", report.max_zeta), ("root_gap", report.root_gap)] {
            assert_eq!(record[key].as_f64(), said, "{key}");
        }
        println!("root {root}: {:.2} s", started.elapsed().as_secs_f64());
        found.push((report, record));
    }
    found
}

/// Every root at equal weights: ζ alone answers for the roots' rotation.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_root_of_an_equal_average_is_the_reference_and_its_energy_is_caspt2s() {
    let file = "caspt2_gradient/h2co_skew_ccpvdz_sa3";
    for (report, record) in roots_hold(file, "h2co_skew_ccpvdz_sa3", "", None, &[0, 1, 2]) {
        assert!(report.max_zeta > Some(0.0) && report.root_gap > Some(0.0));
        assert!(record.get("mix").is_none(), "no mix at fixed weights");
    }
}

/// Roots 0 and 2 at weights (0.5, 0.3, 0.2), whose pairs Θ rotates. Root 1
/// keeps a metric mode at 1e-8 of its largest, which carries rounding to
/// the gate's bar (`docs/measured/caspt2_gradient.md`).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_root_at_fixed_weights_is_the_reference_and_its_energy_is_caspt2s() {
    let file = "caspt2_gradient/h2co_skew_ccpvdz_sa3_w532";
    let keys = "weights = [0.5, 0.3, 0.2]\n";
    for (report, _) in roots_hold(file, "h2co_skew_ccpvdz_sa3_weighted", keys, None, &[0, 2]) {
        assert_eq!(report.max_zeta, Some(0.0), "no pair of equal weights");
    }
}

/// Roots 0 and 2 at β = 3, root 1 left out as at the fixed weights: the
/// record's mix summing to 1, its u to 0, and each root's Z-vector's
/// residual at or under the tolerance.
///
/// Slow: `a_root_at_fixed_weights_is_the_reference_and_its_energy_is_caspt2s` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the CASSCF at β = 3 is in no run directory.
fn a_root_at_dynamic_weights_is_the_reference_and_its_energy_is_caspt2s() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let file = "caspt2_gradient_dw/h2co_skew_ccpvdz_sa3_dw";
    for (_, record) in roots_hold(file, "h2co_skew_ccpvdz_sa3", "", Some(3.0), &[0, 2]) {
        assert_eq!(record["dynamic_weights_beta"], 3.0);
        let doubles = |key: &str| -> Vec<f64> {
            (record[key].as_array().expect(key).iter())
                .map(|v| v.as_f64().expect(key))
                .collect()
        };
        let (mix, residuals) = (doubles("mix"), doubles("response_residuals"));
        println!("mix {mix:?}, the roots' residuals {residuals:?}");
        assert!((mix.iter().sum::<f64>() - 1.0).abs() <= 1e-12, "{mix:?}");
        let root = record["root"].as_u64().map(|r| r as usize);
        let moved = (mix.iter().enumerate()).any(|(r, v)| (Some(r) != root) && v.abs() > 1e-6);
        assert!(moved, "u is in the mix: {mix:?}");
        assert!(residuals.len() == 3 && residuals.iter().all(|r| *r <= 1e-10));
    }
}

/// `caspt2_response`'s files and `gradient`'s, each through
/// [`common::round_trip`], of a root at dynamic weights, whose records hold its mix, ζ, Θ and the roots' residuals; and a load
/// at another root refused, naming the file and the key.
///
/// Slow: `each_root_of_an_equal_average_is_the_reference_and_its_energy_is_caspt2s` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, its first run writing what the second reads.
fn a_root_of_an_average_round_trips_through_its_files() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let text = "[molecule]\nxyz = \"../../examples/h2co_skew.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                [eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                [casscf]\nncas = 3\nnelecas = 4\nnroots = 3\ndynamic_weights_beta = 3.0\n\
                [caspt2]\n[gradient]\nroot = 2\n";
    let gradient = |run: &Run| {
        let step = Gradient::<Casscf>(std::marker::PhantomData);
        run.plan.output(step).total().to_vec()
    };
    let response = format!("{text}[caspt2_response]\n");
    let (ran, loaded) = common::round_trip::<Caspt2ResponseStep>(
        &response,
        Backing::Real,
        "caspt2_root_response",
        &RESPONSE_FILES,
    );
    let miss = fb_core::testing::max_abs_diff(&gradient(&ran), &gradient(&loaded));
    println!("the gradient past the loaded response: |d| {miss:.1e}");
    assert!(miss <= 1e-10, "|d| = {miss:e}");

    let other = response.replace("root = 2", "root = 0");
    let mut config = Config::parse(&other, &common::geometry("")).expect("the config");
    let input = Path::new(env!("CARGO_TARGET_TMPDIR")).join("caspt2_root_response_ran");
    (config.input, config.output) = (Some(input), None);
    config.options_mut::<CasscfStep>().load = true;
    config.options_mut::<Caspt2ResponseStep>().load = true;
    let Err(error) = run(config, Backing::Real) else {
        panic!("a load of another root's response is refused");
    };
    println!("{error}");
    for name in [
        "[caspt2_response] load",
        "caspt2_response.json",
        "[gradient] root",
    ] {
        assert!(error.message.contains(name), "{name}: {error}");
    }

    let (ran, loaded) = common::round_trip::<Gradient<Casscf>>(
        text,
        Backing::Real,
        "caspt2_root_gradient",
        &["gradient.json", "gradient.npy"],
    );
    assert_eq!(gradient(&ran), gradient(&loaded));
}

/// `examples/caspt2_sa_gradient.toml`, as [`an_example_holds`] says, against that root's differences, its records' ζ and root gap one.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `each_root_of_an_equal_average_is_the_reference_and_its_energy_is_caspt2s`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn caspt2_sa_gradient_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let file = "caspt2_gradient/h2co_skew_ccpvdz_sa3";
    let [response, record] = an_example_holds("caspt2_sa_gradient", file, 1);
    assert_eq!((&record["root"], &response["root"]), (&1.into(), &1.into()));
    assert_eq!(response["mix"], Value::from([0.0, 1.0, 0.0]));
    for key in ["max_zeta", "root_gap"] {
        assert!(record[key].as_f64() > Some(0.0), "{key}");
        assert_eq!(record[key], response[key], "{key}");
    }
}

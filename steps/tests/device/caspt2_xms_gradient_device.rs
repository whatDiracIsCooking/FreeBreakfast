//! `[gradient]` beside `[caspt2] multistate = "xms"` on a card (tier 4),
//! from the config on skewed H₂CO (cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,3), three
//! roots) at the real shift of 0.2, one state or several from one plan, at
//! equal and at fixed weights, and one at dynamic weights
//! (`docs/caspt2_gradient.md`, "XMS", "Dynamic weights", "Steps").
//! The Lagrangian's own numbers are `fb-mrpt`'s
//! (`mrpt/gpu/tests/device/caspt2_xms_lagrangian_device.rs`); these hold
//! what the step hands the derivative pass, a state each, and its files.
//!
//! **The bars** are [`super::caspt2_gradient_device`]'s, against the
//! committed differences of the state's energy at the same weights
//! (`xms_shift`, at dynamic ones `xms`), the `[caspt2]` step's its H_eff's eigenvalue; and **a
//! state of `roots` its own `root` run's within 1e-10 hartree/bohr**: the
//! same solves over the same forward, one shared pass, where a run repeats
//! to less.

use std::path::Path;

use fb_core::testing::{fast_tests, max_abs_diff};
use fb_core_gpu::budget::Backing;
use fb_steps::{Caspt2ResponseStep, Caspt2Step, Casscf, CasscfStep, Config, Gradient, Run, run};
use serde_json::Value;

use super::caspt2_gradient_device::{RESPONSE_FILES, an_example_holds, hold, reference};
use crate::common;

/// The references at equal weights, at (0.5, 0.3, 0.2) and at β = 3.
const THIRDS: &str = "caspt2_gradient/h2co_skew_ccpvdz_sa3";
const W532: &str = "caspt2_gradient/h2co_skew_ccpvdz_sa3_w532";
const DYNAMIC: &str = "caspt2_gradient_dw/h2co_skew_ccpvdz_sa3_dw";

/// The run's states' gradients, one after another.
fn gradients(run: &Run) -> Vec<f64> {
    let step = Gradient::<Casscf>(std::marker::PhantomData);
    run.plan.output(step).total().to_vec()
}

/// The config over the run directory `case`, `keys` after `[casscf]`'s:
/// `[caspt2]`'s energies, or `[gradient]`'s at `states`, its key.
fn config(case: &str, keys: &str, states: Option<&str>) -> Config {
    let casscf = "[casscf]\nncas = 3\nnelecas = 4\nnroots = 3\nconv_tol = 1e-12\n\
                  conv_tol_grad = 1e-10\n";
    let caspt2 = "[caspt2]\nmultistate = \"xms\"\nshift = 0.2\n";
    let gradient = states.map_or(String::new(), |states| format!("[gradient]\n{states}\n"));
    common::loaded(case, &format!("{casscf}{keys}{caspt2}{gradient}"))
}

/// [`config`] of the equal average, its CASSCF at the dynamic weights of
/// `beta`, iterated from the loaded SCF: it is in no run directory.
fn dynamic(beta: f64, states: Option<&str>) -> Config {
    let mut config = config("h2co_skew_ccpvdz_sa3", "", states);
    let casscf = config.options_mut::<CasscfStep>();
    (casscf.dynamic_weights_beta, casscf.load) = (Some(beta), false);
    config
}

/// [`hold_states`] over the run directory `case`, `keys` after
/// `[casscf]`'s, against `file`'s.
fn states_hold(file: &str, case: &str, keys: &str, states: &[usize]) -> Run {
    let energies = config(case, keys, None);
    let alone = run(energies, Backing::Real).expect("the energy's run");
    let gradients = config(case, keys, Some(&format!("roots = {states:?}")));
    hold_states(file, "xms_shift", &alone, gradients, states).0
}

/// `states` of the run of `config` against `file`'s `method`: each state's
/// gradient, its energy, `alone`'s too, and the diagnostics at the module's
/// bars, and the record's fields; the run and the record back.
pub(super) fn hold_states(
    file: &str,
    method: &str,
    alone: &Run,
    mut config: Config,
    states: &[usize],
) -> (Run, Value) {
    let started = std::time::Instant::now();
    let reference = reference(file, method);
    let alone = alone.plan.output(Caspt2Step);
    let want = alone.multistate_energies().expect("the form's energies");
    let form = config.options::<Caspt2Step>().multistate;
    let form = serde_json::to_value(form).expect("the form");

    let output = common::fresh_output(&format!("{}_{method}", file.replace('/', "_")));
    config.output = Some(output.clone());
    let tolerance = config.options::<CasscfStep>().response_tolerance;
    let ran = run(config, Backing::Real).expect("the gradients' run");
    let json = std::fs::read_to_string(output.join("gradient.json")).expect("the record");
    let record: Value = serde_json::from_str(&json).expect("the record parses");
    // One state's record holds no list.
    let several = states.len() > 1;
    let of = |key: &str, k: usize| match several {
        true => record[key][k].clone(),
        false => record[key].clone(),
    };
    if several {
        assert_eq!(record["roots"], Value::from(states.to_vec()));
    }
    assert_eq!(record["multistate"], form);

    let total = gradients(&ran);
    let step = Gradient::<Casscf>(std::marker::PhantomData);
    let gradient = ran.plan.output(step);
    let casscf = gradient.casscf().expect("the CASSCF's record");
    let response = ran.plan.output(Caspt2ResponseStep);
    let eigenvalues = response.eigenvalues();
    assert_eq!(record["eigenvalues"], Value::from(eigenvalues.to_vec()));
    let apart = max_abs_diff(eigenvalues, want);
    println!("{form}: H_eff's eigenvalues: |d| {apart:.1e} of [caspt2]'s");
    assert!(apart <= 1e-10, "|d| = {apart:e}");
    let one = total.len() / states.len();
    for (k, &state) in states.iter().enumerate() {
        let report = response.report(k);
        println!("state {state}: {report:?}");
        assert!(report.residual <= tolerance && report.products > 0);
        assert!(report.solves.iter().all(|r| *r <= 1e-10), "{report:?}");
        assert!(report.asymmetry.iter().all(|b| *b < 1e-8), "{report:?}");
        let energy = casscf.energy(k);
        let golden = (reference["energies"][state].as_f64()).expect("the state's energy");
        let (miss, apart) = ((energy - golden).abs(), (energy - want[state]).abs());
        println!("E {energy:.12}: |d| {miss:.1e} of the reference's, {apart:.1e} of [caspt2]'s");
        assert!(miss <= 1e-8, "|d| = {miss:e}");
        assert!(apart <= 1e-10, "|d| = {apart:e}");
        hold(&total[k * one..(k + 1) * one], &reference, state);
        assert_eq!(of("state", k), state);
        for (key, said) in [
            ("max_zeta", report.max_zeta),
            ("root_gap", report.root_gap),
            ("tau", report.tau),
            ("heff_gap", report.heff_gap),
        ] {
            assert!(said.is_some(), "{key}");
            assert_eq!(of(key, k).as_f64(), said, "{key}");
        }
    }
    println!("{states:?}: {:.2} s", started.elapsed().as_secs_f64());
    drop((gradient, response));
    (ran, record)
}

/// States 1 and 2 at equal weights, from one plan;
/// [`a_state_of_several_is_its_own_run`] holds state 0. No pair takes a
/// multiplier past ζ = 2 V there: max |τ|, of the largest |ȳ| element, is
/// at most the CASSCF's `conv_tol_grad`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_states_of_an_equal_average_are_the_reference_and_their_energies_caspt2s() {
    let ran = states_hold(THIRDS, "h2co_skew_ccpvdz_sa3", "", &[1, 2]);
    let response = ran.plan.output(Caspt2ResponseStep);
    for k in 0..2 {
        let tau = response.report(k).tau;
        assert!(tau <= Some(1e-10), "state {k}: {tau:?}");
    }
}

/// State 0 at equal weights, solved after state 2 on the same tenants, is
/// the reference and its own `root` run's. At (0.5, 0.3, 0.2) the bar is
/// under what one run repeats to: a metric mode at 1e-8 of its largest
/// carries rounding there (`docs/measured/caspt2_gradient.md`, "XMS states
/// from the step").
///
/// Slow: `two_states_of_an_equal_average_are_the_reference_and_their_energies_caspt2s` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_state_of_several_is_its_own_run() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let started = std::time::Instant::now();
    let case = "h2co_skew_ccpvdz_sa3";
    let ran = |states: &str| {
        run(config(case, "", Some(states)), Backing::Real).expect("the gradient's run")
    };
    let (several, own) = (ran("roots = [2, 0]"), ran("root = 0"));
    let (both, alone) = (gradients(&several), gradients(&own));
    let reference = reference(THIRDS, "xms_shift");
    let one = &both[alone.len()..];
    hold(one, &reference, 0);
    let energy = several.plan.output(Caspt2ResponseStep).eigenvalues()[0];
    let golden = reference["energies"][0].as_f64().expect("its energy");
    assert!((energy - golden).abs() <= 1e-8, "{energy} for {golden}");
    let miss = max_abs_diff(one, &alone);
    println!("state 0 of [2, 0] against its own run: |d| {miss:.1e}");
    println!("own run: {:.2} s", started.elapsed().as_secs_f64());
    assert!(miss <= 1e-10, "|d| = {miss:e}");
}

/// [`states_hold`] at weights (0.5, 0.3, 0.2), whose pairs Θ rotates.
fn fixed_weights_hold(states: &[usize]) {
    let case = "h2co_skew_ccpvdz_sa3_weighted";
    states_hold(W532, case, "weights = [0.5, 0.3, 0.2]\n", states);
}

/// States 2 and 0; [`the_thin_state_at_fixed_weights_is_the_reference_and_its_energy_caspt2s`]
/// holds state 1.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_states_at_fixed_weights_are_the_reference_and_their_energies_caspt2s() {
    fixed_weights_hold(&[2, 0]);
}

/// State 1, all but root 1, which keeps a metric mode at 1e-8 of its
/// largest (`docs/measured/caspt2_gradient.md`, "The gate at a thin kept
/// mode, K_± refined"), after state 0 on the same tenants.
///
/// Slow: `two_states_at_fixed_weights_are_the_reference_and_their_energies_caspt2s` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_thin_state_at_fixed_weights_is_the_reference_and_its_energy_caspt2s() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    fixed_weights_hold(&[0, 1]);
}

/// The doubles of `record`'s list `key`.
fn doubles(record: &Value, key: &str) -> Vec<f64> {
    (record[key].as_array().expect(key).iter())
        .map(|v| v.as_f64().expect(key))
        .collect()
}

/// Each state at β = 3, a run each: the record's weights are not equal, its
/// mix sums to 1, and each root's Z-vector's residual is at or under its
/// tolerance.
///
/// Slow: `two_states_at_fixed_weights_are_the_reference_and_their_energies_caspt2s` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the CASSCF at β = 3 is in no run directory.
fn each_state_at_dynamic_weights_is_the_reference_and_its_energy_caspt2s() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let alone = run(dynamic(3.0, None), Backing::Real).expect("the energy's run");
    for state in 0..3 {
        let config = dynamic(3.0, Some(&format!("root = {state}")));
        let (_, record) = hold_states(DYNAMIC, "xms", &alone, config, &[state]);
        assert_eq!(record["dynamic_weights_beta"], 3.0);
        let [weights, mix, residuals] =
            ["weights", "mix", "response_residuals"].map(|key| doubles(&record, key));
        println!("weights {weights:?}, mix {mix:?}, the roots' residuals {residuals:?}");
        assert!(weights[0] - weights[2] > 0.1, "{weights:?}");
        assert!((mix.iter().sum::<f64>() - 1.0).abs() <= 1e-12, "{mix:?}");
        assert!(residuals.len() == 3 && residuals.iter().all(|r| *r <= 1e-10));
    }
}

/// State 0 at a β of 1e-9, whose W′ is some 1e-19 and whose weights are
/// equal to the last bit, is the equal average's within 1e-8 hartree/bohr:
/// two CASSCFs and two Lagrangians, each solved to 1e-10.
///
/// Slow: `two_states_of_an_equal_average_are_the_reference_and_their_energies_caspt2s` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the CASSCF at dynamic weights is in no run directory.
fn at_a_zero_jacobian_a_state_is_the_equal_averages() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let state = Some("root = 0");
    let fixed = config("h2co_skew_ccpvdz_sa3", "", state);
    let [fixed, moved] = [fixed, dynamic(1e-9, state)]
        .map(|config| gradients(&run(config, Backing::Real).expect("the gradient's run")));
    let miss = max_abs_diff(&fixed, &moved);
    println!("at W′ = 0 against the equal weights: |d| {miss:.1e}");
    assert!(miss <= 1e-8, "|d| = {miss:e}");
}

/// The two steps' files of one state at β = 3, each through
/// [`common::round_trip`]: the roots' residuals, the weights and the mix
/// beside the state's.
///
/// Slow: `two_states_at_fixed_weights_are_the_reference_and_their_energies_caspt2s` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, its first run writing what the second reads.
fn a_state_at_dynamic_weights_round_trips_through_its_files() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let text = "[molecule]\nxyz = \"../../examples/h2co_skew.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                [eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                [casscf]\nncas = 3\nnelecas = 4\nnroots = 3\ndynamic_weights_beta = 3.0\n\
                [caspt2]\nmultistate = \"xms\"\nshift = 0.2\n[gradient]\nroot = 2\n";
    let (ran, loaded) = common::round_trip::<Caspt2ResponseStep>(
        &format!("{text}[caspt2_response]\n"),
        Backing::Real,
        "caspt2_xms_dw_response",
        &RESPONSE_FILES,
    );
    for step in [&ran, &loaded] {
        assert_eq!(step.plan.output(Caspt2ResponseStep).residuals().len(), 3);
    }
    let miss = max_abs_diff(&gradients(&ran), &gradients(&loaded));
    println!("the gradient past the loaded response: |d| {miss:.1e}");
    assert!(miss <= 1e-10, "|d| = {miss:e}");
    let (ran, loaded) = common::round_trip::<Gradient<Casscf>>(
        text,
        Backing::Real,
        "caspt2_xms_dw_gradient",
        &["gradient.json", "gradient.npy"],
    );
    assert_eq!(gradients(&ran), gradients(&loaded));
}

/// `caspt2_response`'s files and `gradient`'s of two states, each through
/// [`common::round_trip`]; and a load at the other order, at one of the
/// states or at `multistate = "none"` refused, naming the file and the key.
///
/// Slow: `two_states_at_fixed_weights_are_the_reference_and_their_energies_caspt2s` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, its first run writing what the second reads.
fn two_states_round_trip_through_their_files() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let text = "[molecule]\nxyz = \"../../examples/h2co_skew.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                [eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                [casscf]\nncas = 3\nnelecas = 4\nnroots = 3\nweights = [0.5, 0.3, 0.2]\n\
                [caspt2]\nmultistate = \"xms\"\nshift = 0.2\n[gradient]\nroots = [2, 0]\n";
    let response = format!("{text}[caspt2_response]\n");
    let (ran, loaded) = common::round_trip::<Caspt2ResponseStep>(
        &response,
        Backing::Real,
        "caspt2_xms_response",
        &RESPONSE_FILES,
    );
    let miss = max_abs_diff(&gradients(&ran), &gradients(&loaded));
    println!("the gradients past the loaded response: |d| {miss:.1e}");
    assert!(miss <= 1e-10, "|d| = {miss:e}");
    let (ran, loaded) = common::round_trip::<Gradient<Casscf>>(
        text,
        Backing::Real,
        "caspt2_xms_gradient",
        &["gradient.json", "gradient.npy"],
    );
    assert_eq!(gradients(&ran), gradients(&loaded));

    let none = |text: &str| text.replace("multistate = \"xms\"", "multistate = \"none\"");
    let one = |text: &str, root: usize| text.replace("roots = [2, 0]", &format!("root = {root}"));
    let single = one(&response, 2);
    let refused = |text: &str, from: &str, load: fn(&mut Config), names: [&str; 3]| {
        let mut config = Config::parse(text, &common::geometry("")).expect("the config");
        let input = Path::new(env!("CARGO_TARGET_TMPDIR")).join(from);
        (config.input, config.output) = (Some(input), None);
        load(&mut config);
        let Err(error) = run(config, Backing::Real) else {
            panic!("a load at another state is refused: {text}");
        };
        println!("{error}");
        for name in names {
            assert!(error.message.contains(name), "{name}: {error}");
        }
    };
    // One state's own files, for the load at the other form.
    let mut config = Config::parse(&single, &common::geometry("")).expect("the config");
    config.output = Some(common::fresh_output("caspt2_xms_response_one"));
    config.options_mut::<Caspt2ResponseStep>().write = Some(true);
    config.options_mut::<CasscfStep>().write = Some(true);
    config.options_mut::<fb_steps::ScfStep>().write = Some(true);
    run(config, Backing::Real).expect("one state's run");
    let (several, alone) = ("caspt2_xms_response_ran", "caspt2_xms_response_one");
    let record = "caspt2_response.json";
    for (text, from, file, key) in [
        (
            response.replace("[2, 0]", "[0, 2]"),
            several,
            record,
            "roots",
        ),
        // Another count of states is another shape.
        (single.clone(), several, "caspt2_z_orbital.npy", "[279, 2]"),
        (none(&single), alone, record, "[caspt2] multistate"),
        (one(&response, 0), alone, record, "[gradient] root"),
    ] {
        let load = |config: &mut Config| {
            config.options_mut::<CasscfStep>().load = true;
            config.options_mut::<Caspt2ResponseStep>().load = true;
        };
        refused(&text, from, load, ["[caspt2_response] load", file, key]);
    }
    let load = |config: &mut Config| {
        config.options_mut::<Gradient<fb_steps::Scf>>().load = true;
    };
    let names = ["[gradient] load", "gradient.json", "[gradient] roots"];
    refused(
        &text.replace("[2, 0]", "[0, 1]"),
        "caspt2_xms_gradient_ran",
        load,
        names,
    );
}

/// `examples/xms_caspt2_gradient.toml`: its two records, `gradient.npy`
/// (states × atoms × 3) and the arrays the response's names, each state's
/// gradient and energy the committed differences' at the module's bars.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `two_states_of_an_equal_average_are_the_reference_and_their_energies_caspt2s`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn xms_caspt2_gradient_example() {
    if fast_tests() {
        return;
    }
    let name = "xms_caspt2_gradient";
    let dir = common::examples::ran(&format!("example_{name}"), &format!("{name}.toml"));
    let json = |file: &str| -> Value {
        let text = std::fs::read_to_string(dir.join(file)).unwrap();
        println!("{file}: {text}");
        serde_json::from_str(&text).unwrap()
    };
    let (response, record) = (json("caspt2_response.json"), json("gradient.json"));
    assert_eq!(record["roots"], response["states"]);
    for file in response["arrays"].as_array().unwrap() {
        assert!(dir.join(file.as_str().unwrap()).is_file(), "{file}");
    }
    for key in [
        "multistate",
        "eigenvalues",
        "state",
        "tau",
        "heff_gap",
        "e2",
    ] {
        assert!(!record[key].is_null(), "{key}");
        assert_eq!(record[key], response[key], "{key}");
    }
    let reference = reference(THIRDS, "xms_shift");
    let g = fb_io::npy::read_npy(&dir.join("gradient.npy")).unwrap();
    let states = record["roots"].as_array().unwrap();
    let atoms = (reference["gradient"][0].as_array()).map_or(0, Vec::len);
    assert_eq!(g.shape, [states.len(), atoms, 3], "states, atoms and axes");
    for k in 0..states.len() {
        // Column-major in memory: state k, atom A, axis x at k + n (A + m x).
        let rows: Vec<f64> = (0..3 * atoms)
            .map(|at| g.data[k + states.len() * (at / 3 + atoms * (at % 3))])
            .collect();
        let state = states[k].as_u64().unwrap() as usize;
        hold(&rows, &reference, state);
        let energy = record["energy"][k].as_f64().unwrap();
        let miss = (energy - reference["energies"][state].as_f64().unwrap()).abs();
        assert!(miss <= 1e-8, "state {state}: |dE| = {miss:e}");
    }
}

/// `examples/xms_caspt2_dw_gradient.toml`, as [`an_example_holds`] says,
/// against state 1's differences: both records' `state`, mix and roots'
/// residuals one.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `two_states_at_fixed_weights_are_the_reference_and_their_energies_caspt2s`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn xms_caspt2_dw_gradient_example() {
    if fast_tests() {
        return;
    }
    let [response, record] = an_example_holds("xms_caspt2_dw_gradient", DYNAMIC, "xms", 1);
    for key in ["multistate", "state", "eigenvalues", "tau", "heff_gap"] {
        assert!(!record[key].is_null(), "{key}");
    }
    assert_eq!(record["state"], 1);
    assert_eq!(record["dynamic_weights_beta"], 3.0);
    for key in ["state", "mix", "response_residuals"] {
        assert_eq!(record[key], response[key], "{key}");
    }
}

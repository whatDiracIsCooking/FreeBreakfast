//! `[gradient]` beside `[caspt2] multistate = "xdw"` and `"rms"` on a card
//! (tier 4), from the config on skewed H₂CO (cc-pVDZ / cc-pVDZ-JKFIT,
//! CAS(4,3), three roots) at the real shift of 0.2 and XDW's ζ = 50, at
//! equal weights and at β = 3 (`docs/caspt2_gradient.md`, "XDW and RMS",
//! "Dynamic weights", "Steps"). The Lagrangian's own numbers are
//! `fb-mrpt`'s (`mrpt/gpu/tests/device/caspt2_xdw_lagrangian_device.rs`);
//! these hold what the step hands the derivative pass, and its files.
//!
//! **The bars** are [`super::caspt2_gradient_device`]'s, against the
//! committed differences of the state's energy at the same weights, the
//! `[caspt2]` step's its H_eff's eigenvalue; and **ω the `[caspt2]` step's
//! within 1e-10**: it moves by at most 2 ζ ∣ΔH∣ δH, some ten times what the
//! reference block's diagonal moves between two CASSCFs at the energy's
//! 1e-12.

use std::path::Path;

use fb_core::testing::{fast_tests, max_abs_diff};
use fb_core_gpu::budget::Backing;
use fb_steps::{Caspt2ResponseStep, Casscf, CasscfStep, Config, Gradient, Run, run};
use serde_json::Value;

use super::caspt2_gradient_device::{RESPONSE_FILES, an_example_holds};
use super::caspt2_xms_gradient_device::hold_states;
use crate::common;

/// The references at equal weights and at β = 3.
const THIRDS: &str = "caspt2_gradient_dw/h2co_skew_ccpvdz_sa3";
const DYNAMIC: &str = "caspt2_gradient_dw/h2co_skew_ccpvdz_sa3_dw";

/// The config at `form`, its CASSCF the equal average's loaded, or at the
/// dynamic weights of `beta` iterated from the loaded SCF, which no run
/// directory holds: `[caspt2]`'s energies, or `[gradient]`'s at `states`,
/// its key.
fn config(form: &str, beta: Option<f64>, states: Option<&str>) -> Config {
    let gradient = states.map_or(String::new(), |states| format!("[gradient]\n{states}\n"));
    let tables = format!(
        "[casscf]\nncas = 3\nnelecas = 4\nnroots = 3\nconv_tol = 1e-12\n\
         conv_tol_grad = 1e-10\n[caspt2]\nmultistate = \"{form}\"\nshift = 0.2\n{gradient}"
    );
    let mut config = common::loaded("h2co_skew_ccpvdz_sa3", &tables);
    if beta.is_some() {
        let casscf = config.options_mut::<CasscfStep>();
        (casscf.dynamic_weights_beta, casscf.load) = (beta, false);
    }
    config
}

/// ω of `record`, by rows.
fn omega(record: &Value) -> Vec<f64> {
    (record["omega"].as_array().expect("ω's rows").iter())
        .flat_map(|row| row.as_array().expect("a row"))
        .map(|w| w.as_f64().expect("a weight"))
        .collect()
}

/// The energies' run a form's gradients are held to.
struct Energies {
    ran: Run,
    /// Its ω, out of `caspt2.json`.
    omega: Vec<f64>,
}

/// The energies of `form` at `beta`.
fn energies(form: &str, beta: Option<f64>) -> Energies {
    let mut config = config(form, beta, None);
    let output = common::fresh_output(&format!("caspt2_{form}_{}_energies", beta.is_some()));
    config.output = Some(output.clone());
    let ran = run(config, Backing::Real).expect("the energies' run");
    let json = std::fs::read_to_string(output.join("caspt2.json")).expect("caspt2.json");
    let record: Value = serde_json::from_str(&json).expect("the record parses");
    Energies {
        ran,
        omega: omega(&record["multistate"]),
    }
}

/// `states`, `key`'s, of `form` at `beta` at the module's bars, over the
/// energies' run `alone`; the record back.
fn holds(form: &str, beta: Option<f64>, alone: &Energies, key: &str, states: &[usize]) -> Value {
    let file = beta.map_or(THIRDS, |_| DYNAMIC);
    let (_, record) = hold_states(
        file,
        form,
        &alone.ran,
        config(form, beta, Some(key)),
        states,
    );
    let got = omega(&record);
    let miss = max_abs_diff(&got, &alone.omega);
    println!("{form}: ω {got:?}, |d| {miss:.1e} of [caspt2]'s");
    assert!(got.len() == 9 && miss <= 1e-10, "ω: |d| = {miss:e}");
    let zeta = (form == "xdw").then_some(50.0);
    assert_eq!(record["zeta"].as_f64(), zeta);
    record
}

/// XDW's state 0 at equal weights.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn an_xdw_state_is_the_reference_and_its_energy_caspt2s() {
    holds("xdw", None, &energies("xdw", None), "root = 0", &[0]);
}

/// Every state of each form at equal weights, from one plan a form.
///
/// Slow: `an_xdw_state_is_the_reference_and_its_energy_caspt2s` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_xdw_and_rms_state_is_the_reference_and_its_energy_caspt2s() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for form in ["xdw", "rms"] {
        let alone = energies(form, None);
        holds(form, None, &alone, "roots = [0, 1, 2]", &[0, 1, 2]);
    }
}

/// Every state of each form at β = 3, a run each.
///
/// Slow: `an_xdw_state_is_the_reference_and_its_energy_caspt2s` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the CASSCF at β = 3 is in no run directory.
fn every_xdw_and_rms_state_at_dynamic_weights_is_the_reference_and_its_energy_caspt2s() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let beta = Some(3.0);
    for form in ["xdw", "rms"] {
        let alone = energies(form, beta);
        for state in 0..3 {
            let record = holds(form, beta, &alone, &format!("root = {state}"), &[state]);
            assert_eq!(record["dynamic_weights_beta"], 3.0);
            let residuals = record["response_residuals"].as_array().expect("the roots'");
            let under = |r: &Value| r.as_f64().is_some_and(|r| r <= 1e-10);
            assert!(residuals.len() == 3 && residuals.iter().all(under));
        }
    }
}

/// `caspt2_response`'s files and `gradient`'s of two XDW states, each
/// through [`common::round_trip`]: z^c a rotated state each, ζ and ω once.
/// A load at another ζ or form is refused, naming the file and the key.
///
/// Slow: `an_xdw_state_is_the_reference_and_its_energy_caspt2s` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, its first run writing what the second reads.
fn two_xdw_states_round_trip_through_their_files() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let text = "[molecule]\nxyz = \"../../examples/h2co_skew.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                [eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                [casscf]\nncas = 3\nnelecas = 4\nnroots = 3\n\
                [caspt2]\nmultistate = \"xdw\"\nshift = 0.2\n[gradient]\nroots = [2, 0]\n";
    let gradients = |run: &Run| {
        let step = Gradient::<Casscf>(std::marker::PhantomData);
        run.plan.output(step).total().to_vec()
    };
    let response = format!("{text}[caspt2_response]\n");
    let (ran, loaded) = common::round_trip::<Caspt2ResponseStep>(
        &response,
        Backing::Real,
        "caspt2_xdw_response",
        &RESPONSE_FILES,
    );
    let [wrote, read] = [&ran, &loaded].map(|r| r.plan.output(Caspt2ResponseStep).omega().to_vec());
    assert!(wrote.len() == 9 && wrote == read, "{wrote:?} and {read:?}");
    let miss = max_abs_diff(&gradients(&ran), &gradients(&loaded));
    println!("the gradients past the loaded response: |d| {miss:.1e}");
    assert!(miss <= 1e-10, "|d| = {miss:e}");
    let (ran, loaded) = common::round_trip::<Gradient<Casscf>>(
        text,
        Backing::Real,
        "caspt2_xdw_gradient",
        &["gradient.json", "gradient.npy"],
    );
    assert_eq!(gradients(&ran), gradients(&loaded));

    for keys in ["\"xdw\"\nzeta = 5.0", "\"rms\""] {
        let text = response.replace("\"xdw\"", keys);
        let mut config = Config::parse(&text, &common::geometry("")).expect("the config");
        let input = Path::new(env!("CARGO_TARGET_TMPDIR")).join("caspt2_xdw_response_ran");
        (config.input, config.output) = (Some(input), None);
        config.options_mut::<CasscfStep>().load = true;
        config.options_mut::<Caspt2ResponseStep>().load = true;
        let Err(error) = run(config, Backing::Real) else {
            panic!("a load at {keys} is refused");
        };
        println!("{error}");
        for name in [
            "[caspt2_response] load",
            "caspt2_response.json",
            "[caspt2] multistate, zeta",
        ] {
            assert!(error.message.contains(name), "{name}: {error}");
        }
    }
}

/// `examples/xdw_caspt2_gradient.toml`, as [`an_example_holds`] says,
/// against state 1's differences: ζ and ω both records'.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `an_xdw_state_is_the_reference_and_its_energy_caspt2s` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn xdw_caspt2_gradient_example() {
    if fast_tests() {
        return;
    }
    let [response, record] = an_example_holds("xdw_caspt2_gradient", THIRDS, "xdw", 1);
    for key in [
        "multistate",
        "zeta",
        "omega",
        "state",
        "eigenvalues",
        "tau",
        "heff_gap",
    ] {
        assert!(!record[key].is_null(), "{key}");
        assert_eq!(record[key], response[key], "{key}");
    }
    assert_eq!(
        (&record["state"], &record["zeta"]),
        (&1.into(), &50.0.into())
    );
}

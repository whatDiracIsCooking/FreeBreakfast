//! `[gradient]` beside `[caspt2]` on a card (tier 4), from the config on
//! `h2o_skew_ccpvdz` (skewed water, cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,4) over
//! `[2, 3, 5, 6]`), the SCF and the CASSCF loaded from the run directory of
//! that name; the files' round trips (`docs/step_files.md`, "The round-trip
//! tests"); and `examples/caspt2_gradient.toml` through the binary.
//!
//! **The bars, by analysis, one run** (`docs/caspt2_gradient.md`, "The
//! bars"; `docs/caspt2.md`, "The bars"):
//! - **Each component within the larger of 1e-6 hartree/bohr and twice its
//!   own error estimate** of the committed five-point differences of the
//!   `[caspt2]` step's energy.
//! - **The sum over the atoms within 1e-8**, the Z-vector's 1e-10 through
//!   ‖∂g‖.
//! - **The energy the reference's at its central geometry within 1e-8
//!   hartree**, the energy goldens' bar, and **the `[caspt2]` step's over
//!   the same CASSCF within 1e-10**: one functional at one set of orbitals,
//!   quadratic in either solve's residual, at most 1e-8 squared over the
//!   least denominator.
//! - **The solves' residuals at or under their tolerances** and **the
//!   gate's six blocks under 1e-8**.

use std::path::Path;

use fb_core_gpu::budget::Backing;
use fb_steps::{Caspt2ResponseStep, Caspt2Step, Casscf, CasscfStep, Config, Gradient, run};
use serde_json::Value;

use crate::common;

/// The committed differences' record of `method`.
fn reference(method: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mrpt/gpu/tests/data/caspt2_gradient/h2o_skew_ccpvdz.json");
    let text = std::fs::read_to_string(path).expect("the committed reference");
    let mut json: Value = serde_json::from_str(&text).expect("the reference parses");
    json["methods"][method].take()
}

/// `gradient`, `n_atom × 3` at `3 A + k`, held to `reference`'s root 0 and
/// to a zero sum over the atoms (the module's bars).
fn hold(gradient: &[f64], reference: &Value) {
    let mut worst = (0.0_f64, 0.0);
    for (at, got) in gradient.iter().enumerate() {
        let of = |key: &str| {
            (reference[key][0][at / 3][at % 3].as_f64()).expect("a component of root 0")
        };
        let (miss, bar) = ((got - of("gradient")).abs(), 2.0 * of("error_estimate"));
        let bar = bar.max(1e-6);
        assert!(miss <= bar, "component {at}: |d| = {miss:e} past {bar:e}");
        worst = (worst.0.max(miss), bar.max(worst.1));
    }
    println!(
        "gradient: max |d| {:.1e} (widest bar {:.1e})",
        worst.0, worst.1
    );
    for axis in 0..3 {
        let sum: f64 = gradient.iter().skip(axis).step_by(3).sum();
        println!("axis {axis}: the atoms sum to {sum:.1e}");
        assert!(sum.abs() <= 1e-8, "axis {axis}: {sum:e}");
    }
}

/// `keys` after `[caspt2]` against the reference's `method`: the gradient,
/// its energy and the response's diagnostics at the module's bars, and the
/// two records' `frozen_core`, `shift` and `imaginary_shift`, `settings`.
fn holds(method: &str, keys: &str, settings: [f64; 3]) {
    let config = |last: &str| {
        let tables = format!(
            "[casscf]\nncas = 4\nnelecas = 4\nactive = [2, 3, 5, 6]\n\
             conv_tol = 1e-12\nconv_tol_grad = 1e-10\n[caspt2]\n{keys}{last}"
        );
        common::loaded("h2o_skew_ccpvdz", &tables)
    };
    let (mut config, energy_alone) = (
        config("[gradient]\n[caspt2_response]\nwrite = true\n"),
        config(""),
    );
    let output = common::fresh_output(&format!("caspt2_gradient_{method}"));
    config.output = Some(output.clone());
    let tolerance = config.options::<CasscfStep>().response_tolerance;
    let ran = run(config, Backing::Real).expect("the gradient's run");
    assert!(ran.loaded("scf") && ran.loaded("casscf"));
    let reference = reference(method);

    let response = ran.plan.output(Caspt2ResponseStep);
    let report = response.report();
    println!("{method}: {report:?}");
    assert!(report.residual <= tolerance && report.products > 0);
    assert!(report.solves.iter().all(|r| *r <= 1e-10), "{report:?}");
    assert!(report.asymmetry.iter().all(|b| *b < 1e-8), "{report:?}");
    for file in ["caspt2_response.json", "gradient.json"] {
        let text = std::fs::read_to_string(output.join(file)).expect(file);
        let json: Value = serde_json::from_str(&text).expect(file);
        let said =
            ["frozen_core", "shift", "imaginary_shift"].map(|key| json[key].as_f64().expect(key));
        assert!(said == settings, "{file}: {said:?}, not {settings:?}");
    }

    let gradient = ran
        .plan
        .output(Gradient::<Casscf>(std::marker::PhantomData));
    hold(gradient.total(), &reference);
    let energy = gradient.casscf().expect("the CASSCF's record").energy(0);
    let golden = reference["energies"][0].as_f64().expect("root 0's energy");
    let miss = (energy - golden).abs();
    println!("E {energy:.12} against the reference's {golden:.12}, |d| {miss:.1e}");
    assert!(miss <= 1e-8, "|d| = {miss:e}");

    let alone = run(energy_alone, Backing::Real).expect("the energy's run");
    let want = alone.plan.output(Caspt2Step).results()[0].total;
    let miss = (energy - want).abs();
    println!("E against [caspt2]'s {want:.12}, |d| {miss:.1e}");
    assert!(miss <= 1e-10, "|d| = {miss:e}");
}

/// Each key the step takes, one run a key at its own reference
/// ([`holds`]): every electron and no shift, O's 1s frozen by
/// `frozen_core = true`, `shift = 0.2` and `imaginary_shift = 0.2`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_gradient_is_the_reference_and_its_energy_is_caspt2s() {
    for (method, keys, settings) in [
        ("ss", "", [0.0, 0.0, 0.0]),
        ("frozen_core", "frozen_core = true\n", [1.0, 0.0, 0.0]),
        ("shift", "shift = 0.2\n", [0.0, 0.2, 0.0]),
        (
            "imaginary_shift",
            "imaginary_shift = 0.2\n",
            [0.0, 0.0, 0.2],
        ),
    ] {
        let started = std::time::Instant::now();
        holds(method, keys, settings);
        println!("{method}: {:.2} s", started.elapsed().as_secs_f64());
    }
}

/// `caspt2_response`'s files, written, then loaded beside the CASSCF they
/// were solved at, the one load of them setup takes: the record and the
/// arrays bitwise, and the gradient the writing run's within 1e-10
/// hartree/bohr, one pass over the same bytes; and `gradient`'s through
/// [`common::round_trip`], bitwise. The core is frozen and the shift real.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, its first run writing what the second reads.
/// Slow: `waters_gradient_is_the_reference_and_its_energy_is_caspt2s` is its fast representative.
fn the_response_and_the_gradient_round_trip_through_their_files() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let step = || Gradient::<Casscf>(std::marker::PhantomData);
    let chain = |casscf: &str, last: &str| {
        format!(
            "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
             [eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
             [casscf]\nncas = 4\nnelecas = 4\nactive = [2, 3, 5, 6]\n{casscf}\
             [caspt2]\nshift = 0.2\nfrozen_core = true\n[gradient]\n{last}"
        )
    };
    let config = |text: &str| Config::parse(text, &common::geometry("")).unwrap();
    let (ran_at, loaded_at) = (
        common::fresh_output("caspt2_response_ran"),
        common::fresh_output("caspt2_response_loaded"),
    );
    let mut first = config(&chain("", "[caspt2_response]\nwrite = true\n"));
    first.output = Some(ran_at.clone());
    let ran = run(first, Backing::Real).expect("the run writing the files");
    let mut second = config(&chain(
        "load = true\n",
        "[caspt2_response]\nload = true\nwrite = true\n",
    ));
    (second.input, second.output) = (Some(ran_at.clone()), Some(loaded_at.clone()));
    let loaded = run(second, Backing::Real).expect("the run loading them");
    assert!(loaded.loaded("casscf") && loaded.loaded("caspt2_response"));
    assert!(!loaded.loaded("df_gradient"));
    for file in [
        "caspt2_response.json",
        "caspt2_z_orbital.npy",
        "caspt2_z_ci.npy",
        "caspt2_inactive.npy",
        "caspt2_adjoint_h.npy",
        "caspt2_adjoint_lambda.npy",
        "caspt2_adjoint_x.npy",
    ] {
        let bytes = |dir: &Path| std::fs::read(dir.join(file)).expect(file);
        assert!(bytes(&ran_at) == bytes(&loaded_at), "{file}'s bytes");
    }
    let (a, b) = (ran.plan.output(step()), loaded.plan.output(step()));
    let miss = fb_core::testing::max_abs_diff(a.total(), b.total());
    println!("the gradient past the loaded response: |d| {miss:.1e}");
    assert!(miss <= 1e-10, "|d| = {miss:e}");

    let (ran, loaded) = common::round_trip::<Gradient<Casscf>>(
        &chain("", ""),
        Backing::Real,
        "caspt2_gradient",
        &["gradient.json", "gradient.npy"],
    );
    let (a, b) = (ran.plan.output(step()), loaded.plan.output(step()));
    assert_eq!(a.total(), b.total());
}

/// The CASPT2 gradient's example: `caspt2_response.json`, the solves'
/// residuals under their 1e-10, the gate's six blocks under 1e-8 and each
/// array it names on disk; `gradient.json`, its energy E_CASSCF + E2 and
/// the reference's at the central geometry (1e-8 hartree) and the
/// response's record; and `gradient.npy` the committed differences'
/// (the module's bars).
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `waters_gradient_is_the_reference_and_its_energy_is_caspt2s` is its fast
/// representative, and `rhf_example` the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn caspt2_gradient_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = common::examples::ran("example_caspt2_gradient", "caspt2_gradient.toml");
    let json = |file: &str| -> Value {
        let text = std::fs::read_to_string(dir.join(file)).unwrap();
        println!("{file}: {text}");
        serde_json::from_str(&text).unwrap()
    };
    let (response, record) = (json("caspt2_response.json"), json("gradient.json"));
    let number = |v: &Value| v.as_f64().unwrap();
    for key in ["residual", "amplitude_residual", "multiplier_residual"] {
        assert!(number(&response[key]) <= 1e-10, "{key}");
    }
    for block in response["asymmetry"].as_array().unwrap() {
        assert!(number(block) < 1e-8, "{block}");
    }
    for file in response["arrays"].as_array().unwrap() {
        assert!(dir.join(file.as_str().unwrap()).is_file(), "{file}");
    }
    for key in [
        "e_casscf",
        "e2",
        "shift",
        "max_zc",
        "min_inactive_gap",
        "asymmetry",
    ] {
        assert_eq!(record[key], response[key], "{key}");
    }
    let energy = number(&record["energy"]);
    let sum = number(&record["e_casscf"]) + number(&record["e2"]);
    assert!((energy - sum).abs() <= 1e-12, "{energy} against {sum}");
    let reference = reference("ss");
    let miss = (energy - number(&reference["energies"][0])).abs();
    assert!(miss <= 1e-8, "|dE| = {miss:e}");
    let g = fb_io::npy::read_npy(&dir.join("gradient.npy")).unwrap();
    assert_eq!(g.shape, [3, 3], "water's atoms by axes");
    let rows: Vec<f64> = (0..9).map(|at| g.data[at / 3 + 3 * (at % 3)]).collect();
    hold(&rows, &reference);
}

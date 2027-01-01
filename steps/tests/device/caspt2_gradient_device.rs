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
use fb_steps::{Caspt2ResponseStep, Caspt2Step, Casscf, CasscfStep, Gradient, Run, run};
use serde_json::Value;

use crate::common;

/// The skewed water's one-root references.
const WATER: &str = "caspt2_gradient/h2o_skew_ccpvdz";

/// `caspt2_response`'s files.
pub(super) const RESPONSE_FILES: [&str; 7] = [
    "caspt2_response.json",
    "caspt2_z_orbital.npy",
    "caspt2_z_ci.npy",
    "caspt2_inactive.npy",
    "caspt2_adjoint_h.npy",
    "caspt2_adjoint_lambda.npy",
    "caspt2_adjoint_x.npy",
];

/// `case`, a file of committed differences under `mrpt/gpu/tests/data/`.
pub(super) fn document(case: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mrpt/gpu/tests/data")
        .join(format!("{case}.json"));
    let text = std::fs::read_to_string(path).expect("the committed reference");
    serde_json::from_str(&text).expect("the reference parses")
}

/// [`document`]'s record of `method`.
pub(super) fn reference(case: &str, method: &str) -> Value {
    document(case)["methods"][method].take()
}

/// `gradient`, `n_atom × 3` at `3 A + k`, held to `reference`'s root `root`
/// and to a zero sum over the atoms (the module's bars).
pub(super) fn hold(gradient: &[f64], reference: &Value, root: usize) {
    let mut worst = (0.0_f64, 0.0);
    for (at, got) in gradient.iter().enumerate() {
        let of = |key: &str| {
            (reference[key][root][at / 3][at % 3].as_f64()).expect("a component of the root")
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
    let reference = reference(WATER, method);

    let response = ran.plan.output(Caspt2ResponseStep);
    let report = response.report(0);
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
    hold(gradient.total(), &reference, 0);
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

/// `caspt2_response`'s files and `gradient`'s, each through
/// [`common::round_trip`], the CASSCF loaded beside the response's: the
/// gradient past the loaded response the writing run's within 1e-10
/// hartree/bohr, one pass over the same bytes, and a loaded one bitwise.
/// The core is frozen and the shift real.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, its first run writing what the second reads.
/// Slow: `waters_gradient_is_the_reference_and_its_energy_is_caspt2s` is its fast representative.
fn the_response_and_the_gradient_round_trip_through_their_files() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                [eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                [casscf]\nncas = 4\nnelecas = 4\nactive = [2, 3, 5, 6]\n\
                [caspt2]\nshift = 0.2\nfrozen_core = true\n[gradient]\n";
    let gradient = |run: &Run| {
        let step = Gradient::<Casscf>(std::marker::PhantomData);
        run.plan.output(step).total().to_vec()
    };
    let (ran, loaded) = common::round_trip::<Caspt2ResponseStep>(
        &format!("{text}[caspt2_response]\n"),
        Backing::Real,
        "caspt2_response",
        &RESPONSE_FILES,
    );
    let miss = fb_core::testing::max_abs_diff(&gradient(&ran), &gradient(&loaded));
    println!("the gradient past the loaded response: |d| {miss:.1e}");
    assert!(miss <= 1e-10, "|d| = {miss:e}");

    let (ran, loaded) = common::round_trip::<Gradient<Casscf>>(
        text,
        Backing::Real,
        "caspt2_gradient",
        &["gradient.json", "gradient.npy"],
    );
    assert_eq!(gradient(&ran), gradient(&loaded));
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
    an_example_holds("caspt2_gradient", WATER, "ss", 0);
}

/// `examples/<name>.toml` held to root or state `root` of `case`'s `method` as
/// [`caspt2_gradient_example`] says; its two records.
pub(super) fn an_example_holds(name: &str, case: &str, method: &str, root: usize) -> [Value; 2] {
    let dir = common::examples::ran(&format!("example_{name}"), &format!("{name}.toml"));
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
    let reference = reference(case, method);
    let miss = (energy - number(&reference["energies"][root])).abs();
    assert!(miss <= 1e-8, "|dE| = {miss:e}");
    let g = fb_io::npy::read_npy(&dir.join("gradient.npy")).unwrap();
    let atoms = (reference["gradient"][root].as_array()).map_or(0, Vec::len);
    assert_eq!(g.shape, [atoms, 3], "the atoms by axes");
    let rows: Vec<f64> = (0..3 * atoms)
        .map(|at| g.data[at / 3 + atoms * (at % 3)])
        .collect();
    hold(&rows, &reference, root);
    [response, record]
}

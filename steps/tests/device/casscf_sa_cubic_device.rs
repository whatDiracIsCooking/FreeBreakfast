//! `Cubic<Casscf>` at a state average's root at fixed weights (tier 4,
//! `docs/casscf_cubic.md`, "A state average's root", "The residuals",
//! "The bars"), planned by the registry: `casscf_response`'s
//! z, then `df_cubic` at the relaxed density and `casscf_cubic_response`'s
//! z^x and groups.
//!
//! - **The record and the round trip**, slow: LiH at 3.2 bohr in
//!   STO-3G / def2-universal-JKFIT (cc-pVDZ-JKFIT carries no Li), SA-2
//!   CAS(2,2) over a core of one at (0.7, 0.3), root 1, the smallest
//!   average whose core pairs rotate, `[casscf] response_tolerance` set
//!   looser than the cubic's 1e-10 ceiling, at 1e-8: the planner keeps it,
//!   every z^x column's unreduced residual is under it, and `cubic.json`
//!   records the CP columns' and z^x's largest as `response_residual`
//!   beside S, `‖A⁻¹‖ (2 + ‖z‖) [3 (τ + ‖g‖) max|H| + (‖ρ_z‖ + ‖g‖)
//!   max|E^xyz|]`, ‖A⁻¹‖ the larger of 20 and the probe's 1/ρ, with the
//!   root and the weights. A second run loads every step past
//!   the SCF from the first's files (`docs/step_files.md`, "The
//!   round-trip tests"), and its tensor is the writer's bitwise and its
//!   `response_residual`, `residual_estimate` and `response_products` the
//!   first's.
//! - **Check (a) at the harness**, slow: `casscf_cubic.json`'s
//!   `h2o_631g_sa2`, root 1 at (0.5, 0.5), an equal pair, 6-31G /
//!   cc-pVDZ-JKFIT CAS(4,4) with the CASSCF started from the fixture's
//!   orbitals and CI: the total against the harness's `cubic` within twice
//!   its error bar, the fit's rounding `ε κ(M) max|e|` (κ(M) = 2e6) and the
//!   convergence term, the harness's `residual_term` plus the solves' share
//!   of this run's S, its max|H| term, at the harness's ‖A⁻¹‖ and the
//!   root's Hessian.
//! - **Check (a) of the examples' totals**, no device: the harness's
//!   other two averages, `h2o_631g_sa2_unequal`, root 1 at (0.7, 0.3), and
//!   `h2o_631g_sa3_mixed`, root 0 at (0.4, 0.4, 0.2), an equal-weight
//!   block beside a rotating root, are the points of
//!   `examples/casscf_sa_cubic.toml` and `casscf_sa_equal_cubic.toml`,
//!   whose chains `examples.rs` runs in the nightly and holds to their
//!   committed totals (`tests/data/casscf_sa_cubic_example.npy`,
//!   `casscf_sa_equal_cubic_example.npy`) within 1e-9 of the largest
//!   element. Each committed total is held to the harness's `cubic` at the
//!   bar above less S and less that 1e-9 of the largest element, so an
//!   example's chain, its gap at most the two gaps' sum, is within the bar
//!   above.
//!
//! The first two are the nightly's (`docs/testing.md`, "Slow cases"):
//! k = 2 at a nonzero z holds eight active-space builds and Fock walks a
//! coordinate, and it and the record's two chains are each over the bar's
//! 1.5 s on the GH200. The state-specific `casscf_cubic_device.rs`' case is
//! the cubic chain's fast representative.
//! `casscf_sa_cubic_directional_device.rs` holds the total against the
//! directional reference.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own configs, runs and host sums, outside any step's body"
)]

use std::marker::PhantomData;
use std::path::{Path, PathBuf};

use fb_core::primitives::max_abs;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Read};
use fb_steps::{
    Casscf, CasscfCubicResponseStep, CasscfHessianResponseStep, CasscfResponseStep, CasscfStep,
    Config, Cubic, CubicOutput, Hessian, Run, run,
};

use crate::common;

/// The JKFIT set's metric conditioning, which a fitted term's rounding carries.
const KAPPA: f64 = 2e6;
/// "The residuals"' worked ‖A⁻¹‖, its least.
const A_INVERSE_NORM: f64 = 20.0;
/// The gate case's `[casscf] response_tolerance`, looser than the ceiling.
const LOOSE: f64 = 1e-8;
/// The tables past the SCF that the gate case's first run writes and its
/// second loads.
const TABLES: [&str; 7] = [
    "casscf",
    "casscf_response",
    "df_hessian",
    "casscf_hessian_response",
    "hessian",
    "df_cubic",
    "casscf_cubic_response",
];

fn mcscf_data(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data")
        .join(file)
}

fn json(file: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(mcscf_data(file)).unwrap()).unwrap()
}

fn read(file: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&mcscf_data(file)).unwrap().data
}

fn cubic(run: &Run) -> Read<'_, CubicOutput> {
    run.plan.output(Cubic::<Casscf>(PhantomData))
}

/// The run's τ, the CP columns' and z^x's largest unreduced residual, and
/// S ("The residuals").
fn residuals(run: &Run) -> (f64, f64) {
    let cp = max_abs(run.plan.output(CasscfHessianResponseStep).residuals());
    let response = run.plan.output(CasscfCubicResponseStep);
    let tau = cp.max(max_abs(response.zx_residuals()));
    let g = run.plan.output(CasscfStep).gradient_norm();
    let h = max_abs(run.plan.output(Hessian::<Casscf>(PhantomData)).total());
    let e = max_abs(cubic(run).total());
    let rho_z = max_abs(run.plan.output(CasscfResponseStep).residuals());
    let probe = run.plan.output(CasscfHessianResponseStep).rho();
    let inverse = A_INVERSE_NORM.max(1.0 / probe);
    let s = inverse * (2.0 + response.z_norm()) * (3.0 * (tau + g) * h + (rho_z + g) * e);
    (tau, s)
}

/// The gate case's config writing into `output`, or with `load` reading
/// every step past the SCF from it.
// FULL CHAIN: the SCF's guess, the case's small system: the record and
// the round trip are the steps' own, with no reference to start from.
fn gate_config(output: &Path, load: bool) -> Config {
    // In bohr.
    let reference = serde_json::json!({
        "name": "lih_sto3g",
        "atoms": [
            {"symbol": "Li", "coord": [0.0, 0.0, 0.0]},
            {"symbol": "H", "coord": [0.0, 0.0, 3.2]},
        ],
        "charge": 0,
        "multiplicity": 1,
        "basis": "sto-3g",
        "aux_basis": "def2-universal-jkfit",
    });
    let mut config = common::reference_config(&reference, "casscf_sa_cubic_");
    let files = if load {
        "load = true\n"
    } else {
        "write = true\n"
    };
    let casscf = format!(
        "ncas = 2\nnelecas = 2\nnroots = 2\nweights = [0.7, 0.3]\nconv_tol = 1e-12\n\
         conv_tol_grad = 1e-9\nresponse_tolerance = {LOOSE:e}\n{files}"
    );
    config.set_table("casscf", &casscf).unwrap();
    config
        .set_table(
            "scf",
            "energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n",
        )
        .unwrap();
    for table in &TABLES[1..] {
        // A `[hessian]` table is at the cubic's root.
        let root = if *table == "hessian" {
            "root = 1\n"
        } else {
            ""
        };
        config.set_table(table, &format!("{files}{root}")).unwrap();
    }
    config.set_table("cubic", "root = 1\n").unwrap();
    config.input = load.then(|| output.to_path_buf());
    config.output = (!load).then(|| output.to_path_buf());
    config
}

/// The record and the round trip (the module's first item).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_averaged_cubic_records_its_residuals_against_a_set_tolerance_and_round_trips() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let output = common::fresh_output("casscf_sa_cubic_ran");
    let started = std::time::Instant::now();
    let first = run(gate_config(&output, false), Backing::Real).unwrap();
    println!("the chain in {:.2} s", started.elapsed().as_secs_f64());
    let shared = first.plan.bus().shared();
    let tolerance = shared.config.options::<CasscfStep>().response_tolerance;
    assert_eq!(tolerance, LOOSE, "a set tolerance is kept past the ceiling");
    let n3 = 3 * shared.dims.n_atom;
    let zx = first.plan.output(CasscfCubicResponseStep);
    let zx_residuals = zx.zx_residuals().to_vec();
    drop(zx);
    assert_eq!(zx_residuals.len(), n3, "a z^x column a coordinate");
    assert!(
        zx_residuals.iter().all(|r| *r <= LOOSE),
        "every z^x column under the set tolerance: {zx_residuals:?}"
    );
    let (tau, s) = residuals(&first);
    let text = std::fs::read_to_string(output.join("cubic.json")).unwrap();
    let record: serde_json::Value = serde_json::from_str(&text).unwrap();
    println!("cubic.json: τ {tau:.2e}, S {s:.2e}; {text}");
    assert_eq!(record["root"], 1, "{text}");
    assert_eq!(record["weights"], serde_json::json!([0.7, 0.3]), "{text}");
    let number = |key: &str| {
        record[key]
            .as_f64()
            .unwrap_or_else(|| panic!("{key}: {text}"))
    };
    assert_eq!(
        number("response_residual"),
        tau,
        "the record's τ is the run's"
    );
    assert!(tau <= LOOSE, "τ {tau:e} under the set tolerance");
    assert!(
        (number("residual_estimate") - s).abs() <= 1e-12 * s,
        "S at the run's residuals, ρ, ‖z‖, max|H| and max|E^xyz|"
    );
    let total = cubic(&first).total().to_vec();
    drop(first);

    let again = common::fresh_output("casscf_sa_cubic_loaded");
    let mut loads = gate_config(&output, true);
    loads.output = Some(again.clone());
    let second = run(loads, Backing::Real).unwrap();
    let loaded = cubic(&second);
    let bitwise = (loaded.total().iter().zip(&total)).all(|(a, b)| a.to_bits() == b.to_bits());
    assert!(
        loaded.total().len() == total.len() && bitwise,
        "the loaded tensor is the writer's"
    );
    let text = std::fs::read_to_string(again.join("cubic.json")).unwrap();
    let after: serde_json::Value = serde_json::from_str(&text).unwrap();
    let keys = [
        "response_residual",
        "residual_estimate",
        "response_products",
    ];
    for key in keys {
        println!("{key}: {}, loaded {}", record[key], after[key]);
    }
    for key in keys {
        assert!(record[key].is_number(), "{key} is written");
        assert_eq!(after[key], record[key], "{key} past the loaded response");
    }
}

/// Check (a) at the harness (the module's second item).
// FULL CHAIN: a warm start: the stretched water's CASSCF starts from the
// fixture's orbitals and CI, the start the harness's point took.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_averaged_cubic_is_the_harnesss() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let (hessian, harness) = (json("casscf_hessian.json"), json("casscf_cubic.json"));
    at_the_harness(EQUAL_PAIR, (&hessian, &harness));
}

/// The harness's equal pair, its name and its `[casscf]` roots and
/// weights.
const EQUAL_PAIR: (&str, &str) = ("h2o_631g_sa2", "nroots = 2\nweights = [0.5, 0.5]\n");

/// The harness's averages an example runs, each beside the example's
/// committed total.
const EXAMPLES: [(&str, &str); 2] = [
    ("h2o_631g_sa2_unequal", "casscf_sa_cubic_example.npy"),
    ("h2o_631g_sa3_mixed", "casscf_sa_equal_cubic_example.npy"),
];

/// `examples.rs`' bar on an example's chain against its committed total,
/// of the total's largest element.
const EXAMPLE_BAR: f64 = 1e-9;

/// Check (a) of the examples' totals (the module's third item).
#[test]
fn the_examples_committed_totals_are_the_harnesss() {
    let harness = json("casscf_cubic.json");
    for (name, example) in EXAMPLES {
        let case = (harness["cases"].as_array().unwrap().iter())
            .find(|c| c["name"] == name)
            .expect("the case");
        let entry = &case["arrays"]["cubic"];
        let want = read(entry["file"].as_str().unwrap());
        let error_bar = entry["error_bar"].as_f64().unwrap();
        let term = case["residual_term"].as_f64().unwrap();
        let file = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data")
            .join(example);
        let got = fb_io::npy::read_npy(&file).unwrap();
        assert_eq!(got.data.len(), want.len(), "{name}: the coordinates cubed");
        let bar = 2.0 * error_bar + f64::EPSILON * KAPPA * max_abs(&want) + term
            - EXAMPLE_BAR * max_abs(&got.data);
        // The example's total is symmetric bitwise, so its order is either.
        let gap = (got.data.iter().zip(&want)).fold(0.0_f64, |l, (g, w)| l.max((g - w).abs()));
        println!(
            "{name} against {example}: {gap:.2e} of max {:.3e} (bar {bar:.2e})",
            max_abs(&want)
        );
        assert!(
            max_abs(&want) > 0.0 && gap <= bar,
            "{name}: check (a): off by {gap:e} (bar {bar:e})"
        );
    }
}

/// Check (a) at the harness's case `name` of `casscf_hessian.json` and
/// `casscf_cubic.json` (`files`), its `[casscf]` roots and weights
/// `average`.
// FULL CHAIN: a warm start: the stretched water's CASSCF starts from the
// fixture's orbitals and CI, the start the harness's point took.
fn at_the_harness((name, average): (&str, &str), files: (&serde_json::Value, &serde_json::Value)) {
    let named = |file: &serde_json::Value| {
        (file["cases"].as_array().unwrap().iter())
            .find(|c| c["name"] == name)
            .expect("the case")
            .clone()
    };
    let (case, harness) = (named(files.0), named(files.1));
    let root = harness["root"].as_u64().unwrap();
    let reference = serde_json::json!({
        "name": name,
        "atoms": case["atoms"],
        "charge": 0,
        "multiplicity": 1,
        "basis": "6-31g",
        "aux_basis": "cc-pvdz-jkfit",
    });
    let mut config = common::reference_config(&reference, "casscf_sa_cubic_");
    let array = |key: &str| {
        let file = case["arrays"][key].as_str().unwrap();
        fb_io::npy::read_npy(&mcscf_data(file)).unwrap()
    };
    let (c, ci) = (array("c"), array("ci"));
    let n = c.shape[0];
    // The tree keeps the BSE document's shells, PySCF sorts each atom's by
    // l: 6-31G O is 1s 2s 2p 3s 3p here, 1s 2s 3s 2p 3p there.
    let tree = [0, 1, 3, 4, 5, 2, 6, 7, 8, 9, 10, 11, 12];
    assert_eq!(n, tree.len(), "6-31G water's AOs");
    let mut start = vec![0.0; n * n];
    for (to, &from) in tree.iter().enumerate() {
        for k in 0..n {
            start[to + n * k] = c.data[from + n * k];
        }
    }
    let input = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("casscf_sa_cubic_{name}"));
    std::fs::create_dir_all(&input).unwrap();
    fb_io::npy::write_npy(&input.join("casscf_orbitals.npy"), &[n, n], &start).unwrap();
    fb_io::npy::write_npy(&input.join("casscf_ci.npy"), &ci.shape, &ci.data).unwrap();
    config.input = Some(input);
    config.output = None;
    config
        .set_table(
            "casscf",
            &format!(
                "ncas = 4\nnelecas = 4\n{average}start = \"input\"\nconv_tol = 1e-12\n\
                 conv_tol_grad = 1e-9\n"
            ),
        )
        .unwrap();
    config
        .set_table(
            "scf",
            "energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n",
        )
        .unwrap();
    config
        .set_table("cubic", &format!("root = {root}\nwrite = false\n"))
        .unwrap();
    let started = std::time::Instant::now();
    let ran = run(config, Backing::Real).unwrap();
    println!(
        "{name}: the chain in {:.2} s",
        started.elapsed().as_secs_f64()
    );
    let n3 = 3 * ran.plan.bus().shared().dims.n_atom;
    let number = |key: &str| harness[key].as_f64().expect("a number");
    let (tau, _) = residuals(&ran);
    let g = ran.plan.output(CasscfStep).gradient_norm();
    let z = ran.plan.output(CasscfCubicResponseStep).z_norm();
    let at_root = &case["roots"][usize::try_from(root).unwrap()];
    let h_max = max_abs(&read(at_root["arrays"]["hessian"].as_str().unwrap()));
    let term = number("residual_term");
    let s = 3.0 * (tau + g) * number("a_inv_norm") * (2.0 + z) * h_max;
    let entry = &harness["arrays"]["cubic"];
    let want = read(entry["file"].as_str().unwrap());
    let error_bar = entry["error_bar"].as_f64().unwrap();
    let bar = 2.0 * error_bar + f64::EPSILON * KAPPA * max_abs(&want) + term + s;
    let out = cubic(&ran);
    let total = out.total();
    let mut gap = 0.0_f64;
    for x in 0..n3 {
        for y in 0..n3 {
            for z in 0..n3 {
                let got = total[(x * n3 + y) * n3 + z];
                gap = gap.max((got - want[x + n3 * (y + n3 * z)]).abs());
            }
        }
    }
    println!(
        "{name} cubic: {gap:.2e} of max {:.3e} (bar {bar:.2e}: error bar {error_bar:.1e}, \
         residual term {term:.1e}, S {s:.1e} at τ {tau:.1e})",
        max_abs(&want)
    );
    assert!(
        max_abs(&want) > 0.0 && gap <= bar,
        "{name}: check (a): off by {gap:e} (bar {bar:e})"
    );
}

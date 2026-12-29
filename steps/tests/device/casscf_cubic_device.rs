//! `Cubic<Casscf>` on a card (tier 4, `docs/casscf_cubic.md`, "Steps",
//! "The bars"): `[cubic]` beside `[casscf]`, planned by the registry, at
//! the CASSCF cubic's harness (`fb-mcscf`'s `casscf_cubic.json`) case
//! `h2o_631g`, `casscf_hessian.json`'s stretched water, 6-31G /
//! cc-pVDZ-JKFIT CAS(4,4) state-specific, root 0, the CASSCF started from
//! the fixture's orbitals and CI (`[casscf] start = "input"`) and
//! converged to `conv_tol_grad` 1e-9.
//!
//! - **Check (a)**: the step's total, the four groups' sum symmetrized,
//!   against the harness's `cubic` within twice its recorded error bar,
//!   plus the fit's rounding `ε κ(M) max|e|`, κ(M) = 2e6 the JKFIT set's
//!   metric conditioning, plus the convergence term of "The residuals":
//!   the harness's own `residual_term` and this run's
//!   `S = 3 (τ + ‖g‖) ‖A⁻¹‖ · 2 · max|H|`, as `casscf_cubic_response`'s
//!   case takes it; `cubic_e3.npy` to `cubic_e0.npy` sum to the total
//!   before symmetrizing, within its asymmetry.
//! - **The normal-mode constants** against `Σ L_xi L_yj L_zk E^xyz` of the
//!   same tensor at `cubic.json`'s modes, formed here on the host, at
//!   1e-12 of the largest.
//! - **Its round trip** (`docs/step_files.md`, "The round-trip tests"): a
//!   second run loads every step of the chain past the SCF from the first's
//!   files, and its tensor and its two checks are the writer's bitwise;
//!   its modes are its own transform's, the same count.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own configs, runs and host sums, outside any step's body"
)]

use crate::common;

use std::marker::PhantomData;
use std::path::{Path, PathBuf};

use fb_core::primitives::max_abs;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Read};
use fb_steps::{
    Casscf, CasscfHessianResponseStep, CasscfStep, Config, Cubic, CubicOutput, Run, run,
};

/// The harness's and the fixture's case.
const CASE: &str = "h2o_631g";
/// The JKFIT set's metric conditioning, which a fitted term's rounding carries.
const KAPPA: f64 = 2e6;
/// `[casscf] conv_tol_grad`.
const CONV_TOL_GRAD: f64 = 1e-9;
/// The tables past the SCF's that the first run writes and the second loads.
const TABLES: [&str; 5] = [
    "df_hessian",
    "casscf_hessian_response",
    "hessian",
    "df_cubic",
    "casscf_cubic_response",
];

/// `fb-mcscf`'s test data file `file`'s path.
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

fn named<'a>(file: &'a serde_json::Value, name: &str) -> &'a serde_json::Value {
    (file["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .expect("the case")
}

/// The case's config writing into `output`, or with `load` reading every
/// step past the SCF from it; the CASSCF's start the fixture's orbitals,
/// in the tree's AO order, and CI.
// FULL CHAIN: a warm start: the stretched water's CASSCF starts from the
// fixture's orbitals and CI, the start the harness's point took.
fn config(case: &serde_json::Value, output: &Path, load: bool) -> Config {
    let reference = serde_json::json!({
        "name": CASE,
        "atoms": case["atoms"],
        "charge": 0,
        "multiplicity": 1,
        "basis": "6-31g",
        "aux_basis": "cc-pvdz-jkfit",
    });
    let mut config = common::reference_config(&reference, "casscf_cubic_");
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
    let start_dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("casscf_cubic_start");
    std::fs::create_dir_all(&start_dir).unwrap();
    fb_io::npy::write_npy(&start_dir.join("casscf_orbitals.npy"), &[n, n], &start).unwrap();
    fb_io::npy::write_npy(&start_dir.join("casscf_ci.npy"), &ci.shape, &ci.data).unwrap();
    let (input, start, files, cubic) = match load {
        false => (
            start_dir,
            "start = \"input\"",
            "write = true\n",
            "terms = true\n",
        ),
        true => (
            output.to_path_buf(),
            "load = true",
            "load = true\n",
            "load = true\n",
        ),
    };
    config.input = Some(input);
    config.output = (!load).then(|| output.to_path_buf());
    for table in TABLES {
        config.set_table(table, files).unwrap();
    }
    let casscf = format!(
        "ncas = 4\nnelecas = 4\n{start}\nconv_tol = 1e-12\nconv_tol_grad = {CONV_TOL_GRAD:e}\n"
    );
    config.set_table("casscf", &casscf).unwrap();
    config
        .set_table(
            "scf",
            "energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n",
        )
        .unwrap();
    config.set_table("cubic", cubic).unwrap();
    config
}

fn ran(config: Config) -> Run {
    run(config, Backing::Real).unwrap()
}

fn cubic(run: &Run) -> Read<'_, CubicOutput> {
    run.plan.output(Cubic::<Casscf>(PhantomData))
}

/// Check (a), the normal-mode constants, then the round trip (the
/// module's list).
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "the round trip loads the files the checked run wrote, so both are one chain"
)]
fn the_planned_cubic_is_the_harnesss_and_round_trips() {
    let _card = common::hold_the_card();
    let (hessian, harness) = (json("casscf_hessian.json"), json("casscf_cubic.json"));
    let case = named(&hessian, CASE);
    let harness = named(&harness, CASE);
    assert_eq!(harness["root"], 0);
    assert_eq!(harness["point"]["case"], CASE);
    let output = common::fresh_output("casscf_cubic_ran");
    let started = std::time::Instant::now();
    let first = ran(config(case, &output, false));
    println!(
        "{CASE}: the chain in {:.2} s",
        started.elapsed().as_secs_f64()
    );
    let n3 = 3 * first.plan.bus().shared().dims.n_atom;
    let out = cubic(&first);
    let total = out.total();

    // Check (a): the total against the harness's.
    let tau = (first
        .plan
        .output(CasscfHessianResponseStep)
        .residuals()
        .iter())
    .fold(0.0_f64, |l, r| l.max(*r));
    let g = first.plan.output(CasscfStep).gradient_norm();
    let number = |key: &str| harness[key].as_f64().expect("a number");
    let h_max = max_abs(&read(
        case["roots"][0]["arrays"]["hessian"].as_str().unwrap(),
    ));
    let s = number("residual_term") + 3.0 * (tau + g) * number("a_inv_norm") * 2.0 * h_max;
    let entry = &harness["arrays"]["cubic"];
    let want = read(entry["file"].as_str().unwrap());
    let error_bar = entry["error_bar"].as_f64().unwrap();
    let bar = 2.0 * error_bar + f64::EPSILON * KAPPA * max_abs(&want) + s;
    let at = |x: usize, y: usize, z: usize| (x * n3 + y) * n3 + z;
    let mut gap = 0.0_f64;
    for x in 0..n3 {
        for y in 0..n3 {
            for z in 0..n3 {
                gap = gap.max((total[at(x, y, z)] - want[x + n3 * (y + n3 * z)]).abs());
            }
        }
    }
    println!(
        "{CASE} cubic: {gap:.2e} of max {:.3e} (bar {bar:.2e}: error bar {error_bar:.1e}, S \
         {s:.1e} at τ {tau:.1e}, ‖g‖ {g:.1e}); asymmetry {:.1e}, sum rule {:.1e}",
        max_abs(&want),
        out.asymmetry(),
        out.sum_rule()
    );
    assert!(
        max_abs(&want) > 0.0 && gap <= bar,
        "check (a): off by {gap:e} (bar {bar:e})"
    );
    // The groups as written sum to the total before it was symmetrized.
    let groups: Vec<Vec<f64>> = ["e3", "e2", "e1", "e0"]
        .iter()
        .map(|g| {
            fb_io::npy::read_npy(&output.join(format!("cubic_{g}.npy")))
                .unwrap()
                .data
        })
        .collect();
    let spread = (0..n3.pow(3))
        .map(|i| (groups.iter().map(|g| g[i]).sum::<f64>() - total[i]).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        spread <= out.asymmetry() + 1e-14,
        "the groups' sum: {spread:e}"
    );

    // The normal-mode constants against the host transform of the same
    // tensor at the record's modes.
    let record: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(output.join("cubic.json")).unwrap()).unwrap();
    assert_eq!(record["root"], 0);
    let rows = record["normal_modes"]["modes"].as_array().unwrap();
    let m = out.frequencies().len();
    assert!(
        m > 0 && rows.len() == n3,
        "{m} modes over {} rows",
        rows.len()
    );
    let l: Vec<f64> = rows
        .iter()
        .flat_map(|r| r.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()))
        .collect();
    let phi = out.normal_mode_constants();
    let mut off = 0.0_f64;
    for i in 0..m {
        for j in 0..m {
            for k in 0..m {
                let mut sum = 0.0;
                for x in 0..n3 {
                    for y in 0..n3 {
                        for z in 0..n3 {
                            sum += l[x * m + i] * l[y * m + j] * l[z * m + k] * total[at(x, y, z)];
                        }
                    }
                }
                off = off.max((sum - phi[(i * m + j) * m + k]).abs());
            }
        }
    }
    println!("{CASE} Φ: {off:.2e} of max {:.3e}", max_abs(phi));
    assert!(off <= 1e-12 * max_abs(phi), "Φ off by {off:e}");
    let (total, checks) = (total.to_vec(), [out.asymmetry(), out.sum_rule()]);
    drop(out);
    drop(first);

    // The round trip: every step past the SCF loaded, the tensor and its
    // checks the writer's bitwise.
    let second = ran(config(case, &output, true));
    let loaded = cubic(&second);
    let bitwise = |a: &[f64], b: &[f64]| {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    };
    assert!(
        bitwise(loaded.total(), &total),
        "the loaded tensor is the writer's"
    );
    let read = [loaded.asymmetry(), loaded.sum_rule()];
    assert!(
        bitwise(&read, &checks),
        "the loaded checks: {read:?}, {checks:?}"
    );
    assert_eq!(loaded.frequencies().len(), m, "the loaded run's modes");
}

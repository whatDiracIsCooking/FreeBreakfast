//! `cubic` beside `[nevpt2]` at an open shell on a card (tier 4,
//! `docs/nevpt2_cubic.md`, "Open shells", "The bars"): the SC- and
//! PC-NEVPT2 cubics of one doublet root and the SC-QD-NEVPT2 cubic of one
//! state of its SA-3 of doublets at equal weights, the chain from the
//! config, at `fb-mrpt`'s cubic harness's doublet points
//! (`point::DOUBLET`, `qd::point::DOUBLET_SA3`), the skew water cation in
//! STO-3G / cc-pVDZ-JKFIT, CAS(5,4), run from `directional.json`'s
//! `doublet_<sc|pc>` and `qd_doublet_sc` configs, the reference's own. The
//! SA is of three: the lowest two doublets are of two irreps of Cs, so
//! they do not couple.
//!
//! - **The state is the reference's**: `cubic.json`'s E_CASSCF within
//!   1e-8 hartree of the reference's `e_casscf` (both converged to
//!   `conv_tol = 1e-12`), and at the QD state its `state` and H_eff's
//!   `eigenvalues` likewise.
//! - **Check (a)**: the cubic's total against `doublet_total_<sc|pc>.npy`'s
//!   aᵀ R(v) b along `doublet_total.json`'s directions of the contraction,
//!   every pair it lists and its v, within twice the reference's error bar
//!   plus S, under PC plus the record's ε / kept, as
//!   `common/nevpt2_cubic.rs`' `the_one_root_total` at the closed shell: SC's along
//!   the cation's six in-plane coordinates (the harness's SC directions
//!   and v in the plane), PC's over the nine Cartesians at `[hessian]
//!   pc_floor`'s 1e-10, where the Schur lift does not fire on the spin-null
//!   modes. The QD state's against `qd_doublet_total_sc.npy` along
//!   `qd_doublet_total.json`'s pairs and v, over the same in-plane
//!   coordinates. The total is exactly symmetric and `cubic.json`'s
//!   `response_residual` under `[casscf] response_tolerance`.
//! - **The QD state's sum over the atoms** under 1e-7 hartree/bohr³.
//!
//! The plan's budget holds at its peak: the ledger's own check, on every
//! run.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own configs and host checks, outside any step's body"
)]

use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::time::Instant;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{Casscf, CasscfStep, Config, Cubic};
use serde_json::Value;

use crate::common;

/// `fb-mrpt`'s cubic harness data, `dir`'s file `file`.
fn harness(dir: &str, file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data")
        .join(dir)
        .join(file)
}

fn json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The directional reference's case `<set>_<contraction>`, `set`
/// `doublet` or `qd_doublet`.
fn case(set: &str, contraction: &str) -> Value {
    let doc = json(&harness("nevpt2_cubic", "directional.json"));
    doc["cases"][format!("{set}_{contraction}")].clone()
}

/// The cation's atoms, Angstrom, from the case's xyz.
fn atoms(case: &Value) -> Vec<[f64; 3]> {
    (case["xyz"].as_str().unwrap().lines().skip(2))
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let v: Vec<f64> = (l.split_whitespace().skip(1))
                .map(|t| t.parse().unwrap())
                .collect();
            [v[0], v[1], v[2]]
        })
        .collect()
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(a: [f64; 3]) -> [f64; 3] {
    let norm = a.iter().map(|v| v * v).sum::<f64>().sqrt();
    a.map(|v| v / norm)
}

/// The cation's in-plane rows, two orthonormal directions an atom.
fn plane(at: &[[f64; 3]]) -> Vec<Vec<f64>> {
    let e1 = unit(sub(at[1], at[0]));
    let normal = unit(cross(e1, sub(at[2], at[0])));
    let e2 = unit(cross(normal, e1));
    let mut rows = Vec::new();
    for atom in 0..at.len() {
        for e in [e1, e2] {
            let mut row = vec![0.0; 3 * at.len()];
            row[3 * atom..3 * atom + 3].copy_from_slice(&e);
            rows.push(row);
        }
    }
    rows
}

/// The case's config with `molecule.xyz` beside it, the cubic's tables
/// after it: SC along the in-plane rows, PC over the Cartesians, a QD
/// state's at the case's `state`.
// FULL CHAIN: no run directory holds the doublet points' ROHF and CASSCF;
// the reference's own config is the chain it was made from.
fn config(case: &Value, set: &str, contraction: &str) -> Config {
    let dir = common::fresh_output(&format!("nevpt2_open_shell_cubic_{set}_{contraction}"));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("molecule.xyz"), case["xyz"].as_str().unwrap()).unwrap();
    let mut text = case["config"]
        .as_str()
        .unwrap()
        .replace("output = \"fbf_output\"\n", "");
    // A QD state's root in both tables: `[cubic]`'s is `[hessian]`'s.
    let root = case["state"]
        .as_u64()
        .map_or_else(String::new, |state| format!("root = {state}\n"));
    if contraction == "sc" {
        let each: Vec<String> = (plane(&atoms(case)).iter())
            .map(|r| {
                let values: Vec<String> = r.iter().map(|v| format!("{v:?}")).collect();
                format!("[{}]", values.join(", "))
            })
            .collect();
        text += &format!("[hessian]\n{root}coordinates = [{}]\n", each.join(", "));
    }
    text += &format!("[cubic]\n{root}terms = true\n");
    let mut config = Config::parse(&text, &dir).unwrap();
    config.output = Some(dir.join("out"));
    config
}

/// Σ_ABC a_A b_B c_C t_ABC.
fn along_cube(t: &[f64], (a, b, c): (&[f64], &[f64], &[f64])) -> f64 {
    let n = a.len();
    let mut sum = 0.0;
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            for (k, z) in c.iter().enumerate() {
                sum += x * y * z * t[(i * n + j) * n + k];
            }
        }
    }
    sum
}

/// The state and check (a) (the module's doc) under SC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_doublets_sc_cubic_is_its_directional_total() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    check_a("doublet", "sc");
}

/// The state and check (a) (the module's doc) under PC. Heavy
/// (`docs/testing.md`, "Heavy cases"): a second whole chain at the
/// doublet's point beside SC's, where every night `examples.rs`'
/// `nevpt2_pc_cubic_example` holds a PC chain at the closed shell, and
/// nothing in the equations reads the spin (`docs/nevpt2_cubic.md`,
/// "Open shells").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_doublets_pc_cubic_is_its_directional_total() {
    if fb_core::testing::fast_tests() || !fb_core::testing::heavy_tests() {
        return;
    }
    let _card = common::hold_the_card();
    check_a("doublet", "pc");
}

/// The QD state and its check (a) (the module's doc). Slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_doublets_sc_qd_states_cubic_is_its_directional_total() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let sum_rule = check_a("qd_doublet", "sc");
    assert!(sum_rule <= 1e-7, "the sum over the atoms {sum_rule:e}");
}

/// The state and check (a) of `set` under `contraction`,
/// `<set>_total.json`'s record of that tag; the sum over the atoms.
#[expect(
    clippy::too_many_lines,
    reason = "one run's state and total against one record, which names the bars of both"
)]
fn check_a(set: &str, contraction: &str) -> f64 {
    let case = case(set, contraction);
    let config = config(&case, set, contraction);
    let start = Instant::now();
    let x = 3 * atoms(&case).len();
    let tau = config.options::<CasscfStep>().response_tolerance;
    let run = fb_steps::run(config, Backing::Real).expect("the chain runs");
    let seconds = start.elapsed().as_secs_f64();
    let out = run.plan.output(Cubic::<Casscf>(PhantomData));
    let total = out.total();
    for i in 0..x {
        for j in 0..x {
            for k in 0..x {
                let (a, b) = (total[(i * x + j) * x + k], total[(j * x + k) * x + i]);
                assert_eq!(a.to_bits(), b.to_bits(), "({i}, {j}, {k}) symmetric");
            }
        }
    }
    println!(
        "{set} {contraction}: the chain {seconds:.1} s; asymmetry {:.3e}, sum rule {:.3e}",
        out.asymmetry(),
        out.sum_rule()
    );
    let dir = run.plan.bus().shared().config.output.clone().unwrap();
    let text = std::fs::read_to_string(dir.join("cubic.json")).unwrap();
    let written: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(written["contraction"], contraction, "{text}");
    let (energy, want) = (
        written["e_casscf"].as_f64().expect("E_CASSCF"),
        case["e_casscf"].as_f64().unwrap(),
    );
    println!("E_CASSCF {energy:.12} against the reference's {want:.12}");
    assert!(
        (energy - want).abs() <= 1e-8,
        "the chain's CASSCF {energy} is not the reference's {want}"
    );
    let vector = |v: &Value| -> Vec<f64> {
        (v.as_array().unwrap().iter())
            .map(|e| e.as_f64().unwrap())
            .collect()
    };
    if case["state"].is_u64() {
        assert_eq!(written["state"], case["state"], "{text}");
        let of = |v: &Value| vector(&v["eigenvalues"]);
        let off = fb_core::testing::max_abs_diff(&of(&written), &of(&case));
        println!("H_eff's eigenvalues off the reference's by {off:.3e}");
        assert!(off <= 1e-8, "the QD states are not the reference's: {text}");
    }
    if contraction == "pc" {
        assert_eq!(written["pc_floor"].as_f64(), Some(1e-10), "{text}");
        println!(
            "kept {}, lift_step {}",
            written["kept"], written["lift_step"]
        );
    }
    let residual = written["response_residual"].as_f64().unwrap();
    println!(
        "response residual {residual:.3e}, its estimate S {:.3e}",
        written["residual_estimate"].as_f64().unwrap()
    );
    assert!(
        residual <= tau,
        "the response residual {residual:e} past τ = {tau:e}"
    );

    let record = json(&harness("nevpt2_cubic_point", &format!("{set}_total.json")));
    let at = &record["record"][contraction];
    let dirs: Vec<Vec<f64>> = (at["directions"].as_array().unwrap().iter())
        .map(vector)
        .collect();
    let v = vector(&at["v"]);
    let s = at["s"].as_f64().unwrap();
    // The QD record holds SC alone, with no kept span.
    let kept = at["kept"].as_f64().unwrap_or(0.0);
    let columns = record["record"]["layout"]["columns"].as_array().unwrap();
    let column = |name: &str| columns.iter().position(|c| c == name).expect("the column");
    let (wanted, error) = (column("reference"), column("reference_error"));
    let file = harness(
        "nevpt2_cubic_point",
        &format!("{set}_total_{contraction}.npy"),
    );
    let shape = fb_io::npy::read_npy_shape(&file).unwrap();
    let mut reference = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(&file, &shape, &mut reference).unwrap();
    let width = shape[1];
    let pairs = record["record"]["layout"]["pairs"].as_array().unwrap();
    for (row, pair) in pairs.iter().enumerate() {
        let (i, j) = (
            pair[0].as_u64().unwrap() as usize,
            pair[1].as_u64().unwrap() as usize,
        );
        let value = along_cube(total, (&dirs[i], &dirs[j], &v));
        let (want, bar) = (
            reference[row * width + wanted],
            reference[row * width + error],
        );
        let (miss, allowance) = ((value - want).abs(), 2.0 * bar + s + kept);
        println!(
            "({i}, {j}): {value:+.10e} against {want:+.10e} ± {bar:.2e}, miss {miss:.3e}, \
             {:.3} of the allowance {allowance:.3e} (S {s:.2e}, kept {kept:.2e})",
            miss / allowance
        );
        assert!(
            miss <= allowance,
            "({i}, {j}): the cubic {value:e} against the reference {want:e}, off {miss:e}, past \
             {allowance:e}"
        );
    }
    out.sum_rule()
}

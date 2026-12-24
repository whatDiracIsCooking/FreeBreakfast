//! `cubic` beside `[nevpt2]` on a card (tier 4, `docs/nevpt2_cubic.md`,
//! "Steps", "The bars"): the SC-NEVPT2 cubic of one root, the chain from
//! the config, at `fb-mcscf`'s cubic harness point
//! (`tests/data/nevpt2_cubic_point/`), the skew water in cc-pVDZ /
//! cc-pVDZ-JKFIT, CAS(4,4) over [2, 3, 5, 6], one root, SC; the SCF and the
//! CASSCF loaded from the `h2o_skew_ccpvdz` run directory, whose CASSCF is
//! the point's.
//!
//! - **Check (a)**: along the water's six in-plane coordinates
//!   (`[hessian] coordinates`, two orthonormal in-plane directions an
//!   atom, the rows the harness's SC arrays hold), the cubic's total
//!   against `total_sc.npy`'s aᵀ R(v) b along `total.json`'s SC
//!   directions, every pair it lists and its v (all in the plane, so the
//!   total's projection onto it is no change), within twice the
//!   reference's error bar plus S, `total.json`'s SC record's. The
//!   total is exactly symmetric, and `cubic.json`'s `response_residual`
//!   under `[casscf] response_tolerance`; its sum rule is printed, and
//!   held by the example (`examples.rs`' `nevpt2_cubic_example`).
//!
//! The plan's budget holds at its peak: the ledger's own check, on every
//! run.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own configs and host checks, outside any step's body"
)]

use crate::common;

use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::time::Instant;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{Casscf, CasscfStep, Config, Cubic};

/// The run directory the SCF and the CASSCF load from.
const CASE: &str = "h2o_skew_ccpvdz";

/// `fb-mcscf`'s harness point's file `file`.
fn point(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data/nevpt2_cubic_point")
        .join(file)
}

/// The harness array `name` in C order, and its shape.
fn array(name: &str) -> (Vec<usize>, Vec<f64>) {
    let file = point(name);
    let shape = fb_io::npy::read_npy_shape(&file).unwrap();
    let mut a = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(&file, &shape, &mut a).unwrap();
    (shape, a)
}

/// The water's atoms, from the run's geometry.
fn atoms() -> Vec<[f64; 3]> {
    let xyz = std::fs::read_to_string(common::runs().join(format!("{CASE}.xyz"))).unwrap();
    (xyz.lines().skip(2))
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

/// The water's in-plane rows, two orthonormal directions an atom.
fn plane() -> Vec<Vec<f64>> {
    let at = atoms();
    let e1 = unit(sub(at[1], at[0]));
    let normal = unit(cross(e1, sub(at[2], at[0])));
    let e2 = unit(cross(normal, e1));
    let x = 3 * at.len();
    let mut rows = Vec::new();
    for atom in 0..at.len() {
        for e in [e1, e2] {
            let mut row = vec![0.0; x];
            row[3 * atom..3 * atom + 3].copy_from_slice(&e);
            rows.push(row);
        }
    }
    rows
}

/// The case's tables: one root's SC cubic along `rows`.
fn config(rows: &[Vec<f64>]) -> Config {
    let each: Vec<String> = (rows.iter())
        .map(|r| {
            let values: Vec<String> = r.iter().map(|v| format!("{v:?}")).collect();
            format!("[{}]", values.join(", "))
        })
        .collect();
    let tables = format!(
        "[casscf]\nncas = 4\nnelecas = 4\nactive = [2, 3, 5, 6]\n\
         [nevpt2]\ncontraction = \"sc\"\n[hessian]\ncoordinates = [{}]\n[cubic]\nterms = true\n",
        each.join(", ")
    );
    let mut config = common::loaded(CASE, &tables);
    config.output = Some(common::fresh_output("nevpt2_cubic"));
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

/// Check (a) (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_sc_cubic_at_the_harness_point_is_its_directional_total() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let start = Instant::now();
    let q = plane();
    let x = q[0].len();
    let config = config(&q);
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
        "the chain {seconds:.1} s; asymmetry {:.3e}, sum rule {:.3e}",
        out.asymmetry(),
        out.sum_rule()
    );
    let dir = run.plan.bus().shared().config.output.clone().unwrap();
    let text = std::fs::read_to_string(dir.join("cubic.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(json["contraction"], "sc", "{text}");
    let residual = json["response_residual"].as_f64().unwrap();
    println!(
        "response residual {residual:.3e}, its estimate S {:.3e}",
        json["residual_estimate"].as_f64().unwrap()
    );
    assert!(
        residual <= tau,
        "the response residual {residual:e} past τ = {tau:e}"
    );

    let record: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(point("total.json")).unwrap()).unwrap();
    let sc = &record["record"]["sc"];
    let vector = |v: &serde_json::Value| -> Vec<f64> {
        (v.as_array().unwrap().iter())
            .map(|e| e.as_f64().unwrap())
            .collect()
    };
    let dirs: Vec<Vec<f64>> = (sc["directions"].as_array().unwrap().iter())
        .map(vector)
        .collect();
    let v = vector(&sc["v"]);
    let s = sc["s"].as_f64().unwrap();
    let (shape, reference) = array("total_sc.npy");
    let width = shape[1];
    let pairs = record["record"]["layout"]["pairs"].as_array().unwrap();
    for (row, pair) in pairs.iter().enumerate() {
        let (i, j) = (
            pair[0].as_u64().unwrap() as usize,
            pair[1].as_u64().unwrap() as usize,
        );
        let value = along_cube(total, (&dirs[i], &dirs[j], &v));
        let (want, bar) = (reference[row * width + 6], reference[row * width + 7]);
        let (miss, allowance) = ((value - want).abs(), 2.0 * bar + s);
        println!(
            "({i}, {j}): {value:+.10e} against {want:+.10e} ± {bar:.2e}, miss {miss:.3e}, \
             {:.3} of the allowance {allowance:.3e} (S {s:.2e})",
            miss / allowance
        );
        assert!(
            miss <= allowance,
            "({i}, {j}): the cubic {value:e} against the reference {want:e}, off {miss:e}, past \
             {allowance:e}"
        );
    }
}

//! `cubic` beside `[nevpt2]` on a card (tier 4, `docs/nevpt2_cubic.md`,
//! "Steps", "The bars", "Where there is no cubic"): the SC- and
//! PC-NEVPT2 cubics of one root, the chain from the config, at `fb-mcscf`'s
//! cubic harness point (`tests/data/nevpt2_cubic_point/`), the skew water
//! in cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,4) over [2, 3, 5, 6], one root; the
//! SCF and the CASSCF loaded from the `h2o_skew_ccpvdz` run directory,
//! whose CASSCF is the point's.
//!
//! - **Check (a)**: the cubic's total against `total_<sc|pc>.npy`'s
//!   aᵀ R(v) b along `total.json`'s directions of the contraction, every
//!   pair it lists and its v, within twice the reference's error bar plus
//!   S, under PC plus the record's ε / kept of R(v)'s largest. SC's along
//!   the water's six in-plane coordinates (`[hessian] coordinates`, two
//!   orthonormal in-plane directions an atom, the rows the harness's SC
//!   arrays hold, its directions and v all in the plane, so the total's
//!   projection onto it is no change), PC's over the nine Cartesians at
//!   `[hessian] pc_floor`'s 1e-10, the harness's. The total is exactly
//!   symmetric, `cubic.json`'s `response_residual` under `[casscf]
//!   response_tolerance` and PC's `pc_floor` 1e-10; its sum rule is
//!   printed, and held by the examples (`examples.rs`'
//!   `nevpt2_cubic_example` and `nevpt2_pc_cubic_example`).
//! - **The Hessian's refusals stand**: PC's in a cubic's run, each on the
//!   Hessian's own fixture with `[cubic]` beside, `[hessian] pc_floor = 0`:
//!   the class kept under 1e-10 by `nevpt2_response`'s walk, before its
//!   Lagrangian, and the Schur lift within a millibohr by
//!   `nevpt2_hessian_response`, every coordinate named.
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
pub(crate) fn point(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data/nevpt2_cubic_point")
        .join(file)
}

/// The harness array `name` in C order, and its shape.
pub(crate) fn array(name: &str) -> (Vec<usize>, Vec<f64>) {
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

/// The case's tables: one root's cubic under `contraction` along `rows`,
/// under no `[hessian] coordinates` the Cartesians.
fn config(rows: Option<&[Vec<f64>]>, contraction: &str) -> Config {
    let coordinates = rows.map_or_else(String::new, |rows| {
        let each: Vec<String> = (rows.iter())
            .map(|r| {
                let values: Vec<String> = r.iter().map(|v| format!("{v:?}")).collect();
                format!("[{}]", values.join(", "))
            })
            .collect();
        format!("[hessian]\ncoordinates = [{}]\n", each.join(", "))
    });
    let tables = format!(
        "[casscf]\nncas = 4\nnelecas = 4\nactive = [2, 3, 5, 6]\n\
         [nevpt2]\ncontraction = \"{contraction}\"\n{coordinates}[cubic]\nterms = true\n"
    );
    let mut config = common::loaded(CASE, &tables);
    config.output = Some(common::fresh_output(&format!("nevpt2_cubic_{contraction}")));
    config
}

/// Σ_ABC a_A b_B c_C t_ABC.
pub(crate) fn along_cube(t: &[f64], (a, b, c): (&[f64], &[f64], &[f64])) -> f64 {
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

/// Check (a) (the module's doc), SC's then PC's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_sc_and_pc_cubics_at_the_harness_point_are_their_directional_totals() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let q = plane();
    check_a(config(Some(&q), "sc"), "sc");
    check_a(config(None, "pc"), "pc");
}

/// Check (a) of `config`'s run under `contraction`, `total.json`'s record
/// of that tag.
fn check_a(config: Config, contraction: &str) {
    let start = Instant::now();
    let x = 3 * atoms().len();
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
        "{contraction}: the chain {seconds:.1} s; asymmetry {:.3e}, sum rule {:.3e}",
        out.asymmetry(),
        out.sum_rule()
    );
    let dir = run.plan.bus().shared().config.output.clone().unwrap();
    let text = std::fs::read_to_string(dir.join("cubic.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(json["contraction"], contraction, "{text}");
    if contraction == "pc" {
        assert_eq!(json["pc_floor"].as_f64(), Some(1e-10), "{text}");
        println!("kept {}, lift_step {}", json["kept"], json["lift_step"]);
    }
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
    let case = &record["record"][contraction];
    let vector = |v: &serde_json::Value| -> Vec<f64> {
        (v.as_array().unwrap().iter())
            .map(|e| e.as_f64().unwrap())
            .collect()
    };
    let dirs: Vec<Vec<f64>> = (case["directions"].as_array().unwrap().iter())
        .map(vector)
        .collect();
    let v = vector(&case["v"]);
    let (s, kept) = (case["s"].as_f64().unwrap(), case["kept"].as_f64().unwrap());
    let (shape, reference) = array(&format!("total_{contraction}.npy"));
    let width = shape[1];
    let pairs = record["record"]["layout"]["pairs"].as_array().unwrap();
    for (row, pair) in pairs.iter().enumerate() {
        let (i, j) = (
            pair[0].as_u64().unwrap() as usize,
            pair[1].as_u64().unwrap() as usize,
        );
        let value = along_cube(total, (&dirs[i], &dirs[j], &v));
        let (want, bar) = (reference[row * width + 6], reference[row * width + 7]);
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
}

/// The error of `[cubic]` beside PC-NEVPT2 at `[hessian] pc_floor = 0` on
/// the Hessian's fragment `text` (over `tests/data/nevpt2_hessian/`), into
/// `output`: refused `Numerical`, its message printed.
// FULL CHAIN: the Hessian's refusal fixtures, `[cubic]` beside, each its
// own fragment.
fn pc_refused(text: &str, output: &str) -> fb_core::error_handling::Error {
    let dir = common::data("nevpt2_hessian");
    let text = format!("{text}[hessian]\npc_floor = 0.0\n[cubic]\n");
    let mut config = Config::parse(&text, &dir).unwrap();
    config.output = Some(common::fresh_output(output));
    let Err(error) = fb_steps::run(config, Backing::Real) else {
        panic!("{output}: the PC cubic is refused");
    };
    println!("{output}: {error}");
    assert_eq!(
        error.kind,
        fb_core::error_handling::ErrorKind::Numerical,
        "{error}"
    );
    error
}

/// The kept refusal in a cubic's run (the module's second item):
/// `h2co_c2v_sto3g`, whose Sr keeps under 1e-10 at `pc_floor = 0`, refused
/// by `nevpt2_response`'s walk naming Sr and the `pc_floor` that cuts it.
/// Slow: the Hessian's `a_class_kept_under_1e_10_is_refused_before_the_lagrangian`
/// is its fast representative, the same walk.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_class_kept_under_1e_10_is_refused_in_a_cubics_run() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let dir = common::data("nevpt2_hessian");
    let text = std::fs::read_to_string(dir.join("h2co_c2v_sto3g.toml")).unwrap();
    let error = pc_refused(&text, "nevpt2_cubic_pc_kept");
    let m = &error.message;
    assert!(m.contains("nevpt2_response: "), "{m}");
    let origin = error.origin.file();
    assert!(origin.ends_with("walks.rs"), "the walk's: {origin}");
    assert!(
        m.contains("Sr keeps ") && m.contains("pc_floor of 1e-10 cuts it"),
        "{m}"
    );
}

/// The Schur-lift refusal in a cubic's run (the module's second item):
/// `hcn_sto3g` at CAS(6,6) over orbitals 4 to 9, whose x and y coordinates
/// lift Sir's null modes within a millibohr at `pc_floor = 0`, refused by
/// `nevpt2_hessian_response` naming each, and no z coordinate.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_schur_lift_within_a_millibohr_is_refused_in_a_cubics_run() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let dir = common::data("nevpt2_hessian");
    let text = std::fs::read_to_string(dir.join("hcn_sto3g.toml")).unwrap();
    let text = (text.replace("ncas = 4", "ncas = 6"))
        .replace("nelecas = 4", "nelecas = 6")
        .replace("active = [5, 6, 7, 8]", "active = [4, 5, 6, 7, 8, 9]")
        .replace("contraction = \"sc\"", "contraction = \"pc\"");
    let error = pc_refused(&text, "nevpt2_cubic_pc_lift");
    let m = &error.message;
    assert!(
        m.contains("nevpt2_hessian_response: ") && m.contains("within 1e-3 bohr"),
        "{m}"
    );
    for x in 0..9 {
        let named = format!(
            "atom {}'s {}, class Sir, t* ",
            x / 3,
            ["x", "y", "z"][x % 3]
        );
        assert_eq!(m.contains(&named), x % 3 != 2, "{named}: {m}");
    }
}

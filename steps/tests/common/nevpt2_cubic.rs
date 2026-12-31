//! `fb-mrpt`'s cubic harness point, `mcscf/gpu/tests/data/nevpt2_cubic_point/`,
//! as the NEVPT2 cubic's device binaries read it: a file of it, an array of
//! it, a cube along three of its directions, and one root's cubic, SC's or
//! PC's, held to its directional total.

use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::time::Instant;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{Casscf, CasscfStep, Cubic};

/// The run directory the harness point's SCF and CASSCF load from.
pub(crate) const CASE: &str = "h2o_skew_ccpvdz";

/// `fb-mrpt`'s harness point's file `file`.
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

/// One root's cubic under `contraction` at the harness point, the skew
/// water in cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,4) over [2, 3, 5, 6], along
/// `rows` (`[hessian] coordinates`; the Cartesians with none), the chain
/// from the config with the SCF and the CASSCF loaded from [`CASE`]'s run
/// directory, whose CASSCF is the point's:
///
/// - the total against `total_<sc|pc>.npy`'s aᵀ R(v) b along
///   `total.json`'s directions of the contraction, every pair it lists and
///   its v, within twice the reference's error bar plus S, under PC plus
///   the record's ε / kept of R(v)'s largest;
/// - the total symmetric bitwise;
/// - its sum over the atoms on each index under 1e-7 hartree/bohr³,
///   translational invariance at the device bar;
/// - `cubic.json`'s `contraction`, `response_residual` under `[casscf]
///   response_tolerance`, its asymmetry under `residual_estimate`, and
///   PC's `pc_floor` 1e-10.
pub(crate) fn the_one_root_total(rows: Option<&[Vec<f64>]>, contraction: &str) {
    let coordinates = rows.map_or_else(String::new, |rows| {
        format!("[hessian]\ncoordinates = {rows:?}\n")
    });
    let tables = format!(
        "[casscf]\nncas = 4\nnelecas = 4\nactive = [2, 3, 5, 6]\n\
         [nevpt2]\ncontraction = \"{contraction}\"\n{coordinates}[cubic]\nterms = true\n"
    );
    let mut config = super::loaded(CASE, &tables);
    config.output = Some(super::fresh_output(&format!("nevpt2_cubic_{contraction}")));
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
    let start = Instant::now();
    let tau = config.options::<CasscfStep>().response_tolerance;
    let run = fb_steps::run(config, Backing::Real).expect("the chain runs");
    let seconds = start.elapsed().as_secs_f64();
    let out = run.plan.output(Cubic::<Casscf>(PhantomData));
    let total = out.total();
    let x = v.len();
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
    assert!(
        out.sum_rule() <= 1e-7,
        "the sum over the atoms {:e}",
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
    let estimate = json["residual_estimate"].as_f64().unwrap();
    println!("response residual {residual:.3e}, its estimate S {estimate:.3e}");
    assert!(
        out.asymmetry() <= estimate,
        "the asymmetry {:e} past S = {estimate:e}",
        out.asymmetry()
    );
    assert!(
        residual <= tau,
        "the response residual {residual:e} past τ = {tau:e}"
    );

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

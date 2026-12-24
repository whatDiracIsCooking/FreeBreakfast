//! The guard of the DF-CCSD Hessian's end-to-end references,
//! `tests/data/ccsd_hessian.json` and its arrays, which
//! `ccsd_hessian_reference.py` beside them writes, whose docstring says
//! what each number is (`docs/ccsd_hessian.md`, "The bars"). No device: it
//! reads files.
//!
//! **The inputs still hash to the file's value**: FNV-1a (64-bit) over the
//! files the json's `inputs` lists, in its order, the generator first. An
//! edited generator, dense script, basis document or geometry fails it,
//! naming the command that writes the references again.
//!
//! **Each case loads at its shapes and its Hessians are symmetric**: the
//! Richardson Hessian, its two plain differences and the dense parts `3
//! n_atom` square, the cc-pVDZ waters' first-order amplitudes `(o v + o²
//! v²) × 3 n_atom`; the Richardson Hessian and the sum of the parts each
//! symmetric within 1e-8 hartree/bohr², the difference's noise (the dense
//! gradient's 1e-10 over h), and apart by under 1e-7, the dense Hessian's
//! bar (`docs/ccsd_hessian.md`, "The bars").

use serde_json::Value;

use crate::common;

/// The Hessians' symmetry, hartree/bohr².
const SYMMETRY_BAR: f64 = 1e-8;
/// The Richardson Hessian against the dense parts' sum, hartree/bohr².
const HESSIAN_BAR: f64 = 1e-7;

/// The committed reference.
fn reference() -> Value {
    let text = std::fs::read_to_string(common::data("ccsd_hessian.json"));
    serde_json::from_str(&text.expect("the reference")).unwrap()
}

/// FNV-1a, 64-bit, over the concatenated `chunks`, as 16 hex digits: the
/// generator's `rhf_cubic_reference.fnv1a64`.
fn fnv1a64<'a>(chunks: impl IntoIterator<Item = &'a [u8]>) -> String {
    let mut value: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in chunks.into_iter().flatten() {
        value = (value ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3);
    }
    format!("{value:016x}")
}

/// The bytes of each file the reference's `inputs` lists, in its order,
/// from the checkout's root.
fn inputs(reference: &Value) -> Vec<Vec<u8>> {
    let root = common::data("../../..");
    (reference["inputs"]["files"].as_array().unwrap().iter())
        .map(|f| std::fs::read(root.join(f.as_str().unwrap())).expect("a hashed file"))
        .collect()
}

/// A JSON matrix, `n × n` row-major.
fn square(value: &Value, n: usize) -> Vec<f64> {
    let rows = value.as_array().unwrap();
    assert_eq!(rows.len(), n);
    (rows.iter())
        .flat_map(|row| {
            let row = row.as_array().unwrap();
            assert_eq!(row.len(), n);
            row.iter().map(|x| x.as_f64().unwrap())
        })
        .collect()
}

/// The largest `|a_xy − a_yx|` of an `n × n` matrix.
fn asymmetry(a: &[f64], n: usize) -> f64 {
    (0..n)
        .flat_map(|x| (0..n).map(move |y| (a[x * n + y] - a[y * n + x]).abs()))
        .fold(0.0, f64::max)
}

#[test]
fn the_ccsd_hessian_references_inputs_hash_to_their_value() {
    let reference = reference();
    assert_eq!(
        fnv1a64(inputs(&reference).iter().map(Vec::as_slice)),
        reference["inputs"]["hash"].as_str().unwrap(),
        "the DF-CCSD Hessian's references were taken from other inputs; write them again: {}",
        reference["command"]
    );
}

#[test]
fn an_edited_generator_no_longer_hashes_to_the_references_value() {
    let reference = reference();
    let mut files = inputs(&reference);
    assert_eq!(
        reference["inputs"]["files"][0], reference["generator"],
        "the generator is hashed first"
    );
    files[0].push(b'\n');
    assert_ne!(
        fnv1a64(files.iter().map(Vec::as_slice)),
        reference["inputs"]["hash"].as_str().unwrap()
    );
}

#[test]
fn each_case_loads_at_its_shapes_and_its_hessians_are_symmetric() {
    let reference = reference();
    let cases = reference["cases"].as_array().unwrap();
    let names: Vec<_> = cases.iter().map(|c| c["name"].as_str().unwrap()).collect();
    assert_eq!(
        names,
        ["h2o_sto3g", "h2o_ccpvdz", "h2o_ccpvdz_fc", "nh4_ccpvdz"]
    );
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let n = 3 * case["atoms"].as_array().unwrap().len();
        let hessian = square(&case["hessian"], n);
        for key in ["hessian_h1", "hessian_h2", "quadratic"] {
            square(&case[key], n);
        }
        let parts = ["explicit", "amplitudes", "response"].map(|k| square(&case[k], n));
        let sum: Vec<f64> = (0..n * n)
            .map(|k| parts.iter().map(|p| p[k]).sum())
            .collect();
        for (a, what) in [
            (&hessian, "the Richardson Hessian"),
            (&sum, "the parts' sum"),
        ] {
            let off = asymmetry(a, n);
            assert!(off < SYMMETRY_BAR, "{name}: {what}'s asymmetry {off:e}");
        }
        let apart = (hessian.iter().zip(&sum))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(
            apart < HESSIAN_BAR,
            "{name}: the Richardson Hessian and the parts' sum {apart:e} apart"
        );
        assert_eq!(case["gradient"].as_array().unwrap().len(), n / 3, "{name}");
        assert!(case["frequencies"].as_array().unwrap().len() <= n, "{name}");
        let count = |key: &str| case[key].as_u64().unwrap() as usize;
        let (o, v) = (count("n_act"), count("n_vir"));
        if let Some(file) = case["first_order_amplitudes"].as_str() {
            let tx = fb_io::npy::read_npy(&common::data(file)).expect("the first-order amplitudes");
            assert_eq!(tx.shape, [o * v + o * o * v * v, n], "{name}");
        } else {
            assert!(
                ["h2o_sto3g", "nh4_ccpvdz"].contains(&name),
                "the cc-pVDZ waters carry their t^x"
            );
        }
    }
}

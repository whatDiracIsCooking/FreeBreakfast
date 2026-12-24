//! The guard of the NEVPT2 Hessian's light references,
//! `tests/data/nevpt2_hessian_light/<name>.json`, which
//! `tools/emit/light_nevpt2_hessian_reference.py` writes and whose
//! docstring says what each number is (`docs/nevpt2_hessian.md`, "The
//! bars"). No device: it reads files.
//!
//! **The inputs still hash to each file's value**: FNV-1a (64-bit) over
//! the files its `inputs` lists, in its order, the generator first. An
//! edited generator, basis document or fixture fails it, naming the command
//! that writes the references again.
//!
//! **Each case holds its shapes and its bars**: each scheme's Hessian `3
//! n_atom` square and symmetric, each element's bar twice its recorded
//! estimate plus 1e-7, the page's for a stencil of this tree's own
//! gradient; and the one-root case's anchor, R0's analytic SC and PC
//! gradients along its direction, within its bar of PySCF's and block2's
//! difference, the difference's estimate under 1e-7 and R0's energies
//! theirs within 1e-8.

use serde_json::Value;

use crate::common;

/// The light fixtures.
const CASES: [&str; 2] = ["h4_skew_sto3g", "h3p_skew_631g_sa2"];
/// A stencil element's bar over its estimate, and its floor.
const BAR: (f64, f64) = (2.0, 1e-7);
/// The anchor's estimate, hartree/bohr.
const ANCHOR_ESTIMATE: f64 = 1e-7;
/// R0's energies against PySCF's and block2's, hartree.
const SAME_ENERGY: f64 = 1e-8;

/// The committed reference of `name`.
fn reference(name: &str) -> Value {
    let path = common::data("nevpt2_hessian_light").join(format!("{name}.json"));
    serde_json::from_str(&std::fs::read_to_string(path).expect("the reference")).unwrap()
}

/// FNV-1a, 64-bit, over the concatenated `chunks`, as 16 hex digits: the
/// generator's `fnv1a64`.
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

#[test]
fn the_light_nevpt2_hessian_references_inputs_hash_to_their_values() {
    for name in CASES {
        let reference = reference(name);
        assert_eq!(
            reference["inputs"]["files"][0], "tools/emit/light_nevpt2_hessian_reference.py",
            "{name}: the generator is hashed first"
        );
        assert_eq!(
            fnv1a64(inputs(&reference).iter().map(Vec::as_slice)),
            reference["inputs"]["hash"].as_str().unwrap(),
            "{name}'s light reference was taken from other inputs; write it again: {}",
            reference["provenance"]["command"]
        );
    }
}

#[test]
fn each_light_case_holds_its_shapes_and_its_bars() {
    for name in CASES {
        let reference = reference(name);
        let n = 3 * reference["atoms"].as_array().unwrap().len();
        let qd = reference["quasi_degenerate"].as_bool().unwrap();
        for scheme in ["sc", "pc"] {
            let part = if qd {
                let state = &reference[scheme]["states"][0];
                assert_eq!(state["state"].as_u64(), Some(0), "{name} {scheme}");
                state
            } else {
                &reference[scheme]
            };
            let hessian = square(&part["hessian"], n);
            let (bar, estimate) = (square(&part["bar"], n), square(&part["error_estimate"], n));
            for i in 0..n {
                for j in 0..n {
                    let (h, k) = (hessian[i * n + j], hessian[j * n + i]);
                    assert!(h == k, "{name} {scheme}: H[{i}][{j}] {h} against {k}");
                    let want = BAR.0 * estimate[i * n + j] + BAR.1;
                    let got = bar[i * n + j];
                    assert!(
                        (got - want).abs() <= 1e-15,
                        "{name} {scheme}: bar[{i}][{j}] {got:e}, not {want:e}"
                    );
                }
            }
        }
        let anchor = &reference["anchor"];
        assert_eq!(
            anchor.is_object(),
            !qd,
            "{name}: the one-root case is anchored"
        );
        if qd {
            continue;
        }
        for (key, miss) in anchor["same_energy"].as_object().unwrap() {
            let miss = miss.as_f64().unwrap();
            assert!(
                miss < SAME_ENERGY,
                "{name}: R0's {key} energy off by {miss:e}"
            );
        }
        for scheme in ["sc", "pc"] {
            let a = &anchor[scheme];
            let value = |key: &str| a[key].as_f64().unwrap();
            let miss = (value("analytic") - value("richardson")).abs();
            assert!(
                value("estimate") < ANCHOR_ESTIMATE,
                "{name} {scheme}: the anchor's estimate {:e}",
                value("estimate")
            );
            assert!(
                miss < value("bar"),
                "{name} {scheme}: g · d {miss:e} off the difference, bar {:e}",
                value("bar")
            );
        }
    }
}

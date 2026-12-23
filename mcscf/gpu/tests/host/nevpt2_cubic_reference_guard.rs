//! The guard of the NEVPT2 cubic's end-to-end references, one root and
//! QD, closed and open shell, `tests/data/nevpt2_cubic/directional.json` and its arrays, which
//! `tools/emit/nevpt2_cubic_reference.py` writes on a card
//! (`docs/nevpt2_cubic.md`, "The bars"). No device: it reads files.
//!
//! **The inputs still hash to the file's value**: FNV-1a (64-bit) over the
//! generator's bytes, then each case's orbital and aux basis files and its
//! `xyz` and `config` text, cases by name, the generator's own order. A
//! changed generator, basis document or case fails it, naming the command
//! that writes the references again; a case's config changed by one byte
//! is found.
//!
//! **Each case's reference is its differences' Richardson value, and they
//! settled**: `R(h) = (4 D(h) − D(2h)) / 3` to rounding, symmetric, the
//! ratio `|D(4h) − D(2h)| / |D(2h) − D(h)|` of the largest elements the
//! json's and within its window about 4; the bound its terms' sum; ε
//! at least the response tolerance's term, and at a PC state that and
//! the kept span's term together; a QD case's state the one
//! whose smallest gap to another is largest.

use std::path::{Path, PathBuf};

use fb_io::npy::{NpyArray, read_npy};
use serde_json::Value;

/// The checkout's root, where the hashed files' paths start.
fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("the crate is two levels under the root")
        .to_path_buf()
}

fn data(file: &str) -> PathBuf {
    root().join("mcscf/gpu/tests/data/nevpt2_cubic").join(file)
}

/// The committed reference.
fn reference() -> Value {
    let text = std::fs::read_to_string(data("directional.json"));
    serde_json::from_str(&text.expect("the reference")).unwrap()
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

/// The hashed inputs in the generator's order: its bytes, then per case
/// by name its two basis files, its `xyz` and its `config`.
fn inputs(reference: &Value) -> Vec<Vec<u8>> {
    let files = reference["inputs"]["files"].as_array().unwrap();
    let read =
        |i: usize| std::fs::read(root().join(files[i].as_str().unwrap())).expect("a hashed file");
    let cases = reference["cases"].as_object().unwrap();
    assert_eq!(
        files.len(),
        1 + 2 * cases.len(),
        "the generator and two bases a case"
    );
    let mut chunks = Vec::from([read(0)]);
    // serde_json's map is ordered by key, the generator's `sorted`.
    for (i, case) in cases.values().enumerate() {
        chunks.extend([read(1 + 2 * i), read(2 + 2 * i)]);
        chunks.extend(["xyz", "config"].map(|k| case[k].as_str().unwrap().as_bytes().to_vec()));
    }
    chunks
}

#[test]
fn the_generators_inputs_hash_to_the_references_value() {
    let reference = reference();
    assert_eq!(
        fnv1a64(inputs(&reference).iter().map(Vec::as_slice)),
        reference["inputs"]["hash"].as_str().unwrap(),
        "the NEVPT2 cubic's references were taken from other inputs; write them again: {}",
        reference["provenance"]["command"]
    );
}

#[test]
fn a_case_changed_by_one_byte_no_longer_hashes_to_the_references_value() {
    let reference = reference();
    let mut chunks = inputs(&reference);
    // The last case's config.
    chunks.last_mut().unwrap().push(b'\n');
    assert_ne!(
        fnv1a64(chunks.iter().map(Vec::as_slice)),
        reference["inputs"]["hash"].as_str().unwrap()
    );
}

#[test]
fn each_reference_is_its_settled_differences_richardson_value() {
    let reference = reference();
    let cases = reference["cases"].as_object().unwrap();
    assert_eq!(
        cases.keys().collect::<Vec<_>>(),
        [
            "doublet_pc",
            "doublet_sc",
            "pc",
            "qd_doublet_sc",
            "qd_dynamic_pc",
            "qd_dynamic_sc",
            "qd_equal_pc",
            "qd_equal_sc",
            "qd_unequal_pc",
            "qd_unequal_sc",
            "sc"
        ],
        "one root and a QD state at equal, unequal and dynamic weights, each contraction; \
         the doublet's one root and QD state"
    );
    for (name, case) in cases {
        let n = 3 * case["atoms"].as_array().unwrap().len();
        let npy = |file: String| -> NpyArray { read_npy(&data(&file)).expect("an array") };
        let r = npy(format!("directional_{name}.npy"));
        let d = npy(format!("directional_{name}_differences.npy"));
        assert_eq!(r.shape, [n, n], "{name}");
        assert_eq!(d.shape, [3, n, n], "{name}");
        // First axis fastest: D(2^k h)[y, z] at k + 3 (y + n z).
        let step = |k: usize, y: usize, z: usize| d.data[k + 3 * (y + n * z)];
        let (mut fine, mut coarse) = (0.0_f64, 0.0_f64);
        for z in 0..n {
            for y in 0..n {
                let richardson = (4.0 * step(0, y, z) - step(1, y, z)) / 3.0;
                let element = r.data[y + n * z];
                assert!(
                    (element - richardson).abs() <= 1e-14 * richardson.abs().max(1.0),
                    "{name}: R[{y}, {z}] {element} is not (4 D(h) - D(2h)) / 3 = {richardson}"
                );
                assert_eq!(element, r.data[z + n * y], "{name}: symmetric");
                fine = fine.max((step(1, y, z) - step(0, y, z)).abs());
                coarse = coarse.max((step(2, y, z) - step(1, y, z)).abs());
            }
        }
        let ratio = coarse / fine;
        let window = case["ratio_window"].as_array().unwrap();
        let (low, high) = (window[0].as_f64().unwrap(), window[1].as_f64().unwrap());
        assert!(
            (ratio - case["ratio"].as_f64().unwrap()).abs() <= 1e-12 * ratio,
            "{name}: the differences' ratio {ratio} is not the json's"
        );
        assert!(
            low < ratio && ratio < high,
            "{name}: ratio {ratio} outside ({low}, {high})"
        );
        let f = |key: &str| case[key].as_f64().unwrap_or(0.0);
        if case["contraction"] == "pc" {
            assert!(
                f("kept_repeatability") > 0.0 && f("epsilon") >= f("kept_repeatability"),
                "{name}: the kept span's term is in ε"
            );
        }
        // The response tolerance's 2 max ‖z^y‖ τ, τ the config's.
        assert!(
            f("epsilon_tolerance") > 0.0
                && f("epsilon") >= f("epsilon_tolerance") + f("kept_repeatability"),
            "{name}: the response tolerance's term is in ε"
        );
        let sum = f("truncation") + f("rounding");
        assert!(
            (f("bound") - sum).abs() <= 1e-15 * sum,
            "{name}: the bound {} is not its terms' sum {sum}",
            f("bound")
        );
        if let Some(state) = case.get("state") {
            let e: Vec<f64> = (case["eigenvalues"].as_array().unwrap().iter())
                .map(|x| x.as_f64().unwrap())
                .collect();
            let smallest = |p: usize| {
                (0..e.len())
                    .filter(|&q| q != p)
                    .map(|q| (e[p] - e[q]).abs())
                    .fold(f64::INFINITY, f64::min)
            };
            let rule = (0..e.len())
                .max_by(|&a, &b| smallest(a).total_cmp(&smallest(b)))
                .unwrap();
            assert_eq!(state.as_u64(), Some(rule as u64), "{name}: the state");
        }
    }
}

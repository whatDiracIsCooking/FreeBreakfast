//! The guard of the cubic's committed references, `tests/data/
//! cubic_reference.json` and its arrays, which
//! `tools/emit/rhf_cubic_reference.py` writes on a card and
//! `cubic_device.rs` loads (`docs/cubic.md`, "The bars"). No device: it
//! reads files.
//!
//! **The inputs still hash to the file's value**: FNV-1a (64-bit) over the
//! generator's bytes, then each case's orbital and aux basis files and its
//! `xyz` and `config` text, cases by name, the generator's own order. A
//! changed generator, basis document or case fails it, naming the command
//! that writes the references again.
//!
//! **Water's difference is a derivative of a symmetric Hessian along a
//! translation-free coordinate**, the one check of the difference that
//! needs no analytic cubic: its largest asymmetry between a Hessian index
//! and the differenced one under twice the json's `bound` (each element
//! within the bound of a symmetric tensor), and its largest sum over the
//! atoms on the differenced index under `n_atom` times it (translating the
//! molecule moves no Hessian). Its symmetry in the two Hessian indices is
//! exact by construction, each Hessian symmetrized before the difference.

use std::path::{Path, PathBuf};

use serde_json::Value;

/// The checkout's root, where the hashed files' paths start.
fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the crate is one level under the root")
        .to_path_buf()
}

/// The committed reference.
fn reference() -> Value {
    let path = root().join("steps/tests/data/cubic_reference.json");
    serde_json::from_str(&std::fs::read_to_string(&path).expect("the reference")).unwrap()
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

#[test]
fn the_fnv_hash_is_the_published_one() {
    // The published FNV-1a 64 test vectors.
    assert_eq!(fnv1a64([b"".as_slice()]), "cbf29ce484222325");
    assert_eq!(fnv1a64([b"a".as_slice()]), "af63dc4c8601ec8c");
    assert_eq!(fnv1a64([b"foo".as_slice(), b"bar"]), "85944171f73967e8");
}

#[test]
fn the_generators_inputs_hash_to_the_references_value() {
    let reference = reference();
    let inputs = &reference["inputs"];
    let files: Vec<Vec<u8>> = inputs["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| std::fs::read(root().join(f.as_str().unwrap())).expect("a hashed file"))
        .collect();
    let cases = reference["cases"].as_object().unwrap();
    assert_eq!(
        files.len(),
        1 + 2 * cases.len(),
        "the generator and two bases a case"
    );
    // serde_json's map is ordered by key, the generator's `sorted`.
    let mut chunks: Vec<&[u8]> = Vec::from([&files[0][..]]);
    for (i, case) in cases.values().enumerate() {
        chunks.extend([&files[1 + 2 * i][..], &files[2 + 2 * i][..]]);
        chunks.extend(["xyz", "config"].map(|k| case[k].as_str().unwrap().as_bytes()));
    }
    assert_eq!(
        fnv1a64(chunks),
        inputs["hash"].as_str().unwrap(),
        "the cubic's references were taken from other inputs; write them again: {}",
        reference["provenance"]["command"]
    );
}

#[test]
fn waters_difference_is_symmetric_and_sums_to_zero_within_its_bound() {
    let reference = reference();
    let case = &reference["cases"]["h2o"];
    let n_atom = case["atoms"].as_array().unwrap().len();
    let n = 3 * n_atom;
    let tensor = fb_io::npy::read_npy(&root().join("steps/tests/data/cubic_reference_h2o.npy"))
        .expect("water's tensor");
    assert_eq!(tensor.shape, [n, n, n]);
    // First axis fastest: E[x, y, z] at x + n (y + n z), x differenced.
    let e = |x: usize, y: usize, z: usize| tensor.data[x + n * (y + n * z)];
    let bound = case["bound"].as_f64().unwrap();
    let (mut asymmetry, mut sum_rule) = (0.0_f64, 0.0_f64);
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                assert_eq!(e(x, y, z), e(x, z, y), "symmetric in the Hessian's indices");
                asymmetry = asymmetry.max((e(x, y, z) - e(y, x, z)).abs());
            }
            for k in 0..3 {
                let sum: f64 = (0..n_atom).map(|a| e(3 * a + k, y, z)).sum();
                sum_rule = sum_rule.max(sum.abs());
            }
        }
    }
    assert!(
        asymmetry <= 2.0 * bound,
        "asymmetry {asymmetry:e} over twice the bound {bound:e}"
    );
    assert!(
        sum_rule <= n_atom as f64 * bound,
        "sum over the atoms {sum_rule:e} over n_atom times the bound {bound:e}"
    );
}

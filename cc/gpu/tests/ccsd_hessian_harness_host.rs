//! The guard of the DF-CCSD Hessian's first-order harness,
//! `tests/data/ccsd_hessian_harness.json` and its arrays, which
//! `tests/data/ccsd_hessian_harness_reference.py` writes and
//! `tests/common`'s `harness` loads (`docs/ccsd_hessian.md`, "The bars").
//! No device: it reads files.
//!
//! **The inputs still hash to the file's value**: FNV-1a (64-bit) over the
//! files the json's `inputs` lists, in its order, the generator first and
//! the fixtures' orbitals and MO store last. An edited generator, dense
//! script, basis document or fixture fails it, naming the command that
//! writes the harness again.
//!
//! **Each row loads at its shapes**: two coordinates, each block of B^x
//! and β^x the length of the row's committed MO store block, U^x, h^x and
//! F^x `n_mo²`, ξ^x and t^x `o v + o² v²` over the active orbitals; and
//! its found values under the json's bars, as the generator asserted.

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::use_debug,
    reason = "a test binary"
)]
#![expect(
    clippy::disallowed_macros,
    reason = "a test reads its fixture onto the plain heap: the harness allocates, not a step's body"
)]
#![expect(clippy::cast_possible_truncation, reason = "test sizes are literals")]

mod common;

use std::path::{Path, PathBuf};

use serde_json::Value;

/// The checkout's root, where the hashed files' paths start.
fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("the crate is two levels under the root")
        .to_path_buf()
}

/// The committed harness.
fn harness() -> Value {
    let path = root().join("cc/gpu/tests/data/ccsd_hessian_harness.json");
    serde_json::from_str(&std::fs::read_to_string(&path).expect("the harness")).unwrap()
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

/// The bytes of each file the harness's `inputs` lists, in its order.
fn inputs(harness: &Value) -> Vec<Vec<u8>> {
    (harness["inputs"]["files"].as_array().unwrap().iter())
        .map(|f| std::fs::read(root().join(f.as_str().unwrap())).expect("a hashed file"))
        .collect()
}

#[test]
fn the_harness_inputs_hash_to_its_value() {
    let harness = harness();
    assert_eq!(
        fnv1a64(inputs(&harness).iter().map(Vec::as_slice)),
        harness["inputs"]["hash"].as_str().unwrap(),
        "the harness was taken from other inputs; write it again: {}",
        harness["command"]
    );
}

#[test]
fn an_edited_generator_no_longer_hashes_to_the_harness_value() {
    let harness = harness();
    let mut files = inputs(&harness);
    assert!(
        harness["inputs"]["files"][0]
            .as_str()
            .unwrap()
            .ends_with("ccsd_hessian_harness_reference.py"),
        "the generator is hashed first"
    );
    files[0].push(b'\n');
    assert_ne!(
        fnv1a64(files.iter().map(Vec::as_slice)),
        harness["inputs"]["hash"].as_str().unwrap()
    );
}

#[test]
fn each_row_loads_at_its_shapes_and_under_its_bars() {
    let document = harness();
    let rows: Vec<&str> = (document["cases"].as_array().unwrap().iter())
        .map(|c| c["name"].as_str().unwrap())
        .collect();
    assert_eq!(rows, ["ccsd_h2o_ccpvdz", "ccsd_h2co_skew_ccpvdz"]);
    for row in rows {
        let (case, points) = common::harness(row);
        let n = |key: &str| case[key].as_u64().unwrap() as usize;
        let (n_mo, n_occ, o, v) = (n("n_mo"), n("n_occ"), n("n_act"), n("n_vir"));
        assert_eq!(n_occ - n("frozen"), o, "{row}");
        assert_eq!(n_occ + v, n_mo, "{row}");
        let (store, eps, _) = common::ccsd_store(row);
        assert_eq!(eps.len(), n_mo, "{row}: the fixture's orbitals");
        assert_eq!(points.len(), 2, "{row}: two coordinates");
        for p in &points {
            let x = p.coordinate;
            for (k, block) in ["oo", "vo", "vv"].iter().enumerate() {
                assert_eq!(p.b[k].len(), store[k].len(), "{row} {x}: B^x {block}");
                assert_eq!(p.beta[k].len(), store[k].len(), "{row} {x}: β^x {block}");
            }
            for (m, name) in [(&p.u, "U^x"), (&p.h, "h^x"), (&p.fock, "F^x")] {
                assert_eq!(m.len(), n_mo * n_mo, "{row} {x}: {name}");
            }
            assert_eq!(p.xi.len(), o * v + o * o * v * v, "{row} {x}: ξ^x");
            assert_eq!(p.t.len(), p.xi.len(), "{row} {x}: t^x");
        }
        for (key, bar) in document["bars"].as_object().unwrap() {
            let found = case["found"][key].as_f64().unwrap();
            assert!(
                found < bar.as_f64().unwrap(),
                "{row}: {key} {found:e} over {bar}"
            );
        }
    }
}

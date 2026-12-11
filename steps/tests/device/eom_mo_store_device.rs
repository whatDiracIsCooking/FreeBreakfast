//! The staleness guard of `fb-cc`'s committed EOM fixture (tier 4,
//! #3607): the MO store the chain builds at `fb-cc`'s
//! `tests/data/eom_ccsd_terms.json`'s frozen-core water orbitals, against
//! the blocks `eom_mo_store_reference.py` committed beside it, which
//! `fb-cc`'s EOM phase tests read in place of a chain.
//!
//! The run is the committed run directory `runs/h2o_ccpvdz` copied with
//! its orbitals and energies replaced by the JSON's, the SCF loaded, and
//! `[ccsd]`, which plans the store; its amplitudes are not read.
//!
//! **The bar, 1e-11 of each block's largest element**: the store is the
//! same transform of the same AO B over the same C as the generator's run,
//! each element `Σ_μν C_μp C_νq B_Q,μν`, whose sums the card may order
//! otherwise from run to run. Its rounding is ε times the sum of the
//! terms' magnitudes, `(Σ_μ |C_μp|)²` up to 200 here (a column's sum up to
//! 14), so a few 1e-13 at AO elements of order one: two runs of the
//! generator on an RTX 3080 differed by 2.2e-13 against a largest of
//! 0.42. A tree whose integrals, normalisation or store layout moved fails
//! it by orders, naming the command that
//! writes the blocks again.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own config, its run directory and its host arrays; it reads its results back, the harness waits"
)]

use crate::common;

use std::path::{Path, PathBuf};

use fb_core_gpu::budget::Backing;
use fb_steps::{Config, MoStoreStep, run};

/// A block's bar, of its largest element.
const BAR: f64 = 1e-11;
/// The command that writes the blocks again.
const REGENERATE: &str =
    "CUDA_VISIBLE_DEVICES=<k> uv run --frozen python cc/gpu/tests/data/eom_mo_store_reference.py";

/// `fb-cc`'s test data.
fn cc_data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../cc/gpu/tests/data")
}

/// The numbers of a nested JSON array, row-major.
fn flat(x: &serde_json::Value) -> Vec<f64> {
    match x {
        serde_json::Value::Array(items) => items.iter().flat_map(flat).collect(),
        v => vec![v.as_f64().expect("a number")],
    }
}

/// The chain's store at the JSON's orbitals against the committed blocks.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the store is a chain's, at orbitals no run directory holds.
fn the_committed_eom_mo_store_is_the_trees() {
    let text = std::fs::read_to_string(cc_data().join("eom_ccsd_terms.json")).unwrap();
    let all: serde_json::Value = serde_json::from_str(&text).unwrap();
    let case = (all["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == "h2o_ccpvdz_fc")
        .expect("the frozen-core water");
    let n = case["arrays"]["eps"]["shape"][0].as_u64().unwrap() as usize;
    let dir = common::fresh_output("eom_mo_store_input");
    std::fs::create_dir_all(&dir).unwrap();
    for entry in std::fs::read_dir(common::runs().join("h2o_ccpvdz")).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), dir.join(entry.file_name())).unwrap();
    }
    let c = flat(&case["arrays"]["c"]["values"]);
    fb_io::npy::write_npy_c(&dir.join("orbitals.npy"), &[n, n], &c).unwrap();
    let eps = flat(&case["arrays"]["eps"]["values"]);
    fb_io::npy::write_npy(&dir.join("orbital_energies.npy"), &[n], &eps).unwrap();
    let toml = std::fs::read_to_string(common::runs().join("h2o_ccpvdz.toml")).unwrap();
    let text = format!("input = \"{}\"\n{toml}[ccsd]\n", dir.display());
    let mut config = Config::parse(&text, &common::runs()).unwrap();
    config.output = None;
    config.options_mut::<fb_steps::ScfStep>().load = true;
    let ran = run(config, Backing::Real).expect("the chain runs");
    let out = ran.plan.output(MoStoreStep);
    for (name, got) in [("oo", out.oo()), ("vo", out.vo()), ("vv", out.vv())] {
        let path = cc_data().join(format!("eom_h2o_ccpvdz_fc_mo_store_{name}.npy"));
        let want = fb_io::npy::read_npy(&path)
            .unwrap_or_else(|e| panic!("{e}; write it with {REGENERATE}"))
            .data;
        assert_eq!(got.len(), want.len(), "{name}: its length");
        let largest = want.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let miss = (got.iter().zip(&want))
            .map(|(g, w)| (g - w).abs())
            .fold(0.0_f64, f64::max);
        println!("{name}: {miss:.1e} of a largest {largest:.3e}");
        assert!(
            miss <= BAR * largest,
            "{name}: the committed block is stale against the tree by {miss:e}; write it \
             again with {REGENERATE}"
        );
    }
}

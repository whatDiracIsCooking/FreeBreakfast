//! `fb_cc::ccsd::dress`'s first-order dress on a card (tier 4,
//! `docs/eom_ccsd.md`, "The bars"): the frozen-core water of
//! `data/eom_ccsd_terms.json` (`eom_ccsd_dense.py`), its four first-order
//! blocks' summaries and F̃ˣ against the dense script's at its probe
//! singles vector, 1e-12 relative.
//!
//! **The fixture.** The script's B is formed from the tree's own AO B and
//! the JSON's orbitals, `c` in the tree's AO normalisation: the committed
//! run directory `runs/h2o_ccpvdz` (the script's geometry and sets) is
//! copied with its orbitals and energies replaced by the JSON's, loaded,
//! and its `mo_store` is the store the dress phase reads, at the JSON's
//! t1 and ε. The run is the SCF loaded and the `[ccsd]` chain the store
//! belongs to; its amplitudes are not read.
//!
//! **The bar, 1e-10 relative**, the reference's own input error: the
//! script's B is PySCF's, which the tree's B meets to 1e-10 of B's
//! largest element (`chain_device.rs`, `waters_b_matches_pyscf`),
//! and each element of a block or of F̃ˣ is a sum of at most `n_mo`
//! products of B, whose own rounding is far under it. On a block's
//! 2-norm, on its probe within `1e-10 ‖x‖ ‖s‖` (`s` the probe's
//! `sin(k + 1)`, Cauchy–Schwarz on a difference of 1e-10 of the block's
//! norm), on its largest element within 1e-10 of its norm; on F̃ˣ's 2-norm
//! of the difference. The first-order arithmetic's own bars, against the
//! dressing's central difference and the host's commutator, are
//! `fb-cc`'s `tests/dress_device.rs`'.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own config, its run directory and its host arrays; it reads its results back, the harness waits"
)]

mod common;

use std::sync::Mutex;

use fb_cc::ccsd::dress::{DressPhase, Dressed};
use fb_core_gpu::budget::{Backing, Caps, Ledger};
use fb_core_gpu::device::{ForkStream, GpuResources};
use fb_steps::{Config, MoStoreStep, run};
use serde_json::Value;

/// The bar, relative.
const BAR: f64 = 1e-10;

/// The frozen-core water's case of `eom_ccsd_terms.json`.
fn case() -> Value {
    let text = std::fs::read_to_string(common::data("eom_ccsd_terms.json")).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    (all["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == "h2o_ccpvdz_fc")
        .expect("the frozen-core water")
        .clone()
}

/// A nested JSON array's numbers, row-major.
fn flat(x: &Value) -> Vec<f64> {
    match x {
        Value::Array(items) => items.iter().flat_map(flat).collect(),
        v => vec![v.as_f64().expect("a number")],
    }
}

/// The script's probe singles vector: `sin(1 + a + v i)` over `o × v`,
/// scaled with its symmetrized `cos` doubles partner to a unit 2-norm.
fn probe(o: usize, v: usize) -> Vec<f64> {
    let p1: Vec<f64> = (0..o * v).map(|k| (1.0 + k as f64).sin()).collect();
    let at = |i: usize, j: usize, a: usize, b: usize| (b + v * (a + v * (j + o * i))) as f64;
    let mut sq: f64 = p1.iter().map(|x| x * x).sum();
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let x = 0.5 * ((1.0 + at(i, j, a, b)).cos() + (1.0 + at(j, i, b, a)).cos());
                    sq += x * x;
                }
            }
        }
    }
    p1.iter().map(|x| x / sq.sqrt()).collect()
}

/// The MO store of the run directory with the JSON's orbitals and
/// energies in place of its own: `(oo, vo, vv)`.
fn store(case: &Value) -> [Vec<f64>; 3] {
    let n = case["arrays"]["eps"]["shape"][0].as_u64().unwrap() as usize;
    let dir = std::env::temp_dir().join(format!("eom_first_order_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let from = common::runs().join("h2o_ccpvdz");
    for entry in std::fs::read_dir(&from).unwrap() {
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
    config.resources.nan_fill = true;
    config.options_mut::<fb_steps::ScfStep>().load = true;
    let ran = run(config, Backing::Real).expect("the chain runs");
    let out = ran.plan.output(MoStoreStep);
    let blocks = [out.oo().to_vec(), out.vo().to_vec(), out.vv().to_vec()];
    std::fs::remove_dir_all(&dir).unwrap();
    blocks
}

/// The dense script's frozen-core water: B̃ˣ's blocks and F̃ˣ against the
/// JSON's at [`BAR`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_first_order_dress_matches_the_dense_scripts() {
    let _card = common::hold_the_card();
    let case = case();
    let (f, o, v) = (
        case["frozen"].as_u64().unwrap() as usize,
        case["n_act"].as_u64().unwrap() as usize,
        case["n_vir"].as_u64().unwrap() as usize,
    );
    let (q, n) = (case["n_aux"].as_u64().unwrap() as usize, f + o + v);
    let store = store(&case);
    let eps = flat(&case["arrays"]["eps"]["values"]);
    let t1 = flat(&case["arrays"]["t1"]["values"]);
    let r1 = probe(o, v);

    let phase = DressPhase::new(q, (f, o, v), usize::MAX).unwrap();
    let devices = vec![0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, devices, false);
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let lens = phase.host_lens();
    let store = [&store[0][..], &store[1][..], &store[2][..]];
    // The dress at t1, for F̃, then the first-order dress along r1.
    let mut ends = Vec::new();
    for along in [None, Some(&r1[..])] {
        let mut host: Vec<Vec<f64>> = lens.iter().map(|&l| vec![f64::NAN; l]).collect();
        {
            let [oo, vo, ov, vv, shares] = &mut host[..] else {
                unreachable!()
            };
            let out = Mutex::new(Dressed {
                oo,
                vo,
                ov,
                vv,
                shares,
            });
            let mut scratch = budget.device::<f64>(0, phase.device_len());
            let staging = budget.pinned::<f64>(0, phase.staging_len());
            let held = gpu.lock().unwrap();
            let ring = ForkStream::new(0);
            match along {
                None => phase.run_share(
                    (0, 1),
                    &held,
                    &ring,
                    staging,
                    store,
                    &t1,
                    &mut scratch,
                    &out,
                    None,
                ),
                Some(r1) => phase.run_first_order_share(
                    (0, 1),
                    &held,
                    &ring,
                    staging,
                    store,
                    (&t1, r1),
                    &mut scratch,
                    &out,
                    None,
                ),
            }
            .unwrap();
        }
        ends.push(host);
    }
    let mut fock = vec![f64::NAN; n * n];
    phase.fock(&eps, &t1, &ends[0][4], &mut fock);
    let mut fock_x = vec![f64::NAN; n * n];
    phase.first_order_fock(&fock, &r1, &ends[1][4], &mut fock_x);

    // Each slab is aux-fastest; the script's blocks are (Q, p, q).
    let first = &case["arrays"]["at_probes"]["first_order"];
    let mut worst = 0.0f64;
    for (name, slab, (rows, cols), layout) in [
        ("oo", &ends[1][0], (o, o), 0),
        ("vo", &ends[1][1], (v, o), 0),
        ("vv", &ends[1][3], (v, v), 1),
    ] {
        // (Q, p, q) row-major from the slab: oo's (k, i) at Q + n_aux (k +
        // o i), vo's (a, i) at Q + n_aux (a + v i), vv's (a, c) at Q +
        // n_aux (c + v a).
        let mut block = vec![0.0; q * rows * cols];
        for aux in 0..q {
            for p in 0..rows {
                for r in 0..cols {
                    let at = if layout == 0 {
                        aux + q * (p + rows * r)
                    } else {
                        aux + q * (r + cols * p)
                    };
                    block[(aux * rows + p) * cols + r] = slab[at];
                }
            }
        }
        let norm = block.iter().map(|x| x * x).sum::<f64>().sqrt();
        let largest = block.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
        let sines = (0..block.len()).map(|k| (1.0 + k as f64).sin());
        let s_norm = sines.clone().map(|s| s * s).sum::<f64>().sqrt();
        let probe: f64 = sines.zip(&block).map(|(s, x)| s * x).sum();
        let want = &first[name];
        let (w_norm, w_largest, w_probe) = (
            want["norm"].as_f64().unwrap(),
            want["largest"].as_f64().unwrap(),
            want["probe"].as_f64().unwrap(),
        );
        let misses = [
            (norm - w_norm).abs() / w_norm,
            (largest - w_largest).abs() / w_norm,
            (probe - w_probe).abs() / (w_norm * s_norm),
        ];
        println!(
            "B̃ˣ_{name}: norm, largest, probe off by {:.1e} {:.1e} {:.1e} relative",
            misses[0], misses[1], misses[2]
        );
        worst = worst.max(misses.iter().fold(0.0, |m: f64, x| m.max(*x)));
    }
    let want = flat(&case["arrays"]["at_probes"]["fock_first_order"]["values"]);
    let diff: f64 = fock_x
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    let norm: f64 = want.iter().map(|b| b * b).sum();
    let miss = (diff / norm).sqrt();
    println!("F̃ˣ: {miss:.1e} relative");
    assert!(worst <= BAR, "the blocks: {worst:e}");
    assert!(miss <= BAR, "F̃ˣ: {miss:e}");
}

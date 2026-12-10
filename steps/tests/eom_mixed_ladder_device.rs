//! `fb_cc::ccsd::ladder`'s mixed walk on a card (tier 4,
//! `docs/eom_ccsd.md`, "The bars"): the frozen-core water of
//! `data/eom_ccsd_terms.json` (`eom_ccsd_dense.py`), the ladder's R1 term
//! of the right sigma, `Σ_cd t_ij^cd (ac|bd)ˣ` over the mixed tile of
//! B̃ˣ_vv and B̃_vv, against the dense script's `ladder mixed` at its probe
//! singles vector, 1e-10 relative.
//!
//! **The fixture**, `eom_first_order_device.rs`'s: the script's B is
//! formed from the tree's own AO B and the JSON's orbitals, the committed
//! run directory `runs/h2o_ccpvdz` copied with its orbitals and energies
//! replaced by the JSON's, and its `mo_store` the store the dress phase
//! reads; B̃_vv the dress at the JSON's t1, B̃ˣ_vv the first-order dress
//! along the probe, and t2 the JSON's.
//!
//! **The bar, 1e-10 relative**, the reference's own input error: the
//! script's B is PySCF's, which the tree's B meets to 1e-10 of B's
//! largest element (`chain_device.rs`, `waters_b_matches_pyscf`), and the
//! mixed term is bilinear in B̃ and B̃ˣ, each linear in B, so it carries
//! that error at first order; its own rounding, sums of `n_aux` and `v²`
//! products, is far under it. On the term's 2-norm, on its probe within
//! `1e-10 ‖σ‖ ‖s‖` (`s` the probe's `sin(k + 1)`, Cauchy–Schwarz), and on
//! its largest element within 1e-10 of its norm. The walk's own bars,
//! against the host's dense sum and twice the unmixed walk, are `fb-cc`'s
//! `tests/ladder_device.rs`'.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own config, its run directory and its host arrays; it reads its results back, the harness waits"
)]

mod common;

use std::sync::Mutex;

use fb_cc::ccsd::Vv;
use fb_cc::ccsd::dress::{DressPhase, Dressed};
use fb_cc::ccsd::ladder::LadderPhase;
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
    let dir = std::env::temp_dir().join(format!("eom_mixed_ladder_{}", std::process::id()));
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

/// The dense script's frozen-core water: the mixed walk's `Ω` against the
/// JSON's `ladder mixed` at [`BAR`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_mixed_ladder_matches_the_dense_scripts() {
    let _card = common::hold_the_card();
    let case = case();
    let (f, o, v) = (
        case["frozen"].as_u64().unwrap() as usize,
        case["n_act"].as_u64().unwrap() as usize,
        case["n_vir"].as_u64().unwrap() as usize,
    );
    let q = case["n_aux"].as_u64().unwrap() as usize;
    let store = store(&case);
    let t1 = flat(&case["arrays"]["t1"]["values"]);
    let t2 = flat(&case["arrays"]["t2"]);
    assert_eq!(t2.len(), o * o * v * v);
    let r1 = probe(o, v);

    let dress = DressPhase::new(q, (f, o, v), usize::MAX).unwrap();
    let devices = vec![0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, devices, false);
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let held = gpu.lock().unwrap();
    let ring = ForkStream::new(0);
    let store = [&store[0][..], &store[1][..], &store[2][..]];
    // B̃_vv at t1, then B̃ˣ_vv along r1.
    let mut slabs = Vec::new();
    for along in [None, Some(&r1[..])] {
        let mut host: Vec<Vec<f64>> = (dress.host_lens().iter())
            .map(|&l| vec![f64::NAN; l])
            .collect();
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
            let mut scratch = budget.device::<f64>(0, dress.device_len());
            let staging = budget.pinned::<f64>(0, dress.staging_len());
            let (share, scratch) = ((0, 1), &mut scratch);
            match along {
                None => dress.run_share(
                    share, &held, &ring, staging, store, &t1, scratch, &out, None,
                ),
                Some(r1) => dress.run_first_order_share(
                    share,
                    &held,
                    &ring,
                    staging,
                    store,
                    (&t1, r1),
                    scratch,
                    &out,
                    None,
                ),
            }
            .unwrap();
        }
        slabs.push(host.swap_remove(3));
    }

    // The mixed walk, both slabs resident, on one GPU.
    let phase = LadderPhase::new(2 * q, o, v, usize::MAX).unwrap();
    let mut d_t2 = budget.device::<f64>(0, t2.len());
    let mut staged = budget.pinned::<f64>(0, t2.len());
    staged.copy_from_slice(&t2);
    drop(
        held.stream()
            .upload(&mut d_t2, staged)
            .unwrap()
            .sync()
            .unwrap(),
    );
    let mut slices = vec![f64::NAN; phase.slices_len()];
    let mut dealt = phase.deal(1, &mut slices);
    let mut scratch = budget.device::<f64>(0, phase.device_len());
    let staging = budget.pinned::<f64>(0, phase.staging_len());
    let landing = budget.pinned::<f64>(0, phase.landing_len());
    let slabs = [Vv::Host(&slabs[1]), Vv::Host(&slabs[0])];
    let ends = (phase.run_mixed_share(
        (0, 1),
        &held,
        &ring,
        staging,
        landing,
        slabs,
        &d_t2,
        &mut scratch,
        &mut dealt[0],
    ))
    .unwrap();
    drop((ends, dealt));
    let mut omega = vec![f64::NAN; o * o * v * v];
    phase.gather(&slices, &mut omega);

    let want = &case["arrays"]["at_probes"]["right"]["ladder mixed"];
    let norm = omega.iter().map(|x| x * x).sum::<f64>().sqrt();
    let largest = omega.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
    let sines = (0..omega.len()).map(|k| (1.0 + k as f64).sin());
    let s_norm = sines.clone().map(|s| s * s).sum::<f64>().sqrt();
    let at_probe: f64 = sines.zip(&omega).map(|(s, x)| s * x).sum();
    let (w_norm, w_largest, w_probe) = (
        want["norm"].as_f64().unwrap(),
        want["largest"].as_f64().unwrap(),
        want["probe"].as_f64().unwrap(),
    );
    let misses = [
        (norm - w_norm).abs() / w_norm,
        (largest - w_largest).abs() / w_norm,
        (at_probe - w_probe).abs() / (w_norm * s_norm),
    ];
    println!(
        "ladder mixed: norm, largest, probe off by {:.1e} {:.1e} {:.1e} relative",
        misses[0], misses[1], misses[2]
    );
    let worst = misses.iter().fold(0.0, |m: f64, x| m.max(*x));
    assert!(worst <= BAR, "the mixed ladder: {worst:e}");
}

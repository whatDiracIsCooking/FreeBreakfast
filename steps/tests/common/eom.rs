//! The EOM-CCSD phases' fixture (`docs/eom_ccsd.md`, "The bars"): the
//! frozen-core water of `data/eom_ccsd_terms.json` (`eom_ccsd_dense.py`),
//! its arrays, the script's probe vectors, the MO store of the committed
//! run directory `runs/h2o_ccpvdz` at the JSON's orbitals, the dress
//! phase's ends at the JSON's t1 and along a singles vector, and an
//! array's misses against the JSON's summary of it.
//!
//! The script's B is formed from the tree's own AO B and the JSON's
//! orbitals, `c` in the tree's AO normalisation: the run directory is
//! copied with its orbitals and energies replaced by the JSON's, loaded,
//! and its `mo_store` is the store the dress phase reads. The run is the
//! SCF loaded and the `[ccsd]` chain the store belongs to; its amplitudes
//! are not read.

#![allow(
    dead_code,
    reason = "each test binary uses its own part of the fixture"
)]

use std::sync::Mutex;

use fb_cc::ccsd::dress::{DressPhase, Dressed};
use fb_core_gpu::budget::{Backing, Budget};
use fb_core_gpu::device::{ForkStream, GpuResources};
use fb_steps::{Config, MoStoreStep, run};
use serde_json::Value;

/// The frozen-core water's case of `eom_ccsd_terms.json`.
pub fn case() -> Value {
    let text = std::fs::read_to_string(super::data("eom_ccsd_terms.json")).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    (all["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == "h2o_ccpvdz_fc")
        .expect("the frozen-core water")
        .clone()
}

/// The case's `(n_frz, n_act, n_vir, n_aux)`.
pub fn dims(case: &Value) -> (usize, usize, usize, usize) {
    let n = |key: &str| case[key].as_u64().unwrap() as usize;
    (n("frozen"), n("n_act"), n("n_vir"), n("n_aux"))
}

/// A nested JSON array's numbers, row-major.
pub fn flat(x: &Value) -> Vec<f64> {
    match x {
        Value::Array(items) => items.iter().flat_map(flat).collect(),
        v => vec![v.as_f64().expect("a number")],
    }
}

/// The script's right probe pair: `R1_ia = sin(1 + a + v i)` over `o ×
/// v` and `R2 = ½ (g + g swapped)`, `g_ijab = cos(1 + b + v (a + v (j +
/// o i)))`, "swapped" exchanging (i, a) with (j, b), scaled together to a
/// unit 2-norm.
pub fn probes(o: usize, v: usize) -> (Vec<f64>, Vec<f64>) {
    let p1: Vec<f64> = (0..o * v).map(|k| (1.0 + k as f64).sin()).collect();
    let at = |i: usize, j: usize, a: usize, b: usize| b + v * (a + v * (j + o * i));
    let mut p2 = vec![0.0; o * o * v * v];
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let g = |k: usize| (1.0 + k as f64).cos();
                    p2[at(i, j, a, b)] = 0.5 * (g(at(i, j, a, b)) + g(at(j, i, b, a)));
                }
            }
        }
    }
    let norm = p1.iter().chain(&p2).map(|x| x * x).sum::<f64>().sqrt();
    (
        p1.iter().map(|x| x / norm).collect(),
        p2.iter().map(|x| x / norm).collect(),
    )
}

/// The MO store of the run directory with the JSON's orbitals and
/// energies in place of its own: `(oo, vo, vv)`. `name` names the
/// scratch copy of the run directory.
pub fn store(case: &Value, name: &str) -> [Vec<f64>; 3] {
    let n = case["arrays"]["eps"]["shape"][0].as_u64().unwrap() as usize;
    let dir = std::env::temp_dir().join(format!("{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let from = super::runs().join("h2o_ccpvdz");
    for entry in std::fs::read_dir(&from).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), dir.join(entry.file_name())).unwrap();
    }
    let c = flat(&case["arrays"]["c"]["values"]);
    fb_io::npy::write_npy_c(&dir.join("orbitals.npy"), &[n, n], &c).unwrap();
    let eps = flat(&case["arrays"]["eps"]["values"]);
    fb_io::npy::write_npy(&dir.join("orbital_energies.npy"), &[n], &eps).unwrap();
    let toml = std::fs::read_to_string(super::runs().join("h2o_ccpvdz.toml")).unwrap();
    let text = format!("input = \"{}\"\n{toml}[ccsd]\n", dir.display());
    let mut config = Config::parse(&text, &super::runs()).unwrap();
    config.output = None;
    config.resources.nan_fill = true;
    config.options_mut::<fb_steps::ScfStep>().load = true;
    let ran = run(config, Backing::Real).expect("the chain runs");
    let out = ran.plan.output(MoStoreStep);
    let blocks = [out.oo().to_vec(), out.vo().to_vec(), out.vv().to_vec()];
    std::fs::remove_dir_all(&dir).unwrap();
    blocks
}

/// The dress phase's host ends, `[oo, vo, ov, vv, shares]` in
/// [`Dressed`]'s layouts, on GPU 0 in one share: the dress at `t1`, or
/// with `along` the first-order dress along that singles vector.
pub fn dress(
    phase: &DressPhase,
    (budget, gpu, ring): (&Budget<'_>, &GpuResources, &ForkStream),
    store: [&[f64]; 3],
    t1: &[f64],
    along: Option<&[f64]>,
) -> Vec<Vec<f64>> {
    let mut host: Vec<Vec<f64>> = (phase.host_lens().iter())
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
        let mut scratch = budget.device::<f64>(0, phase.device_len());
        let staging = budget.pinned::<f64>(0, phase.staging_len());
        let (share, scratch) = ((0, 1), &mut scratch);
        match along {
            None => phase.run_share(share, gpu, ring, staging, store, t1, scratch, &out, None),
            Some(r1) => phase.run_first_order_share(
                share,
                gpu,
                ring,
                staging,
                store,
                (t1, r1),
                scratch,
                &out,
                None,
            ),
        }
        .unwrap();
    }
    host
}

/// `x`'s misses against the script's summary `want` of it, each relative
/// to the summary's norm: of its 2-norm; of its largest magnitude; and of
/// its probe, its row-major contraction with `sin(k + 1)`, over the
/// probe's own norm too (Cauchy–Schwarz on a difference of that size).
pub fn misses(x: &[f64], want: &Value) -> [f64; 3] {
    let norm = x.iter().map(|y| y * y).sum::<f64>().sqrt();
    let largest = x.iter().fold(0.0, |m: f64, y| m.max(y.abs()));
    let sines = (0..x.len()).map(|k| (1.0 + k as f64).sin());
    let s_norm = sines.clone().map(|s| s * s).sum::<f64>().sqrt();
    let probe: f64 = sines.zip(x).map(|(s, y)| s * y).sum();
    let (w_norm, w_largest, w_probe) = (
        want["norm"].as_f64().unwrap(),
        want["largest"].as_f64().unwrap(),
        want["probe"].as_f64().unwrap(),
    );
    [
        (norm - w_norm).abs() / w_norm,
        (largest - w_largest).abs() / w_norm,
        (probe - w_probe).abs() / (w_norm * s_norm),
    ]
}

//! The whole gradient against PySCF's `df.grad.rhf`, term by term: the
//! `df_rhf` section of `tests/data/gradient.json`, the references the C++
//! `df_rhf` was held to, copied from `cpp-final:test/gtest/data/gradient/gradient.json`
//! (`cpp-final:test/gtest/df_rhf_gradient_gpu.cpp`).
//! Each case's DF-RHF runs through `fb-steps` to 1e-12 Eh and a commutator
//! of 1e-10, then every term and the total are held to 1e-8 hartree/bohr,
//! and the total's sum over atoms below 1e-9, the C++ test's bars. The
//! split terms are checked again at the narrowest batches, each as wide as
//! the widest aux shell, so B and Γ go through the card in many batches:
//! in one room of each buffer, and in two (`two_rooms`).

use std::path::{Path, PathBuf};

use fb_core::constants::BOHR_PER_ANGSTROM;
use fb_core_gpu::budget::Backing;
use fb_steps::{ScfStep, run};
use serde_json::Value;

fn references() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/gradient.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The case's geometry as an xyz file, Angstrom, in a directory of its own.
fn xyz(case: &Value) -> PathBuf {
    let name = case["name"].as_str().unwrap();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::create_dir_all(&dir).unwrap();
    let atoms = case["atoms"].as_array().unwrap();
    let mut text = format!("{}\n{name}\n", atoms.len());
    for a in atoms {
        let c: Vec<f64> = a["coord"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() / BOHR_PER_ANGSTROM)
            .collect();
        text += &format!(
            "{} {:.17e} {:.17e} {:.17e}\n",
            a["symbol"].as_str().unwrap(),
            c[0],
            c[1],
            c[2]
        );
    }
    let path = dir.join("molecule.xyz");
    std::fs::write(&path, text).unwrap();
    path
}

fn rows(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect()
}

fn check(name: &str) {
    let all = references();
    let case = all["df_rhf"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"));
    let config = fb_rhf_gradient::config(
        &xyz(case),
        case["basis"].as_str().unwrap(),
        case["aux_basis"].as_str().unwrap(),
        case["charge"].as_i64().unwrap() as i32,
    )
    .unwrap();
    let r = run(config, Backing::Real).unwrap();
    let de = {
        let scf = r.plan.output(ScfStep);
        assert!(scf.converged());
        scf.energy() - case["energy"].as_f64().unwrap()
    };
    let converged = fb_rhf_gradient::gradient::Converged::take(r).unwrap();
    let (g, t) = fb_rhf_gradient::gradient::df_rhf_gradient(&converged, true).unwrap();
    // The fused pass, one ssgeri3 over Γᴶ + Γᴷ: only the sum and the total.
    let (fused, _) = fb_rhf_gradient::gradient::df_rhf_gradient(&converged, false).unwrap();
    // The narrowest batches, a cap of 1 raised to the widest aux shell's
    // functions: B and Γ through the card in many batches, in one room of
    // each buffer and in two.
    let (shells, ts) =
        fb_rhf_gradient::gradient::df_rhf_gradient_batched(&converged, true, Some(1), false)
            .unwrap();
    assert!(ts.batches > 10, "{} batches", ts.batches);
    let (rooms, _) =
        fb_rhf_gradient::gradient::df_rhf_gradient_batched(&converged, true, Some(1), true)
            .unwrap();
    let terms = case["terms"].clone();
    let mut report = format!("{name}: E - E_pyscf = {de:.2e}");
    let mut worst_all: f64 = 0.0;
    for (key, got) in [
        ("kinetic", &g.kinetic),
        ("potential", &g.potential),
        ("overlap", &g.overlap),
        ("coulomb", g.coulomb.as_ref().unwrap()),
        ("exchange", g.exchange.as_ref().unwrap()),
        ("nuclear_repulsion", &g.nuclear_repulsion),
        ("total", &g.total),
        ("total (fused)", &fused.total),
        ("coulomb (per shell)", shells.coulomb.as_ref().unwrap()),
        ("exchange (per shell)", shells.exchange.as_ref().unwrap()),
        ("total (per shell)", &shells.total),
        ("coulomb (two rooms)", rooms.coulomb.as_ref().unwrap()),
        ("exchange (two rooms)", rooms.exchange.as_ref().unwrap()),
        ("total (two rooms)", &rooms.total),
    ] {
        let want = if key.starts_with("total") {
            rows(&case["total"])
        } else {
            rows(&terms[key.split(' ').next().unwrap()])
        };
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        report += &format!(", {key} {worst:.1e}");
        worst_all = worst_all.max(worst);
    }
    let n_atom = g.total.len() / 3;
    let drift = (0..3)
        .map(|k| (0..n_atom).map(|a| g.total[3 * a + k]).sum::<f64>().abs())
        .fold(0.0, f64::max);
    println!(
        "{report}; sum over atoms {drift:.1e}; {} batches at the narrowest; host {:.3} s, device {:.3} s, metric {:.3} s",
        ts.batches,
        t.host_one_electron.as_secs_f64(),
        t.device.as_secs_f64(),
        t.host_metric.as_secs_f64()
    );
    assert!(worst_all < 1e-8, "{report}");
    assert!(
        drift < 1e-9,
        "{name}: the total sums to {drift:e} over atoms"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn h2o_ccpvdz() {
    check("h2o_ccpvdz");
}

#[test]
#[ignore = "needs a GPU"]
fn nh4_ccpvdz() {
    check("nh4_ccpvdz");
}

#[test]
#[ignore = "needs a GPU"]
fn h2o_distorted_ccpvdz() {
    check("h2o_distorted_ccpvdz");
}

#[test]
#[ignore = "needs a GPU"]
fn h2o_ccpvtz() {
    check("h2o_ccpvtz");
}

#[test]
#[ignore = "needs a GPU"]
fn h2o_ccpvdz_accd() {
    check("h2o_ccpvdz_accd");
}

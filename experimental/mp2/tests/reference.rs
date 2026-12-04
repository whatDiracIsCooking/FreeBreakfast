//! The DF-MP2 energy against PySCF's `mp.dfmp2.DFMP2` over the SCF's own
//! fit, `steps/tests/data/mp2.json` (`mp2_reference.py` beside it). Each case's
//! DF-RHF runs through `fb-steps` to 1e-12 Eh and a commutator of 1e-10;
//! the SCF energy and E_os, E_ss and their sum are held to 1e-9 Eh. MP2 is
//! not stationary in the orbitals, so its error is first order in theirs,
//! which a 1e-10 commutator puts near 1e-10 Eh; the bar is ten times that.
//! Water is checked again with every device phase cut narrow: transform
//! batches of 7 aux rows, energy blocks of 2 occupied orbitals, with B_ia
//! resident and streamed.

use std::path::{Path, PathBuf};

use fb_core::constants::BOHR_PER_ANGSTROM;
use fb_core_gpu::budget::Backing;
use fb_mp2::{Shape, config, df_mp2};
use fb_steps::run;
use serde_json::Value;

/// The bar on every energy, hartree.
const BAR: f64 = 1e-9;

fn case(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../steps/tests/data/mp2.json");
    let all: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    all["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"))
        .clone()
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

fn check(name: &str, shape: Shape) {
    let case = case(name);
    let config = config(
        &xyz(&case),
        case["basis"].as_str().unwrap(),
        case["aux_basis"].as_str().unwrap(),
        case["charge"].as_i64().unwrap() as i32,
        None,
    )
    .unwrap();
    let r = df_mp2(
        run(config, Backing::Real).unwrap(),
        case["frozen"].as_u64().unwrap() as usize,
        &shape,
    )
    .unwrap();
    assert_eq!(
        r.naux as u64,
        case["naux"].as_u64().unwrap(),
        "{name}: naux"
    );
    let e = r.correlation;
    for (what, got, want) in [
        ("E_scf", r.scf, &case["scf_energy"]),
        ("E_os", e.opposite_spin, &case["e_os"]),
        ("E_ss", e.same_spin, &case["e_ss"]),
        ("E_corr", e.total(), &case["e_corr"]),
    ] {
        let want = want.as_f64().unwrap();
        println!(
            "{name} {what}: {got:.12} against {want:.12}, {:.1e}",
            got - want
        );
        assert!(
            (got - want).abs() < BAR,
            "{name} {what}: {got} against {want}"
        );
    }
    println!(
        "{name}: {} transform batches, {} block pairs of {} ({})",
        r.transform.pieces,
        r.energy.pieces,
        r.energy.width,
        if r.energy.resident {
            "resident"
        } else {
            "streamed"
        }
    );
}

#[test]
#[ignore = "needs a GPU"]
fn h2o_ccpvdz() {
    check("h2o_ccpvdz", Shape::default());
}

#[test]
#[ignore = "needs a GPU"]
fn h2o_ccpvdz_frozen_core() {
    check("h2o_ccpvdz_fc", Shape::default());
}

#[test]
#[ignore = "needs a GPU"]
fn nh4_ccpvdz() {
    check("nh4_ccpvdz", Shape::default());
}

#[test]
#[ignore = "needs a GPU"]
fn co_ccpvtz_frozen_core() {
    check("co_ccpvtz", Shape::default());
}

#[test]
#[ignore = "needs a GPU"]
fn h2o_ccpvdz_narrow_resident() {
    let shape = Shape {
        aux_rows: Some(7),
        occ_block: Some(2),
        streamed: false,
    };
    check("h2o_ccpvdz", shape);
}

#[test]
#[ignore = "needs a GPU"]
fn h2o_ccpvdz_narrow_streamed() {
    let shape = Shape {
        aux_rows: Some(7),
        occ_block: Some(2),
        streamed: true,
    };
    check("h2o_ccpvdz", shape);
}

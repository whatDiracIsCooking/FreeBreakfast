//! The DF-MP2 gradient's generated references, read with no device (tier
//! 3): `tests/data/mp2_gradient.json` and its `.npy` files, PySCF's
//! central differences and one-particle densities over the SCF's own fit,
//! written by `mp2_gradient_reference.py` beside them, whose docstring
//! says what each number and array is. No test recomputes a finite
//! difference; this one holds the file to what its readers rely on, per
//! case:
//!
//! - The generator's energies at `mp2.json`'s geometry of the case
//!   (`energy_reference`) within 1e-9 Eh of `mp2.json`'s, that file's bar
//!   (`docs/mp2.md`, "The bars"), and where the gradient's geometry is
//!   that one (carbon monoxide), the central energies too. Water and
//!   ammonium are differentiated at skew geometries of their own, where
//!   symmetry forces no component to zero.
//! - The two plain central differences, at 1e-3 and 2e-3 bohr, within
//!   2e-6 hartree/bohr of each other, their second-order truncation
//!   (`TRUNCATION_BAR`), and the gap's ratios over the file's four-step
//!   scan within 0.1 of 4, a pure h² term's: a difference's noise, some
//!   2e-10, against the scan's smallest gap, ammonium's 2.7e-8, moves a
//!   ratio by 0.03.
//! - The Richardson gradient's sum over atoms under 1e-8 hartree/bohr an
//!   axis: the energy's noise, 1e-12 Eh over the step, times the atom
//!   count.
//! - Each density file and the orbitals' square, `nao × nao`.

use std::path::{Path, PathBuf};

use serde_json::Value;

/// fb-mp2's `mp2.json`, the DF-MP2 energy's PySCF references, from this
/// test's data (a steps test reads a method crate's data, never the
/// reverse).
const MP2: &str = "../../../mp2/gpu/tests/data/mp2.json";

/// `mp2.json`'s bar on an energy, Eh.
const ENERGY_BAR: f64 = 1e-9;
/// The plain differences' agreement, hartree/bohr. Central differences at
/// h₁ = 1e-3 and h₂ = 2e-3 bohr part by their second-order truncation,
/// (h₂² − h₁²)/6 · f‴ = 5e-7 bohr² · f‴, and the bar is that at a third
/// derivative of 4 Eh/bohr³. The cases measure 0.89 (water), 0.21
/// (ammonium) and 2.12 (carbon monoxide's triple bond), each case's
/// `truncation.third_derivative`.
const TRUNCATION_BAR: f64 = 2e-6;
/// The Richardson gradient's sum over atoms, hartree/bohr an axis.
const SUM_BAR: f64 = 1e-8;
/// The energies a case carries.
const ENERGIES: [&str; 4] = ["scf_energy", "e_os", "e_ss", "e_corr"];

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

/// The cases of `file`, a reference document beside this test's data.
fn cases(file: &str) -> Vec<Value> {
    let text = std::fs::read_to_string(data().join(file)).unwrap();
    let document: Value = serde_json::from_str(&text).unwrap();
    document["cases"].as_array().unwrap().clone()
}

/// `value`'s rows of three, an `n_atom × 3` array.
fn rows(value: &Value) -> Vec<[f64; 3]> {
    let rows = value.as_array().unwrap().iter();
    rows.map(|row| std::array::from_fn(|k| row[k].as_f64().unwrap()))
        .collect()
}

/// The largest difference of `ENERGIES` between `ours` and `theirs`.
fn energy_gap(ours: &Value, theirs: &Value) -> f64 {
    let gap = |key: &&str| (ours[*key].as_f64().unwrap() - theirs[*key].as_f64().unwrap()).abs();
    ENERGIES.iter().map(gap).fold(0.0, f64::max)
}

#[test]
fn the_gradient_references_hold_their_bars() {
    let energy = cases(MP2);
    let gradient = cases("mp2_gradient.json");
    let names: Vec<_> = gradient
        .iter()
        .map(|c| c["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        ["h2o_ccpvdz", "h2o_ccpvdz_fc", "nh4_ccpvdz", "co_ccpvtz"]
    );
    for case in &gradient {
        let name = case["name"].as_str().unwrap();
        let theirs = energy.iter().find(|c| c["name"] == case["name"]).unwrap();
        for key in ["basis", "aux_basis", "charge", "frozen", "naux"] {
            assert_eq!(case[key], theirs[key], "{name}: {key}");
        }

        // The generator at mp2.json's geometry gives mp2.json's energies.
        let tie = &case["energy_reference"];
        assert_eq!(tie["atoms"], theirs["atoms"], "{name}: mp2.json's geometry");
        let gap = energy_gap(tie, theirs);
        println!("{name}: energies at mp2.json's geometry apart by {gap:.1e} Eh");
        assert!(gap < ENERGY_BAR, "{name}: {gap:e} Eh");
        if case["atoms"] == theirs["atoms"] {
            let gap = energy_gap(case, theirs);
            assert!(gap < ENERGY_BAR, "{name}: central energies, {gap:e} Eh");
        }

        // The plain differences agree to their truncation.
        let n_atom = case["atoms"].as_array().unwrap().len();
        let (fine, coarse) = (rows(&case["gradient_h1"]), rows(&case["gradient_h2"]));
        let combined = rows(&case["gradient"]);
        assert!(fine.len() == n_atom && coarse.len() == n_atom && combined.len() == n_atom);
        let mut apart = 0.0_f64;
        let mut sum = [0.0_f64; 3];
        for atom in 0..n_atom {
            for k in 0..3 {
                apart = apart.max((fine[atom][k] - coarse[atom][k]).abs());
                sum[k] += combined[atom][k];
                let richardson = (4.0 * fine[atom][k] - coarse[atom][k]) / 3.0;
                assert!(
                    (combined[atom][k] - richardson).abs() < 1e-15,
                    "{name}: Richardson"
                );
            }
        }
        println!("{name}: plain differences apart by {apart:.2e}, the sum over atoms {sum:?}");
        assert!(
            apart < TRUNCATION_BAR,
            "{name}: plain differences {apart:e} apart"
        );
        // The gap is the h² term: over the scan's doubled steps it grows by 4.
        for ratio in case["truncation"]["ratios"].as_array().unwrap() {
            let ratio = ratio.as_f64().unwrap();
            assert!((ratio - 4.0).abs() < 0.1, "{name}: gap ratio {ratio}");
        }
        for (k, s) in sum.iter().enumerate() {
            assert!(s.abs() < SUM_BAR, "{name}: axis {k} sums to {s:e}");
        }

        // The densities and the orbitals are there, nao × nao.
        let nao = usize::try_from(case["nao"].as_u64().unwrap()).unwrap();
        for key in ["c", "unrelaxed", "relaxed"] {
            let file = data().join(case[key].as_str().unwrap());
            let shape = fb_io::npy::read_npy_shape(&file).unwrap();
            assert_eq!(shape, [nao, nao], "{name}: {key}");
        }
    }
}

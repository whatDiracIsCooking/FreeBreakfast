//! The DF-CCSD gradient's generated references, read with no device (tier
//! 3): `fb-cc`'s `tests/data/ccsd_gradient.json`, PySCF's central differences of the
//! DF-RHF + CCSD energy over the SCF's own fit, its Λ norms and its
//! unrelaxed one-particle density, written by `ccsd_gradient_reference.py`
//! beside it, whose docstring says what each number is. No test recomputes
//! a finite difference; this one holds the file to what its readers rely
//! on, per case of `ccsd.json`'s four, at that file's geometries:
//!
//! - The central energy within 1e-9 Eh of `ccsd.json`'s, that file's bar
//!   (`ccsd_reference_host.rs`), so the differences are of the energy the
//!   step's cases meet.
//! - The two plain central differences, at 1e-3 and 2e-3 bohr, within
//!   2e-6 hartree/bohr of each other, their second-order truncation
//!   (`docs/mp2_gradient.md`, "The bars").
//! - The Richardson gradient's sum over atoms under 1e-8 hartree/bohr an
//!   axis: the energy's noise, 1e-12 Eh over the step, times the atom
//!   count.
//! - The density, `nao × nao` and symmetric.

use std::path::{Path, PathBuf};

use serde_json::Value;

/// `ccsd.json`'s bar on an energy, Eh.
const ENERGY_BAR: f64 = 1e-9;
/// The plain differences' agreement, hartree/bohr. Central differences at
/// h₁ = 1e-3 and h₂ = 2e-3 bohr part by their second-order truncation,
/// (h₂² − h₁²)/6 · f‴ = 5e-7 bohr² · f‴, and the bar is that at a third
/// derivative of 4 Eh/bohr³, the DF-MP2 gradient's; each case's
/// `third_derivative` is what it measures.
const TRUNCATION_BAR: f64 = 2e-6;
/// The Richardson gradient's sum over atoms, hartree/bohr an axis.
const SUM_BAR: f64 = 1e-8;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

/// The cases of `file`, a reference document beside this test's data.
fn cases(file: &str) -> Vec<Value> {
    let text = std::fs::read_to_string(data().join(file)).unwrap();
    let document: Value = serde_json::from_str(&text).unwrap();
    document["cases"].as_array().unwrap().clone()
}

/// `value`'s rows of `n` numbers.
fn rows<const N: usize>(value: &Value) -> Vec<[f64; N]> {
    let rows = value.as_array().unwrap().iter();
    rows.map(|row| std::array::from_fn(|k| row[k].as_f64().unwrap()))
        .collect()
}

#[test]
fn the_ccsd_gradient_references_hold_their_bars() {
    let energy = cases("../../../cc/gpu/tests/data/ccsd.json");
    let gradient = cases("../../../cc/gpu/tests/data/ccsd_gradient.json");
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
        for key in [
            "atoms",
            "basis",
            "aux_basis",
            "charge",
            "frozen",
            "nao",
            "naux",
            "nocc",
            "nvir",
        ] {
            assert_eq!(case[key], theirs[key], "{name}: {key}");
        }

        // The central energy is ccsd.json's.
        let total = |c: &Value| c["e_total"].as_f64().unwrap();
        let gap = (total(case) - total(theirs)).abs();
        println!("{name}: central energy {gap:.1e} Eh from ccsd.json");
        assert!(gap < ENERGY_BAR, "{name}: central energy {gap:e} Eh");

        // The plain differences agree to their truncation, and the
        // Richardson gradient is their combination and sums to zero.
        let n_atom = case["atoms"].as_array().unwrap().len();
        let (fine, coarse) = (
            rows::<3>(&case["gradient_h1"]),
            rows::<3>(&case["gradient_h2"]),
        );
        let combined = rows::<3>(&case["gradient"]);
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
        for (k, s) in sum.iter().enumerate() {
            assert!(s.abs() < SUM_BAR, "{name}: axis {k} sums to {s:e}");
        }

        // The unrelaxed density is there, nao × nao and symmetric.
        let nao = usize::try_from(case["nao"].as_u64().unwrap()).unwrap();
        let density = case["unrelaxed"].as_array().unwrap();
        assert_eq!(density.len(), nao, "{name}: density rows");
        let element = |m: usize, n: usize| density[m][n].as_f64().unwrap();
        for (m, row) in density.iter().enumerate() {
            assert_eq!(row.as_array().unwrap().len(), nao, "{name}");
            for n in 0..m {
                assert!(
                    (element(m, n) - element(n, m)).abs() < 1e-12,
                    "{name}: density ({m}, {n}) not symmetric"
                );
            }
        }
    }
}

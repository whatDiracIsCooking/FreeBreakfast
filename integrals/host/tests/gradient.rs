//! The DF-RHF gradient's one-electron terms against PySCF's `df.grad.rhf`
//! over the same documents and geometry, the `df_rhf` cases of
//! `tests/data/gradient.json` (written by `tools/emit/gradient_reference.py`,
//! its provenance inside): H₂O, NH₄⁺ and a distorted H₂O in cc-pVDZ, H₂O in
//! cc-pVDZ with the acCD fit and in cc-pVTZ, and a skew ZnH₂ in cc-pVTZ, g
//! shells on the zinc. Each term at the tree's own converged DF-RHF
//! orbitals (`tests/data/orbitals_reference.py`, from fb-steps' run
//! directories): `Σ D dT`, `Σ D dV`, `−Σ W dS` and the nuclear repulsion's,
//! `D = 2 C_o C_oᵀ` and `W = 2 C_o ε_o C_oᵀ`. The two-electron terms are
//! fb-integrals' (`tests/gradient_device.rs`), the total fb-steps'.
//!
//! **The bar, one run, the C++ `df_rhf` test's.** Every component of each
//! term within 1e-8 hartree/bohr of PySCF's, set by the SCF's tolerance: a
//! term is not stationary in the orbitals, so it moves at first order in
//! their residual, a commutator of 1e-10 through derivative integrals of a
//! few hartree/bohr, and the two integral codes agree to about 1e-12.
//!
//! **The guard.** Before the terms, `Cᵀ S C = 1` in the tree's overlap
//! within 1e-10 of the identity's elements, the generator's own check: a
//! tree whose normalization or AO order moved fails it, naming the command
//! that writes the arrays again. Their Roothaan residual in the tree's own
//! two-electron integrals is fb-integrals' guard.

use std::path::PathBuf;

use fb_basis::BasisSet;
use fb_basis::molecule::{Molecule, nuclear_repulsion_gradient};
use fb_core::primitives::lower_index;
use fb_integrals_host::s_overlap::overlap;
use fb_integrals_host::s_overlap_gradient::overlap_gradient;
use fb_integrals_host::t_kinetic_gradient::kinetic_gradient;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_gradient::potential_en_gradient;
use serde_json::Value;

/// The bar on each component of a term, hartree/bohr.
const TERM_BAR: f64 = 1e-8;
/// The guard's bar on `Cᵀ S C − 1`.
const ORTHONORMAL_BAR: f64 = 1e-10;
/// The command that writes the committed orbitals again.
const REGENERATE: &str = "OMP_NUM_THREADS=6 uv run --frozen --group tools python \
                          integrals/host/tests/data/orbitals_reference.py";

/// `file` of this crate's `tests/data/`.
fn data(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file)
}

/// The case `name` of `gradient.json`'s `df_rhf`.
fn case(name: &str) -> Value {
    let json: Value =
        serde_json::from_str(&std::fs::read_to_string(data("gradient.json")).unwrap()).unwrap();
    json["df_rhf"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("{name} is in the reference"))
        .clone()
}

/// An `n_atom × 3` reference, its rows in turn.
fn rows(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect()
}

/// The committed array `<stem>_<key>.npy` of `shape`.
fn read(stem: &str, key: &str, shape: &[usize]) -> Vec<f64> {
    let mut out = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_into(&data(&format!("{stem}_{key}.npy")), shape, &mut out)
        .unwrap_or_else(|e| panic!("{e}; write it again with {REGENERATE}"));
    out
}

/// The case's molecule, from its committed geometry, and its basis.
fn system(case: &Value) -> (Molecule, BasisSet) {
    let name = case["name"].as_str().unwrap();
    let charge = case["charge"].as_i64().unwrap() as i32;
    let m = fb_io::xyz::read_xyz(&data(&format!("{name}.xyz")), charge, 1).unwrap();
    let basis = fb_io::basis::resolve_basis(case["basis"].as_str().unwrap())
        .unwrap()
        .primitive_normalized()
        .place(&m)
        .unwrap();
    (m, basis)
}

/// `Σ_i w_i c_i c_iᵀ` over the first `o` columns of the `n × n` C.
fn weighted(n: usize, c: &[f64], w: &[f64]) -> Vec<f64> {
    (0..n * n)
        .map(|at| {
            let (a, b) = (at % n, at / n);
            w.iter()
                .enumerate()
                .map(|(i, w)| w * c[a + n * i] * c[b + n * i])
                .sum()
        })
        .collect()
}

/// The largest `|(Cᵀ S C − 1)_ij|`, S a packed lower triangle.
fn orthonormality(n: usize, c: &[f64], s: &[f64]) -> f64 {
    let sc: Vec<f64> = (0..n * n)
        .map(|at| {
            let (a, j) = (at % n, at / n);
            (0..n)
                .map(|b| s[lower_index(a.max(b), a.min(b))] * c[b + n * j])
                .sum()
        })
        .collect();
    let mut worst = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let v: f64 = (0..n).map(|a| c[a + n * i] * sc[a + n * j]).sum();
            let one = if i == j { 1.0 } else { 0.0 };
            worst = worst.max((v - one).abs());
        }
    }
    worst
}

/// `name`'s four one-electron terms against PySCF's within [`TERM_BAR`],
/// after the guard.
fn check(name: &str) {
    let case = case(name);
    let (m, basis) = system(&case);
    let n = basis.nao_sphe() as usize;
    assert_eq!(n, case["nao"].as_u64().unwrap() as usize, "{name}: nao");
    let o = case["electrons"].as_u64().unwrap() as usize / 2;
    let c = read(name, "c", &[n, n]);
    let eps = read(name, "epsilon", &[n]);
    let guard = orthonormality(n, &c, &overlap(&basis));
    assert!(
        guard <= ORTHONORMAL_BAR,
        "{name}: Cᵀ S C − 1 = {guard:e}: the committed orbitals are stale; write them again \
         with {REGENERATE}"
    );
    let d = weighted(n, &c, &vec![2.0; o]);
    let w = weighted(n, &c, &eps[..o].iter().map(|e| 2.0 * e).collect::<Vec<_>>());
    let overlap: Vec<f64> = overlap_gradient(&basis, &w).iter().map(|x| -x).collect();
    let held = [
        ("kinetic", kinetic_gradient(&basis, &d)),
        (
            "potential",
            potential_en_gradient(&basis, &point_charges(&m), &d),
        ),
        ("overlap", overlap),
        ("nuclear_repulsion", nuclear_repulsion_gradient(&m)),
    ];
    let mut report = format!("{name}: Cᵀ S C − 1 {guard:.1e}");
    let mut worst_all = 0.0_f64;
    for (key, got) in &held {
        let want = rows(&case["terms"][key]);
        assert_eq!(got.len(), want.len(), "{name} {key}: n_atom × 3");
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        report += &format!(", {key} {worst:.1e}");
        worst_all = worst_all.max(worst);
    }
    println!("{report}");
    assert!(worst_all <= TERM_BAR, "{report}");
}

/// Water in cc-pVDZ.
#[test]
fn water_in_cc_pvdz_matches_pyscf() {
    check("h2o_ccpvdz");
}

/// The ammonium cation in cc-pVDZ: a charge, five atoms.
#[test]
fn ammonium_in_cc_pvdz_matches_pyscf() {
    check("nh4_ccpvdz");
}

/// A distorted water in cc-pVDZ: no symmetry to hide a sign.
#[test]
fn distorted_water_in_cc_pvdz_matches_pyscf() {
    check("h2o_distorted_ccpvdz");
}

/// Water in cc-pVDZ, the orbitals of its acCD fit.
#[test]
fn water_over_cc_pvdz_accd_matches_pyscf() {
    check("h2o_ccpvdz_accd");
}

/// Water in cc-pVTZ: f orbital shells.
#[test]
fn water_in_cc_pvtz_matches_pyscf() {
    check("h2o_ccpvtz");
}

/// A skew ZnH₂ in cc-pVTZ: g orbital shells on the zinc.
#[test]
fn zinc_hydride_in_cc_pvtz_matches_pyscf() {
    check("znh2_ccpvtz_accd");
}

//! `fb_mcscf::solve` over a restricted space (tier 4,
//! [`Spans::restricted`](fb_mcscf::solve::Spans::restricted)) on
//! `rasscf_df.json`'s ammonia (`tools/emit/rasscf_reference.py`),
//! 6-31G over cc-pVDZ-JKFIT, three core orbitals, one hole and one
//! electron, 73 pairs with the active–active ones across the subspaces
//! among them, each from the SCF's orbitals the fixture carries:
//!
//! - `nh3_cation_631g_ras112`, the cation's doublet over DF-ROHF, `ras =
//!   [1, 1, 2]`.
//! - `nh3_str2_631g_ras121`, the state-specific singlet over `ras = [1, 2,
//!   1]`, two N–H bonds stretched.
//! - `nh3_str2_631g_ras121_sa2`, two singlets over the same space and
//!   geometry at [0.5, 0.5], and the same average started from its
//!   minimum's orbitals.
//!
//! Each root's energy is held to the fixture's minimum at 1e-8 hartree
//! at `conv_tol_grad` 1e-9 (`docs/rasscf.md`, "The bars"), first order in
//! ‖g‖ over the relaxed Hessian's least eigenvalue (the fixture's guard);
//! the singlets' minima are those every converged start of a
//! uniqueness check reaches within 1e-7.
//!
//! Each run's ‖g‖ over every pair is rebuilt from scratch over the
//! returned orbitals, canonicalized, and CI under `conv_tol_grad`, the
//! energy with it, and each root's ⟨S²⟩ is the sector's (`solve_device.rs`'
//! checks). The iteration count is printed, not gated.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own fixture reads; the harness waits"
)]

use fb_basis::molecule::Molecule;
use fb_mcscf::ras::Spec;

use crate::solve_device::{Case, check_case, data, fast_tests, floats};

/// A row-major `{shape, values}` matrix of the fixture, column-major.
fn column_major(v: &serde_json::Value) -> Vec<f64> {
    let shape: Vec<usize> = (v["shape"].as_array().expect("a shape").iter())
        .map(|d| d.as_u64().expect("an extent") as usize)
        .collect();
    let values = floats(&v["values"]);
    let (rows, columns) = (shape[0], shape[1]);
    let mut out = vec![0.0; rows * columns];
    for i in 0..rows {
        for j in 0..columns {
            out[i + rows * j] = values[i * columns + j];
        }
    }
    out
}

/// The entry `name` of `rasscf_df.json`.
fn entry(name: &str) -> serde_json::Value {
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data().join("rasscf_df.json")).expect("the fixture"),
    )
    .expect("the fixture");
    (doc["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == name)
        .expect("the case")
        .clone()
}

/// The atoms of the entry `entry`: its own rows, or its geometry's file.
fn molecule(entry: &serde_json::Value) -> Molecule {
    let charge = entry["charge"].as_i64().expect("a charge") as i32;
    let multiplicity = entry["multiplicity"].as_i64().expect("a multiplicity") as i32;
    let xyz = match entry["xyz"].as_str() {
        Some(file) => std::fs::read_to_string(data().join(file)).expect("the geometry"),
        None => {
            let rows: Vec<String> = (entry["atoms"].as_array().expect("atoms").iter())
                .map(|a| {
                    let a = a.as_array().expect("an atom");
                    let at = |k: usize| a[k].as_f64().expect("a coordinate");
                    format!(
                        "{} {} {} {}",
                        a[0].as_str().expect("a symbol"),
                        at(1),
                        at(2),
                        at(3)
                    )
                })
                .collect();
            format!("{}\n\n{}\n", rows.len(), rows.join("\n"))
        }
    };
    fb_io::xyz::parse_xyz(&xyz, charge, multiplicity).expect("the atoms")
}

/// The molecule of the case `name` of `rasscf_df.json` and its SCF's
/// orbitals, in the SCF's order.
pub(crate) fn start(name: &str) -> (Molecule, Vec<f64>) {
    let entry = &entry(name);
    (molecule(entry), column_major(&entry["c"]))
}

/// The case `name` of `rasscf_df.json`: its spec, the SCF's orbitals it
/// starts from, and the minimum's energies.
pub(crate) fn case(name: &str) -> Case {
    let entry = &entry(name);
    assert_eq!(entry["aux_basis"], "cc-pvdz-jkfit");
    let size = |key: &str| entry[key].as_u64().expect("a size") as usize;
    let sizes = |key: &str| -> Vec<usize> {
        (entry[key].as_array().expect("sizes").iter())
            .map(|s| s.as_u64().expect("a size") as usize)
            .collect()
    };
    let molecule = molecule(entry);
    let nelec = sizes("nelec");
    let ras = sizes("ras");
    let electrons = (nelec[0], nelec[1]);
    let spec = Spec::new(
        [ras[0], ras[1], ras[2]],
        electrons,
        (0, Some(size("max_holes"))),
        Some(size("max_electrons")),
    )
    .expect("the spec");
    let minimum = &entry["minimum"];
    Case {
        molecule,
        basis: entry["basis"].as_str().expect("a basis").to_owned(),
        weights: floats(&entry["weights"]),
        dynamic: None,
        energies: Some((
            minimum["energy"].as_f64().expect("the energy"),
            (minimum["roots"].as_array().expect("roots").iter())
                .map(|r| r["energy"].as_f64().expect("an energy"))
                .collect(),
        )),
        c: column_major(&entry["c"]),
        n_mo: size("nmo"),
        n_core: size("ncore"),
        n_act: size("ncas"),
        electrons,
        ras: Some(spec),
        hold_ras1: false,
    }
}

/// The state-specific singlet over `ras = [1, 2, 1]`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_ammonia_singlet_reaches_its_minimum() {
    let name = "nh3_str2_631g_ras121";
    check_case(name, case(name), None);
}

/// Two singlets over `ras = [1, 2, 1]` at [0.5, 0.5].
///
/// Slow (`docs/testing.md`, "Slow cases"): 24 macro iterations from the
/// SCF's orbitals, 2.1 s on the GH200;
/// `the_ammonia_two_root_average_holds_its_minimum` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_ammonia_two_root_average_reaches_its_minimum() {
    if fast_tests() {
        return;
    }
    let name = "nh3_str2_631g_ras121_sa2";
    check_case(name, case(name), None);
}

/// The same average started from the fixture's minimum's orbitals, the
/// CI solved afresh there: the module doc's bar a root, at no cost of the
/// route from the SCF's orbitals, which the slow case above takes.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_ammonia_two_root_average_holds_its_minimum() {
    let name = "nh3_str2_631g_ras121_sa2";
    let mut start = case(name);
    start.c = column_major(&entry(name)["minimum"]["c"]);
    check_case(name, start, None);
}

/// The cation's doublet over `ras = [1, 1, 2]`, from its DF-ROHF.
///
/// Slow (`docs/testing.md`, "Slow cases"): a RAS solve;
/// `the_ammonia_singlet_reaches_its_minimum` is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_ammonia_cation_doublet_reaches_its_minimum() {
    if fast_tests() {
        return;
    }
    let name = "nh3_cation_631g_ras112";
    check_case(name, case(name), None);
}

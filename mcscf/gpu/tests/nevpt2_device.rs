//! The state-specific NEVPT2 of `fb_mcscf::nevpt2::state` (tier 4) over
//! a reference solved in the test from committed orbitals
//! (`nevpt2_reference/`, no SCF in the plan): `nevpt2/`'s
//! `n2_ccpvdz_cas44_casscf_df` (N₂ at 1.1 Å in cc-pVDZ, CAS(4,4) over its
//! DF-CASSCF) and `n2_ccpvdz_cas44_df` (the same space over its DF-RHF, a
//! CASCI), both from `scf.json`'s `n2_ccpvdz`, the tree's own DF-RHF;
//! and `nevpt2_df_frozen_core.json`'s water and formaldehyde SA2, from
//! `casscf_start.json`'s starts. PySCF's SC and block2's PC over
//! cc-pVDZ-JKFIT and the tree's basis JSON, each class and the total
//! against the goldens. Converted from `fb-steps`' `nevpt2_device.rs`
//! (#3606), which keeps one chain run a reference and the file's round
//! trip.
//!
//! **The bar, by analysis, one run** (`docs/nevpt2.md`, "The bars"):
//! **1e-7 hartree** a class and the total. NEVPT2 is linear in the
//! reference's error, in its CI and in its orbitals, where the CASSCF
//! energy is quadratic: at `conv_tol_grad = 1e-9` the orbitals are off the
//! golden's (polished to ‖g‖ < 1e-10) by about ‖g‖ over the orbital
//! Hessian's least eigenvalue, ~1e-8 here, and the CI, solved to a
//! residual scaled to it, by as little; each moves a class energy by that
//! times an O(0.1) derivative, ~1e-9, under the goldens' own 1e-7
//! agreement with the fitted reference. The reference's energy itself is
//! held to the golden's at 1e-8, `casscf_device.rs`'s bar. Over the CASCI
//! the orbitals are the committed DF-RHF's: converged to a commutator of
//! 1e-10, they are off the converged RHF's by that over the HOMO–LUMO gap,
//! ~1e-10, and the CI is solved to the CASCI's 1e-12 relative residual, so
//! a class moves by ~1e-11, the CASCI energy held at the same 1e-8.
//!
//! **SC's Srs on N₂ is not a number at that bar.** N₂'s degenerate π
//! virtuals are split arbitrarily by the canonicalization (by `syevd`
//! over a Fock whose rounding moves from run to run), where the golden's
//! are split by irrep. PC is invariant to the split (each class's pencil
//! is congruent under it), and so is every SC class but Srs, which is
//! contracted per virtual pair: it moves with the split, 2.6e-8 to 7.4e-8
//! hartree over seven runs on an A6000, with the irrep split at the end of
//! its range. So on N₂ SC's Srs and total are not held, and SC is held
//! whole, every class and the total at 1e-7, on water (C₂ᵥ, no degenerate
//! orbital), PC beside it.
//!
//! **The frozen core**: each frozen variant runs over the unfrozen one's
//! reference, the same bits in the same plan; Sr and Srs, which carry no
//! core index, are the unfrozen run's at 1e-12 hartree: the same
//! arithmetic over the same correlated frame but the core's slices, which
//! neither reads.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

mod common;
mod nevpt2_reference;

use nevpt2_reference::{Answer, Ask, Reference, System, Variant, json, npy};

/// A class energy's and a total's bar, hartree.
const BAR: f64 = 1e-7;
/// The reference's energy against the golden's, hartree
/// (`casscf_device.rs`'s).
const CASSCF_BAR: f64 = 1e-8;
/// Sr and Srs under a frozen core against the unfrozen run's.
const FROZEN_BAR: f64 = 1e-12;
/// The case over the DF-CASSCF.
const CASE: &str = "n2_ccpvdz_cas44_casscf_df";
/// The case over the DF-RHF's orbitals, a CASCI.
const CASCI_CASE: &str = "n2_ccpvdz_cas44_df";
/// SC and PC, unfrozen.
const BOTH: [Variant; 2] = [
    Variant {
        pc: false,
        frozen: 0,
    },
    Variant {
        pc: true,
        frozen: 0,
    },
];

/// N₂'s run over case `name`'s reference at `variants`; its reference's
/// energy the golden's at [`CASSCF_BAR`].
fn n2(name: &str, variants: &[Variant]) -> Answer {
    let cases = json("nevpt2/nevpt2_cases.json");
    let case = &cases["cases"][name];
    assert_eq!(case["aux_basis"], "cc-pVDZ-JKFIT");
    assert_eq!(
        (case["ncore"].as_u64(), case["ncas"].as_u64()),
        (Some(5), Some(4))
    );
    let reference = match name {
        CASCI_CASE => Reference::Casci,
        _ => Reference::Casscf {
            roots: 1,
            weights: vec![1.0],
            beta: None,
        },
    };
    let answer = nevpt2_reference::run(Ask {
        system: System::scf("n2_ccpvdz", (4, 4)),
        reference,
        variants: variants.to_vec(),
        qd: false,
    });
    let want = case["e_casci"].as_f64().unwrap();
    let miss = (answer.energies[0] - want).abs();
    println!(
        "{name}: E_reference {:.12}, |dE| {miss:.1e}",
        answer.energies[0]
    );
    assert!(miss <= CASSCF_BAR, "{name}'s reference: |dE| = {miss:e}");
    answer
}

/// Case `name`'s answer `got` at `contraction` against `classes` and
/// `total`, the goldens' arrays, every class but `skip` (the module doc's
/// Srs), and the total where none is skipped.
fn reaches_the_goldens(
    name: &str,
    contraction: &str,
    got: &nevpt2_reference::Got,
    (classes, total): (&str, &str),
    skip: Option<usize>,
) {
    let dir = format!("nevpt2/{name}");
    let want = npy(&dir, classes);
    for (k, (g, w)) in got.classes[..8].iter().zip(&want).enumerate() {
        let miss = (g - w).abs();
        println!("{contraction} class {k}: {g:.12} against {w:.12}, |d| {miss:.1e}");
        if skip != Some(k) {
            assert!(miss <= BAR, "{contraction} class {k}: |d| = {miss:e}");
        }
    }
    let total = npy(&dir, total)[0];
    let miss = (got.correlation[0] - total).abs();
    println!("{contraction} total: |d| {miss:.1e}");
    if skip.is_none() {
        assert!(miss <= BAR, "{contraction} total: |d| = {miss:e}");
    }
}

/// SC: PySCF's class energies, every one but Srs (the module doc's).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn sc_over_the_casscf_is_pyscfs() {
    let answer = n2(CASE, &BOTH[..1]);
    let goldens = ("class_energies", "e_nevpt2_total");
    reaches_the_goldens(CASE, "sc", &answer.got[0], goldens, Some(5));
}

/// PC: block2's eight class energies and total.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn pc_over_the_casscf_is_block2s() {
    let answer = n2(CASE, &BOTH[1..]);
    let goldens = ("pc_class_energies", "e_pc_total");
    reaches_the_goldens(CASE, "pc", &answer.got[0], goldens, None);
}

/// Over a CASCI of the DF-RHF: SC's class energies, every one but Srs,
/// which the split of N₂'s degenerate π virtuals moves as over the CASSCF
/// (the module doc's), and PC's every class and total.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn over_the_casci_sc_is_pyscfs_and_pc_block2s() {
    let answer = n2(CASCI_CASE, &BOTH);
    let goldens = ("class_energies", "e_nevpt2_total");
    reaches_the_goldens(CASCI_CASE, "sc", &answer.got[0], goldens, Some(5));
    let goldens = ("pc_class_energies", "e_pc_total");
    reaches_the_goldens(CASCI_CASE, "pc", &answer.got[1], goldens, None);
}

/// `nevpt2_df_frozen_core.json`'s case `name`, its variants' frozen
/// counts, and its run at PC's or SC's walks over every variant: the
/// reference `casscf_start.json`'s start solved at `casscf_df.json`'s
/// weights, its
/// energies the document's at [`CASSCF_BAR`].
fn frozen_case(name: &str, pc: bool) -> (serde_json::Value, Answer) {
    let doc = json("nevpt2/nevpt2_df_frozen_core.json");
    let want = (doc["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .expect("the case")
        .clone();
    let variants: Vec<Variant> = (want["variants"].as_array().unwrap().iter())
        .map(|v| Variant {
            pc,
            frozen: v["n_frozen"].as_u64().unwrap() as usize,
        })
        .collect();
    assert_eq!(variants[0].frozen, 0, "the unfrozen variant first");
    let fixture = json("casscf_df.json");
    let case = (fixture["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .expect("the case's geometry and space");
    let weights: Vec<f64> = (case["weights"].as_array().unwrap().iter())
        .map(|w| w.as_f64().unwrap())
        .collect();
    let answer = nevpt2_reference::run(Ask {
        system: System::start(name),
        reference: Reference::Casscf {
            roots: weights.len(),
            weights,
            beta: None,
        },
        variants,
        qd: false,
    });
    for (r, e) in want["casscf_energies"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let miss = (answer.energies[r] - e.as_f64().unwrap()).abs();
        assert!(
            miss <= CASSCF_BAR,
            "{name}'s CASSCF root {r}: |dE| = {miss:e}"
        );
    }
    (want, answer)
}

/// Water's SC and PC, every class and the total against
/// `nevpt2_df_frozen_core.json`'s `h2o_ccpvdz` at `frozen_core` 0, over
/// `casscf_df.json`'s geometry and space; its CASSCF energy the
/// document's at 1e-8.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_sc_and_pc_are_pyscfs_and_block2s() {
    let number = |v: &serde_json::Value| v.as_f64().unwrap();
    for (pc, contraction, classes, key) in [
        (false, "sc", "classes", "e_corr"),
        (true, "pc", "pc_class_energies", "e_pc_total"),
    ] {
        let (want, answer) = frozen_case("h2o_ccpvdz", pc);
        let root = &want["variants"][0]["roots"][0];
        let got = &answer.got[0];
        for (k, class) in root[classes].as_array().unwrap().iter().enumerate() {
            let miss = (got.classes[k] - number(&class["energy"])).abs();
            println!("water {contraction} {}: |d| {miss:.1e}", class["name"]);
            assert!(miss <= BAR, "water {contraction} class {k}: |d| = {miss:e}");
        }
        let miss = (got.correlation[0] - number(&root[key])).abs();
        println!("water {contraction} total: |d| {miss:.1e}");
        assert!(miss <= BAR, "water {contraction} total: |d| = {miss:e}");
    }
}

/// The frozen-core document's case `name` at `contraction`: each variant
/// over one reference, each root's classes and total against the document
/// at 1e-7 hartree (its `classes` for SC, its `pc_class_energies` for
/// PC), and Sr and Srs the unfrozen variant's at [`FROZEN_BAR`].
fn frozen_core_case(name: &str, contraction: &str) {
    let number = |v: &serde_json::Value| v.as_f64().unwrap();
    let (classes, total) = match contraction {
        "sc" => ("classes", "e_corr"),
        _ => ("pc_class_energies", "e_pc_total"),
    };
    let (want, answer) = frozen_case(name, contraction == "pc");
    let unfrozen = &answer.got[0];
    let variants = want["variants"].as_array().unwrap();
    for (variant, got) in variants.iter().zip(&answer.got) {
        let frozen = &variant["frozen_core"];
        for (r, root) in variant["roots"].as_array().unwrap().iter().enumerate() {
            let at = &got.classes[8 * r..8 * (r + 1)];
            for (k, class) in root[classes].as_array().unwrap().iter().enumerate() {
                let miss = (at[k] - number(&class["energy"])).abs();
                println!(
                    "{name} {contraction} {frozen} root {r} {}: |d| {miss:.1e}",
                    class["name"]
                );
                assert!(
                    miss <= BAR,
                    "{name} {frozen} root {r} class {k}: |d| = {miss:e}"
                );
            }
            let miss = (got.correlation[r] - number(&root[total])).abs();
            assert!(
                miss <= BAR,
                "{name} {frozen} root {r} total: |d| = {miss:e}"
            );
            // Sr and Srs, Class::ALL's 0 and 5.
            for k in [0, 5] {
                let miss = (at[k] - unfrozen.classes[8 * r + k]).abs();
                assert!(
                    miss <= FROZEN_BAR,
                    "{name} {frozen} root {r} class {k}: |d| = {miss:e}"
                );
            }
        }
    }
}

/// Water's SC and PC, unfrozen and with its chemical core frozen
/// (`frozen_core = true`, the 1s).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_frozen_core_is_pyscfs_and_block2s() {
    for contraction in ["sc", "pc"] {
        frozen_core_case("h2o_ccpvdz", contraction);
    }
}

/// Formaldehyde's SA2 CASSCF, both roots, SC and PC, unfrozen, with its
/// chemical core frozen (`true`, two 1s) and with one orbital frozen.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn formaldehyde_frozen_core_is_pyscfs_and_block2s() {
    for contraction in ["sc", "pc"] {
        frozen_core_case("h2co_ccpvdz_sa2", contraction);
    }
}

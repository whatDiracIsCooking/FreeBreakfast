//! `fb_host_scf::uhf` (#5677), at converged points:
//!
//! - triplet methylene and the OH radical against PySCF's stable DF-UHF
//!   (`reference/uhf.py`), in vacuum and in seeded point charges through the
//!   hook: the energy to 1e-8 hartree and `⟨S²⟩` to 1e-6, `tests/rhf.rs`'
//!   bars for a second-order and a first-order quantity;
//! - every closed-shell molecule at a singlet against `rhf`: 1e-9 hartree,
//!   the same iterates up to rounding.

use std::time::Instant;

use fb_basis::molecule::Molecule;
use fb_host_scf::hook::{Embedding, Hook};
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::{Options, core_hamiltonian, rhf};
use fb_host_scf::uhf::{Uhf, uhf};
use fb_integrals_host::v_potential_en::PointCharge;
use serde_json::Value;

const ENERGY_BAR: f64 = 1e-8;
const SPIN_BAR: f64 = 1e-6;
const SINGLET_BAR: f64 = 1e-9;

fn run(test: &TestMolecule, hook: Option<&mut Hook<'_>>) -> Uhf {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let options = Options::default();
    uhf(&test.molecule, &basis, &aux, &core, hook, &options).unwrap()
}

fn check(name: &str, label: &str, scf: &Uhf, golden: &Value, seconds: f64) {
    let energy = (scf.energy - golden["energy"].as_f64().unwrap()).abs();
    let spin = (scf.s_squared - golden["s_squared"].as_f64().unwrap()).abs();
    println!(
        "{name:10} {label:8} E {:.12}  ΔE {energy:.2e}  <S²> {:.8}  Δ {spin:.2e}  {} builds \
         (PySCF's {})  {seconds:.3} s",
        scf.energy, scf.s_squared, scf.iterations, golden["cycles"]
    );
    assert!(energy <= ENERGY_BAR, "{name} {label}: E is {energy:e} off");
    assert!(spin <= SPIN_BAR, "{name} {label}: <S²> is {spin:e} off");
}

#[test]
fn the_open_shells_match_pyscf_in_vacuum_and_embedded() {
    for test in molecules::open_shell().unwrap() {
        let golden = molecules::read_json(&format!("uhf/{}.json", test.name)).unwrap();
        let start = Instant::now();
        let scf = run(&test, None);
        check(
            &test.name,
            "vacuum",
            &scf,
            &golden,
            start.elapsed().as_secs_f64(),
        );
        let unpaired = scf.alpha.occupied - scf.beta.occupied;
        assert_eq!(unpaired as i32 + 1, test.molecule.multiplicity());

        let golden = &golden["embedded"];
        let charges: Vec<PointCharge> = golden["charges"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| PointCharge {
                position: [0, 1, 2].map(|k| c["position"][k].as_f64().unwrap()),
                charge: c["charge"].as_f64().unwrap(),
            })
            .collect();
        let embedding = Embedding::new(&test.basis().unwrap(), &test.molecule, &charges);
        let start = Instant::now();
        let scf = run(&test, Some(&mut embedding.hook()));
        check(
            &test.name,
            "embedded",
            &scf,
            golden,
            start.elapsed().as_secs_f64(),
        );
    }
}

#[test]
fn a_closed_shell_singlet_is_the_rhf() {
    for test in molecules::all().unwrap() {
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let core = core_hamiltonian(&basis, &test.molecule);
        let options = Options::default();
        let restricted = rhf(&test.molecule, &basis, &aux, &core, None, &options).unwrap();
        let scf = run(&test, None);
        let error = (scf.energy - restricted.energy).abs();
        println!(
            "{:13} ΔE {error:.2e}  <S²> {:.1e}  {} builds (the RHF's {})",
            test.name, scf.s_squared, scf.iterations, restricted.iterations
        );
        assert!(error <= SINGLET_BAR, "{}: {error:e}", test.name);
    }
}

/// An electron count and a multiplicity of the wrong parity, or a
/// multiplicity past the electrons, is an error.
#[test]
fn an_impossible_multiplicity_is_refused() {
    let test = molecules::load("water").unwrap();
    for multiplicity in [0, 2, 13] {
        let molecule = Molecule::new(test.molecule.atoms().to_vec(), 0, multiplicity);
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let core = core_hamiltonian(&basis, &molecule);
        let error = uhf(&molecule, &basis, &aux, &core, None, &Options::default()).unwrap_err();
        assert!(error.to_string().contains("multiplicity"), "{error}");
    }
}

/// The exchange fraction is the closed-shell SCF's alone: another than 1 is
/// refused by name, not run at the whole exchange.
#[test]
fn an_exchange_fraction_is_refused() {
    let test = molecules::load("water").unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let options = Options {
        exchange: 0.2,
        ..Options::default()
    };
    let error = uhf(&test.molecule, &basis, &aux, &core, None, &options).unwrap_err();
    assert!(
        error.to_string().contains("exchange fraction of 0.2"),
        "{error}"
    );
}

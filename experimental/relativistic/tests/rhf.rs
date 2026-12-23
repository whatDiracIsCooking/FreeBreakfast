//! The closed-shell DF-RHF over this crate's core Hamiltonians (#5787), by
//! `experimental/host_scf`'s SCF: `T + V`, the molecular X2C, and the
//! atom-diagonal `AtomicX` and `Dlu`, on water, H2S and HBr in contracted
//! cc-pVDZ, against PySCF's `density_fit` over its own of each
//! (`reference/rhf.py`).
//!
//! The bars are `fb_host_scf::rhf`'s, at converged points: the energy
//! 1e-8 hartree, second order in either side's stopping commutator (1e-9 or
//! tighter); `D` 1e-6 of its largest element, first order in it. The core
//! Hamiltonians agree with PySCF's to 1e-13 of their largest element
//! (`tests/x2c.rs`, `tests/dlu.rs`), under both.
//!
//! Printed, not gated: the relativistic shift and the decouplings' energy
//! errors, beside those over the exact four-centre integrals that
//! `reference/x2c.py` and `reference/dlu.py` wrote.

mod common;

use fb_host_scf::rhf::core_hamiltonian;
use fb_relativistic::dlu::{Decoupling, dlu_core_hamiltonian};
use fb_relativistic::molecules::{self, Contraction};
use fb_relativistic::x2c::x2c_core_hamiltonian;

const MOLECULES: [&str; 3] = ["water", "h2s", "hbr"];
const ENERGY_BAR: f64 = 1e-8;
const DENSITY_BAR: f64 = 1e-6;

/// `max |got − want| / max |want|`.
fn relative_error(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let worst = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |m, (g, w)| m.max((g - w).abs()));
    worst / scale
}

#[test]
fn energies_and_densities_match_pyscf() {
    let c = molecules::light_speed().unwrap();
    let golden = molecules::read_json("rhf/summary.json").unwrap();
    let exact_x2c = molecules::read_json("x2c/summary.json").unwrap();
    let exact_dlu = molecules::read_json("dlu/summary.json").unwrap();
    for name in MOLECULES {
        let test = molecules::load(name).unwrap();
        let stamp = fb_io::basis::resolve_basis(&test.basis_name).unwrap();
        let basis = test.basis(Contraction::Contracted).unwrap();
        let decoupled = |d| dlu_core_hamiltonian(&stamp, &test.molecule, c, d).unwrap();
        let cores = [
            ("t_v", core_hamiltonian(&basis, &test.molecule)),
            (
                "x2c",
                x2c_core_hamiltonian(&stamp, &test.molecule, c).unwrap(),
            ),
            ("atomic_x", decoupled(Decoupling::AtomicX)),
            ("dlu", decoupled(Decoupling::Dlu)),
        ];
        let energies = cores.map(|(label, core)| {
            let scf = common::rhf(&test, &core);
            let want = golden[name][label]["energy"].as_f64().unwrap();
            let d = molecules::read_reference(&format!("rhf/{name}_{label}_d")).unwrap();
            let energy_error = (scf.energy - want).abs();
            let density_error = relative_error(&scf.density, &d.data);
            println!(
                "{name:5} {label:8} E {:.9}  ΔE {energy_error:.2e}  D {density_error:.2e}  {} builds",
                scf.energy, scf.iterations
            );
            assert!(
                energy_error <= ENERGY_BAR,
                "{name} {label}: the energy is {energy_error:e} hartree off"
            );
            assert!(
                density_error <= DENSITY_BAR,
                "{name} {label}: D is {density_error:e} of its largest element off"
            );
            scf.energy
        });
        let [plain, x2c, atomic_x, dlu] = energies;
        let exact = |summary: &serde_json::Value, key: &str| summary[name][key].as_f64().unwrap();
        println!(
            "{name:5} shift {:.6} (exact J, K {:.6})  AtomicX {:+.2e} ({:+.2e})  Dlu {:+.2e} ({:+.2e})",
            x2c - plain,
            exact(&exact_x2c, "rhf_energy_shift"),
            atomic_x - x2c,
            exact(&exact_dlu, "rhf_energy_atomic_x_minus_x2c"),
            dlu - x2c,
            exact(&exact_dlu, "rhf_energy_dlu_minus_x2c"),
        );
    }
}

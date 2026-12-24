//! The local orbitals of a CASSCF and its closed-shell part (#6319), from the
//! committed references:
//!
//! - **the reference energy**, `⟨0|H|0⟩` over this side's integrals, equals
//!   the golden's on every case: the density matrices, the Fock matrix and
//!   the fit are the generator's;
//! - **F⁰** is diagonal in the golden's inactive and in its virtual orbitals,
//!   which is how the generator chose them, and a reference whose orbitals
//!   are not converged is refused;
//! - **the PAOs** have no overlap with an active orbital, nor has an LMO;
//! - **the closed-shell CCSD at F⁰** equals the dense one at zero
//!   thresholds, and without active orbitals it is `dlpno_ccsd`.

use fb_dlpno_ccsd::energy::{converge, dlpno_ccsd};
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ic_mr_ccsd::goldens::{Reference, dense, load, names};
use fb_dlpno_ic_mr_ccsd::reference::Casscf;
use fb_dlpno_mp2::linalg::matmul;

/// `⟨0|H|0⟩` against the golden, hartree.
const ENERGY_BAR: f64 = 1e-8;

/// The PAOs' and the LMOs' overlap with the active orbitals.
const OVERLAP_BAR: f64 = 1e-12;

/// F⁰ between two inactive or two virtual orbitals of the golden, hartree:
/// ten times the orbital gradient the generator stops at.
const FOCK_BAR: f64 = 1e-7;

/// The closed-shell CCSD at zero thresholds against the dense one, hartree.
const CLOSED_BAR: f64 = 1e-8;

/// Without active orbitals, against `dlpno_ccsd`, hartree.
const CAS00_BAR: f64 = 1e-10;

fn cases() -> Vec<(Reference, Casscf)> {
    let made = |name: &String| {
        let golden = load(name).unwrap();
        let casscf = Casscf::new(&golden).unwrap();
        (golden, casscf)
    };
    names().unwrap().iter().map(made).collect()
}

/// `Xᵀ M Y`, each of `nao` rows.
fn between(x: &[f64], m: &[f64], y: &[f64], nao: usize) -> Vec<f64> {
    let (nx, ny) = (x.len() / nao, y.len() / nao);
    let my = matmul(m, (nao, nao), false, y, (nao, ny), false);
    matmul(x, (nao, nx), true, &my, (nao, ny), false)
}

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

#[test]
fn the_reference_energy_is_the_goldens() {
    for (golden, casscf) in cases() {
        let error = casscf.energy - golden.e_ref;
        println!("{:16} E_ref {error:.1e}", golden.molecule.name);
        assert!(
            error.abs() < ENERGY_BAR,
            "{}: {error:e}",
            golden.molecule.name
        );
    }
}

#[test]
fn the_fock_matrix_is_diagonal_in_the_goldens_classes() {
    for (golden, casscf) in cases() {
        let name = &golden.molecule.name;
        let inactive = [golden.frozen(), golden.core()].concat();
        for (class, c) in [
            ("inactive", inactive.as_slice()),
            ("virtual", golden.virtuals()),
        ] {
            let f = between(c, &casscf.fock, c, golden.nao);
            let n = c.len() / golden.nao;
            let off = largest((0..n * n).filter(|at| at % (n + 1) != 0).map(|at| f[at]));
            println!("{name:16} {class:9} {off:.1e}");
            assert!(off < FOCK_BAR, "{name}, {class}: {off:e}");
        }
    }
}

#[test]
fn no_pao_and_no_lmo_reaches_an_active_orbital() {
    for (golden, casscf) in cases() {
        let name = &golden.molecule.name;
        let nao = golden.nao;
        let orbitals = &casscf.orbitals;
        let s = &orbitals.reference.s;
        let of_paos = largest(between(&orbitals.paos.coefficients, s, &casscf.active, nao));
        let of_lmos = largest(between(&orbitals.lmos.coefficients, s, &casscf.active, nao));
        println!("{name:16} PAOs {of_paos:.1e}, LMOs {of_lmos:.1e}");
        assert!(of_paos.max(of_lmos) < OVERLAP_BAR, "{name}");
        assert_eq!(orbitals.n_lmo(), golden.n_core, "{name}");
        // The active orbitals are the reference's, not localized or turned.
        let moved = casscf.active.iter().zip(golden.active());
        let moved = largest(moved.map(|(a, b)| a - b));
        assert!(moved < 1e-9, "{name}: an active orbital moved by {moved:e}");
    }
}

/// A core and a virtual orbital turned into each other by 1e-4.
#[test]
fn unconverged_orbitals_are_refused() {
    let mut golden = load("h2o_sym").unwrap();
    let nao = golden.nao;
    let [core, virt] = [golden.n_frozen, golden.nmo - 1].map(|p| p * nao);
    let (sin, cos) = 1e-4_f64.sin_cos();
    for mu in 0..nao {
        let (x, y) = (golden.c[core + mu], golden.c[virt + mu]);
        golden.c[core + mu] = cos * x + sin * y;
        golden.c[virt + mu] = cos * y - sin * x;
    }
    let error = Casscf::new(&golden).unwrap_err().to_string();
    assert!(error.contains("no converged CASSCF"), "{error}");
}

#[test]
fn the_closed_shell_part_is_the_dense_one() {
    for name in ["h2o_sym", "ethylene_90"] {
        let casscf = Casscf::new(&load(name).unwrap()).unwrap();
        let energy = converge(&casscf.orbitals, &CcsdThresholds::zero())
            .unwrap()
            .energy
            .correlation();
        let golden = dense(name).unwrap()["closed_shell_ccsd"]["correlation"]
            .as_f64()
            .unwrap();
        println!("{name:16} E {energy:.12}, off {:.1e}", energy - golden);
        assert!(
            (energy - golden).abs() < CLOSED_BAR,
            "{name}: {energy:.12}, dense {golden:.12}"
        );
    }
}

#[test]
fn without_active_orbitals_it_is_dlpno_ccsd() {
    let golden = load("h2o_cas00").unwrap();
    let casscf = Casscf::new(&golden).unwrap();
    for thresholds in [CcsdThresholds::zero(), CcsdThresholds::default()] {
        let here = converge(&casscf.orbitals, &thresholds).unwrap().energy;
        let there = dlpno_ccsd(&golden.molecule, &thresholds).unwrap();
        let error = here.correlation() - there.correlation();
        println!("E {:.12}, off {error:.1e}", here.correlation());
        assert!(error.abs() < CAS00_BAR, "{error:e}");
    }
}

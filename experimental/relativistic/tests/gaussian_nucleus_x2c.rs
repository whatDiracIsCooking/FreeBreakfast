//! The spin-free X2C with Gaussian nuclei (#5646), in x2c-SVPall:
//!
//! - the atomic blocks' closed-form V and W (`atomic::Nucleus::Gaussian`)
//!   on Br and I against `gaussian_nucleus`'s recurrence on the one atom,
//!   1e-10 of the largest element, and their point limit (ζ × 1e12)
//!   against `Nucleus::Point`, 1e-12;
//! - `x2c::x2c_parts_gaussian`'s `h` of HBr and HI, contracted and
//!   uncontracted, against PySCF's `sfx2c1e` with `nucmod = 'G'`
//!   (`reference/gaussian_nucleus_x2c.py`), 1e-8 of the largest element;
//! - `dlu::dlu_parts_gaussian`'s contracted core Hamiltonians, `Dlu` and
//!   `AtomicX`, against the generator's atom-diagonal builds, 1e-8;
//! - on the one atom (Br, I), both atom-diagonal variants equal to the
//!   molecular X2C with the Gaussian nucleus, 1e-12.
//!
//! `notes/gaussian_nucleus.md` and `notes/atomic.md` are the account.

use fb_basis::BasisStamp;
use fb_relativistic::atomic::{AtomicX2c, Nucleus, X2cBlock, atomic_x2c};
use fb_relativistic::dlu::{Decoupling, dlu_parts_gaussian};
use fb_relativistic::gaussian_nucleus::{components, nuclei, potential};
use fb_relativistic::molecules::{self, BasisName, Contraction, TestMolecule};
use fb_relativistic::pvp::pvp;
use fb_relativistic::x2c::{uncontraction, x2c_parts_gaussian};

/// A per-l matrix of an [`AtomicX2c`] block.
type Pick = fn(&X2cBlock) -> &[f64];

const SET: BasisName = BasisName::X2cSvpAll;
const MOLECULES: [&str; 2] = ["hbr", "hi"];
const ATOMS: [&str; 2] = ["br", "i"];
const BLOCK_BAR: f64 = 1e-10;
const POINT_LIMIT_BAR: f64 = 1e-12;
const HAMILTONIAN_BAR: f64 = 1e-8;
const ATOM_BAR: f64 = 1e-12;
const VARIANTS: [(Decoupling, &str); 2] =
    [(Decoupling::AtomicX, "atomic_x"), (Decoupling::Dlu, "dlu")];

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

/// The molecule `name` and its x2c-SVPall stamp, contracted.
fn molecule(name: &str) -> (TestMolecule, BasisStamp) {
    (molecules::load(name).unwrap(), SET.stamp().unwrap())
}

/// The atom `name`'s X2C over the uncontracted set's shells of its
/// element, with `nucleus`.
fn atom_x2c(test: &TestMolecule, stamp: &BasisStamp, nucleus: Nucleus) -> AtomicX2c {
    let loose = molecules::uncontracted(stamp);
    let z = i32::from(test.molecule.atoms()[0].element.z());
    atomic_x2c(
        z,
        loose.shells_for(z).unwrap(),
        molecules::light_speed().unwrap(),
        nucleus,
    )
    .unwrap()
}

#[test]
fn atomic_blocks_are_the_recurrence() {
    let mut worst = 0.0_f64;
    for name in ATOMS {
        let (test, stamp) = molecule(name);
        let charges = nuclei(&test.molecule).unwrap();
        let zeta = charges[0].zeta;
        let basis = test.basis_in(SET, Contraction::Uncontracted).unwrap();
        let x2c = atom_x2c(&test, &stamp, Nucleus::Gaussian { zeta });
        let point = atom_x2c(&test, &stamp, Nucleus::Point);
        let limit = atom_x2c(&test, &stamp, Nucleus::Gaussian { zeta: zeta * 1e12 });
        let picks: [(&str, Pick, Vec<f64>); 2] = [
            ("V", |b| &b.radial.v, potential(&basis, &charges)),
            ("W", |b| &b.radial.w, pvp(&components(&basis, &charges))),
        ];
        for (label, pick, want) in picks {
            let got = x2c.expand(pick);
            let error = relative_error(&got, &want);
            let effect = relative_error(&got, &point.expand(pick));
            let limit_error = relative_error(&limit.expand(pick), &point.expand(pick));
            println!(
                "{name:2} {label}  nao {:3}  {error:.2e}   point limit {limit_error:.2e}   \
                 Gaussian − point {effect:.2e}",
                x2c.nao()
            );
            assert!(error <= BLOCK_BAR, "{name} {label}: {error:e}");
            assert!(
                limit_error <= POINT_LIMIT_BAR,
                "{name} {label} point limit: {limit_error:e}"
            );
            worst = worst.max(error);
        }
    }
    println!("largest: {worst:.2e}");
}

#[test]
fn molecular_h_matches_pyscf() {
    let c = molecules::light_speed().unwrap();
    let mut worst = 0.0_f64;
    for name in MOLECULES {
        let (test, stamp) = molecule(name);
        let charges = nuclei(&test.molecule).unwrap();
        let unc = uncontraction(&stamp, &test.molecule).unwrap();
        let parts = x2c_parts_gaussian(&unc.basis, &charges, c).unwrap();
        for (contraction, h, n) in [
            (
                Contraction::Contracted,
                unc.contract(&parts.h),
                unc.n_contracted,
            ),
            (Contraction::Uncontracted, parts.h.clone(), parts.n),
        ] {
            let file = format!("gaussian_nucleus_x2c/{}_h", test.case(SET, contraction));
            let want = molecules::read_reference(&file).unwrap();
            assert_eq!(want.shape, [n, n], "{file}");
            let error = relative_error(&h, &want.data);
            println!("{file:52} n {n:3}  {error:.2e}");
            assert!(error <= HAMILTONIAN_BAR, "{file}: {error:e}");
            worst = worst.max(error);
        }
    }
    println!("largest: {worst:.2e}");
}

#[test]
fn atom_diagonal_matches_the_generator() {
    let c = molecules::light_speed().unwrap();
    let mut worst = 0.0_f64;
    for name in MOLECULES {
        let (test, stamp) = molecule(name);
        for (decoupling, label) in VARIANTS {
            let h = dlu_parts_gaussian(&stamp, &test.molecule, c, decoupling)
                .unwrap()
                .core_hamiltonian();
            let file = format!(
                "gaussian_nucleus_x2c/{}_{label}_h",
                test.case(SET, Contraction::Contracted)
            );
            let want = molecules::read_reference(&file).unwrap();
            let error = relative_error(&h, &want.data);
            println!("{file:52} {error:.2e}");
            assert!(error <= HAMILTONIAN_BAR, "{file}: {error:e}");
            worst = worst.max(error);
        }
    }
    println!("largest: {worst:.2e}");
}

#[test]
fn one_atom_is_the_molecular_x2c() {
    let c = molecules::light_speed().unwrap();
    let mut worst = 0.0_f64;
    for name in ATOMS {
        let (test, stamp) = molecule(name);
        let unc = uncontraction(&stamp, &test.molecule).unwrap();
        let molecular =
            x2c_parts_gaussian(&unc.basis, &nuclei(&test.molecule).unwrap(), c).unwrap();
        let contracted = unc.contract(&molecular.h);
        for (decoupling, label) in VARIANTS {
            let parts = dlu_parts_gaussian(&stamp, &test.molecule, c, decoupling).unwrap();
            assert_eq!(parts.atoms.len(), 1, "{name}");
            for (what, got, want) in [
                ("uncontracted", parts.h.clone(), &molecular.h),
                ("contracted", parts.core_hamiltonian(), &contracted),
            ] {
                let error = relative_error(&got, want);
                println!("{name:2} {label:8} {what:12} {error:.2e}");
                assert!(error <= ATOM_BAR, "{name} {label} {what}: {error:e}");
                worst = worst.max(error);
            }
        }
    }
    println!("largest: {worst:.2e}");
}

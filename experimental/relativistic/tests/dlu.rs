//! The atom-diagonal X2C decouplings (#5455) on water, H2S and HBr of
//! `molecules.json` in cc-pVDZ, against PySCF (`reference/dlu.py`), and on
//! the atoms O, S and Br against the molecular X2C:
//!
//! - `Decoupling::AtomicX`'s contracted core Hamiltonian within 1e-8,
//!   relative to its largest element, of `sfx2c1e`'s with
//!   `approx = 'atom1e'`; `Decoupling::Dlu`'s of the same equations written
//!   with PySCF's helpers, to the same bar;
//! - the same of Au and Tl in contracted x2c-SVPall-2c (#6427), their
//!   uncontracted p sets all but dependent, cond(S) of 1e12;
//! - for a single atom, both variants' `h` (uncontracted and contracted)
//!   equal to the molecular X2C's (`x2c::x2c_parts`) to 1e-10 relative.
//!
//! The approximation's size (each variant against the molecular X2C) is
//! printed, not gated (`notes/dlu.md`).

use fb_basis::BasisStamp;
use fb_integrals_host::v_potential_en::point_charges;
use fb_relativistic::dlu::{Decoupling, dlu_core_hamiltonian, dlu_parts};
use fb_relativistic::molecules::{self, BasisName, Contraction, TestMolecule};
use fb_relativistic::x2c::{uncontraction, x2c_parts};

const MOLECULES: [&str; 3] = ["water", "h2s", "hbr"];
const ATOMS: [&str; 3] = ["o", "s", "br"];
const HEAVY_ATOMS: [&str; 2] = ["au", "tl"];
const HEAVY_SET: BasisName = BasisName::X2cSvpAll2c;
const HAMILTONIAN_BAR: f64 = 1e-8;
const ATOM_BAR: f64 = 1e-10;
const VARIANTS: [(Decoupling, &str); 2] =
    [(Decoupling::AtomicX, "atomic_x"), (Decoupling::Dlu, "dlu")];

/// `max |got − want| / max |want|`.
fn relative_error(got: &[f64], want: &[f64]) -> f64 {
    let scale = want.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let worst = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |m, (g, w)| m.max((g - w).abs()));
    worst / scale
}

/// The molecule `name` and its carried (contracted) basis stamp.
fn molecule(name: &str) -> (TestMolecule, BasisStamp) {
    let test = molecules::load(name).unwrap();
    let stamp = fb_io::basis::resolve_basis(&test.basis_name).unwrap();
    (test, stamp)
}

#[test]
fn core_hamiltonians_match_pyscf() {
    let c = molecules::light_speed().unwrap();
    let mut worst = 0.0_f64;
    for name in MOLECULES {
        let (test, stamp) = molecule(name);
        let molecular = molecules::read_reference(&format!("x2c/{name}_contracted_h")).unwrap();
        for (decoupling, label) in VARIANTS {
            let parts = dlu_parts(&stamp, &test.molecule, c, decoupling).unwrap();
            let h = parts.core_hamiltonian();
            let n = parts.uncontraction.n_contracted;
            let file = format!("dlu/{name}_{label}_h");
            let want = molecules::read_reference(&file).unwrap();
            assert_eq!(want.shape, [n, n], "{file}");
            let error = relative_error(&h, &want.data);
            // Not gated: the approximation's size, against the molecular X2C.
            let gap = h
                .iter()
                .zip(&molecular.data)
                .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
            println!(
                "{file:24} n {n:3}  {error:.2e}   max |h − h_X2C| {gap:.3e} ({:.2e} relative)",
                relative_error(&h, &molecular.data)
            );
            assert!(
                error <= HAMILTONIAN_BAR,
                "{file}: {error:e} of the largest element"
            );
            assert_eq!(
                h,
                dlu_core_hamiltonian(&stamp, &test.molecule, c, decoupling).unwrap(),
                "{file}: one path"
            );
            worst = worst.max(error);
        }
    }
    println!("largest: {worst:.2e}");
}

#[test]
fn heavy_atoms_match_pyscf() {
    let c = molecules::light_speed().unwrap();
    let stamp = HEAVY_SET.stamp().unwrap();
    for name in HEAVY_ATOMS {
        let test = molecules::load(name).unwrap();
        let case = test.case(HEAVY_SET, Contraction::Contracted);
        for (decoupling, label) in VARIANTS {
            let h = dlu_core_hamiltonian(&stamp, &test.molecule, c, decoupling).unwrap();
            let file = format!("dlu/{case}_{label}_h");
            let want = molecules::read_reference(&file).unwrap();
            assert_eq!(h.len(), want.data.len(), "{file}");
            let error = relative_error(&h, &want.data);
            println!("{file:44} {error:.2e}");
            assert!(
                error <= HAMILTONIAN_BAR,
                "{file}: {error:e} of the largest element"
            );
        }
    }
}

#[test]
fn one_atom_is_the_molecular_x2c() {
    let c = molecules::light_speed().unwrap();
    let mut worst = 0.0_f64;
    for name in ATOMS {
        let (test, stamp) = molecule(name);
        let unc = uncontraction(&stamp, &test.molecule).unwrap();
        let molecular = x2c_parts(&unc.basis, &point_charges(&test.molecule), c).unwrap();
        let contracted = unc.contract(&molecular.h);
        for (decoupling, label) in VARIANTS {
            let parts = dlu_parts(&stamp, &test.molecule, c, decoupling).unwrap();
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

#[test]
fn the_blocks_are_the_atoms() {
    // X is zero between atoms in both variants, and so is R in the DLU;
    // each atom's block sits at its offset.
    let c = molecules::light_speed().unwrap();
    let (test, stamp) = molecule("hbr");
    let parts = dlu_parts(&stamp, &test.molecule, c, Decoupling::Dlu).unwrap();
    let n = parts.n;
    let owner = |mu: usize| {
        parts
            .atoms
            .iter()
            .position(|a| (a.offset..a.offset + a.len).contains(&mu))
            .unwrap()
    };
    for j in 0..n {
        for i in 0..n {
            let (a, b) = (owner(i), owner(j));
            let (x, r) = (parts.x[i + j * n], parts.r[i + j * n]);
            if a == b {
                let atom = &parts.atoms[a];
                let k = (i - atom.offset) + (j - atom.offset) * atom.len;
                assert_eq!((x, r), (atom.x[k], atom.r[k]), "({i}, {j})");
            } else {
                assert_eq!((x, r), (0.0, 0.0), "({i}, {j})");
            }
        }
    }
}

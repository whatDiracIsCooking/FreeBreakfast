//! The frozen-core count against PySCF's: `Element::core_orbital_count`
//! equal to `pyscf.data.elements.chemcore_atm` for every atomic number, and
//! the molecular sum on molecules whose count is known by hand.
//!
//! `data/frozen_core.json` is PySCF's table, written by
//! `tools/emit/frozen_core_reference.py` (`data/README.md` has the
//! command), so a frozen-core reference from PySCF freezes the orbitals
//! this tree does.

#![expect(clippy::unwrap_used, reason = "a test binary")]

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element, core_orbital_count};
use fb_core::types::Double3;

/// The reference's `core_orbitals` array, indexed by Z: the integers
/// between the key's brackets. The crate carries no JSON reader, and the
/// document is one flat array of small integers.
fn reference() -> Vec<u32> {
    let document = include_str!("data/frozen_core.json");
    let (_, after_key) = document.split_once("\"core_orbitals\": [").unwrap();
    let (array, _) = after_key.split_once(']').unwrap();
    array
        .split(',')
        .map(|count| count.trim().parse().unwrap())
        .collect()
}

/// A molecule of `elements` spaced along x, positions being no part of the
/// count.
fn molecule(elements: &[Element], charge: i32, multiplicity: i32) -> Molecule {
    let atoms = elements
        .iter()
        .zip(0u8..)
        .map(|(&element, index)| Atom {
            position: Double3 {
                x: 2.0 * f64::from(index),
                y: 0.0,
                z: 0.0,
            },
            element,
        })
        .collect();
    Molecule::new(atoms, charge, multiplicity)
}

#[test]
fn every_element_equals_pyscf_chemcore() {
    let reference = reference();
    assert_eq!(reference.len(), 119, "Z = 0 ..= 118");
    for (z, &expected) in (0u8..).zip(&reference) {
        let element = Element::from_z(z).unwrap();
        assert_eq!(element.core_orbital_count(), expected, "{element:?}");
    }
}

#[test]
fn water_freezes_one_orbital() {
    use Element::{H, O};
    let water = molecule(&[O, H, H], 0, 1);
    assert_eq!(core_orbital_count(water.atoms()), 1);
}

#[test]
fn glycine_freezes_five_orbitals() {
    use Element::{C, H, N, O};
    let glycine = molecule(&[N, C, C, O, O, H, H, H, H, H], 0, 1);
    assert_eq!(core_orbital_count(glycine.atoms()), 5);
}

/// Third-row atoms: sulfur's 1s, 2s and 2p beside carbon's 1s, and sodium,
/// an s-block element, keeping 2s and 2p unfrozen beside chlorine.
#[test]
fn third_row_atoms_freeze_through_2p_from_the_p_block() {
    use Element::{C, Cl, H, Na, S};
    let methanethiol = molecule(&[C, S, H, H, H, H], 0, 1);
    assert_eq!(core_orbital_count(methanethiol.atoms()), 6);
    let salt = molecule(&[Na, Cl], 0, 1);
    assert_eq!(core_orbital_count(salt.atoms()), 6);
}

/// The core is counted from the nuclei: an ion freezes what its neutral
/// does.
#[test]
fn a_charged_molecule_takes_its_neutral_count() {
    use Element::{Cl, H, O};
    for (elements, charge, multiplicity, expected) in [
        (&[O, H, H][..], 1, 2, 1),
        (&[O, H][..], -1, 1, 1),
        (&[Cl][..], -1, 1, 5),
    ] {
        let ion = molecule(elements, charge, multiplicity);
        assert_eq!(core_orbital_count(ion.atoms()), expected, "{elements:?}");
    }
}

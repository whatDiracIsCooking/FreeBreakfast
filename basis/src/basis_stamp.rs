//! `:basis_stamp`: the geometry-free basis definition, and placing it onto
//! a molecule.

use std::collections::BTreeMap;

use crate::molecule::{Molecule, nuclear_charge};
use fb_core::error_handling::{Error, Result};

use crate::{BasisSet, ShellStamp};

/// A geometry-free basis definition: for each element, by atomic number Z,
/// the shells an atom of that element wears, wherever it sits:
/// `BasisStamp`.
///
/// What a basis-set file specifies. [`BasisStamp::place`] stamps it onto a
/// molecule's atoms; one stamp placed at two geometries gives two consistent
/// [`BasisSet`]s. Ordered by Z, as the C++ `std::map` is. `Default` is the
/// empty stamp.
#[derive(Clone, Debug, Default)]
pub struct BasisStamp {
    element_shells: BTreeMap<i32, Vec<ShellStamp>>,
    name: String,
}

impl BasisStamp {
    /// The stamp over `element_shells`, Z to shells; elements a molecule
    /// does not use may be present. `name` is the compiled-in set this table
    /// is, or empty ([`BasisStamp::name`]).
    pub fn new(
        element_shells: BTreeMap<i32, Vec<ShellStamp>>,
        name: impl Into<String>,
    ) -> BasisStamp {
        BasisStamp {
            element_shells,
            name: name.into(),
        }
    }

    /// The canonical name of the compiled-in set this stamp is (`cc-pVDZ`),
    /// or empty. A name is a promise about the shells, so only the reader's
    /// compiled-in branch sets it; [`BasisStamp::place`] copies it onto the
    /// basis it makes.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The Z-to-shells table.
    pub fn element_shells(&self) -> &BTreeMap<i32, Vec<ShellStamp>> {
        &self.element_shells
    }

    /// The shells for element `z`, borrowed from the table, or `None` if the
    /// stamp carries none.
    pub fn shells_for(&self, z: i32) -> Option<&[ShellStamp]> {
        self.element_shells.get(&z).map(Vec::as_slice)
    }

    /// A copy with every shell's per-primitive normalization folded in
    /// ([`ShellStamp::primitive_normalized`]), and the name kept.
    #[must_use]
    pub fn primitive_normalized(&self) -> BasisStamp {
        let element_shells = self
            .element_shells
            .iter()
            .map(|(&z, shells)| {
                let normalized = shells.iter().map(ShellStamp::primitive_normalized);
                (z, normalized.collect())
            })
            .collect();
        BasisStamp {
            element_shells,
            name: self.name.clone(),
        }
    }

    /// This stamp on `molecule`'s atoms: for each atom, in molecule order,
    /// its element's shells at its position: `place(stamp, molecule)`.
    ///
    /// The AO layout follows atom order, then the stamp's shell order, and
    /// the basis records that grouping and the stamp's name. An atom whose
    /// element the stamp lacks is an [`fb_core::error_handling::ErrorKind::InvalidConfig`]
    /// error naming its Z: a basis that cannot cover the molecule is not a
    /// silently smaller basis.
    pub fn place(&self, molecule: &Molecule) -> Result<BasisSet> {
        let mut shells = Vec::new();
        let mut atom_shell_offsets = Vec::with_capacity(molecule.atoms().len() + 1);
        atom_shell_offsets.push(0);
        for atom in molecule.atoms() {
            let z = nuclear_charge(atom);
            let Some(element) = self.shells_for(z) else {
                return Err(Error::config(format!(
                    "basis has no shells for element Z={z}"
                )));
            };
            shells.extend(element.iter().map(|stamp| stamp.place(atom.position)));
            atom_shell_offsets.push(u32::try_from(shells.len()).map_err(|_| {
                Error::config("basis: more shells than a 32-bit shell offset counts")
            })?);
        }
        Ok(BasisSet::with_atoms(
            shells,
            atom_shell_offsets,
            self.name.clone(),
        ))
    }
}

/// `cpp-final:test/basis/basis_stamp_host.cpp`, and
/// `cpp-final:test/gtest/basis_gpu.cpp`, which needs no device here, one test
/// per case, each named after it.
#[cfg(test)]
mod tests;

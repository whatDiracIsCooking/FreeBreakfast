//! The two-component X2C decoupled atom by atom, with the X2C-AMFI
//! screening (#6171; `notes/spinor_dlu.md` is the account).
//!
//! [`crate::spinor_x2c`] decouples the whole molecule's modified Dirac
//! problem. Here, as in [`crate::dlu`] without spin, `X` and `R` are
//! block-diagonal by atom, each block the isolated atom's own
//! ([`decouple`] of the one-atom molecule), and
//!
//! ```text
//! h_AB = R_A† [V + T X_B + X_A† T + X_A† (W/4c² − T) X_B] R_B
//! ```
//!
//! with the molecule's own S, T, V and W ([`transformed`]). `X_A` and `R_A`
//! belong to the atom alone, so they depend on no geometry.
//!
//! **The screening.** Bare nuclei overestimate the coupling. The atomic
//! two-electron mean field under the X2C picture change
//! ([`crate::x2c_amfi::block`]) goes on each atom's diagonal block,
//! `+ (i/2) Σ_k σ_k ⊗ h2e^k_A` ([`screening`], [`SpinorDlu::screened`]).
//! Only the spin-orbit part of the two-electron picture change is there;
//! the scalar part ([`crate::amf_x2c`]) is not. The blocks depend on no
//! geometry either: one [`screening`] serves every point of a scan, and
//! contributes nothing to a nuclear gradient.
//!
//! Two-component matrices are in [`crate::spinor_x2c`]'s convention.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;

use contracts::debug_requires;
use faer::c64;
use fb_basis::BasisStamp;
use fb_basis::molecule::atom::Atom;
use fb_basis::molecule::{Molecule, nuclear_charge};
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core::types::Double3;

use crate::spinor_x2c::{
    Integrals, NuclearModel, SpinorX2c, add_spin_orbit, contract, decouple, integrals, transformed,
};
use crate::x2c::{Uncontraction, uncontraction};
use crate::x2c_amfi;

/// A molecule's atom-diagonal two-component X2C over its uncontracted set
/// of `N` functions.
#[derive(Clone, Debug)]
pub struct SpinorDlu {
    /// How the nuclei are charged.
    pub model: NuclearModel,
    /// The uncontracted set and the contraction `P` back to the stamp.
    pub uncontraction: Uncontraction,
    /// The molecule's integrals, of all its nuclei.
    pub integrals: Integrals,
    /// The atoms' `X` on the diagonal, zero between atoms, `2N × 2N`.
    pub x: Vec<c64>,
    /// The atoms' `R` on the diagonal, zero between atoms, `2N × 2N`.
    pub r: Vec<c64>,
    /// `h` of [`transformed`] at this `X` and `R`, `2N × 2N`.
    pub h: Vec<c64>,
}

impl SpinorDlu {
    /// The bare core Hamiltonian in the stamp's contracted functions,
    /// `2n × 2n`.
    #[must_use]
    pub fn core_hamiltonian(&self) -> Vec<c64> {
        contract(&self.uncontraction, &self.h)
    }

    /// The screened core Hamiltonian, `2n × 2n`: [`Self::core_hamiltonian`]
    /// plus `(i/2) Σ_k σ_k ⊗ h2e^k`, `h2e` the molecule's [`screening`].
    #[must_use]
    #[debug_requires(
        h2e.iter().all(|h| h.len() == self.uncontraction.n_contracted.pow(2)),
        "each h2e^k is n × n"
    )]
    pub fn screened(&self, h2e: &[Vec<f64>; 3]) -> Vec<c64> {
        let mut h = self.core_hamiltonian();
        add_spin_orbit(&mut h, self.uncontraction.n_contracted, h2e);
        h
    }
}

/// `stamp`'s atom-diagonal two-component X2C on `molecule` at speed of
/// light `c`, every nucleus charged as `model` says. Each element's
/// isolated atom is solved once.
///
/// # Errors
///
/// [`uncontraction`]'s, [`integrals`]', or [`decouple`]'s for any element.
#[debug_requires(c > 0.0, "c is a speed")]
pub fn spinor_dlu_parts(
    stamp: &BasisStamp,
    molecule: &Molecule,
    c: f64,
    model: NuclearModel,
) -> Result<SpinorDlu> {
    let uncontraction = uncontraction(stamp, molecule)?;
    let n = uncontraction.n_uncontracted;
    let mut elements: BTreeMap<i32, SpinorX2c> = BTreeMap::new();
    let mut x = vec![c64::new(0.0, 0.0); 4 * n * n];
    let mut r = x.clone();
    let mut offset = 0;
    for atom in molecule.atoms() {
        let z = nuclear_charge(atom);
        if let Entry::Vacant(entry) = elements.entry(z) {
            entry.insert(isolated(stamp, atom, c, model)?);
        }
        let x2c = &elements[&z];
        let len = x2c.integrals.n;
        place(&x2c.x, len, &mut x, n, offset);
        place(&x2c.r, len, &mut r, n, offset);
        offset += len;
    }
    if offset != n {
        return Err(Error::numerical(format!(
            "the atoms' blocks cover {offset} of {n} functions"
        )));
    }
    let integrals = integrals(&uncontraction.basis, molecule, model)?;
    let h = transformed(&integrals, &x, &r, c);
    Ok(SpinorDlu {
        model,
        uncontraction,
        integrals,
        x,
        r,
        h,
    })
}

/// The molecule's two-electron spin-orbit mean field, `h2e^x, h2e^y, h2e^z`
/// over `stamp`'s contracted functions, each real antisymmetric and
/// column-major `n × n`: on each atom's diagonal block its
/// [`x2c_amfi::block`] at that block of `density`, zero between atoms.
/// `density` is the spin-summed atomic densities, `n × n` column-major
/// (`fb_stamps::sad_density`'s layout); its blocks between atoms are not
/// read.
///
/// # Errors
///
/// The stamp lacks one of the molecule's elements, or [`x2c_amfi::block`]'s.
#[debug_requires(c > 0.0, "c is a speed")]
pub fn screening(
    stamp: &BasisStamp,
    molecule: &Molecule,
    c: f64,
    density: &[f64],
) -> Result<[Vec<f64>; 3]> {
    let mut atoms = Vec::with_capacity(molecule.atoms().len());
    let mut n = 0;
    for atom in molecule.atoms() {
        let z = nuclear_charge(atom);
        let shells = stamp
            .shells_for(z)
            .ok_or_else(|| Error::config(format!("basis has no shells for element Z={z}")))?;
        let len: usize = shells
            .iter()
            .map(|s| s.function_count_sphe() as usize)
            .sum();
        atoms.push((z, shells, n, len));
        n += len;
    }
    if density.len() != n * n {
        return Err(Error::config(format!(
            "the density has {} elements, not {n} × {n}",
            density.len()
        )));
    }
    let mut out = [0, 1, 2].map(|_| vec![0.0; n * n]);
    // One mean field per distinct (element, density).
    let mut known: Vec<(i32, Vec<f64>, [Vec<f64>; 3])> = Vec::new();
    for (z, shells, offset, len) in atoms {
        let d: Vec<f64> = (0..len * len)
            .map(|k| density[(offset + k % len) + (offset + k / len) * n])
            .collect();
        let at = match known.iter().position(|(e, of, _)| *e == z && *of == d) {
            Some(at) => at,
            None => {
                let block = x2c_amfi::block(z, shells, &d, c)?;
                known.push((z, d, block));
                known.len() - 1
            }
        };
        for (out, block) in out.iter_mut().zip(&known[at].2) {
            for (k, value) in block.iter().enumerate() {
                out[(offset + k % len) + (offset + k / len) * n] = *value;
            }
        }
    }
    Ok(out)
}

/// The two-component X2C of `atom` alone, over its uncontracted shells of
/// `stamp`, at the origin: its `X` and `R` are the same bits wherever the
/// molecule puts it, so a finite difference sees no rounding of theirs.
fn isolated(stamp: &BasisStamp, atom: &Atom, c: f64, model: NuclearModel) -> Result<SpinorX2c> {
    let origin = Atom {
        position: Double3 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        },
        ..*atom
    };
    // Charge and multiplicity enter no one-electron integral.
    let alone = Molecule::new(vec![origin], 0, 1);
    let basis = uncontraction(stamp, &alone)?.basis;
    decouple(integrals(&basis, &alone, model)?, c)
}

/// The two-component `block` over `len` functions, each spin block of it
/// written into the two-component `whole` over `n` from function `offset`.
#[debug_requires(eq!(block.len(), 4 * len * len), "block is 2 len × 2 len")]
fn place(block: &[c64], len: usize, whole: &mut [c64], n: usize, offset: usize) {
    let at = |k: usize| offset + k % len + k / len * n;
    for j in 0..2 * len {
        for i in 0..2 * len {
            whole[at(i) + at(j) * 2 * n] = block[i + j * 2 * len];
        }
    }
}

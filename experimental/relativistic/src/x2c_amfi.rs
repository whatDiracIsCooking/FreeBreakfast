//! The atomic two-electron spin-orbit mean field under the X2C picture
//! change, X2C-AMFI (#5640; `notes/x2c_amfi.md` is the account).
//!
//! **The block.** Over one atom's uncontracted primitives, with the atom's
//! own spin-free X2C `X` and `R` ([`crate::atomic::atomic_x2c`], point
//! nucleus) and its contracted spin-summed density `D` expanded to the
//! primitives, `D_prim = P D Pᵀ` (`P` of [`crate::x2c::uncontraction`]),
//!
//! ```text
//! h2e^k = Pᵀ Rᵀ Xᵀ G^k X R P,   G^k = (α²/2) [J − 3/2 K1 − 3/2 K2]^k [D_prim],
//! ```
//!
//! `G^k` [`crate::amfi::block`] over the primitives. The mean field is
//! folded as the small-small block, exactly as [`crate::x2c_soc`] folds
//! `(pV×p)_k`: `J − 3/2 (K1 + K2)` stands where `(pV×p)_k` stands, under
//! the same `1/2c²`, so as `X, R → 1` the block is [`crate::amfi::block`]'s.
//!
//! **The molecule's operator** ([`operator`]) is [`crate::x2c_soc`]'s
//! picture-changed one-electron term, bare charges, unscaled, with the
//! atom-diagonal `X` and `R` (`Source::Atomic(Decoupling::Dlu)`, each atom's
//! own, the decoupling the blocks use), plus each atom's [`block`] at its
//! SAD density on its diagonal: [`crate::amfi::operator`]'s layout, the
//! three AO matrices [`crate::soc::active`] takes.

use std::collections::BTreeMap;

use contracts::debug_requires;
use faer::{Mat, MatRef};
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::{BasisStamp, ShellStamp};
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core::types::Double3;

use crate::amfi;
use crate::atomic::{Nucleus, atomic_x2c};
use crate::dlu::Decoupling;
use crate::molecules::uncontracted;
use crate::x2c::uncontraction;
use crate::x2c_soc::{Scaling, Source, x2c_soc};

/// The X2C-AMFI block of one atom of charge `z` over its contracted
/// `shells` (a basis document's, coefficients over normalized primitives)
/// at its spin-summed `density` (`n × n` column-major over the shells'
/// primitive-normalized spherical functions, a SAD stamp's layout), speed
/// of light `c`: `h2e^k = Pᵀ Rᵀ Xᵀ G^k X R P`, `x, y, z`, each `n × n`
/// column-major, real antisymmetric for a symmetric `density`.
///
/// # Errors
///
/// `z` is no element, or [`crate::atomic::atomic_x2c`]'s.
#[debug_requires(c > 0.0, "c is a speed")]
#[debug_requires(
    eq!(
        density.len(),
        shells.iter().map(|s| s.function_count_sphe() as usize).sum::<usize>().pow(2)
    ),
    "density is n × n over the shells"
)]
pub fn block(z: i32, shells: &[ShellStamp], density: &[f64], c: f64) -> Result<[Vec<f64>; 3]> {
    let element = u8::try_from(z)
        .ok()
        .and_then(Element::from_z)
        .filter(|e| *e != Element::Sentinel)
        .ok_or_else(|| Error::config(format!("Z={z} is no element")))?;
    let atom = Atom {
        position: Double3 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        },
        element,
    };
    // Charge and multiplicity place nothing: only the shells are read.
    let molecule = Molecule::new(vec![atom], 0, 1);
    let stamp = BasisStamp::new(BTreeMap::from([(z, shells.to_vec())]), "");
    let u = uncontraction(&stamp, &molecule)?;
    let loose = uncontracted(&stamp);
    let x2c = atomic_x2c(
        z,
        loose.shells_for(z).unwrap_or_default(),
        c,
        Nucleus::Point,
    )?;
    let (big, small) = (u.n_uncontracted, u.n_contracted);
    if x2c.nao() != big {
        return Err(Error::numerical(format!(
            "the atom's X2C covers {} of {big} primitives",
            x2c.nao()
        )));
    }
    let p = MatRef::from_column_major_slice(&u.p, big, small);
    let d = MatRef::from_column_major_slice(density, small, small);
    let d_prim = to_vec(&(p * d * p.transpose()));
    let g = amfi::block(u.basis.shells(), &d_prim, c);
    let (x, r) = (x2c.expand(|b| &b.x), x2c.expand(|b| &b.r));
    let xr = MatRef::from_column_major_slice(&x, big, big)
        * MatRef::from_column_major_slice(&r, big, big);
    Ok(g.map(|gk| {
        let gk = MatRef::from_column_major_slice(&gk, big, big);
        u.contract(&to_vec(&(xr.transpose() * gk * &xr)))
    }))
}

/// The X2C-AMFI operator of `stamp` on `molecule` at speed of light `c`:
/// [`crate::x2c_soc::x2c_soc`]'s contracted one-electron term
/// (`Source::Atomic(Decoupling::Dlu)`, `Scaling::Bare`) plus, on each
/// atom's diagonal block, its element's [`block`] at the atom's SAD density
/// (`fb_stamps::sad_density`, the baked stamp of `fb_io::sad` when `stamp`
/// is a compiled-in set). Three real antisymmetric `nao × nao` matrices
/// over `stamp`'s contracted functions placed on `molecule`, column-major,
/// hartree.
///
/// # Errors
///
/// [`crate::x2c_soc::x2c_soc`]'s, [`block`]'s, the stamp lacks one of the
/// molecule's elements, or [`fb_stamps::sad_density`]'s.
#[debug_requires(c > 0.0, "c is a speed")]
pub fn operator(stamp: &BasisStamp, molecule: &Molecule, c: f64) -> Result<[Vec<f64>; 3]> {
    let mut h = x2c_soc(
        stamp,
        molecule,
        c,
        Source::Atomic(Decoupling::Dlu),
        Scaling::Bare,
    )?
    .contracted();
    let basis = stamp.primitive_normalized().place(molecule)?;
    let nao = basis.nao_sphe() as usize;
    let density = fb_stamps::sad_density(
        &basis,
        molecule.atoms(),
        Some(fb_io::sad::builtin_sad_density),
    )?;
    // One block per element: every atom of it wears the same shells.
    let mut blocks: Vec<(u8, [Vec<f64>; 3])> = Vec::new();
    for (a, atom) in (0..basis.natoms()).zip(molecule.atoms()) {
        let count = basis.atom_shell_count(a) as usize;
        if count == 0 {
            continue;
        }
        let first = basis.atom_shell_offset(a) as usize;
        let offset = basis.ao_offset_sphe(first as u32) as usize;
        let n: usize = basis.shells()[first..first + count]
            .iter()
            .map(|s| s.function_count_sphe() as usize)
            .sum();
        let z = atom.element.z();
        let at = if let Some(i) = blocks.iter().position(|(e, _)| *e == z) {
            i
        } else {
            let shells = stamp
                .shells_for(i32::from(z))
                .ok_or_else(|| Error::config(format!("basis has no shells for Z={z}")))?;
            let d: Vec<f64> = (0..n * n)
                .map(|ij| density[(offset + ij % n) + nao * (offset + ij / n)])
                .collect();
            blocks.push((z, block(i32::from(z), shells, &d, c)?));
            blocks.len() - 1
        };
        for (hk, bk) in h.iter_mut().zip(&blocks[at].1) {
            for j in 0..n {
                for i in 0..n {
                    hk[(offset + i) + nao * (offset + j)] += bk[i + n * j];
                }
            }
        }
    }
    Ok(h)
}

/// `m`'s elements, column-major.
fn to_vec(m: &Mat<f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        out.extend(m.col(j).iter().copied());
    }
    out
}

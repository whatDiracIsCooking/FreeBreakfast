//! The atomic mean-field (AMFI) spin-orbit operator (#5459): the
//! two-electron Breit–Pauli spin-orbit terms screened into a one-electron
//! operator by each atom's own density, one-centre integrals only.
//! `notes/amfi.md` is the account.
//!
//! **The block.** For one atom's shells and its spin-summed density `D`,
//!
//! ```text
//! h_2e^k = (α²/2) [ J^k[D] − 3/2 K1^k[D] − 3/2 K2^k[D] ],   α = 1/c,
//! ```
//!
//! `J`, `K1`, `K2` the contractions of [`crate::so2e`] (PySCF's
//! `int2e_p1vxp1`, `(μν|g^k|λσ) = ((∇μ × ∇ν)_k | λσ)`): three real
//! antisymmetric `n_A × n_A` matrices, column-major, in hartree, the shape
//! of a SAD stamp three times over ([`block`]). The sign is the one-electron
//! operator's: [`crate::soc::breit_pauli`] is `(α²/2) ∫ V (∇μ × ∇ν)` with
//! `V` the nuclear attraction, and the Coulomb part here is the same with
//! the electrons' repulsion `∫ ρ / r₁₂` in its place, so it screens.
//!
//! **The density** is the free atom's spherically averaged atomic SCF
//! density with fractional occupations, the SAD guess's
//! ([`fb_stamps::sad_density`]), the baked stamp of `fb_io::sad` where the
//! basis carries one.
//!
//! **The molecule's operator** ([`operator`]) is the one-electron
//! Breit–Pauli term with the bare charges over the whole molecule plus each
//! atom's block on its diagonal, zero between atoms: the three AO matrices
//! [`crate::soc::active`] takes. One block per distinct element.

use contracts::debug_requires;
use fb_basis::molecule::Molecule;
use fb_basis::{BasisSet, Shell};
use fb_core::eq;
use fb_core::error_handling::Result;

use crate::{so2e, soc};

/// The two-electron mean-field block of one atom, `(α²/2) [J − 3/2 (K1 +
/// K2)]` at its spin-summed `density` (`n × n` column-major over `shells`'
/// spherical functions), `α = 1 / light_speed`: `x, y, z`, each `n × n`
/// column-major, real antisymmetric for a symmetric `density`.
#[must_use]
#[debug_requires(
    shells.windows(2).all(|w| w[0].center() == w[1].center()),
    "every shell sits on one centre"
)]
#[debug_requires(
    eq!(
        density.len(),
        shells.iter().map(|s| s.function_count_sphe() as usize).sum::<usize>().pow(2)
    ),
    "density is n × n over the shells"
)]
pub fn block(shells: &[Shell], density: &[f64], light_speed: f64) -> [Vec<f64>; 3] {
    let contracted = so2e::one_center(shells).contract(density);
    let scale = 0.5 / (light_speed * light_speed);
    [0, 1, 2].map(|k| {
        contracted.j[k]
            .iter()
            .zip(&contracted.k1[k])
            .zip(&contracted.k2[k])
            .map(|((j, k1), k2)| scale * (j - 1.5 * (k1 + k2)))
            .collect()
    })
}

/// The AMFI operator over `basis`'s AOs: the one-electron Breit–Pauli term
/// `(α²/2) pV×p` with `molecule`'s bare charges, plus on each atom's
/// diagonal block its element's [`block`] at the atom's SAD density
/// (`fb_stamps::sad_density`, the baked stamp of `fb_io::sad` when `basis`
/// is a compiled-in set). Three real antisymmetric `nao × nao` matrices,
/// column-major, hartree.
///
/// `basis` is placed over `molecule`'s atoms, in order.
///
/// # Errors
///
/// [`fb_stamps::sad_density`]'s: the basis is not placed over these atoms,
/// or an atomic SCF fails.
pub fn operator(basis: &BasisSet, molecule: &Molecule, light_speed: f64) -> Result<[Vec<f64>; 3]> {
    let nao = basis.nao_sphe() as usize;
    let density = fb_stamps::sad_density(
        basis,
        molecule.atoms(),
        Some(fb_io::sad::builtin_sad_density),
    )?;
    let mut h = soc::breit_pauli(basis, &soc::nuclear_charges(molecule, &[]), light_speed);
    // One block per distinct (Z, shells): every atom of an element wears
    // the same shells (`BasisStamp::place`), so Z is the key.
    let mut blocks: Vec<(u8, [Vec<f64>; 3])> = Vec::new();
    for (a, atom) in (0..basis.natoms()).zip(molecule.atoms()) {
        let count = basis.atom_shell_count(a) as usize;
        if count == 0 {
            continue;
        }
        let first = basis.atom_shell_offset(a) as usize;
        let shells = &basis.shells()[first..first + count];
        let offset = basis.ao_offset_sphe(first as u32) as usize;
        let n: usize = shells
            .iter()
            .map(|s| s.function_count_sphe() as usize)
            .sum();
        let z = atom.element.z();
        let at = if let Some(i) = blocks.iter().position(|(e, _)| *e == z) {
            i
        } else {
            let d: Vec<f64> = (0..n * n)
                .map(|ij| density[(offset + ij % n) + nao * (offset + ij / n)])
                .collect();
            blocks.push((z, block(shells, &d, light_speed)));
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

//! V and the nine `⟨∂ₐμ|V|∂_bν⟩` when each nucleus is a normalized
//! Gaussian charge,
//!
//! ```text
//! ρ_C(r) = Z_C (ζ_C / π)^{3/2} exp(-ζ_C |r - R_C|²)
//! ```
//!
//! the finite-nucleus model of Visscher and Dyall (At. Data Nucl. Data
//! Tables 67, 207 (1997)), PySCF's `mol.nucmod = 'G'`
//! (`gto.mole.dyall_nuc_mod`).
//!
//! **The exponent.** From the mass number `A`, the root-mean-square radius
//! `r = (0.836 A^{1/3} + 0.570)` fm, in bohr over 52917.7249 fm, and
//! `ζ = 3 / (2 r²)` ([`zeta`]). [`mass_number`] carries `A` of the round's
//! elements (H, C, O, S, Br, I): PySCF's `ISOTOPE_MAIN`, the most abundant
//! isotope's.
//!
//! **The integral.** The Coulomb potential of a primitive pair's Hermite
//! Gaussian `Λ_tuv(p, P)` in `ρ_C` is the point charge's with one change:
//! the Boys argument's and the prefactor's exponent `p` becomes
//! `q = p ζ / (p + ζ)`, `2 pi / p F(p |P - C|²)` turning into
//! `2 pi / p sqrt(q / p) R_tuv(q, P - C)` (`2 pi / p sqrt(ζ / (p + ζ))`).
//! So [`potential`] and [`components`] are `crate::pvp`'s pass run with
//! each charge's ζ: V the pass's undifferentiated pair, the nine its nine
//! (layout as `crate::pvp::components`', `G_ab` at `crate::pvp::index`),
//! and `p·Vp` and `pV×p` fold from the nine through `crate::pvp::pvp` and
//! `crate::pvp::pvxp`. As `ζ → ∞`, `q → p` and the point charge returns.
//! The nuclei's derivative is not here.

use fb_basis::BasisSet;
use fb_basis::molecule::{Molecule, nuclear_charge};
use fb_core::error_handling::{Error, Result};
use fb_integrals_host::v_potential_en::{PointCharge, point_charges};

use crate::pvp::{NINE, UNDIFFERENTIATED, pass};

/// One bohr in femtometres, the Visscher–Dyall formula's (and PySCF's).
pub const BOHR_IN_FM: f64 = 52917.7249;

/// A nucleus as a normalized Gaussian charge,
/// `Z (ζ/π)^{3/2} exp(-ζ |r - R|²)`, `Z` and `R` those of `charge`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianCharge {
    /// The charge and its centre.
    pub charge: PointCharge,
    /// The exponent `ζ`, in bohr⁻².
    pub zeta: f64,
}

/// The mass number of the element of nuclear charge `z`, of the round's
/// elements (H, C, O, S, Br, I): PySCF's `ISOTOPE_MAIN`. `None` for
/// another.
#[must_use]
pub const fn mass_number(z: u32) -> Option<u32> {
    match z {
        1 => Some(1),
        6 => Some(12),
        8 => Some(16),
        16 => Some(32),
        35 => Some(79),
        53 => Some(127),
        _ => None,
    }
}

/// Visscher and Dyall's exponent for mass number `mass`, bohr⁻²:
/// `3 / (2 r²)`, `r = (0.836 A^{1/3} + 0.570) / 52917.7249` bohr
/// (`gto.mole.dyall_nuc_mod`'s arithmetic).
#[must_use]
pub fn zeta(mass: u32) -> f64 {
    let r = (0.836 * f64::from(mass).powf(1.0 / 3.0) + 0.570) / BOHR_IN_FM;
    1.5 / (r * r)
}

/// The nuclei of `molecule` as Gaussian charges, in its atoms' order,
/// each at [`zeta`] of its [`mass_number`].
///
/// # Errors
///
/// An atom's element has no carried mass number.
pub fn nuclei(molecule: &Molecule) -> Result<Vec<GaussianCharge>> {
    molecule
        .atoms()
        .iter()
        .zip(point_charges(molecule))
        .map(|(atom, charge)| {
            let z = nuclear_charge(atom);
            let mass = u32::try_from(z)
                .ok()
                .and_then(mass_number)
                .ok_or_else(|| Error::config(format!("no mass number for Z = {z}")))?;
            Ok(GaussianCharge {
                charge,
                zeta: zeta(mass),
            })
        })
        .collect()
}

/// The point charges and the exponents of `charges`, as the pass takes
/// them.
pub(crate) fn split(charges: &[GaussianCharge]) -> (Vec<PointCharge>, Vec<f64>) {
    charges.iter().map(|g| (g.charge, g.zeta)).unzip()
}

/// `V(μ, ν) = -sum_C Z_C <μ| v_C |ν>` of `basis` in the field of the
/// Gaussian `charges`, column-major `n × n` (`n = nao_sphe`), symmetric;
/// PySCF's `int1e_nuc` under `nucmod = 'G'`. Place `basis`
/// `primitive_normalized()`, as `crate::pvp::components`.
#[must_use]
pub fn potential(basis: &BasisSet, charges: &[GaussianCharge]) -> Vec<f64> {
    let (points, zetas) = split(charges);
    let [v] = pass(
        basis,
        &points,
        Some(&zetas),
        [(UNDIFFERENTIATED, UNDIFFERENTIATED)],
    );
    v
}

/// The nine `G_ab(μ, ν) = -sum_C Z_C <∂_a μ| v_C |∂_b ν>` of `basis` in
/// the field of the Gaussian `charges`, laid out as
/// `crate::pvp::components`' (`G_ab` at `crate::pvp::index(a, b)`); fold
/// them with `crate::pvp::pvp` and `crate::pvp::pvxp`. A single charge
/// gives that nucleus's term.
#[must_use]
pub fn components(basis: &BasisSet, charges: &[GaussianCharge]) -> [Vec<f64>; 9] {
    let (points, zetas) = split(charges);
    pass(basis, &points, Some(&zetas), NINE)
}

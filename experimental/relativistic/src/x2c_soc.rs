//! The one-electron spin-orbit operator under the spin-free X2C picture
//! change, with Boettger's screened-nuclear scaling (#5460;
//! `notes/x2c_soc.md` is the account).
//!
//! **The operator.** The modified Dirac problem's small-component block is
//! `W = (σ·p) V (σ·p) = p·Vp + i σ·(pV×p)`. The spin-free X2C
//! ([`crate::x2c`]) keeps `p·Vp`; to first order in the rest, the
//! decoupled Hamiltonian gains `R† X† (i σ·(pV×p) / 4c²) X R`. With
//! `σ = 2s` that is `i Σ_k s_k h^k`,
//!
//! ```text
//! h^k = R† X† (pV×p)_k X R / 2c²        over the uncontracted primitives,
//! ```
//!
//! the slot [`crate::soc`] takes (`H^SO = i Σ_k h^k T^k`): three real
//! antisymmetric matrices, which become [`crate::soc::breit_pauli`]'s
//! `(α²/2) (pV×p)_k` as `X, R → 1`. `X` and `R` are the molecule's
//! ([`Source::Molecular`], [`crate::x2c::x2c_parts`]) or the atom-diagonal
//! ones ([`Source::Atomic`], [`crate::dlu::dlu_parts`]).
//!
//! **The screening** ([`Scaling::Snso`]): each element of `h^k`, over the
//! uncontracted primitives before the contraction, times
//! [`snso_factor`]`(l_μ, Z_μ, l_ν, Z_ν) = 1 − √(Q(l_μ) Q(l_ν) / (Z_μ Z_ν))`,
//! `Q(l) = l(l+1)(2l+1)/3` (0, 2, 10, 28, …), `Z` the bare charge of the
//! nucleus the function sits on: Boettger's screened-nuclear spin-orbit
//! (SNSO) approximation to the two-electron terms. The factor is symmetric
//! in `μ ↔ ν`, so each matrix stays antisymmetric.
//!
//! Matrices are column-major `Vec<f64>`, `N × N` over the uncontracted set,
//! `n × n` over the contracted one.

use contracts::debug_requires;
use faer::MatRef;
use fb_basis::BasisStamp;
use fb_basis::molecule::{Molecule, nuclear_charge};
use fb_core::error_handling::Result;
use fb_integrals_host::v_potential_en::point_charges;

use crate::dlu::{Decoupling, dlu_parts};
use crate::molecules::uncontracted;
use crate::pvp::{components, pvxp};
use crate::x2c::{Uncontraction, uncontraction, x2c_parts};

/// Where `X` and `R` come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// The molecule's decoupling, [`crate::x2c::x2c_parts`].
    Molecular,
    /// The atom-diagonal `X` (and `R`, as the variant says),
    /// [`crate::dlu::dlu_parts`].
    Atomic(Decoupling),
}

/// Whether the screened-nuclear factor is applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scaling {
    /// The picture-changed bare-nucleus operator.
    Bare,
    /// Each uncontracted element times [`snso_factor`].
    Snso,
}

/// The operator over a molecule's uncontracted set, and the contraction.
#[derive(Clone, Debug)]
pub struct X2cSoc {
    /// The uncontracted set and `P`.
    pub uncontraction: Uncontraction,
    /// `h^x, h^y, h^z` over the uncontracted set, scaled as asked, each
    /// column-major `N × N`, real antisymmetric.
    pub h: [Vec<f64>; 3],
}

impl X2cSoc {
    /// `Pᵀ h^k P` for each k: the operator over the stamp's contracted
    /// functions, what [`crate::soc::active`] takes.
    #[must_use]
    pub fn contracted(&self) -> [Vec<f64>; 3] {
        self.h.each_ref().map(|h| self.uncontraction.contract(h))
    }
}

/// Boettger's screening factor of one uncontracted element,
/// `1 − √(Q(l_μ) Q(l_ν) / (Z_μ Z_ν))`, `Q(l) = l(l+1)(2l+1)/3`.
#[must_use]
#[debug_requires(l_mu >= 0 && l_nu >= 0, "an angular momentum is not negative")]
#[debug_requires(z_mu > 0.0 && z_nu > 0.0, "a nuclear charge is positive")]
pub fn snso_factor(l_mu: i32, z_mu: f64, l_nu: i32, z_nu: f64) -> f64 {
    let q = |l: i32| f64::from(l * (l + 1) * (2 * l + 1)) / 3.0;
    1.0 - (q(l_mu) * q(l_nu) / (z_mu * z_nu)).sqrt()
}

/// `stamp`'s picture-changed spin-orbit operator on `molecule` at speed of
/// light `c` ([`X2cSoc`]): `h^k = Rᵀ Xᵀ (pV×p)_k X R / 2c²` over the
/// uncontracted set, bare point nuclei, `X` and `R` from `source`, then
/// `scaling`.
///
/// # Errors
///
/// [`crate::x2c::x2c_parts`]' or [`crate::dlu::dlu_parts`]', as `source`
/// says.
#[debug_requires(c > 0.0, "c is a speed")]
pub fn x2c_soc(
    stamp: &BasisStamp,
    molecule: &Molecule,
    c: f64,
    source: Source,
    scaling: Scaling,
) -> Result<X2cSoc> {
    let charges = point_charges(molecule);
    let (uncontraction, x, r) = match source {
        Source::Molecular => {
            let u = uncontraction(stamp, molecule)?;
            let parts = x2c_parts(&u.basis, &charges, c)?;
            (u, parts.x, parts.r)
        }
        Source::Atomic(decoupling) => {
            let parts = dlu_parts(stamp, molecule, c, decoupling)?;
            (parts.uncontraction, parts.x, parts.r)
        }
    };
    let n = uncontraction.n_uncontracted;
    let xr = MatRef::from_column_major_slice(&x, n, n) * MatRef::from_column_major_slice(&r, n, n);
    let scale = faer::Scale(0.5 / (c * c));
    let mut h = pvxp(&components(&uncontraction.basis, &charges)).map(|g| {
        let g = MatRef::from_column_major_slice(&g, n, n);
        let m = xr.transpose() * g * &xr * scale;
        (0..n * n).map(|k| m[(k % n, k / n)]).collect::<Vec<f64>>()
    });
    if scaling == Scaling::Snso {
        let labels = ao_labels(stamp, molecule);
        for m in &mut h {
            for (j, &(l_nu, z_nu)) in labels.iter().enumerate() {
                for (i, &(l_mu, z_mu)) in labels.iter().enumerate() {
                    m[i + n * j] *= snso_factor(l_mu, z_mu, l_nu, z_nu);
                }
            }
        }
    }
    Ok(X2cSoc { uncontraction, h })
}

/// Each uncontracted AO's `(l, Z)`, in [`crate::x2c::uncontraction`]'s
/// order: atom by atom, [`uncontracted`]'s shells of the atom's element,
/// `2l + 1` functions each. An element the stamp lacks has no AOs here;
/// [`uncontraction`] has already refused it.
fn ao_labels(stamp: &BasisStamp, molecule: &Molecule) -> Vec<(i32, f64)> {
    let loose = uncontracted(stamp);
    let mut out = Vec::new();
    for atom in molecule.atoms() {
        let z = nuclear_charge(atom);
        for shell in loose.shells_for(z).unwrap_or_default() {
            let l = shell.angular_momentum();
            out.extend(std::iter::repeat_n(
                (l, f64::from(z)),
                shell.function_count_sphe() as usize,
            ));
        }
    }
    out
}

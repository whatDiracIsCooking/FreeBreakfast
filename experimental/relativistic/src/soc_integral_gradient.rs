//! The integral-derivative term of a spin-orbit coupling at fixed
//! densities (#5641; `notes/soc_integral_gradient.md` is the account): for
//! three AO matrices `P^k`, k = x, y, z,
//!
//! ```text
//! g_A = Σ_k Σ_μν P^k_μν ∂h^k_μν/∂R_A,
//! ```
//!
//! `3 n_atom` numbers at `3 A + k`, with `h^k` one of three operators
//! ([`Operator`]). In use `P^k` is a transition spin density folded to the
//! AO basis with the weights [`crate::soc::block`] gives each component;
//! here it is any real triple (only each matrix's antisymmetric part
//! counts, `h^k` being antisymmetric).
//!
//! - **Breit–Pauli** ([`crate::soc::breit_pauli`]): `h^k = (pV×p)_k / 2c²`
//!   in the field of the charges [`crate::soc::nuclear_charges`] gives,
//!   effective ones included, so the term is
//!   [`crate::pvp_gradient::pvxp_gradient`] at `P^k / 2c²` and those
//!   charges. An effective charge moves with its atom like the bare one.
//! - **AMFI** ([`crate::amfi::operator`]): the Breit–Pauli operator at the
//!   bare charges plus each atom's block on its diagonal. A block is built
//!   from one atom's shells, one-centre integrals only, and that atom's
//!   spherical free-atom density, over full shells: it is invariant under
//!   translating the atom and, the shells being full and the density
//!   spherical, under rotating it. Moving the nuclei translates each atom's
//!   centre and nothing else, so the blocks do not change with the
//!   geometry and the term is the bare Breit–Pauli one alone. `tests/soc_integral_gradient.rs` holds the AMFI operator
//!   minus the Breit–Pauli one fixed between two geometries rather than
//!   assume it.
//! - **The picture-changed operator, atom-diagonal decoupling**
//!   ([`crate::x2c_soc::x2c_soc`] with `Source::Atomic(Decoupling::Dlu)`):
//!   `h^k = Pᵀ (F ⊙ Rᵀ Xᵀ (pV×p)_k X R) P / 2c²` over the uncontracted
//!   primitives, `P` the contraction, `F` the SNSO factors (all ones for
//!   `Scaling::Bare`). `X` and `R` are each atom's own and move with it
//!   rigidly, and `F` depends only on each primitive's `l` and nucleus, so
//!   with `D^k = P P^k Pᵀ`
//!
//!   ```text
//!   g_A = Σ_k Σ (X R (F ⊙ D^k) Rᵀ Xᵀ / 2c²) ⊙ ∂(pV×p)_k/∂R_A,
//!   ```
//!
//!   one [`crate::pvp_gradient::pvxp_gradient`] over the uncontracted set,
//!   no response, as [`crate::dlu_gradient`] treats `W`.
//!   `Decoupling::AtomicX` is refused: its `R` is the molecule's. The
//!   molecular-X2C source's derivative, with the response of `X` and `R`,
//!   is not here.

use contracts::debug_requires;
use faer::{Mat, MatRef};
use fb_basis::molecule::{Molecule, nuclear_charge};
use fb_basis::{BasisSet, BasisStamp};
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_integrals_host::v_potential_en::{PointCharge, point_charges};

use crate::dlu::{Decoupling, dlu_parts};
use crate::molecules::uncontracted;
use crate::pvp_gradient::pvxp_gradient;
use crate::soc::nuclear_charges;
use crate::x2c_soc::{Scaling, snso_factor};

/// Which spin-orbit operator `h^k` is differentiated.
#[derive(Clone, Copy, Debug)]
pub enum Operator<'a> {
    /// [`crate::soc::breit_pauli`] at
    /// [`crate::soc::nuclear_charges`]`(molecule, effective)`: `(Z, Z_eff)`
    /// pairs, empty for the bare charges.
    BreitPauli {
        /// The effective charges, as [`crate::soc::nuclear_charges`] takes
        /// them.
        effective: &'a [(u8, f64)],
    },
    /// [`crate::amfi::operator`]: the bare Breit–Pauli term (the atoms'
    /// blocks do not move; the module's doc).
    Amfi,
    /// [`crate::x2c_soc::x2c_soc`] of `stamp` with
    /// `Source::Atomic(decoupling)` and `scaling`, contracted. Only
    /// [`Decoupling::Dlu`] is taken.
    X2c {
        /// The stamp `basis` is placed from.
        stamp: &'a BasisStamp,
        /// The atom-diagonal decoupling's `R`.
        decoupling: Decoupling,
        /// Bare or SNSO-scaled.
        scaling: Scaling,
    },
}

/// `Σ_k Σ_μν P^k_μν ∂h^k_μν/∂R_A` of `operator` on `molecule` at speed of
/// light `c`: `3 n_atom` numbers, atom `A`'s coordinate `k` at `3 A + k`.
/// `basis` is the working (contracted) basis placed on `molecule`, and
/// each `p[k]` is column-major `n × n` over it; for [`Operator::X2c`] it is
/// `stamp` placed, primitive-normalized.
///
/// # Errors
///
/// For [`Operator::X2c`]: [`Error::config`] if the decoupling is
/// [`Decoupling::AtomicX`] (its `R` has a response this term does not
/// carry) or `stamp` does not give `basis`'s function count, and
/// [`crate::dlu::dlu_parts`]' errors.
#[debug_requires(c > 0.0, "c is a speed")]
#[debug_requires(
    eq!(basis.natoms() as usize, molecule.atoms().len()),
    "basis is placed on molecule"
)]
#[debug_requires(
    p.iter().all(|m| m.len() == (basis.nao_sphe() as usize).pow(2)),
    "each P^k is n × n over basis"
)]
pub fn soc_integral_gradient(
    operator: Operator<'_>,
    basis: &BasisSet,
    molecule: &Molecule,
    c: f64,
    p: &[Vec<f64>; 3],
) -> Result<Vec<f64>> {
    let scale = 0.5 / (c * c);
    match operator {
        Operator::BreitPauli { effective } => Ok(breit_pauli(
            basis,
            &nuclear_charges(molecule, effective),
            scale,
            p,
        )),
        Operator::Amfi => Ok(breit_pauli(
            basis,
            &nuclear_charges(molecule, &[]),
            scale,
            p,
        )),
        Operator::X2c {
            stamp,
            decoupling,
            scaling,
        } => {
            if decoupling == Decoupling::AtomicX {
                return Err(Error::config(
                    "the spin-orbit integral gradient takes Decoupling::Dlu: AtomicX's R is \
                     the molecule's and has a response",
                ));
            }
            let parts = dlu_parts(stamp, molecule, c, decoupling)?;
            let u = &parts.uncontraction;
            if u.n_contracted != basis.nao_sphe() as usize {
                return Err(Error::config(
                    "the stamp of Operator::X2c does not give the basis's function count",
                ));
            }
            let (big, small) = (parts.n, u.n_contracted);
            let contraction = MatRef::from_column_major_slice(&u.p, big, small);
            let xr = MatRef::from_column_major_slice(&parts.x, big, big)
                * MatRef::from_column_major_slice(&parts.r, big, big);
            let factors = match scaling {
                Scaling::Bare => None,
                Scaling::Snso => Some(snso_factors(stamp, molecule)),
            };
            let weights = p.each_ref().map(|pk| {
                let pk = MatRef::from_column_major_slice(pk, small, small);
                let mut d = contraction * pk * contraction.transpose();
                if let Some(f) = &factors {
                    for j in 0..big {
                        for i in 0..big {
                            d[(i, j)] *= f[i + big * j];
                        }
                    }
                }
                to_vec(&(&xr * d * xr.transpose() * faer::Scale(scale)))
            });
            let [x, y, z] = weights.each_ref().map(|w| Some(&w[..]));
            Ok(pvxp_gradient(&u.basis, &point_charges(molecule), [x, y, z]))
        }
    }
}

/// `pvxp_gradient` at `scale · P^k` and `charges`.
fn breit_pauli(
    basis: &BasisSet,
    charges: &[PointCharge],
    scale: f64,
    p: &[Vec<f64>; 3],
) -> Vec<f64> {
    let [x, y, z] = p.each_ref().map(|m| Some(&m[..]));
    pvxp_gradient(basis, charges, [x, y, z])
        .into_iter()
        .map(|g| scale * g)
        .collect()
}

/// [`snso_factor`] of every uncontracted pair, column-major `N × N`, in
/// [`crate::x2c::uncontraction`]'s order: atom by atom, [`uncontracted`]'s
/// shells of the atom's element, `2l + 1` functions each (`x2c_soc`'s own
/// labels, which are private to it).
fn snso_factors(stamp: &BasisStamp, molecule: &Molecule) -> Vec<f64> {
    let loose = uncontracted(stamp);
    let mut labels = Vec::new();
    for atom in molecule.atoms() {
        let z = nuclear_charge(atom);
        for shell in loose.shells_for(z).unwrap_or_default() {
            labels.extend(std::iter::repeat_n(
                (shell.angular_momentum(), f64::from(z)),
                shell.function_count_sphe() as usize,
            ));
        }
    }
    let mut out = Vec::with_capacity(labels.len() * labels.len());
    for &(l_nu, z_nu) in &labels {
        for &(l_mu, z_mu) in &labels {
            out.push(snso_factor(l_mu, z_mu, l_nu, z_nu));
        }
    }
    out
}

/// `m`'s elements, column-major.
fn to_vec(m: &Mat<f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        out.extend(m.col(j).iter().copied());
    }
    out
}

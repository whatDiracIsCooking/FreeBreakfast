//! The nuclear gradient of a spin-orbit coupling and of a spin-orbit level
//! over SA-CASSCF orbitals shared by singlets and triplets, one Z-vector
//! solve each (#6177), over the nonrelativistic or the DLU core Hamiltonian
//! (#6180). `notes/soc_sa_adjoint.md` is the account, with the map onto
//! `fb-mcscf`'s Z-vector.
//!
//! The scalar X is an [`Adjoint`] at a point whose orbitals are the
//! SA-CASSCF's, as in [`crate::soc_sa_tangent`], whose derivative along a
//! direction is
//!
//! ```text
//! dX/dt = explicit · d + ½ ⟨g, U⟩ + Σ_I ⟨r_I, dc_I/dt⟩ + Σ_I w_I dE_I/dt.
//! ```
//!
//! The responses solve one symmetric system, so its solve at the
//! right-hand sides `(g, r_I, w_I)` stands for all `3 n_atom` of them. The
//! three are [`Adjoint::orbital_rhs`], [`Adjoint::ci_rhs`] and
//! [`Adjoint::weights`]; the solve is `reference/sa_response.py
//! --adjoint`'s (`notes/sa_response.md`), which returns [`Multipliers`].
//! [`gradient`] contracts them:
//!
//! ```text
//! dX/dR = explicit + ⟨C P Cᵀ, ∂h⟩ + ⟨C W Cᵀ, ∂S⟩ + generator,
//! ```
//!
//! P the density, h the core Hamiltonian ([`CoreHamiltonian`]), W the
//! overlap's multiplier and the generator's part the two-electron
//! derivative and the nuclear repulsion. The operator's own derivative and
//! the reorthonormalization are the explicit term. The scalar does not hold
//! h: it enters by the solve's matrix and here, where P meets `∂h`.

use contracts::debug_requires;
use faer::MatRef;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_integrals_host::s_overlap_gradient::overlap_gradient;

use crate::dlu::DluParts;
use crate::dlu_gradient::dlu_gradient;
use crate::soc_adjoint::{Adjoint, Multipliers};
use crate::soc_tangent::Point;

/// The spin-free one-electron Hamiltonian the point's orbitals, vectors and
/// energies are of.
#[derive(Clone, Copy, Debug)]
pub enum CoreHamiltonian<'a> {
    /// `T + V`.
    Nonrelativistic,
    /// [`crate::dlu::dlu_parts`] on the point's molecule, of the stamp its
    /// basis is placed from and at its speed of light, with
    /// [`crate::dlu::Decoupling::Dlu`].
    Dlu(&'a DluParts),
}

/// The whole nuclear gradient of `scalar`, built at `point`: `3 n_atom` at
/// `3 A + k`, from the multipliers of its one solve over the SA-CASSCF's
/// response equations under `core`.
///
/// # Errors
///
/// [`dlu_gradient`]'s, for [`CoreHamiltonian::Dlu`].
#[debug_requires(
    match core {
        CoreHamiltonian::Nonrelativistic => true,
        CoreHamiltonian::Dlu(parts) =>
            eq!(parts.uncontraction.n_contracted, point.basis.nao_sphe() as usize),
    },
    "the DLU parts are of point's basis"
)]
#[debug_requires(
    eq!(multipliers.density.len(), (point.basis.nao_sphe() as usize).pow(2))
        && eq!(multipliers.overlap.len(), multipliers.density.len()),
    "the multipliers are nmo × nmo"
)]
#[debug_requires(
    eq!(multipliers.generator.len(), scalar.explicit().len()),
    "the generator's part is 3 n_atom"
)]
pub fn gradient(
    scalar: &Adjoint,
    point: &Point<'_>,
    core: CoreHamiltonian<'_>,
    multipliers: &Multipliers<'_>,
) -> Result<Vec<f64>> {
    let parts = match core {
        CoreHamiltonian::Nonrelativistic => return Ok(scalar.gradient(point, multipliers)),
        CoreHamiltonian::Dlu(parts) => parts,
    };
    let density = to_ao(point, multipliers.density);
    let mut g = dlu_gradient(parts, point.molecule, point.light_speed, &density)?;
    let overlap = overlap_gradient(point.basis, &to_ao(point, multipliers.overlap));
    for (a, g) in g.iter_mut().enumerate() {
        *g += scalar.explicit()[a] + overlap[a] + multipliers.generator[a];
    }
    Ok(g)
}

/// `C M Cᵀ`, all `n × n`.
fn to_ao(point: &Point<'_>, m: &[f64]) -> Vec<f64> {
    let n = point.basis.nao_sphe() as usize;
    let c = MatRef::from_column_major_slice(point.orbitals, n, n);
    let f = c * MatRef::from_column_major_slice(m, n, n) * c.transpose();
    (0..n * n).map(|k| f[(k % n, k / n)]).collect()
}

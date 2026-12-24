//! The derivative of a spin-orbit coupling and of a spin-orbit level along
//! a nuclear direction, over SA-CASSCF orbitals shared by singlets and
//! triplets (#6174; `notes/soc_sa_tangent.md` is the account).
//!
//! The scalar is an [`Adjoint`], `s_IJ` or the sum over a level set at a
//! [`crate::soc_tangent::Point`] whose orbitals are the SA-CASSCF's: its
//! partials do not know how the orbitals respond. Along `R(t) = R₀ + t d`,
//!
//! ```text
//! dX/dt = explicit · d + ½ ⟨g, U⟩ + Σ_I ⟨r_I, dc_I/dt⟩ + Σ_I w_I dE_I/dt,
//! ```
//!
//! summed over every state of the average. The responses are those of the
//! coupled orbital-CI equations (`notes/sa_response.md`), `dC/dt = C U`:
//!
//! - `U = κ − ½ Cᵀ S^t C`, κ antisymmetric and only core-active,
//!   core-external and active-external. `g` is antisymmetric, so `½ ⟨g, U⟩`
//!   is κ's part; `explicit` holds the symmetric part's.
//! - An active-active κ is redundant, and zero here. `g`'s active-active
//!   block is not: it is `Σ_I ⟨r_I| E_uv − E_vu |c_I⟩`, what the CI term
//!   already has, `dc_I/dt` carrying that rotation.
//! - `dc_I/dt` includes the rotation into the other states of its spin,
//!   which the averaged energy does not see and a single state's `r_I`
//!   does.
//!
//! The core Hamiltonian enters by the responses alone, so nothing here
//! names it. This module solves nothing. Every matrix is column-major,
//! `[p + n q]`.

use contracts::debug_requires;
use fb_core::eq;

use crate::soc_adjoint::Adjoint;
use crate::soc_tangent::Point;

/// The SA-CASSCF's responses along one direction.
#[derive(Clone, Copy, Debug)]
pub struct Response<'a> {
    /// `U`, `nmo × nmo`: `dC/dt = C U`.
    pub u: &'a [f64],
    /// `dc_I/dt` of every state at fixed determinants, in the scalar's
    /// states' order, each in its vector's layout.
    pub ci: &'a [Vec<f64>],
    /// `dE_I/dt` of every state's spin-free total energy, in that order.
    pub energies: &'a [f64],
}

/// `dX/dt` along one direction, term by term.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Terms {
    /// The operator's own derivative and the reorthonormalization's,
    /// [`Adjoint::explicit`] along the direction.
    pub explicit: f64,
    /// `½ ⟨g, U⟩`.
    pub rotation: f64,
    /// `Σ_I ⟨r_I, dc_I/dt⟩`.
    pub ci: f64,
    /// `Σ_I w_I dE_I/dt`, zero for a coupling.
    pub energy: f64,
}

impl Terms {
    /// `dX/dt`, the sum of the terms.
    #[must_use]
    pub fn total(&self) -> f64 {
        self.explicit + self.rotation + self.ci + self.energy
    }
}

/// `dX/dt` of `scalar`, built at `point`, along `direction` (`3 n_atom`, row `3 A + k`) with
/// the responses along it.
#[must_use]
#[debug_requires(eq!(direction.len(), scalar.explicit().len()), "the direction is 3 n_atom")]
#[debug_requires(
    eq!(response.u.len(), point.orbitals.len()),
    "U is nmo × nmo, nmo = nao"
)]
#[debug_requires(eq!(response.ci.len(), scalar.ci_rhs().len()), "one CI response per state")]
#[debug_requires(
    response.ci.iter().zip(scalar.ci_rhs()).all(|(c, r)| c.len() == r.len()),
    "each CI response has its vector's length"
)]
#[debug_requires(
    eq!(response.energies.len(), scalar.weights().len()),
    "one energy derivative per state"
)]
pub fn along(
    scalar: &Adjoint,
    point: &Point<'_>,
    direction: &[f64],
    response: &Response<'_>,
) -> Terms {
    Terms {
        explicit: dot(scalar.explicit(), direction),
        rotation: rotation(scalar.orbital_rhs(), point, response.u),
        ci: scalar
            .ci_rhs()
            .iter()
            .zip(response.ci)
            .map(|(r, c)| dot(r, c))
            .sum(),
        energy: dot(scalar.weights(), response.energies),
    }
}

/// `½ ⟨g, U⟩` from `g`'s active columns, the rest of `g` their negated
/// transpose in the active rows and zero.
fn rotation(columns: &[f64], point: &Point<'_>, u: &[f64]) -> f64 {
    let n = point.basis.nao_sphe() as usize;
    let active = point.ncore..point.ncore + columns.len() / n;
    let mut sum = 0.0;
    for (column, q) in columns.chunks_exact(n).zip(active.clone()) {
        for (p, g) in column.iter().enumerate() {
            // An active-active element is among the columns twice.
            let share = if active.contains(&p) { 0.25 } else { 0.5 };
            sum += share * g * (u[p + n * q] - u[q + n * p]);
        }
    }
    sum
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

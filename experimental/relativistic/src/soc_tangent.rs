//! The total derivative of a spin-orbit coupling along a nuclear direction
//! (#5649; `notes/soc_tangent.md` is the account): of
//! [`crate::soc_partials`]' `s_IJ = Σ_{M,M'} |⟨I,M| H^SO |J,M'⟩|²` along
//! `R(t) = R₀ + t d`, by the chain rule over pieces that each passed their
//! own check:
//!
//! ```text
//! d s_IJ/dt = Σ_k ⟨P^k, dh^k/dt⟩                         the integral term
//!           + ½ ⟨g, A⟩                                    the rotation
//!           + ½ ⟨g^σ, σ⟩,  σ = −½ Cᵀ S^t C               the reorthonormalization
//!           + ⟨∂s/∂c_I, dc_I/dt⟩ + ⟨∂s/∂c_J, dc_J/dt⟩    the CI responses
//! ```
//!
//! `P^k` is [`Coupling::operator_gradient`], contracted with the operator's
//! nuclear derivative by
//! [`crate::soc_integral_gradient::soc_integral_gradient`]. The orbital
//! response is `dC/dt = C U` (`notes/soc_harness.md`), and `U` is no
//! rotation, since the AO basis moves with the atoms: `U + Uᵀ = −Cᵀ S^t C`.
//! Its antisymmetric part `A = (U − Uᵀ) / 2` is a rotation, which
//! [`Coupling::orbital_gradient`]'s `g` takes; its symmetric part `σ` is
//! fixed by the overlap's derivative alone, and [`symmetric_gradient`]'s
//! `g^σ` takes it. With `⟨g^σ, Cᵀ S^t C⟩ = ⟨C g^σ Cᵀ, S^t⟩`, that term is
//! the overlap's nuclear derivative contracted with `−¼ C g^σ Cᵀ`, a
//! gradient over the atoms like the integral term's. The responses `U` and
//! `dc/dt` are the caller's: this module solves nothing.
//!
//! Every matrix is column-major, `[p + n q]`.

use contracts::debug_requires;
use faer::{Mat, MatRef};
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_integrals_host::s_overlap::overlap;
use fb_integrals_host::s_overlap_gradient::overlap_gradient;

use crate::linalg::unpack_lower;
use crate::soc_integral_gradient::{Operator, soc_integral_gradient};
use crate::soc_partials::Coupling;
use crate::spin_rdm::CiVector;

/// `∂s_IJ/∂σ` at σ = 0 for `C → C (1 + σ)`, σ symmetric over all `nmo`
/// orbitals: the symmetric `nmo × nmo` `g^σ` with
/// `d s_IJ = ½ Σ_pq g^σ_pq σ_pq`.
///
/// `pair` is the coupling at `orbitals` (`nao × nmo`, `nmo = nao`) and the
/// AO triple `h_ao`, and `overlap` (`nao × nao`) the metric the orbitals
/// are orthonormal in, which gives `C⁻¹ = Cᵀ S`. With `P^k` the operator
/// gradient, a general `C → C (1 + M)` moves `P^k`'s orbitals to
/// `C M C⁻¹ P^k + P^k C⁻ᵀ Mᵀ Cᵀ`, so `d s = Σ_pq G_pq M_pq` with
/// `G = Cᵀ X S C`, `X = Σ_k (h^k P^kᵀ + h^kᵀ P^k)`, and `g^σ = G + Gᵀ`
/// (the rotation's `g` is `G − Gᵀ`).
#[must_use]
#[debug_requires(eq!(orbitals.len(), nao * nao), "the orbitals are square, nao × nao")]
#[debug_requires(eq!(overlap.len(), nao * nao), "the overlap is nao × nao")]
#[debug_requires(
    h_ao.iter().all(|h| h.len() == nao * nao),
    "each h^k is nao × nao"
)]
#[debug_requires(
    orthonormal(orbitals, overlap, nao),
    "the orbitals are orthonormal in the overlap, Cᵀ S C = 1"
)]
pub fn symmetric_gradient(
    pair: &Coupling,
    orbitals: &[f64],
    nao: usize,
    h_ao: &[Vec<f64>; 3],
    overlap: &[f64],
) -> Vec<f64> {
    let view = |m| MatRef::from_column_major_slice(m, nao, nao);
    let p = pair.operator_gradient();
    let mut x = Mat::<f64>::zeros(nao, nao);
    for (h, pk) in h_ao.iter().zip(&p) {
        let (h, pk) = (view(h.as_slice()), view(pk.as_slice()));
        x += h * pk.transpose() + h.transpose() * pk;
    }
    let c = view(orbitals);
    let g = c.transpose() * x * view(overlap) * c;
    let mut out = vec![0.0; nao * nao];
    for q in 0..nao {
        for r in 0..nao {
            out[r + nao * q] = g[(r, q)] + g[(q, r)];
        }
    }
    out
}

/// The point a coupling is differentiated at: the molecule, its working
/// basis, the operator and its AO triple, and the orbitals.
#[derive(Clone, Copy, Debug)]
pub struct Point<'a> {
    /// The contracted working basis placed on `molecule`,
    /// primitive-normalized (`TestMolecule::basis`).
    pub basis: &'a BasisSet,
    /// The molecule `basis` is placed on.
    pub molecule: &'a Molecule,
    /// The speed of light the operator was built at.
    pub light_speed: f64,
    /// Which operator `h_ao` is, for its integral term.
    pub operator: Operator<'a>,
    /// The operator's AO triple at the point, `nao × nao` each.
    pub h_ao: &'a [Vec<f64>; 3],
    /// All the orbitals `C`, `nao × nao`, `Cᵀ S C = 1`.
    pub orbitals: &'a [f64],
    /// The core orbitals before the active ones.
    pub ncore: usize,
}

/// The responses along one direction: `dC/dt = C U` and the CI vectors'
/// derivatives at fixed determinants.
#[derive(Clone, Copy, Debug)]
pub struct Response<'a> {
    /// `U`, `nmo × nmo`.
    pub u: &'a [f64],
    /// `[dc_I/dt, dc_J/dt]`, each in its vector's layout, in the pair's
    /// order.
    pub ci: [&'a [f64]; 2],
}

/// One coupling's direction-free pieces: every partial at the point and
/// the two gradients over the atoms.
#[derive(Clone, Debug)]
pub struct Tangent {
    nmo: usize,
    value: f64,
    /// `Σ_k ⟨P^k, ∂h^k/∂R_A⟩`, `3 n_atom`.
    integral: Vec<f64>,
    /// `−¼ Σ ⟨C g^σ Cᵀ, ∂S/∂R_A⟩`, `3 n_atom`.
    reorthonormalization: Vec<f64>,
    /// [`Coupling::orbital_gradient`].
    rotation: Vec<f64>,
    /// [`Coupling::ci_gradient`].
    ci: [Vec<f64>; 2],
}

/// `d s_IJ/dt` along one direction, term by term.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Terms {
    /// `Σ_k ⟨P^k, dh^k/dt⟩`.
    pub integral: f64,
    /// `½ ⟨g, A⟩`, `A` the antisymmetric part of `U`.
    pub rotation: f64,
    /// `½ ⟨g^σ, −½ Cᵀ S^t C⟩`.
    pub reorthonormalization: f64,
    /// `⟨∂s/∂c_I, dc_I/dt⟩` and `⟨∂s/∂c_J, dc_J/dt⟩`.
    pub ci: [f64; 2],
}

impl Terms {
    /// `d s_IJ/dt`, the sum of the terms.
    #[must_use]
    pub fn total(&self) -> f64 {
        self.integral + self.rotation + self.reorthonormalization + self.ci[0] + self.ci[1]
    }
}

impl Tangent {
    /// The pieces of the coupling of `bra` and `ket` at `point`.
    ///
    /// # Errors
    ///
    /// [`soc_integral_gradient`]'s.
    #[debug_requires(eq!(point.orbitals.len(), nao(point) * nao(point)), "C is nao × nao")]
    pub fn new(point: &Point<'_>, bra: &CiVector, ket: &CiVector) -> Result<Self> {
        let n = nao(point);
        let pair = Coupling::new(point.orbitals, n, point.ncore, point.h_ao, bra, ket);
        let p = pair.operator_gradient();
        let integral = soc_integral_gradient(
            point.operator,
            point.basis,
            point.molecule,
            point.light_speed,
            &p,
        )?;
        let s = unpack_lower(n, &overlap(point.basis));
        let sigma = symmetric_gradient(&pair, point.orbitals, n, point.h_ao, &s);
        let c = MatRef::from_column_major_slice(point.orbitals, n, n);
        let folded = c * MatRef::from_column_major_slice(&sigma, n, n) * c.transpose();
        let folded: Vec<f64> = (0..n * n).map(|k| folded[(k % n, k / n)]).collect();
        let reorthonormalization = overlap_gradient(point.basis, &folded)
            .into_iter()
            .map(|x| -0.25 * x)
            .collect();
        Ok(Self {
            nmo: n,
            value: pair.value(),
            integral,
            reorthonormalization,
            rotation: pair.orbital_gradient(),
            ci: pair.ci_gradient(),
        })
    }

    /// `s_IJ` at the point.
    #[must_use]
    pub fn value(&self) -> f64 {
        self.value
    }

    /// The direction-free gradient over the atoms, `3 n_atom` at `3 A + k`,
    /// of the integral and reorthonormalization terms together: what does
    /// not depend on a response.
    #[must_use]
    pub fn fixed_gradient(&self) -> Vec<f64> {
        self.integral
            .iter()
            .zip(&self.reorthonormalization)
            .map(|(a, b)| a + b)
            .collect()
    }

    /// `d s_IJ/dt` along `direction` (`3 n_atom`, row `3 A + k`) with the
    /// responses along it.
    #[must_use]
    #[debug_requires(eq!(direction.len(), self.integral.len()), "the direction is 3 n_atom")]
    #[debug_requires(eq!(response.u.len(), self.rotation.len()), "U is nmo × nmo")]
    #[debug_requires(
        eq!(response.ci[0].len(), self.ci[0].len()) && eq!(response.ci[1].len(), self.ci[1].len()),
        "each CI response has its vector's length"
    )]
    pub fn along(&self, direction: &[f64], response: &Response<'_>) -> Terms {
        let n = self.nmo;
        let u = response.u;
        let mut rotation = 0.0;
        for q in 0..n {
            for p in 0..n {
                let a = 0.5 * (u[p + n * q] - u[q + n * p]);
                rotation += self.rotation[p + n * q] * a;
            }
        }
        Terms {
            integral: dot(&self.integral, direction),
            rotation: 0.5 * rotation,
            reorthonormalization: dot(&self.reorthonormalization, direction),
            ci: [0, 1].map(|i| dot(&self.ci[i], response.ci[i])),
        }
    }
}

/// The function count of `point`'s basis.
fn nao(point: &Point<'_>) -> usize {
    point.basis.nao_sphe() as usize
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Whether `Cᵀ S C = 1` to 1e-8, for the contract.
fn orthonormal(orbitals: &[f64], overlap: &[f64], nao: usize) -> bool {
    let c = MatRef::from_column_major_slice(orbitals, nao, nao);
    let m = c.transpose() * MatRef::from_column_major_slice(overlap, nao, nao) * c;
    (0..nao).all(|q| (0..nao).all(|p| (m[(p, q)] - f64::from(u8::from(p == q))).abs() <= 1e-8))
}

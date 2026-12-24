//! The integrals' second derivatives contracted with the adjoints (#6105;
//! `../README.md`, "The Hessian", "Forward over reverse"): the derivative
//! along v of `fb_dlpno_mp2_gradient::explicit::explicit_gradient`,
//!
//! `Σ_X [ ⟨X̄^v, X^(x)⟩ + Σ_y ⟨X̄, X^(xy)⟩ v_y ]`, X the overlap, the three
//! dipoles, `(μν|K)` and the metric `(K|L)`.
//!
//! - [`explicit_hessian`]: the second term's matrix over x and y, integral
//!   by integral, formed once for every direction.
//! - [`explicit_gradient_tangent`]: the sum, along one.
//!
//! `notes/explicit.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::primitives::lower_index;
use fb_dlpno_mp2::linalg::{matmul, unpack_lower};
use fb_dlpno_mp2_gradient::explicit::{ExplicitGradient, explicit_gradient};
use fb_dlpno_mp2_gradient::frozen::Integrals;
use fb_dlpno_mp2_gradient::orbitals::FrozenAdjoint;
use fb_host_scf::three_center_gradient::atoms_of;
use fb_host_scf::three_center_hessian::contract_gamma;
use fb_integrals_host::df_metric_hessian::metric_hessian;
use fb_integrals_host::r_moment_hessian::moment_hessian;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;

use crate::pno::add;

/// `Σ ⟨X̄, X^(xy)⟩` at fixed adjoints, integral by integral, each a
/// symmetric `3N × 3N` matrix in hartree per bohr², x and y at `x + 3N y`,
/// atom A's axis k at `3 A + k`. The fields are [`ExplicitGradient`]'s.
#[derive(Clone, Debug)]
pub struct ExplicitHessian {
    /// The overlap's.
    pub overlap: Vec<f64>,
    /// The dipoles', about the fixed origin.
    pub dipoles: Vec<f64>,
    /// The three-centre integrals', on every centre.
    pub three_center: Vec<f64>,
    /// The Coulomb metric's.
    pub metric: Vec<f64>,
}

impl ExplicitHessian {
    /// The four terms, by [`ExplicitGradient::terms`]' names.
    #[must_use]
    pub fn terms(&self) -> [(&'static str, &[f64]); 4] {
        [
            ("overlap", &self.overlap),
            ("dipoles", &self.dipoles),
            ("three-centre", &self.three_center),
            ("metric", &self.metric),
        ]
    }

    /// Their sum.
    #[must_use]
    pub fn total(&self) -> Vec<f64> {
        let mut sum = vec![0.0; self.overlap.len()];
        for (_, term) in self.terms() {
            add(&mut sum, 1.0, term);
        }
        sum
    }
}

/// `adjoint` contracted with the second derivatives of `integrals`' four
/// integrals, both at one geometry; `origin` is the dipoles'
/// (`Frozen::origin`) and does not move with the atoms. Of `adjoint` the
/// overlap's, the dipoles', `gamma` and the metric's are read.
///
/// The energy-weighted density's `⟨C W̄ Cᵀ, S^(xy)⟩` is the overlap's term at
/// another matrix: a caller that wants it adds that matrix to
/// `adjoint.overlap`.
#[debug_requires(eq!(integrals.basis.natoms(), integrals.aux.natoms()), "both sets are one molecule's")]
#[debug_requires(eq!(adjoint.overlap.len(), integrals.overlap.len()), "adjoint is of these AOs")]
#[debug_requires(eq!(adjoint.dipoles.len(), integrals.dipoles.len()), "adjoint has three dipoles")]
#[debug_requires(eq!(adjoint.metric.len(), integrals.metric.len()), "adjoint is of this fitting set")]
#[must_use]
pub fn explicit_hessian(
    integrals: &Integrals,
    origin: [f64; 3],
    adjoint: &FrozenAdjoint,
) -> ExplicitHessian {
    let Integrals { basis, aux, .. } = integrals;
    let (nao, naux) = (integrals.eri.nao(), integrals.eri.naux());
    let n3 = 3 * basis.natoms() as usize;

    // `moment_hessian` contracts one matrix with all three components, c
    // fastest: each dipole's own is kept.
    let mut dipoles = vec![0.0; n3 * n3];
    for (c, m_bar) in adjoint.dipoles.chunks_exact(nao * nao).enumerate() {
        let all = moment_hessian(basis, origin, 1, m_bar);
        for (x, components) in dipoles.iter_mut().zip(all.as_chunks::<3>().0) {
            *x += components[c];
        }
    }

    // The packed adjoint holds both orders of a pair, the full matrix each.
    let mut v_bar = unpack_lower(naux, &adjoint.metric);
    v_bar.iter_mut().for_each(|x| *x *= 0.5);
    for k in 0..naux {
        v_bar[k * (naux + 1)] = adjoint.metric[lower_index(k, k)];
    }

    ExplicitHessian {
        overlap: overlap_hessian(basis, &adjoint.overlap),
        dipoles,
        three_center: contract_gamma(basis, aux, &atoms_of(aux), &adjoint.gamma),
        metric: metric_hessian(aux, &v_bar),
    }
}

/// The derivative along `v` (`3N` numbers) of `explicit_gradient(integrals,
/// origin, adjoint)`, integral by integral: `explicit_gradient` at
/// `adjoint_v`, the adjoints' own derivative, plus `hessian v`, `hessian`
/// being [`explicit_hessian`] at `adjoint`.
#[debug_requires(eq!(v.len(), 3 * integrals.basis.natoms() as usize), "v is 3N numbers")]
#[debug_requires(eq!(hessian.overlap.len(), v.len() * v.len()), "hessian is of these atoms")]
#[must_use]
pub fn explicit_gradient_tangent(
    integrals: &Integrals,
    origin: [f64; 3],
    adjoint_v: &FrozenAdjoint,
    hessian: &ExplicitHessian,
    v: &[f64],
) -> ExplicitGradient {
    let mut out = explicit_gradient(integrals, origin, adjoint_v);
    let n = v.len();
    let terms = [
        (&mut out.overlap, &hessian.overlap),
        (&mut out.dipoles, &hessian.dipoles),
        (&mut out.three_center, &hessian.three_center),
        (&mut out.metric, &hessian.metric),
    ];
    for (term, matrix) in terms {
        add(term, 1.0, &matmul(matrix, (n, n), false, v, (n, 1), false));
    }
    out
}

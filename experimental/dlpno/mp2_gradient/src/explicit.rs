//! The geometry's own term (#5764): `∂E/∂x` of the frozen energy at fixed
//! `(C_core, C_val, F_ao)`, the four integrals' adjoints each contracted
//! with that integral's nuclear derivative.
//!
//! `∂E/∂x = ⟨S̄, S^x⟩ + Σ_k ⟨M̄^k, (M^k)^x⟩ + Σ Γ_{μν,K} (μν|K)^x + ⟨V̄, V^x⟩`
//!
//! `notes/explicit.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::primitives::lower_index;
use fb_host_scf::three_center_gradient::{atoms_of, contract_gamma};
use fb_integrals_host::df_metric_gradient::metric_gradient;
use fb_integrals_host::r_moment_gradient::moment_gradient;
use fb_integrals_host::s_overlap_gradient::overlap_gradient;

use crate::frozen::Integrals;
use crate::orbitals::FrozenAdjoint;

/// `∂E/∂x` at fixed orbitals and AO Fock matrix, integral by integral, each
/// `3 N` numbers in hartree per bohr, atom A's axis k at `3 A + k`.
#[derive(Clone, Debug)]
pub struct ExplicitGradient {
    /// The overlap's.
    pub overlap: Vec<f64>,
    /// The dipoles', the localization's response, at the fixed origin.
    pub dipoles: Vec<f64>,
    /// The three-centre integrals', on every centre.
    pub three_center: Vec<f64>,
    /// The Coulomb metric's.
    pub metric: Vec<f64>,
}

impl ExplicitGradient {
    /// The four terms, by name.
    #[must_use]
    pub fn terms(&self) -> [(&'static str, &[f64]); 4] {
        [
            ("overlap", &self.overlap),
            ("dipoles", &self.dipoles),
            ("three-centre", &self.three_center),
            ("metric", &self.metric),
        ]
    }

    /// Their sum, `∂E/∂x`.
    #[must_use]
    pub fn total(&self) -> Vec<f64> {
        let terms = self.terms();
        (0..self.overlap.len())
            .map(|x| terms.iter().map(|(_, term)| term[x]).sum())
            .collect()
    }
}

/// `adjoint` contracted with the derivatives of `integrals`' four integrals,
/// both at one geometry; `origin` is the dipoles' ([`Frozen::origin`]) and
/// does not move with the atoms.
///
/// [`Frozen::origin`]: crate::frozen::Frozen::origin
#[debug_requires(eq!(integrals.basis.natoms(), integrals.aux.natoms()), "both sets are one molecule's")]
#[debug_requires(eq!(adjoint.overlap.len(), integrals.overlap.len()), "adjoint is of these AOs")]
#[debug_requires(eq!(adjoint.dipoles.len(), integrals.dipoles.len()), "adjoint has three dipoles")]
#[debug_requires(eq!(adjoint.metric.len(), integrals.metric.len()), "adjoint is of this fitting set")]
#[must_use]
pub fn explicit_gradient(
    integrals: &Integrals,
    origin: [f64; 3],
    adjoint: &FrozenAdjoint,
) -> ExplicitGradient {
    let Integrals { basis, aux, .. } = integrals;
    let n_atoms = basis.natoms() as usize;
    let (nao, naux) = (integrals.eri.nao(), integrals.eri.naux());

    // `moment_gradient` contracts one matrix with all three components, c
    // fastest: each dipole's own is kept.
    let mut dipoles = vec![0.0; 3 * n_atoms];
    for (c, m_bar) in adjoint.dipoles.chunks_exact((nao * nao).max(1)).enumerate() {
        let all = moment_gradient(basis, origin, 1, m_bar);
        for (x, row) in dipoles.iter_mut().zip(all.as_chunks::<3>().0) {
            *x += row[c];
        }
    }

    // The aux functions sit on the molecule's atoms, so `atoms` holds every
    // centre.
    let three_center = contract_gamma(basis, aux, &atoms_of(aux), &adjoint.gamma).atoms;

    // The packed adjoint holds both orders of a pair, the full matrix each.
    let mut v_bar = vec![0.0; naux * naux];
    for k in 0..naux {
        for l in 0..k {
            let half = 0.5 * adjoint.metric[lower_index(k, l)];
            v_bar[k + l * naux] = half;
            v_bar[l + k * naux] = half;
        }
        v_bar[k * (naux + 1)] = adjoint.metric[lower_index(k, k)];
    }

    ExplicitGradient {
        overlap: overlap_gradient(basis, &adjoint.overlap),
        dipoles,
        three_center,
        metric: metric_gradient(aux, &v_bar),
    }
}

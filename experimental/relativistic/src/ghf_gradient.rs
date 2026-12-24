//! The nuclear gradient of the two-component SCF (#6179;
//! `notes/ghf_gradient.md` is the account).
//!
//! [`ghf_gradient`] differentiates the energy of a converged
//! [`crate::ghf`] over [`crate::spinor_dlu`]'s core Hamiltonian, bare or
//! screened, by every atom's position. The SCF is variational in `D`, so
//! only the orthonormality responds, by the energy-weighted density
//! `W = D F D`:
//!
//! ```text
//! dE/dR = Re tr(D ∂h) − Re tr(W ∂S) + ∂E_nuc
//!         + Σ_μν,P Γ_μν,P ∂(μν|P) + Σ_PQ Ω_PQ ∂(P|Q)
//! ```
//!
//! laid out as `fb_host_scf::rhf_gradient` does. The first term is
//! [`crate::spinor_dlu_gradient`]'s; `S` is `1 ⊗ S`, so it meets `W`'s spin
//! trace, `Re (W_aa + W_bb)`. The orbital and the fitting functions both
//! move with their atoms. The screening moves with no atom and adds nothing.
//!
//! `D F D` is [`Ghf::energy_weighted_density`]'s `C f ε C†` at whole
//! occupations. It is taken from the `D` and `F` of one Fock build, the `D`
//! of every other term; `C` and `ε` are one diagonalization later, and the
//! two differ in first order of the SCF's residual.
//!
//! **The two-electron part** ([`two_electron_gradient`]). With the fitting
//! coefficients `C_P = Σ_Q (P|Q)⁻¹ (Q|μν)`, real and symmetric in `μν`:
//!
//! - the Coulomb energy sees `Q = Re (D_aa + D_bb)` alone, so its product
//!   `Γ = Q c`, `c_P = Σ Q_μν C_P,μν`, and `Ω = −½ c cᵀ` are the real SCF's
//!   at the density `Q`;
//! - the exchange energy is `−½ Σ_PQ (P|Q)⁻¹ Σ_st tr(D_st A_P D_st† A_Q)`,
//!   `A_P = (P|μν)`, as `D_ts = D_st†`. With `D_st = X + iY` the real part
//!   of each trace is `tr(X A_P Xᵀ A_Q) + tr(Y A_P Yᵀ A_Q)`: the part
//!   crossing `X` and `Y` is imaginary and falls out against its
//!   `P ↔ Q` partner. So
//!
//! ```text
//! Γ_P = − Σ_st (X_st C_P X_stᵀ + Y_st C_P Y_stᵀ),    Ω_PQ = −½ Σ_μν Γ_P,μν C_Q,μν
//! ```
//!
//! over the four spin blocks. The two `Γ` are added and meet the
//! three-centre derivatives once, nearly all of the time of a heavy atom. At `D = 1 ⊗ D' / 2`, `D'` real, that is
//! `−½ D' C_P D'`, the closed shell's.
//!
//! **Fractional occupations are refused.** The states such a run stands for
//! have energies of their own ([`crate::ghf`], "The occupations"), and none
//! of them is what this would differentiate.

use contracts::debug_requires;
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatRef, Par, c64};
use fb_basis::BasisSet;
use fb_basis::molecule::{Molecule, nuclear_repulsion_gradient};
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core::primitives::lower_index;
use fb_host_scf::jk::Fit;
use fb_host_scf::three_center_gradient::{atoms_of, contract_gamma};
use fb_integrals_host::df_gradient::{sum, two_electron_term};
use fb_integrals_host::s_overlap_gradient::overlap_gradient;
use rayon::prelude::*;

use crate::ghf::Ghf;
use crate::spinor_dlu::SpinorDlu;
use crate::spinor_dlu_gradient::spinor_dlu_gradient;

/// The terms of a [`GhfGradient`], in its order.
pub const TERMS: [&str; 4] = ["core", "overlap", "two-electron", "nuclear"];

/// A nuclear gradient and its terms, hartree/bohr, each `3 natoms` values,
/// atom `A`'s `k` at `3 A + k`.
#[derive(Clone, Debug, PartialEq)]
pub struct GhfGradient {
    /// `dE/dR`, the terms' sum.
    pub total: Vec<f64>,
    /// The terms, by the names of [`TERMS`], each signed as it adds.
    pub terms: [Vec<f64>; 4],
}

/// The nuclear gradient of `scf`, [`crate::ghf::ghf`]'s on `molecule` in
/// `basis` over `fit`, the fit of `basis` in `aux`. Its core Hamiltonian is
/// `parts`', bare ([`SpinorDlu::core_hamiltonian`]) or with a screening
/// ([`SpinorDlu::screened`]), at speed of light `c`: which of the two only
/// `scf` knows, and the gradient is the same function of it. Its error is
/// first order in the SCF's residual.
///
/// # Errors
///
/// - [`Error::config`] if an occupation of `scf` is neither 0 nor 1 (the
///   module's last paragraph);
/// - [`spinor_dlu_gradient`]'s: Gaussian nuclei.
#[debug_requires(c > 0.0, "c is a speed")]
#[debug_requires(eq!(fit.nao(), basis.nao_sphe() as usize), "basis is the fit's")]
#[debug_requires(eq!(fit.naux(), aux.nao_sphe() as usize), "aux is the fit's")]
#[debug_requires(eq!(scf.density.len(), 4 * fit.nao() * fit.nao()), "scf is over basis")]
#[debug_requires(eq!(parts.uncontraction.n_contracted, fit.nao()), "parts is over basis")]
#[debug_requires(eq!(basis.natoms(), molecule.natoms()), "basis is placed on the molecule")]
#[debug_requires(eq!(aux.natoms(), molecule.natoms()), "aux is placed on the molecule")]
pub fn ghf_gradient(
    molecule: &Molecule,
    basis: &BasisSet,
    aux: &BasisSet,
    parts: &SpinorDlu,
    c: f64,
    fit: &Fit,
    scf: &Ghf,
) -> Result<GhfGradient> {
    if let Some(f) = scf.occupations.iter().find(|&&f| f != 0.0 && f != 1.0) {
        return Err(Error::config(format!(
            "the two-component gradient takes occupations of 0 and 1, not {f}: an averaged \
             shell's energy is no state's"
        )));
    }
    let core = spinor_dlu_gradient(parts, molecule, c, &scf.density)?;
    let weighted = spin_trace(fit.nao(), &energy_weighted(&scf.density, &scf.fock));
    let mut overlap = overlap_gradient(basis, &weighted);
    overlap.iter_mut().for_each(|x| *x = -*x);
    let two_electron = two_electron_gradient(basis, aux, fit, &scf.density);
    let nuclear = nuclear_repulsion_gradient(molecule);
    let terms = [core, overlap, two_electron, nuclear];
    let mut total = vec![0.0; terms[0].len()];
    sum(
        &terms.each_ref().map(|t| Some(t.as_slice())),
        &mut total,
        None,
    );
    Ok(GhfGradient { total, terms })
}

/// The derivative of the fitted two-electron energy `½ Re tr[D (J − K)]` of
/// [`crate::spinor_jk::jk`] at the fixed two-component `density` (`2n × 2n`,
/// Hermitian, `n = fit.nao()`), by every atom's position, `3 natoms`; `fit`
/// is the fit of `basis` in `aux`.
#[debug_requires(eq!(fit.nao(), basis.nao_sphe() as usize), "basis is the fit's")]
#[debug_requires(eq!(fit.naux(), aux.nao_sphe() as usize), "aux is the fit's")]
#[debug_requires(eq!(density.len(), 4 * fit.nao() * fit.nao()), "density is 2n × 2n")]
#[debug_requires(eq!(aux.natoms(), basis.natoms()), "both are placed on one molecule")]
#[must_use]
pub fn two_electron_gradient(
    basis: &BasisSet,
    aux: &BasisSet,
    fit: &Fit,
    density: &[c64],
) -> Vec<f64> {
    let (n, naux) = (fit.nao(), fit.naux());
    let npairs = n * (n + 1) / 2;
    let coefficients = fit.fitting_coefficients();
    let c = MatRef::from_column_major_slice(&coefficients, naux, npairs);

    let mut gamma = exchange_gamma(fit, density, &coefficients);
    let exchange = MatRef::from_column_major_slice(&gamma, naux, npairs) * c.transpose();
    let charge = pair_weighted(n, &spin_trace(n, density));
    let fitted = c * MatRef::from_column_major_slice(&charge, npairs, 1);
    let omega = (exchange + &fitted * fitted.transpose()) * faer::Scale(-0.5);
    for (row, q) in gamma.chunks_exact_mut(naux).zip(&charge) {
        for (g, c) in row.iter_mut().zip(fitted.col(0).iter()) {
            *g += q * c;
        }
    }
    let three = contract_gamma(basis, aux, &atoms_of(aux), &gamma);
    two_electron_term(aux, None, &three.atoms, &to_vec(omega.as_ref()))
}

/// `D F D`, column-major.
fn energy_weighted(density: &[c64], fock: &[c64]) -> Vec<c64> {
    let m = density.len().isqrt();
    let d = MatRef::from_column_major_slice(density, m, m);
    let w = d * MatRef::from_column_major_slice(fock, m, m) * d;
    (0..m).flat_map(|j| w.col(j).iter().copied()).collect()
}

/// The exchange's `Γ` over the packed pairs, off-diagonal elements doubled,
/// in the layout of the fitting coefficients `c`.
fn exchange_gamma(fit: &Fit, density: &[c64], c: &[f64]) -> Vec<f64> {
    let (n, naux) = (fit.nao(), fit.naux());
    // The spin blocks' real and imaginary parts, those that are all zero
    // (a spin-free density has six) left out.
    let parts: Vec<Mat<f64>> = (0..8)
        .map(|k| {
            let (row, col) = (n * (k % 2), n * (k / 2 % 2));
            Mat::from_fn(n, n, |i, j| {
                let z = density[row + i + 2 * n * (col + j)];
                if k < 4 { z.re } else { z.im }
            })
        })
        .filter(|m| (0..n).any(|j| m.col(j).iter().any(|&x| x != 0.0)))
        .collect();
    let columns: Vec<Vec<f64>> = (0..naux)
        .into_par_iter()
        .map(|p| {
            let slice = Mat::from_fn(n, n, |i, j| c[lower_index(i.max(j), i.min(j)) * naux + p]);
            let mut half = Mat::<f64>::zeros(n, n);
            let mut gamma = Mat::<f64>::zeros(n, n);
            for m in &parts {
                matmul(&mut half, Accum::Replace, m, &slice, 1.0, Par::Seq);
                let transposed = m.transpose();
                matmul(&mut gamma, Accum::Add, &half, transposed, -1.0, Par::Seq);
            }
            pair_weighted(n, &to_vec(gamma.as_ref()))
        })
        .collect();
    (0..columns[0].len())
        .flat_map(|k| columns.iter().map(move |column| column[k]))
        .collect()
}

/// `Re (M_aa + M_bb)` of the column-major `2n × 2n` `m`, `n × n`.
fn spin_trace(n: usize, m: &[c64]) -> Vec<f64> {
    (0..n * n)
        .map(|k| {
            let at = k % n + 2 * n * (k / n);
            m[at].re + m[at + n + 2 * n * n].re
        })
        .collect()
}

/// The packed lower triangle of the symmetric `m`, its off-diagonal
/// elements doubled: `(μν)` and `(νμ)` are one pair.
fn pair_weighted(n: usize, m: &[f64]) -> Vec<f64> {
    let mut packed = Vec::with_capacity(n * (n + 1) / 2);
    for mu in 0..n {
        packed.extend((0..mu).map(|nu| m[mu + n * nu] + m[nu + n * mu]));
        packed.push(m[mu + n * mu]);
    }
    packed
}

fn to_vec(m: MatRef<'_, f64>) -> Vec<f64> {
    (0..m.ncols())
        .flat_map(|j| m.col(j).iter().copied())
        .collect()
}

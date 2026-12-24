//! The nuclear gradient of the DF-RHF.
//!
//! [`rhf_gradient`] differentiates the energy of a converged
//! [`crate::rhf::Scf`] by every atom's position. The SCF is variational in
//! `D`, so nothing responds but the orthonormality, by the energy-weighted
//! density `W = 2 C_occ ε_occ C_occᵀ = ½ D F D`:
//!
//! ```text
//! dE/dR = Σ D ∂T + Σ D ∂V − Σ W ∂S + ∂E_nuc
//!         + Σ_μν,P Γ_μν,P ∂(μν|P) + Σ_PQ Ω_PQ ∂(P|Q)
//! ```
//!
//! laid out as `fb_integrals_host::df_gradient` does, whose
//! `one_electron_terms`, `two_electron_term` and `sum` it calls. The orbital
//! and the fitting functions both move with their atoms, so the fitting
//! set's own derivative is in it.
//!
//! **The two-electron part.** With the fitting coefficients
//! `C_P = Σ_Q (P|Q)⁻¹ (Q|μν)` ([`Fit::fitting_coefficients`]):
//!
//! - the Coulomb energy `½ vᵀ (P|Q)⁻¹ v`, `v_P = Σ D_μν (μν|P)`, has the
//!   product `Γ = D c`, `c_P = Σ D_μν C_P,μν`, and `Ω = −½ c cᵀ`
//!   (`three_center_gradient::contract_product`);
//! - an exchange energy `−x Σ_PQ tr(D A_P D A_Q) (P|Q)⁻¹`, `A_P = (P|μν)`,
//!   has `Γ_P = −2x D C_P D`, no product (`contract_gamma`), and
//!   `Ω_PQ = x tr(D C_P D C_Q) = −½ Σ_μν Γ_P,μν C_Q,μν`. A closed shell is
//!   `x = ¼` at the total density, times the fraction of exact exchange the
//!   SCF converged with ([`Scf::exchange`]); at a fraction of 0 neither is
//!   built and the term is zero.
//!
//! **A long-range exchange** ([`Scf::long_range`]) is the same exchange
//! energy at `x = β/4` over its own fit, `Γ` and `Ω` meeting the attenuated
//! integrals' and metric's derivatives (`contract_gamma_with`,
//! `contract_metric_with`); it is in the exchange term. Its fit drops the
//! metric's smallest directions ([`crate::jk::LONG_RANGE_FLOOR`]), and
//! `Ω = −½ Γ C` is the derivative of a fit whose kept directions stay the
//! kept ones: their mixing with the dropped ones is left out, as PySCF
//! leaves it, about 1e-8 hartree/bohr on the molecules here, a tenth of the
//! gradient's bar.
//!
//! **A caller's term** adds one number per coordinate, its
//! [`GradientHook`]'s at the converged `D` ([`crate::hook`], "The gradient's
//! term"). The one-electron part here is [`crate::rhf::core_hamiltonian`]'s
//! alone, so an SCF that ran with a hook, or on another `core`, needs it.

use contracts::debug_requires;
use faer::MatRef;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::eq;
use fb_core::primitives::lower_index;
use fb_integrals_host::df_gradient::{one_electron_terms, sum, two_electron_term};
use rayon::prelude::*;

use crate::hook::GradientHook;
use crate::jk::Fit;
use crate::rhf::{LongRange, Scf, to_vec, view};
use crate::three_center::{Operator, pair_count};
use crate::three_center_gradient::{
    atoms_of, contract_gamma, contract_gamma_with, contract_metric_with, contract_product,
};

/// A nuclear gradient and its terms, hartree/bohr, each `3 natoms` values,
/// `3 A + k`.
#[derive(Clone, Debug, PartialEq)]
pub struct NuclearGradient {
    /// `dE/dR`, the terms' sum.
    pub total: Vec<f64>,
    /// The terms, in the order and by the names of
    /// [`fb_integrals_host::df_gradient::TERMS`]: kinetic, potential,
    /// overlap, Coulomb, exchange (a long-range one's with it), nuclear
    /// repulsion, each signed as it adds.
    pub terms: [Vec<f64>; 6],
    /// The caller's term, if one was given; in `total` too.
    pub hook: Option<Vec<f64>>,
}

impl NuclearGradient {
    /// Adds the hook's `term`, if there is one.
    pub(crate) fn with_term(mut self, term: Option<Vec<f64>>) -> NuclearGradient {
        self.hook = term;
        if let Some(term) = &self.hook {
            assert_eq!(term.len(), self.total.len(), "the hook's term is 3 natoms");
            for (total, term) in self.total.iter_mut().zip(term) {
                *total += term;
            }
        }
        self
    }
}

/// The nuclear gradient of `scf`, [`crate::rhf::rhf`]'s of `molecule` in
/// `basis` and `aux`, at the exchange fraction `scf` converged with. Its
/// error is first order in the SCF's residual.
///
/// `hook` is called once, with the converged density: the derivative of
/// whatever the SCF ran with beside `core_hamiltonian` ([`crate::hook`]'s
/// contract), `None` if nothing.
///
/// # Panics
///
/// If `hook` returns another length than `3 natoms`.
#[debug_requires(eq!(scf.fit.nao(), basis.nao_sphe() as usize), "basis is the SCF's")]
#[debug_requires(eq!(scf.fit.naux(), aux.nao_sphe() as usize), "aux is the SCF's")]
#[debug_requires(eq!(basis.natoms(), molecule.natoms()), "basis is placed on the molecule")]
#[must_use]
pub fn rhf_gradient(
    molecule: &Molecule,
    basis: &BasisSet,
    aux: &BasisSet,
    scf: &Scf,
    hook: Option<&mut GradientHook<'_>>,
) -> NuclearGradient {
    let weighted = energy_weighted(&scf.density, &scf.fock);
    let system = System {
        molecule,
        basis,
        aux,
        fit: &scf.fit,
    };
    let mut gradient = system.gradient(
        &scf.density,
        &weighted,
        &[&scf.density],
        0.25 * scf.exchange,
    );
    if let Some(long_range) = &scf.long_range {
        let term = system.long_range(&scf.density, long_range);
        for to in [&mut gradient.terms[4], &mut gradient.total] {
            for (g, x) in to.iter_mut().zip(&term) {
                *g += x;
            }
        }
    }
    gradient.with_term(hook.map(|hook| hook(&scf.density)))
}

/// What every DF-SCF gradient on one geometry reads.
pub(crate) struct System<'a> {
    pub molecule: &'a Molecule,
    pub basis: &'a BasisSet,
    pub aux: &'a BasisSet,
    pub fit: &'a Fit,
}

impl System<'_> {
    /// The gradient of `tr(D h) + ½ tr(D J[D]) − x Σ_σ tr(D_σ K[D_σ])` at
    /// the total `density`, the energy-weighted density `weighted` and the
    /// exchange's densities `exchanged`, `x` their `factor`; at 0 no exchange
    /// is built.
    pub(crate) fn gradient(
        &self,
        density: &[f64],
        weighted: &[f64],
        exchanged: &[&[f64]],
        factor: f64,
    ) -> NuclearGradient {
        let c = self.fit.fitting_coefficients();
        let [kinetic, potential, overlap, nuclear] =
            one_electron_terms(self.basis, self.molecule, density, weighted);
        let coulomb = self.coulomb(density, &c);
        let exchange = if factor == 0.0 {
            vec![0.0; nuclear_len(self.molecule)]
        } else {
            self.exchange(exchanged, factor, &c)
        };
        let terms = [kinetic, potential, overlap, coulomb, exchange, nuclear];
        let mut total = vec![0.0; nuclear_len(self.molecule)];
        sum(
            &terms.each_ref().map(|t| Some(t.as_slice())),
            &mut total,
            None,
        );
        NuclearGradient {
            total,
            terms,
            hook: None,
        }
    }

    /// The Coulomb term, from the fitting coefficients `c`.
    fn coulomb(&self, density: &[f64], c: &[f64]) -> Vec<f64> {
        let (fitted, omega) = coulomb_weights(self.fit, density, c);
        let atoms = atoms_of(self.aux);
        let three = contract_product(self.basis, self.aux, &atoms, density, &fitted);
        two_electron_term(self.aux, None, &three.atoms, &omega)
    }

    /// The exchange term, `Γ` summed over `densities`.
    fn exchange(&self, densities: &[&[f64]], factor: f64, c: &[f64]) -> Vec<f64> {
        let (gamma, omega) = exchange_weights(self.fit, densities, factor, c);
        let atoms = atoms_of(self.aux);
        let three = contract_gamma(self.basis, self.aux, &atoms, &gamma);
        two_electron_term(self.aux, None, &three.atoms, &omega)
    }

    /// The long-range exchange's term, `−(β/4) tr(D K_lr[D])`'s.
    fn long_range(&self, density: &[f64], long_range: &LongRange) -> Vec<f64> {
        let LongRange { omega, beta, fit } = long_range;
        let operator = Operator::LongRange { omega: *omega };
        let c = fit.fitting_coefficients();
        let (gamma, weights) = exchange_weights(fit, &[density], 0.25 * beta, &c);
        let atoms = atoms_of(self.aux);
        let three = contract_gamma_with(self.basis, self.aux, &atoms, operator, &gamma);
        let mut term = contract_metric_with(self.aux, operator, &weights);
        for (t, x) in term.iter_mut().zip(&three.atoms) {
            *t += x;
        }
        term
    }
}

/// The Coulomb energy's derivative by the integrals, from the fitting
/// coefficients `c`: the fitted density `c_P`, whose product with `density`
/// is `Γ`, and `Ω = −½ c cᵀ`, `naux × naux`.
pub(crate) fn coulomb_weights(fit: &Fit, density: &[f64], c: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let naux = fit.naux();
    let packed = pair_weighted(fit.nao(), density);
    let fitted = view(c, naux, packed.len()) * view(&packed, packed.len(), 1);
    let fitted = to_vec(fitted.as_ref());
    let column = view(&fitted, naux, 1);
    let omega = to_vec((column * column.transpose() * -0.5).as_ref());
    (fitted, omega)
}

/// The exchange energy's, `−factor Σ_σ tr(D_σ K[D_σ])`: [`exchange_gamma`]
/// of `c` and `Ω`, `naux × naux`.
pub(crate) fn exchange_weights(
    fit: &Fit,
    densities: &[&[f64]],
    factor: f64,
    c: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let (naux, npairs) = (fit.naux(), pair_count(fit.nao()));
    let gamma = exchange_gamma(fit, densities, factor, c);
    let (g, c): (MatRef<'_, f64>, _) = (view(&gamma, naux, npairs), view(c, naux, npairs));
    let omega = to_vec((g * c.transpose() * -0.5).as_ref());
    (gamma, omega)
}

/// `−2 factor Σ_σ D_σ X_P D_σ` over the packed pairs, off-diagonal elements
/// doubled, of each fitting function's symmetric slice of `x`, both in the
/// tensor's layout: at the fitting coefficients the exchange's `Γ`.
pub(crate) fn exchange_gamma(fit: &Fit, densities: &[&[f64]], factor: f64, x: &[f64]) -> Vec<f64> {
    let (nao, naux) = (fit.nao(), fit.naux());
    let npairs = pair_count(nao);
    // Γ_P over the packed pairs, one task per fitting function.
    let columns: Vec<Vec<f64>> = (0..naux)
        .into_par_iter()
        .map(|p| {
            let slice = aux_slice(nao, naux, x, p);
            let mut gamma = vec![0.0; npairs];
            for d in densities {
                let dxd = pair_weighted(nao, &sandwich(d, &slice));
                for (g, v) in gamma.iter_mut().zip(&dxd) {
                    *g -= 2.0 * factor * v;
                }
            }
            gamma
        })
        .collect();
    let mut gamma = vec![0.0; npairs * naux];
    for (k, row) in gamma.chunks_exact_mut(naux).enumerate() {
        for (g, column) in row.iter_mut().zip(&columns) {
            *g = column[k];
        }
    }
    gamma
}

fn nuclear_len(molecule: &Molecule) -> usize {
    3 * molecule.natoms() as usize
}

/// A closed shell's energy-weighted density, `W = ½ D F D`.
pub(crate) fn energy_weighted(density: &[f64], fock: &[f64]) -> Vec<f64> {
    let mut weighted = sandwich(density, fock);
    weighted.iter_mut().for_each(|w| *w *= 0.5);
    weighted
}

/// `D M D` of two symmetric column-major `n × n` matrices: `Γ`'s, and the
/// energy-weighted density of a spin at `M = F`.
pub(crate) fn sandwich(d: &[f64], m: &[f64]) -> Vec<f64> {
    let n = d.len().isqrt();
    let d = view(d, n, n);
    to_vec((d * view(m, n, n) * d).as_ref())
}

/// Fitting function `p`'s symmetric `nao × nao` slice of `x`, in the
/// tensor's layout.
pub(crate) fn aux_slice(nao: usize, naux: usize, x: &[f64], p: usize) -> Vec<f64> {
    let mut slice = vec![0.0; nao * nao];
    for nu in 0..nao {
        for mu in nu..nao {
            let value = x[lower_index(mu, nu) * naux + p];
            slice[mu + nao * nu] = value;
            slice[nu + nao * mu] = value;
        }
    }
    slice
}

/// The packed lower triangle of the symmetric `m`, its off-diagonal
/// elements doubled: `(μν)` and `(νμ)` are one pair.
pub(crate) fn pair_weighted(n: usize, m: &[f64]) -> Vec<f64> {
    let mut packed = Vec::with_capacity(pair_count(n));
    for mu in 0..n {
        packed.extend((0..mu).map(|nu| m[mu + n * nu] + m[nu + n * mu]));
        packed.push(m[mu + n * mu]);
    }
    packed
}

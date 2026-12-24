//! The nuclear Hessian of the DF-UHF.
//!
//! [`uhf_hessian`] is [`crate::rhf_hessian`]'s assembly over the two spins of
//! a converged [`Uhf`], at its own fraction `x` of exact exchange
//! ([`Uhf::exchange`]). With `D = D_α + D_β`, an occupied orbital holding one
//! electron, `W = Σ_σ D_σ F_σ D_σ` and a superscript a derivative of the
//! integrals at fixed coefficients,
//!
//! ```text
//! E_RQ = Σ D h^RQ + E₂^RQ[D_α, D_β] − Σ W S^RQ + E_nuc^RQ
//!        + Σ_σ (Σ (∂D_σ/∂Q) F_σ^R − Σ (∂W_σ/∂Q) S^R),
//! E₂    = ½ tr(D J[D]) − (x/2) Σ_σ tr(D_σ K[D_σ]),
//! F_σ^R = h^R + ∂J[D]/∂R − x ∂K[D_σ]/∂R.
//! ```
//!
//! **The fixed-density part** has the Coulomb energy at `D` and the exchange
//! energy at each `D_σ`, a factor of `x/2` a spin as
//! [`crate::uhf_gradient`]'s, where the closed shell has `x/4` at `D`.
//!
//! **The orbitals' response** is the closed shell's derivation spin by spin:
//! the occupied block of `∂C_σ` is `−½ S^Q_oo`, so
//!
//! ```text
//! ∂D_σ = ∂D_σ,oo + δD_σ[U_σ],   ∂D_σ,oo = −C_σ,occ S^Q_oo C_σ,occᵀ,
//! (H U)_σ = −C_σ,virᵀ (F_σ^Q + G_σ[∂D_α,oo, ∂D_β,oo]) C_σ,occ
//!           + C_σ,virᵀ S^Q C_σ,occ ε_σ,occ,
//! G_σ[X_α, X_β] = J[X_α + X_β] − x K[X_σ],
//! ```
//!
//! with `H` [`crate::ucphf`]'s, whose J couples the spins: one right-hand
//! side, a block for each spin, per coordinate. `∂W_σ` is that of
//! `D_σ F_σ D_σ` with the whole `∂D_α` and `∂D_β` in `∂F_σ`. The matrix is
//! not symmetrized: its asymmetry is the equations' residual.
//!
//! A closed shell's `D_σ = D / 2` gives [`crate::rhf_hessian`]'s matrix back.
//!
//! **No hook** is taken here. A [`Uhf`] does not record that it ran with one
//! ([`crate::hook::UhfHook`]), or on another `core` than
//! [`crate::rhf::core_hamiltonian`]'s: the Hessian of such an SCF lacks the
//! term's part and its response with no sign of it.
//!
//! **A degenerate open shell**, the hydroxyl radical's hole about its bond,
//! has a zero eigenvalue in `H` ([`crate::ucphf`], "A degenerate open
//! shell"), the turn of the hole. A diatomic's displacement leaves it axial:
//! every right-hand side is orthogonal to that turn, and the energy is the
//! same at any orientation of the hole, so the matrix is the one of the
//! SCF at each displaced geometry, whichever way its hole points.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::{Molecule, nuclear_repulsion_hessian};
use fb_core::eq;
use fb_core::error_handling::Result;

use crate::cphf;
use crate::jk::{coulomb, exchange};
use crate::jk_derivative::JkDerivative;
use crate::rhf_gradient::sandwich;
use crate::rhf_hessian::{
    Channel, Equations, FirstDerivatives, NuclearHessian, Solved, add, one_electron_hessian,
};
use crate::two_electron_hessian;
use crate::ucphf::solve_right_hand_sides;
use crate::uhf::{Spin, Uhf};

/// The nuclear Hessian of `scf`, [`crate::uhf::uhf`]'s of `molecule` in
/// `basis` and `aux` over [`crate::rhf::core_hamiltonian`] with no hook, at
/// the exchange fraction `scf` converged with, the response solved to
/// `options`. Its error is first order in the SCF's and in the response's
/// residual.
///
/// # Errors
///
/// [`solve_right_hand_sides`]'s: the SCF is not a minimum, or a
/// coordinate's equations did not converge.
#[debug_requires(eq!(scf.fit.nao(), basis.nao_sphe() as usize), "basis is the SCF's")]
#[debug_requires(eq!(scf.fit.naux(), aux.nao_sphe() as usize), "aux is the SCF's")]
#[debug_requires(eq!(basis.natoms(), molecule.natoms()), "basis is placed on the molecule")]
#[debug_requires(eq!(aux.natoms(), molecule.natoms()), "aux is placed on the molecule")]
pub fn uhf_hessian(
    molecule: &Molecule,
    basis: &BasisSet,
    aux: &BasisSet,
    scf: &Uhf,
    options: &cphf::Options,
) -> Result<NuclearHessian> {
    let x = scf.exchange;
    let density = scf.density();
    let spins = [&scf.alpha, &scf.beta];
    let mut weighted = vec![0.0; density.len()];
    for spin in spins {
        add(&mut weighted, &sandwich(&spin.density, &spin.fock));
    }
    let one_electron = one_electron_hessian(molecule, basis, &density, &weighted);
    let by_spin = spins.map(|spin| spin.density.as_slice());
    let two = two_electron_hessian::of_densities(basis, aux, &scf.fit, &density, &by_spin, 0.5 * x);
    let exchanged: &[&[f64]] = if x == 0.0 { &[] } else { &by_spin };
    let two_first = JkDerivative::of_densities(basis, aux, &scf.fit, &density, exchanged);
    let first = FirstDerivatives::new(molecule, basis, two_first, x);
    let channels = spins.map(|spin: &Spin| Channel {
        c: &spin.c,
        orbital_energies: &spin.orbital_energies,
        density: &spin.density,
        fock: &spin.fock,
        occupied: spin.occupied,
        occupation: 1.0,
    });
    let mut equations = Unrestricted { scf, options };
    let (response, iterations) = first.response(&channels, &mut equations)?;
    let nuclear = nuclear_repulsion_hessian(molecule);
    let terms = [one_electron, nuclear, two.coulomb, two.exchange, response];
    Ok(NuclearHessian::of_terms(terms, None, iterations))
}

/// The two spins' [`Equations`], [`crate::ucphf`]'s.
struct Unrestricted<'a> {
    scf: &'a Uhf,
    options: &'a cphf::Options,
}

impl Equations<2> for Unrestricted<'_> {
    fn fock_response(&mut self, [da, db]: [&[f64]; 2]) -> [Vec<f64>; 2] {
        let (fit, x) = (&self.scf.fit, self.scf.exchange);
        let mut total = da.to_vec();
        add(&mut total, db);
        let j = coulomb(fit, &total);
        if x == 0.0 {
            return [j.clone(), j];
        }
        [da, db].map(|d| {
            let k = exchange(fit, d);
            j.iter().zip(&k).map(|(j, k)| j - x * k).collect()
        })
    }

    fn solve(&mut self, right: &[[Vec<f64>; 2]]) -> Result<Solved<2>> {
        let right: Vec<[&[f64]; 2]> = right.iter().map(|[a, b]| [&a[..], &b[..]]).collect();
        let solved = solve_right_hand_sides(self.scf, &right, None, self.options)?;
        Ok((solved.densities, solved.iterations))
    }
}

//! The nuclear gradient of the DF-UHF.
//!
//! [`uhf_gradient`] is [`crate::rhf_gradient`]'s assembly over the two spin
//! densities: the one-electron terms and the Coulomb `Γ` at the total
//! density `D = D_α + D_β`, the exchange energy
//! `−½ Σ_σ tr(D_σ K[D_σ])`, so its `Γ` and `Ω` one per spin at `x = ½`,
//! summed before the one contraction, and the energy-weighted density
//! `W = Σ_σ D_σ F_σ D_σ`. A closed shell's `D_σ = D / 2` gives the restricted
//! `x = ¼` and `½ D F D` back.
//!
//! The caller's term is the restricted one's ([`crate::hook`], "The
//! gradient's term"), called with the total density, as [`crate::uhf::uhf`]
//! calls a [`crate::hook::UhfHook::Total`]. An SCF at another exchange
//! fraction than 1 is refused.

use contracts::requires;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::eq;

use crate::hook::GradientHook;
use crate::rhf_gradient::{NuclearGradient, System, sandwich};
use crate::uhf::Uhf;

/// The nuclear gradient of `scf`, [`crate::uhf::uhf`]'s of `molecule` in
/// `basis` and `aux`; `hook` as [`crate::rhf_gradient::rhf_gradient`]'s, at
/// the total density. Its error is first order in the SCF's residual.
///
/// # Panics
///
/// If `hook` returns another length than `3 natoms`.
#[requires(eq!(scf.exchange, 1.0), "the UHF's gradient takes the whole exact exchange alone")]
#[debug_requires(eq!(scf.fit.nao(), basis.nao_sphe() as usize), "basis is the SCF's")]
#[debug_requires(eq!(scf.fit.naux(), aux.nao_sphe() as usize), "aux is the SCF's")]
#[debug_requires(eq!(basis.natoms(), molecule.natoms()), "basis is placed on the molecule")]
#[must_use]
pub fn uhf_gradient(
    molecule: &Molecule,
    basis: &BasisSet,
    aux: &BasisSet,
    scf: &Uhf,
    hook: Option<&mut GradientHook<'_>>,
) -> NuclearGradient {
    let density = scf.density();
    let spins = [&scf.alpha, &scf.beta];
    let mut weighted = vec![0.0; density.len()];
    for spin in spins {
        let of_spin = sandwich(&spin.density, &spin.fock);
        for (w, x) in weighted.iter_mut().zip(of_spin) {
            *w += x;
        }
    }
    let system = System {
        molecule,
        basis,
        aux,
        fit: &scf.fit,
    };
    let exchanged = spins.map(|spin| spin.density.as_slice());
    system
        .gradient(&density, &weighted, &exchanged, 0.5)
        .with_hook(hook, &density)
}

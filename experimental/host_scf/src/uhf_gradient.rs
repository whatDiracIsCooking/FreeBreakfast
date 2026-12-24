//! The nuclear gradient of the DF-UHF.
//!
//! [`uhf_gradient`] is [`crate::rhf_gradient`]'s assembly over the two spin
//! densities: the one-electron terms and the Coulomb `Γ` at the total
//! density `D = D_α + D_β`, the exchange energy
//! `−(x/2) Σ_σ tr(D_σ K[D_σ])`, `x` the fraction of exact exchange the SCF
//! converged with ([`Uhf::exchange`]), so its `Γ` and `Ω` one per spin at a
//! factor of `x/2`, summed before the one contraction, and the
//! energy-weighted density `W = Σ_σ D_σ F_σ D_σ`. At `x = 0` neither `Γ` nor
//! `Ω` of the exchange is built and its term is zero. A closed shell's
//! `D_σ = D / 2` gives the restricted `x/4` and `½ D F D` back.
//!
//! The caller's term is a [`UhfGradientHook`] ([`crate::hook`], "The
//! gradient's term"), of the total density or of the two spin densities, as
//! the [`crate::hook::UhfHook`] the SCF ran with. `F_σ` holds that hook's
//! `V_σ`, so `W` carries it spin by spin.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::eq;

use crate::hook::UhfGradientHook;
use crate::rhf_gradient::{NuclearGradient, System, sandwich};
use crate::uhf::Uhf;

/// The nuclear gradient of `scf`, [`crate::uhf::uhf`]'s of `molecule` in
/// `basis` and `aux`, at the exchange fraction `scf` converged with. Its error
/// is first order in the SCF's residual.
///
/// `hook` is called once, with the converged densities: the derivative of
/// whatever the SCF ran with beside [`crate::rhf::core_hamiltonian`]
/// ([`crate::hook`]'s contract), `None` if nothing.
///
/// # Panics
///
/// If `hook` returns another length than `3 natoms`.
#[debug_requires(eq!(scf.fit.nao(), basis.nao_sphe() as usize), "basis is the SCF's")]
#[debug_requires(eq!(scf.fit.naux(), aux.nao_sphe() as usize), "aux is the SCF's")]
#[debug_requires(eq!(basis.natoms(), molecule.natoms()), "basis is placed on the molecule")]
#[must_use]
pub fn uhf_gradient(
    molecule: &Molecule,
    basis: &BasisSet,
    aux: &BasisSet,
    scf: &Uhf,
    hook: Option<UhfGradientHook<'_>>,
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
        .gradient(&density, &weighted, &exchanged, 0.5 * scf.exchange)
        .with_term(hook.map(|hook| match hook {
            UhfGradientHook::Total(hook) => hook(&density),
            UhfGradientHook::Spin(hook) => hook(&scf.alpha.density, &scf.beta.density),
        }))
}

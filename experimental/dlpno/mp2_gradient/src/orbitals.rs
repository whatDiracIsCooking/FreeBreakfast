//! The orbital stage backwards, and with it the whole reverse pass (#5763):
//! the adjoints of everything the frozen energy is a function of, the
//! orbitals, the AO Fock matrix and the four integrals of the geometry.
//!
//! - [`orbitals_adjoint`]: [`frozen::orbital_stage`] in reverse, from the
//!   adjoints of its result, [`PairInputs`]: the transformation's adjoint,
//!   the PAO projector's, the localization's.
//! - [`frozen_adjoint`]: [`frozen::frozen_energy`] forwards, then
//!   [`pairs_adjoint`] and [`orbitals_adjoint`].
//!
//! `notes/orbitals.md` is the account.
//!
//! [`frozen::orbital_stage`]: crate::frozen::orbital_stage
//! [`frozen::frozen_energy`]: crate::frozen::frozen_energy
//! [`PairInputs`]: crate::frozen::PairInputs

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_host_scf::three_center::pair_count;

use crate::frozen::{Frozen, Integrals, OrbitalInputs, OrbitalStage, orbital_stage, pair_stage};
use crate::local_fit::FitAdjoint;
use crate::localize::{LocalizeAdjoint, localize_adjoint};
use crate::pairs::{PairDiagnostics, PairsAdjoint, PnoResponse, pairs_adjoint};
use crate::pao::{PaosAdjoint, ReferenceAdjoint, projector_adjoint};
use crate::transform::{TransformAdjoint, TransformInputs, transform_adjoint};

/// The adjoints of the frozen energy's arguments at a fixed geometry:
/// [`OrbitalInputs`]' three and [`Integrals`]' four, `(μν|K)` standing for
/// its `eri`.
#[derive(Clone, Debug)]
pub struct FrozenAdjoint {
    /// `C̄_core`, `nao × n_core`.
    pub c_core: Vec<f64>,
    /// `C̄_val`, `nao × n`.
    pub c_val: Vec<f64>,
    /// `F̄_ao`, `nao × nao`, symmetric.
    pub f_ao: Vec<f64>,
    /// `S̄`, `nao × nao`, symmetric.
    pub overlap: Vec<f64>,
    /// The three dipoles', each `nao × nao`, symmetric.
    pub dipoles: Vec<f64>,
    /// `Γ_{μν,K}` over the pairs `ν <= μ`, the sum of both orders off the
    /// diagonal: `fb_host_scf::three_center_gradient::contract_gamma`'s
    /// argument.
    pub gamma: Vec<f64>,
    /// The metric's packed triangle, the sum of both orders off the
    /// diagonal.
    pub metric: Vec<f64>,
}

/// The adjoint of [`orbital_stage`]: `stage` is its result at `integrals`
/// and `orbitals`, and `fit` (the slabs' and the metric's), `paos` and
/// `fock_bar` (`F̄_ij`, `n × n`) are the adjoints of `stage.inputs`. A
/// `paos.coefficients` that is not zero is the adjoint of `P̃` read beside
/// the slabs.
///
/// # Errors
///
/// As [`localize_adjoint`]: the LMOs are not at an isolated maximum.
#[debug_requires(eq!(integrals.eri.nao(), frozen.nao()), "the integrals are over the frozen AOs")]
#[debug_requires(eq!(orbitals.c_core.len() % frozen.nao(), 0), "c_core is nao × n_core")]
#[debug_requires(eq!(orbitals.c_val.len(), frozen.nao() * frozen.n_lmo()), "c_val is nao × n")]
#[debug_requires(eq!(fit.slabs.len(), frozen.n_lmo()), "one slab's adjoint per LMO")]
#[debug_requires(eq!(fit.metric.len(), integrals.metric.len()), "fit is for the metric")]
#[debug_requires(eq!(fock_bar.len(), stage.inputs.fock.len()), "fock_bar is F_ij's")]
pub fn orbitals_adjoint(
    frozen: &Frozen,
    integrals: &Integrals,
    orbitals: &OrbitalInputs<'_>,
    stage: &OrbitalStage,
    fit: FitAdjoint,
    mut paos: PaosAdjoint,
    fock_bar: &[f64],
) -> Result<FrozenAdjoint> {
    let nao = frozen.nao();
    let c_occ = [orbitals.c_core, orbitals.c_val].concat();
    let mut c_loc_bar = vec![0.0; orbitals.c_val.len()];
    let mut gamma = vec![0.0; pair_count(nao) * integrals.eri.naux()];
    transform_adjoint(
        &TransformInputs {
            eri: &integrals.eri,
            basis: &integrals.basis,
            aux: &integrals.aux,
            c: &stage.localized.coefficients,
            paos: &stage.inputs.paos.coefficients,
            maps: frozen.transform_maps(),
        },
        &fit.slabs,
        &mut TransformAdjoint {
            c: &mut c_loc_bar,
            paos: &mut paos.coefficients,
            gamma: &mut gamma,
        },
    );

    let mut reference = ReferenceAdjoint::zeros(nao, c_occ.len() / nao.max(1));
    projector_adjoint(
        &stage.inputs.paos,
        &integrals.overlap,
        &c_occ,
        orbitals.f_ao,
        &paos,
        &mut reference,
    );

    let ReferenceAdjoint {
        c_occ: mut c_core,
        s: overlap,
        mut f_ao,
    } = reference;
    let mut c_val = c_core.split_off(orbitals.c_core.len());
    let mut dipoles = vec![0.0; integrals.dipoles.len()];
    localize_adjoint(
        &stage.localized,
        &integrals.dipoles,
        nao,
        orbitals.f_ao,
        &c_loc_bar,
        fock_bar,
        &mut LocalizeAdjoint {
            c_val: &mut c_val,
            dipoles: &mut dipoles,
            f_ao: &mut f_ao,
        },
    )?;
    Ok(FrozenAdjoint {
        c_core,
        c_val,
        f_ao,
        overlap,
        dipoles,
        gamma,
        metric: fit.metric,
    })
}

/// The frozen energy and its whole derivative at one point.
#[derive(Clone, Debug)]
pub struct ReversePass {
    /// `E_iterated + ΔE_PNO`, hartree.
    pub energy: f64,
    /// The adjoints of its arguments.
    pub adjoint: FrozenAdjoint,
    /// [`PairsAdjoint::diagnostics`], one per pair.
    pub diagnostics: Vec<PairDiagnostics>,
}

/// The adjoint of `frozen_energy(frozen, integrals, orbitals, tolerance)`,
/// the forward pass run here. The residual `tolerance` (hartree) leaves is
/// an error of the adjoint to first order; at 1e-11 the pair stage's own
/// checks pass. `response` is [`pairs_adjoint`]'s: with
/// [`PnoResponse::Unrelaxed`] the result is no energy's derivative.
///
/// # Errors
///
/// As the two stages, [`pairs_adjoint`] and [`orbitals_adjoint`].
pub fn frozen_adjoint(
    frozen: &Frozen,
    integrals: &Integrals,
    orbitals: &OrbitalInputs<'_>,
    tolerance: f64,
    response: PnoResponse,
) -> Result<ReversePass> {
    let stage = orbital_stage(frozen, integrals, orbitals)?;
    let pairs = pair_stage(frozen, &stage.inputs, tolerance)?;
    let PairsAdjoint {
        fit,
        paos,
        fock,
        diagnostics,
    } = pairs_adjoint(frozen, &stage.inputs, &pairs, response)?;
    Ok(ReversePass {
        energy: pairs.energy(),
        adjoint: orbitals_adjoint(frozen, integrals, orbitals, &stage, fit, paos, &fock)?,
        diagnostics,
    })
}

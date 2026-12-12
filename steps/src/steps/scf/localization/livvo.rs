//! The localized intrinsic valence virtual orbitals of
//! `[scf.localization] livvo = true`, in either mode: their `Output`
//! ([`Livvo`]), held in the localization step's, and its budget; the
//! orbitals themselves are `fb_localization::livvo`'s
//! ([`fb_localization::livvo::localize_virtuals`]), which the step calls
//! after the occupied blocks. Knizia's bond reading of their populations
//! ([`Livvo::populations`], `record::bonds`) is the record's.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Lease};
use fb_core_gpu::device::{DeviceSlice, GpuResources};
use fb_localization::Block;
use fb_localization::iao::Minimal;
use fb_localization::livvo::{LivvoInto, LivvoSpans, check_livvo};

use super::LocalizationOutput;
use crate::bus::Shared;

pub(crate) use fb_localization::livvo::MOMENTA;

/// The LIVVOs of `livvo = true` and what they say about the virtuals.
pub struct Livvo {
    pub(super) orbitals: LocalizationOutput,
    pub(super) valence_character: HeapSlab<f64>,
    pub(super) populations: HeapSlab<f64>,
}

impl Livvo {
    /// The LIVVOs as [`LocalizationOutput`] holds localized orbitals,
    /// `n_ao × v`, ascending in `⟨l|F|l⟩`.
    #[must_use]
    pub fn orbitals(&self) -> &LocalizationOutput {
        &self.orbitals
    }

    /// `t_val` of each of the SCF's canonical virtuals, in its order,
    /// `n_ao − n_alpha`: its squared projection on the LIVVOs' span.
    #[must_use]
    pub fn valence_character(&self) -> &[f64] {
        &self.valence_character
    }

    /// Each LIVVO's IAO population on each atom split by angular
    /// momentum, s, p, d, f: element `l + 4 (A + n_atom j)` is LIVVO `j`'s
    /// on atom `A` at `l`. Each LIVVO's sums to one.
    #[must_use]
    pub fn populations(&self) -> &[f64] {
        &self.populations
    }
}

/// The LIVVOs' `Output` over `minimal`, its host copies `n_ao × v` and
/// `v`, the valence characters `n_ao − n_alpha` and the populations
/// `4 n_atom v` from `budget`.
///
/// # Errors
/// [`check_livvo`]'s refusals.
pub(super) fn livvo_output(
    shared: &Shared,
    budget: &Budget<'_>,
    minimal: &Minimal,
) -> Result<Box<Livvo>> {
    let dims = &shared.dims;
    let (n, v) = (dims.n_ao, minimal.n() - dims.n_alpha);
    check_livvo(n, dims.n_alpha, dims.n_atom, minimal)?;
    let orbitals = LocalizationOutput {
        c_host: budget.heap(n * v),
        energies: budget.heap(v),
        before: 0.0,
        after: 0.0,
        sweeps: 0,
        n_cols: v,
        minimal: None,
        livvo: None,
    };
    Ok(Box::new(Livvo {
        orbitals,
        valence_character: budget.heap(n - dims.n_alpha),
        populations: budget.heap(MOMENTA * dims.n_atom * v),
    }))
}

/// The LIVVOs of `block`'s occupied columns into `out`, by
/// [`fb_localization::livvo::localize_virtuals`] over the run's basis,
/// its `L` before and after and its sweeps into `out`'s orbitals.
///
/// # Errors
/// Its errors.
pub(super) fn localize_virtuals<S, I, D>(
    gpu: &GpuResources,
    shared: &Shared,
    scratch: &Lease<'_>,
    spans: LivvoSpans,
    iao: (&Minimal, &D, &D),
    block: &Block<'_, S, I>,
    out: &mut Livvo,
) -> Status
where
    S: DeviceSlice<f64>,
    I: DeviceSlice<f64>,
    D: DeviceSlice<f64>,
{
    let orbitals = &mut out.orbitals;
    let info = fb_localization::livvo::localize_virtuals(
        gpu,
        &shared.basis,
        scratch,
        spans,
        iao,
        block,
        LivvoInto {
            c_host: &mut orbitals.c_host,
            energies: &mut orbitals.energies,
            valence_character: &mut out.valence_character,
            populations: &mut out.populations,
        },
    )?;
    (orbitals.before, orbitals.after, orbitals.sweeps) = (info.before, info.after, info.sweeps);
    Ok(())
}

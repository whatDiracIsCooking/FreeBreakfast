//! The DF-MP2 Hessian's steps (`docs/mp2_hessian.md`, "Steps"), one a
//! file, past the explicit part, which is `one_electron_hessian`'s,
//! `df_hessian`'s and the sum's:
//! `mp2_hessian_amplitudes`, the amplitudes' part ([`amplitudes`]);
//! `mp2_hessian_response`, the response part ([`response`]); and MP2's
//! hook of the sum, `Hessian<Mp2>` ([`sum`]).
//!
//! What the files share is here: whether the plan has them ([`planned`]),
//! what its readers request of `hessian_response` ([`REQUEST`]), the
//! amplitudes' batch (`sizing`) and the `[mp2] mem_per_gpu` a device
//! cap's refusal names ([`fitting_mem_per_gpu`]). The orbital response, the
//! Fock blocks, the first-order Y, the fit and the response phase's run
//! both parts call are `fb_mp2::hessian`'s.

pub(crate) mod amplitudes;
pub(crate) mod response;
pub(crate) mod sum;

use fb_core::error_handling::Result;
use fb_core_gpu::budget::Ledger;
use fb_mp2::hessian::Sizing;
use fb_mp2::{DensityPhase, PairPhase, ResponsePhase};

use crate::bus::{Config, Shared};
use crate::steps::hessian::ResponseRequest;
use crate::steps::mp2::{Mp2Step, orbitals};

/// Whether `config` plans the DF-MP2 Hessian's steps: `[hessian]` under
/// `[mp2]`, the run's method.
pub(crate) fn planned(config: &Config) -> bool {
    config.written::<Mp2Step>() && config.written::<crate::Hessian<crate::Scf>>()
}

/// What the amplitudes' and the response's steps request of
/// `hessian_response`: the whole stacks, U's frozen-active block and the
/// field's columns kept, and the CPHF's tolerance at most 1e-10 where
/// `[scf.response] tolerance` is not set: the 2n+1 form drops z^x, so the
/// Hessian is first order in the CPHF's residual, 2.9e-2 τ an element and
/// 0.12 τ on the dipole derivative at a residual of norm τ on each column
/// (`docs/mp2_hessian.md`, "The bars"), 3e-12 hartree/bohr² here.
pub(crate) const REQUEST: ResponseRequest = ResponseRequest {
    stacks: true,
    first_order: false,
    tolerance: Some(1e-10),
};

/// The batch of the plan at `shared`: of the batches whose first-order
/// `B_ia` leaves the phase its least, the one of the fewest tasks over
/// every batch, the wider on a tie.
///
/// # Errors
/// `InvalidConfig` for a set `[mp2] mem_per_gpu` under one atom's
/// first-order `B_ia` and the phase's least, naming the key and the bytes.
/// `Unsupported` for a batch of one atom past the 32-bit extents.
fn sizing(shared: &Shared, (a, v): (usize, usize)) -> Result<Sizing> {
    let (q, n_atom) = (shared.dims.eri.n_aux, shared.dims.n_atom);
    let least = Sizing::least_bytes(q, a, v);
    let limit = shared.options::<Mp2Step>().grant(least);
    Sizing::new(
        q,
        n_atom,
        a,
        v,
        usize::try_from(limit).unwrap_or(usize::MAX),
    )
}

/// The `[mp2] mem_per_gpu` the device cap's refusal of the plan at
/// `shared` names ([`run`]): under `[mp2]` with `[hessian]`, with the
/// key unset and a device cap refused in `ledger`, the lesser of the
/// default grant's two MP2 phases, `mp2_density`'s phase and a batch of
/// this step's first-order `B_ia` and its phase, less the bytes the GPU
/// furthest past its cap is over, so each of the two takes at least that
/// much less, whichever is on the peak: `mp2`'s pair phase sits beside
/// the batch. A plan at it may still be refused. `None` for any other
/// plan or refusal, where that grant is no lower than the default, and
/// where it is under a phase's least: the pair phase's, the density
/// phase's, or one atom's batch and the response phase's.
///
/// [`run`]: crate::run
pub(crate) fn fitting_mem_per_gpu(shared: &Shared, ledger: &Ledger) -> Option<u64> {
    let (config, dims) = (&shared.config, &shared.dims);
    let options = config.options::<Mp2Step>();
    if options.mem_per_gpu.is_some() {
        return None;
    }
    let over = (0..ledger.gpus())
        .map(|gpu| {
            ledger
                .device_total(gpu)
                .saturating_sub(ledger.caps().device[gpu].used)
        })
        .max()
        .filter(|&over| over > 0 && planned(config))?;
    let (_, a, v) = orbitals(config, dims)?;
    let q = dims.eri.n_aux;
    let grant = options.grant(DensityPhase::least_bytes(q, a, v));
    let density = DensityPhase::new(q, a, v, usize::try_from(grant).unwrap_or(usize::MAX))?;
    let sizing = sizing(shared, (a, v)).ok()?;
    let batch = 3 * sizing.atoms * q * a * v + sizing.most().0;
    let taken = (density.device_len().min(batch) * size_of::<f64>()) as u64;
    let least = [
        PairPhase::least_bytes(q, a, v),
        DensityPhase::least_bytes(q, a, v),
        3 * q * a * v * size_of::<f64>() + ResponsePhase::least_bytes(q, a, v),
    ]
    .into_iter()
    .max()
    .unwrap_or(0) as u64;
    taken
        .checked_sub(over)
        .filter(|&fits| fits < crate::DEFAULT_MEM_PER_GPU && fits >= least)
}

/// The run width of the two derivative calls at `shared` on `n_gpus`:
/// `hessian_response`'s atom batch, one at the least.
pub(super) fn response_atoms(shared: &Shared, n_gpus: usize) -> usize {
    crate::steps::hessian_response::atom_batch(shared, &REQUEST, n_gpus).max(1)
}

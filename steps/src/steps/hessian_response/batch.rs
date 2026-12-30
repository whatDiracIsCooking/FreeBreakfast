//! Sizes `hessian_response`'s atom batch and CPHF block: the batch's least
//! of the ERI buffer, its width, the step's scratch and the batch's line.

use fb_core_gpu::budget::widest;
use fb_integrals::df_eri::{DEFAULT_MEM_PER_GPU, EriManager, PassSize};
use fb_scf::hessian_response::{ResponseSpans, columns};

#[cfg(doc)]
use super::HessianResponseOutput;
use super::HessianResponseStep;
use crate::bus::{Config, Dims, Shared};
use crate::steps::eri::{EriStep, densities};
use crate::steps::hessian::{ResponseRequest, eri_limit};
use crate::steps::hessian_shell::holds_first_derivatives;
use crate::steps::mo_store;

/// The frozen orbitals of U's frozen-active block under `config`: the
/// run's method's `frozen_core` count, `[ccsd]`'s under `[ccsd]` and
/// `[mp2]`'s otherwise, when a reader requests the stacks, else none.
pub(super) fn frozen(config: &Config, dims: &Dims, request: &ResponseRequest) -> usize {
    if !request.stacks {
        0
    } else if config.written::<crate::CcsdStep>() {
        config.options::<crate::CcsdStep>().frozen(dims)
    } else {
        config.options::<crate::Mp2Step>().frozen(dims)
    }
}

/// The highest order of the moments whose columns the run solves:
/// `[scf.response] moment_derivatives`, 1 without the table; the
/// `hessian` step's budget reads it too.
pub(crate) fn highest(config: &Config) -> usize {
    config.options::<HessianResponseStep>().moment_derivatives
}

/// Whether a batch of the run makes fitted J/K calls over its response
/// densities: `[scf.response] mo_store_product` off, whose G(D_S^x) and CPHF
/// products are such passes, or the whole stacks or the first-order Fock
/// matrix requested ([`ResponseRequest`]), whose G(D^x) is one. Otherwise both are the MO
/// store's (`docs/hessian.md`, "The CPHF's product from the MO store"),
/// the derivative J/K run is the batch's one call over the fitted tensor,
/// and nothing of the batch is sized for a pass's `n_ao²` J and K.
pub(super) fn fitted_passes(config: &Config, request: &ResponseRequest) -> bool {
    !mo_store::product(config) || request.stacks || request.first_order
}

/// The `(device, pinned)` bytes of a `hessian_response` batch of `s`
/// atoms at aux batches of one row, what the step demands of the `eri`
/// step, which hands it [`EriManager::new`] as its `least`: the batch's derivative J/K run
/// ([`EriManager::jk_derivative_least`]), and, where the batch makes
/// fitted passes ([`fitted_passes`]), the larger, each, of it and its pass
/// of `3 s` response densities and the moments' ([`columns`])
/// ([`EriManager::jk_least`], each a left factor of `n_occ` columns with
/// its own sum). So the buffer's staging is
/// sized to the pass too, and a larger `[eri] mem_per_gpu` widens the
/// batch (`docs/measured/hessian.md`, "The atom batch's width").
///
/// [`EriManager::new`]: crate::EriManager::new
/// [`EriManager::jk_derivative_least`]: crate::EriManager::jk_derivative_least
/// [`EriManager::jk_least`]: crate::EriManager::jk_least
pub(crate) fn batch_least(
    shared: &Shared,
    request: &ResponseRequest,
    aux: &fb_basis::BasisSet,
    s: usize,
) -> (usize, usize) {
    let dims = &shared.dims;
    let ring = shared.options::<EriStep>().ring;
    let run = EriManager::jk_derivative_least(&dims.eri, aux, dims.n_beta, s);
    if !fitted_passes(&shared.config, request) {
        return run;
    }
    let m = columns(highest(&shared.config));
    let pass = EriManager::jk_least(
        &dims.eri,
        (Some(dims.n_beta), 1),
        PassSize::new(3 * s + m, ring),
    );
    (run.0.max(pass.0), run.1.max(pass.1))
}

/// The atoms a batch of `hessian_response` takes: the widest admissible
/// `s` ([`widest`]) whose
/// [`batch_least`], its derivative J/K run and, making fitted passes
/// ([`fitted_passes`]), its pass of `3 s + m` response densities, m the
/// moments' ([`columns`]), at one
/// aux row, is within the Hessian's limit ([`eri_limit`]: the key, or
/// unset at least a batch of one atom), device and pinned; admissible,
/// every extent of the batch a 32-bit index and its pass, if it makes
/// one, held by the ERI buffer when the manager is made with its least
/// ([`EriManager::jk_densities`]); 0 when no batch of one atom fits,
/// which the step refuses. The step demands this batch's least of the
/// `eri` step, which makes the manager at it, so the two agree. The widest is the fastest: a response
/// pass costs by its densities, not by itself, and the derivative J/K
/// walks the aux atoms once a batch (`docs/measured/hessian.md`, "The atom batch's
/// width").
///
/// [`EriManager::jk_densities`]: crate::EriManager::jk_densities
pub(crate) fn atom_batch(shared: &Shared, request: &ResponseRequest, n_gpus: usize) -> usize {
    let (Some(aux), eri) = (shared.aux.as_ref(), shared.options::<EriStep>()) else {
        return 0;
    };
    let dims = &shared.dims;
    let (n, o) = (dims.n_ao, dims.n_beta);
    let (v, coordinates) = (n.saturating_sub(o), 3 * dims.n_atom);
    let limit = eri_limit(shared);
    let fitted = fitted_passes(&shared.config, request);
    let m = columns(highest(&shared.config));
    let fits_i32 = |e: Option<usize>| e.is_some_and(|e| i32::try_from(e).is_ok());
    let admissible: Vec<usize> = (1..=dims.n_atom)
        .filter(|&s| {
            let w = 3 * s;
            fits_i32(w.checked_mul(n * n))
                && fits_i32(coordinates.checked_mul(coordinates))
                && fits_i32((w + m).checked_mul(n * o.max(v)))
                && (!fitted
                    || EriManager::jk_densities(
                        &dims.eri,
                        (Some(o), 1),
                        PassSize::new(densities(dims), eri.ring),
                        eri.mem_per_gpu,
                        batch_least(shared, request, aux, s),
                        n_gpus,
                    ) >= w + m)
        })
        .collect();
    widest(&admissible, (limit, limit), |s| {
        batch_least(shared, request, aux, s)
    })
    .unwrap_or(0)
}

/// The step's scratch on gpu0 for batches of `atoms` atoms and CPHF
/// blocks of `block` coordinates, at what its readers requested
/// ([`ResponseSpans`]): one layout for `mem_budget`'s declaration, the
/// block's width ([`block`]) and the body's carving.
pub(super) fn spans(
    shared: &Shared,
    request: &ResponseRequest,
    atoms: usize,
    block: usize,
) -> ResponseSpans {
    let dims = &shared.dims;
    ResponseSpans::new(
        &dims.eri,
        (dims.n_atom, dims.n_beta),
        (atoms, block, highest(&shared.config)),
        fitted_passes(&shared.config, request),
    )
}

/// The coordinates a CPHF block takes beside batches of `atoms` atoms
/// (`docs/hessian.md`, "The CPHF's column block"): over the triangle with
/// no fitted pass ([`fitted_passes`]) [`ResponseSpans::widest_block`],
/// else the batch's `3 atoms`.
pub(super) fn block(shared: &Shared, request: &ResponseRequest, atoms: usize) -> usize {
    let (config, dims) = (&shared.config, &shared.dims);
    let explicit = config
        .options::<HessianResponseStep>()
        .explicit_orbital_hessian;
    if explicit != Some(true) || fitted_passes(config, request) {
        return 3 * atoms;
    }
    let (n_atom, o) = (dims.n_atom, dims.n_beta);
    ResponseSpans::widest_block(&dims.eri, (n_atom, o), (atoms, highest(config)))
}

/// [`HessianResponseOutput::batch`] at batches of `atoms` atoms and CPHF
/// blocks of `block` coordinates. The
/// bytes that hold every atom are the larger, device or pinned, of a batch
/// of them all's [`batch_least`], the least `[eri] mem_per_gpu` at which
/// [`atom_batch`] takes one batch, and the path of the first derivatives
/// ([`holds_first_derivatives`]).
pub(super) fn batch_line(
    shared: &Shared,
    request: &ResponseRequest,
    atoms: usize,
    block: usize,
) -> String {
    let n_atom = shared.dims.n_atom;
    let set = shared.options::<EriStep>().mem_per_gpu;
    let key = match set {
        Some(_) => String::from("[eri] mem_per_gpu"),
        None => format!(
            "[eri] mem_per_gpu unset: the larger of {} GiB and the plan's least",
            DEFAULT_MEM_PER_GPU >> 30
        ),
    };
    let wider = match shared.aux.as_ref() {
        Some(aux) if atoms < n_atom => {
            let whole = batch_least(shared, request, aux, n_atom);
            format!(
                "; a larger [eri] mem_per_gpu widens the batch, and {} holds every atom",
                whole.0.max(whole.1)
            )
        }
        _ => String::new(),
    };
    let built = if holds_first_derivatives(shared) {
        ""
    } else {
        "; S^x, T^x and V^x built a batch at a time, past the host cap or [hessian_shell] \
         one_electron_bytes, where hessian_shell holds M¹ alone of the first derivatives"
    };
    let x = 3 * n_atom;
    let wide = if block > 3 * atoms {
        format!(
            "; the CPHF over the explicit orbital Hessian in blocks of {block} of the {x} \
             coordinates, {} blocks, the widest {} B more of the step's scratch holds",
            x.div_ceil(block),
            ResponseSpans::BLOCK_ROOM
        )
    } else {
        String::new()
    };
    format!(
        "{x} coordinates in batches of {atoms} of the {n_atom} atoms, {} batches, the widest the \
         ERI buffer holds within {} B ({key}){wide}{wider}{built}",
        n_atom.div_ceil(atoms.max(1)),
        eri_limit(shared)
    )
}

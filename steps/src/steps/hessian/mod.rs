//! The closed-shell DF-RHF Hessian after the gradient (`docs/hessian.md`,
//! "Steps"): `df_hessian` ([`df`]), the [`EriManager`]'s explicit pass
//! and cross terms, and `hessian` ([`sum`]) on gpu0, the sum of the five
//! terms and the products. Every term and the sum are
//! `3 n_atom × 3 n_atom`, element `(x, y)` at `x 3 n_atom + y` with
//! `x = 3 A + k`, in hartree/bohr², in the atoms' order. What the two
//! share is here: the squares' write and read, the bytes the Hessian's
//! batches are sized within and the cross terms' columns, which the `eri`
//! step reads too, and the origin the moments are taken about.
//!
//! **Their files** (`docs/step_files.md`, "Files"), listed in each step's
//! module, are each written at the step's end when it writes, under a
//! temporary name then renamed, and read in place of the work by its
//! load, which writes the bytes it read.
//!
//! [`EriManager`]: crate::EriManager

pub mod df;
pub mod sum;

use fb_core::error_handling::{Error, Status};
use fb_core_gpu::flow::Step;
use fb_integrals::df_eri::{DEFAULT_MEM_PER_GPU, EriManager};

use crate::bus::{MainBus, Shared};
use crate::steps::df_cubic::DfCubicStep;
use crate::steps::hessian_response::batch_least;

/// Step `S`'s file `file`, a `3 n_atom × 3 n_atom` at `x 3 n_atom + y`,
/// written in C order as it is held when the step writes, at its end,
/// under a temporary name then renamed ([`fb_io::npy::write_npy_c`]).
/// Nothing with `output` unset (a test's).
///
/// # Errors
/// `Io`, naming the file that cannot be written.
pub(crate) fn write_square<S: Step<MainBus>>(shared: &Shared, file: &str, h: &[f64]) -> Status {
    let config = &shared.config;
    let x = 3 * shared.dims.n_atom;
    match &config.output {
        Some(dir) if config.writes(S::NAME) => fb_io::npy::write_npy_c(&dir.join(file), &[x, x], h),
        _ => Ok(()),
    }
}

/// Step `S`'s file `file` from `input`, a `3 n_atom × 3 n_atom`, into `h`
/// at `x 3 n_atom + y`, for its load; setup checked its shape.
///
/// # Errors
/// [`fb_io::npy::read_npy_c_into`]'s: `Io` for a file gone or cut short
/// since setup.
pub(crate) fn read_square<S: Step<MainBus>>(shared: &Shared, file: &str, h: &mut [f64]) -> Status {
    let input = shared
        .config
        .input
        .as_ref()
        .ok_or_else(|| Error::config(format!("[{}] load = true with no input", S::NAME)))?;
    let x = 3 * shared.dims.n_atom;
    fb_io::npy::read_npy_c_into(&input.join(file), &[x, x], h)
}

/// The bytes the Hessian's batches are sized within, a GPU's: `[eri]
/// mem_per_gpu` when it is set; unset, the larger of
/// [`DEFAULT_MEM_PER_GPU`] and the least its steps run at, a response
/// batch of one atom, its derivative J/K run and its pass, device or
/// pinned ([`batch_least`]), a cross terms' batch of one occupied
/// column ([`EriManager::hessian_least`]), and with `[cubic]` within the
/// cubic kernels' reach `df_cubic`'s run of one coordinate beside its
/// first-order call's least, at one GPU or several
/// ([`DfCubicStep::mem_per_gpu`]).
/// So the unset key never refuses a Hessian for its batches: the `eri`
/// step makes the manager's buffer at least that run and that batch, and
/// the plan is accepted or refused on the device cap, as any charge is
/// (`docs/hessian.md`, "What it holds"). It is a function of the plan, so
/// the batches and accept or refuse need no device. Without an aux basis,
/// or past the derivative kernels, which the steps refuse, the key or the
/// default.
///
/// [`EriManager::hessian_least`]: crate::EriManager::hessian_least
pub(crate) fn eri_limit(shared: &Shared) -> u64 {
    let set = shared.config.eri.as_ref().and_then(|eri| eri.mem_per_gpu);
    let dims = &shared.dims;
    match (set, shared.aux.as_ref()) {
        (Some(limit), _) => limit,
        (None, Some(aux)) if EriManager::derivatives_reach(&dims.eri).is_ok() => {
            let run = batch_least(shared, aux, 1);
            let cross = EriManager::hessian_least(&dims.eri, aux, dims.n_beta, 1).0;
            // The several GPUs' copies are the same at any count past one.
            let cubic = (shared.config.cubic.is_some()
                && EriManager::cubic_reach(&dims.eri).is_ok())
            .then(|| [1, 2].map(|gpus| DfCubicStep::mem_per_gpu(dims, aux, gpus, 1)))
            .map_or(0, |[one, more]| one.max(more));
            DEFAULT_MEM_PER_GPU
                .max(run.0.max(run.1).max(cross) as u64)
                .max(cubic)
        }
        (None, _) => DEFAULT_MEM_PER_GPU,
    }
}

/// The occupied columns of the cross terms' batch the ERI buffer holds:
/// the most, from one to `n_occ`, whose [`EriManager::hessian_least`] is
/// within the Hessian's limit ([`eri_limit`]); 0 when not even one is,
/// which `df_hessian` refuses. The `eri` step makes the manager at this
/// many, so the two agree.
///
/// [`EriManager::hessian_least`]: crate::EriManager::hessian_least
pub(crate) fn cross_columns(shared: &Shared) -> usize {
    let (Some(aux), Some(_)) = (shared.aux.as_ref(), shared.config.eri.as_ref()) else {
        return 0;
    };
    let dims = &shared.dims;
    let limit = eri_limit(shared);
    (1..=dims.n_beta)
        .take_while(|&s| {
            EriManager::hessian_least(&dims.eri, aux, dims.n_beta, s).0 as u64 <= limit
        })
        .last()
        .unwrap_or(0)
}

/// The origin the dipole is taken about, bohr: the xyz frame's, which
/// `hessian_response`'s dipole columns share. A neutral molecule's
/// derivative does not depend on it.
pub(crate) const ORIGIN: [f64; 3] = [0.0; 3];

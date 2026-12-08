//! The closed-shell DF-MP2 gradient's steps after `mp2_pairs`
//! (`docs/mp2_gradient.md`, "Steps"), one to a file: `mp2_density`
//! (`density.rs`), `mp2_lagrangian` (`lagrangian.rs`), `mp2_response`
//! (`response.rs`), `mp2_df_gradient` (`df.rs`) and `mp2_gradient`
//! (`sum.rs`).
//!
//! `calculation = "mp2_gradient"` plans the five after `mp2_pairs`, and
//! no `mp2`: `mp2_density`'s walk gives the pair energies too, and it
//! reports the energy. The steps that call the ERI manager each declare
//! their calls' least of it (`Step::demands`), and the `eri` step makes
//! the ERI buffer at the fold.
//!
//! **Their files** (`docs/step_files.md`, "Files"), off by default, each
//! written at the step's end when it writes, under a temporary name then
//! renamed, and read in place of the work by its load, which writes the
//! bytes it read; every array float64 in Fortran order, the slab's bytes
//! as they are. Each step's module lists its own.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::flow::Step;

use fb_core_gpu::budget::{Layout, Span};
use fb_integrals::df_eri::EriManager;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::mp2::orbitals;
use crate::steps::write_file;

mod density;
mod df;
mod lagrangian;
mod response;
mod sum;

pub use density::{Mp2DensityOutput, Mp2DensityStep};
pub use df::{Mp2DfGradientOutput, Mp2DfGradientStep};
pub use lagrangian::{Mp2LagrangianOutput, Mp2LagrangianStep};
pub use response::{Mp2ResponseOutput, Mp2ResponseStep};
pub use sum::{Mp2GradientOutput, Mp2GradientStep};

/// The bytes of one column of a store and of its partner, `2 n_aux`
/// doubles: the least the ERI buffer and its staging hold for
/// [`EriManager::fit`](crate::EriManager::fit).
fn fit_least(dims: &Dims) -> usize {
    2 * dims.eri.n_aux * size_of::<f64>()
}

/// The Lagrangian's two calls of
/// [`EriManager::lambda`](crate::EriManager::lambda) at `n_act` active
/// occupied orbitals and `n_vir` virtuals, each `(n_r, n_l)`: Λ°, Γ's
/// virtual index back-transformed, and Λᵛ, its occupied one.
pub(crate) fn passes(n_act: usize, n_vir: usize) -> [(usize, usize); 2] {
    [(n_vir, n_act), (n_act, n_vir)]
}

/// The frozen, the active occupied and the virtual orbitals of step `S`'s
/// plan ([`orbitals`]).
///
/// # Errors
/// `InvalidConfig` with no `[mp2]`.
fn orbitals_of<S: Step<MainBus>>(shared: &Shared) -> Result<(usize, usize, usize)> {
    orbitals(&shared.config, &shared.dims)
        .ok_or_else(|| Error::config(format!("the {} step runs with [mp2]", S::NAME)))
}

/// The doubles of a slab laid out as B_ia, `n_aux × n_act × n_vir`, when
/// `copies` of it fit the host cap together: `what`, a step's own, beside
/// the ones the plan holds before it, B_ia the first. There is no
/// disk-backed slab.
///
/// # Errors
/// `Unsupported`, naming `what`, its bytes, the copies and the cap's
/// bytes, so `--budget-only` says so before the SCF.
fn slab_len(shared: &Shared, (o, v): (usize, usize), copies: usize, what: &str) -> Result<usize> {
    let q = shared.dims.eri.n_aux;
    let len = q.checked_mul(o).and_then(|len| len.checked_mul(v));
    let bytes = len.and_then(|len| len.checked_mul(size_of::<f64>()));
    let all = bytes.and_then(|bytes| bytes.checked_mul(copies));
    match (len, all) {
        (Some(len), Some(all)) if all as u64 <= shared.host_cap => Ok(len),
        _ => Err(Error::unsupported(format!(
            "[mp2]: {what}, {q} aux functions × {o} occupied × {v} virtual orbitals, takes {} \
             bytes of the host heap, the {copies} slabs of that size the plan then holds past \
             the host cap's {}; it has no disk-backed slab",
            bytes.map_or_else(|| "more than a usize of".to_owned(), |b| b.to_string()),
            shared.host_cap
        ))),
    }
}

/// `step`'s `files` into `output` when it writes, at its end, each an
/// array of its shape.
///
/// # Errors
/// `Io`, naming the file that cannot be written.
fn write_files<S: Step<MainBus>>(shared: &Shared, files: &[(&str, Vec<usize>, &[f64])]) -> Status {
    files
        .iter()
        .try_for_each(|(file, shape, data)| write_file::<S>(shared, file, shape, data))
}

/// A gemm's dimension in step `S`.
///
/// # Errors
/// `Unsupported` past an `i32`, naming the step.
fn dim<S: Step<MainBus>>(n: usize) -> Result<i32> {
    i32::try_from(n)
        .map_err(|_| Error::unsupported(format!("{}: {n} is past a gemm's dimension", S::NAME)))
}

/// Whether the plan splits the gradient's terms: `[gradient] terms`, false
/// with no `[gradient]` (a caller's own `Dag`).
fn terms(config: &Config) -> bool {
    config.requests::<crate::GradientStep>() && config.options::<crate::GradientStep>().terms
}

/// Setup's refusal of step `S`'s write (`writes`) or load beside
/// `[gradient] terms`: its files hold the fused terms alone.
///
/// # Errors
/// `InvalidConfig`, naming the step's table.
fn refuse_beside_terms<S: Step<MainBus>>(config: &Config, writes: bool) -> Status {
    if terms(config) && (config.loads(S::NAME) || (writes && config.writes(S::NAME))) {
        return Err(Error::config(format!(
            "[{}] load or write beside [gradient] terms = true: its files hold the fused \
             terms alone",
            S::NAME
        )));
    }
    Ok(())
}

/// `mp2_df_gradient`'s scratch on gpu0, one layout for `mem_budget`'s
/// declaration and `run`'s carving: the fit's and pass two's scratch at
/// the start of each kind ([`EriManager::three_center_scratch`] past
/// [`EriManager::fit_scratch`]), then D̄ in the MO basis, `C D̄` and D_rel
/// on the device; pinned, D̄'s and D_rel's host ends.
pub(super) struct DfGradientTenants {
    pub(super) device: Layout,
    pub(super) pinned: Layout,
    /// The bytes every GPU declares: the fit's and pass two's.
    pub(super) manager: (usize, usize),
    pub(super) d_bar: Span<f64>,
    pub(super) left: Span<f64>,
    pub(super) d_rel: Span<f64>,
    pub(super) h_d_bar: Span<f64>,
    pub(super) h_d_rel: Span<f64>,
}

/// The layout at `dims`.
pub(super) fn df_gradient_tenants(dims: &Dims) -> DfGradientTenants {
    let n2 = dims.n_ao * dims.n_ao;
    let manager = EriManager::three_center_scratch(
        &dims.eri,
        dims.n_atom,
        2,
        EriManager::fit_scratch(&dims.eri, (0, 0)),
    );
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _: Span<u8> = device.span(manager.0);
    let _: Span<u8> = pinned.span(manager.1);
    DfGradientTenants {
        manager,
        d_bar: device.span(n2),
        left: device.span(n2),
        d_rel: device.span(n2),
        h_d_bar: pinned.span(n2),
        h_d_rel: pinned.span(n2),
        device,
        pinned,
    }
}

//! The steps, each in its crudest form. They and the bus are one crate, so
//! the bus names every `Output` and a step's writes are private to its
//! module.

/// A solver's flag read: its download's `Pending` (joined with the
/// results the flag vouches for) synced, after the step's last enqueue,
/// which waits for no part of the step still to come; the host copies, or
/// the sync's failure.
macro_rules! solver_flag {
    ($e:expr) => {{
        #[allow(
            clippy::disallowed_methods,
            reason = "a step reading a solver's flag after its last enqueue (docs/gpu_layer.md, \"The runtime\")"
        )]
        let host = $e.sync();
        host
    }};
}

pub mod core_hamiltonian;
pub mod cubes;
pub mod cubic;
pub mod cubic_response;
pub mod df_cubic;
pub mod eri;
pub mod gradient;
pub mod guess;
pub mod hessian;
pub mod hessian_response;
pub mod hessian_shell;
pub mod metric;
pub mod mo_store;
pub mod mp2;
pub mod multipoles;
pub mod one_electron_cubic;
pub mod one_electron_gradient;
pub mod one_electron_hessian;
pub mod orthogonalizer;
pub mod overlap;
pub mod scf;

use std::path::Path;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, LockId, ManagerId, staging, triangle_len};
use fb_core_gpu::device::{wwr_blas_operation, wwr_blas_side_mode};
use fb_core_gpu::flow::Step;
use serde::de::DeserializeOwned;

use crate::bus::{Config, Dims, MainBus, Shared};

/// The registry's trait and kinds, which every step implements, beside
/// what the steps share.
pub(crate) use crate::registry::{Entry, StepKind};

/// The privileged GPU.
pub(crate) const GPU0: usize = 0;

/// BLAS's untransposed operand.
pub(crate) const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
/// BLAS's transposed operand.
pub(crate) const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
/// `dgmm`'s diagonal on the left: `diag(x) A`.
pub(crate) const LEFT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT;
/// `dgmm`'s diagonal on the right: `A diag(x)`.
pub(crate) const RIGHT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_RIGHT;

/// Step `S`'s table of the config, named as the step is.
///
/// # Errors
/// `InvalidConfig` when the config has no such table.
pub(crate) fn table<S: Step<MainBus>, T>(table: Option<&T>) -> Result<&T> {
    table.ok_or_else(|| Error::config(format!("the {} step runs with [{}]", S::NAME, S::NAME)))
}

/// `[eri]`'s aux basis, which step `S` reads.
///
/// # Errors
/// `InvalidConfig` when the config has no `[eri]`.
pub(crate) fn aux_basis<S: Step<MainBus>>(shared: &Shared) -> Result<&BasisSet> {
    shared
        .aux
        .as_ref()
        .ok_or_else(|| Error::config(format!("the {} step runs with [eri]'s aux basis", S::NAME)))
}

/// Step `S`'s line of its batch widths and passes, `line` after `step
/// '<name>': `, logged once a run, before its first batch or after the
/// call that measured them, and flushed at once, so a run stopped part way
/// keeps it: at `warn` when `narrow`, a width of one short of every item,
/// else at `info` (`docs/diagnostics.md`, "What a step says").
pub(crate) fn log_widths<S: Step<MainBus>>(line: std::fmt::Arguments<'_>, narrow: bool) {
    if narrow {
        log::warn!("step '{}': {line}", S::NAME);
    } else {
        log::info!("step '{}': {line}", S::NAME);
    }
    fb_core::log::flush();
}

/// The host copy of a host step's product, `len` doubles on the heap, for
/// a step that writes its files (`[<step>] write`;
/// [`Config::writes`](crate::Config::writes)); `None` for any other, a
/// load that does not write among them. The one place a host copy is
/// decided: the step writes its file from the copy at its end, and a load
/// that writes reads its file into it, so it writes the bytes it read; a
/// load that does not reads into the buffer the build fills
/// (`docs/step_files.md`, "Writing").
pub(crate) fn host_copy<S: Step<MainBus>>(
    shared: &Shared,
    budget: &Budget<'_>,
    len: usize,
) -> Option<HeapSlab<f64>> {
    shared.config.writes(S::NAME).then(|| budget.heap(len))
}

/// Setup's refusals of step `S`'s load, each `InvalidConfig` naming the
/// step's table (`docs/step_files.md`, "Config", "Loading"): a load with
/// no `input`, a file missing from `input`,
/// and an array of the wrong shape, read from its header alone. Nothing
/// beyond the sizes is checked. A step that does not load passes.
///
/// # Errors
/// Those refusals.
pub(crate) fn check_load<S: Entry>(config: &Config, dims: &Dims) -> Result<()> {
    let name = S::NAME;
    if !config.loads(name) {
        return Ok(());
    }
    let refused = |why: String| Error::config(format!("[{name}] load = true: {why}"));
    let Some(input) = &config.input else {
        return Err(refused(
            "no input is set, the directory a loading step reads its files from".to_owned(),
        ));
    };
    for (file, shape) in S::files(config, dims) {
        check_file(input, file, &shape, refused)?;
    }
    Ok(())
}

/// Setup's refusals of one file `input` must hold, each `refused` of its
/// reason: `file` missing, and an `.npy` whose shape, read from its header
/// alone, is not `shape`. A file that is no `.npy` is checked for its
/// presence alone.
///
/// # Errors
/// Those refusals.
pub(crate) fn check_file(
    input: &Path,
    file: &str,
    shape: &[usize],
    refused: impl Fn(String) -> Error,
) -> Result<()> {
    let path = input.join(file);
    if !path.is_file() {
        return Err(refused(format!("'{}' is missing", path.display())));
    }
    if !file.ends_with(".npy") {
        return Ok(());
    }
    let read = fb_io::npy::read_npy_shape(&path).map_err(|e| refused(e.message))?;
    if read != shape {
        return Err(refused(format!(
            "'{}' has shape {read:?}, not {shape:?}",
            path.display()
        )));
    }
    Ok(())
}

/// Step `S`'s file `file`, an array of `shape` in `data`, written into
/// `output` when the step writes (`docs/step_files.md`, "Writing"): at the
/// step's end, blocking it, under a temporary name then renamed
/// ([`fb_io::npy::write_npy`]), with no fsync. Nothing with `output` unset
/// (a test's).
///
/// # Errors
/// `Io`, naming the file that cannot be written.
pub(crate) fn write_file<S: Step<MainBus>>(
    shared: &Shared,
    file: &str,
    shape: &[usize],
    data: &[f64],
) -> Status {
    let config = &shared.config;
    match &config.output {
        Some(dir) if config.writes(S::NAME) => fb_io::npy::write_npy(&dir.join(file), shape, data),
        _ => Ok(()),
    }
}

/// Step `S`'s file `file` from `input`, an array of `shape`, into `out`,
/// for its load; setup checked the file's shape ([`check_load`]).
///
/// # Errors
/// [`fb_io::npy::read_npy_into`]'s: `Io` for a file gone or cut short
/// since setup.
pub(crate) fn read_file<S: Step<MainBus>>(
    shared: &Shared,
    file: &str,
    shape: &[usize],
    out: &mut [f64],
) -> Status {
    fb_io::npy::read_npy_into(&input::<S>(shared)?.join(file), shape, out)
}

/// Step `S`'s square file `file` of order `n` from `input`, loaded as its
/// packed lower triangle into `staged`, the staging a host step's build
/// fills ([`upload_triangle`](fb_core_gpu::flow::upload_triangle)); setup checked the file's shape
/// ([`check_load`]). With a host copy (the step writes, [`host_copy`]) the
/// file is read into it whole, so the step writes the bytes it read, and
/// the triangle packed from it; with none it is read straight into
/// `staged` ([`fb_io::npy::read_npy_lower_into`]), no square copy held.
///
/// # Errors
/// [`read_file`]'s.
#[debug_requires(eq!(staged.len(), triangle_len(n)), "staged is the triangle")]
pub(crate) fn read_triangle<S: Step<MainBus>>(
    shared: &Shared,
    file: &str,
    n: usize,
    host: Option<&mut [f64]>,
    staged: &mut [f64],
) -> Status {
    let Some(host) = host else {
        return fb_io::npy::read_npy_lower_into(&input::<S>(shared)?.join(file), n, staged);
    };
    read_file::<S>(shared, file, &[n, n], host)?;
    // Element (p, q), q <= p, of the column-major copy, row by row.
    for p in 0..n {
        let at = p * (p + 1) / 2;
        for (q, packed) in staged[at..=at + p].iter_mut().enumerate() {
            *packed = host[p + q * n];
        }
    }
    Ok(())
}

/// Step `S`'s JSON `file` from `input`, read as the record `R`: the fields
/// its `Output` holds. The one reader of every step's JSON record; a step
/// whose record must also agree with its config checks the `R` it returns.
///
/// # Errors
/// `Io` for a file that cannot be read; `InvalidConfig`, naming the step's
/// table and the file, for one that does not parse as the record.
pub(crate) fn read_record<S: Step<MainBus>, R: DeserializeOwned>(
    shared: &Shared,
    file: &str,
) -> Result<R> {
    let refused = |why: String| Error::config(format!("[{}] load = true: {why}", S::NAME));
    let Some(input) = &shared.config.input else {
        return Err(refused("no input is set".to_owned()));
    };
    let path = input.join(file);
    let text = std::fs::read_to_string(&path)
        .map_err(|e| Error::io(format!("cannot read '{}': {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| refused(format!("'{}': {e}", path.display())))
}

/// The directory step `S`'s load reads from, `input`.
///
/// # Errors
/// `InvalidConfig` with no `input`, which setup refuses first.
pub(crate) fn input<S: Step<MainBus>>(shared: &Shared) -> Result<&Path> {
    shared
        .config
        .input
        .as_deref()
        .ok_or_else(|| Error::config(format!("[{}] load = true with no input", S::NAME)))
}

/// The locks of a step that reaches the ERI manager on every GPU: the
/// manager's and every GPU's; the wrapper takes them in rank order.
pub(crate) fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
}

/// The device scratch of a host step that uploads a packed triangle of
/// order `n` ([`upload_triangle`](fb_core_gpu::flow::upload_triangle)): the triangle's device end on each of
/// the `gpus` its `Output` is on, declared on each.
pub(crate) fn declare_triangles(budget: &Budget<'_>, n: usize, gpus: usize) {
    let bytes = staging(triangle_len(n)).0.bytes();
    for gpu in 0..gpus {
        budget.scratch(gpu, Kind::Device, bytes);
    }
}

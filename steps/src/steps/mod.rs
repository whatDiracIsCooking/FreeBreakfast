//! The steps, each in its crudest form. They and the bus are one crate, so
//! the bus names every `Output` and a step's writes are private to its
//! module.
//!
//! The steps named as the C++ tree's (`overlap`, `core_hamiltonian`,
//! `metric`, `guess`, `orthogonalizer`, `eri`, `scf`) port
//! `cpp-final:src/pipeline`'s.

mod carry;
pub(crate) mod casci;
pub(crate) mod caspt2;
pub(crate) mod casscf;
pub(crate) mod ccsd;
pub(crate) mod core_hamiltonian;
pub(crate) mod cubes;
pub(crate) mod cubic;
pub(crate) mod cubic_response;
pub(crate) mod densities;
pub(crate) mod df_cubic;
pub(crate) mod eom;
pub(crate) mod eri;
pub(crate) mod gradient;
pub(crate) mod guess;
pub(crate) mod hessian;
pub(crate) mod hessian_response;
pub(crate) mod hessian_shell;
pub(crate) mod metric;
pub(crate) mod mo_store;
pub(crate) mod mp2;
pub(crate) mod multipoles;
pub(crate) mod nac;
pub(crate) mod nevpt2;
pub(crate) mod one_electron_cubic;
pub(crate) mod one_electron_gradient;
pub(crate) mod one_electron_hessian;
pub(crate) mod orthogonalizer;
pub(crate) mod overlap;
pub(crate) mod scf;
pub(crate) mod selection;

use std::path::Path;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::{lower_index, triangle_len};
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, LockId, ManagerId};
use fb_core_gpu::flow::{Step, staging};
use serde::de::DeserializeOwned;

use crate::bus::{MainBus, Shared};

/// The registry's trait and kinds, which every step implements, beside
/// what the steps share.
pub(crate) use crate::registry::{Entry, StepKind};

/// The privileged GPU.
pub(crate) const GPU0: usize = 0;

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
/// call that measured them: at `warn` when `narrow`, a width of one short
/// of every item, else at `info` (`docs/diagnostics.md`, "What a step
/// says"). Either level is flushed as it is written, so a run stopped part
/// way keeps it.
pub(crate) fn log_widths<S: Step<MainBus>>(line: std::fmt::Arguments<'_>, narrow: bool) {
    if narrow {
        log::warn!("step '{}': {line}", S::NAME);
    } else {
        log::info!("step '{}': {line}", S::NAME);
    }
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
) -> Option<HeapBuf<f64>> {
    shared.config.writes(S::NAME).then(|| budget.heap(len))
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

/// Step `S`'s file `file` from `input`, an array of `shape`, into `out`,
/// for its load; setup checked the file's shape ([`check_load`](crate::files::check_load)).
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
    read_file_in(input::<S>(shared)?, file, shape, out)
}

/// [`read_file`]'s from `dir`, a directory a step reads beside `input`
/// (`[casscf] earlier_input`), its file's shape checked at setup.
///
/// # Errors
/// [`read_file`]'s.
pub(crate) fn read_file_in(dir: &Path, file: &str, shape: &[usize], out: &mut [f64]) -> Status {
    fb_io::npy::read_npy_into(&dir.join(file), shape, out)
}

/// Step `S`'s square file `file` of order `n` from `input`, loaded as its
/// packed lower triangle into `staged`, the staging a host step's build
/// fills ([`upload_triangle`](fb_core_gpu::flow::upload_triangle)); setup checked the file's shape
/// ([`check_load`](crate::files::check_load)). With a host copy (the step writes, [`host_copy`]) the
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
        let at = lower_index(p, 0);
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
    let refused =
        |why: String| Error::config(format!("[{}] load = true: {why}", table_name::<S>()));
    let Some(input) = &shared.config.input else {
        return Err(refused("no input is set".to_owned()));
    };
    read_json(&input.join(file), refused)
}

/// The JSON record at `path`, read as `R`: [`read_record`]'s read, for a
/// record a table's setup reads from the directory its config names
/// (`[rasscf] start = "input"`'s `rasscf.json`).
///
/// # Errors
/// `Io` for a file that cannot be read; `refused` of why for one that does
/// not parse as the record.
pub(crate) fn read_json<R: DeserializeOwned>(
    path: &Path,
    refused: impl Fn(String) -> Error,
) -> Result<R> {
    let text = std::fs::read_to_string(path)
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
        .ok_or_else(|| Error::config(format!("[{}] load = true with no input", table_name::<S>())))
}

/// Step `S`'s table as the config spells it, its `TABLE` by its row
/// (`scf.localization`), its name where the registry parses no table of it.
fn table_name<S: Step<MainBus>>() -> &'static str {
    crate::registry::named(S::NAME).map_or(S::NAME, |r| r.table)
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

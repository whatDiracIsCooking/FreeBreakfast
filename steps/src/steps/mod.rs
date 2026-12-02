//! The steps, each in its crudest form. They and the bus are one crate, so
//! the bus names every `Output` and a step's writes are private to its
//! module.

/// A loop's turn read: the downloads' joined `Pending` synced, after the
/// turn's last enqueue; the host copies, or the sync's failure.
macro_rules! turn_read {
    ($e:expr) => {{
        #[allow(
            clippy::disallowed_methods,
            reason = "a loop deciding on the host reads its turn's results through their downloads' joined `Pending`, after the turn's last enqueue (docs/gpu_layer.md, \"The runtime\")"
        )]
        let host = $e.sync();
        host
    }};
}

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
mod diis;
pub mod eri;
pub mod gradient;
pub mod guess;
mod harmonic;
pub mod hessian;
pub mod hessian_response;
pub mod localization;
pub mod metric;
pub mod one_electron_gradient;
pub mod one_electron_hessian;
pub mod orthogonalizer;
pub mod overlap;
mod pcg;
mod roothaan;
pub mod scf;
mod scf_open;

use std::path::Path;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::budget::{
    Budget, DeviceBuf, HeapSlab, Kind, Layout, Lease, LockId, ManagerId, PinnedScratch, Span,
};
use fb_core_gpu::device::{ForkStream, upload_each, wwr_blas_operation, wwr_blas_side_mode};
use fb_core_gpu::flow::{Bus, Plan, Step, StepStreams};
use serde_json::Value;

use crate::bus::{Config, Dims, MainBus, Shared};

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

/// What a step says about itself after execute mode and the products it
/// writes, beside its `Output`: each a function of the `Output` and
/// [`Shared`], reached through the step's row of [`REPORTS`]. The default
/// says nothing and writes nothing.
pub(crate) trait Report: Step<MainBus> {
    /// The step, for [`Plan::output`].
    const STEP: Self;

    /// Its lines, which the binary prints after the run's times.
    fn lines(_out: &Self::Output, _shared: &Shared) -> Vec<String> {
        Vec::new()
    }

    /// Its products, into `dir`.
    ///
    /// # Errors
    /// `Io`, naming the file that cannot be written.
    fn write(_out: &Self::Output, _shared: &Shared, _dir: &Path) -> Status {
        Ok(())
    }

    /// Its entries in `timing.json`'s object.
    fn timing(_out: &Self::Output, _shared: &Shared, _timing: &mut Value) {}
}

/// A row of [`REPORTS`]: a step's name and its [`Report`] over the plan.
pub(crate) struct Reporter {
    name: &'static str,
    /// [`Report::lines`].
    pub(crate) lines: fn(&Plan<MainBus>) -> Vec<String>,
    /// [`Report::write`].
    pub(crate) write: fn(&Plan<MainBus>, &Path) -> Status,
    /// [`Report::timing`].
    pub(crate) timing: fn(&Plan<MainBus>, &mut Value),
}

impl Reporter {
    /// The row of step `S`.
    const fn of<S: Report>() -> Reporter {
        Reporter {
            name: S::NAME,
            lines: lines_of::<S>,
            write: write_of::<S>,
            timing: timing_of::<S>,
        }
    }
}

/// [`Report::lines`] of `S`'s `Output` in `plan`.
fn lines_of<S: Report>(plan: &Plan<MainBus>) -> Vec<String> {
    S::lines(&plan.output(S::STEP), plan.bus().shared())
}

/// [`Report::write`] of `S`'s `Output` in `plan`.
fn write_of<S: Report>(plan: &Plan<MainBus>, dir: &Path) -> Status {
    S::write(&plan.output(S::STEP), plan.bus().shared(), dir)
}

/// [`Report::timing`] of `S`'s `Output` in `plan`.
fn timing_of<S: Report>(plan: &Plan<MainBus>, timing: &mut Value) {
    S::timing(&plan.output(S::STEP), plan.bus().shared(), timing);
}

/// The steps that say something or write something: a step's row here
/// is all [`Run::report`](crate::Run::report) and
/// [`Run::write`](crate::Run::write) know of it.
static REPORTS: [Reporter; 7] = [
    Reporter::of::<eri::EriStep>(),
    Reporter::of::<scf::ScfStep>(),
    Reporter::of::<localization::LocalizationStep>(),
    Reporter::of::<gradient::DfGradientStep>(),
    Reporter::of::<gradient::GradientStep>(),
    Reporter::of::<hessian_response::HessianResponseStep>(),
    Reporter::of::<hessian::HessianStep>(),
];

/// The rows of [`REPORTS`] of the steps in `plan`, in the DAG's order.
pub(crate) fn reporters(plan: &Plan<MainBus>) -> impl Iterator<Item = &'static Reporter> {
    plan.edges()
        .into_iter()
        .filter_map(|(name, _)| REPORTS.iter().find(|r| r.name == name))
}

/// The host copy of a host step's product, `len` doubles on the heap, for
/// a step that writes its files or loads them (`[<step>] write`, `load`;
/// [`Config::writes`](crate::Config::writes)); `None` for any other. The
/// one place a host copy is decided: the step writes its file from the
/// copy at its end, and a load reads its file into it
/// (`docs/step_files.md`, "Writing").
pub(crate) fn host_copy<S: Step<MainBus>>(
    shared: &Shared,
    budget: &Budget<'_>,
    len: usize,
) -> Option<HeapSlab<f64>> {
    let config = &shared.config;
    (config.writes(S::NAME) || config.loads(S::NAME)).then(|| budget.heap(len))
}

/// A step's files (`docs/step_files.md`, "Files"): what it writes into
/// `output` at its end and what its load reads from `input`, each named by
/// the step, with an array's shape from the dimensions; a file that is no
/// `.npy` is checked for its presence alone. [`plan`](crate::plan) adds
/// only a step that implements it, so a step without it does not compile.
/// The default is none: such a step always runs, and `load = true` on it
/// is refused at setup ([`check_load`]); #2250 removes the default.
pub(crate) trait Files: Step<MainBus> {
    /// The step's files, each its name and its shape.
    fn files(_dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        Vec::new()
    }
}

/// Setup's refusals of step `S`'s load, each `InvalidConfig` naming the
/// step's table (`docs/step_files.md`, "Config", "Loading"): a load with
/// no `input`, a step that names no files, a file missing from `input`,
/// and an array of the wrong shape, read from its header alone. Nothing
/// beyond the sizes is checked. A step that does not load passes.
///
/// # Errors
/// Those refusals.
pub(crate) fn check_load<S: Files>(config: &Config, dims: &Dims) -> Result<()> {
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
    let files = S::files(dims);
    if files.is_empty() {
        return Err(refused(format!("the {name} step has no files to load")));
    }
    for (file, shape) in files {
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
    let input = shared
        .config
        .input
        .as_ref()
        .ok_or_else(|| Error::config(format!("[{}] load = true with no input", S::NAME)))?;
    fb_io::npy::read_npy_into(&input.join(file), shape, out)
}

/// The locks of a step that reaches the ERI manager on every GPU: the
/// manager's and every GPU's; the wrapper takes them in rank order.
pub(crate) fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
}

/// syevd's work buffer for a step's eigensolves at `orders`, in doubles:
/// the largest of `query` at each, asked in turn, so one work buffer
/// serves them all. `mem_budget` asks through
/// [`Shared::syevd_lwork`](crate::bus::Shared::syevd_lwork) and `run`
/// through gpu0's handle, at the same orders: the cards of a run are alike.
///
/// # Errors
/// A query's failure.
pub(crate) fn syevd_lwork(
    orders: impl IntoIterator<Item = usize>,
    mut query: impl FnMut(usize) -> Result<usize>,
) -> Result<usize> {
    orders
        .into_iter()
        .try_fold(0, |lwork, n| Ok(lwork.max(query(n)?)))
}

/// A host step's staging, one layout for `mem_budget`'s declaration and
/// `run`'s carving: `len` doubles, the host end of its upload, or a packed
/// triangle's device end ([`declare_triangles`]).
pub(crate) fn staging(len: usize) -> (Layout, Span<f64>) {
    let mut l = Layout::new();
    let span = l.span(len);
    (l, span)
}

/// The length of the packed lower triangle of order `n`, `n (n + 1) / 2`.
pub(crate) fn triangle_len(n: usize) -> usize {
    n * (n + 1) / 2
}

/// The device scratch of a host step that uploads a packed triangle of
/// order `n` ([`upload_triangle`]): the triangle's device end on each of
/// the `gpus` its `Output` is on, declared on each.
pub(crate) fn declare_triangles(budget: &Budget<'_>, n: usize, gpus: usize) {
    let bytes = staging(triangle_len(n)).0.bytes();
    for gpu in 0..gpus {
        budget.scratch(gpu, Kind::Device, bytes);
    }
}

/// The packed lower triangle at the front of `full` (`(p, q)`, `q <= p`,
/// at `p (p + 1) / 2 + q`) written out over it as the full symmetric
/// `n × n` matrix, in place: a host-backed GPU's copy, and a host copy.
#[debug_requires(le!(n * n, full.len()), "full holds the n × n matrix")]
pub(crate) fn unpack_lower_in_place(n: usize, full: &mut [f64]) {
    // Row p of the triangle moves from p (p + 1) / 2 to n p, the last row
    // first: its new place is at or past its old one and past every
    // earlier row's old place, so each row moves before it is overwritten.
    for p in (0..n).rev() {
        let from = p * (p + 1) / 2;
        full.copy_within(from..=from + p, n * p);
    }
    for p in 0..n {
        for q in 0..p {
            full[q * n + p] = full[p * n + q];
        }
    }
}

/// `dsts` split by where the bytes go: the leading GPUs with no stream of
/// the step's, whose buffers must be host-backed, as their host memory;
/// then each later GPU, its index, its first stream and its buffer.
///
/// # Errors
/// `InvalidConfig` for a GPU the step has no stream on whose buffer is not
/// host-backed, or one with no stream after one with a stream.
#[allow(clippy::type_complexity, reason = "one split, named by its doc")]
fn by_stream<'s, 'd>(
    streams: &'s StepStreams,
    dsts: &'d mut [DeviceBuf<f64>],
) -> Result<(
    Vec<&'d mut [f64]>,
    Vec<(usize, &'s ForkStream, &'d mut DeviceBuf<f64>)>,
)> {
    let stream_of = |gpu: usize| {
        streams
            .gpus()
            .iter()
            .find(|g| g.gpu() == gpu)
            .and_then(|g| g.streams().first())
    };
    let lead = (0..dsts.len())
        .take_while(|&gpu| stream_of(gpu).is_none())
        .count();
    let (host_backed, on_streams) = dsts.split_at_mut(lead);
    let hosts = host_backed
        .iter_mut()
        .enumerate()
        .map(|(gpu, dst)| {
            dst.host().ok_or_else(|| {
                Error::config(format!(
                    "a host step uploads to gpu {gpu}, which it has no stream on"
                ))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let devices = on_streams
        .iter_mut()
        .enumerate()
        .map(|(i, dst)| {
            let gpu = lead + i;
            stream_of(gpu).map(|s| (gpu, s, dst)).ok_or_else(|| {
                Error::config(format!(
                    "a host step uploads to gpu {gpu}, which it has no stream on, after a GPU it has one on"
                ))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((hosts, devices))
}

/// A host step's copies: its staged bytes into `dsts[gpu]` on each `gpu`
/// in turn, on the step's stream there, under one `Pending` ([`upload_each`]),
/// so one staging serves every GPU. The `Pending` is dropped: the staged bytes are a
/// tenant of the step's lease, carved until the lease drops after the
/// wrapper's step-end sync, so its leak costs nothing. On a host-backed
/// plan, with no device behind the GPUs, the bytes go straight into each
/// buffer's host memory.
///
/// # Errors
/// An enqueue's failure; `InvalidConfig` as [`by_stream`]'s.
pub(crate) fn upload(
    streams: &StepStreams,
    dsts: &mut [DeviceBuf<f64>],
    staged: PinnedScratch<'_, f64>,
) -> Status {
    let (hosts, devices) = by_stream(streams, dsts)?;
    for host in hosts {
        let n = host.len().min(staged.len());
        host[..n].copy_from_slice(&staged[..n]);
    }
    drop(upload_each(
        staged,
        devices.into_iter().map(|(_, s, dst)| (s, dst)),
    )?);
    Ok(())
}

/// A host step's packed copies: the packed lower triangle of order `n` at
/// the front of `staged` uploaded, half the square's bytes, into each GPU's
/// triangle in the step's device scratch ([`declare_triangles`]) under one
/// `Pending`, as [`upload`]'s, then written out as the full symmetric
/// matrix into `dsts[gpu]` on the same stream there
/// ([`fb_integrals_sys::unpack_lower`]), so no host unpack is on the path.
/// On a host-backed plan each buffer's host memory takes the triangle and
/// unpacks it in place ([`unpack_lower_in_place`]).
///
/// # Errors
/// An enqueue's or a launch's failure; `InvalidConfig` as [`by_stream`]'s.
#[debug_requires(le!(triangle_len(n), staged.len()), "staged holds the triangle")]
pub(crate) fn upload_triangle(
    streams: &StepStreams,
    scratch: &Lease<'_>,
    n: usize,
    dsts: &mut [DeviceBuf<f64>],
    staged: PinnedScratch<'_, f64>,
) -> Status {
    let len = triangle_len(n);
    let (hosts, devices) = by_stream(streams, dsts)?;
    for host in hosts {
        host[..len].copy_from_slice(&staged[..len]);
        unpack_lower_in_place(n, host);
    }
    let mut triangles = devices
        .into_iter()
        .map(|(gpu, s, dst)| (s, scratch.device(gpu, staging(len).1), dst))
        .collect::<Vec<_>>();
    drop(upload_each(
        staged,
        triangles.iter_mut().map(|(s, tri, _)| (*s, tri)),
    )?);
    for (s, tri, dst) in &mut triangles {
        fb_integrals_sys::unpack_lower(s.stream(), n, tri, *dst)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{REPORTS, unpack_lower_in_place};

    /// Every step that implements [`Report`](super::Report) has its row in
    /// [`REPORTS`], read off the sources: a step without one says nothing
    /// and writes nothing, and nothing else would notice.
    #[test]
    fn every_report_has_a_row() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/steps");
        let module = std::fs::read_to_string(dir.join("mod.rs")).expect("mod.rs reads");
        let rows = &module[module.find("static REPORTS").expect("REPORTS is in mod.rs")..];
        let rows = &rows[..rows.find("];").expect("REPORTS ends")];
        let mut impls = 0;
        for file in std::fs::read_dir(&dir).expect("the steps' directory reads") {
            let path = file.expect("an entry reads").path();
            let source = std::fs::read_to_string(&path).expect("a step's source reads");
            for step in source
                .lines()
                .filter_map(|l| l.strip_prefix("impl Report for "))
            {
                let step = step.trim_end_matches(" {");
                assert!(
                    rows.contains(&format!("::{step}>()")),
                    "{step} implements Report in {} but has no row in REPORTS",
                    path.display()
                );
                impls += 1;
            }
        }
        assert_eq!(impls, REPORTS.len(), "one row per Report");
    }

    /// Every step names its files: each `impl Step<MainBus> for` a step
    /// in the steps' sources has its `impl Files for` beside it, read off
    /// the sources (a test-only probe, indented, aside). [`plan`]'s bound
    /// refuses to compile a planned step without one; this holds it for
    /// every step (`docs/step_files.md`, "Rules that change").
    ///
    /// [`plan`]: crate::plan
    #[test]
    fn every_step_names_its_files() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/steps");
        let mut steps = 0;
        for file in std::fs::read_dir(&dir).expect("the steps' directory reads") {
            let path = file.expect("an entry reads").path();
            let source = std::fs::read_to_string(&path).expect("a step's source reads");
            for step in source
                .lines()
                .filter_map(|l| l.strip_prefix("impl Step<MainBus> for "))
            {
                let step = step.trim_end_matches(" {");
                assert!(
                    source.contains(&format!("impl Files for {step} ")),
                    "{step} has no impl Files in {}",
                    path.display()
                );
                steps += 1;
            }
        }
        assert_eq!(steps, 15, "the steps");
    }

    /// The triangle at the front, written out in place, is the symmetric
    /// matrix element for element, for every order through 9, and with a
    /// tail past `n²`, which is left alone.
    #[test]
    #[allow(
        clippy::disallowed_macros,
        reason = "a test's matrices, outside any step's run"
    )]
    fn the_triangle_unpacks_in_place() {
        let entry = |p: usize, q: usize| (p.max(q) * 100 + p.min(q)) as f64;
        for n in 0..10 {
            let mut full = vec![-1.0; n * n + 3];
            let mut at = 0;
            for p in 0..n {
                for q in 0..=p {
                    full[at] = entry(p, q);
                    at += 1;
                }
            }
            unpack_lower_in_place(n, &mut full);
            for p in 0..n {
                for q in 0..n {
                    assert_eq!(full[p * n + q], entry(p, q), "n {n}, ({p}, {q})");
                }
            }
            assert_eq!(full[n * n..], [-1.0; 3], "n {n}: the tail");
        }
    }
}

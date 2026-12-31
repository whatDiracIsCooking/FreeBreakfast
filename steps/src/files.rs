//! A step's files as one list (`docs/step.md`, "The file list"): each
//! file's name, its shape and the part of the step's `Output` it holds,
//! declared once in [`Entry::files`], and the one [`load`] and one
//! [`write`] that walk it, in place of each step's own. Setup's check of a
//! load ([`check_load`]) reads the names and shapes from the same list.
//!
//! The rules of `docs/step_files.md`, "Writing" and "Loading", stay: all
//! or nothing, sizes checked at setup from headers alone, each file under
//! a temporary name then renamed, no fsync. A file is written from the
//! host bytes the step's `Output` holds, where it holds them (a host
//! step's host copy, [`host_copy`](crate::steps::host_copy)); an array
//! that lives only on a device is downloaded in [`write`], and only then.
//!
//! A file the `Output` holds only at a reader's request is declared kept
//! where the `Output` says it holds it ([`File::kept`]): the generic load
//! and write take it there alone, and the step's `mem_budget`, which sees
//! the request, checks its load ([`check_kept`]).
//!
//! An array held as runs ([`File::rows`]), some on gpu0 and the rest on
//! the host, is written and loaded in its runs' order, a device run a row
//! at a time through the step's pinned staging.
//!
//! The `eri` step alone declares its files as its own ([`own`]), its
//! manager's slabs behind their lock, which the generic load and write
//! pass by: its `load` is the manager's, and its `write` writes each slab
//! whole from the list's names and shapes.

use std::io::{Read, Write};
use std::path::Path;

use fb_core::error_handling::{Error, ErrorKind, Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, LockId, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, Part as Piece, PartMut as PieceMut, Stream, part, part_mut,
};
use fb_core_gpu::flow::{Held, StepStreams, View, upload};
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::registry::{self, Entry};
use crate::steps::{GPU0, check_file};
use crate::write::write_json;

/// One file of a step's set: its name, its shape from the dimensions and
/// the options, and the part of the `Output` it holds. Public in a
/// private module, as `Entry`, whose file list returns it, is.
pub struct File<O> {
    /// The file's name in `input` and `output`.
    pub(crate) name: &'static str,
    /// An array's shape, checked at setup from its header; empty for a
    /// file that is no `.npy`, checked for its presence alone.
    pub(crate) shape: Vec<usize>,
    part: Part<O>,
    /// Where the `Output` holds the file, for one kept at a reader's
    /// request ([`File::kept`]); `None` for one it always holds.
    held: Option<fn(&O) -> bool>,
}

/// What a [`File`] holds of the `Output`, and so how the generic load and
/// write reach it.
enum Part<O> {
    /// A host array as it is held: written from it, read into it, in C
    /// order where `c_order`, else Fortran order.
    Host {
        get: fn(&O) -> &[f64],
        get_mut: fn(&mut O) -> &mut [f64],
        c_order: bool,
    },
    /// One device array, each GPU's copy of it from gpu0, in Fortran
    /// order: gpu0's downloaded through the step's pinned staging when
    /// written ([`declare_staging`]), the file uploaded to every copy
    /// from that staging when loaded. With `columns`, the buffers are not
    /// copies but the file's columns, each on gpu0, its last axis theirs.
    Device {
        get: fn(&O) -> &[DeviceBuf<f64>],
        get_mut: fn(&mut O) -> &mut [DeviceBuf<f64>],
        columns: bool,
    },
    /// A JSON record, built from the `Output` and read back into it.
    Record {
        get: fn(&O, &Shared) -> Value,
        set: fn(&mut O, &Shared, Value) -> Status,
    },
    /// A text file, a report: `put` writes it from the `Output` and the
    /// shared setup into the write's temporary file. Never read back, so
    /// neither loaded nor checked by a load.
    Text {
        put: fn(&O, &Shared, &mut dyn Write) -> Status,
    },
    /// An array held as runs in the file's order, each a piece on gpu0
    /// or host elements: a device run downloaded, or uploaded, `row`
    /// elements at a time through the step's pinned staging.
    Rows {
        get: fn(&O) -> Vec<Run<'_>>,
        get_mut: fn(&mut O) -> Vec<RunMut<'_>>,
        row: usize,
    },
    /// The step's own: its `compute` loads and writes it.
    Own,
}

/// A run of an array held as runs ([`File::rows`]), to write.
pub(crate) enum Run<'a> {
    /// A piece of it on gpu0.
    Device(Piece<'a, f64>),
    /// Elements of it on the host.
    Host(&'a [f64]),
}

/// A run of an array held as runs ([`File::rows`]), to load.
pub(crate) enum RunMut<'a> {
    /// A piece of it on gpu0.
    Device(PieceMut<'a, f64>),
    /// Elements of it on the host.
    Host(&'a mut [f64]),
}

/// An array's runs ([`File::rows`]): the write's and the load's.
pub(crate) type Runs<O> = (fn(&O) -> Vec<Run<'_>>, fn(&mut O) -> Vec<RunMut<'_>>);

/// A host array's two accessors of the `Output`: the write's and the
/// load's.
pub(crate) type HostArray<O> = (fn(&O) -> &[f64], fn(&mut O) -> &mut [f64]);

impl<O> File<O> {
    /// A host array of the `Output`, `get` for the write and `get_mut`
    /// for the load, in Fortran order, or in C order where `c_order`.
    pub(crate) fn host(
        name: &'static str,
        shape: Vec<usize>,
        c_order: bool,
        (get, get_mut): HostArray<O>,
    ) -> Self {
        let part = Part::Host {
            get,
            get_mut,
            c_order,
        };
        Self {
            name,
            shape,
            part,
            held: None,
        }
    }

    /// A device array of the `Output`, its copy on each GPU from gpu0, in
    /// Fortran order: downloaded from gpu0 through the step's pinned
    /// staging ([`declare_staging`]) when written, and uploaded to every
    /// copy when loaded.
    pub(crate) fn device(
        name: &'static str,
        shape: Vec<usize>,
        get: fn(&O) -> &[DeviceBuf<f64>],
        get_mut: fn(&mut O) -> &mut [DeviceBuf<f64>],
    ) -> Self {
        let part = Part::Device {
            get,
            get_mut,
            columns: false,
        };
        Self {
            name,
            shape,
            part,
            held: None,
        }
    }

    /// A device array of the `Output` held as its columns, one buffer each
    /// on gpu0, the file's last axis over them, in Fortran order: each
    /// column downloaded in turn into its place of the pinned staging when
    /// written, and uploaded in turn from it when loaded.
    pub(crate) fn device_columns(
        name: &'static str,
        shape: Vec<usize>,
        get: fn(&O) -> &[DeviceBuf<f64>],
        get_mut: fn(&mut O) -> &mut [DeviceBuf<f64>],
    ) -> Self {
        let part = Part::Device {
            get,
            get_mut,
            columns: true,
        };
        Self {
            name,
            shape,
            part,
            held: None,
        }
    }

    /// An array of the `Output` held as runs in the file's order, in
    /// Fortran order, `get` for the write and `get_mut` for the load: a
    /// device run moved `row` elements at a time through the step's
    /// pinned staging ([`declare_staging`]), a host run as it lies. The
    /// load refuses a header other than the write's.
    pub(crate) fn rows(
        name: &'static str,
        shape: Vec<usize>,
        row: usize,
        (get, get_mut): Runs<O>,
    ) -> Self {
        Self {
            name,
            shape,
            part: Part::Rows { get, get_mut, row },
            held: None,
        }
    }

    /// A JSON record, `get` building it from the `Output` for the write
    /// and `set` reading it back into the `Output` for the load; checked
    /// at setup for its presence alone; `set` refuses, `InvalidConfig`
    /// naming the step's table and the file, a record not the config's.
    pub(crate) fn record(
        name: &'static str,
        get: fn(&O, &Shared) -> Value,
        set: fn(&mut O, &Shared, Value) -> Status,
    ) -> Self {
        let part = Part::Record { get, set };
        Self {
            name,
            shape: Vec::new(),
            part,
            held: None,
        }
    }

    /// A text file, a report (`localization.molden`): `put` writing it
    /// from the `Output` and the shared setup, its failure to write an
    /// `Io` error naming the file; written where the step writes, never
    /// read back, so neither loaded nor checked by a load.
    pub(crate) fn text(name: &'static str, put: fn(&O, &Shared, &mut dyn Write) -> Status) -> Self {
        Self {
            name,
            shape: Vec::new(),
            part: Part::Text { put },
            held: None,
        }
    }

    /// This file kept at a reader's request: held where `held` says of the
    /// `Output`, which records the request it was budgeted at, and
    /// written and loaded there alone. Setup's check of a load
    /// ([`check_load`]) sees no request, so passes it by: the step's
    /// `mem_budget` checks it ([`check_kept`]).
    pub(crate) fn kept(self, held: fn(&O) -> bool) -> Self {
        Self {
            held: Some(held),
            ..self
        }
    }

    /// Whether `out` holds this file: always, but for a file
    /// [kept](File::kept) at a request.
    pub(crate) fn held(&self, out: &O) -> bool {
        self.held.is_none_or(|held| held(out))
    }
}

/// A step's files that its own items load and write, by name and shape:
/// the `eri` step's, whose files are its manager's slabs behind their
/// lock, loaded by the manager's own load with the rest of the build
/// beside them.
pub(crate) fn own<O>(files: impl IntoIterator<Item = (&'static str, Vec<usize>)>) -> Vec<File<O>> {
    files
        .into_iter()
        .map(|(name, shape)| File {
            name,
            shape,
            part: Part::Own,
            held: None,
        })
        .collect()
}

/// The elements of `shape`.
fn elements(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// The pinned staging of `files`' device arrays on gpu0: a span a file,
/// in the list's order, `None` for a file that is no device array.
fn staging<O>(files: &[File<O>]) -> (Layout, Vec<Option<Span<f64>>>) {
    let mut l = Layout::new();
    let spans = (files.iter())
        .map(|f| match f.part {
            Part::Device { .. } => Some(l.span(elements(&f.shape))),
            Part::Rows { row, .. } => Some(l.span(row)),
            _ => None,
        })
        .collect();
    (l, spans)
}

/// Declare step `S`'s pinned staging of its device arrays on gpu0, for a
/// step that loads or writes its files: the host end of each one's upload
/// or download. A step with a device array in its files calls it in its
/// `mem_budget`.
pub(crate) fn declare_staging<S: Entry>(shared: &Shared, budget: &Budget<'_>) {
    let bytes = staging_bytes::<S>(shared);
    if bytes > 0 {
        budget.scratch(GPU0, Kind::Pinned, bytes);
    }
}

/// The bytes of step `S`'s pinned staging of its device arrays on gpu0
/// ([`declare_staging`]), its spans from offset 0; 0 for
/// a step that neither loads nor writes, or has no device array in its
/// files.
pub(crate) fn staging_bytes<S: Entry>(shared: &Shared) -> usize {
    let config = &shared.config;
    if config.loads(S::NAME) || config.writes(S::NAME) {
        staging(&S::files(config, &shared.dims)).0.bytes()
    } else {
        0
    }
}

/// Setup's refusals of step `S`'s load, each `InvalidConfig` naming the
/// step's table (`docs/step_files.md`, "Config", "Loading"): a load beside
/// a step of its gauge that does not ([`check_gauge`]), one of a step with
/// no files, which would leave its `Output` unfilled, one with no `input`,
/// a file of its list missing from `input`, and an array of the wrong
/// shape, read from its header alone. Nothing beyond the sizes is checked.
/// A step that does not load passes, and a file [kept](File::kept) at a
/// request is [`check_kept`]'s.
///
/// # Errors
/// Those refusals.
pub(crate) fn check_load<S: Entry>(config: &Config, dims: &Dims) -> Result<()> {
    check_gauge::<S>(config)?;
    let files = S::files(config, dims);
    if config.loads(S::NAME) && files.is_empty() {
        return Err(Error::config(format!(
            "[{}] load = true: the step writes no file to load; remove the key",
            S::TABLE
        )));
    }
    check::<S>(config, files.iter().filter(|f| f.held.is_none()))
}

/// The refusal of step `S`'s load beside a step of its gauge
/// ([`Entry::gauge`]) that does not load. [`check_load`] calls it for every
/// planned step; a step also added to a DAG by hand calls it in its
/// `mem_budget`.
///
/// # Errors
/// `InvalidConfig` naming both tables.
pub(crate) fn check_gauge<S: Entry>(config: &Config) -> Result<()> {
    if !config.loads(S::NAME) {
        return Ok(());
    }
    match S::gauge(config).iter().find(|step| !config.loads(step)) {
        None => Ok(()),
        Some(step) => {
            let from = registry::named(step).map_or(*step, |r| r.table);
            Err(Error::config(format!(
                "[{}] load = true beside a [{from}] that does not load: its files are in the \
                 signs of the run that wrote them (its orbitals', CI vectors' or roots'), which \
                 another [{from}] need not share; set [{from}] load = true from the same run",
                S::TABLE
            )))
        }
    }
}

/// [`check_load`]'s refusals of the files step `S` keeps at a reader's
/// request ([`File::kept`]) and `out` holds: the `Output` its `mem_budget`
/// makes at the folded request, which calls this, still at setup.
///
/// # Errors
/// [`check_load`]'s refusals.
pub(crate) fn check_kept<S: Entry>(out: &S::Output, shared: &Shared) -> Result<()> {
    let files = S::files(&shared.config, &shared.dims);
    let kept = files
        .iter()
        .filter(|f| f.held.is_some_and(|held| held(out)));
    check::<S>(&shared.config, kept)
}

/// [`check_load`]'s and [`check_kept`]'s refusals of `files`.
fn check<'a, S: Entry>(
    config: &Config,
    files: impl Iterator<Item = &'a File<S::Output>>,
) -> Result<()>
where
    S::Output: 'a,
{
    if !config.loads(S::NAME) {
        return Ok(());
    }
    let refused = |why: String| Error::config(format!("[{}] load = true: {why}", S::TABLE));
    let Some(input) = &config.input else {
        return Err(refused(
            "no input is set, the directory a loading step reads its files from".to_owned(),
        ));
    };
    for file in files.filter(|f| !matches!(f.part, Part::Text { .. })) {
        check_file(input, file.name, &file.shape, refused)?;
    }
    Ok(())
}

/// Step `S`'s load: each file of its list read from `input` into the
/// part of `out` it holds, the buffers `compute` fills; a device array
/// read into its pinned staging and uploaded from there to every GPU's
/// copy on the step's streams. Setup checked each file's shape.
///
/// # Errors
/// `Io` for a file gone or cut short since setup; `InvalidConfig` for a
/// record that does not parse; an upload's failure.
pub(crate) fn load<S: Entry>(
    out: &mut S::Output,
    view: &View<'_, MainBus, S>,
    held: &mut Held<'_>,
    streams: &StepStreams,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let Some(input) = &shared.config.input else {
        return Err(Error::config(format!(
            "[{}] load = true with no input",
            S::TABLE
        )));
    };
    let files = S::files(&shared.config, &shared.dims);
    for (file, span) in files.iter().zip(staging(&files).1) {
        if !file.held(out) {
            continue;
        }
        let path = input.join(file.name);
        match (&file.part, span) {
            (
                Part::Host {
                    get_mut, c_order, ..
                },
                _,
            ) => {
                let data = get_mut(out);
                if *c_order {
                    fb_io::npy::read_npy_c_into(&path, &file.shape, data)?;
                } else {
                    fb_io::npy::read_npy_into(&path, &file.shape, data)?;
                }
            }
            (
                Part::Device {
                    get_mut,
                    columns: false,
                    ..
                },
                Some(span),
            ) => {
                let mut staged = scratch.pinned(GPU0, span);
                fb_io::npy::read_npy_into(&path, &file.shape, &mut staged)?;
                upload(streams, get_mut(out), staged)?;
            }
            (
                Part::Device {
                    get_mut,
                    columns: true,
                    ..
                },
                Some(span),
            ) => {
                let mut staged = scratch.pinned(GPU0, span);
                fb_io::npy::read_npy_into(&path, &file.shape, &mut staged)?;
                columns_up::<S>(held, streams, get_mut(out), staged)?;
            }
            (Part::Record { set, .. }, _) => {
                let value = parsed_record::<S>(&path)?;
                set(out, shared, value)?;
            }
            (Part::Rows { get_mut, .. }, Some(span)) => {
                let staged = scratch.pinned(GPU0, span);
                runs_up::<S>(held, streams, &path, &file.shape, get_mut(out), staged)?;
            }
            (Part::Device { .. } | Part::Rows { .. } | Part::Own | Part::Text { .. }, _) => {}
        }
    }
    Ok(())
}

/// Step `S`'s load of a device array held as `columns`, its file read into
/// `staged`: each column up from the staging's front on the stream the
/// step's work on gpu0 ends on.
fn columns_up<S: Entry>(
    held: &mut Held<'_>,
    streams: &StepStreams,
    columns: &mut [DeviceBuf<f64>],
    mut staged: PinnedScratch<'_, f64>,
) -> Status {
    let end = end_stream::<S>(held, streams)?;
    // Each column up from the staging's front, the next moved
    // there once the last's copy is done.
    for (j, column) in columns.iter_mut().enumerate() {
        let len = column.len();
        staged.copy_within(j * len..(j + 1) * len, 0);
        #[expect(
            clippy::disallowed_methods,
            reason = "a step's load waits for each column's upload before the staging's front is reused (docs/programming_model.md, \"Granularity\")"
        )]
        let back = end.upload(column, staged)?.sync()?;
        staged = back;
    }
    Ok(())
}

/// Step `S`'s record at `path`, read and parsed as JSON.
///
/// # Errors
/// `Io` for a file that cannot be read; `InvalidConfig`, naming the step's
/// table and the file, for one that does not parse.
fn parsed_record<S: Entry>(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| Error::io(format!("cannot read '{}': {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| {
        Error::config(format!(
            "[{}] load = true: '{}': {e}",
            S::TABLE,
            path.display()
        ))
    })
}

/// Step `S`'s load of an array held as `runs` from the file at `path` of
/// `shape`: its header checked against the write's, then each run read in
/// the file's order, a host run as it lies and a device run through
/// `staged`, a staging's length at a time.
///
/// # Errors
/// `Io` for a file gone or cut short; `InvalidConfig` for a header other
/// than the write's; an upload's failure.
fn runs_up<S: Entry>(
    held: &mut Held<'_>,
    streams: &StepStreams,
    path: &Path,
    shape: &[usize],
    runs: Vec<RunMut<'_>>,
    mut staged: PinnedScratch<'_, f64>,
) -> Status {
    let io = |e: std::io::Error| Error::io(format!("cannot read '{}': {e}", path.display()));
    let mut r = std::io::BufReader::new(std::fs::File::open(path).map_err(io)?);
    let header = fb_io::npy::npy_header(shape)?;
    let mut got = header.clone();
    r.read_exact(&mut got).map_err(io)?;
    if got != header {
        return Err(Error::config(format!(
            "[{}] load = true: '{}' is not of the header its write writes",
            S::TABLE,
            path.display()
        )));
    }
    let end = end_stream::<S>(held, streams)?;
    for run in runs {
        match run {
            RunMut::Host(data) => take(&mut r, data).map_err(io)?,
            RunMut::Device(mut piece) => {
                for from in (0..piece.len()).step_by(staged.len().max(1)) {
                    let len = staged.len().min(piece.len() - from);
                    take(&mut r, &mut staged[..len]).map_err(io)?;
                    let up = end.upload(&mut part_mut(&mut piece, from, len), staged)?;
                    #[expect(
                        clippy::disallowed_methods,
                        reason = "a step's load waits for each row's upload before the staging is reused (docs/programming_model.md, \"Granularity\")"
                    )]
                    let back = up.sync()?;
                    staged = back;
                }
            }
        }
    }
    Ok(())
}

/// `into` read from `r`, little-endian doubles, through a small stack
/// buffer.
fn take(r: &mut impl Read, into: &mut [f64]) -> std::io::Result<()> {
    let mut bytes = [0; 4096];
    for run in into.chunks_mut(bytes.len() / 8) {
        let bytes = &mut bytes[..8 * run.len()];
        r.read_exact(bytes)?;
        for (x, b) in run.iter_mut().zip(bytes.as_chunks::<8>().0) {
            *x = f64::from_le_bytes(*b);
        }
    }
    Ok(())
}

/// `data` to `w`, little-endian doubles.
fn put(w: &mut dyn Write, data: &[f64]) -> Status {
    (data.iter())
        .try_for_each(|v| w.write_all(&v.to_le_bytes()))
        .map_err(|e| Error::io(e.to_string()))
}

/// Step `S`'s write: each file of its list into `output` from the part
/// of `out` it holds, under a temporary name then renamed, with no
/// fsync; a device array downloaded from gpu0 into its pinned staging
/// first, on the stream the step's work on gpu0 ends on, after every
/// other stream of the step there joins it, and read on the host once
/// that download is done: the write's named host wait
/// (`docs/programming_model.md`, "Granularity"). Nothing with `output`
/// unset (a test's).
///
/// # Errors
/// `Io`, naming a file that cannot be written; a download's failure;
/// `InvalidConfig` for a device array on a plan with no stream on gpu0.
pub(crate) fn write<S: Entry>(
    out: &S::Output,
    view: &View<'_, MainBus, S>,
    held: &mut Held<'_>,
    streams: &StepStreams,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let Some(dir) = &shared.config.output else {
        return Ok(());
    };
    let files = S::files(&shared.config, &shared.dims);
    for (file, span) in files.iter().zip(staging(&files).1) {
        if !file.held(out) {
            continue;
        }
        let path = dir.join(file.name);
        match (&file.part, span) {
            (Part::Host { get, c_order, .. }, _) => {
                if *c_order {
                    fb_io::npy::write_npy_c(&path, &file.shape, get(out))?;
                } else {
                    fb_io::npy::write_npy(&path, &file.shape, get(out))?;
                }
            }
            (
                Part::Device {
                    get, columns: true, ..
                },
                Some(span),
            ) => {
                let end = end_stream::<S>(held, streams)?;
                let mut staged = scratch.pinned(GPU0, span);
                // The last column first, each down into the staging's
                // front then moved to its place.
                for (j, column) in get(out).iter().enumerate().rev() {
                    let len = column.len();
                    #[expect(
                        clippy::disallowed_methods,
                        reason = "a step's write reads a device array for its file after the step's last enqueue (docs/programming_model.md, \"Granularity\")"
                    )]
                    let back = end.download(staged, column)?.sync()?;
                    staged = back;
                    staged.copy_within(0..len, j * len);
                }
                fb_io::npy::write_npy(&path, &file.shape, &staged[..elements(&file.shape)])?;
            }
            (Part::Device { get, .. }, Some(span)) => {
                let Some(gpu0) = get(out).first() else {
                    return Err(Error::config(format!(
                        "step '{}' writes {} with no copy of it on gpu0",
                        S::NAME,
                        file.name
                    )));
                };
                let end = end_stream::<S>(held, streams)?;
                let read = end.download(scratch.pinned(GPU0, span), gpu0)?;
                #[expect(
                    clippy::disallowed_methods,
                    reason = "a step's write reads a device array for its file after the step's last enqueue (docs/programming_model.md, \"Granularity\")"
                )]
                let host = read.sync()?;
                fb_io::npy::write_npy(&path, &file.shape, &host)?;
            }
            (Part::Record { get, .. }, _) => write_json(&path, &get(out, shared))?,
            (Part::Text { put }, _) => write_renamed(&path, |w| put(out, shared, w))?,
            (Part::Rows { get, .. }, Some(span)) => {
                let end = end_stream::<S>(held, streams)?;
                let mut staged = scratch.pinned(GPU0, span);
                let header = fb_io::npy::npy_header(&file.shape)?;
                write_renamed(&path, |w| {
                    w.write_all(&header).map_err(|e| Error::io(e.to_string()))?;
                    for run in get(out) {
                        let piece = match run {
                            Run::Host(data) => {
                                put(w, data)?;
                                continue;
                            }
                            Run::Device(piece) => piece,
                        };
                        for at in (0..piece.len()).step_by(staged.len().max(1)) {
                            let len = staged.len().min(piece.len() - at);
                            let read = end.download(staged, &part(&piece, at, len))?;
                            #[expect(
                                clippy::disallowed_methods,
                                reason = "a step's write reads a device array for its file after the step's last enqueue (docs/programming_model.md, \"Granularity\")"
                            )]
                            let back = read.sync()?;
                            staged = back;
                            put(w, &staged[..len])?;
                        }
                    }
                    Ok(())
                })?;
            }
            (Part::Device { .. } | Part::Rows { .. } | Part::Own, _) => {}
        }
    }
    Ok(())
}

/// A text file to `path` from `put`, under a temporary name beside it,
/// `<name>.tmp`, then renamed over it, with no fsync, as
/// [`write_json`] writes.
///
/// # Errors
/// `Io`, naming the file, for a write that fails; `put`'s other errors.
fn write_renamed(path: &Path, put: impl FnOnce(&mut dyn Write) -> Status) -> Status {
    let io = |message: String| Error::io(format!("cannot write '{}': {message}", path.display()));
    let mut temporary = path.as_os_str().to_owned();
    temporary.push(".tmp");
    let temporary = Path::new(&temporary);
    let file = std::fs::File::create(temporary).map_err(|e| io(e.to_string()))?;
    let mut w = std::io::BufWriter::new(file);
    put(&mut w).map_err(|e| match e.kind {
        ErrorKind::Io => io(e.message),
        _ => e,
    })?;
    w.flush().map_err(|e| io(e.to_string()))?;
    drop(w);
    std::fs::rename(temporary, path).map_err(|e| io(e.to_string()))
}

/// The fields `R` a load of step `S` reads of its record `file`, from the
/// record the generic load parsed: a [`File::record`]'s `set`.
///
/// # Errors
/// `InvalidConfig`, naming the step's table and the file, for a record
/// without them.
pub(crate) fn read_back<S: Entry, R: DeserializeOwned>(file: &str, record: Value) -> Result<R> {
    serde_json::from_value(record)
        .map_err(|e| Error::config(format!("[{}] load = true: '{file}': {e}", S::TABLE)))
}

/// The stream step `S`'s work on gpu0 ends on: gpu0's own when the step
/// holds its lock, else the step's first stream there, with every other
/// stream of the step on gpu0 joined into it, so what is enqueued on it
/// next runs after all the step enqueued there.
///
/// # Errors
/// A join's failure; `InvalidConfig` with no stream of the step on gpu0.
fn end_stream<'a, S: Entry>(
    held: &'a mut Held<'_>,
    streams: &'a StepStreams,
) -> Result<&'a Stream> {
    let sides = (streams.gpus().iter())
        .find(|g| g.gpu() == GPU0)
        .map_or(&[][..], |g| g.streams());
    let end = if held.taken().contains(&LockId::Gpu(GPU0)) {
        held.gpu(GPU0).stream()
    } else {
        let Some(first) = sides.first() else {
            return Err(Error::config(format!(
                "step '{}' downloads from gpu0 for its file with no stream there",
                S::NAME
            )));
        };
        first.stream()
    };
    for side in sides {
        if !std::ptr::eq(side.stream(), end) {
            side.record_join()?;
            side.join_into(end)?;
        }
    }
    Ok(end)
}

#[cfg(test)]
mod tests {
    //! The record variant's round trip (tier 3): `multipoles.json`, built
    //! from one `Output`, written, read and set into another, builds the
    //! same record, and the two `Output`s hold the same moments, bitwise.

    use fb_core_gpu::budget::{Backing, Caps, Ledger};
    use fb_core_gpu::flow::{Bus, Step};

    use super::*;
    use crate::steps::densities::Scf;
    use crate::steps::multipoles::Multipoles;

    #[test]
    fn a_record_round_trips_through_its_file() {
        let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                    [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[multipoles]\nmax_order = 3\n";
        let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
        let bus = MainBus::setup(Config::parse(text, &data).unwrap(), Backing::Dry).unwrap();
        let shared = bus.shared();
        let caps = Caps::read(&[0], &[None], None, Backing::Host).unwrap();
        let ledger = Ledger::new(caps, Backing::Host, Vec::from([0]), false);
        let budget = ledger.budget("multipoles");
        let mut ran = Multipoles::<Scf>::mem_budget(shared, &budget).unwrap();
        let mut loaded = Multipoles::<Scf>::mem_budget(shared, &budget).unwrap();
        let files = Multipoles::<Scf>::files(&shared.config, &shared.dims);
        let Part::Record { get, set } = &files[0].part else {
            panic!("multipoles.json is a record");
        };
        // Distinct moments, set into the first `Output`.
        let mut value = get(&ran, shared);
        for (k, name) in ["dipole", "quadrupole", "octupole"].into_iter().enumerate() {
            for (p, part) in ["electronic", "nuclear", "total"].into_iter().enumerate() {
                let len = (k + 2) * (k + 3) / 2;
                let moments: Vec<f64> = (0..len)
                    .map(|i| 0.1 * (i + 7 * p) as f64 - 1.3 * k as f64)
                    .collect();
                value["scf"][name][part] = serde_json::json!(moments);
            }
        }
        set(&mut ran, shared, value.clone()).unwrap();
        let written = get(&ran, shared);
        assert_eq!(written["scf"]["octupole"], value["scf"]["octupole"]);
        let path = std::env::temp_dir().join(format!(
            "fb-steps-record-round-trip-{}.json",
            std::process::id()
        ));
        write_json(&path, &written).unwrap();
        let read = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        std::fs::remove_file(&path).unwrap();
        set(&mut loaded, shared, read).unwrap();
        assert_eq!(get(&loaded, shared), written);
        for order in 1..=3 {
            let bits = |m: &[f64]| m.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            for part in [
                crate::steps::multipoles::Moments::electronic,
                crate::steps::multipoles::Moments::nuclear,
                crate::steps::multipoles::Moments::total,
            ] {
                assert_eq!(
                    bits(part(loaded.moments(), order)),
                    bits(part(ran.moments(), order)),
                    "order {order}"
                );
            }
        }
    }
}

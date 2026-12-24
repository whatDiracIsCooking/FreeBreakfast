//! `nevpt2_response`'s Λ ([`Lambda`]), a buffer a seed, a state's or
//! h_PQ's, its leading orbital rows resident on gpu0 under two ranked
//! claims ([`claim`], `docs/memory.md`, "Batched only"), and its two files
//! ([`files::LAMBDA`](super::files::LAMBDA)), which the step writes and
//! loads itself: a seed's device rows go through the lease's staging a
//! row at a time (`docs/step.md`, "compute, load and write").

use std::io::{Read, Write};
use std::path::Path;

use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::{Budget, Claim, DeviceBuf, HeapResident, Kind, Layout, Lease, Rank};
use fb_core_gpu::budget::{PinnedScratch, Resident, Span};
use fb_core_gpu::device::{DeviceSlice, Part, PartMut, Stream, part, part_mut};
use fb_core_gpu::flow::{Held, Step, View};
use fb_mcscf::nevpt2::integrals::LambdaRows;

use super::{Nevpt2ResponseOutput, Nevpt2ResponseStep};
use crate::bus::{MainBus, Shared};
use crate::registry::Entry;
use crate::steps::GPU0;
use crate::steps::cubic::Cubic;
use crate::steps::densities::Scf;
use crate::steps::hessian::sum::Hessian;
use crate::steps::nevpt2::cubic::skeleton::Nevpt2CubicSkeletonStep;

/// One seed's Λ, `n_aux n_mo²` in B's `[p][q][Q]`, by its orbital rows
/// p, a row `n_mo n_aux` doubles: its leading rows on gpu0 in up to two
/// pieces, the [`Rank::LambdaCore`] claim's then the
/// [`Rank::LambdaRest`] claim's, and the rest on the host, whose buffer
/// keeps Λ's length and offsets ([`Resident::Direct`]).
pub(crate) struct Lambda {
    host: HeapResident<f64>,
    device: [Option<DeviceBuf<f64>>; 2],
    row: usize,
}

impl Lambda {
    /// A seed's Λ over `m` orbitals and `q` aux functions, declared on
    /// `budget`; its device rows are [`place`]'s.
    pub(super) fn budget(budget: &Budget<'_>, (q, m): (usize, usize)) -> Lambda {
        Lambda {
            host: budget.heap_resident(q * m * m, Resident::Direct),
            device: [None, None],
            row: q * m,
        }
    }

    /// Λ to write (the seam the walks and Lagrangians take it through).
    pub(super) fn rows(&mut self) -> LambdaRows<'_> {
        let [d0, d1] = &mut self.device;
        LambdaRows::new(
            [d0.as_mut().map(whole_mut), d1.as_mut().map(whole_mut)],
            &mut self.host,
            self.row,
        )
    }

    /// Λ to read, as `MoAdjoint::lambda` takes it: each device piece,
    /// then the host rows past them.
    pub(crate) fn read(&self) -> ([Option<Part<'_, f64>>; 2], &[f64]) {
        let [d0, d1] = &self.device;
        let at = self.on_device() * self.row;
        (
            [d0.as_ref().map(whole), d1.as_ref().map(whole)],
            &self.host[at.min(self.host.len())..],
        )
    }

    /// The rows on gpu0.
    fn on_device(&self) -> usize {
        (self.device.iter().flatten())
            .map(DeviceSlice::len)
            .sum::<usize>()
            / self.row.max(1)
    }
}

/// The whole of a device piece, to write.
fn whole_mut(d: &mut DeviceBuf<f64>) -> PartMut<'_, f64> {
    let len = d.len();
    part_mut(d, 0, len)
}

/// The whole of a device piece, to read.
fn whole(d: &DeviceBuf<f64>) -> Part<'_, f64> {
    part(d, 0, d.len())
}

/// The two claims on gpu0 of Λ's rows at `seeds` seeds of `(q, m)` with
/// `core` core orbitals, frozen ones among them, a unit an orbital row at
/// every seed: [`Rank::LambdaCore`], rows `[0, core)`, the walks' drains'
/// rows, and [`Rank::LambdaRest`], the rest, which the orbital source
/// reads. None beside `[hessian]`, `[cubic]` or the cubic's skeleton's
/// table, whose readers take Λ on the host, as B's claims hold none under `[eri] write` or `load`
/// (`docs/memory.md`, "One declaration of resident rows"). Beside them
/// the pinned row its files go through ([`declare_staging`]).
pub(super) fn claim(
    shared: &Shared,
    budget: &Budget<'_>,
    (seeds, core, (q, m)): (usize, usize, (usize, usize)),
) -> [Claim; 2] {
    let config = &shared.config;
    let host = config.written::<Hessian<Scf>>()
        || config.written::<Cubic<Scf>>()
        || config.written::<Nevpt2CubicSkeletonStep>()
        || seeds == 0;
    let rows = if host { 0 } else { rows_cap(m) };
    declare_staging(shared, budget);
    let unit = (seeds * q * m * 8, q * m);
    let (core, rest) = (
        core.min(rows),
        rows.saturating_sub(core).min(m - core.min(m)),
    );
    #[allow(clippy::disallowed_macros, reason = "a unit a row, in mem_budget")]
    [
        budget.claim(GPU0, Rank::LambdaCore, 0, vec![unit; core]),
        budget.claim(GPU0, Rank::LambdaRest, core * q * m, vec![unit; rest]),
    ]
}

/// The rows of Λ the claims ask for, `m`; a test build's `LAMBDA_ROWS`
/// where set.
fn rows_cap(m: usize) -> usize {
    #[cfg(feature = "test-support")]
    {
        let cap = LAMBDA_ROWS.load(std::sync::atomic::Ordering::Relaxed);
        if cap != usize::MAX {
            return cap.min(m);
        }
    }
    m
}

/// The rows of Λ `nevpt2_response`'s two claims ask for, for the crate's
/// own tests alone (feature `test-support`): `usize::MAX`, the default,
/// every row; 0 none, Λ all on the host; the core rows alone, the
/// [`Rank::LambdaCore`] claim's. Without the feature it does not exist and
/// the claims ask for every row.
#[cfg(feature = "test-support")]
pub static LAMBDA_ROWS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);

/// The claims' granted memory carved into `out`'s seeds, the states' in
/// order then h_PQ's, each claim's buffer a run a seed of its granted
/// rows; once, the first compute or load.
pub(super) fn place(out: &mut Nevpt2ResponseOutput) {
    let Some(mut claims) = out.claims.take() else {
        return;
    };
    let coupling = out.coupling.as_mut().map(|k| &mut k.h_pq.lambda);
    let mut seeds: Vec<&mut Lambda> = out.lambda.iter_mut().chain(coupling).collect();
    for (j, claim) in claims.iter_mut().enumerate() {
        let rows = claim.units();
        let Some(mut buf) = claim.take() else {
            continue;
        };
        for seed in &mut seeds {
            let (mine, rest) = buf.split_at::<f64, u8>(rows * seed.row * 8);
            seed.device[j] = Some(mine);
            buf = rest;
        }
    }
}

/// Declare the pinned row Λ's files go through on gpu0, where the step
/// writes or loads them.
fn declare_staging(shared: &Shared, budget: &Budget<'_>) {
    let (config, name) = (&shared.config, Nevpt2ResponseStep::NAME);
    if !listed(shared).is_empty() && (config.loads(name) || config.writes(name)) {
        budget.scratch(GPU0, Kind::Pinned, row_layout(shared).1);
    }
}

/// Each listed Λ file (`write_lambda`'s list): which of Λ's two it is,
/// the states' (0) or h_PQ's (1), its name and its shape.
fn listed(shared: &Shared) -> Vec<(usize, &'static str, Vec<usize>)> {
    let files = super::files::files(&shared.config, &shared.dims);
    (super::files::LAMBDA.iter().enumerate())
        .filter_map(|(j, name)| {
            let file = files.iter().find(|f| f.name == *name)?;
            Some((j, file.name, file.shape.clone()))
        })
        .collect()
}

/// Λ's listed files into `output`, each its seeds in order, a seed's
/// device rows downloaded a row at a time through the lease's staging,
/// then its host rows; under a temporary name then renamed, no fsync
/// (`docs/step_files.md`, "Writing").
///
/// # Errors
/// `Io`, naming a file that cannot be written; a download's failure.
pub(super) fn write(
    out: &Nevpt2ResponseOutput,
    view: &View<'_, MainBus, Nevpt2ResponseStep>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let Some(dir) = shared.config.output.clone() else {
        return Ok(());
    };
    let coupling = out.coupling.as_ref().map(|k| &k.h_pq.lambda);
    let seeds: [Vec<&Lambda>; 2] = [out.lambda.iter().collect(), coupling.into_iter().collect()];
    let mut staged = staging(shared, scratch);
    for (j, name, shape) in listed(shared) {
        let path = dir.join(name);
        let io = |e: std::io::Error| Error::io(format!("cannot write '{}': {e}", path.display()));
        let mut temporary = path.as_os_str().to_owned();
        temporary.push(".tmp");
        let temporary = Path::new(&temporary);
        let file = std::fs::File::create(temporary).map_err(io)?;
        let mut w = std::io::BufWriter::new(file);
        w.write_all(&fb_io::npy::npy_header(&shape)?).map_err(io)?;
        let put = |w: &mut dyn Write, data: &[f64]| -> Status {
            data.iter()
                .try_for_each(|v| w.write_all(&v.to_le_bytes()))
                .map_err(io)
        };
        for seed in &seeds[j] {
            for piece in seed.device.iter().flatten() {
                for at in (0..piece.len()).step_by(seed.row.max(1)) {
                    let read = stream(held).download(staged, &part(piece, at, seed.row))?;
                    #[allow(
                        clippy::disallowed_methods,
                        reason = "a step's write reads a device array for its file after the step's last enqueue (docs/programming_model.md, \"Granularity\")"
                    )]
                    let back = read.sync()?;
                    staged = back;
                    put(&mut w, &staged[..seed.row])?;
                }
            }
            put(&mut w, seed.read().1)?;
        }
        w.flush().map_err(io)?;
        drop(w);
        std::fs::rename(temporary, &path).map_err(io)?;
    }
    Ok(())
}

/// Λ's listed files from `input` into `out`'s seeds, once placed
/// ([`place`]), [`write`]'s pair: a
/// seed's device rows read a row at a time into the lease's staging and
/// uploaded, its host rows read in place. Setup checked each file's
/// shape.
///
/// # Errors
/// `Io` for a file gone or cut short since setup; `InvalidConfig` for a
/// header [`write`] does not write; an upload's failure.
pub(super) fn load(
    out: &mut Nevpt2ResponseOutput,
    view: &View<'_, MainBus, Nevpt2ResponseStep>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    place(out);
    let shared = view.shared();
    let Some(input) = shared.config.input.clone() else {
        return Ok(());
    };
    let coupling = out.coupling.as_mut().map(|k| &mut k.h_pq.lambda);
    let mut seeds: [Vec<&mut Lambda>; 2] = [
        out.lambda.iter_mut().collect(),
        coupling.into_iter().collect(),
    ];
    let mut staged = staging(shared, scratch);
    for (j, name, shape) in listed(shared) {
        let path = input.join(name);
        let io = |e: std::io::Error| Error::io(format!("cannot read '{}': {e}", path.display()));
        let mut r = std::io::BufReader::new(std::fs::File::open(&path).map_err(io)?);
        let header = fb_io::npy::npy_header(&shape)?;
        #[allow(clippy::disallowed_macros, reason = "the npy header, short")]
        let mut got = vec![0; header.len()];
        r.read_exact(&mut got).map_err(io)?;
        if got != header {
            return Err(Error::config(format!(
                "[{}] load = true: '{}' is not of the header its write writes",
                Nevpt2ResponseStep::TABLE,
                path.display()
            )));
        }
        // Through a small stack buffer: the body allocates nothing.
        let take = |r: &mut dyn Read, into: &mut [f64]| -> Status {
            let mut bytes = [0; 4096];
            for run in into.chunks_mut(bytes.len() / 8) {
                let bytes = &mut bytes[..8 * run.len()];
                r.read_exact(bytes).map_err(io)?;
                for (x, b) in run.iter_mut().zip(bytes.as_chunks::<8>().0) {
                    *x = f64::from_le_bytes(*b);
                }
            }
            Ok(())
        };
        for seed in seeds[j].iter_mut() {
            let (row, at) = (seed.row, seed.on_device() * seed.row);
            for piece in seed.device.iter_mut().flatten() {
                for from in (0..piece.len()).step_by(row.max(1)) {
                    take(&mut r, &mut staged[..row])?;
                    let up = stream(held).upload(&mut part_mut(piece, from, row), staged)?;
                    #[allow(
                        clippy::disallowed_methods,
                        reason = "a step's load waits for each row's upload before the staging is reused (docs/programming_model.md, \"Granularity\")"
                    )]
                    let back = up.sync()?;
                    staged = back;
                }
            }
            let host = &mut seed.host[..];
            let at = at.min(host.len());
            take(&mut r, &mut host[at..])?;
        }
    }
    Ok(())
}

/// The pinned row Λ's files go through on gpu0, past the step's other
/// files' staging (`crate::files::declare_staging`'s), as a layout, the
/// row's span and its own bytes.
fn row_layout(shared: &Shared) -> (Span<f64>, usize) {
    let mut l = Layout::new();
    let files = crate::files::staging_bytes::<Nevpt2ResponseStep>(shared);
    let _ = l.span::<u8>(files);
    let row = l.span(shared.dims.eri.n_aux * shared.dims.n_ao);
    (row, l.bytes() - files)
}

/// The lease's pinned row on gpu0 ([`row_layout`]), carved once a write
/// or load.
fn staging<'a>(shared: &Shared, scratch: &'a Lease<'_>) -> PinnedScratch<'a, f64> {
    scratch.pinned(GPU0, row_layout(shared).0)
}

/// gpu0's stream, the step's work there ends on (it holds gpu0's lock).
fn stream<'a>(held: &'a mut Held<'_>) -> &'a Stream {
    held.gpu(GPU0).stream()
}

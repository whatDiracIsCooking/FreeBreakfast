//! A slab of rows by pair columns, held across the GPUs: what the manager
//! does for any such slab, whatever its rows are. The slab on the host
//! heap and its fp32 copy, each GPU's share of the rows, its resident rows
//! in both precisions and their budget, and the fill that makes them whole
//! after a build ("The host copy", on
//! [`EriManager`](super::EriManager)). The density-fitted B is one, its
//! rows the aux functions; what is DF's (the metric's factor, the fit, the
//! J/K contraction) is the manager's. The pinned rings, the broadcast and
//! the reduction are each GPU's state ([`GpuState`]) and
//! `fragments.rs`'s.

use std::ops::Range;
#[cfg(feature = "test-support")]
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{PoisonError, RwLock, RwLockReadGuard};

use contracts::debug_requires;
use fb_core::error_handling::{Result, Status};
use fb_core::le;
#[cfg(feature = "test-support")]
use fb_core::primitives::chunk_ranges;
use fb_core_gpu::budget::{
    Budget, Claim, DeviceBuf, HeapResident, Layout, PinnedBuf, PinnedTenant, Plain, Rank, Resident,
};
#[cfg(feature = "test-support")]
use fb_core_gpu::device::part;
use fb_core_gpu::device::{DeviceSlice, Pending, Stream, part_mut};
use fb_core_gpu::flow::fan_out;

use super::GPU0;
use super::layout::share;
use super::manager::GpuState;

/// The host and device bytes of one element of a row: 8, or 12 with the
/// fp32 copy beside it.
pub(super) fn row_bytes(fp32: bool) -> usize {
    if fp32 { 12 } else { 8 }
}

/// A slab of `n_row` rows of `n_col` pair columns across the GPUs: its
/// host copy, its fp32 copy's, each GPU's resident rows, and what the
/// host and the GPUs hold of it now ("The host copy", "The whole slab"
/// and "The fp32 copy", on [`EriManager`](super::EriManager), which holds
/// B as one).
pub(super) struct Slab {
    /// Its rows.
    pub(super) n_row: usize,
    /// Its pair columns: a row's length.
    pub(super) n_col: usize,
    /// Each GPU's resident rows, the first of its share.
    pub(super) resident: Vec<usize>,
    /// The slab on the host. Written by the build; read by a pass under
    /// the manager's lock; its resident rows never held on one GPU, and
    /// their pages released under the write half by the fill on several.
    pub(super) host: RwLock<HeapResident<f64>>,
    /// Its fp32 copy's, with `[eri] fp32_copy`: written by the build
    /// beside it, read and released as it is.
    pub(super) host32: Option<RwLock<HeapResident<f32>>>,
    /// Each claiming GPU's claim on its remainder, the rows a limit holds
    /// and up to its whole share past them, and its GPU: taken by the
    /// first build or load ([`Self::take_claims`]).
    claims: Box<[(usize, Claim)]>,
    /// Whether the host holds all of it: from a build with no resident
    /// row until the next build.
    pub(super) on_host: AtomicBool,
    /// Each GPU's pair columns, those it builds and places: set by the
    /// build; empty on every GPU with the slab whole and after a load.
    columns: Vec<Range<usize>>,
    /// Whether every GPU's resident rows are whole on it: from the build
    /// on one GPU without the whole slab, otherwise from the fill
    /// ([`Self::fill`]).
    placed: AtomicBool,
    /// The bytes the last fill uploaded to each GPU, and its columns,
    /// which no fill uploads (feature `test-support`).
    #[cfg(feature = "test-support")]
    filled: Mutex<Vec<(usize, Range<usize>)>>,
    /// Whether the host holds all of it whenever it touches the disk
    /// (`[eri] write` or `load`): charged whole on every GPU count, the
    /// build placing nothing on the device, none of its pages given back.
    pub(super) whole: bool,
}

/// `out.len()` elements of `src` into `out` through `pinned`, a run at a
/// time on `stream`, each waited on.
///
/// # Errors
/// A copy's failure.
#[cfg(feature = "test-support")]
fn fetch<T: Plain>(
    stream: &Stream,
    pinned: &mut PinnedBuf<u8>,
    src: &impl DeviceSlice<T>,
    out: &mut [T],
) -> Status {
    let step = (pinned.len() / size_of::<T>()).max(1);
    for cut in chunk_ranges(0..out.len(), step) {
        let (at, n) = (cut.start, cut.len());
        let h = pinned.tenant(&Layout::new().span::<T>(n));
        let h = ring_wait!(stream.download(h, &part(src, at, n))?)?;
        out[at..at + n].copy_from_slice(&h);
    }
    Ok(())
}

/// Rows `rows` of the slab `host` (`n_col` a row), all but their columns
/// `own`, uploaded on `up` into their places in `dst`, a GPU's resident
/// rows from `rows.start` on, at the same columns: each row's run before
/// `own` and its run after, a tenant of `pinned` each, the tenants laid
/// out from its first byte and uploaded as they are written; when the
/// next does not fit, every upload in flight is waited on and the
/// layout starts again, and the last are waited on before it returns.
/// A run longer than `pinned` holds goes in parts. Returns the bytes
/// uploaded.
///
/// # Errors
/// A copy's failure.
///
/// # Panics
/// If `pinned` does not hold one element (a tenant's contract).
#[debug_requires(
    le!(own.end, n_col) && le!(n_col * rows.end, host.len()),
    "the columns are within a row and the rows within the slab"
)]
#[debug_requires(
    le!(n_col * rows.len(), dst.len()),
    "the resident rows hold the rows"
)]
fn fill_rows<T: Plain>(
    up: &Stream,
    pinned: &mut PinnedBuf<u8>,
    host: &[T],
    dst: &mut DeviceBuf<T>,
    rows: &Range<usize>,
    own: &Range<usize>,
    n_col: usize,
) -> Result<usize> {
    let room = pinned.len();
    let mut layout = Layout::new();
    let mut flight: Vec<Pending<'_, PinnedTenant<T>>> = Vec::new();
    let wait = |flight: &mut Vec<Pending<'_, PinnedTenant<T>>>| -> Status {
        if let Some(first) = flight.pop() {
            drop(ring_wait!(first.join_all(std::mem::take(flight))?)?);
        }
        Ok(())
    };
    let mut bytes = 0;
    let runs = (0..rows.len()).flat_map(|r| [(r, 0..own.start), (r, own.end..n_col)]);
    for (r, cols) in runs {
        let mut at = cols.start;
        while at < cols.end {
            let free = room.saturating_sub(layout.bytes().next_multiple_of(64)) / size_of::<T>();
            if free == 0 && !flight.is_empty() {
                wait(&mut flight)?;
                layout = Layout::new();
                continue;
            }
            let n = free.min(cols.end - at).max(1);
            let mut h = pinned.tenant(&layout.span::<T>(n));
            let from = n_col * (rows.start + r) + at;
            h.copy_from_slice(&host[from..from + n]);
            flight.push(up.upload(&mut part_mut(dst, n_col * r + at, n), h)?);
            bytes += n * size_of::<T>();
            at += n;
        }
    }
    wait(&mut flight)?;
    Ok(bytes)
}

impl Slab {
    /// GPU `gpu`'s resident rows of a slab of `n_col` columns, `rows` of
    /// them in both precisions with `fp32`, one allocation through
    /// `budget` cut where the f64 rows end ([`DeviceBuf::split_at`]); with
    /// no limit set, the slab claims the GPU's remainder for them
    /// ([`Self::new`]).
    pub(super) fn resident_on(
        budget: &Budget<'_>,
        gpu: usize,
        n_col: usize,
        rows: usize,
        fp32: bool,
    ) -> (DeviceBuf<f64>, DeviceBuf<f32>) {
        let row = row_bytes(fp32) * n_col;
        budget
            .device::<u8>(gpu, rows * row)
            .split_at(8 * rows * n_col)
    }

    /// The slab of `n_row` rows of `n_col` columns at `resident` rows a
    /// GPU, its host copy (and its fp32 copy's, with `fp32`) on the host
    /// heap through `budget` ([`Budget::heap_resident`]), at the
    /// unscreened bound, and each GPU's claim on its remainder
    /// ([`Budget::claim`]): its `resident` rows a limit (`limited`) holds,
    /// and with none up to its whole share. On one GPU the build places
    /// the resident rows, the slab's first, on the device, so the host
    /// never holds them ([`Resident::Direct`]). On several the build lands
    /// every row on the host, and the first reader releases the resident
    /// rows' pages ([`Resident::ViaHost`]). With `whole` every row is on
    /// the host, none resident there and none released, on any GPU count.
    pub(super) fn new(
        (n_row, n_col): (usize, usize),
        resident: Vec<usize>,
        (fp32, whole, limited): (bool, bool, bool),
        budget: &Budget<'_>,
    ) -> Self {
        let n_gpus = resident.len();
        let row = row_bytes(fp32) * n_col;
        let claims = (resident.iter().enumerate())
            .filter_map(|(gpu, &rows)| {
                let run = share(n_row, gpu, n_gpus);
                let more = if limited { 0 } else { run.len() - rows };
                // A row's elements, which a whole slab's rows make none of.
                let elements = if whole { 0 } else { n_col };
                let units = [(0, elements)].repeat(rows);
                let units = [units, [(row, elements)].repeat(more)].concat();
                // A whole slab claims every GPU, so the table counts it
                // whole.
                (n_col > 0 && (whole || !units.is_empty())).then(|| {
                    (
                        gpu,
                        budget.claim(gpu, Rank::EriRows, n_col * run.start, units),
                    )
                })
            })
            .collect();
        let mode = if n_gpus > 1 && !whole {
            Resident::ViaHost
        } else {
            Resident::Direct
        };
        let len = n_col * n_row;
        let host32 = fp32.then(|| RwLock::new(budget.heap_resident(len, mode)));
        Self {
            n_row,
            n_col,
            resident,
            // The fp32 copy's declared first: the table's line for it
            // comes first, as it always has.
            host32,
            host: RwLock::new(budget.heap_resident(len, mode)),
            claims,
            on_host: AtomicBool::new(true),
            columns: Vec::new(),
            placed: AtomicBool::new(true),
            #[cfg(feature = "test-support")]
            filled: Mutex::new(Vec::new()),
            whole,
        }
    }

    /// GPU `g` of `n_gpus`'s share of the rows.
    pub(super) fn share(&self, g: usize, n_gpus: usize) -> Range<usize> {
        share(self.n_row, g, n_gpus)
    }

    /// Whether a GPU of `n_gpus` streams a row of its share, one past its
    /// resident rows: with none the host copy is read by no pass.
    pub(super) fn streams(&self, n_gpus: usize) -> bool {
        (0..n_gpus).any(|g| self.resident[g] < self.share(g, n_gpus).len())
    }

    /// What a build or a load takes from the budget into each GPU's
    /// `state`, the first time: the granted remainders as the resident
    /// rows, each GPU's claim's units its rows.
    ///
    /// # Panics
    /// If the host copy's resident ranges are not the resident rows (none
    /// with the slab whole): the ledger and the manager disagree on what
    /// is resident.
    pub(super) fn take_claims(&mut self, state: &mut [GpuState]) {
        let n_col = self.n_col;
        for (gpu, claim) in &mut self.claims {
            if let Some(granted) = claim.take() {
                let rows = claim.units();
                self.resident[*gpu] = rows;
                (state[*gpu].resident, state[*gpu].resident32) = granted.split_at(8 * rows * n_col);
            }
        }
        let host = self.host.get_mut().unwrap_or_else(PoisonError::into_inner);
        let held: usize = host.ranges().iter().map(ExactSizeIterator::len).sum();
        let rows: usize = if self.whole {
            0
        } else {
            self.resident.iter().sum()
        };
        assert!(
            host.is_empty() || held == n_col * rows,
            "the budget makes {held} elements of B's host copy resident, its resident rows {:?} \
             of {} hold {}",
            self.resident,
            self.n_row,
            n_col * rows
        );
    }

    /// The slab written anew, by a build or a load, on `n_gpus` GPUs,
    /// `columns` each GPU's own, the ones it placed of its resident rows
    /// (none with the slab whole, which places nothing, nor after a load):
    /// whether the host holds all of it, whether the resident rows are
    /// whole on every GPU, and what the next fill uploads.
    pub(super) fn written(&mut self, n_gpus: usize, columns: Vec<Range<usize>>) {
        let none = self.resident.iter().all(|&rows| rows == 0);
        self.columns = if self.whole {
            (0..n_gpus).map(|_| 0..0).collect()
        } else {
            columns
        };
        *self.on_host.get_mut() = none || self.whole;
        *self.placed.get_mut() = (n_gpus == 1 && !self.whole) || none;
        #[cfg(feature = "test-support")]
        self.filled
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }

    /// Every row of the host copy and of its fp32 copy's cut at the GPUs'
    /// column boundaries, `widths` each GPU's columns in order: each GPU's
    /// slices are its own columns of every row, so each writes them alone.
    #[expect(
        clippy::type_complexity,
        reason = "each GPU's rows in both precisions, spelled out"
    )]
    pub(super) fn cut(
        &mut self,
        widths: &[usize],
    ) -> (Vec<Vec<&mut [f64]>>, Vec<Option<Vec<&mut [f32]>>>) {
        let n_col = self.n_col.max(1);
        let fp32 = self.host32.is_some();
        let mut rows: Vec<Vec<&mut [f64]>> = widths.iter().map(|_| Vec::new()).collect();
        let mut rows32: Vec<Option<Vec<&mut [f32]>>> =
            widths.iter().map(|_| fp32.then(Vec::new)).collect();
        let host = self.host.get_mut().unwrap_or_else(PoisonError::into_inner);
        for row in host.chunks_mut(n_col) {
            let mut rest = row;
            for (g, &w) in widths.iter().enumerate() {
                let (mine, after) = rest.split_at_mut(w);
                rows[g].push(mine);
                rest = after;
            }
        }
        // The fp32 copy's rows, cut at the same columns.
        if let Some(host32) = self.host32.as_mut() {
            let host32 = host32.get_mut().unwrap_or_else(PoisonError::into_inner);
            for row in host32.chunks_mut(n_col) {
                let mut rest = row;
                for (g, &w) in widths.iter().enumerate() {
                    let (mine, after) = rest.split_at_mut(w);
                    rows32[g].as_mut().expect("the fp32 copy's rows").push(mine);
                    rest = after;
                }
            }
        }
        (rows, rows32)
    }

    /// The host copy, behind the read half of its lock; `None` whenever
    /// it is not all of the slab.
    pub(super) fn on_host(&self) -> Option<RwLockReadGuard<'_, HeapResident<f64>>> {
        let h = self.host.read().unwrap_or_else(PoisonError::into_inner);
        self.on_host.load(Ordering::Acquire).then_some(h)
    }

    /// The fp32 copy's host copy, as [`Self::on_host`]; `None` without
    /// the copy too.
    pub(super) fn on_host32(&self) -> Option<RwLockReadGuard<'_, HeapResident<f32>>> {
        let h = (self.host32.as_ref()?)
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        self.on_host.load(Ordering::Acquire).then_some(h)
    }

    /// The slab and its fp32 copy whole, with each GPU's resident rows,
    /// in `state`, the manager's, downloaded into their place when the host does not
    /// hold them, through its pinned staging on its first ring stream,
    /// only its own columns of each before the fill: tests alone (feature
    /// `test-support`).
    ///
    /// # Errors
    /// A copy's failure.
    ///
    /// # Panics
    /// If `state` is held elsewhere, when the host does not hold it all.
    #[cfg(feature = "test-support")]
    pub(super) fn whole_copy(
        &self,
        state: &Mutex<Vec<GpuState>>,
    ) -> Result<(Vec<f64>, Option<Vec<f32>>)> {
        let mut b = (self.host.read())
            .unwrap_or_else(PoisonError::into_inner)
            .to_vec();
        let mut b32 = (self.host32.as_ref())
            .map(|h| h.read().unwrap_or_else(PoisonError::into_inner).to_vec());
        if self.on_host.load(Ordering::Acquire) {
            return Ok((b, b32));
        }
        let mut state = state
            .try_lock()
            .expect("the manager's state is reached by one caller");
        let (n_gpus, n_col) = (state.len(), self.n_col);
        let whole = self.placed.load(Ordering::Acquire);
        for (g, st) in state.iter_mut().enumerate() {
            let first = self.share(g, n_gpus).start;
            // The resident rows whole, one run, or each row's own columns
            // before the fill.
            let (runs, cols) = if whole {
                (1, 0..n_col * self.resident[g])
            } else {
                (self.resident[g], self.columns[g].clone())
            };
            let stream = st.ring[0].stream();
            for r in 0..runs {
                let (at, to) = (n_col * r + cols.start, n_col * (first + r) + cols.start);
                let len = cols.len();
                let src = part(&st.resident, at, len);
                fetch(stream, &mut st.pinned, &src, &mut b[to..to + len])?;
                if let Some(b32) = b32.as_mut() {
                    let src = part(&st.resident32, at, len);
                    fetch(stream, &mut st.pinned, &src, &mut b32[to..to + len])?;
                }
            }
        }
        Ok((b, b32))
    }

    /// Every GPU's resident rows made whole on it, once after a build on
    /// several GPUs: each GPU placed its own columns of them in the build,
    /// and the columns the other GPUs built, a run before its own and one
    /// after in each row, are uploaded from the host copy on its first
    /// ring stream, through its pinned staging, a tenant a run, and
    /// waited on whenever the staging is full and at the end. Then, where
    /// the budget gives the resident rows' host bytes back, their pages of
    /// both slabs go. After a load, or a build with the slab whole, no GPU
    /// has a column of them, so every column is uploaded, on one GPU too.
    /// Nothing on one GPU after any other build, which placed them whole,
    /// nor once filled: every reader of the resident rows calls it first,
    /// under the manager's lock, with `state` its state.
    ///
    /// # Errors
    /// A copy's failure.
    ///
    /// # Panics
    /// If a guard of the host copy is held across it.
    pub(super) fn fill(&self, state: &mut [GpuState]) -> Status {
        if self.placed.load(Ordering::Acquire) {
            return Ok(());
        }
        let (n_col, n_gpus) = (self.n_col, state.len());
        let rows: Vec<Range<usize>> = (0..n_gpus)
            .map(|g| {
                let s = self.share(g, n_gpus);
                s.start..s.start + self.resident[g]
            })
            .collect();
        {
            let host = self.host.read().unwrap_or_else(PoisonError::into_inner);
            let host32 =
                (self.host32.as_ref()).map(|h| h.read().unwrap_or_else(PoisonError::into_inner));
            let (b, b32): (&[f64], Option<&[f32]>) = (&host, host32.as_deref().map(|h| &h[..]));
            let work: Vec<_> = state
                .iter_mut()
                .zip(rows.iter().zip(&self.columns))
                .collect();
            let bytes = fan_out(work, |(st, (rows, own))| {
                let up = st.ring[GPU0].stream();
                let mut bytes =
                    fill_rows(up, &mut st.pinned, b, &mut st.resident, rows, own, n_col)?;
                if let Some(b32) = b32 {
                    bytes += fill_rows(
                        up,
                        &mut st.pinned,
                        b32,
                        &mut st.resident32,
                        rows,
                        own,
                        n_col,
                    )?;
                }
                Ok(bytes)
            })?;
            log::info!(
                "step 'eri': each GPU's resident rows filled with the other GPUs' columns, {bytes:?}                  bytes uploaded"
            );
            #[cfg(feature = "test-support")]
            {
                *self.filled.lock().unwrap_or_else(PoisonError::into_inner) = bytes
                    .into_iter()
                    .zip(self.columns.iter().cloned())
                    .collect();
            }
        }
        self.placed.store(true, Ordering::Release);
        if !self.whole {
            // Every resident row is on its GPU: nothing reads those rows
            // of the host copy until the next build.
            let mut host = self
                .host
                .try_write()
                .expect("no guard of B's host copy is held across the fill");
            let mut host32 = (self.host32.as_ref()).map(|h| {
                h.try_write()
                    .expect("no guard of B's fp32 copy is held across the fill")
            });
            let mut given = host.release_resident();
            if let Some(host32) = host32.as_mut() {
                given += host32.release_resident();
            }
            let rows: usize = self.resident.iter().sum();
            log::info!(
                "step 'eri': {rows} of {} rows of B are resident; {given} bytes of its host copy \
                 given back",
                self.n_row
            );
        }
        Ok(())
    }

    /// The bytes the fill uploaded to each GPU since the last build, and
    /// the GPU's own columns, which it never uploads (feature
    /// `test-support`).
    #[cfg(feature = "test-support")]
    pub(super) fn filled(&self) -> Vec<(usize, Range<usize>)> {
        self.filled
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

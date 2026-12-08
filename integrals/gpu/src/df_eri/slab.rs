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

use std::borrow::BorrowMut;
use std::ops::Range;
#[cfg(feature = "test-support")]
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{PoisonError, RwLock, RwLockReadGuard};

use contracts::debug_requires;
use fb_core::error_handling::{Result, Status};
use fb_core::le;
use fb_core_gpu::budget::{
    Budget, DeviceBuf, HeapSlab, Layout, Lease, PinnedBuf, PinnedTenant, Plain,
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
    /// the manager's lock; its resident rows' pages given back by the
    /// build on one GPU and under the write half by the fill on several.
    pub(super) host: RwLock<HeapSlab<f64>>,
    /// Its fp32 copy's, with `[eri] fp32_copy`: written by the build
    /// beside it, read and given back as it is.
    pub(super) host32: Option<RwLock<HeapSlab<f32>>>,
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
    /// The budget's decision, read from the lease by the first build:
    /// whether the build (one GPU) or the fill (several) gives the
    /// resident rows' pages of the host copy back.
    gives_back: bool,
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
    for at in (0..out.len()).step_by(step) {
        let n = step.min(out.len() - at);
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
    /// no limit set (`limited` false), the GPU's remainder also claimed
    /// for them, up to its whole share of `n_row` rows over `n_gpus`
    /// ([`Budget::remainder`]), which the first build takes
    /// ([`Self::take_lease`]).
    pub(super) fn resident_on(
        budget: &Budget<'_>,
        gpu: usize,
        (n_row, n_col, n_gpus): (usize, usize, usize),
        rows: usize,
        (fp32, limited): (bool, bool),
    ) -> (DeviceBuf<f64>, DeviceBuf<f32>) {
        let row = row_bytes(fp32) * n_col;
        let on = budget
            .device::<u8>(gpu, rows * row)
            .split_at(8 * rows * n_col);
        let most = share(n_row, gpu, n_gpus).len();
        if !limited && most > 0 && n_col > 0 {
            budget.remainder(gpu, row, most);
        }
        on
    }

    /// The slab of `n_row` rows of `n_col` columns at `resident` rows a
    /// GPU, its host copy (and its fp32 copy's, with `fp32`) on the host
    /// heap through `budget`, at the unscreened bound. On one GPU the
    /// build places the resident rows, the slab's first, on the device, so
    /// the host never holds them: a limit (`limited`) says how many here,
    /// the final node by the GPU's grant, and each slab is charged and
    /// touched past them alone. On several the build lands every row on
    /// the host, and the first reader gives the resident rows' pages back:
    /// a limit's rows here, or all of them, of which the final node keeps
    /// the rows no GPU's remainder was granted. With `whole` it is charged
    /// whole and nothing of it is given back, on any GPU count.
    pub(super) fn new(
        (n_row, n_col): (usize, usize),
        resident: Vec<usize>,
        (fp32, whole, limited): (bool, bool, bool),
        budget: &Budget<'_>,
    ) -> Slab {
        let n_gpus = resident.len();
        let len = n_col * n_row;
        let (host, host32) = if whole {
            let host32 = fp32.then(|| RwLock::new(budget.heap(len)));
            (budget.heap(len), host32)
        } else if n_gpus == 1 {
            let rows = (n_col, resident[GPU0]);
            let host32 = fp32.then(|| RwLock::new(budget.heap_past(len, rows)));
            (budget.heap_past(len, rows), host32)
        } else {
            let host = budget.heap(len);
            let host32 = fp32.then(|| RwLock::new(budget.heap(len)));
            let given = if limited {
                resident.iter().sum::<usize>()
            } else {
                n_row
            };
            if n_col * given > 0 {
                budget.give_back(row_bytes(fp32) * n_col * given);
            }
            (host, host32)
        };
        Slab {
            n_row,
            n_col,
            resident,
            host: RwLock::new(host),
            host32,
            on_host: AtomicBool::new(true),
            columns: Vec::new(),
            placed: AtomicBool::new(true),
            #[cfg(feature = "test-support")]
            filled: Mutex::new(Vec::new()),
            whole,
            gives_back: false,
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

    /// What a build or a load on `n_gpus` GPUs takes from `scratch`, its
    /// lease, into each GPU's `state`: the granted remainders as the resident rows, the
    /// first time; on one GPU the slabs the final node made; and the
    /// budget's decision on giving the resident rows' host bytes back.
    ///
    /// # Panics
    /// If the host bytes the budget gives back are not the resident rows'
    /// bytes on several GPUs, or not zero on one.
    pub(super) fn take_lease(
        &mut self,
        state: &mut [GpuState],
        n_gpus: usize,
        scratch: &Lease<'_>,
    ) {
        let n_col = self.n_col;
        // The rows the final node granted from each GPU's remainder, in
        // both precisions with the fp32 copy: this slab's from its first
        // build on.
        let row = row_bytes(self.host32.is_some()) * n_col;
        for (gpu, st) in state.iter_mut().enumerate() {
            if let Some(granted) = scratch.remainder::<u8>(gpu) {
                let rows = granted.len() / row;
                self.resident[gpu] = rows;
                (st.resident, st.resident32) = granted.split_at(8 * rows * n_col);
            }
        }
        // On one GPU the slabs the final node made, the resident rows'
        // pages never touched: this slab's from its first build on.
        if let Some(h) = scratch.heap::<f64>() {
            *self.host.get_mut().unwrap_or_else(PoisonError::into_inner) = h;
        }
        if let (Some(h32), Some(made)) = (self.host32.as_mut(), scratch.heap::<f32>()) {
            *h32.get_mut().unwrap_or_else(PoisonError::into_inner) = made;
        }
        let given = scratch.given_back();
        let rows_bytes = if n_gpus == 1 || self.whole {
            0
        } else {
            row * self.resident.iter().sum::<usize>()
        };
        assert!(
            given == rows_bytes as u64,
            "the budget gives back {given} bytes of B's host copy, its resident rows {:?} of {} \
             on {n_gpus} GPUs hold {rows_bytes}",
            self.resident,
            self.n_row
        );
        self.gives_back = given > 0;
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
    #[allow(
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
    pub(super) fn on_host(&self) -> Option<RwLockReadGuard<'_, HeapSlab<f64>>> {
        let h = self.host.read().unwrap_or_else(PoisonError::into_inner);
        self.on_host.load(Ordering::Acquire).then_some(h)
    }

    /// The fp32 copy's host copy, as [`Self::on_host`]; `None` without
    /// the copy too.
    pub(super) fn on_host32(&self) -> Option<RwLockReadGuard<'_, HeapSlab<f32>>> {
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
    pub(super) fn fill<S: BorrowMut<GpuState> + Send>(&self, state: &mut [S]) -> Status {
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
                let st: &mut GpuState = st.borrow_mut();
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
        if self.gives_back {
            // Every resident row is on its GPU: nothing reads those rows
            // of the host copy until the next build. Each GPU's are one run
            // of the slab, and with every row resident the runs are the
            // whole slab.
            let mut host = self
                .host
                .try_write()
                .expect("no guard of B's host copy is held across the fill");
            let mut host32 = (self.host32.as_ref()).map(|h| {
                h.try_write()
                    .expect("no guard of B's fp32 copy is held across the fill")
            });
            let runs: Vec<Range<usize>> = if self.streams(n_gpus) {
                rows.iter()
                    .map(|r| n_col * r.start..n_col * r.end)
                    .collect()
            } else {
                std::iter::once(0..host.len()).collect()
            };
            let mut given = 0;
            for run in runs {
                given += host.give_back(run.clone());
                if let Some(host32) = host32.as_mut() {
                    given += host32.give_back(run);
                }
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

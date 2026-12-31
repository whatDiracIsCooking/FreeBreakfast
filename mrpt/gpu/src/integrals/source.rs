//! Hands the builders and their adjoints the MO blocks, resident on gpu0 or
//! streamed from the host.
//!
//! # The block source
//!
//! The builders and their adjoints read the blocks through a
//! [`BlockSource`]. It is either **resident**, a [`MoBlocks`] of device
//! slices, or **streamed**, a [`Streamed`]: B_aa, B_ca and B_va whole on
//! gpu0 (`n_aux n_act ×` an orbital count, O(N²) at a fixed active
//! space), and B_cv and B_vc, the two `n_aux n_core n_virt` blocks, on
//! the host ([`HostBlock`]: the energy's B_cv, or B over every orbital at
//! its corners). A gemm reads **a run of X's rows** and **a tile of Y's**
//! a call at a time. Each run or tile is uploaded into one of two device
//! slots ([`streamed_scratch`]: one tile of the cap between them, never
//! under one row): from B's pinned owner in one copy where its rows of Y
//! are one aux row apart ([`BHost::Owned`]), else gathered into the
//! pinned end first; a run whose rows all lie in B's corners store on gpu0
//! ([`crate::nevpt2::adjoint::BPieces`]) is copied from it there instead. The gemm
//! then writes C's block of rows and columns at C's leading dimension, or
//! adds the bars' share of them through the [`LambdaTarget`], at
//! `beta = 1`.
//!
//! - **The batch is over orbital rows, never aux rows.** A run of `x` is
//!   one contiguous run of the `[x][y][Q]` layout.
//! - **Y is tiled where it is streamed.** That is Sijrs's j, over B_cv,
//!   and SrsiT's y, over B_vc, which no batch of X restricts.
//! - **A slot that holds its block whole takes it whole, once.** It keeps
//!   it, so at a small molecule's sizes each block is one upload and the
//!   walks are the resident walks.
//! - **The next run comes up beside this one's gemms** where the source
//!   has a third slot and a stream for it ([`Streamed::beside`]).
//!
//! The forward gemm's sums over the aux index are unchanged, so a slab
//! comes out the same. The adjoint's are regrouped over the slab's runs
//! and tiles, as a walk's batches already regroup them.
//!
//! # What a slot's reuse waits for
//!
//! A slot has two users: a copy up, on the kernels' stream or on the side
//! stream, and the gemms that read it, on the kernels' stream. With the
//! side stream, two waits order them, and each is enough:
//!
//! - **A copy into a slot waits for the last gemm that read it**: the side
//!   stream is forked from the kernels' stream just before the copy, so
//!   behind every gemm enqueued so far. This tile's are not among them, and
//!   none of them reads the slot: it is neither operand's.
//! - **A gemm waits for its operand's copy on the host**, by the copy's
//!   [`Pending`]: a slot is recorded as holding a run only once the copy
//!   has landed, and [`BlockSource::operands`] lands it before it looks for
//!   its own. The wait costs nothing more: B's pinned end is one, and the
//!   next copy needs it home.

use std::cell::RefCell;
use std::ops::{DerefMut, Range};

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, HostSlice, HostSliceMut, Part, PartMut, Pending, Stream,
    part, part_mut,
};
use fb_core_gpu::{scope, turn_read};

use super::{Counts, Mo, MoBlocks, Run, left_out};
#[cfg(doc)]
use super::{LambdaTarget, StreamedBars, h2e, h2e_adjoint, slab, slab_adjoint};

/// Says where [`slab`], [`slab_adjoint`], [`h2e`] and [`h2e_adjoint`], and
/// the class walks that call them, read the MO blocks (the module's "The
/// block source").
///
/// A source is **resident**, a [`MoBlocks`] of device slices whole on
/// gpu0, or **streamed**, a [`Streamed`], B_cv and B_vc on the host. Its
/// methods take the block names [`LambdaTarget`]'s do, so the trait is the
/// module's own to implement.
///
/// ```
/// use fb_core_gpu::budget::DeviceBuf;
/// use fb_mrpt::integrals::{BlockSource, MoBlocks};
///
/// fn walk(_: &impl BlockSource) {}
/// fn resident(blocks: &MoBlocks<DeviceBuf<f64>>) {
///     walk(blocks);
/// }
/// ```
pub trait BlockSource {
    /// Whether block `m` is laid out over `counts`: [`Counts::lens`]'
    /// length, or on the host over its extents.
    fn fits(&self, counts: &Counts, m: Mo) -> bool;

    /// The most rows of block `m`'s first orbital one call of
    /// [`Self::operands`] takes: every row where it is resident or its
    /// staging holds it whole, else the widest run its staging holds.
    fn run(&self, counts: &Counts, m: Mo) -> usize;

    /// `f` of the run `x` of one block and the run `y` of another on
    /// gpu0, each `[x][y][Q]` over its rows: views of the blocks
    /// where they are resident, else of the staging they were uploaded
    /// into. `next` is the pair the next call takes, `None` at the last of
    /// a sweep: a source may bring a run of it up beside what `f`
    /// enqueues, and holds B's host end until the next call then.
    ///
    /// # Errors
    /// An upload's failure, and `f`'s.
    fn operands<R>(
        &self,
        gpu: &GpuResources,
        counts: &Counts,
        pair: [Run; 2],
        next: Option<&[Run; 2]>,
        f: impl FnOnce(Part<'_, f64>, Part<'_, f64>) -> Result<R>,
    ) -> Result<R>;
}

impl<D: DeviceSlice<f64>> BlockSource for MoBlocks<D> {
    fn fits(&self, counts: &Counts, m: Mo) -> bool {
        self.get(m).len() == *counts.lens().get(m)
    }

    fn run(&self, _: &Counts, _: Mo) -> usize {
        usize::MAX
    }

    fn operands<R>(
        &self,
        _: &GpuResources,
        counts: &Counts,
        [x, y]: [Run; 2],
        _: Option<&[Run; 2]>,
        f: impl FnOnce(Part<'_, f64>, Part<'_, f64>) -> Result<R>,
    ) -> Result<R> {
        let rows = |m: Mo, r: Range<usize>| {
            let line = m.extents(counts)[1] * counts.aux;
            part(self.get(m), r.start * line, r.len() * line)
        };
        f(rows(x.block, x.rows), rows(y.block, y.rows))
    }
}

/// Locates a block on the host, `[x][y][Q]` at strides: element `(Q, x,
/// y)` at `at + x strides[0] + y strides[1] + Q` of the doubles a
/// [`Streamed`]'s [`BHost`] holds.
///
/// The energy's B_cv is `[n_virt n_aux, n_aux]` from 0 on, and its B_vc
/// the same doubles at `[n_aux, n_virt n_aux]`; B over every orbital holds
/// both at its corners at `[n_mo n_aux, n_aux]`.
#[derive(Clone, Copy, Debug)]
pub struct HostBlock {
    /// Element `(0, 0, 0)`'s offset.
    pub at: usize,
    /// The doubles between its rows of `x` and of `y`.
    pub strides: [usize; 2],
}

/// The host doubles a [`Streamed`]'s two [`HostBlock`]s lie in.
#[derive(Debug)]
pub enum BHost<'a, H> {
    /// Lent: each run is gathered into the pinned end and uploaded from it.
    Lent(&'a [f64]),
    /// B's pinned owner, its doubles from the head on: a run whose rows
    /// of `y` are one aux row apart (`strides[1] = n_aux`) is uploaded
    /// from it by value in one copy ([`Stream::upload_2d`]), with no
    /// gather, and comes home at the fetch's wait; any other is gathered
    /// as a lent one is. Nothing else reads B while the source holds it.
    ///
    /// [`Stream::upload_2d`]: fb_core_gpu::device::Stream::upload_2d
    Owned(&'a mut Option<H>),
}

/// Carries the MO blocks with B_cv and B_vc on the host (the module's "The
/// block source").
///
/// It holds B_aa, B_ca and B_va whole on gpu0, and B_cv's and B_vc's rows
/// uploaded a run at a time into two device slots, or three where a run
/// comes up beside the gemms (the module's "What a slot's reuse waits
/// for"), through a pinned host end at least a slot long. A slot that holds its block whole takes it whole, once, and keeps it. A
/// run or tile it hands a gemm is capped at a [`StreamedBars`] slot's rows
/// ([`Self::runs_within`]), so the source's runs fit a bar slot.
pub struct Streamed<'a, H> {
    resident: [Part<'a, f64>; 3],
    host: [HostBlock; 2],
    stage: RefCell<Stage<'a, H>>,
}

/// A [`Streamed`]'s staging.
struct Stage<'a, H> {
    /// B's host doubles.
    b: BHost<'a, H>,
    slots: Slots<'a>,
    /// The run each slot holds, once its copy has landed.
    held: [Option<Run>; 3],
    /// The slots, the one read longest ago first.
    order: [usize; 3],
    /// The host end.
    host: &'a mut Option<H>,
    /// The doubles of a bar slot its runs and tiles are capped at, the
    /// slots' own unless [`Streamed::runs_within`] narrows it.
    cap: usize,
    /// B's corners store on gpu0.
    corners: Option<Part<'a, f64>>,
    /// The stream the next run comes up on.
    side: Option<&'a ForkStream>,
    /// The next run on its way up.
    flying: Option<Flight<'a, H>>,
}

/// The device slots, one length: two apart, or three end to end.
struct Slots<'a> {
    runs: Vec<PartMut<'a, f64>>,
    /// The slots a run of `runs` holds.
    per: usize,
    /// A slot's doubles.
    each: usize,
}

impl Slots<'_> {
    /// How many there are.
    fn count(&self) -> usize {
        self.runs.len() * self.per
    }

    /// Slot `k`'s `len` doubles from `at` on, to read.
    fn read(&self, k: usize, at: usize, len: usize) -> Part<'_, f64> {
        part(&self.runs[k / self.per], k % self.per * self.each + at, len)
    }

    /// Slot `k`'s first `len` doubles, to write.
    fn write(&mut self, k: usize, len: usize) -> PartMut<'_, f64> {
        let at = k % self.per * self.each;
        part_mut(&mut self.runs[k / self.per], at, len)
    }
}

/// A run of B on its way into a slot on the side stream.
struct Flight<'a, H> {
    copy: Up<'a, H>,
    slot: usize,
    run: Run,
}

/// A copy up and the host end it holds: the stage's own, which a gather
/// filled, or B's.
struct Up<'s, H> {
    copy: Pending<'s, H>,
    gathered: bool,
}

/// Returns the doubles of each of a [`Streamed`]'s two device slots and of
/// its pinned host end; a third slot, where one is cut, is of the same
/// doubles as the two.
///
/// A [`StreamedBars`]' are the same at one seed (at k seeds each bar slot
/// is a k-th of one, [`Streamed::runs_within`]'s cap), under the tile cap
/// of `cap` bytes: B_cv whole where its bytes are under half the cap, so
/// the two slots are one tile's, else the most aux rows under that half,
/// never under one row of B_cv's or B_vc's.
///
/// ```
/// use fb_mrpt::nevpt2::adjoint::TILE_BYTES;
/// use fb_mrpt::integrals::{Counts, streamed_scratch};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// assert_eq!(streamed_scratch(&counts, TILE_BYTES), counts.lens().cv);
/// assert_eq!(streamed_scratch(&counts, 1), 40);
/// // No core: B_cv and B_vc are empty, and a slot is still B_vc's row.
/// let empty = Counts { core: 0, ..counts };
/// assert_eq!(streamed_scratch(&empty, TILE_BYTES), 40);
/// ```
#[must_use]
pub fn streamed_scratch(counts: &Counts, cap: usize) -> usize {
    let (nc, nv) = (counts.core, counts.virt);
    let whole = counts.lens().cv;
    let row = counts.aux * nc.max(nv);
    // Aux rows of which two, one a slot, are under the cap.
    let half = crate::nevpt2::adjoint::rows(cap, 2 * counts.aux, nc * nv) * counts.aux;
    whole.min(half.max(row)).max(row)
}

/// Returns the doubles of each of `2 seeds + 1` slots cut from the `len` that `2
/// seeds` take, the odd one the spare that lets a copy run beside the
/// gemms: a [`Streamed`]'s third at one seed, and k seeds' bars'
/// ([`StreamedBars`]).
///
/// `None` where the `2 seeds` hold B_cv whole, which then moves once, and
/// where the smaller slots would not hold a row of B_cv's and of B_vc's.
/// The slots lie end to end and each holds its run's rows with no gap, so
/// a bar's batch stays the one gemm (the adjoints' module).
pub(crate) fn with_spare(counts: &Counts, len: usize, seeds: usize) -> Option<usize> {
    let row = counts.aux * counts.core.max(counts.virt);
    let (slot, smaller) = (len / (2 * seeds), len / (2 * seeds + 1));
    (slot < counts.lens().cv && row <= smaller).then_some(smaller)
}

impl<'a, H: HostSliceMut<f64> + DerefMut<Target = [f64]>> Streamed<'a, H> {
    /// B_aa, B_ca and B_va resident on gpu0, B_cv and B_vc on the host in
    /// `b`, over the two `slots` and the host end `host`, each
    /// [`streamed_scratch`]'s doubles.
    #[debug_requires(
        slots.iter().all(|s| s.len() == slots[0].len())
            && host.as_ref().is_none_or(|h| slots[0].len() <= h.len()),
        "the slots are one length and the host end holds one"
    )]
    #[must_use]
    pub fn new(
        [aa, ca, va]: [Part<'a, f64>; 3],
        (b, [cv, vc]): (BHost<'a, H>, [HostBlock; 2]),
        slots: [PartMut<'a, f64>; 2],
        host: &'a mut Option<H>,
    ) -> Self {
        let slots = Slots {
            each: slots[0].len(),
            per: 1,
            runs: Vec::from(slots),
        };
        Self::over([aa, ca, va], (b, [cv, vc]), slots, None, host)
    }

    /// [`Self::new`] over the doubles of its two slots end to end, `slots`,
    /// and the step's stream `side`, the source's own while it lives: in
    /// three slots, the run a next call takes on its way up on `side`
    /// beside this call's gemms, where [`with_spare`] cuts them; else in
    /// two, with nothing beside.
    #[must_use]
    pub(crate) fn beside(
        counts: &Counts,
        resident: [Part<'a, f64>; 3],
        blocks: (BHost<'a, H>, [HostBlock; 2]),
        slots: PartMut<'a, f64>,
        side: Option<&'a ForkStream>,
        host: &'a mut Option<H>,
    ) -> Self {
        let third = side.and_then(|_| with_spare(counts, slots.len(), 1));
        let (per, each) = third.map_or((2, slots.len() / 2), |each| (3, each));
        let slots = Slots {
            runs: Vec::from([slots]),
            per,
            each,
        };
        Self::over(resident, blocks, slots, side, host)
    }

    /// The source over `slots`, nothing held.
    fn over(
        resident: [Part<'a, f64>; 3],
        (b, blocks): (BHost<'a, H>, [HostBlock; 2]),
        slots: Slots<'a>,
        side: Option<&'a ForkStream>,
        host: &'a mut Option<H>,
    ) -> Self {
        Streamed {
            resident,
            host: blocks,
            stage: RefCell::new(Stage {
                b,
                cap: slots.each,
                side: side.filter(|_| slots.count() > 2),
                slots,
                held: [None, None, None],
                order: [0, 1, 2],
                host,
                corners: None,
                flying: None,
            }),
        }
    }

    /// The source with each run of X's rows and tile of Y's it hands a
    /// gemm capped at the rows a bar slot of `len` doubles holds (a
    /// [`StreamedBars`] slot carved k ways at k seeds), never past its own
    /// slots' and never under one row. Its slots keep their length, so
    /// a block they hold whole is uploaded once and read a run at a time.
    #[must_use]
    pub fn runs_within(self, len: usize) -> Self {
        {
            let mut stage = self.stage.borrow_mut();
            stage.cap = stage.cap.min(len);
        }
        self
    }

    /// The source with B's corners store on gpu0 beside its host blocks
    /// ([`crate::nevpt2::adjoint::BPieces`]' first piece): a run whose rows all lie
    /// in it is copied from it on gpu0, the same doubles the host route
    /// uploads; any other takes the host route.
    #[must_use]
    pub(crate) fn with_corners(self, corners: Option<Part<'a, f64>>) -> Self {
        self.stage.borrow_mut().corners = corners;
        self
    }

    /// B_aa, B_ca and B_va, whole on gpu0.
    #[must_use]
    pub fn resident(&self) -> [Part<'a, f64>; 3] {
        self.resident
    }

    /// The host block of a streamed `m`.
    fn on_host(&self, m: Mo) -> Option<HostBlock> {
        match m {
            Mo::Cv => Some(self.host[0]),
            Mo::Vc => Some(self.host[1]),
            _ => None,
        }
    }
}

impl<'a, H> Stage<'a, H>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    /// The slot that holds `run`, now the last one read, and its rows'
    /// place there in rows.
    fn holding(&mut self, run: &Run) -> Option<(usize, usize)> {
        let at = self.held.iter().position(|held| {
            held.as_ref().is_some_and(|h| {
                h.block == run.block && h.rows.start <= run.rows.start && run.rows.end <= h.rows.end
            })
        })?;
        let first = self.held[at].as_ref().map_or(0, |h| h.rows.start);
        self.order.sort_by_key(|&k| k == at);
        Some((at, run.rows.start - first))
    }

    /// The slot read longest ago, but for those of `keep`.
    fn free(&self, keep: [Option<usize>; 2]) -> Option<usize> {
        let mut order = self.order.into_iter();
        order.find(|&k| k < self.slots.count() && !keep.contains(&Some(k)))
    }

    /// The run a slot takes for `run`: the whole block where a slot holds
    /// it.
    fn taken(&self, counts: &Counts, run: &Run) -> Result<Run> {
        let [nx, ny] = run.block.extents(counts);
        let (line, room) = (ny * counts.aux, self.slots.each);
        let rows = if nx * line <= room {
            0..nx
        } else {
            run.rows.clone()
        };
        if rows.len() * line > room {
            return Err(Error::config(format!(
                "nevpt2 streamed blocks: {} rows of {line} doubles are past a slot of {room}",
                rows.len(),
            )));
        }
        Ok(Run {
            block: run.block,
            rows,
        })
    }

    /// Where `run`'s doubles start in B's corners store on gpu0, B_cv's
    /// rows then B_vc's, if they all lie in it.
    fn in_corners(&self, counts: &Counts, run: &Run) -> Option<(Part<'a, f64>, usize)> {
        let corners = self.corners?;
        let line = run.block.extents(counts)[1] * counts.aux;
        let base = match run.block {
            Mo::Vc => counts.lens().cv,
            _ => 0,
        };
        let from = base + run.rows.start * line;
        (from + run.rows.len() * line <= corners.len()).then_some((corners, from))
    }

    /// The slot holding `run` of the host block `b`, and the doubles before
    /// it there: a slot holding it already, else the slot read longest ago
    /// but for `keep`, into which it is copied on `gpu`'s stream and waited
    /// for.
    #[track_caller]
    fn fetch(
        &mut self,
        gpu: &GpuResources,
        counts: &Counts,
        b: HostBlock,
        run: &Run,
        keep: Option<usize>,
    ) -> Result<(usize, usize)> {
        let line = run.block.extents(counts)[1] * counts.aux;
        if let Some((k, row)) = self.holding(run) {
            return Ok((k, row * line));
        }
        let k = self.free([keep, None]).ok_or_else(|| {
            Error::config("nevpt2 streamed blocks: no slot beside the other operand's")
        })?;
        let taken = self.taken(counts, run)?;
        let _fetch = scope!(trace, "block fetch");
        self.held[k] = None;
        if let Some((corners, from)) = self.in_corners(counts, &taken) {
            let _copy = scope!(trace, "block copy on gpu0");
            let len = taken.rows.len() * line;
            gpu.stream()
                .copy_device(&mut self.slots.write(k, len), &part(&corners, from, len))?;
        } else {
            let up = self.up(gpu.stream(), counts, b, &taken, k)?;
            self.home(up)?;
        }
        self.held[k] = Some(taken);
        let (k, row) = self.holding(run).unwrap_or((k, 0));
        Ok((k, row * line))
    }

    /// `run` of the host block `b` on its way into the slot free beside
    /// `keep`, on the side stream: the module's first wait. Nothing where
    /// there is no side stream or no free slot, or where the run is on gpu0
    /// already.
    #[track_caller]
    fn ahead(
        &mut self,
        gpu: &GpuResources,
        counts: &Counts,
        b: HostBlock,
        run: &Run,
        keep: [Option<usize>; 2],
    ) -> Status {
        let (Some(side), Some(slot)) = (self.side, self.free(keep)) else {
            return Ok(());
        };
        let run = self.taken(counts, run)?;
        if self.in_corners(counts, &run).is_some() {
            return Ok(());
        }
        let _ahead = scope!(trace, "block fetch ahead");
        self.held[slot] = None;
        // Behind the slot's last reader: every gemm enqueued so far.
        if !left_out::fork() {
            side.fork_from(gpu.stream())?;
        }
        let each = self.slots.each;
        left_out::poison(side.stream(), &mut self.slots.write(slot, each))?;
        if left_out::landing() {
            self.held[slot] = Some(run);
            return Ok(());
        }
        let copy = self.up(side.stream(), counts, b, &run, slot)?;
        self.flying = Some(Flight { copy, slot, run });
        Ok(())
    }

    /// The run on its way up landed, its slot holding it and its host end
    /// home: the module's second wait.
    #[track_caller]
    fn land(&mut self) -> Status {
        if let Some(Flight { copy, slot, run }) = self.flying.take() {
            let _land = scope!(trace, "block landing");
            self.home(copy)?;
            self.held[slot] = Some(run);
        }
        Ok(())
    }

    /// `up`'s host end home once its copy has run.
    #[track_caller]
    fn home(&mut self, up: Up<'_, H>) -> Status {
        let end = Some(turn_read!(up.copy)?);
        match &mut self.b {
            BHost::Owned(owner) if !up.gathered => **owner = end,
            _ => *self.host = end,
        }
        Ok(())
    }

    /// `run` of the host block `b` copied into slot `k` on `on`'s stream:
    /// from B's pinned owner in one copy, or gathered into the host end.
    #[track_caller]
    fn up<'s>(
        &mut self,
        on: &'s Stream,
        counts: &Counts,
        b: HostBlock,
        run: &Run,
        k: usize,
    ) -> Result<Up<'s, H>> {
        let (q, ny) = (counts.aux, run.block.extents(counts)[1]);
        let (line, rows) = (ny * q, &run.rows);
        let [sx, sy] = b.strides;
        let mut dst = self.slots.write(k, rows.len() * line);
        let data: &[f64] = match &mut self.b {
            BHost::Owned(owner) if sy == q => {
                // The run's rows, `line` doubles `sx` apart, in one copy.
                let extent = |what: &str, n: usize| {
                    i32::try_from(n).map_err(|_| {
                        Error::config(format!(
                            "nevpt2 streamed blocks: {what} of {n} doubles is past a 2D copy's \
                             32-bit extent"
                        ))
                    })
                };
                let (width, pitch) = (extent("a row", line)?, extent("B's row pitch", sx)?);
                let count = extent("a run", rows.len())?;
                let from = (
                    fb_mcscf::home(owner, "nevpt2 streamed blocks' B"),
                    b.at + rows.start * sx,
                );
                return Ok(Up {
                    copy: on.upload_2d(&mut dst, width, from, pitch, (width, count))?,
                    gathered: false,
                });
            }
            BHost::Lent(data) => data,
            BHost::Owned(owner) => owner.as_deref().expect("B's host end is home"),
        };
        let gather = scope!(trace, "gather");
        let mut end = fb_mcscf::home(self.host, "nevpt2 streamed blocks'");
        let mut to = 0;
        for x in rows.clone() {
            if sy == q {
                let from = b.at + x * sx;
                end[to..to + line].copy_from_slice(&data[from..from + line]);
                to += line;
            } else {
                for y in 0..ny {
                    let from = b.at + x * sx + y * sy;
                    end[to..to + q].copy_from_slice(&data[from..from + q]);
                    to += q;
                }
            }
        }
        drop(gather);
        Ok(Up {
            copy: on.upload(&mut dst, end)?,
            gathered: true,
        })
    }
}

impl<H: HostSliceMut<f64> + DerefMut<Target = [f64]>> BlockSource for Streamed<'_, H> {
    fn fits(&self, counts: &Counts, m: Mo) -> bool {
        let [nx, ny] = m.extents(counts);
        match (self.on_host(m), m) {
            (Some(b), _) => {
                let len = match &self.stage.borrow().b {
                    BHost::Lent(data) => data.len(),
                    BHost::Owned(owner) => owner.as_ref().map_or(0, HostSlice::len),
                };
                nx * ny * counts.aux == 0
                    || b.at + (nx - 1) * b.strides[0] + (ny - 1) * b.strides[1] + counts.aux <= len
            }
            (None, Mo::Aa) => self.resident[0].len() == counts.lens().aa,
            (None, Mo::Ca) => self.resident[1].len() == counts.lens().ca,
            (None, _) => self.resident[2].len() == counts.lens().va,
        }
    }

    fn run(&self, counts: &Counts, m: Mo) -> usize {
        if self.on_host(m).is_none() {
            return usize::MAX;
        }
        let line = m.extents(counts)[1] * counts.aux;
        (self.stage.borrow().cap / line.max(1)).max(1)
    }

    fn operands<R>(
        &self,
        gpu: &GpuResources,
        counts: &Counts,
        [x, y]: [Run; 2],
        next: Option<&[Run; 2]>,
        f: impl FnOnce(Part<'_, f64>, Part<'_, f64>) -> Result<R>,
    ) -> Result<R> {
        let mut stage = self.stage.borrow_mut();
        stage.land()?;
        let line = |m: Mo| m.extents(counts)[1] * counts.aux;
        // Each a slot and an offset, or resident.
        let mut at = [None, None];
        for (k, run) in [&x, &y].into_iter().enumerate() {
            if let Some(b) = self.on_host(run.block) {
                // The slot the other is read from, held already or not yet.
                let other = if k == 0 { stage.holding(&y) } else { at[0] };
                let keep = other.map(|(j, _)| j);
                at[k] = Some(stage.fetch(gpu, counts, b, run, keep)?);
            }
        }
        // The first run the next call will miss, in time for it.
        for run in next.into_iter().flatten() {
            if let Some(b) = self.on_host(run.block)
                && stage.flying.is_none()
                && stage.holding(run).is_none()
            {
                stage.ahead(gpu, counts, b, run, at.map(|a| a.map(|(j, _)| j)))?;
            }
        }
        let view = |k: usize, m: Mo, r: &Range<usize>| -> Part<'_, f64> {
            let len = r.len() * line(m);
            match (at[k], m) {
                (Some((j, off)), _) => stage.slots.read(j, off, len),
                (None, Mo::Aa) => part(&self.resident[0], r.start * line(m), len),
                (None, Mo::Ca) => part(&self.resident[1], r.start * line(m), len),
                (None, _) => part(&self.resident[2], r.start * line(m), len),
            }
        };
        f(view(0, x.block, &x.rows), view(1, y.block, &y.rows))
    }
}

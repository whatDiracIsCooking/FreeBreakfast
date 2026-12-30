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
//!
//! The forward gemm's sums over the aux index are unchanged, so a slab
//! comes out the same. The adjoint's are regrouped over the slab's runs
//! and tiles, as a walk's batches already regroup them.

use std::cell::RefCell;
use std::ops::{DerefMut, Range};

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, HostSlice, HostSliceMut, Part, PartMut, part, part_mut,
};
use fb_core_gpu::{scope, turn_read};

use super::{Counts, Mo, MoBlocks};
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

    /// `f` of the rows `x.1` of block `x.0` and the rows `y.1` of block
    /// `y.0` on gpu0, each `[x][y][Q]` over its rows: views of the blocks
    /// where they are resident, else of the staging they were uploaded
    /// into on `gpu`'s stream.
    ///
    /// # Errors
    /// An upload's failure, and `f`'s.
    fn operands<R>(
        &self,
        gpu: &GpuResources,
        counts: &Counts,
        x: (Mo, Range<usize>),
        y: (Mo, Range<usize>),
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
        (x, xr): (Mo, Range<usize>),
        (y, yr): (Mo, Range<usize>),
        f: impl FnOnce(Part<'_, f64>, Part<'_, f64>) -> Result<R>,
    ) -> Result<R> {
        let rows = |m: Mo, r: Range<usize>| {
            let line = m.extents(counts)[1] * counts.aux;
            part(self.get(m), r.start * line, r.len() * line)
        };
        f(rows(x, xr), rows(y, yr))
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
/// uploaded a run at a time into two device slots through a pinned host
/// end, each slot [`streamed_scratch`]'s doubles and the end as long. A
/// slot that holds its block whole takes it whole, once, and keeps it. A
/// run or tile it hands a gemm is capped at a [`StreamedBars`] slot's rows
/// ([`Self::runs_within`]), so the source's runs fit a bar slot.
pub struct Streamed<'a, H> {
    resident: [Part<'a, f64>; 3],
    host: [HostBlock; 2],
    stage: RefCell<Stage<'a, H>>,
}

/// A [`Streamed`]'s staging: B's host doubles, its two slots, what each
/// holds, the host end, and the doubles of a bar slot its runs and tiles
/// are capped at, the slots' own unless [`Streamed::runs_within`] narrows
/// it.
struct Stage<'a, H> {
    b: BHost<'a, H>,
    slots: [PartMut<'a, f64>; 2],
    held: [Option<(Mo, Range<usize>)>; 2],
    host: &'a mut Option<H>,
    cap: usize,
    corners: Option<Part<'a, f64>>,
}

/// Returns the doubles of each of a [`Streamed`]'s two device slots and of
/// its pinned host end.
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
        let cap = slots[0].len();
        Streamed {
            resident: [aa, ca, va],
            host: [cv, vc],
            stage: RefCell::new(Stage {
                b,
                slots,
                held: [None, None],
                host,
                cap,
                corners: None,
            }),
        }
    }

    /// The source with each run of X's rows and tile of Y's it hands a
    /// gemm capped at the rows a bar slot of `len` doubles holds (a
    /// [`StreamedBars`] slot carved k ways at k seeds), never past its own
    /// slots' and never under one row. Its two slots keep their length, so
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

impl<H> Stage<'_, H>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    /// The slot holding rows `r` of the host block `b`, block `m`, and
    /// the doubles before them there: a slot holding them already, else
    /// slot `k`, into which they are uploaded, the whole block where the
    /// slot holds it.
    #[track_caller]
    fn fetch(
        &mut self,
        gpu: &GpuResources,
        counts: &Counts,
        (m, b): (Mo, HostBlock),
        r: &Range<usize>,
        k: usize,
    ) -> Result<(usize, usize)> {
        let [nx, ny] = m.extents(counts);
        let q = counts.aux;
        let line = ny * q;
        for (j, held) in self.held.iter().enumerate() {
            if let Some((hm, hr)) = held
                && *hm == m
                && hr.start <= r.start
                && r.end <= hr.end
            {
                return Ok((j, (r.start - hr.start) * line));
            }
        }
        let run = if nx * line <= self.slots[k].len() {
            0..nx
        } else {
            r.clone()
        };
        let len = run.len() * line;
        if len > self.slots[k].len() {
            return Err(Error::config(format!(
                "nevpt2 streamed blocks: {} rows of {line} doubles are past a slot of {}",
                run.len(),
                self.slots[k].len()
            )));
        }
        let _fetch = scope!(trace, "block fetch");
        self.held[k] = None;
        let [sx, sy] = b.strides;
        let mut dst = part_mut(&mut self.slots[k], 0, len);
        // The run's doubles in the corners store: B_cv's rows, then B_vc's.
        let base = match m {
            Mo::Vc => counts.core * counts.virt * q,
            _ => 0,
        };
        let from = base + run.start * line;
        match (&mut self.b, self.corners) {
            (_, Some(corners)) if from + len <= corners.len() => {
                let _copy = scope!(trace, "block copy on gpu0");
                gpu.stream()
                    .copy_device(&mut dst, &part(&corners, from, len))?;
            }
            (BHost::Owned(owner), _) if sy == q => {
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
                let rows = extent("a run", run.len())?;
                let from = (
                    fb_mcscf::home(owner, "nevpt2 streamed blocks' B"),
                    b.at + run.start * sx,
                );
                let copy = gpu
                    .stream()
                    .upload_2d(&mut dst, width, from, pitch, (width, rows))?;
                **owner = Some(turn_read!(copy)?);
            }
            (source, _) => {
                let gather = scope!(trace, "gather");
                let data: &[f64] = match source {
                    BHost::Lent(data) => data,
                    BHost::Owned(owner) => owner.as_deref().expect("B's host end is home"),
                };
                let mut end = fb_mcscf::home(self.host, "nevpt2 streamed blocks'");
                let mut to = 0;
                for x in run.clone() {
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
                *self.host = Some(turn_read!(gpu.stream().upload(&mut dst, end)?)?);
            }
        }
        self.held[k] = Some((m, run.clone()));
        Ok((k, (r.start - run.start) * line))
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
        (x, xr): (Mo, Range<usize>),
        (y, yr): (Mo, Range<usize>),
        f: impl FnOnce(Part<'_, f64>, Part<'_, f64>) -> Result<R>,
    ) -> Result<R> {
        let mut stage = self.stage.borrow_mut();
        let line = |m: Mo| m.extents(counts)[1] * counts.aux;
        // Each a slot and an offset, or resident.
        let mut at = [None, None];
        for (k, (m, r)) in [(x, &xr), (y, &yr)].into_iter().enumerate() {
            if let Some(b) = self.on_host(m) {
                // Y's upload goes into the slot X is not read from.
                let slot = match at[0] {
                    Some((j, _)) if k == 1 => 1 - j,
                    _ => k,
                };
                at[k] = Some(stage.fetch(gpu, counts, (m, b), r, slot)?);
            }
        }
        let view = |k: usize, m: Mo, r: &Range<usize>| -> Part<'_, f64> {
            let len = r.len() * line(m);
            match (at[k], m) {
                (Some((j, off)), _) => part(&stage.slots[j], off, len),
                (None, Mo::Aa) => part(&self.resident[0], r.start * line(m), len),
                (None, Mo::Ca) => part(&self.resident[1], r.start * line(m), len),
                (None, _) => part(&self.resident[2], r.start * line(m), len),
            }
        };
        f(view(0, x, &xr), view(1, y, &yr))
    }
}

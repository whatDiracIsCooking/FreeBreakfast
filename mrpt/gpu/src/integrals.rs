//! Builds NEVPT2's two-electron integrals over density fitting, the port
//! of `cpp-final:src/nevpt2/density_fitting`.
//!
//! They are the five MO blocks of the fitted B the classes read
//! ([`mo_blocks`]), the active `h2e[t, u, v, w] = (tv|uw)` ([`h2e`]), and
//! the ten external four-index blocks built **slab by slab** ([`slab`]),
//! each over a batch of its batch axis, so no whole external block need
//! exist on the device; and their adjoints onto Λ = ∂E/∂B for the gradient
//! ([`h2e_adjoint`], [`slab_adjoint`], [`mo_blocks_adjoint`]; the module's
//! "The adjoints").
//!
//! `(pq|rs) = Σ_Q B_Q,pq B_Q,rs`, the metric already folded into B.
//! **No `(Q|vv)` block**: no class has two virtuals in one charge
//! distribution. **The frozen core is the caller's column range**: the
//! blocks are built over the orbitals it hands [`mo_blocks`], from the
//! first unfrozen one on, and [`Counts::core`] counts the correlated core
//! alone.
//!
//! # Layouts
//!
//! **Row-major, the last index fastest**, the tree's tensor convention
//! (`fb_recipes::einsum::Block`'s), where the C++ was column-major:
//!
//! - **A B block** `B_xy` is `[x][y][Q]`, element `(Q, x, y)` at
//!   `Q + n_aux (y + n_y x)`: the aux index fastest, as
//!   `EriManager::transform` leaves its slab, so a run of `x` is one
//!   contiguous run of rows. The C++'s `[Q][p][q]` column-major put `p`
//!   between `Q` and `q`; here `q` is.
//! - **A slab** is its block's physicist tensor, the table's first
//!   column, row-major ([`ExtBlock::shape`]), its batch axis
//!   ([`ExtBlock::batch_axis`]) `range.len()` long.
//! - **`h2e`** is `n_act⁴`, `[t][u][v][w]`; it is the same array read
//!   column-major, since `(tv|uw)` is symmetric under the reversal of its
//!   four indices.
//! - **Λ** is `[p][q][Q]`, `n_mo × n_mo × n_aux`, element `(Q, p, q)` at
//!   `Q + n_aux (q + n_mo p)`: B's own layout over every orbital, `p` and
//!   `q` absolute, the frozen core's first, so `n_mo = n_f + n_core +
//!   n_act + n_virt`. A block's bar lies at its corner, the correlated
//!   frame's `n_f` past the whole Λ's.
//!
//! # The slab table
//!
//! The C++ README's, unchanged: `C[x, y, z, w] = (xy|zw) =
//! Σ_Q X_Q,xy Y_Q,zw` over `x` in the batch, then slab axis `k` is `C`'s
//! axis `axes[k]`. `c` (and `i`, `j`) core, `a` (and `b`, `c`, `p`, `t`,
//! `u`, `v`) active, `r` (and `s`, `x`, `y`) virtual.
//!
//! | block | physicist slab | X | Y | C | axes | batch axis |
//! |---|---|---|---|---|---|---|
//! | Sr | `[r,a,b,c] = (rb\|ac)` | B_va | B_aa | `[r,b,a,c]` | 0 2 1 3 | 0 |
//! | Si | `[t,u,i,v] = (it\|uv)` | B_ca | B_aa | `[i,t,u,v]` | 1 2 0 3 | 2 |
//! | Sijrs | `[i,a,j,b] = (ia\|jb)` | B_cv | B_cv | `[i,a,j,b]` | 0 1 2 3 | 0 |
//! | Sijr | `[r,p,j,i] = (rj\|ip)` | B_vc | B_ca | `[r,j,i,p]` | 0 3 1 2 | 0 |
//! | Srsi | `[x,y,i,t] = (xi\|yt)` | B_vc | B_va | `[x,i,y,t]` | 0 2 1 3 | 0 |
//! | SrsiT | `[y,x,i,t] = (xt\|yi)` | B_va | B_vc | `[x,t,y,i]` | 2 0 3 1 | 1 |
//! | Srs | `[r,s,t,u] = (rt\|su)` | B_va | B_va | `[r,t,s,u]` | 0 2 1 3 | 0 |
//! | Sij | `[t,u,i,j] = (it\|ju)` | B_ca | B_ca | `[i,t,j,u]` | 1 3 0 2 | 2 |
//! | Sir1 | `[r,t,i,u] = (ri\|tu)` | B_vc | B_aa | `[r,i,t,u]` | 0 2 1 3 | 0 |
//! | Sir2 | `[r,u,t,i] = (rt\|iu)` | B_va | B_ca | `[r,t,i,u]` | 0 3 1 2 | 0 |
//!
//! SrsiT is Srsi's whole block batched along its second axis. The batch
//! is always over the **first** orbital of X's pair, which is why B_vc is
//! kept beside B_cv.
//!
//! # How a slab is built
//!
//! X's batch, `x` in `[b0, b1)` for every `y`, is one contiguous run of
//! `(b1 − b0) n_y` rows of `n_aux` in the `[x][y][Q]` layout, so **one
//! gemm**, `C = X_b Yᵀ` over the aux index, writes `C` row-major
//! `[x][y][z][w]`; the C++, whose aux index was not beside `y`, took a
//! strided-batched gemm over `y` for the same product. Then one
//! `fb_recipes::einsum::permute` of `C` into the slab, from the caller's
//! scratch the slab's own size ([`ExtBlock::scratch`]); Sijrs needs none,
//! its gemm writes the slab. `h2e` is the same build over B_aa × B_aa,
//! axes 0 2 1 3 ([`h2e_scratch`]).
//!
//! **The footprints are the counts'** ([`Counts`]), never the blocks', so
//! a step sizes them in its `mem_budget` before any block exists.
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
//!
//! # The adjoints
//!
//! The reverse of the builders, for the NEVPT2 nuclear gradient
//! (`docs/nevpt2_gradient.md`, "The reverse pass and the orbital source
//! term"; the adjoints of the README at
//! `cpp-final:src/nevpt2/density_fitting`): bars on the blocks, on `h2e` and on each slab, pulled back
//! onto Λ ("Layouts"). **Every adjoint adds onto Λ**, so the caller zeroes
//! it once and walks the slabs one at a time, a slab's bar consumed by its
//! call. [`h2e_adjoint`] and [`slab_adjoint`] add onto a [`LambdaTarget`]:
//! the whole Λ, or the five block bars, which [`mo_blocks_adjoint_rows`]
//! then adds onto Λ a run of its rows at a time, or the streamed bars
//! ([`StreamedBars`]): B_aa's, B_ca's and B_va's whole, and B_cv's and
//! B_vc's each in a slot over a run of the block's rows, flushed onto Λ's
//! host rows when a run leaves them ([`LambdaTarget::open`], which every
//! adjoint calls before it seats a run). Each is the adjoint of
//! the map **as written**: B_vc is read from Λ's (core, virtual) corner,
//! B_cv's, never its (virtual, core) one; for
//! a symmetric B the symmetric adjoint, `(Λ_Q + Λ_Qᵀ) / 2`, is the
//! consumer's step.
//!
//! A slab is `C = X_b Yᵀ` over the aux index and a permute, so with `C̄`
//! the slab bar permuted back into the scratch (none for Sijrs),
//!
//! ```text
//! X̄_b += C̄ Y        one strided-batched gemm, over x (over y for B_vc)
//! Ȳ   += C̄ᵀ X_b     one strided-batched gemm, over z
//! ```
//!
//! at `beta = 1` **straight into Λ**: a block's rows of `n_aux` lie in Λ
//! at a fixed stride over one orbital and `n_aux` apart over the other,
//! so each gemm's batch reaches its corner and no bar on a block is
//! formed. X's batch is one contiguous run of its rows, so it is read in
//! place. Where Y is B_vc (SrsiT) it is taken as B_cv with `C`'s last two
//! axes swapped, so Ȳ lands plainly at B_cv's corner. Where X and Y are
//! one block (Sijrs, Srs, Sij, `h2e`) the two gemms add into one corner in
//! turn on the stream. The slab is quadratic in B, and the adjoint is its
//! derivative at `blocks`' B, both terms.
//!
//! [`mo_blocks_adjoint`] adds bars on the five blocks, B_vc's through its
//! pair swapped onto B_cv's corner, and the bars on what the builders
//! read beyond them (`docs/nevpt2_gradient.md`, "The functional E(h, B,
//! c)"): **B_cc whole**, over the whole core, the frozen one's included,
//! at Λ's core–core corner, and **B_vv's diagonal**, `B_Q,aa`, on Λ's
//! diagonal. A bar of no elements adds nothing.
//!
//! # Limits
//!
//! The gemm runs in the BLAS's 32-bit dispatch: a slab whose `(b1 − b0)
//! n_y` or `n_z n_w`, or an aux count, past `i32::MAX` is refused as
//! `InvalidConfig`, before anything is enqueued. An empty slab writes
//! nothing; `n_aux = 0` writes zeros.

use std::cell::{Cell, RefCell};
use std::ops::{DerefMut, Range};

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::chunk_ranges;
use fb_core::{eq, le};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, PartMut, part,
    part_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_recipes::einsum::{Block, permute};

/// gpu0, where every block lives.
const GPU0: usize = 0;

/// The counts the blocks and slabs are sized from: aux functions, and
/// the correlated core, active and virtual orbitals.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Counts {
    /// Fitting functions, `n_aux`: the fast index of every block.
    pub aux: usize,
    /// Core orbitals past the frozen ones.
    pub core: usize,
    /// Active orbitals.
    pub act: usize,
    /// Virtual orbitals.
    pub virt: usize,
}

impl Counts {
    /// Each block's length in doubles: `n_aux n_x n_y`.
    ///
    /// ```
    /// use fb_mrpt::integrals::Counts;
    ///
    /// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
    /// let lens = counts.lens();
    /// assert_eq!((lens.aa, lens.ca, lens.va), (90, 60, 120));
    /// assert_eq!(lens.cv, lens.vc);
    /// ```
    #[must_use]
    pub fn lens(&self) -> MoBlocks<usize> {
        let len = |m: Mo| {
            let [x, y] = m.extents(self);
            self.aux * x * y
        };
        MoBlocks {
            aa: len(Mo::Aa),
            ca: len(Mo::Ca),
            va: len(Mo::Va),
            cv: len(Mo::Cv),
            vc: len(Mo::Vc),
        }
    }
}

/// B in the MO basis over the blocks NEVPT2 reads, each `[x][y][Q]`
/// row-major (the module's "Layouts"): `T` a device slice for the
/// blocks, or their lengths ([`Counts::lens`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoBlocks<T> {
    /// B_aa, `n_act × n_act × n_aux`.
    pub aa: T,
    /// B_ca, `n_core × n_act × n_aux`.
    pub ca: T,
    /// B_va, `n_virt × n_act × n_aux`.
    pub va: T,
    /// B_cv, `n_core × n_virt × n_aux`.
    pub cv: T,
    /// B_vc, `n_virt × n_core × n_aux`: B_cv with its orbital pair
    /// swapped, since a slab batches over the first orbital of X's pair.
    pub vc: T,
}

impl<T> MoBlocks<T> {
    /// The block `m`.
    fn get(&self, m: Mo) -> &T {
        match m {
            Mo::Aa => &self.aa,
            Mo::Ca => &self.ca,
            Mo::Va => &self.va,
            Mo::Cv => &self.cv,
            Mo::Vc => &self.vc,
        }
    }
}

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
    ) -> Streamed<'a, H> {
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
                    BHost::Owned(owner) => owner.as_ref().map_or(0, |h| h.len()),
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

/// The block names [`LambdaTarget`]'s methods take, public in a private
/// module so the trait is the module's own to implement.
mod seat {
    /// One of the MO blocks, as a slab's operand names it.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Mo {
        /// B_aa.
        Aa,
        /// B_ca.
        Ca,
        /// B_va.
        Va,
        /// B_cv.
        Cv,
        /// B_vc.
        Vc,
    }
}
use seat::Mo;

/// Says where an adjoint adds its bars: the whole Λ, the block bars or the
/// streamed bars (the module's "The adjoints").
///
/// The adjoints are [`h2e_adjoint`], [`slab_adjoint`], and the class walks
/// backwards that call them. A target is **the whole Λ**, `(Λ, frozen)`, Λ
/// `[p][q][Q]` over every orbital and the frozen orbitals before the
/// correlated frame, each bar at its block's corner; or **the block
/// bars**, a [`MoBlocks`] of device bars each its block's `[x][y][Q]`
/// layout over the frame and [`Counts::lens`]' length, B_vc's its own,
/// which [`mo_blocks_adjoint`] or [`mo_blocks_adjoint_rows`] then adds
/// onto Λ; or **the streamed bars**, a [`StreamedBars`], B_cv's and B_vc's
/// a run of rows at a time flushed onto Λ's rows ([`LambdaRows`]). A
/// `&mut` of any is one too, so a walk lends its target on. Each element
/// gets the same products in the same order every way, but for B_vc's as
/// X, which the whole Λ adds at B_cv's corner in turn with B_cv's, and for
/// a streamed slot that moves, whose flushes regroup the adds a walk makes
/// onto an element.
///
/// ```
/// use fb_core_gpu::budget::DeviceBuf;
/// use fb_mrpt::integrals::{LambdaTarget, MoBlocks};
///
/// fn onto(_: impl LambdaTarget) {}
/// fn both(lambda: &mut DeviceBuf<f64>, bars: &mut MoBlocks<DeviceBuf<f64>>) {
///     onto((&mut *lambda, 2));
///     onto(&mut *bars);
/// }
/// ```
pub trait LambdaTarget {
    /// Whether it is laid out over `counts`: Λ `n_aux n_mo²` over every
    /// orbital, or each bar [`Counts::lens`]' length.
    fn fits(&self, counts: &Counts) -> bool;

    /// Block `m`'s bar from its element `(0, x, y)` on, `[x, y]` in the
    /// block's own pair; the doubles between its rows of `x`; and whether
    /// the pair lies swapped, B_vc's at B_cv's corner of the whole Λ, its
    /// rows of `x` then `n_aux` apart and its rows of `y` the stride.
    fn seat(&mut self, counts: &Counts, m: Mo, at: [usize; 2]) -> (PartMut<'_, f64>, usize, bool);

    /// Ready block `m`'s bar for adds onto its rows `rows` of its first
    /// orbital, before [`Self::seat`] seats them, on `gpu`'s stream: a
    /// target that holds a bar a run of its rows at a time
    /// ([`StreamedBars`]) moves its slot onto them. The whole Λ and the
    /// block bars hold every row, so they do nothing.
    ///
    /// # Errors
    /// A target's refusal of a run its slot does not hold, and its
    /// flush's failure.
    fn open(&mut self, gpu: &GpuResources, counts: &Counts, m: Mo, rows: Range<usize>) -> Status {
        let _ = (gpu, counts, m, rows);
        Ok(())
    }
}

impl<D: DeviceSliceMut<f64>> LambdaTarget for (&mut D, usize) {
    fn fits(&self, counts: &Counts) -> bool {
        self.0.len() == lambda_len(counts, self.1)
    }

    fn seat(
        &mut self,
        counts: &Counts,
        m: Mo,
        [x, y]: [usize; 2],
    ) -> (PartMut<'_, f64>, usize, bool) {
        let (lambda, frozen) = (&mut *self.0, self.1);
        let n_mo = frozen + counts.core + counts.act + counts.virt;
        let ([x0, y0], swapped) = m.corner(counts, frozen);
        let [p, r] = if swapped {
            [x0 + y, y0 + x]
        } else {
            [x0 + x, y0 + y]
        };
        let line = n_mo * counts.aux;
        (from(lambda, p * line + r * counts.aux), line, swapped)
    }
}

impl<D: DeviceSliceMut<f64>> LambdaTarget for MoBlocks<D> {
    fn fits(&self, counts: &Counts) -> bool {
        let lens = counts.lens();
        [Mo::Aa, Mo::Ca, Mo::Va, Mo::Cv, Mo::Vc]
            .iter()
            .all(|&m| self.get(m).len() == *lens.get(m))
    }

    fn seat(
        &mut self,
        counts: &Counts,
        m: Mo,
        [x, y]: [usize; 2],
    ) -> (PartMut<'_, f64>, usize, bool) {
        let [_, ny] = m.extents(counts);
        let line = ny * counts.aux;
        let bar = match m {
            Mo::Aa => &mut self.aa,
            Mo::Ca => &mut self.ca,
            Mo::Va => &mut self.va,
            Mo::Cv => &mut self.cv,
            Mo::Vc => &mut self.vc,
        };
        (from(bar, x * line + y * counts.aux), line, false)
    }
}

impl<T: LambdaTarget> LambdaTarget for &mut T {
    fn fits(&self, counts: &Counts) -> bool {
        (**self).fits(counts)
    }

    fn seat(&mut self, counts: &Counts, m: Mo, at: [usize; 2]) -> (PartMut<'_, f64>, usize, bool) {
        (**self).seat(counts, m, at)
    }

    fn open(&mut self, gpu: &GpuResources, counts: &Counts, m: Mo, rows: Range<usize>) -> Status {
        (**self).open(gpu, counts, m, rows)
    }
}

/// Holds Λ over every orbital by its orbital rows, some on gpu0 and the
/// others on the host.
///
/// A row is `p` of `[p][q][Q]`, a row `n_mo n_aux` doubles and a run of
/// rows contiguous in Λ (`docs/nevpt2_gradient.md`, "What it holds"): its
/// leading rows on gpu0 in up to two device pieces, rows `[0, k1)` and
/// then `[k1, k1 + k2)`, and the rest on the host, in `host`'s rows from
/// `k1 + k2` on. `host` is the whole Λ's length and offsets, its device
/// rows' doubles never read or written, as a `Resident::Direct` buffer's.
/// With no device piece it is the all-host Λ, a `&mut [f64]`'s.
///
/// ```
/// use fb_mrpt::integrals::LambdaRows;
///
/// let mut host = [0.0; 8];
/// let lambda = LambdaRows::from(&mut host[..]);
/// assert_eq!(lambda.len(), 8);
/// ```
pub struct LambdaRows<'a> {
    device: [Option<PartMut<'a, f64>>; 2],
    host: &'a mut [f64],
}

impl<'a> LambdaRows<'a> {
    /// Λ's leading rows in the `device` pieces, in order, each whole rows
    /// of `row` doubles, and the rest in `host`, the whole Λ's length.
    #[debug_requires(
        device.iter().flatten().all(|d| d.len().is_multiple_of(row.max(1)))
            && host.len().is_multiple_of(row.max(1)),
        "the pieces and Λ are whole rows"
    )]
    #[debug_requires(
        le!(device.iter().flatten().map(DeviceSlice::len).sum::<usize>(), host.len()),
        "the device rows are Λ's"
    )]
    #[must_use]
    pub fn new(
        device: [Option<PartMut<'a, f64>>; 2],
        host: &'a mut [f64],
        row: usize,
    ) -> LambdaRows<'a> {
        let _ = row;
        LambdaRows { device, host }
    }

    /// Its doubles, the whole Λ's.
    #[must_use]
    pub fn len(&self) -> usize {
        self.host.len()
    }

    /// Whether it holds no double.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.host.is_empty()
    }

    /// The same Λ, reborrowed.
    pub(crate) fn reborrow(&mut self) -> LambdaRows<'_> {
        let [d0, d1] = &mut self.device;
        LambdaRows {
            device: [d0.as_mut().map(whole_mut), d1.as_mut().map(whole_mut)],
            host: self.host,
        }
    }

    /// The rows on gpu0 of `row` doubles each, `k1 + k2`.
    pub(crate) fn on_device(&self, row: usize) -> usize {
        self.device
            .iter()
            .flatten()
            .map(DeviceSlice::len)
            .sum::<usize>()
            / row.max(1)
    }

    /// Device piece `j`'s rows of `row` doubles, and the piece.
    pub(crate) fn piece(
        &mut self,
        j: usize,
        row: usize,
    ) -> Option<(Range<usize>, PartMut<'_, f64>)> {
        let first: usize = self.device[..j]
            .iter()
            .flatten()
            .map(DeviceSlice::len)
            .sum();
        let d = whole_mut(self.device[j].as_mut()?);
        let (len, at) = (d.len(), first / row.max(1));
        Some((at..at + len / row.max(1), d))
    }

    /// The host Λ, the whole of its length: only its rows past
    /// [`Self::on_device`]'s are Λ's.
    pub(crate) fn host(&mut self) -> &mut [f64] {
        self.host
    }

    /// Λ to read: each device piece and the host.
    pub(crate) fn read(&self) -> ([Option<Part<'_, f64>>; 2], &[f64]) {
        let [d0, d1] = &self.device;
        ([d0.as_ref().map(whole), d1.as_ref().map(whole)], self.host)
    }

    /// Every row zeroed: the device pieces on `gpu`'s stream, the host's
    /// rows on the host.
    ///
    /// # Errors
    /// A zero's failure.
    pub(crate) fn zero(&mut self, gpu: &GpuResources, row: usize) -> Status {
        for d in self.device.iter_mut().flatten() {
            gpu.stream().zero(d)?;
        }
        let k = self.on_device(row);
        self.host[k * row..].fill(0.0);
        Ok(())
    }

    /// `src`, `[n][line]` over Λ's rows `rows` from its column `x0`, of an
    /// `n_mo × n_mo × n_aux` Λ (`(m, q)`), added onto Λ, or written over
    /// it where `add` is false: onto a device piece's rows by a permute on
    /// `gpu`'s stream, `1·src + 1·Λ`, one rounded add an element as the
    /// host's; onto the host's rows down through the host end `end`, the
    /// host rows' run of `src` alone.
    ///
    /// # Errors
    /// `InvalidConfig` for an end away or under the host rows' run; a
    /// permute's or a read's failure.
    pub(crate) fn add_rows<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &mut self,
        gpu: &GpuResources,
        (m, q): (usize, usize),
        src: &Part<'_, f64>,
        (rows, x0): (Range<usize>, usize),
        end: &mut Option<H>,
        add: bool,
    ) -> Status {
        let (n, row) = (rows.len(), m * q);
        if n == 0 {
            return Ok(());
        }
        let line = src.len() / n;
        let beta = if add { 1.0 } else { 0.0 };
        for j in 0..2 {
            let Some((at, mut piece)) = self.piece(j, row) else {
                continue;
            };
            let on = meet(&rows, &at);
            if on.is_empty() {
                continue;
            }
            let from = Block::of(&[n, line], &[on.start - rows.start, 0], &[on.len(), line]);
            let to = Block::of(
                &[at.len(), row],
                &[on.start - at.start, x0 * q],
                &[on.len(), line],
            );
            permute(gpu, 1.0, (src, &from), beta, (&mut piece, &to))?;
        }
        let k = self.on_device(row);
        let on = meet(&rows, &(k..usize::MAX));
        if on.is_empty() {
            return Ok(());
        }
        let len = on.len() * line;
        let have = end.as_ref().map_or(0, |e| e.len());
        if have < len {
            return Err(Error::config(format!(
                "nevpt2 Λ's host rows: the host end holds {have} doubles, under the {len} of their run"
            )));
        }
        let down = fb_mcscf::home(end, "nevpt2 Λ's host rows'");
        let down = turn_read!(
            gpu.stream()
                .download(down, &part(src, (on.start - rows.start) * line, len))?
        )?;
        for (i, p) in on.enumerate() {
            let at = (p * m + x0) * q;
            let to = &mut self.host[at..at + line];
            let from = &down[i * line..(i + 1) * line];
            match add {
                true => to.iter_mut().zip(from).for_each(|(l, b)| *l += b),
                false => to.copy_from_slice(from),
            }
        }
        *end = Some(down);
        Ok(())
    }
}

impl<'a> From<&'a mut [f64]> for LambdaRows<'a> {
    fn from(host: &'a mut [f64]) -> LambdaRows<'a> {
        LambdaRows {
            device: [None, None],
            host,
        }
    }
}

/// The whole of `d`, reborrowed to write.
fn whole_mut<'s>(d: &'s mut PartMut<'_, f64>) -> PartMut<'s, f64> {
    let len = d.len();
    part_mut(d, 0, len)
}

/// The whole of `d`, to read.
fn whole<'s>(d: &'s PartMut<'_, f64>) -> Part<'s, f64> {
    part(d, 0, d.len())
}

/// The rows two runs share.
pub(crate) fn meet(a: &Range<usize>, b: &Range<usize>) -> Range<usize> {
    let start = a.start.max(b.start);
    start..a.end.min(b.end).max(start)
}

/// Carries the walk's bars with B_cv's and B_vc's a run of their rows at a
/// time (the module's "The adjoints"), a [`LambdaTarget`].
///
/// It holds B_aa's, B_ca's and B_va's bars whole on gpu0, as a
/// [`MoBlocks`] target holds them, and B_cv's and B_vc's each in a device
/// slot over a run of the block's own first-orbital rows: every row where
/// the slot holds the block, else as many as it holds from the first row a
/// run opens. A run outside the slot's rows flushes the slot onto Λ's rows
/// ([`LambdaRows`]: its device rows on gpu0, its host rows down through
/// the host end), B_vc's onto B_cv's corner with its pair swapped back,
/// and moves it there, zeroed; a run wider than the slot is refused. The
/// flush adds, so a run returning to rows already flushed adds onto them
/// again. [`Self::flush`] drains both slots, the owner's call after the
/// walk; the resident bars stay the owner's to add onto Λ
/// ([`mo_blocks_adjoint_rows`]).
///
/// The source's runs fit a bar slot: each slot is [`streamed_scratch`]'s
/// doubles at one seed, a k-th of them at k seeds, and the rows a
/// [`Streamed`] source hands a gemm, a run of X's or a tile of Y's, are
/// capped at a slot's ([`Streamed::runs_within`]). The pinned host end is
/// shared: k seeds' bars flush through one, in turn.
///
/// ```
/// use fb_core_gpu::budget::PinnedBuf;
/// use fb_mrpt::integrals::{LambdaTarget, StreamedBars};
///
/// fn onto(_: impl LambdaTarget) {}
/// fn walk(bars: &mut StreamedBars<'_, PinnedBuf<f64>>) {
///     onto(&mut *bars);
/// }
/// ```
pub struct StreamedBars<'a, H> {
    counts: Counts,
    resident: [PartMut<'a, f64>; 3],
    slots: [PartMut<'a, f64>; 2],
    held: [Option<Range<usize>>; 2],
    lambda: LambdaRows<'a>,
    frozen: usize,
    host: &'a Cell<Option<H>>,
}

impl<'a, H: HostSliceMut<f64> + DerefMut<Target = [f64]>> StreamedBars<'a, H> {
    /// The bars over the frame `counts` counts: B_aa's, B_ca's and B_va's
    /// whole on gpu0, each its block's layout and [`Counts::lens`]'
    /// length, which the walk adds onto; B_cv's and B_vc's through the two
    /// `slots` and the host end `host`, which other seeds' bars may share
    /// (`Cell::from_mut` of one seed's), onto `lambda`, Λ by its rows over
    /// every orbital, `frozen` of them before the frame.
    #[debug_requires(
        slots.iter().all(|s| s.len() == slots[0].len()),
        "the slots are one length"
    )]
    #[must_use]
    pub fn new(
        counts: Counts,
        [aa, ca, va]: [PartMut<'a, f64>; 3],
        slots: [PartMut<'a, f64>; 2],
        (lambda, frozen): (LambdaRows<'a>, usize),
        host: &'a Cell<Option<H>>,
    ) -> StreamedBars<'a, H> {
        StreamedBars {
            counts,
            resident: [aa, ca, va],
            slots,
            held: [None, None],
            lambda,
            frozen,
            host,
        }
    }

    /// Both slots onto Λ's rows, on `gpu`'s stream, then empty: what the
    /// walk added onto B_cv's and B_vc's bars since their last flush.
    /// Waits for the stream where a slot holds host rows.
    ///
    /// # Errors
    /// `InvalidConfig` for a host end under a slot's run, and a read's
    /// failure.
    pub fn flush(&mut self, gpu: &GpuResources) -> Status {
        self.drain(gpu, 0)?;
        self.drain(gpu, 1)
    }

    /// Slot `k`, B_cv's or B_vc's, added onto Λ's rows, then empty: onto
    /// its device rows on gpu0 by a permute, `1·slot + 1·Λ`, one rounded
    /// add an element as the host's; onto its host rows down through the
    /// host end.
    fn drain(&mut self, gpu: &GpuResources, k: usize) -> Status {
        let Some(rows) = self.held[k].take() else {
            return Ok(());
        };
        let c = self.counts;
        let m = [Mo::Cv, Mo::Vc][k];
        let q = c.aux;
        let [_, ny] = m.extents(&c);
        let len = rows.len() * ny * q;
        if len == 0 {
            return Ok(());
        }
        let _drain = scope!(trace, "bars drain");
        let n_mo = self.frozen + c.core + c.act + c.virt;
        let ([x0, y0], swapped) = m.corner(&c, self.frozen);
        let slot = part(&self.slots[k], 0, len);
        let mut end = self.host.take();
        let got = match swapped {
            false => self.lambda.add_rows(
                gpu,
                (n_mo, q),
                &slot,
                (x0 + rows.start..x0 + rows.end, y0),
                &mut end,
                true,
            ),
            true => add_swapped(
                gpu,
                &mut self.lambda,
                (n_mo, q),
                &slot,
                (rows, ny, [x0, y0]),
                &mut end,
            ),
        };
        self.host.set(end);
        got
    }
}

/// B_vc's slot `slot`, `[x][y][Q]` over its rows `rows` of x and every
/// y of `ny`, added onto Λ (`(m, q)`, `n_mo × n_mo × n_aux`) at B_cv's
/// corner `[x0, y0]` with its pair swapped back, Λ's rows `x0 + y`: onto
/// a device piece's rows by a permute, onto the host's down through
/// `end`.
fn add_swapped<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    lambda: &mut LambdaRows<'_>,
    (m, q): (usize, usize),
    slot: &Part<'_, f64>,
    (rows, ny, [x0, y0]): (Range<usize>, usize, [usize; 2]),
    end: &mut Option<H>,
) -> Status {
    let (nx, row) = (rows.len(), m * q);
    let core = x0..x0 + ny;
    for j in 0..2 {
        let Some((at, mut piece)) = lambda.piece(j, row) else {
            continue;
        };
        let on = meet(&core, &at);
        if on.is_empty() {
            continue;
        }
        let from = Block::of(&[nx, ny, q], &[0, on.start - x0, 0], &[nx, on.len(), q])
            .permuted(&[1, 0, 2]);
        let to = Block::of(
            &[at.len(), m, q],
            &[on.start - at.start, y0 + rows.start, 0],
            &[on.len(), nx, q],
        );
        permute(gpu, 1.0, (slot, &from), 1.0, (&mut piece, &to))?;
    }
    let k = lambda.on_device(row);
    if core.end <= k {
        return Ok(());
    }
    let have = end.as_ref().map_or(0, |e| e.len());
    if have < slot.len() {
        return Err(Error::config(format!(
            "nevpt2 streamed bars: the host end holds {have} doubles, under the slot's {}",
            slot.len()
        )));
    }
    let down = fb_mcscf::home(end, "nevpt2 streamed bars'");
    let down = turn_read!(gpu.stream().download(down, slot)?)?;
    let _scatter = scope!(trace, "scatter");
    let host = lambda.host();
    for (i, x) in rows.enumerate() {
        for y in (k.max(x0) - x0)..ny {
            let (to, from) = (((x0 + y) * m + y0 + x) * q, (i * ny + y) * q);
            for (l, b) in host[to..to + q].iter_mut().zip(&down[from..from + q]) {
                *l += b;
            }
        }
    }
    *end = Some(down);
    Ok(())
}

impl<H: HostSliceMut<f64> + DerefMut<Target = [f64]>> LambdaTarget for StreamedBars<'_, H> {
    fn fits(&self, counts: &Counts) -> bool {
        let lens = counts.lens();
        *counts == self.counts
            && [lens.aa, lens.ca, lens.va]
                .iter()
                .zip(&self.resident)
                .all(|(&len, bar)| bar.len() == len)
            && self.lambda.len() == lambda_len(counts, self.frozen)
    }

    fn seat(
        &mut self,
        counts: &Counts,
        m: Mo,
        [x, y]: [usize; 2],
    ) -> (PartMut<'_, f64>, usize, bool) {
        let [_, ny] = m.extents(counts);
        let line = ny * counts.aux;
        let (bar, x) = match m {
            Mo::Aa => (&mut self.resident[0], x),
            Mo::Ca => (&mut self.resident[1], x),
            Mo::Va => (&mut self.resident[2], x),
            Mo::Cv | Mo::Vc => {
                let k = usize::from(m == Mo::Vc);
                let first = self.held[k].as_ref().map_or(0, |r| r.start);
                (&mut self.slots[k], x - first)
            }
        };
        (from(bar, x * line + y * counts.aux), line, false)
    }

    fn open(&mut self, gpu: &GpuResources, counts: &Counts, m: Mo, rows: Range<usize>) -> Status {
        let k = match m {
            Mo::Cv => 0,
            Mo::Vc => 1,
            _ => return Ok(()),
        };
        if rows.is_empty()
            || self.held[k]
                .as_ref()
                .is_some_and(|h| h.start <= rows.start && rows.end <= h.end)
        {
            return Ok(());
        }
        let [nx, ny] = m.extents(counts);
        let line = ny * counts.aux;
        let room = self.slots[k].len() / line.max(1);
        if rows.len() > room {
            return Err(Error::config(format!(
                "nevpt2 streamed bars: a run of {} rows of {}'s bar is past its slot of {room} \
                 rows, streamed_scratch's under the tile cap ([nevpt2] tile_mib, 256 MiB \
                 unset)",
                rows.len(),
                ["B_cv", "B_vc"][k],
            )));
        }
        self.drain(gpu, k)?;
        let held = if nx <= room {
            0..nx
        } else {
            rows.start..(rows.start + room).min(nx)
        };
        gpu.stream()
            .zero(&mut part_mut(&mut self.slots[k], 0, held.len() * line))?;
        self.held[k] = Some(held);
        Ok(())
    }
}

impl Mo {
    /// Its orbital pair's extents, `[n_x, n_y]`.
    fn extents(self, c: &Counts) -> [usize; 2] {
        match self {
            Mo::Aa => [c.act, c.act],
            Mo::Ca => [c.core, c.act],
            Mo::Va => [c.virt, c.act],
            Mo::Cv => [c.core, c.virt],
            Mo::Vc => [c.virt, c.core],
        }
    }

    /// Its corner of Λ over `frozen` frozen orbitals, `[first, second]`,
    /// and whether the pair lies there swapped: B_vc's is B_cv's.
    fn corner(self, c: &Counts, frozen: usize) -> ([usize; 2], bool) {
        let (core, act, virt) = (frozen, frozen + c.core, frozen + c.core + c.act);
        match self {
            Mo::Aa => ([act, act], false),
            Mo::Ca => ([core, act], false),
            Mo::Va => ([virt, act], false),
            Mo::Cv => ([core, virt], false),
            Mo::Vc => ([core, virt], true),
        }
    }
}

/// Λ's length in doubles over `frozen` frozen orbitals: `n_aux n_mo²`.
fn lambda_len(c: &Counts, frozen: usize) -> usize {
    c.aux * (frozen + c.core + c.act + c.virt).pow(2)
}

/// The external two-electron blocks of the eight classes, each in the
/// physicist layout PySCF's `Sxxx` takes from its `eris`; the module's
/// slab table has each one's operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtBlock {
    /// `[r, a, b, c] = (rb|ac)`, v a a a, batched over r.
    Sr,
    /// `[t, u, i, v] = (it|uv)`, a a c a, batched over i.
    Si,
    /// `[i, a, j, b] = (ia|jb)`, c v c v, batched over i.
    Sijrs,
    /// `[r, p, j, i] = (rj|ip)`, v a c c, batched over r.
    Sijr,
    /// `[x, y, i, t] = (xi|yt)`, v v c a, batched over x.
    Srsi,
    /// Srsi again, batched over y: `[y, x, i, t] = (xt|yi)`.
    SrsiT,
    /// `[r, s, t, u] = (rt|su)`, v v a a, batched over r.
    Srs,
    /// `[t, u, i, j] = (it|ju)`, a a c c, batched over i.
    Sij,
    /// `[r, t, i, u] = (ri|tu)`, v a c a, batched over r.
    Sir1,
    /// `[r, u, t, i] = (rt|iu)`, v a a c, batched over r.
    Sir2,
}

impl ExtBlock {
    /// Every block, in the table's order.
    pub const ALL: [ExtBlock; 10] = [
        ExtBlock::Sr,
        ExtBlock::Si,
        ExtBlock::Sijrs,
        ExtBlock::Sijr,
        ExtBlock::Srsi,
        ExtBlock::SrsiT,
        ExtBlock::Srs,
        ExtBlock::Sij,
        ExtBlock::Sir1,
        ExtBlock::Sir2,
    ];

    /// The table's X and Y.
    fn pair(self) -> [Mo; 2] {
        match self {
            ExtBlock::Sr => [Mo::Va, Mo::Aa],
            ExtBlock::Si => [Mo::Ca, Mo::Aa],
            ExtBlock::Sijrs => [Mo::Cv, Mo::Cv],
            ExtBlock::Sijr => [Mo::Vc, Mo::Ca],
            ExtBlock::Srsi => [Mo::Vc, Mo::Va],
            ExtBlock::SrsiT => [Mo::Va, Mo::Vc],
            ExtBlock::Srs => [Mo::Va, Mo::Va],
            ExtBlock::Sij => [Mo::Ca, Mo::Ca],
            ExtBlock::Sir1 => [Mo::Vc, Mo::Aa],
            ExtBlock::Sir2 => [Mo::Va, Mo::Ca],
        }
    }

    /// The table's axes: slab axis `k` is `C`'s axis `axes[k]`.
    fn axes(self) -> [usize; 4] {
        match self {
            ExtBlock::Sijrs => [0, 1, 2, 3],
            ExtBlock::Si => [1, 2, 0, 3],
            ExtBlock::Sijr | ExtBlock::Sir2 => [0, 3, 1, 2],
            ExtBlock::SrsiT => [2, 0, 3, 1],
            ExtBlock::Sij => [1, 3, 0, 2],
            ExtBlock::Sr | ExtBlock::Srsi | ExtBlock::Srs | ExtBlock::Sir1 => [0, 2, 1, 3],
        }
    }

    /// The slab axis a batch restricts: `C`'s first, the first orbital of
    /// X's pair. 0, but Si's and Sij's 2 and SrsiT's 1.
    ///
    /// ```
    /// use fb_mrpt::integrals::ExtBlock;
    ///
    /// assert_eq!(ExtBlock::Sr.batch_axis(), 0);
    /// assert_eq!(ExtBlock::SrsiT.batch_axis(), 1);
    /// assert_eq!(ExtBlock::Sij.batch_axis(), 2);
    /// ```
    #[must_use]
    pub fn batch_axis(self) -> usize {
        let axes = self.axes();
        (0..4).find(|&k| axes[k] == 0).unwrap_or(0)
    }

    /// The whole block's extents, in its physicist order; a slab's are the
    /// same with its [`Self::batch_axis`] the batch's length.
    ///
    /// ```
    /// use fb_mrpt::integrals::{Counts, ExtBlock};
    ///
    /// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
    /// assert_eq!(ExtBlock::Sijr.shape(&counts), [4, 3, 2, 2]);
    /// assert_eq!(ExtBlock::SrsiT.shape(&counts), ExtBlock::Srsi.shape(&counts));
    /// ```
    #[must_use]
    pub fn shape(self, counts: &Counts) -> [usize; 4] {
        let c = self.c_dims(counts, None);
        self.axes().map(|k| c[k])
    }

    /// The doubles of scratch [`slab`] takes over a batch of `width`: `C`,
    /// the slab's own count, but none for Sijrs, whose gemm writes the
    /// slab.
    ///
    /// ```
    /// use fb_mrpt::integrals::{Counts, ExtBlock};
    ///
    /// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
    /// assert_eq!(ExtBlock::Sr.scratch(&counts, 2), 2 * 3 * 3 * 3);
    /// assert_eq!(ExtBlock::Sijrs.scratch(&counts, 2), 0);
    /// ```
    #[must_use]
    pub fn scratch(self, counts: &Counts, width: usize) -> usize {
        if self.axes() == IDENTITY {
            return 0;
        }
        self.c_dims(counts, Some(width)).iter().product()
    }

    /// `C`'s extents `[n_b, n_y, n_z, n_w]`, `n_b` X's whole first extent
    /// or `width`.
    fn c_dims(self, counts: &Counts, width: Option<usize>) -> [usize; 4] {
        let [x, y] = self.pair().map(|m| m.extents(counts));
        [width.unwrap_or(x[0]), x[1], y[0], y[1]]
    }
}

/// The identity's axes: `C` is the slab.
const IDENTITY: [usize; 4] = [0, 1, 2, 3];

/// The doubles of scratch [`h2e`] takes: its gemm's product, `n_act⁴`.
#[must_use]
pub fn h2e_scratch(n_act: usize) -> usize {
    n_act.pow(4)
}

/// Returns the `(device, host)` doubles of scratch [`mo_blocks`] takes
/// beside the blocks.
///
/// On gpu0 the active orbitals' transform against every orbital, `n_aux
/// n_act (n_core + n_act + n_virt)`, which the active blocks are permuted
/// out of; pinned, the larger of its and the core × virtual transform's
/// slab, which `EriManager::transform` leaves on the host.
#[must_use]
pub fn mo_blocks_scratch(counts: &Counts) -> (usize, usize) {
    let all = counts.aux * counts.act * (counts.core + counts.act + counts.virt);
    (all, all.max(counts.lens().cv))
}

/// Returns the `(device, pinned)` bytes of the ERI buffer [`mo_blocks`]'s
/// two transforms take at aux batches of one row.
///
/// They are the larger of each of `EriManager::transform_least`'s, what
/// the caller's plan hands `EriManager::new` as its `least`.
#[must_use]
pub fn mo_blocks_least(dims: &EriDims, counts: &Counts) -> (usize, usize) {
    let all = counts.core + counts.act + counts.virt;
    let a = EriManager::transform_least(dims, (counts.act, all));
    let b = EriManager::transform_least(dims, (counts.core.max(1), counts.virt.max(1)));
    (a.0.max(b.0), a.1.max(b.1))
}

/// Builds the five MO blocks of the manager's B over the orbitals `c` into
/// `out`, on gpu0.
///
/// It runs two `EriManager::transform`s, the active orbitals against every
/// orbital and the core against the virtuals, each left in the host end
/// `host` and uploaded, the first into `scratch`, out of which B_aa, B_ca
/// and B_va are permuted, the second into B_cv, which is permuted into
/// B_vc.
///
/// **B_cv and B_vc empty in `out`** leave B_cv on the host end alone,
/// its first [`Counts::lens`]' `cv` doubles, `[i][a][Q]`, for a
/// [`Streamed`] source to read; B_vc is the same doubles read with its
/// pair swapped ([`HostBlock`]).
///
/// `c` is `n_ao × (n_core + n_act + n_virt)`, column-major on gpu0: the
/// correlated orbitals alone, a frozen core's columns left out by the
/// caller, then the core, the active and the virtual ones in order. It
/// takes no lock: the manager's and the GPUs' come in `held`, as for
/// `EriManager::transform`, and waits on each upload before the host end
/// is reused. `host` and `scratch` are laid out by [`mo_blocks_scratch`].
///
/// # Errors
/// `EriManager::transform`'s: a launch's, a copy's or the library's
/// failure, and `Unsupported` when the ERI buffer holds no batch of one
/// row (the manager was not made at [`mo_blocks_least`]); and a permute's
/// failure.
///
/// # Panics
/// `EriManager::transform`'s: the manager's state held elsewhere. If
/// `host` is not home: an earlier upload failed and took it.
#[debug_requires(le!(1, counts.act), "an active orbital")]
#[debug_requires(eq!(counts.aux, dims.n_aux), "the counts are the manager's")]
#[debug_requires(
    eq!(c.len(), dims.n_ao * (counts.core + counts.act + counts.virt)),
    "C is n_ao × (n_core + n_act + n_virt)"
)]
#[debug_requires(
    le!(mo_blocks_scratch(counts).0, scratch.len())
        && host.as_ref().is_none_or(|h| mo_blocks_scratch(counts).1 <= h.len()),
    "the scratch and the host end hold mo_blocks_scratch's doubles"
)]
#[debug_requires(
    out.aa.len() == counts.lens().aa
        && out.ca.len() == counts.lens().ca
        && out.va.len() == counts.lens().va
        && ((out.cv.len() == counts.lens().cv && out.vc.len() == counts.lens().vc)
            || (out.cv.is_empty() && out.vc.is_empty())),
    "the blocks are Counts::lens' lengths, B_cv's and B_vc's or empty"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the manager's call and the module's three tenants"
)]
#[track_caller]
pub fn mo_blocks(
    manager: &EriManager,
    (dims, basis): (&EriDims, &BasisSet),
    held: &mut Held<'_>,
    c: Part<'_, f64>,
    counts: &Counts,
    host: &mut Option<PinnedScratch<'_, f64>>,
    scratch: &mut impl DeviceSliceMut<f64>,
    out: &mut MoBlocks<impl DeviceSliceMut<f64>>,
) -> Status {
    let (n, q) = (dims.n_ao, counts.aux);
    let (nc, na, nv) = (counts.core, counts.act, counts.virt);
    let m = nc + na + nv;

    // The active orbitals against every one: T[t][p][Q].
    let len = q * na * m;
    transform_up(
        manager,
        (dims, basis),
        held,
        (part(&c, n * nc, n * na), na),
        (part(&c, 0, n * m), m),
        host,
        &mut part_mut(scratch, 0, len),
    )?;
    let gpu = held.gpu(GPU0);
    let t = part(scratch, 0, len);
    let whole = [na, m, q];
    // B_aa[t][u] = T[t][n_c + u]; B_ca[i][t] = T[t][i]; B_va[r][t] =
    // T[t][n_c + n_a + r].
    for (at, cols, axes, to) in [
        (0, nc, [1, 0, 2], &mut out.ca),
        (nc, na, [0, 1, 2], &mut out.aa),
        (nc + na, nv, [1, 0, 2], &mut out.va),
    ] {
        let from = Block::of(&whole, &[0, at, 0], &[na, cols, q]).permuted(&axes);
        let target = Block::whole(from.dims());
        permute(gpu, 1.0, (&t, &from), 0.0, (to, &target))?;
    }

    // The core against the virtuals, B_cv itself, and B_vc its pair
    // swapped; or B_cv left on the host end.
    if nc > 0 && nv > 0 && out.cv.is_empty() {
        let mut end = fb_mcscf::home(host, "transform's");
        let left = (part(&c, 0, n * nc), nc);
        let right = (part(&c, n * (nc + na), n * nv), nv);
        let len = counts.lens().cv;
        let done = manager.transform(dims, basis, held, left, right, (None, &mut end[..len]));
        *host = Some(end);
        return done.map(|_| ());
    }
    if nc > 0 && nv > 0 {
        transform_up(
            manager,
            (dims, basis),
            held,
            (part(&c, 0, n * nc), nc),
            (part(&c, n * (nc + na), n * nv), nv),
            host,
            &mut out.cv,
        )?;
        let gpu = held.gpu(GPU0);
        let from = Block::whole(&[nc, nv, q]).permuted(&[1, 0, 2]);
        permute(
            gpu,
            1.0,
            (&out.cv, &from),
            0.0,
            (&mut out.vc, &Block::whole(&[nv, nc, q])),
        )?;
    }
    Ok(())
}

/// `EriManager::transform` of `left` against `right` into the host end,
/// then up into `to`, its whole length, waited on so the host end comes
/// home.
#[track_caller]
fn transform_up(
    manager: &EriManager,
    (dims, basis): (&EriDims, &BasisSet),
    held: &mut Held<'_>,
    left: (Part<'_, f64>, usize),
    right: (Part<'_, f64>, usize),
    host: &mut Option<PinnedScratch<'_, f64>>,
    to: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let mut end = fb_mcscf::home(host, "transform's");
    let len = to.len();
    manager.transform(dims, basis, held, left, right, (None, &mut end[..len]))?;
    let gpu = held.gpu(GPU0);
    *host = Some(turn_read!(gpu.stream().upload(to, end)?)?);
    Ok(())
}

/// Builds the active integrals `h2e[t, u, v, w] = (tv|uw)`, physicist,
/// `n_act⁴` doubles row-major, into the head of `out` on `gpu`'s stream.
///
/// It is one gemm over B_aa × B_aa into `scratch`, [`h2e_scratch`]'s
/// doubles, and a permute. Enqueue-only.
///
/// # Errors
/// `InvalidConfig` past the BLAS's 32-bit dispatch (the module's
/// "Limits"), before anything is enqueued; the gemm's or the permute's
/// failure.
#[debug_requires(blocks.fits(counts, Mo::Aa), "B_aa is n_act² n_aux")]
#[debug_requires(le!(h2e_scratch(counts.act), out.len()), "out holds n_act⁴")]
#[debug_requires(
    le!(h2e_scratch(counts.act), scratch.len()),
    "the scratch holds h2e_scratch's doubles"
)]
#[track_caller]
pub fn h2e(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    out: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let operands = ([Mo::Aa, Mo::Aa], [0, 2, 1, 3]);
    build(gpu, counts, blocks, operands, 0..counts.act, out, scratch)
}

/// Builds the slab of `block` over `range` of its [`ExtBlock::batch_axis`]
/// into the head of `out`, on `gpu`'s stream.
///
/// The slab is `C[x, y, z, w] = Σ_Q X_Q,xy Y_Q,zw` over `x` in `range`,
/// one gemm into `scratch` ([`ExtBlock::scratch`]'s doubles at
/// `range.len()`), then a permute into the slab, its [`ExtBlock::shape`]
/// with the batch axis `range.len()` long, row-major (none for Sijrs,
/// which the gemm writes). An empty slab enqueues nothing. Enqueue-only.
///
/// # Errors
/// `InvalidConfig` past the BLAS's 32-bit dispatch (the module's
/// "Limits"), before anything is enqueued; the gemm's or the permute's
/// failure.
#[debug_requires(
    le!(range.start, range.end) && le!(range.end, block.shape(counts)[block.batch_axis()]),
    "the batch lies in the block's batch axis"
)]
#[debug_requires(
    le!(block.scratch(counts, range.len()), scratch.len()),
    "the scratch holds ExtBlock::scratch's doubles"
)]
#[debug_requires(
    le!(
        block.c_dims(counts, Some(range.len())).iter().product::<usize>(),
        out.len()
    ),
    "out holds the slab"
)]
#[debug_requires(
    block.pair().iter().all(|&m| blocks.fits(counts, m)),
    "X and Y are laid out over the counts"
)]
#[track_caller]
pub fn slab(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    block: ExtBlock,
    range: Range<usize>,
    out: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    // A row a build, so a walk's rows count the slabs it formed.
    let _slab = scope!(trace, "slab");
    build(
        gpu,
        counts,
        blocks,
        (block.pair(), block.axes()),
        range,
        out,
        scratch,
    )
}

/// The one gemm and the permute of [`slab`] and [`h2e`], over X and Y
/// and the axes, `x` in `range`.
#[track_caller]
fn build(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    ([x, y], axes): ([Mo; 2], [usize; 4]),
    range: Range<usize>,
    out: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let q = counts.aux;
    let [_, ny] = x.extents(counts);
    let [nz, nw] = y.extents(counts);
    let nb = range.len();
    let (rows, cols) = (nb * ny, nz * nw);
    let len = rows * cols;
    if len == 0 {
        return Ok(());
    }
    // Not `blas_extent`, whose refusal is `Unsupported`.
    let dispatch = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "nevpt2 slab: its gemm's {what} {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let (m, k) = (dispatch("n_z n_w", cols)?, dispatch("aux count", q)?);
    dispatch("n_b n_y", rows)?;
    let identity = axes == IDENTITY;
    if q == 0 {
        // No fitting function: the slab is zero, which a gemm of inner
        // extent 0 is not promised to write on both backends.
        return gpu.stream().zero(&mut part_mut(out, 0, len));
    }
    {
        // Row-major C[(x, y)][(z, w)] is column-major Cᵀ = Yᵀ X_b, each
        // operand's aux column as it lies; a run of X's rows and a tile of
        // Y's is the block of Cᵀ's rows and columns they span, at C's
        // leading dimension.
        let mut product = if identity {
            part_mut(out, 0, len)
        } else {
            part_mut(scratch, 0, len)
        };
        let ld = k.max(1);
        for (xr, zr) in tiles(blocks, counts, (x, y), &range, nz) {
            let tm = dispatch("n_z n_w", zr.len() * nw)?;
            let tn = dispatch("n_b n_y", xr.len() * ny)?;
            let at = (xr.start - range.start) * ny * cols + zr.start * nw;
            blocks.operands(gpu, counts, (x, xr), (y, zr), |x_b, y_t| {
                gpu.gemm(
                    OP_T,
                    OP_N,
                    tm,
                    tn,
                    k,
                    1.0,
                    &y_t,
                    ld,
                    &x_b,
                    ld,
                    0.0,
                    &mut from(&mut product, at),
                    m.max(1),
                )
            })?;
        }
    }
    if identity {
        return Ok(());
    }
    let c_dims = [nb, ny, nz, nw];
    let from = Block::whole(&c_dims).permuted(&axes);
    let to = Block::whole(from.dims());
    permute(gpu, 1.0, (&part(scratch, 0, len), &from), 0.0, (out, &to))
}

/// Adds onto Λ the adjoint of [`h2e`] at `blocks`' B_aa for the bar `bar`
/// on `h2e`, `n_act⁴` row-major, on `gpu`'s stream.
///
/// It is the bar permuted back into `scratch` ([`h2e_scratch`]'s doubles),
/// and two gemms onto B_aa's corner of Λ (the module's "The adjoints"), or
/// onto B_aa's bar: `lambda` is the [`LambdaTarget`], the whole Λ and the
/// frozen orbitals before the correlated frame `counts` counts, so the
/// frame's Λ lands at the whole one's corner, or the block bars.
/// Enqueue-only.
///
/// # Errors
/// `InvalidConfig` past the BLAS's 32-bit dispatch (the module's
/// "Limits"), before anything is enqueued; a gemm's or the permute's
/// failure.
#[debug_requires(blocks.fits(counts, Mo::Aa), "B_aa is n_act² n_aux")]
#[debug_requires(le!(h2e_scratch(counts.act), bar.len()), "the bar holds n_act⁴")]
#[debug_requires(
    le!(h2e_scratch(counts.act), scratch.len()),
    "the scratch holds h2e_scratch's doubles"
)]
#[debug_requires(
    lambda.fits(counts),
    "Λ is n_aux n_mo² over every orbital, or each bar Counts::lens' length"
)]
#[track_caller]
pub fn h2e_adjoint(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    bar: &impl DeviceSlice<f64>,
    lambda: impl LambdaTarget,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let operands = ([Mo::Aa, Mo::Aa], [0, 2, 1, 3]);
    reverse(
        gpu,
        counts,
        blocks,
        operands,
        0..counts.act,
        bar,
        lambda,
        scratch,
    )
}

/// Adds onto Λ the adjoint of [`slab`] at `blocks`' B for the bar `bar` on
/// `block` over `range` of its batch axis, on `gpu`'s stream.
///
/// The bar is in the slab's layout. It is the bar permuted back into
/// `scratch` ([`ExtBlock::scratch`]'s doubles at `range.len()`; none for
/// Sijrs), and two gemms onto X's and Y's corners of Λ, both terms of the
/// quadratic slab (the module's "The adjoints"), or onto their bars:
/// `lambda` is the [`LambdaTarget`], the whole Λ and the frozen orbitals
/// before the correlated frame `counts` counts, or the block bars. An
/// empty slab or `n_aux = 0` adds nothing. Enqueue-only.
///
/// # Errors
/// `InvalidConfig` past the BLAS's 32-bit dispatch (the module's
/// "Limits"), before anything is enqueued; a gemm's or the permute's
/// failure.
#[debug_requires(
    le!(range.start, range.end) && le!(range.end, block.shape(counts)[block.batch_axis()]),
    "the batch lies in the block's batch axis"
)]
#[debug_requires(
    le!(block.scratch(counts, range.len()), scratch.len()),
    "the scratch holds ExtBlock::scratch's doubles"
)]
#[debug_requires(
    le!(
        block.c_dims(counts, Some(range.len())).iter().product::<usize>(),
        bar.len()
    ),
    "the bar holds the slab"
)]
#[debug_requires(
    block
        .pair()
        .iter()
        .chain(&[Mo::Cv])
        .all(|&m| blocks.fits(counts, m)),
    "X, Y and B_cv are laid out over the counts"
)]
#[debug_requires(
    lambda.fits(counts),
    "Λ is n_aux n_mo² over every orbital, or each bar Counts::lens' length"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "slab's, and the bar and Λ in place of its output"
)]
#[track_caller]
pub fn slab_adjoint(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    block: ExtBlock,
    range: Range<usize>,
    bar: &impl DeviceSlice<f64>,
    lambda: impl LambdaTarget,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    reverse(
        gpu,
        counts,
        blocks,
        (block.pair(), block.axes()),
        range,
        bar,
        lambda,
        scratch,
    )
}

/// The two gemms of [`slab_adjoint`] and [`h2e_adjoint`], over X and Y and
/// the axes, `x` in `range`.
#[expect(clippy::too_many_arguments, reason = "slab_adjoint's")]
#[track_caller]
#[expect(
    clippy::too_many_lines,
    reason = "the extents the two gemms trust, then the one loop nest that calls them"
)]
fn reverse(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    ([x, y], axes): ([Mo; 2], [usize; 4]),
    range: Range<usize>,
    bar: &impl DeviceSlice<f64>,
    mut lambda: impl LambdaTarget,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    // Y = B_vc is B_cv with C's last two axes swapped: slab axis k is then
    // the swapped C's axis SWAP[axes[k]].
    const SWAP: [usize; 4] = [0, 1, 3, 2];
    let (y, axes) = if y == Mo::Vc {
        (Mo::Cv, axes.map(|a| SWAP[a]))
    } else {
        (y, axes)
    };
    let q = counts.aux;
    let [_, ny] = x.extents(counts);
    let [nz, nw] = y.extents(counts);
    let nb = range.len();
    let (rows, cols) = (nb * ny, nz * nw);
    if rows * cols == 0 || q == 0 {
        return Ok(());
    }
    // Not `blas_extent`, whose refusal is `Unsupported`.
    let dispatch = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "nevpt2 slab adjoint: its gemms' {what} {extent} is past the BLAS's 32-bit \
                 dispatch"
            ))
        })
    };
    let past = |_| Error::config("nevpt2 slab adjoint: Λ's row stride is past the gemms' i64");
    let stride = |line: usize| i64::try_from(line).map_err(past);
    // Every gemm extent and leading dimension; the batch strides are i64.
    let (q32, cols32) = (dispatch("aux count", q)?, dispatch("n_z n_w", cols)?);
    dispatch("n_b n_y", rows)?;
    dispatch("n_b", nb)?;
    dispatch("n_z", nz)?;
    let (ny32, nw32) = (dispatch("n_y", ny)?, dispatch("n_w", nw)?);
    let run = ny * cols;
    let run32 = dispatch("n_y n_z n_w", run)?;

    // C̄, C's layout [n_b][n_y][n_z][n_w]: the bar, or permuted back.
    let c_dims = [nb, ny, nz, nw];
    if axes != IDENTITY {
        let mut inverse = [0; 4];
        for (k, &a) in axes.iter().enumerate() {
            inverse[a] = k;
        }
        let from = Block::whole(&axes.map(|a| c_dims[a])).permuted(&inverse);
        let to = Block::whole(&c_dims);
        permute(gpu, 1.0, (bar, &from), 0.0, (scratch, &to))?;
    }
    let c_bar = if axes == IDENTITY {
        part(bar, 0, rows * cols)
    } else {
        part(scratch, 0, rows * cols)
    };

    // Over each run of X's rows and tile of Y's (Y's whole where it is
    // resident): C̄'s block there, at C̄'s leading dimension, from `at`.
    for (xr, zr) in tiles(blocks, counts, (x, y), &range, nz) {
        let at = (xr.start - range.start) * run + zr.start * nw;
        let tx = dispatch("n_b", xr.len())?;
        let txy = dispatch("n_b n_y", xr.len() * ny)?;
        let tk = dispatch("n_z n_w", zr.len() * nw)?;
        let tz = dispatch("n_z", zr.len())?;
        let c_t = part(&c_bar, at, c_bar.len() - at);
        blocks.operands(gpu, counts, (x, xr.clone()), (y, zr.clone()), |x_b, y_t| {
            // X̄_b += C̄ Y: each (x, y) row of C̄ against Y's rows. A stride
            // between the target's rows is under its length, a slice's.
            lambda.open(gpu, counts, x, xr.clone())?;
            let (mut onto, line, swapped) = lambda.seat(counts, x, [xr.start, 0]);
            let line = stride(line)?;
            if swapped {
                // B_vc's (r, i) lies at B_cv's (i, r): over i, the run's
                // r a run of rows n_aux apart.
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    q32,
                    tx,
                    tk,
                    1.0,
                    &y_t,
                    q32,
                    0,
                    &c_t,
                    run32,
                    i64::from(cols32),
                    1.0,
                    &mut onto,
                    q32,
                    line,
                    ny32,
                )?;
            } else {
                // Over x, its y a run of rows n_aux apart.
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    q32,
                    ny32,
                    tk,
                    1.0,
                    &y_t,
                    q32,
                    0,
                    &c_t,
                    cols32,
                    i64::from(run32),
                    1.0,
                    &mut onto,
                    q32,
                    line,
                    tx,
                )?;
            }

            // Ȳ += C̄ᵀ X_b, over z, its w a run of rows n_aux apart. Y is
            // never B_vc here, so never swapped.
            lambda.open(gpu, counts, y, zr.clone())?;
            let (mut onto, line, _) = lambda.seat(counts, y, [zr.start, 0]);
            let line = stride(line)?;
            gpu.gemm_strided_batched(
                OP_N,
                OP_T,
                q32,
                nw32,
                txy,
                1.0,
                &x_b,
                q32,
                0,
                &c_t,
                cols32,
                i64::from(nw32),
                1.0,
                &mut onto,
                q32,
                line,
                tz,
            )
        })?;
    }
    Ok(())
}

/// Every run of X's rows in `range` and tile of Y's `n_z` rows that one
/// [`BlockSource::operands`] call takes, the runs outer: one pair where
/// both are resident or their staging holds them whole.
fn tiles(
    blocks: &impl BlockSource,
    counts: &Counts,
    (x, y): (Mo, Mo),
    range: &Range<usize>,
    nz: usize,
) -> Vec<(Range<usize>, Range<usize>)> {
    let cut = |r: Range<usize>, w: usize| chunk_ranges(r, w.max(1));
    cut(range.clone(), blocks.run(counts, x))
        .flat_map(|xr| cut(0..nz, blocks.run(counts, y)).map(move |zr| (xr.clone(), zr)))
        .collect()
}

/// `slice` from `offset` on.
fn from(slice: &mut impl DeviceSliceMut<f64>, offset: usize) -> PartMut<'_, f64> {
    let len = slice.len();
    part_mut(slice, offset, len - offset)
}

/// Adds onto Λ the adjoint of the blocks' maps from B (the module's "The
/// adjoints"), on `gpu`'s stream.
///
/// `bars` is the five blocks' bars, each its block's layout or empty,
/// B_vc's onto B_cv's corner with its pair swapped back; `cc` B_cc's bar
/// `[i][j][Q]` over the whole core, the frozen one's first, onto Λ's
/// core–core corner; and `vv_diagonal` the bar on B_vv's diagonal,
/// `[a][Q]`, onto Λ's. `lambda` is Λ and the frozen orbitals before the
/// correlated frame `counts` counts, so the five blocks land at the
/// frame's corners. An empty bar adds nothing. Enqueue-only. It is
/// [`mo_blocks_adjoint_rows`] over every row.
///
/// # Errors
/// A permute's failure.
#[debug_requires(
    [Mo::Aa, Mo::Ca, Mo::Va, Mo::Cv, Mo::Vc]
        .iter()
        .all(|&m| [0, *counts.lens().get(m)].contains(&bars.get(m).len())),
    "each block's bar is Counts::lens' length or empty"
)]
#[debug_requires(
    [0, counts.aux * (frozen + counts.core).pow(2)].contains(&cc.len()),
    "B_cc's bar is n_aux (n_f + n_core)² or empty"
)]
#[debug_requires(
    [0, counts.aux * counts.virt].contains(&vv_diagonal.len()),
    "B_vv's diagonal's bar is n_aux n_virt or empty"
)]
#[debug_requires(
    eq!(lambda.len(), lambda_len(counts, frozen)),
    "Λ is n_aux n_mo² over every orbital"
)]
#[track_caller]
pub fn mo_blocks_adjoint(
    gpu: &GpuResources,
    counts: &Counts,
    bars: &MoBlocks<impl DeviceSlice<f64>>,
    cc: &impl DeviceSlice<f64>,
    vv_diagonal: &impl DeviceSlice<f64>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
) -> Status {
    let n_mo = frozen + counts.core + counts.act + counts.virt;
    mo_blocks_adjoint_rows(
        gpu,
        counts,
        bars,
        cc,
        vv_diagonal,
        (lambda, frozen),
        0..n_mo,
    )
}

/// Runs [`mo_blocks_adjoint`] over the run `run` of Λ's rows alone.
///
/// It is what of the bars falls in Λ's rows `p` in `run`, absolute over
/// every orbital, added onto `rows`, those rows of Λ, `[p −
/// run.start][q][Q]` over every `q`. So Λ is formed a run of rows at a
/// time, from the block bars a walk added onto ([`LambdaTarget`]), and
/// runs that tile every row add each element what the whole call adds. An
/// empty run adds nothing. Enqueue-only.
///
/// # Errors
/// A permute's failure.
#[debug_requires(
    [Mo::Aa, Mo::Ca, Mo::Va, Mo::Cv, Mo::Vc]
        .iter()
        .all(|&m| [0, *counts.lens().get(m)].contains(&bars.get(m).len())),
    "each block's bar is Counts::lens' length or empty"
)]
#[debug_requires(
    [0, counts.aux * (frozen + counts.core).pow(2)].contains(&cc.len()),
    "B_cc's bar is n_aux (n_f + n_core)² or empty"
)]
#[debug_requires(
    [0, counts.aux * counts.virt].contains(&vv_diagonal.len()),
    "B_vv's diagonal's bar is n_aux n_virt or empty"
)]
#[debug_requires(
    le!(run.start, run.end) && le!(run.end, frozen + counts.core + counts.act + counts.virt),
    "the run lies in Λ's rows"
)]
#[debug_requires(
    eq!(rows.len(), run.len() * (frozen + counts.core + counts.act + counts.virt) * counts.aux),
    "the rows are n_mo n_aux each"
)]
#[track_caller]
pub fn mo_blocks_adjoint_rows(
    gpu: &GpuResources,
    counts: &Counts,
    bars: &MoBlocks<impl DeviceSlice<f64>>,
    cc: &impl DeviceSlice<f64>,
    vv_diagonal: &impl DeviceSlice<f64>,
    (rows, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    run: Range<usize>,
) -> Status {
    let q = counts.aux;
    let n_mo = frozen + counts.core + counts.act + counts.virt;
    let whole = [run.len(), n_mo, q];
    // The rows [x0, x0 + nx) of a bar at Λ's rows x0 on, as they meet the
    // run: the bar's first row and Λ's, and how many.
    let meet = |x0: usize, nx: usize| {
        let (a, b) = (x0.max(run.start), (x0 + nx).min(run.end));
        (a < b).then(|| (a - x0, a - run.start, b - a))
    };
    for m in [Mo::Aa, Mo::Ca, Mo::Va, Mo::Cv, Mo::Vc] {
        let bar = bars.get(m);
        if bar.is_empty() {
            continue;
        }
        let [nx, ny] = m.extents(counts);
        let ([x0, y0], swapped) = m.corner(counts, frozen);
        // B_vc's rows of Λ are its second orbital's.
        let (along, across) = if swapped { (ny, nx) } else { (nx, ny) };
        let Some((first, at, n)) = meet(x0, along) else {
            continue;
        };
        let from = if swapped {
            Block::of(&[nx, ny, q], &[0, first, 0], &[nx, n, q]).permuted(&[1, 0, 2])
        } else {
            Block::of(&[nx, ny, q], &[first, 0, 0], &[n, ny, q])
        };
        let to = Block::of(&whole, &[at, y0, 0], &[n, across, q]);
        permute(gpu, 1.0, (bar, &from), 1.0, (&mut *rows, &to))?;
    }
    let n = frozen + counts.core;
    if !cc.is_empty()
        && let Some((first, at, len)) = meet(0, n)
    {
        let from = Block::of(&[n, n, q], &[first, 0, 0], &[len, n, q]);
        let to = Block::of(&whole, &[at, 0, 0], &[len, n, q]);
        permute(gpu, 1.0, (cc, &from), 1.0, (&mut *rows, &to))?;
    }
    let nv = counts.virt;
    if !vv_diagonal.is_empty()
        && let Some((first, at, len)) = meet(n_mo - nv, nv)
    {
        // B_Q,aa at Q + n_aux (n_mo (a − p0) + a) of the rows: a row of
        // n_aux every n_mo + 1 of theirs, from n_aux p0 on.
        let shift = run.start * q;
        let span = rows.len() - shift;
        let to = Block::of(&[run.len(), (n_mo + 1) * q], &[at, 0], &[len, q]);
        permute(
            gpu,
            1.0,
            (vv_diagonal, &Block::of(&[nv, q], &[first, 0], &[len, q])),
            1.0,
            (&mut part_mut(rows, shift, span), &to),
        )?;
    }
    Ok(())
}

//! The orbital-block transform across every GPU: its layout, its batch
//! width and [`EriManager::transform`], B's rows carried into a left and a
//! right block of orbital columns and left in the caller's host slab. A
//! sibling of the gradient pass's first pass (`gradient.rs`), the same walk
//! over B's rows: every GPU over its share, its resident rows gathered
//! where they lie and the rest streamed from B's host copy.

use std::ops::Range;
use std::sync::PoisonError;

use contracts::requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::chunk_ranges;
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceBuf, DeviceTenant, LockId, ManagerId, PinnedTenant, widest_in};
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, OP_N, OP_T, Part, PartMut, Pending, blas_extent, part,
    part_mut,
};
use fb_core_gpu::flow::{Held, fan_out};
use fb_core_gpu::scope;
use fb_integrals_sys::{GatherTables, gather_tables, packed_gather};

use super::fragments::broadcast;
use super::lambda::Share;
use super::layout::Regions;
use super::manager::GpuState;
use super::pass::pair_columns;
use super::{EriDims, EriManager, GPU0};

/// The ERI buffer and its staging during a transform, at aux batches of at
/// most `rows` rows: the gather weights (the J/K call's first region,
/// written by the build), the gather tables, one batch's packed rows, its
/// squares, its half-transform `B_Q C_left`, its block, and a GPU's copies
/// of the two blocks of orbitals (read by a GPU past gpu0); pinned, the
/// tables, the packed rows on their way up, the block on its way down, and
/// gpu0's host end of the copies.
struct TransformLayout {
    r: Regions,
    p: Regions,
    weights: usize,
    tables: usize,
    staging: usize,
    squares: usize,
    half: usize,
    out: usize,
    left: usize,
    right: usize,
    h_tables: usize,
    h_packed: usize,
    h_out: usize,
    h_copy: usize,
}

/// The layout at `rows`, for blocks of `n_left` and `n_right` orbitals: the
/// same on any number of GPUs, the copies' room always there.
fn transform_layout(
    d: &EriDims,
    rows: usize,
    (n_left, n_right): (usize, usize),
) -> TransformLayout {
    let (n, n_col) = (d.n_ao, d.n_col);
    let (mut r, mut p) = (Regions::default(), Regions::default());
    TransformLayout {
        weights: r.add::<f64>(n_col),
        tables: r.add::<i32>(2 * n_col),
        staging: r.add::<f64>(rows * n_col),
        squares: r.add::<f64>(rows * n * n),
        half: r.add::<f64>(rows * n * n_left),
        out: r.add::<f64>(rows * n_left * n_right),
        left: r.add::<f64>(n * n_left),
        right: r.add::<f64>(n * n_right),
        h_tables: p.add::<i32>(2 * n_col),
        h_packed: p.add::<f64>(rows * n_col),
        h_out: p.add::<f64>(rows * n_left * n_right),
        h_copy: p.add::<f64>(n * n_left.max(n_right)),
        r,
        p,
    }
}

/// The aux batch width of a transform, in rows of B: the widest whose
/// layout fits `room`, an ERI buffer's and its pinned staging's bytes,
/// never past `jk_width` (a share, and what one pinned buffer of a pass
/// holds) nor past the squares an `i32` counts; `None` when a batch of one
/// row does not fit.
fn batch_width(
    d: &EriDims,
    blocks: (usize, usize),
    jk_width: usize,
    room: (usize, usize),
) -> Option<usize> {
    let fits = |w| {
        let l = transform_layout(d, w, blocks);
        l.r.bytes() <= room.0 && l.p.bytes() <= room.1
    };
    let most = jk_width
        .min(i32::MAX as usize / (d.n_ao * d.n_ao).max(1))
        .max(1);
    let w = widest_in(1, most, &fits).unwrap_or(1);
    fits(w).then_some(w)
}

impl EriManager {
    /// The `(device, pinned)` bytes of [`Self::transform`] into blocks of
    /// `(n_left, n_right)` orbitals at aux batches of one row: what a plan
    /// that calls it hands [`Self::new`] as its `least`, so the ERI buffer
    /// and its staging hold a batch. It holds the call on any number of
    /// GPUs: with room for a copy of each block and for the host end of
    /// what crosses between them.
    #[must_use]
    pub fn transform_least(dims: &EriDims, blocks: (usize, usize)) -> (usize, usize) {
        let l = transform_layout(dims, 1, blocks);
        (l.r.bytes(), l.p.bytes())
    }

    /// Refuse a plan whose `[eri] mem_per_gpu` is under what
    /// [`Self::transform`] into blocks of `(n_left, n_right)` orbitals
    /// takes at aux batches of one row ([`Self::transform_least`]): the
    /// plan's question, which a caller's `mem_budget` asks before any
    /// device work, and before it hands that least to [`Self::new`], whose
    /// limit must hold it. With the key unset nothing is refused: the
    /// buffer is raised to the least ("Sizing", on [`EriManager`]).
    ///
    /// ```
    /// use fb_integrals::df_eri::{EriDims, EriManager};
    ///
    /// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
    /// let place = |stamp: fb_basis::BasisStamp| {
    ///     stamp.primitive_normalized().place(&molecule).unwrap()
    /// };
    /// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    /// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    /// let dims = EriDims::count(&basis, Some(&aux));
    /// // Oxygen's four active occupied orbitals against its nine virtuals.
    /// let least = EriManager::transform_least(&dims, (4, 9)).0 as u64;
    /// assert!(EriManager::transform_fits(&dims, (4, 9), Some(least)).is_ok());
    /// assert!(EriManager::transform_fits(&dims, (4, 9), Some(least - 1)).is_err());
    /// assert!(EriManager::transform_fits(&dims, (4, 9), None).is_ok());
    /// ```
    ///
    /// # Errors
    /// `Unsupported`, naming `[eri] mem_per_gpu`, its value and the bytes
    /// the transform's least batch takes of the ERI buffer.
    pub fn transform_fits(
        dims: &EriDims,
        (n_left, n_right): (usize, usize),
        mem_per_gpu: Option<u64>,
    ) -> Status {
        let least = Self::transform_least(dims, (n_left, n_right)).0;
        match mem_per_gpu {
            Some(limit) if limit < least as u64 => Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {limit}: an orbital-block transform of B into {n_left} × \
                 {n_right} orbitals takes {least} bytes of the ERI buffer at aux batches of one \
                 row; raise it"
            ))),
            _ => Ok(()),
        }
    }

    /// B's rows in an orbital basis: for a left and a right block of
    /// orbital columns, every aux row's
    ///
    /// ```text
    /// B_Q,pq = (C_leftᵀ B_Q C_right)_pq
    /// ```
    ///
    /// with `B_Q` row `Q` of B as a square matrix, left in `slab`; the aux
    /// batch width it ran at is returned, in rows of B, a
    /// measurement. `left` is `C_left`, `n_ao × n_left` column-major on
    /// gpu0, and `right` `C_right`, `n_ao × n_right`: any two blocks, a
    /// DF-MP2's active occupied orbitals against its virtuals. It takes no
    /// lock: the GPU guards and the manager's come in `held`, as for
    /// [`Self::build_jk`]; `dims` and `basis` are the ones the manager was
    /// made and built for. It reads the blocks and writes every element of
    /// `slab`, and keeps nothing of the caller's. The resident rows of B
    /// stay held: nothing of the manager's is released.
    ///
    /// **The slab** holds element `(Q, q, p)` at
    /// `Q + n_aux (q + n_right p)`: each left orbital's `n_aux × n_right`
    /// matrix is one contiguous column-major run, so a block of left
    /// orbitals is one slice. It comes in two parts, `(device, host)`: the
    /// slab's leading rows, a row one left orbital `p`, on gpu0, and the
    /// rest on the host, each laid out as the whole with its rows counted
    /// from its first. `(None, slab)` is the slab on the host.
    ///
    /// # The pass
    ///
    /// Every GPU takes its share of B's rows, the J/K call's, in aux
    /// batches of as many rows as the ERI buffer and its staging hold
    /// beside the two blocks, never past [`Self::jk_width`]. One room on
    /// each GPU: a batch's copies wait for the compute before it.
    ///
    /// 0. **The blocks cross through the host**, on several GPUs: each is
    ///    downloaded from gpu0 behind the caller's work and its one host
    ///    end uploaded to every other GPU, as a J/K call's densities are.
    /// 1. **The gather.** A batch's packed rows are spread into squares
    ///    `B_Q` by the J/K call's gather on the GPU's first ring stream:
    ///    its rows resident on that GPU ([`Self::resident_rows`], the first
    ///    of its share, made whole there first on several GPUs if no
    ///    reader has, "The host copy", on [`EriManager`]) where they lie,
    ///    the rest uploaded first from the host copy.
    /// 2. **Two strided-batched gemms** on the GPU's stream:
    ///    `X_Q = B_Q C_left`, `n_ao × n_left` an aux row, then for each
    ///    left orbital `p` the batch's rows of `X_·p` against `C_right`,
    ///    `rows × n_right`, which is `B_Q,pq` since `B_Q` is symmetric. The
    ///    first costs `n_aux n_ao² n_left` products and the second
    ///    `n_aux n_ao n_left n_right`, so the smaller block goes left.
    /// 3. **The scatter.** The batch comes down on the ring stream behind
    ///    the gemms, already in the slab's order at the batch's rows, and
    ///    the host copies each orbital pair's run of rows into its place.
    ///    One GPU writes the slab itself. On several the GPUs' rows of the
    ///    slab are disjoint: every column of it is cut at the shares' ends
    ///    by `split_at_mut` before the fan-out, so each GPU writes its own
    ///    slices and no pointer is shared; the cut is a slice an orbital
    ///    pair a GPU, a GPU's in one `Vec`. **The device part's rows** of a
    ///    batch on gpu0 are written on the card instead, by one 2-D copy
    ///    (at the slab's leading dimension `n_aux`) from the batch's
    ///    block, and only the host part's rows come down.
    ///
    /// **A device part on several GPUs.** Another GPU's batch comes down
    /// whole into its pinned end, its host part's rows are scattered as
    /// above, and its device part's rows go up from that end into gpu0's
    /// block and are written by gpu0's 2-D copy. That needs gpu0's stream in
    /// the middle of the other GPU's loop, so gpu0 runs its share first
    /// and then each other GPU in turn: the GPUs run one at a time.
    ///
    /// **Resident rows.** A batch's rows are the same doubles on its GPU
    /// whether they lay there or went up, and a row's block is that row's
    /// alone, so the slab does not depend on which rows are resident, on
    /// the batch width, nor on how many GPUs share the rows: each element
    /// is the same double sum over `n_ao²` terms, to the rounding of the
    /// gemms' order. A copy changes no double, so
    /// the slab's parts do not move it either.
    ///
    /// **Its stage** is one scope of the caller's step at `trace`,
    /// `transform` (`docs/diagnostics.md`, "Scopes"), the whole call, ended
    /// as a stage over every GPU's stream; the scatter has waited on each
    /// batch's download by then, so its row is the slab's time on the host.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure. `Unsupported`,
    /// naming `[eri] mem_per_gpu` and the bytes, before anything is
    /// enqueued, when no batch of one aux row fits the ERI buffer and its
    /// staging: the manager was not made with [`Self::transform_least`].
    /// [`Self::transform_fits`] asks the same of a plan.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If a guard of [`Self::b`] or [`Self::b32`] is
    /// held across the call that fills the resident rows and gives the
    /// host copy back.
    #[requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao)) && fits_i32!(dims.n_aux),
        "n_ao² and n_aux are 32-bit extents"
    )]
    #[requires(
        le!(1, n_left) && le!(n_left, dims.n_ao) && eq!(left.len(), dims.n_ao * n_left),
        "the left block is n_ao × n_left, n_left at least 1 and at most n_ao"
    )]
    #[requires(
        le!(1, n_right) && le!(n_right, dims.n_ao) && eq!(right.len(), dims.n_ao * n_right),
        "the right block is n_ao × n_right, n_right at least 1 and at most n_ao"
    )]
    #[requires(
        eq!(
            Some(device.as_ref().map_or(0, DeviceSlice::len) + slab.len()),
            dims.n_aux.checked_mul(n_left).and_then(|len| len.checked_mul(n_right))
        ) && eq!(
            device.as_ref().map_or(0, DeviceSlice::len) % (dims.n_aux * n_right).max(1),
            0
        ),
        "the slab is n_aux × n_left × n_right, its device part whole left orbitals"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        le!(Self::transform_least(dims, (n_left, n_right)).0, self.least.0)
            && le!(Self::transform_least(dims, (n_left, n_right)).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn transform(
        &self,
        dims: &EriDims,
        basis: &BasisSet,
        held: &mut Held<'_>,
        (left, n_left): (Part<'_, f64>, usize),
        (right, n_right): (Part<'_, f64>, usize),
        (device, slab): (Option<PartMut<'_, f64>>, &mut [f64]),
    ) -> Result<usize> {
        let d = dims;
        let (n, q) = (d.n_ao, d.n_aux);
        let mut device = device.filter(|part| part.len() > 0);
        let r_dev = device.as_ref().map_or(0, DeviceSlice::len) / (q * n_right);
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();
        let stage = scope!(trace, "transform");
        let room = (state[GPU0].buf.len(), state[GPU0].pinned.len());
        let Some(width) = batch_width(d, (n_left, n_right), self.jk_width, room) else {
            let least = Self::transform_least(d, (n_left, n_right));
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu: an orbital-block transform of B into {n_left} × {n_right} \
                 orbitals takes {} bytes of the ERI buffer and {} of its pinned staging at aux \
                 batches of one row, and they hold {} and {}; raise it, and make the manager \
                 with EriManager::transform_least (EriManager::transform_fits asks the same of \
                 a plan)",
                least.0, least.1, room.0, room.1
            )));
        };
        let l = transform_layout(d, width, (n_left, n_right));
        // The tenants of this call may lie where the last call's did,
        // which a GPU's stream may still read, and gpu0's stream holds the
        // caller's work on the blocks: every GPU's first ring stream is
        // forked behind that work before it reads them or writes the
        // buffer.
        for (gpu, st) in gpus.iter().zip(state.iter()) {
            st.ring[0].fork_from(gpu.stream())?;
        }
        // The resident rows whole on every GPU, the first reader since a
        // build on several GPUs.
        self.b.fill(&mut state)?;
        // The two blocks to the other GPUs through the host.
        if n_gpus > 1 {
            for (src, at, cols) in [(left, l.left, n_left), (right, l.right, n_right)] {
                let (device, host) = (
                    l.r.span::<f64>(at, n * cols),
                    l.p.span::<f64>(l.h_copy, n * cols),
                );
                broadcast(&mut state, &src, &device, &host)?;
            }
        }

        // Every GPU's share of B's rows, the J/K call's, whose first rows
        // are its resident ones; the rest are in the host copy.
        let shares: Vec<Range<usize>> = (0..n_gpus).map(|g| self.b.share(g, n_gpus)).collect();
        let host = self.b.host.read().unwrap_or_else(PoisonError::into_inner);
        let b: &[f64] = &host;
        let cuts = Rows::cuts(slab, &shares, q);

        let resident = &self.b.resident;
        let pass = Pass {
            d,
            basis,
            l: &l,
            rows_max: width,
            left,
            right,
            n_left,
            n_right,
            r_dev,
        };
        let share_of = |g: usize, rows: &Range<usize>| Share {
            b,
            rows: rows.clone(),
            on_card: resident[g],
        };
        if r_dev == 0 || n_gpus == 1 {
            let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
                .zip(shares.iter().zip(cuts))
                .zip(std::iter::once(device).chain(std::iter::repeat_with(|| None)))
                .collect();
            fan_out(work, |(((gpu, st), (share, cut)), mut device)| {
                let share = share_of(gpu.gpu(), share);
                gpu_transform(&pass, &share, gpu, st, None, device.as_mut(), cut)
            })?;
        } else {
            // gpu0 over its own share, then each other GPU in turn, its
            // rows of the device part through its pinned end and gpu0's
            // block.
            let (gpu0, others) = gpus.split_first_mut().expect("a call has a GPU");
            let (st0, rest) = state.split_first_mut().expect("a GPU has its state");
            let (gpu0, mut works) = (&**gpu0, others.iter().zip(rest.iter_mut()));
            for ((g, share), cut) in shares.iter().enumerate().zip(cuts) {
                let (gpu, st, source) = if g == GPU0 {
                    (gpu0, &mut *st0, None)
                } else {
                    let (gpu, st) = works.next().expect("a share a GPU");
                    let source = Source {
                        gpu0,
                        st0: &mut *st0,
                    };
                    (&**gpu, st, Some(source))
                };
                let share = share_of(gpu.gpu(), share);
                gpu_transform(&pass, &share, gpu, st, source, device.as_mut(), cut)?;
            }
        }
        stage.end(gpus.iter().map(|g| g.stream()))?;
        Ok(width)
    }
}

/// One GPU's rows of the slab, an orbital pair's column after another in
/// the slab's order: the slab itself, its every row, on one GPU; on
/// several each column's run at the GPU's share.
enum Rows<'s> {
    Whole(&'s mut [f64]),
    Cut(Vec<&'s mut [f64]>),
}

/// What every GPU's pass of a transform reads: the dimensions and the
/// basis, the layout and its batch's most rows, the two blocks of orbitals
/// on gpu0 with their widths, and the slab's device part's rows `r_dev`.
struct Pass<'a> {
    d: &'a EriDims,
    basis: &'a BasisSet,
    l: &'a TransformLayout,
    rows_max: usize,
    left: Part<'a, f64>,
    right: Part<'a, f64>,
    n_left: usize,
    n_right: usize,
    r_dev: usize,
}

/// gpu0 and its state, which a GPU past it sends its device part's rows
/// through.
struct Source<'a> {
    gpu0: &'a GpuResources,
    st0: &'a mut GpuState,
}

/// What a GPU's batches read: the GPU, its first ring stream, its resident
/// rows, the gather tables and the two blocks as it reads them.
struct Card<'a> {
    gpu: &'a GpuResources,
    ring: &'a ForkStream,
    resident: &'a DeviceBuf<f64>,
    gather: &'a GatherTables<'a, DeviceTenant<i32>>,
    left: Part<'a, f64>,
    right: Part<'a, f64>,
}

/// A GPU's tenants of a pass: the gather weights, a batch's packed rows,
/// its squares, its half-transform and its block; and the pinned ends of
/// the packed rows and the block, each `None` while its copy is in flight.
struct Tenants {
    weights: DeviceTenant<f64>,
    staging: DeviceTenant<f64>,
    squares: DeviceTenant<f64>,
    half: DeviceTenant<f64>,
    out: DeviceTenant<f64>,
    h_packed: Option<PinnedTenant<f64>>,
    h_out: Option<PinnedTenant<f64>>,
}

/// The transform on one GPU, over its `share` of B's rows, the first
/// `on_card` of them resident on it and the rest read from `b`, the host
/// copy: batches of `rows_max` rows, each gathered into squares, its
/// resident rows where they lie and the rest up first, carried into the
/// blocks by two batched gemms, brought down, and scattered into `cut`,
/// this GPU's rows of the slab's host part. The slab's first `r_dev`
/// rows are its device part, `device`, on gpu0: gpu0 writes its batches'
/// rows of it on the card; any other GPU, with gpu0 and its state as
/// `source`, brings its batch down whole and sends those rows up into
/// gpu0's block, which gpu0 writes. gpu0 reads the caller's blocks, every
/// other GPU its copies in `l`.
fn gpu_transform(
    pass: &Pass<'_>,
    share: &Share<'_>,
    gpu: &GpuResources,
    st: &mut GpuState,
    mut source: Option<Source<'_>>,
    mut device: Option<&mut PartMut<'_, f64>>,
    mut cut: Rows<'_>,
) -> Status {
    let (d, l, rows_max) = (pass.d, pass.l, pass.rows_max);
    let (n_left, n_right, r_dev) = (pass.n_left, pass.n_right, pass.r_dev);
    let (n, n_col) = (d.n_ao, d.n_col);
    let (n2, pairs) = (n * n, n_left * n_right);
    let ring: &ForkStream = &st.ring[0];
    let up = ring.stream();
    let (buf, pinned, resident) = (&mut st.buf, &mut st.pinned, &st.resident);
    let weights = buf.tenant(&l.r.span::<f64>(l.weights, n_col));
    let staging = buf.tenant(&l.r.span::<f64>(l.staging, rows_max * n_col));
    let squares = buf.tenant(&l.r.span::<f64>(l.squares, rows_max * n2));
    let half = buf.tenant(&l.r.span::<f64>(l.half, rows_max * n * n_left));
    let out = buf.tenant(&l.r.span::<f64>(l.out, rows_max * pairs));
    let t_dev = buf.tenant(&l.r.span::<i32>(l.tables, 2 * n_col));
    let copies = (gpu.gpu() != GPU0).then(|| {
        (
            buf.tenant(&l.r.span::<f64>(l.left, n * n_left)),
            buf.tenant(&l.r.span::<f64>(l.right, n * n_right)),
        )
    });
    let (left, right) = match &copies {
        Some((left, right)) => (part(left, 0, n * n_left), part(right, 0, n * n_right)),
        None => (pass.left, pass.right),
    };

    // The gather tables, checked and uploaded once on the ring stream,
    // which every gather launches on, behind the caller's work.
    let mut h_t = pinned.tenant(&l.p.span::<i32>(l.h_tables, 2 * n_col));
    pair_columns(d, pass.basis, |c, m, nn, _| {
        h_t[c] = m;
        h_t[n_col + c] = nn;
    });
    let (gather, tables_up) = gather_tables(up, (n, n_col), h_t, t_dev)?;
    drop(ring_wait!(tables_up)?);
    let mut t = Tenants {
        weights,
        staging,
        squares,
        half,
        out,
        h_packed: Some(pinned.tenant(&l.p.span::<f64>(l.h_packed, rows_max * n_col))),
        h_out: Some(pinned.tenant(&l.p.span::<f64>(l.h_out, rows_max * pairs))),
    };
    let card = Card {
        gpu,
        ring,
        resident,
        gather: &gather,
        left,
        right,
    };

    // The extents the BLAS takes: `transform`'s contracts hold n_ao², and
    // so each of these, to an i32, and a batch's rows are cut to hold
    // their squares in one.
    let e = Extents {
        ni: blas_extent("n", n)?,
        li: blas_extent("n_left", n_left)?,
        ri: blas_extent("n_right", n_right)?,
    };
    // A batch of the share's rows at a time: its resident rows gathered
    // where they lie, the rest up and gathered after them, then the two
    // gemms and the block down into the slab.
    for batch in chunk_ranges(share.rows.clone(), rows_max) {
        let (p0, rows) = (batch.start, batch.len());
        let packed_up = carry_batch(pass, share, &card, &e, &mut t, &batch)?;
        // The batch's rows of the device part, its block's leading
        // columns: written on gpu0's card in place.
        let dev_len = rows * n_right * r_dev;
        let crossing = r_dev > 0 && source.is_some();
        if r_dev > 0 && source.is_none() {
            let device = device.as_deref_mut().expect("a device part on gpu0");
            let from = part(&t.out, 0, dev_len);
            rows_into(gpu, &from, rows, n_right * r_dev, device, p0, d.n_aux)?;
        }
        let from = if crossing { 0 } else { dev_len };
        let len = rows * pairs - from;
        if let Some(block) = bring_down(&card, &mut t, from, len, packed_up)? {
            let at = p0 - share.rows.start;
            let rows_of = block[dev_len - from..rows * pairs - from].chunks(rows);
            cut.scatter(rows_of, at, rows, d.n_aux);
            // Past gpu0, the device part's rows up from the host end into
            // gpu0's block, idle once its own share is done, and written
            // there as gpu0 writes its own.
            let block = match source.as_mut() {
                Some(source) if crossing => {
                    let device = device.as_deref_mut().expect("a device part on gpu0");
                    cross_rows(pass, source, device, block, rows, p0)?
                }
                _ => block,
            };
            t.h_out = Some(block);
        }
    }
    drop(gather);
    // The pass joins the manager's stream before it returns: the wrapper
    // does not know it.
    ring.record_join()?;
    ring.join_into(gpu.stream())
}

/// The BLAS forms of a pass's extents: `n_ao` and the two blocks' widths.
struct Extents {
    ni: i32,
    li: i32,
    ri: i32,
}

/// One batch's rows of B gathered into squares, its resident rows where
/// they lie and the rest up first, and carried into its block by the two
/// batched gemms on the GPU's stream; hands back the packed rows' upload,
/// if the batch made one.
fn carry_batch<'c>(
    pass: &Pass<'_>,
    share: &Share<'_>,
    card: &Card<'c>,
    e: &Extents,
    t: &mut Tenants,
    batch: &Range<usize>,
) -> Result<Option<Pending<'c, PinnedTenant<f64>>>> {
    let (n, n_col) = (pass.d.n_ao, pass.d.n_col);
    let (n2, pairs, n_left) = (n * n, pass.n_left * pass.n_right, pass.n_left);
    let (gpu, ring, gather) = (card.gpu, card.ring, card.gather);
    let (ni, li, ri) = (e.ni, e.li, e.ri);
    let up = ring.stream();
    let (p0, rows) = (batch.start, batch.len());
    let r = blas_extent("rows", rows)?;
    let here = (share.rows.start + share.on_card)
        .saturating_sub(p0)
        .min(rows);
    if here > 0 {
        packed_gather(
            gather,
            here,
            &t.weights,
            &part(card.resident, n_col * (p0 - share.rows.start), n_col * here),
            &mut part_mut(&mut t.squares, 0, here * n2),
        )?;
    }
    let (first, len) = (p0 + here, (rows - here) * n_col);
    let packed_up = if len > 0 {
        let mut packed = (t.h_packed.take()).expect("the packed rows' host end is home");
        packed[..len].copy_from_slice(&share.b[n_col * first..][..len]);
        let packed_up = up.upload(&mut part_mut(&mut t.staging, 0, len), packed)?;
        packed_gather(
            gather,
            rows - here,
            &t.weights,
            &part(&t.staging, 0, len),
            &mut part_mut(&mut t.squares, here * n2, (rows - here) * n2),
        )?;
        Some(packed_up)
    } else {
        None
    };
    ring.record_join()?;
    ring.join_into(gpu.stream())?;
    // X_Q = B_Q C_left, n × n_left per Q.
    gpu.gemm_strided_batched(
        OP_N,
        OP_N,
        ni,
        li,
        ni,
        1.0,
        &part(&t.squares, 0, rows * n2),
        ni,
        i64::from(ni) * i64::from(ni),
        &card.left,
        ni,
        0,
        0.0,
        &mut part_mut(&mut t.half, 0, rows * n * n_left),
        ni,
        i64::from(ni) * i64::from(li),
        r,
    )?;
    // B_(Q, q), p = Σ_m X_Q(m, p) C_right(m, q), at Q + rows (q +
    // n_right p): a gemm a left orbital p, over the batch's rows of
    // its column of X.
    gpu.gemm_strided_batched(
        OP_T,
        OP_N,
        r,
        ri,
        ni,
        1.0,
        &part(&t.half, 0, rows * n * n_left),
        blas_extent("n * n_left", n * n_left)?,
        i64::from(ni),
        &card.right,
        ni,
        0,
        0.0,
        &mut part_mut(&mut t.out, 0, rows * pairs),
        r,
        i64::from(r) * i64::from(ri),
        li,
    )?;
    Ok(packed_up)
}

/// The batch's block down on the ring stream behind the compute, `len`
/// elements of it from `from`: the host part's rows, or the whole block
/// past gpu0 with a device part; the next batch's upload and gather after
/// it too, so the room is free. Waits for it and for the packed rows'
/// upload, whose host end comes home; hands back the block's host end,
/// `None` when nothing came down.
fn bring_down(
    card: &Card<'_>,
    t: &mut Tenants,
    from: usize,
    len: usize,
    packed_up: Option<Pending<'_, PinnedTenant<f64>>>,
) -> Result<Option<PinnedTenant<f64>>> {
    let (ring, up) = (card.ring, card.ring.stream());
    ring.fork_from(card.gpu.stream())?;
    let down = if len == 0 {
        None
    } else {
        let block = t.h_out.take().expect("the block's host end is home");
        Some(up.download(block, &part(&t.out, from, len))?)
    };
    Ok(match (down, packed_up) {
        (Some(down), Some(packed_up)) => {
            let (block, packed) = ring_wait!(down.join(packed_up)?)?;
            t.h_packed = Some(packed);
            Some(block)
        }
        (Some(down), None) => Some(ring_wait!(down)?),
        (None, Some(packed_up)) => {
            t.h_packed = Some(ring_wait!(packed_up)?);
            None
        }
        (None, None) => None,
    })
}

impl<'s> Rows<'s> {
    /// Each GPU's rows of `slab`, whose columns are `q` rows: the slab
    /// itself on one GPU, else every orbital pair's column cut at the
    /// `shares`' ends.
    fn cuts(slab: &'s mut [f64], shares: &[Range<usize>], q: usize) -> Vec<Self> {
        if shares.len() == 1 {
            return std::iter::once(Rows::Whole(slab)).collect();
        }
        let mut columns: Vec<&mut [f64]> = slab.chunks_mut(q).collect();
        let mut cut = |share: &Range<usize>| -> Vec<&mut [f64]> {
            (columns.iter_mut())
                .map(|column| {
                    let (here, after) = std::mem::take(column).split_at_mut(share.len());
                    *column = after;
                    here
                })
                .collect()
        };
        shares.iter().map(|share| Rows::Cut(cut(share))).collect()
    }

    /// A batch's `rows` rows from row `at` of this GPU's rows, each column
    /// of `n_aux` rows from the next run of `rows_of`.
    fn scatter(
        &mut self,
        rows_of: std::slice::Chunks<'_, f64>,
        at: usize,
        rows: usize,
        n_aux: usize,
    ) {
        match self {
            Rows::Whole(slab) => {
                for (column, from) in slab.chunks_mut(n_aux).zip(rows_of) {
                    column[at..at + rows].copy_from_slice(from);
                }
            }
            Rows::Cut(columns) => {
                for (column, from) in columns.iter_mut().zip(rows_of) {
                    column[at..at + rows].copy_from_slice(from);
                }
            }
        }
    }
}

/// A batch's device part's rows past gpu0: up from `block`, the batch's
/// host end, into gpu0's block, idle once its own share is done, and
/// written into `device` there as gpu0 writes its own; hands the host end
/// back.
fn cross_rows(
    pass: &Pass<'_>,
    source: &mut Source<'_>,
    device: &mut PartMut<'_, f64>,
    block: PinnedTenant<f64>,
    rows: usize,
    p0: usize,
) -> Result<PinnedTenant<f64>> {
    let (l, gpu0) = (pass.l, source.gpu0);
    let cols = pass.n_right * pass.r_dev;
    let dev_len = rows * cols;
    let _crossed = scope!(trace, "the transform's device rows through the host");
    let mut out0 = source.st0.buf.tenant(&l.r.span::<f64>(l.out, dev_len));
    let block = ring_wait!(gpu0.stream().upload(&mut out0, block)?)?;
    let from = part(&out0, 0, dev_len);
    rows_into(gpu0, &from, rows, cols, device, p0, pass.d.n_aux)?;
    Ok(block)
}

/// A batch's `rows × cols` block at leading dimension `rows` in `from`
/// into the slab's device part at row `p0`, leading dimension `q`: one
/// 2-D copy on the GPU's stream.
fn rows_into(
    gpu: &GpuResources,
    from: &Part<'_, f64>,
    rows: usize,
    cols: usize,
    device: &mut PartMut<'_, f64>,
    p0: usize,
    q: usize,
) -> Status {
    let mut to = part_mut(device, p0, q * (cols - 1) + rows);
    let (r, c, qi) = (
        blas_extent("rows", rows)?,
        blas_extent("cols", cols)?,
        blas_extent("q", q)?,
    );
    gpu.stream().copy_2d(&mut to, qi, from, r, r, c)
}

#[cfg(test)]
mod tests {
    //! A transform's batches against its ERI buffer, and the plan's
    //! refusal (host arithmetic, no device).

    use fb_core::error_handling::ErrorKind;

    use super::*;

    /// Water's dimensions in cc-pVDZ with cc-pVDZ-JKFIT.
    fn water() -> EriDims {
        let xyz = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/h2o.xyz");
        let molecule = fb_io::xyz::read_xyz(&xyz, 0, 1).unwrap();
        let basis = fb_io::basis::resolve_basis("cc-pvdz")
            .unwrap()
            .primitive_normalized()
            .place(&molecule)
            .unwrap();
        let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
            .unwrap()
            .primitive_normalized()
            .place(&molecule)
            .unwrap();
        EriDims::count(&basis, Some(&aux))
    }

    /// [`EriManager::transform_least`] holds a batch of one row and a byte
    /// less of either kind none (the call's `Unsupported`); a room for
    /// three rows gives three, and a wide room no more than the J/K width.
    /// A plan at the least limit is taken, one with the key unset too, and
    /// one a byte under it is refused `Unsupported`, naming `[eri]
    /// mem_per_gpu`, its value and the bytes the least takes: water's four
    /// active occupied orbitals against its nineteen virtuals.
    #[test]
    fn the_least_holds_a_batch_of_one_row_and_a_plan_a_byte_under_is_refused() {
        let d = &water();
        let blocks = (4, 19);
        let least = EriManager::transform_least(d, blocks);
        let width = |room| batch_width(d, blocks, 7, room);
        assert_eq!(width(least), Some(1));
        assert_eq!(width((least.0 - 1, least.1)), None);
        assert_eq!(width((least.0, least.1 - 1)), None);
        let three = transform_layout(d, 3, blocks);
        assert_eq!(width((three.r.bytes(), three.p.bytes())), Some(3));
        assert_eq!(width((usize::MAX, usize::MAX)), Some(7));

        let limit = least.0 as u64;
        EriManager::transform_fits(d, blocks, Some(limit)).expect("the least limit holds a batch");
        EriManager::transform_fits(d, blocks, None).expect("an unset key is raised to the least");
        let error = EriManager::transform_fits(d, blocks, Some(limit - 1))
            .expect_err("a byte under the least");
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
        let text = error.to_string();
        assert!(
            text.contains(&format!("[eri] mem_per_gpu = {}:", limit - 1))
                && text.contains(&format!("takes {limit} bytes of the ERI buffer")),
            "{text}"
        );
    }
}

//! A three-index density against AO B across every GPU: its layout, its
//! batch width and [`EriManager::lambda`], a caller's slab over two
//! blocks of orbitals contracted with B's rows through the factor of one
//! block, the other block's index left free (`docs/mp2_gradient.md`, "The
//! Lagrangian"). A sibling of the orbital-block transform
//! (`transform.rs`), the same walk over B's rows: every GPU over its
//! share, its resident rows gathered where they lie and the rest streamed
//! from B's host copy.

use std::ops::Range;
use std::sync::PoisonError;
#[cfg(feature = "test-support")]
use std::sync::atomic::{AtomicUsize, Ordering};

use contracts::requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::chunk_ranges;
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceBuf, DeviceTenant, LockId, ManagerId, PinnedTenant, widest_in};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, OP_N, OP_T, Part, Pending, Stream,
    blas_extent, part, part_mut,
};
use fb_core_gpu::flow::{Held, fan_out};
use fb_core_gpu::scope;
use fb_integrals_sys::{GatherTables, gather_tables, packed_gather};

use super::fragments::broadcast;
use super::layout::Regions;
use super::manager::GpuState;
use super::pass::pair_columns;
use super::{EriDims, EriManager, GPU0};

/// The aux rows the blocked host loop copies a pass, down every `r` of a
/// free orbital: its writes stay on as many lines a pass, its reads are
/// runs of as many doubles.
const BLOCK_ROWS: usize = 8;

/// The test's cap on the bytes a GPU's slab of the host part takes on the
/// card, unset `usize::MAX`, and the host parts up whole since it was set
/// ([`EriManager::cap_lambda_slab`]).
#[cfg(feature = "test-support")]
static SLAB_CAP: AtomicUsize = AtomicUsize::new(usize::MAX);
#[cfg(feature = "test-support")]
static SLABS_UP: AtomicUsize = AtomicUsize::new(0);

/// Whether a GPU's slab of the host part, `bytes` on the card, is within
/// the test's cap; a host part up whole is counted when it is.
#[cfg(feature = "test-support")]
fn within_cap(bytes: usize) -> bool {
    let within = bytes <= SLAB_CAP.load(Ordering::Relaxed);
    SLABS_UP.fetch_add(usize::from(within), Ordering::Relaxed);
    within
}

#[cfg(not(feature = "test-support"))]
fn within_cap(_: usize) -> bool {
    true
}

/// The ERI buffer and its staging during the call, at aux batches of at
/// most `rows` rows: the gather weights (the J/K call's first region,
/// written by the build), the gather tables, one batch's packed rows, its
/// squares, its rows of the caller's slab, their back-transform
/// `F G_Q`, the GPU's Λ, and a GPU's copy of the factor (read by a GPU
/// past gpu0); pinned, the tables, the packed rows and the slab's rows on
/// their way up, Λ on its way down, and gpu0's host end of the copy.
struct LambdaLayout {
    r: Regions,
    p: Regions,
    weights: usize,
    tables: usize,
    staging: usize,
    squares: usize,
    slab: usize,
    half: usize,
    lambda: usize,
    factor: usize,
    h_tables: usize,
    h_packed: usize,
    h_slab: usize,
    h_lambda: usize,
    h_copy: usize,
}

/// The layout at `rows`, for a slab over `n_r` back-transformed and `n_l`
/// free orbitals: the same on any number of GPUs, the copy's room always
/// there.
fn lambda_layout(d: &EriDims, rows: usize, (n_r, n_l): (usize, usize)) -> LambdaLayout {
    let (n, n_col) = (d.n_ao, d.n_col);
    let (mut r, mut p) = (Regions::default(), Regions::default());
    LambdaLayout {
        weights: r.add::<f64>(n_col),
        tables: r.add::<i32>(2 * n_col),
        staging: r.add::<f64>(rows * n_col),
        squares: r.add::<f64>(rows * n * n),
        slab: r.add::<f64>(rows * n_r * n_l),
        half: r.add::<f64>(rows * n * n_l),
        lambda: r.add::<f64>(n * n_l),
        factor: r.add::<f64>(n * n_r),
        h_tables: p.add::<i32>(2 * n_col),
        h_packed: p.add::<f64>(rows * n_col),
        h_slab: p.add::<f64>(rows * n_r * n_l),
        h_lambda: p.add::<f64>(n * n_l),
        h_copy: p.add::<f64>(n * n_r),
        r,
        p,
    }
}

/// The aux batch width of the call, in rows of B: the widest whose layout
/// fits `room`, an ERI buffer's and its pinned staging's bytes, never past
/// `jk_width` (a share, and what one pinned buffer of a pass holds) nor
/// past the squares an `i32` counts; `None` when a batch of one row does
/// not fit.
fn batch_width(
    d: &EriDims,
    blocks: (usize, usize),
    jk_width: usize,
    room: (usize, usize),
) -> Option<usize> {
    let fits = |w| {
        let l = lambda_layout(d, w, blocks);
        l.r.bytes() <= room.0 && l.p.bytes() <= room.1
    };
    let most = jk_width
        .min(i32::MAX as usize / (d.n_ao * d.n_ao).max(1))
        .max(1);
    let w = widest_in(1, most, &fits).unwrap_or(1);
    fits(w).then_some(w)
}

impl EriManager {
    /// The `(device, pinned)` bytes of [`Self::lambda`] over a slab of
    /// `(n_r, n_l)` orbitals at aux batches of one row: what a plan that
    /// calls it hands [`Self::new`] as its `least`, so the ERI buffer and
    /// its staging hold a batch. It holds the call on any number of GPUs:
    /// with room for a copy of the factor and for its host end.
    #[must_use]
    pub fn lambda_least(dims: &EriDims, blocks: (usize, usize)) -> (usize, usize) {
        let l = lambda_layout(dims, 1, blocks);
        (l.r.bytes(), l.p.bytes())
    }

    /// Refuse a plan whose `[eri] mem_per_gpu` is under what
    /// [`Self::lambda`] over a slab of `(n_r, n_l)` orbitals takes at aux
    /// batches of one row ([`Self::lambda_least`]): the plan's question,
    /// which a caller's `mem_budget` asks before any device work, and
    /// before it hands that least to [`Self::new`], whose limit must hold
    /// it. With the key unset nothing is refused: the buffer is raised to
    /// the least ("Sizing", on [`EriManager`]).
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
    /// // Oxygen's nine virtuals back-transformed, its four active occupied
    /// // orbitals left free.
    /// let least = EriManager::lambda_least(&dims, (9, 4)).0 as u64;
    /// assert!(EriManager::lambda_fits(&dims, (9, 4), Some(least)).is_ok());
    /// assert!(EriManager::lambda_fits(&dims, (9, 4), Some(least - 1)).is_err());
    /// assert!(EriManager::lambda_fits(&dims, (9, 4), None).is_ok());
    /// ```
    ///
    /// # Errors
    /// `Unsupported`, naming `[eri] mem_per_gpu`, its value and the bytes
    /// the call's least batch takes of the ERI buffer.
    pub fn lambda_fits(
        dims: &EriDims,
        (n_r, n_l): (usize, usize),
        mem_per_gpu: Option<u64>,
    ) -> Status {
        let least = Self::lambda_least(dims, (n_r, n_l)).0;
        match mem_per_gpu {
            Some(limit) if limit < least as u64 => Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {limit}: a three-index density of {n_r} × {n_l} orbitals \
                 against B takes {least} bytes of the ERI buffer at aux batches of one row; \
                 raise it"
            ))),
            _ => Ok(()),
        }
    }

    /// Cap the bytes a GPU's slab of [`Self::lambda`]'s host part may take
    /// of the ERI buffer, for every call in the process after it, `None`
    /// uncapped: a test's way to the blocked host loop at the batch width
    /// the slab's room would run at. Returns how many GPUs' host parts
    /// went up whole since the cap before, the way each call took.
    #[cfg(feature = "test-support")]
    pub fn cap_lambda_slab(bytes: Option<usize>) -> usize {
        SLAB_CAP.store(bytes.unwrap_or(usize::MAX), Ordering::Relaxed);
        SLABS_UP.swap(0, Ordering::Relaxed)
    }

    /// A three-index density against AO B: for a slab `G` over two blocks
    /// of orbitals and the factor `F` of its first block,
    ///
    /// ```text
    /// Λ_ml = Σ_Q Σ_n B_Q,mn (Σ_r G_Q,rl F_nr)
    /// ```
    ///
    /// with `B_Q` row `Q` of B as a square matrix, left in `into` on the
    /// host, `n_ao × n_l` column-major; the aux batch width it ran at is
    /// returned, in rows of B, a measurement. `G` is `n_aux × n_r × n_l`,
    /// element `(Q, r, l)` at `Q + n_aux (r + n_r l)`, in two parts: its
    /// first `l_dev` free orbitals `device` on gpu0, none when `None`, and
    /// the rest `host`, each part laid out as the whole, `l` counted from
    /// the part's first. `factor` is `F`, `n_ao × n_r` column-major on
    /// gpu0. It is named by its blocks, not by what they are. A DF-MP2
    /// gradient calls it twice (`docs/mp2_gradient.md`, "The Lagrangian"):
    /// Λ° from Γ as it is laid out, `n_r = n_vir` against `C_vir`, and Λᵛ
    /// from a transposed copy of Γ, `n_r = n_act` against `C_act`. It takes
    /// no lock: the GPU guards and the manager's come in `held`, as for
    /// [`Self::build_jk`]; `dims` and `basis` are the ones the manager was
    /// made and built for. It reads the slab and the factor and writes
    /// every element of `into`, and keeps nothing of the caller's. The
    /// resident rows of B stay held: nothing of the manager's is released.
    ///
    /// # The pass
    ///
    /// Every GPU takes its share of B's rows, the J/K call's, in aux
    /// batches of as many rows as the ERI buffer and its staging hold
    /// beside the factor and Λ, never past [`Self::jk_width`]. One room on
    /// each GPU: a batch's copies wait for the compute before it.
    ///
    /// 0. **The factor crosses through the host**, on several GPUs: it is
    ///    downloaded from gpu0 behind the caller's work and its one host
    ///    end uploaded to every other GPU, as a J/K call's densities are.
    ///    Each GPU's Λ is zeroed. **The host part goes up whole** where
    ///    its rows of the GPU's share fit the ERI buffer beside the batch:
    ///    a run of each `(r, l)` column at a time, copied into the pinned
    ///    staging by turns and up behind the copy before.
    /// 1. **The gather.** A batch's packed rows are spread into squares
    ///    `B_Q` by the J/K call's gather on the GPU's first ring stream:
    ///    its rows resident on that GPU ([`Self::resident_rows`], the first
    ///    of its share, made whole there first on several GPUs if no
    ///    reader has, "The host copy", on [`EriManager`]) where they lie,
    ///    the rest uploaded first from the host copy.
    /// 2. **The slab's rows**, with the aux index in the middle,
    ///    `(r, Q, l)` at `r + n_r (Q + rows l)`, so each free orbital's
    ///    `n_r × rows` matrix is one column-major run: a device permute a
    ///    free orbital (`geam`, its `rows × n_r` block transposed) from the
    ///    device part and from the host part up whole; else the host part's
    ///    by the host, blocked, into the pinned staging and up.
    /// 3. **Two gemms** on the GPU's stream. A strided-batched one, a
    ///    free orbital `l` each: `H_l = F G_l`, `n_ao × rows`, which leaves
    ///    `(n, Q, l)` at `n + n_ao (Q + rows l)`, the batch's `F G_Q`
    ///    stacked down each column `l`. Then one gemm of the batch's
    ///    squares side by side, `n_ao × (n_ao rows)`, against that stack,
    ///    `(n_ao rows) × n_l`, added to the GPU's Λ:
    ///    `Λ += Σ_Q B_Q (F G_Q)`. The first costs `n_aux n_ao n_r n_l`
    ///    products and the second `n_aux n_ao² n_l`.
    /// 4. **Each GPU's Λ comes down** on its ring stream behind its last
    ///    batch, and the host adds them into `into` in GPU order.
    ///
    /// **A device part on several GPUs.** B's rows resident on a GPU past
    /// gpu0 are never in the host copy, so each GPU contracts its own
    /// share, and the device part's rows of it cross to that GPU through
    /// the host, as the factor does: gpu0 runs its share first, reading the
    /// device part in place, then each other GPU in turn, every batch's
    /// rows of the device part permuted on gpu0 as for its own, downloaded
    /// into gpu0's pinned end and uploaded into the GPU's rows of the slab
    /// beside the host part's. The GPUs then run one at a time.
    ///
    /// **Resident rows.** A batch's rows are the same doubles on its GPU
    /// whether they lay there or went up, so Λ depends on which rows are
    /// resident not at all, and on the batch width and the number of GPUs
    /// only through the order the aux sum is taken in: each element is a
    /// sum over `n_aux n_ao` terms, to that rounding. **The slab's parts**
    /// change no double of a batch's rows, a copy and a permute's `1·x + 0`
    /// alike, so Λ is the same bits at any `l_dev`, by either way up, and
    /// on several GPUs wherever the device part's rows are permuted.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure. `Unsupported`,
    /// naming `[eri] mem_per_gpu` and the bytes, before anything is
    /// enqueued, when no batch of one aux row fits the ERI buffer and its
    /// staging: the manager was not made with [`Self::lambda_least`].
    /// [`Self::lambda_fits`] asks the same of a plan.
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
        le!(1, n_r) && le!(n_r, dims.n_ao) && eq!(factor.len(), dims.n_ao * n_r),
        "the factor is n_ao × n_r, n_r at least 1 and at most n_ao"
    )]
    #[requires(
        le!(1, n_l) && le!(n_l, dims.n_ao) && eq!(into.len(), dims.n_ao * n_l),
        "Λ is n_ao × n_l, n_l at least 1 and at most n_ao"
    )]
    #[requires(
        eq!(
            Some(device.as_ref().map_or(0, DeviceSlice::len) + host.len()),
            dims.n_aux.checked_mul(n_r).and_then(|len| len.checked_mul(n_l))
        ) && eq!(
            device.as_ref().map_or(0, DeviceSlice::len) % (dims.n_aux * n_r).max(1),
            0
        ),
        "the slab is n_aux × n_r × n_l, its device part whole free orbitals"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        le!(Self::lambda_least(dims, (n_r, n_l)).0, self.least.0)
            && le!(Self::lambda_least(dims, (n_r, n_l)).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn lambda(
        &self,
        dims: &EriDims,
        basis: &BasisSet,
        held: &mut Held<'_>,
        ((device, host), n_l): ((Option<Part<'_, f64>>, &[f64]), usize),
        (factor, n_r): (Part<'_, f64>, usize),
        into: &mut [f64],
    ) -> Result<usize> {
        let d = dims;
        let n = d.n_ao;
        let l_dev = device.as_ref().map_or(0, DeviceSlice::len) / (d.n_aux * n_r);
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();
        let room = (state[GPU0].buf.len(), state[GPU0].pinned.len());
        let Some(width) = batch_width(d, (n_r, n_l), self.jk_width, room) else {
            let least = Self::lambda_least(d, (n_r, n_l));
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu: a three-index density of {n_r} × {n_l} orbitals against B \
                 takes {} bytes of the ERI buffer and {} of its pinned staging at aux batches \
                 of one row, and they hold {} and {}; raise it, and make the manager with \
                 EriManager::lambda_least (EriManager::lambda_fits asks the same of a plan)",
                least.0, least.1, room.0, room.1
            )));
        };
        let l = lambda_layout(d, width, (n_r, n_l));
        // The tenants of this call may lie where the last call's did,
        // which a GPU's stream may still read, and gpu0's stream holds the
        // caller's work on the factor and the slab's device part: every
        // GPU's first ring stream is forked behind that work before it
        // reads it or writes the buffer.
        for (gpu, st) in gpus.iter().zip(state.iter()) {
            st.ring[0].fork_from(gpu.stream())?;
        }
        // The resident rows whole on every GPU, the first reader since a
        // build on several GPUs.
        self.b.fill(&mut state)?;
        // The factor to the other GPUs through the host.
        if n_gpus > 1 {
            let (device, host) = (
                l.r.span::<f64>(l.factor, n * n_r),
                l.p.span::<f64>(l.h_copy, n * n_r),
            );
            broadcast(&mut state, &factor, &device, &host)?;
        }

        // Every GPU's share of B's rows, the J/K call's, whose first rows
        // are its resident ones; the rest are in the host copy.
        let shares: Vec<Range<usize>> = (0..n_gpus).map(|g| self.b.share(g, n_gpus)).collect();
        {
            let b_host = self.b.host.read().unwrap_or_else(PoisonError::into_inner);
            let b: &[f64] = &b_host;
            let (l, resident) = (&l, &self.b.resident);
            let pass = Pass {
                d,
                basis,
                l,
                rows_max: width,
                device,
                host,
                n_l,
                n_r,
                factor,
            };
            if l_dev == 0 || n_gpus == 1 {
                let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
                    .zip(&shares)
                    .collect();
                fan_out(work, |((gpu, st), share)| {
                    let share = Share {
                        b,
                        rows: share.clone(),
                        on_card: resident[gpu.gpu()],
                    };
                    gpu_lambda(&pass, &share, gpu, st, None)
                })?;
            } else {
                // gpu0 over its own share, then each other GPU in turn, its
                // rows of the device part through gpu0's pinned end.
                let (gpu0, others) = gpus.split_first_mut().expect("a call has a GPU");
                let (st0, rest) = state.split_first_mut().expect("a GPU has its state");
                let (gpu0, mut works) = (&**gpu0, others.iter().zip(rest.iter_mut()));
                for (g, share) in shares.iter().enumerate() {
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
                    let share = Share {
                        b,
                        rows: share.clone(),
                        on_card: resident[gpu.gpu()],
                    };
                    gpu_lambda(&pass, &share, gpu, st, source)?;
                }
            }
        }
        // Each GPU's Λ is home in its pinned staging: added in GPU order.
        into.fill(0.0);
        for st in state.iter_mut() {
            let part = st.pinned.tenant(&l.p.span::<f64>(l.h_lambda, n * n_l));
            for (sum, x) in into.iter_mut().zip(part.iter()) {
                *sum += x;
            }
        }
        Ok(width)
    }
}

/// The host part's rows of `share`, `(Q, r, l)` at `Q + n_aux (r + n_r l)`
/// in `host`, up into `dst` with the share's length as the leading
/// dimension: as many whole columns' runs of the share's rows as a host end
/// holds at a time, copied into the two `ends` by turns, each up behind
/// the copy into the other; the ends are home when it returns.
fn slab_up(
    up: &Stream,
    (host, q, share): (&[f64], usize, &Range<usize>),
    dst: &mut DeviceTenant<f64>,
    ends: [PinnedTenant<f64>; 2],
) -> Result<[PinnedTenant<f64>; 2]> {
    let s = share.len();
    let columns = host.len() / q;
    let mut ends = ends.map(Some);
    let mut copies: [Option<Pending<'_, PinnedTenant<f64>>>; 2] = [None, None];
    let (mut c0, mut turn) = (0, 0);
    while c0 < columns {
        let mut end = match copies[turn].take() {
            Some(copy) => ring_wait!(copy)?,
            None => ends[turn]
                .take()
                .expect("a host end is home before its first copy"),
        };
        let k = (end.len() / s).min(columns - c0);
        for (c, to) in (c0..c0 + k).zip(end.chunks_mut(s)) {
            to.copy_from_slice(&host[q * c + share.start..][..s]);
        }
        copies[turn] = Some(up.upload(&mut part_mut(dst, s * c0, s * k), end)?);
        (c0, turn) = (c0 + k, 1 - turn);
    }
    for (end, copy) in ends.iter_mut().zip(copies) {
        if let Some(copy) = copy {
            *end = Some(ring_wait!(copy)?);
        }
    }
    Ok(ends.map(|end| end.expect("both host ends are home")))
}

/// The host part's rows `p0..p0 + rows` of its free orbitals `cols`,
/// `(Q, r, l)` at `Q + n_aux (r + n_r l)` in `host`, into `to` as
/// `(r, Q, l)` at `r + n_r (Q + rows (l - cols.start))`: [`BLOCK_ROWS`]
/// rows at a time down every `r` of a free orbital.
fn stage_blocked(
    host: &[f64],
    (q, n_r): (usize, usize),
    (p0, rows): (usize, usize),
    cols: Range<usize>,
    to: &mut [f64],
) {
    for (l, to) in cols.zip(to.chunks_mut(n_r * rows)) {
        let of_l = &host[q * n_r * l..][..q * n_r];
        for q0 in (0..rows).step_by(BLOCK_ROWS) {
            let q1 = (q0 + BLOCK_ROWS).min(rows);
            for (ir, column) in of_l.chunks(q).enumerate() {
                for (iq, x) in column[p0 + q0..p0 + q1].iter().enumerate() {
                    to[ir + n_r * (q0 + iq)] = *x;
                }
            }
        }
    }
}

/// The batch's rows `p0..p0 + rows` of a slab's free orbital `l` on the
/// card, `(Q, r)` at `at + Q + ld r`, into `to` as `(r, Q)` at `r + n_r Q`:
/// one `geam`, `1·x + 0`, on the GPU's stream.
fn permute(
    gpu: &GpuResources,
    slab: &impl DeviceSlice<f64>,
    (at, ld): (usize, usize),
    (n_r, rows): (usize, usize),
    to: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let a = part(slab, at, ld * (n_r - 1) + rows);
    let (ri, r, ldi) = (
        blas_extent("n_r", n_r)?,
        blas_extent("rows", rows)?,
        blas_extent("ld", ld)?,
    );
    gpu.geam(OP_T, OP_T, ri, r, 1.0, &a, ldi, 0.0, &a, ldi, to, ri)
}

/// The call on one GPU, over its `share` of B's rows, the first `on_card`
/// of them resident on it and the rest read from `b`, the host copy. Batches of `rows_max` rows, each gathered into squares, its
/// resident rows where they lie and the rest up first, its rows of the
/// slab permuted on the card or staged up beside them, back-transformed
/// by the factor and contracted with the squares into the GPU's Λ by two
/// gemms; Λ is brought down into this GPU's pinned staging at the end,
/// where the caller reads it. gpu0 reads the caller's factor and the
/// slab's device part, every other GPU its copy of the factor in `l`; with
/// a device part such a GPU has gpu0 and its state as `source`, through
/// which each batch's rows of the device part come: permuted into gpu0's
/// rows of the slab on its stream, down into its pinned end and up into
/// this GPU's, exact copies of the rows gpu0 permutes for its own.
fn gpu_lambda(
    pass: &Pass<'_>,
    share: &Share<'_>,
    gpu: &GpuResources,
    st: &mut GpuState,
    mut source: Option<Source<'_>>,
) -> Status {
    let (d, l, rows_max) = (pass.d, pass.l, pass.rows_max);
    let (device, host, n_l, n_r) = (pass.device, pass.host, pass.n_l, pass.n_r);
    let (n, q, n_col) = (d.n_ao, d.n_aux, d.n_col);
    let (n2, pairs) = (n * n, n_r * n_l);
    let l_dev = n_l - host.len() / (q * n_r);
    // The host part up whole, its rows of the share, where they fit the
    // ERI buffer beside the batch and a run of each column fits either
    // host end.
    let s_len = share.rows.len();
    let slab_len = s_len * n_r * (n_l - l_dev);
    let mut with_slab = Regions(l.r.0.clone());
    let at_slab = with_slab.add::<f64>(slab_len);
    let fits =
        slab_len > 0 && with_slab.bytes() <= st.buf.len() && s_len <= rows_max * n_col.min(pairs);
    let whole = fits && within_cap(slab_len * size_of::<f64>());

    let ring: &ForkStream = &st.ring[0];
    let up = ring.stream();
    let (buf, pinned, resident) = (&mut st.buf, &mut st.pinned, &st.resident);
    let mut sq = Squares {
        weights: buf.tenant(&l.r.span::<f64>(l.weights, n_col)),
        staging: buf.tenant(&l.r.span::<f64>(l.staging, rows_max * n_col)),
        squares: buf.tenant(&l.r.span::<f64>(l.squares, rows_max * n2)),
        resident,
    };
    let mut work = Work {
        g: buf.tenant(&l.r.span::<f64>(l.slab, rows_max * pairs)),
        half: buf.tenant(&l.r.span::<f64>(l.half, rows_max * n * n_l)),
        lambda: buf.tenant(&l.r.span::<f64>(l.lambda, n * n_l)),
    };
    let t_dev = buf.tenant(&l.r.span::<i32>(l.tables, 2 * n_col));
    let copy = (gpu.gpu() != GPU0).then(|| buf.tenant(&l.r.span::<f64>(l.factor, n * n_r)));
    let mut slab_dev = whole.then(|| buf.tenant(&with_slab.span::<f64>(at_slab, slab_len)));
    let factor = match &copy {
        Some(copy) => part(copy, 0, n * n_r),
        None => pass.factor,
    };

    let h_t = pinned.tenant(&l.p.span::<i32>(l.h_tables, 2 * n_col));
    let gather = tables(up, d, pass.basis, h_t, t_dev)?;
    let mut ends = Ends {
        packed: Some(pinned.tenant(&l.p.span::<f64>(l.h_packed, rows_max * n_col))),
        slab: Some(pinned.tenant(&l.p.span::<f64>(l.h_slab, rows_max * pairs))),
    };
    // Λ from zero, on the ring stream, which the first batch's gemms wait
    // for.
    up.zero(&mut work.lambda)?;
    // The host part up whole on the ring stream, which the first batch's
    // permutes wait for, through both host ends before any batch takes
    // them.
    if let Some(dst) = slab_dev.as_mut() {
        let _staged = scope!(trace, "Λ's slab staged, a host loop");
        let both =
            [ends.slab.take(), ends.packed.take()].map(|end| end.expect("the host ends are home"));
        [ends.slab, ends.packed] = slab_up(up, (host, q, &share.rows), dst, both)?.map(Some);
    }

    // The extents the BLAS takes: `lambda`'s contracts hold n_ao², and so
    // each of these, to an i32, and a batch's rows are cut to hold their
    // squares, so n_ao times them too, in one.
    let x = Extents {
        n,
        q,
        n_l,
        n_r,
        l_dev,
        ni: blas_extent("n", n)?,
        li: blas_extent("n_l", n_l)?,
        ri: blas_extent("n_r", n_r)?,
    };
    // A batch of the share's rows at a time: its resident rows gathered
    // where they lie, the rest up and gathered after them, its rows of the
    // slab staged up or permuted on the card, then the two gemms into Λ.
    for cut in chunk_ranges(share.rows.clone(), rows_max) {
        let (p0, rows) = (cut.start, cut.len());
        let r = blas_extent("rows", rows)?;
        let here = (share.rows.start + share.on_card)
            .saturating_sub(p0)
            .min(rows);
        let batch = Batch { p0, rows, here };
        let packed_up = batch_squares(up, &gather, &mut sq, share, &batch, &mut ends.packed)?;
        let g_up = if l_dev < n_l && slab_dev.is_none() {
            Some(host_rows(
                up,
                &x,
                host,
                &batch,
                &mut work.g,
                &mut ends.slab,
            )?)
        } else {
            None
        };
        if let (Some(source), true) = (source.as_mut(), l_dev > 0) {
            crossed(up, &x, l, source, device, &batch, &mut work.g)?;
        }
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        let on_card = OnCard {
            device,
            whole: slab_dev.as_ref(),
            own: source.is_none(),
            share: &share.rows,
        };
        permuted(gpu, &x, &batch, &on_card, &mut work.g)?;
        contracted(gpu, &x, rows, r, &factor, &sq.squares, &mut work)?;
        // The next batch's uploads and gather, and Λ's way down, behind
        // the compute, so the room is free; the host ends come home.
        ring.fork_from(gpu.stream())?;
        ends.home(g_up, packed_up)?;
    }
    drop(gather);
    // Λ down on the ring stream, forked behind the last batch's compute.
    let h_lambda = pinned.tenant(&l.p.span::<f64>(l.h_lambda, n * n_l));
    lambda_down(up, h_lambda, &work.lambda)?;
    // The pass joins the manager's stream before it returns: the wrapper
    // does not know it.
    ring.record_join()?;
    ring.join_into(gpu.stream())
}

/// What every GPU's pass of one call reads: the dimensions, the layout at
/// batches of `rows_max` rows, the slab's `device` and `host` parts of
/// `n_l` free orbitals, and the caller's `factor` of `n_r` columns.
struct Pass<'a> {
    d: &'a EriDims,
    basis: &'a BasisSet,
    l: &'a LambdaLayout,
    rows_max: usize,
    device: Option<Part<'a, f64>>,
    host: &'a [f64],
    n_l: usize,
    n_r: usize,
    factor: Part<'a, f64>,
}

/// gpu0 and its state, through which a GPU past it gets its rows of the
/// slab's device part.
struct Source<'a> {
    gpu0: &'a GpuResources,
    st0: &'a mut GpuState,
}

/// A GPU's share of B's rows: `rows`, the first `on_card` of them resident
/// on it and the rest read from `b`, the host copy.
pub(super) struct Share<'a> {
    pub(super) b: &'a [f64],
    pub(super) rows: Range<usize>,
    pub(super) on_card: usize,
}

/// The tenants a batch's squares are gathered through: the gather
/// weights, the packed rows' staging, the squares, and the GPU's resident
/// rows.
pub(super) struct Squares<'a> {
    pub(super) weights: DeviceTenant<f64>,
    pub(super) staging: DeviceTenant<f64>,
    pub(super) squares: DeviceTenant<f64>,
    pub(super) resident: &'a DeviceBuf<f64>,
}

/// The two host ends of a pass, each home between a batch's wait and the
/// next batch's take: the packed rows' and the slab's rows'.
pub(super) struct Ends {
    pub(super) packed: Option<PinnedTenant<f64>>,
    pub(super) slab: Option<PinnedTenant<f64>>,
}

impl Ends {
    /// The wait for a batch's uploads, `g_up` the slab's rows' and
    /// `packed_up` the packed rows', after which their host ends are home.
    fn home(&mut self, g_up: Option<Up<'_>>, packed_up: Option<Up<'_>>) -> Status {
        let _waits = scope!(trace, "waits");
        match (g_up, packed_up) {
            (Some(g_up), Some(packed_up)) => {
                let (rows_of_g, packed) = ring_wait!(g_up.join(packed_up)?)?;
                (self.slab, self.packed) = (Some(rows_of_g), Some(packed));
            }
            (Some(g_up), None) => self.slab = Some(ring_wait!(g_up)?),
            (None, Some(packed_up)) => self.packed = Some(ring_wait!(packed_up)?),
            (None, None) => {}
        }
        Ok(())
    }
}

/// The gather tables, checked and uploaded once on the ring stream, which
/// every gather launches on, behind the caller's work.
fn tables<'s>(
    up: &'s Stream,
    d: &EriDims,
    basis: &BasisSet,
    mut h_t: PinnedTenant<i32>,
    t_dev: DeviceTenant<i32>,
) -> Result<Tables<'s>> {
    let n_col = d.n_col;
    pair_columns(d, basis, |c, m, nn, _| {
        h_t[c] = m;
        h_t[n_col + c] = nn;
    });
    let (gather, tables_up) = gather_tables(up, (d.n_ao, n_col), h_t, t_dev)?;
    {
        let _waits = scope!(trace, "waits");
        drop(ring_wait!(tables_up)?);
    }
    Ok(gather)
}

/// Λ down into its host end `h_lambda` on the ring stream, waited for.
fn lambda_down(up: &Stream, h_lambda: PinnedTenant<f64>, lambda: &DeviceTenant<f64>) -> Status {
    let down = up.download(h_lambda, lambda)?;
    let _waits = scope!(trace, "waits");
    drop(ring_wait!(down)?);
    Ok(())
}

/// A host end on its way up.
pub(super) type Up<'s> = Pending<'s, PinnedTenant<f64>>;

/// The gather tables of a pass, on its ring stream.
pub(super) type Tables<'s> = GatherTables<'s, DeviceTenant<i32>>;

/// A pass's tenants past the squares: a batch's rows of the slab `g`,
/// their back-transform `half`, and the GPU's Λ.
struct Work {
    g: DeviceTenant<f64>,
    half: DeviceTenant<f64>,
    lambda: DeviceTenant<f64>,
}

/// A pass's extents: `l_dev` of the `n_l` free orbitals are the slab's
/// device part.
///
/// `ni`, `li` and `ri` are `n`, `n_l` and `n_r` as the BLAS takes them.
struct Extents {
    n: usize,
    q: usize,
    n_l: usize,
    n_r: usize,
    l_dev: usize,
    ni: i32,
    li: i32,
    ri: i32,
}

/// A batch of a share's rows, `rows` from `p0`, the first `here` of them
/// resident.
pub(super) struct Batch {
    pub(super) p0: usize,
    pub(super) rows: usize,
    pub(super) here: usize,
}

/// The slab's rows on the card that a batch permutes: the `device` part,
/// read by the GPU that is its `own`, and the host part up `whole`, its
/// leading dimension the `share`'s length.
struct OnCard<'a> {
    device: Option<Part<'a, f64>>,
    whole: Option<&'a DeviceTenant<f64>>,
    own: bool,
    share: &'a Range<usize>,
}

/// A batch's squares: its resident rows gathered where they lie, the rest
/// staged from the host copy, up and gathered after them; their host end
/// is returned on its way up.
pub(super) fn batch_squares<'s>(
    up: &'s Stream,
    gather: &Tables<'_>,
    sq: &mut Squares<'_>,
    share: &Share<'_>,
    batch: &Batch,
    h_packed: &mut Option<PinnedTenant<f64>>,
) -> Result<Option<Up<'s>>> {
    let (n_col, n2) = (gather.n_columns(), gather.n_ao() * gather.n_ao());
    let Batch { p0, rows, here } = *batch;
    if here > 0 {
        packed_gather(
            gather,
            here,
            &sq.weights,
            &part(sq.resident, n_col * (p0 - share.rows.start), n_col * here),
            &mut part_mut(&mut sq.squares, 0, here * n2),
        )?;
    }
    let (first, len) = (p0 + here, (rows - here) * n_col);
    if len == 0 {
        return Ok(None);
    }
    let mut packed = h_packed.take().expect("the packed rows' host end is home");
    {
        let _copy = scope!(trace, "B's packed rows staged, a host copy");
        packed[..len].copy_from_slice(&share.b[n_col * first..][..len]);
    }
    let packed_up = {
        let _up = scope!(trace, "uploads");
        up.upload(&mut part_mut(&mut sq.staging, 0, len), packed)?
    };
    packed_gather(
        gather,
        rows - here,
        &sq.weights,
        &part(&sq.staging, 0, len),
        &mut part_mut(&mut sq.squares, here * n2, (rows - here) * n2),
    )?;
    Ok(Some(packed_up))
}

/// The host part's rows of a batch staged by the host, `(Q, r, l)` at
/// `Q + n_aux (r + n_r l)` to `(r, Q, l)` at `r + n_r (Q + rows l)`, and up
/// into `g` after the device part's free orbitals.
fn host_rows<'s>(
    up: &'s Stream,
    x: &Extents,
    host: &[f64],
    batch: &Batch,
    g: &mut DeviceTenant<f64>,
    h_g: &mut Option<PinnedTenant<f64>>,
) -> Result<Up<'s>> {
    let (n_r, n_l, l_dev) = (x.n_r, x.n_l, x.l_dev);
    let (p0, rows) = (batch.p0, batch.rows);
    let mut rows_of_g = h_g.take().expect("the slab's host end is home");
    let len = rows * n_r * (n_l - l_dev);
    {
        let _staged = scope!(trace, "Λ's slab staged, a host loop");
        let cols = 0..n_l - l_dev;
        stage_blocked(host, (x.q, n_r), (p0, rows), cols, &mut rows_of_g[..len]);
    }
    let _up = scope!(trace, "uploads");
    let at = rows * n_r * l_dev;
    up.upload(&mut part_mut(g, at, len), rows_of_g)
}

/// The device part's rows of a batch on a GPU past gpu0: gpu0 permutes
/// them into its own rows of the slab, they come down into its pinned end
/// and go up into this GPU's `g`, its first free orbitals.
fn crossed(
    up: &Stream,
    x: &Extents,
    l: &LambdaLayout,
    source: &mut Source<'_>,
    device: Option<Part<'_, f64>>,
    batch: &Batch,
    g: &mut DeviceTenant<f64>,
) -> Status {
    let (q, n_r, l_dev) = (x.q, x.n_r, x.l_dev);
    let (p0, rows) = (batch.p0, batch.rows);
    let (gpu0, st0) = (source.gpu0, &mut *source.st0);
    let _crossed = scope!(trace, "Λ's device rows through the host");
    let device = device.expect("a device part on gpu0");
    let len = rows * n_r * l_dev;
    let mut g0 = st0.buf.tenant(&l.r.span::<f64>(l.slab, len));
    for lf in 0..l_dev {
        let to = &mut part_mut(&mut g0, n_r * rows * lf, n_r * rows);
        permute(gpu0, &device, (q * n_r * lf + p0, q), (n_r, rows), to)?;
    }
    let end = st0.pinned.tenant(&l.p.span::<f64>(l.h_slab, len));
    let end = ring_wait!(gpu0.stream().download(end, &g0)?)?;
    drop(ring_wait!(up.upload(&mut part_mut(g, 0, len), end)?)?);
    Ok(())
}

/// The rows on the card, the device part's and the host part's up whole,
/// permuted into the batch's rows of `g` on the GPU's stream.
fn permuted(
    gpu: &GpuResources,
    x: &Extents,
    batch: &Batch,
    on_card: &OnCard<'_>,
    g: &mut DeviceTenant<f64>,
) -> Status {
    let (q, n_r, n_l, l_dev) = (x.q, x.n_r, x.n_l, x.l_dev);
    let (p0, rows) = (batch.p0, batch.rows);
    let s_len = on_card.share.len();
    for lf in 0..n_l {
        let to = &mut part_mut(g, n_r * rows * lf, n_r * rows);
        if lf < l_dev {
            // Past gpu0 they are up already.
            if on_card.own {
                let device = (on_card.device).expect("the device part's rows are gpu0's");
                permute(gpu, &device, (q * n_r * lf + p0, q), (n_r, rows), to)?;
            }
        } else if let Some(slab) = on_card.whole {
            let at = s_len * n_r * (lf - l_dev) + p0 - on_card.share.start;
            permute(gpu, slab, (at, s_len), (n_r, rows), to)?;
        }
    }
    Ok(())
}

/// A batch's two gemms into Λ, its `rows` rows `r` as the BLAS takes
/// them: `H_l = F G_l`, then the squares side by side against the stack.
fn contracted(
    gpu: &GpuResources,
    x: &Extents,
    rows: usize,
    r: i32,
    factor: &Part<'_, f64>,
    squares: &DeviceTenant<f64>,
    work: &mut Work,
) -> Status {
    let Extents {
        n,
        n_l,
        n_r,
        ni,
        li,
        ri,
        ..
    } = *x;
    let (n2, pairs) = (n * n, n_r * n_l);
    // H_l = F G_l, n × rows a free orbital l: (n, Q, l) at n + n_ao
    // (Q + rows l).
    gpu.gemm_strided_batched(
        OP_N,
        OP_N,
        ni,
        r,
        ri,
        1.0,
        factor,
        ni,
        0,
        &part(&work.g, 0, rows * pairs),
        ri,
        i64::from(ri) * i64::from(r),
        0.0,
        &mut part_mut(&mut work.half, 0, rows * n * n_l),
        ni,
        i64::from(ni) * i64::from(r),
        li,
    )?;
    // Λ += [B_1 … B_rows] H, the squares side by side against the
    // stack.
    let ni_r = blas_extent("n * rows", n * rows)?;
    gpu.gemm(
        OP_N,
        OP_N,
        ni,
        li,
        ni_r,
        1.0,
        &part(squares, 0, rows * n2),
        ni,
        &part(&work.half, 0, rows * n * n_l),
        ni_r,
        1.0,
        &mut work.lambda,
        ni,
    )
}

#[cfg(test)]
mod tests {
    //! The call's batches against its ERI buffer, and the plan's refusal
    //! (host arithmetic, no device).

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

    /// The call's bytes: a batch of `rows` aux rows takes
    /// `rows (n_col + n_ao² + n_r n_l + n_ao n_l)` doubles of the ERI
    /// buffer beside what does not grow with it, at either order of
    /// water's four active occupied orbitals and its nineteen virtuals,
    /// widest at Λᵛ, `n_l = n_vir`. [`EriManager::lambda_least`] holds a
    /// batch of one row and a byte less of either kind none (the call's
    /// `Unsupported`); a room for three rows gives three, and a wide room
    /// no more than the J/K width. A plan at the least limit is taken, one
    /// with the key unset too, and one a byte under it is refused
    /// `Unsupported`, naming `[eri] mem_per_gpu`, its value and the bytes
    /// the least takes.
    #[test]
    fn the_least_holds_a_batch_of_one_row_and_a_plan_a_byte_under_is_refused() {
        let d = &water();
        let (n, n_col) = (d.n_ao, d.n_col);
        for blocks in [(19, 4), (4, 19)] {
            let (n_r, n_l) = blocks;
            let least = EriManager::lambda_least(d, blocks);
            let three = lambda_layout(d, 3, blocks);
            // Two more rows, to the alignment of the buffer's eight
            // regions, 256 bytes each.
            let grows = 2 * 8 * (n_col + n * n + n_r * n_l + n * n_l);
            assert!(
                three.r.bytes().abs_diff(least.0 + grows) <= 8 * 256,
                "{blocks:?}: {} against {}",
                three.r.bytes(),
                least.0 + grows
            );
            let width = |room| batch_width(d, blocks, 7, room);
            assert_eq!(width(least), Some(1));
            assert_eq!(width((least.0 - 1, least.1)), None);
            assert_eq!(width((least.0, least.1 - 1)), None);
            assert_eq!(width((three.r.bytes(), three.p.bytes())), Some(3));
            assert_eq!(width((usize::MAX, usize::MAX)), Some(7));

            let limit = least.0 as u64;
            EriManager::lambda_fits(d, blocks, Some(limit)).expect("the least limit holds a batch");
            EriManager::lambda_fits(d, blocks, None).expect("an unset key is raised to the least");
            let error = EriManager::lambda_fits(d, blocks, Some(limit - 1))
                .expect_err("a byte under the least");
            assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
            let text = error.to_string();
            assert!(
                text.contains(&format!("[eri] mem_per_gpu = {}:", limit - 1))
                    && text.contains(&format!("takes {limit} bytes of the ERI buffer")),
                "{text}"
            );
        }
        assert!(
            EriManager::lambda_least(d, (4, 19)).0 > EriManager::lambda_least(d, (19, 4)).0,
            "the widest is the pass with the virtuals free"
        );
    }
}

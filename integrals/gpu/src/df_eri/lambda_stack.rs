//! A three-index density against AO B through each factor of a stack
//! across every GPU: its layout, its batch width and
//! [`EriManager::lambda_stack`], a caller's host slab over two blocks of
//! orbitals contracted with B's rows half-transformed by each of `m`
//! factors, one pass over B for the whole stack (`docs/cubic.md`, "The
//! manager's calls"). A sibling of [`EriManager::lambda`] (`lambda.rs`),
//! which takes one factor and carries the slab through it first: the same
//! walk over B's rows, every GPU over its share, its resident rows
//! gathered where they lie and the rest streamed from B's host copy.

use std::ops::Range;
use std::sync::PoisonError;

use contracts::requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::chunk_ranges;
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceTenant, LockId, ManagerId, PinnedTenant, widest_in};
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, OP_N, OP_T, Part, Stream, blas_extent, part, part_mut,
};
use fb_core_gpu::flow::{Held, fan_out};
use fb_integrals_sys::gather_tables;

use super::fragments::broadcast;
use super::lambda::{Batch, Ends, Share, Squares, Up, batch_squares};
use super::layout::Regions;
use super::manager::GpuState;
use super::pass::pair_columns;
use super::{EriDims, EriManager, GPU0};

/// The ERI buffer and its staging during the call, at aux batches of at
/// most `rows` rows: the gather weights (the J/K call's first region,
/// written by the build), the gather tables, one batch's packed rows, its
/// squares, its rows of the caller's slab, their half-transform by the
/// stack `B_Q F`, the GPU's Λ for every factor, and a GPU's copy of the
/// stack (read by a GPU past gpu0); pinned, the tables, the packed rows
/// and the slab's rows on their way up, Λ on its way down, and gpu0's host
/// end of the copy.
struct StackLayout {
    r: Regions,
    p: Regions,
    weights: usize,
    tables: usize,
    staging: usize,
    squares: usize,
    slab: usize,
    half: usize,
    lambda: usize,
    stack: usize,
    h_tables: usize,
    h_packed: usize,
    h_slab: usize,
    h_lambda: usize,
    h_copy: usize,
}

/// The layout at `rows`, for a slab over `n_r` half-transformed and `n_l`
/// free orbitals and a stack of `m` factors: the same on any number of
/// GPUs, the copy's room always there.
fn stack_layout(d: &EriDims, rows: usize, (n_r, n_l, m): (usize, usize, usize)) -> StackLayout {
    let (n, n_col) = (d.n_ao, d.n_col);
    let (mut r, mut p) = (Regions::default(), Regions::default());
    StackLayout {
        weights: r.add::<f64>(n_col),
        tables: r.add::<i32>(2 * n_col),
        staging: r.add::<f64>(rows * n_col),
        squares: r.add::<f64>(rows * n * n),
        slab: r.add::<f64>(rows * n_r * n_l),
        half: r.add::<f64>(rows * n * m * n_r),
        lambda: r.add::<f64>(n * n_l * m),
        stack: r.add::<f64>(n * m * n_r),
        h_tables: p.add::<i32>(2 * n_col),
        h_packed: p.add::<f64>(rows * n_col),
        h_slab: p.add::<f64>(rows * n_r * n_l),
        h_lambda: p.add::<f64>(n * n_l * m),
        h_copy: p.add::<f64>(n * m * n_r),
        r,
        p,
    }
}

/// The aux batch width of the call, in rows of B: the widest whose layout
/// fits `room`, an ERI buffer's and its pinned staging's bytes, never past
/// `jk_width` (a share, and what one pinned buffer of a pass holds) nor
/// past a batch's squares or half-transform an `i32` counts; `None` when a
/// batch of one row does not fit.
fn stack_rows(
    d: &EriDims,
    (n_r, n_l, m): (usize, usize, usize),
    jk_width: usize,
    room: (usize, usize),
) -> Option<usize> {
    let fits = |w| {
        let l = stack_layout(d, w, (n_r, n_l, m));
        l.r.bytes() <= room.0 && l.p.bytes() <= room.1
    };
    let per_row = d.n_ao * d.n_ao.max(m * n_r).max(n_r * n_l);
    let most = jk_width.min(i32::MAX as usize / per_row.max(1)).max(1);
    let w = widest_in(1, most, &fits).unwrap_or(1);
    fits(w).then_some(w)
}

impl EriManager {
    /// The `(device, pinned)` bytes of [`Self::lambda_stack`] over a slab
    /// of `(n_r, n_l)` orbitals and a stack of `m` factors at aux batches
    /// of one row: what a plan that calls it hands [`Self::new`] as its
    /// `least`, so the ERI buffer and its staging hold a batch. It holds
    /// the call on any number of GPUs: with room for a copy of the stack
    /// and for its host end.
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
    /// // Oxygen's five occupied orbitals half-transformed by each of three
    /// // factors, three coordinates' pairs left free.
    /// let one = EriManager::lambda_stack_least(&dims, (5, 15), 1);
    /// let three = EriManager::lambda_stack_least(&dims, (5, 15), 3);
    /// assert!(one.0 < three.0 && one.1 < three.1);
    /// ```
    #[must_use]
    pub fn lambda_stack_least(
        dims: &EriDims,
        (n_r, n_l): (usize, usize),
        m: usize,
    ) -> (usize, usize) {
        let l = stack_layout(dims, 1, (n_r, n_l, m));
        (l.r.bytes(), l.p.bytes())
    }

    /// A three-index density against AO B through each factor of a stack:
    /// for a host slab `G` over two blocks of orbitals and `m` factors
    /// `F_x` of its first block,
    ///
    /// ```text
    /// Λ^x_ml = Σ_Q Σ_r (B_Q F_x)_mr G_Q,rl,   x = 0 … m − 1
    /// ```
    ///
    /// with `B_Q` row `Q` of B as a square matrix, left in `into` on the
    /// host, each `Λ^x` `n_ao × n_l` column-major at `n_ao n_l x`; the aux
    /// batch width it ran at is returned, in rows of B, a measurement.
    /// `slab` is `G`, `n_aux × n_r × n_l`, element `(Q, r, l)` at `Q +
    /// n_aux (r + n_r l)`, [`Self::lambda`]'s, and `stack` is the factors
    /// side by side, `n_ao × m n_r` column-major on gpu0. Where
    /// [`Self::lambda`] carries the slab through its one factor first, `B_Q
    /// (F G_Q)`, this half-transforms B by the whole stack, `(B_Q F) G_Q`:
    /// one pass over B for every factor, `n_aux n_ao² m n_r` products for
    /// the half-transforms and `n_aux n_ao n_r n_l m` for the contraction.
    /// The cubic's E0 calls it a run of coordinates at a time
    /// (`docs/cubic.md`, "The manager's calls"): the left factors `C U^x_o`
    /// the stack, the run's `ṽ^z` the slab, `n_r = n_occ` and `n_l = n_occ
    /// 3 s`. It takes no lock: the GPU guards and the manager's come in
    /// `held`, as for [`Self::build_jk`]; `dims` and `basis` are the ones
    /// the manager was made and built for. It reads the slab and the stack
    /// and writes every element of `into`, and keeps nothing of the
    /// caller's. The resident rows of B stay held: nothing of the
    /// manager's is released.
    ///
    /// # The pass
    ///
    /// Every GPU takes its share of B's rows, the J/K call's, in aux
    /// batches of as many rows as the ERI buffer and its staging hold
    /// beside the stack and its Λ, never past [`Self::jk_width`]. One room
    /// on each GPU: a batch's copies wait for the compute before it.
    ///
    /// 0. **The stack crosses through the host**, on several GPUs: it is
    ///    downloaded from gpu0 behind the caller's work and its one host
    ///    end uploaded to every other GPU, as a J/K call's densities are.
    ///    Each GPU's Λ is zeroed.
    /// 1. **The gather.** A batch's packed rows are spread into squares
    ///    `B_Q` by the J/K call's gather on the GPU's first ring stream:
    ///    its rows resident on that GPU ([`Self::resident_rows`], the first
    ///    of its share, made whole there first on several GPUs if no
    ///    reader has, "The host copy", on [`EriManager`]) where they lie,
    ///    the rest uploaded first from the host copy.
    /// 2. **The slab's rows go up**, the host copying the batch's rows of
    ///    every `(r, l)` column into its pinned staging, `(Q, r, l)` at `Q
    ///    + rows (r + n_r l)`.
    /// 3. **Two gemms** on the GPU's stream. The batch's squares side by
    ///    side, `n_ao × (n_ao rows)`, transposed against the stack: since
    ///    each `B_Q` is symmetric that is `B_Q F`, element `(μ, c)` left at
    ///    `μ + n_ao (Q + rows c)` for column `c` of the stack, so each factor's
    ///    half-transforms are one `n_ao × (rows n_r)` matrix over `(Q, r)`.
    ///    Then a strided-batched gemm, a factor each, of that matrix
    ///    against the slab's rows, `(rows n_r) × n_l`, added to the GPU's
    ///    `Λ^x`.
    /// 4. **Each GPU's Λ comes down** on its ring stream behind its last
    ///    batch, and the host adds them into `into` in GPU order.
    ///
    /// **Resident rows.** A batch's rows are the same doubles on its GPU
    /// whether they lay there or went up, so Λ depends on which rows are
    /// resident not at all, and on the batch width and the number of GPUs
    /// only through the order the aux sum is taken in: each element is a
    /// sum over `n_aux n_ao n_r` terms, to that rounding.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure. `Unsupported`,
    /// naming `[eri] mem_per_gpu` and the bytes, before anything is
    /// enqueued, when no batch of one aux row fits the ERI buffer and its
    /// staging: the manager was not made with [`Self::lambda_stack_least`].
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If a guard of [`Self::b`] or [`Self::b32`] is
    /// held across the call that fills the resident rows and gives the
    /// host copy back.
    #[requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao)),
        "n_ao² is a 32-bit extent"
    )]
    #[requires(
        le!(1, m) && le!(1, n_r) && eq!(Some(stack.len()), dims.n_ao.checked_mul(m * n_r)),
        "the stack is n_ao × m n_r, m and n_r at least 1"
    )]
    #[requires(
        fits_i32!(dims.n_ao.checked_mul(m * n_r)),
        "the stack's columns and the half-transforms' rows are 32-bit extents"
    )]
    #[requires(
        le!(1, n_l) && eq!(Some(into.len()), dims.n_ao.checked_mul(n_l * m)),
        "Λ is n_ao × n_l a factor, n_l at least 1"
    )]
    #[requires(
        fits_i32!(dims.n_ao.checked_mul(n_l)),
        "Λ's columns are 32-bit extents"
    )]
    #[requires(
        eq!(
            Some(slab.len()),
            dims.n_aux.checked_mul(n_r).and_then(|len| len.checked_mul(n_l))
        ),
        "the slab is n_aux × n_r × n_l"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        le!(Self::lambda_stack_least(dims, (n_r, n_l), m).0, self.least.0)
            && le!(Self::lambda_stack_least(dims, (n_r, n_l), m).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn lambda_stack(
        &self,
        dims: &EriDims,
        basis: &BasisSet,
        held: &mut Held<'_>,
        (slab, n_l): (&[f64], usize),
        (stack, n_r, m): (Part<'_, f64>, usize, usize),
        into: &mut [f64],
    ) -> Result<usize> {
        let d = dims;
        let n = d.n_ao;
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();
        let room = (state[GPU0].buf.len(), state[GPU0].pinned.len());
        let Some(width) = stack_rows(d, (n_r, n_l, m), self.jk_width, room) else {
            let least = Self::lambda_stack_least(d, (n_r, n_l), m);
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu: a three-index density of {n_r} × {n_l} orbitals against B \
                 through a stack of {m} factors takes {} bytes of the ERI buffer and {} of its \
                 pinned staging at aux batches of one row, and they hold {} and {}; raise it, \
                 and make the manager with EriManager::lambda_stack_least",
                least.0, least.1, room.0, room.1
            )));
        };
        let l = stack_layout(d, width, (n_r, n_l, m));
        // The tenants of this call may lie where the last call's did,
        // which a GPU's stream may still read, and gpu0's stream holds the
        // caller's work on the stack: every GPU's first ring stream is
        // forked behind that work before it reads it or writes the buffer.
        for (gpu, st) in gpus.iter().zip(state.iter()) {
            st.ring[0].fork_from(gpu.stream())?;
        }
        // The resident rows whole on every GPU, the first reader since a
        // build on several GPUs.
        self.b.fill(&mut state)?;
        // The stack to the other GPUs through the host.
        if n_gpus > 1 {
            let (device, host) = (
                l.r.span::<f64>(l.stack, n * m * n_r),
                l.p.span::<f64>(l.h_copy, n * m * n_r),
            );
            broadcast(&mut state, &stack, &device, &host)?;
        }

        // Every GPU's share of B's rows, the J/K call's, whose first rows
        // are its resident ones; the rest are in the host copy.
        let shares: Vec<Range<usize>> = (0..n_gpus).map(|g| self.b.share(g, n_gpus)).collect();
        {
            let host = self.b.host.read().unwrap_or_else(PoisonError::into_inner);
            let b: &[f64] = &host;
            let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
                .zip(&shares)
                .collect();
            let (l, resident) = (&l, &self.b.resident);
            let pass = Pass {
                d,
                basis,
                l,
                rows_max: width,
                slab,
                n_l,
                stack,
                n_r,
                m,
            };
            fan_out(work, |((gpu, st), share)| {
                let share = Share {
                    b,
                    rows: share.clone(),
                    on_card: resident[gpu.gpu()],
                };
                gpu_lambda_stack(&pass, &share, gpu, st)
            })?;
        }
        // Each GPU's Λ is home in its pinned staging: added in GPU order.
        into.fill(0.0);
        for st in state.iter_mut() {
            let part = st.pinned.tenant(&l.p.span::<f64>(l.h_lambda, n * n_l * m));
            for (sum, x) in into.iter_mut().zip(part.iter()) {
                *sum += x;
            }
        }
        Ok(width)
    }
}

/// The call on one GPU, over its `share` of B's rows, the first `on_card`
/// of them resident on it and the rest read from `b`, the host copy:
/// batches of `rows_max` rows, each gathered into squares, its resident
/// rows where they lie and the rest up first, its rows of `slab` up
/// beside them, half-transformed by the stack and contracted with the
/// slab's rows into the GPU's Λ by two gemms; Λ is brought down into this
/// GPU's pinned staging at the end, where the caller reads it. gpu0 reads
/// the caller's stack, every other GPU its copy in `l`.
fn gpu_lambda_stack(
    pass: &Pass<'_>,
    share: &Share<'_>,
    gpu: &GpuResources,
    st: &mut GpuState,
) -> Status {
    let (d, l, rows_max) = (pass.d, pass.l, pass.rows_max);
    let (n_l, n_r, m) = (pass.n_l, pass.n_r, pass.m);
    let (n, n_col) = (d.n_ao, d.n_col);
    let (n2, pairs, cols) = (n * n, n_r * n_l, m * n_r);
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
        half: buf.tenant(&l.r.span::<f64>(l.half, rows_max * n * cols)),
        lambda: buf.tenant(&l.r.span::<f64>(l.lambda, n * n_l * m)),
    };
    let t_dev = buf.tenant(&l.r.span::<i32>(l.tables, 2 * n_col));
    let copy = (gpu.gpu() != GPU0).then(|| buf.tenant(&l.r.span::<f64>(l.stack, n * cols)));
    let stack = match &copy {
        Some(copy) => part(copy, 0, n * cols),
        None => pass.stack,
    };

    // The gather tables, checked and uploaded once on the ring stream,
    // which every gather launches on, behind the caller's work.
    let mut h_t = pinned.tenant(&l.p.span::<i32>(l.h_tables, 2 * n_col));
    pair_columns(d, pass.basis, |c, mm, nn, _| {
        h_t[c] = mm;
        h_t[n_col + c] = nn;
    });
    let (gather, tables_up) = gather_tables(up, (n, n_col), h_t, t_dev)?;
    drop(ring_wait!(tables_up)?);
    let mut ends = Ends {
        packed: Some(pinned.tenant(&l.p.span::<f64>(l.h_packed, rows_max * n_col))),
        slab: Some(pinned.tenant(&l.p.span::<f64>(l.h_slab, rows_max * pairs))),
    };
    // Λ from zero, on the ring stream, which the first batch's gemms wait
    // for.
    up.zero(&mut work.lambda)?;

    // The extents the BLAS takes: `lambda_stack`'s contracts hold n_ao²,
    // n_ao m n_r and n_ao n_l, and so each of these, to an i32, and a
    // batch's rows are cut to hold their squares, half-transforms and
    // slab rows in one.
    let x = Extents {
        n,
        pairs,
        cols,
        ni: blas_extent("n", n)?,
        li: blas_extent("n_l", n_l)?,
        ci: blas_extent("cols", cols)?,
        mi: blas_extent("m", m)?,
    };
    // A batch of the share's rows at a time: its resident rows gathered
    // where they lie, the rest up and gathered after them, its rows of the
    // slab up, then the two gemms into Λ.
    for cut in chunk_ranges(share.rows.clone(), rows_max) {
        let (p0, rows) = (cut.start, cut.len());
        let rr = blas_extent("rows * n_r", rows * n_r)?;
        let here = (share.rows.start + share.on_card)
            .saturating_sub(p0)
            .min(rows);
        let batch = Batch { p0, rows, here };
        let packed_up = batch_squares(up, &gather, &mut sq, share, &batch, &mut ends.packed)?;
        let g_up = slab_rows(
            up,
            d.n_aux,
            pairs,
            pass.slab,
            &batch,
            &mut work.g,
            &mut ends.slab,
        )?;
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        contracted(gpu, &x, rows, rr, &stack, &sq.squares, &mut work)?;
        // The next batch's uploads and gather, and Λ's way down, behind
        // the compute, so the room is free; the host ends come home.
        ring.fork_from(gpu.stream())?;
        ends.slab = Some(match packed_up {
            Some(packed_up) => {
                let (rows_of_g, packed) = ring_wait!(g_up.join(packed_up)?)?;
                ends.packed = Some(packed);
                rows_of_g
            }
            None => ring_wait!(g_up)?,
        });
    }
    drop(gather);
    // Λ down on the ring stream, forked behind the last batch's compute.
    let h_lambda = pinned.tenant(&l.p.span::<f64>(l.h_lambda, n * n_l * m));
    drop(ring_wait!(up.download(h_lambda, &work.lambda)?)?);
    // The pass joins the manager's stream before it returns: the wrapper
    // does not know it.
    ring.record_join()?;
    ring.join_into(gpu.stream())
}

/// What every GPU's pass of one call reads: the dimensions, the layout at
/// batches of `rows_max` rows, the caller's `slab` of `n_l` free orbitals,
/// and its `stack` of `m` factors of `n_r` columns each.
struct Pass<'a> {
    d: &'a EriDims,
    basis: &'a BasisSet,
    l: &'a StackLayout,
    rows_max: usize,
    slab: &'a [f64],
    n_l: usize,
    stack: Part<'a, f64>,
    n_r: usize,
    m: usize,
}

/// A pass's tenants past the squares: a batch's rows of the slab `g`,
/// their half-transform by the stack, and the GPU's Λ for every factor.
struct Work {
    g: DeviceTenant<f64>,
    half: DeviceTenant<f64>,
    lambda: DeviceTenant<f64>,
}

/// A pass's extents: `pairs = n_r n_l` and `cols = m n_r`.
///
/// `ni`, `li`, `ci` and `mi` are `n`, `n_l`, `cols` and `m` as the BLAS
/// takes them.
struct Extents {
    n: usize,
    pairs: usize,
    cols: usize,
    ni: i32,
    li: i32,
    ci: i32,
    mi: i32,
}

/// The slab's rows of a batch, `(Q, r, l)` at `Q + n_aux (r + n_r l)`, to
/// `Q + rows (r + n_r l)` in their host end and up into `g`, `pairs` columns.
fn slab_rows<'s>(
    up: &'s Stream,
    q: usize,
    pairs: usize,
    slab: &[f64],
    batch: &Batch,
    g: &mut DeviceTenant<f64>,
    h_g: &mut Option<PinnedTenant<f64>>,
) -> Result<Up<'s>> {
    let (p0, rows) = (batch.p0, batch.rows);
    let mut rows_of_g = h_g.take().expect("the slab's host end is home");
    for (column, to) in slab.chunks(q).zip(rows_of_g.chunks_mut(rows)) {
        to.copy_from_slice(&column[p0..p0 + rows]);
    }
    up.upload(&mut part_mut(g, 0, rows * pairs), rows_of_g)
}

/// A batch's two gemms into Λ, `rr` its `rows n_r` as the BLAS takes it:
/// `B_Q F` for the batch at once, then each factor's half-transforms
/// against the slab's rows.
fn contracted(
    gpu: &GpuResources,
    x: &Extents,
    rows: usize,
    rr: i32,
    stack: &Part<'_, f64>,
    squares: &DeviceTenant<f64>,
    work: &mut Work,
) -> Status {
    let Extents {
        n,
        pairs,
        cols,
        ni,
        li,
        ci,
        mi,
    } = *x;
    // B_Q F for the batch at once: [B_1 … B_rows]ᵀ F, each B_Q
    // symmetric, (μ, Q, c) at μ + n_ao (Q + rows c).
    let ni_r = blas_extent("n * rows", n * rows)?;
    gpu.gemm(
        OP_T,
        OP_N,
        ni_r,
        ci,
        ni,
        1.0,
        &part(squares, 0, rows * n * n),
        ni,
        stack,
        ni,
        0.0,
        &mut part_mut(&mut work.half, 0, rows * n * cols),
        ni_r,
    )?;
    // Λ^x += Σ_(Q, r) (B_Q F_x)_(μ, r) G_Q,rl, a factor each: its
    // half-transforms are n_ao × (rows n_r) at n_ao rows n_r x.
    gpu.gemm_strided_batched(
        OP_N,
        OP_N,
        ni,
        li,
        rr,
        1.0,
        &part(&work.half, 0, rows * n * cols),
        ni,
        i64::from(ni) * i64::from(rr),
        &part(&work.g, 0, rows * pairs),
        rr,
        0,
        1.0,
        &mut work.lambda,
        ni,
        i64::from(ni) * i64::from(li),
        mi,
    )
}

#[cfg(test)]
mod tests {
    //! The call's batches against its ERI buffer (host arithmetic, no
    //! device).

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

    /// The call's bytes: a batch of `rows` aux rows takes `rows (n_col +
    /// n_ao² + n_r n_l + n_ao m n_r)` doubles of the ERI buffer beside
    /// what does not grow with it, water's five occupied orbitals against
    /// three coordinates' pairs and a stack of its nine coordinates.
    /// [`EriManager::lambda_stack_least`] holds a batch of one row and a
    /// byte less of either kind none (the call's `Unsupported`); a room
    /// for three rows gives three, and a wide room no more than the J/K
    /// width.
    #[test]
    fn the_least_holds_a_batch_of_one_row() {
        let d = &water();
        let (n, n_col) = (d.n_ao, d.n_col);
        let (n_r, n_l, m) = (5, 15, 9);
        let least = EriManager::lambda_stack_least(d, (n_r, n_l), m);
        let three = stack_layout(d, 3, (n_r, n_l, m));
        // Two more rows, to the alignment of the buffer's eight regions,
        // 256 bytes each.
        let grows = 2 * 8 * (n_col + n * n + n_r * n_l + n * m * n_r);
        assert!(
            three.r.bytes().abs_diff(least.0 + grows) <= 8 * 256,
            "{} against {}",
            three.r.bytes(),
            least.0 + grows
        );
        let width = |room| stack_rows(d, (n_r, n_l, m), 7, room);
        assert_eq!(width(least), Some(1));
        assert_eq!(width((least.0 - 1, least.1)), None);
        assert_eq!(width((least.0, least.1 - 1)), None);
        assert_eq!(width((three.r.bytes(), three.p.bytes())), Some(3));
        assert_eq!(width((usize::MAX, usize::MAX)), Some(7));
    }
}

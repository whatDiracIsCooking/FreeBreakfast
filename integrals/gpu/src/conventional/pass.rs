//! The triangle pass (`docs/conventional_eri.md`, "The pass"): `y = S x`
//! for a symmetric slab `S` over packed pairs, stored as its lower
//! triangle, and one packed vector or several, a row batch at a time; or
//! `y = G x_G + X x_X`, both slabs in one pass into one `y`.
//!
//! A row batch `start..end` on a GPU is its `(end − start) × end`
//! rectangle, row `r` at `(r − start) · end` ("The layout"): read
//! column-major it is `Tᵀ`, an `end × (end − start)` matrix at leading
//! dimension `end`, its first `start` rows `Lᵀ` and the rest the diagonal
//! square `Q`, whose read half is then its upper triangle. So, with `x`
//! and `y` `n_pp × k` column-major,
//!
//! ```text
//! y[start..end] += L x[0..start]       gemv, transposed (gemm)
//! y[0..start]   += Lᵀ x[start..end]    gemv (gemm)
//! y[start..end] += Q x[start..end]     symv over Q's upper half as stored (symm)
//! ```
//!
//! An fp32 pass ([`Element`] `f32`) reads the slabs' fp32 copies through
//! the same lines in `f32`, its vectors cast once on each GPU; each
//! batch's products are formed apart, at `beta = 0`, and folded into the
//! fp64 fragment by the mixed-precision axpy, so an `f32` sum spans one
//! batch of one slab at most and the rest is fp64, as the density-fitted
//! fp32 pass's ("The fp32 copy"). A slab held in `f64` alone is passed in
//! `f32` too, its rows cast as they are staged into the ring's pinned
//! ends ([`Element::of`]): the explicit orbital Hessian's fp32 products
//! (`docs/hessian.md`, "The solver").

use std::ops::Range;

use contracts::debug_requires;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::{DeviceBuf, DeviceTenant, PinnedTenant, Plain};
use fb_core_gpu::device::{
    Blas, DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, Part, PartMut, part, part_mut,
    wwr_blas_fill_mode, wwr_blas_operation, wwr_blas_side_mode,
};
use fb_core_gpu::flow::fan_out;

use super::pidx;
use super::rows::{GpuRows, rectangle};
use crate::df_eri::{Fragment, GPU0, GpuState, Regions, broadcast, reduce, rotate};

/// A pass's tenants of each GPU's ERI buffer and pinned staging: its
/// vectors' copy and its fragment, their host ends for the broadcast and
/// the reduce, and each ring buffer's rectangle and its pinned end; and
/// after them on every GPU, read on gpu0 alone, a product's own: the two
/// `n_ao × n_ao` matrices a density is combined and packed in, the packed
/// vectors and the packed products (`ConventionalManager::build_jk`); and
/// last, for a plan with the fp32 copies, an fp32 pass's vectors and one
/// batch's products in `f32` on every GPU.
pub(crate) struct PassLayout {
    pub(crate) r: Regions,
    pub(crate) p: Regions,
    x: usize,
    y: usize,
    h_x: usize,
    h_y: usize,
    ring: Vec<usize>,
    h_ring: Vec<usize>,
    /// The product's matrices, its vectors and its products, on gpu0.
    pub(crate) dense: [usize; 2],
    pub(crate) xs: usize,
    pub(crate) ys: usize,
    /// The vectors' length, `n_pp`, their count a slab, and the slabs.
    pub(crate) n_pp: usize,
    pub(crate) k: usize,
    pub(crate) slabs: usize,
    /// The elements of the largest streamed rectangle.
    most: usize,
    /// An fp32 pass's vectors and a batch's products, `f32`: with the
    /// fp32 copies alone.
    x32: Option<usize>,
    y32: Option<usize>,
}

impl PassLayout {
    /// The elements of every slab's vectors, `x`: `slabs · k · n_pp`.
    pub(crate) fn x_len(&self) -> usize {
        self.slabs * self.y_len()
    }

    /// The elements of the products, `y`: `k · n_pp`.
    pub(crate) fn y_len(&self) -> usize {
        self.k * self.n_pp
    }
}

/// A pass's layout through `slabs` slabs, `k` vectors each, over a slab
/// of `n_pp` rows (the `n_ao (n_ao + 1) / 2` packed pairs of `n_ao`
/// functions, or any other row axis), with gpu0's two dense matrices of
/// `dense` elements each (`n_ao²` for the conventional ERI's products, 0
/// for a caller that packs nothing), at a ring of `depth` buffers each
/// holding a rectangle of `most` elements, and with `fp32` an fp32 pass's
/// tenants after them; without it the layout is the one a plan without
/// the fp32 copies has. An fp32 pass's ring holds its `f32` rectangles in
/// the same regions.
pub(crate) fn pass_layout(
    (n_pp, dense): (usize, usize),
    (slabs, k): (usize, usize),
    most: usize,
    depth: usize,
    fp32: bool,
) -> PassLayout {
    let (mut r, mut p) = (Regions::default(), Regions::default());
    let (x_len, y_len) = (slabs * k * n_pp, k * n_pp);
    let (x, y) = (r.add::<f64>(x_len), r.add::<f64>(y_len));
    let (h_x, h_y) = (p.add::<f64>(x_len), p.add::<f64>(y_len));
    let ring = (0..depth).map(|_| r.add::<f64>(most)).collect();
    let h_ring = (0..depth).map(|_| p.add::<f64>(most)).collect();
    let dense = [r.add::<f64>(dense), r.add::<f64>(dense)];
    let (xs, ys) = (r.add::<f64>(x_len), r.add::<f64>(y_len));
    let (x32, y32) = if fp32 {
        (Some(r.add::<f32>(x_len)), Some(r.add::<f32>(y_len)))
    } else {
        (None, None)
    };
    PassLayout {
        r,
        p,
        x,
        y,
        h_x,
        h_y,
        ring,
        h_ring,
        dense,
        xs,
        ys,
        n_pp,
        k,
        slabs,
        most,
        x32,
        y32,
    }
}

/// One slab's two homes, as a pass reads them: its resident rows on each
/// GPU in the pass's precision `T`, or none for a slab every GPU streams
/// whole, and its packed rows on the host in `S`, `T` or an `f64` slab an
/// fp32 pass casts as it stages its rows.
pub(crate) type Homes<'a, T, S = T> = (&'a [DeviceBuf<T>], &'a [S]);

/// The precision a pass reads its slabs in: `f64`, each batch's products
/// onto the fp64 fragment, or `f32`, the fp32 copies, each batch's
/// products formed apart in `f32` and folded into the fp64 fragment.
pub(crate) trait Element: Blas + Plain + Into<f64> {
    /// `0` and `1` in the precision: BLAS's `beta` and `alpha`.
    const ZERO: Self;
    const ONE: Self;

    /// A host row's element in the precision, as a streamed batch is
    /// staged: itself in `f64`, rounded once in `f32`.
    fn of(x: f64) -> Self;

    /// The pass's vectors on a GPU in the precision: `x` itself in `f64`,
    /// and in `f32` its cast into the layout's `x32` tenant of `buf`, on
    /// `gpu`'s stream.
    ///
    /// # Errors
    /// The cast's failure.
    fn vectors<'a>(
        gpu: &GpuResources,
        x: Part<'a, f64>,
        buf: &mut DeviceBuf<u8>,
        l: &PassLayout,
    ) -> Result<VectorsIn<'a, Self>>;

    /// One batch `b`'s products through one slab, `t` its rectangle and
    /// `x` the slab's vectors, onto the fp64 fragment `y` on `gpu`'s
    /// stream: in `f64` straight onto it ([`apply`]); in `f32` into the
    /// layout's `y32` tenant of `buf` at `beta = 0`, then each vector's
    /// first `b.end` elements of it folded into `y` by the mixed-precision
    /// axpy, each `f32` widened exactly and added once.
    ///
    /// # Errors
    /// The library's refusal or a launch's failure.
    fn onto(
        gpu: &GpuResources,
        batch: (&Part<'_, Self>, &Range<usize>),
        l: &PassLayout,
        x: &Part<'_, Self>,
        buf: &mut DeviceBuf<u8>,
        y: &mut DeviceTenant<f64>,
    ) -> Status;
}

/// A pass's vectors in its precision: the caller's or the broadcast's in
/// `f64`, or their `f32` cast, which owns its tenant.
pub(crate) enum VectorsIn<'a, T> {
    Wide(Part<'a, T>),
    Cast(DeviceTenant<T>),
}

impl<T> VectorsIn<'_, T> {
    /// The vectors.
    fn part(&self) -> Part<'_, T> {
        match self {
            VectorsIn::Wide(x) => part(x, 0, x.len()),
            VectorsIn::Cast(x) => part(x, 0, x.len()),
        }
    }
}

impl Element for f64 {
    const ZERO: f64 = 0.0;
    const ONE: f64 = 1.0;

    fn of(x: f64) -> f64 {
        x
    }

    fn vectors<'a>(
        _: &GpuResources,
        x: Part<'a, f64>,
        _: &mut DeviceBuf<u8>,
        _: &PassLayout,
    ) -> Result<VectorsIn<'a, f64>> {
        Ok(VectorsIn::Wide(x))
    }

    fn onto(
        gpu: &GpuResources,
        (t, b): (&Part<'_, f64>, &Range<usize>),
        l: &PassLayout,
        x: &Part<'_, f64>,
        _: &mut DeviceBuf<u8>,
        y: &mut DeviceTenant<f64>,
    ) -> Status {
        apply(gpu, t, b, l, x, y, f64::ONE)
    }
}

impl Element for f32 {
    const ZERO: f32 = 0.0;
    const ONE: f32 = 1.0;

    #[allow(
        clippy::cast_possible_truncation,
        reason = "an fp32 pass rounds an f64 slab's rows to f32"
    )]
    fn of(x: f64) -> f32 {
        x as f32
    }

    fn vectors<'a>(
        gpu: &GpuResources,
        x: Part<'a, f64>,
        buf: &mut DeviceBuf<u8>,
        l: &PassLayout,
    ) -> Result<VectorsIn<'a, f32>> {
        // INVARIANT: an fp32 pass runs only on a layout made with `fp32`
        // (`ConventionalManager::build_jk`, the orbital Hessian's product).
        let at = l.x32.expect("an fp32 pass's layout");
        let mut x32 = buf.tenant(&l.r.span::<f32>(at, l.x_len()));
        fb_recipes::cast(gpu, &x, &mut x32)?;
        Ok(VectorsIn::Cast(x32))
    }

    fn onto(
        gpu: &GpuResources,
        (t, b): (&Part<'_, f32>, &Range<usize>),
        l: &PassLayout,
        x: &Part<'_, f32>,
        buf: &mut DeviceBuf<u8>,
        y: &mut DeviceTenant<f64>,
    ) -> Status {
        // INVARIANT: as `vectors`'.
        let at = l.y32.expect("an fp32 pass's layout");
        let mut y32 = buf.tenant(&l.r.span::<f32>(at, l.y_len()));
        apply(gpu, t, b, l, x, &mut y32, f32::ZERO)?;
        for v in 0..l.k {
            let (at, n) = (v * l.n_pp, b.end);
            fb_recipes::axpy(gpu, 1.0, &part(&y32, at, n), &mut part_mut(y, at, n))?;
        }
        Ok(())
    }
}

/// `y = Σ_s S_s x_s` over every GPU in the precision `T` ([`Element`]),
/// each `S_s` a slab of `l.n_pp` rows
/// whose packed rows and resident rows on each GPU are `slabs[s]`, its
/// two homes (`docs/conventional_eri.md`, "The layout"), the host's rows
/// in `S`, each element taken through [`Element::of`] as it is staged,
/// `x` and `y` on gpu0, `x` each slab's `l.k` vectors of `l.n_pp` back to back and `y`
/// `l.k` such vectors, column-major. Each GPU passes over its `rows`, the
/// same for every slab, into a whole fragment of `y` in its ERI buffer,
/// each slab's resident batches where they lie and the rest through its
/// ring ([`gpu_pass`]); `x` crosses to the other GPUs through the host first
/// ([`broadcast`]), and the fragments are summed onto `y` ([`reduce`]): a
/// copy on one GPU, the collectives' sum over a clique, a host sum for
/// logical GPUs sharing a device. Only the rows a GPU streams are read
/// from a slab's host rows. On return every copy of the manager's streams has run; the
/// products are on gpu0's stream, `y` ready behind them.
///
/// The batches' order, their cuts and resident against streamed rows move
/// only rounding, never promised bitwise ("The pass").
///
/// # Errors
/// A copy's failure or the library's refusal.
#[debug_requires(eq!(gpus.len(), state.len()), "one state a GPU")]
#[debug_requires(
    slabs.iter().all(|s| s.0.len() == gpus.len()
        || (s.0.is_empty() && rows.iter().all(|r| r.resident == 0))),
    "each slab's resident rows on every GPU, or none where no row is resident"
)]
#[debug_requires(eq!(slabs.len(), l.slabs), "the slabs the layout is for")]
#[debug_requires(eq!(gpus.len(), rows.len()), "one set of rows a GPU")]
#[debug_requires(eq!(x.len(), l.x_len()), "x holds k vectors a slab")]
#[debug_requires(eq!(y.len(), l.y_len()), "y holds k vectors")]
#[debug_requires(lt!(0, l.k), "at least one vector")]
pub(crate) fn pass<T: Element, S: Copy + Sync + Into<f64>>(
    gpus: &mut [&mut GpuResources],
    state: &mut [GpuState],
    slabs: &[Homes<'_, T, S>],
    rows: &[GpuRows],
    l: &PassLayout,
    x: Part<'_, f64>,
    y: &mut PartMut<'_, f64>,
) -> Status {
    let (x_len, y_len) = (l.x_len(), l.y_len());
    // The ring's first use on each GPU: its streams.
    for (gpu, st) in gpus.iter().zip(state.iter_mut()) {
        if st.ring.len() < l.ring.len() {
            let physical = gpu.physical();
            st.ring = (0..l.ring.len())
                .map(|_| ForkStream::new(physical))
                .collect();
        }
    }
    // The ERI buffer may still be read by the GPU's stream (the last call's
    // fragment on its way to the caller): every manager stream is forked
    // from its GPU's stream before it writes the buffer, and gpu0's first
    // one before it reads `x`.
    for (gpu, st) in gpus.iter().zip(state.iter()) {
        for fork in &st.ring {
            fork.fork_from(gpu.stream())?;
        }
    }
    if gpus.len() > 1 {
        broadcast(state, &x, &l.r.span(l.x, x_len), &l.p.span(l.h_x, x_len))?;
    }
    let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
        .zip(rows)
        .enumerate()
        .map(|(g, w)| {
            let mine: Vec<_> = slabs
                .iter()
                .map(|&(res, host)| (res.get(g), host))
                .collect();
            (w, mine)
        })
        .collect();
    fan_out(work, |(((gpu, st), rows), mine)| {
        let here = (gpu.gpu() == GPU0).then_some(x);
        gpu_pass(gpu, st, &mine, rows, l, here)
    })?;
    let mut fragment = [Fragment::new(
        l.r.span(l.y, y_len),
        l.p.span(l.h_y, y_len),
        y,
    )];
    reduce(gpus, state, &mut fragment)
}

/// One GPU's part of [`pass`]: its fragment of `y` zeroed, then each of its
/// batches of each slab of `slabs`, its resident rows and the host's
/// packed rows, applied to it with that slab's vectors on the GPU's stream
/// ([`Element::onto`]), `here` the caller's `x` on gpu0 and the
/// broadcast's copy on every other GPU, cast once in an fp32 pass
/// ([`Element::vectors`]). A resident batch is read where it lies. A
/// streamed one is expanded from
/// the host's packed rows into its ring buffer's pinned end, row `r` at
/// `(r − start) · end`, the square's upper half left as it was, uploaded on
/// the ring buffer's stream, joined into the GPU's stream for its
/// products, and the ring buffer forked back from it behind them, so its
/// next upload waits for them ([`rotate`]). The fragment is read on the
/// manager's first stream, forked from the GPU's behind the products.
///
/// # Errors
/// A copy's failure or the library's refusal.
#[debug_requires(le!(rows.resident, rows.batches.len()), "the resident batches are batches")]
fn gpu_pass<T: Element, S: Copy + Into<f64>>(
    gpu: &GpuResources,
    st: &mut GpuState,
    slabs: &[(Option<&DeviceBuf<T>>, &[S])],
    rows: &GpuRows,
    l: &PassLayout,
    here: Option<Part<'_, f64>>,
) -> Status {
    let (x_len, y_len) = (l.x_len(), l.y_len());
    let GpuState {
        buf, pinned, ring, ..
    } = st;
    let copy = buf.tenant(&l.r.span::<f64>(l.x, x_len));
    let wide = here.unwrap_or_else(|| part(&copy, 0, x_len));
    let vectors = T::vectors(gpu, wide, buf, l)?;
    let x = vectors.part();
    // Each slab's vectors.
    let xs: Vec<Part<'_, T>> = (0..slabs.len())
        .map(|s| part(&x, s * y_len, y_len))
        .collect();
    let mut y = buf.tenant(&l.r.span::<f64>(l.y, y_len));
    gpu.stream().zero(&mut y)?;
    let (on_gpu, streamed) = rows.batches.split_at(rows.resident);
    let mut at = 0;
    for b in on_gpu {
        for (&(resident, _), x) in slabs.iter().zip(&xs) {
            // INVARIANT: a slab with no resident rows has no resident
            // batch (`pass`'s contract).
            let resident = resident.expect("a resident batch's slab has resident rows");
            let t = part(resident, at, rectangle(b));
            T::onto(gpu, (&t, b), l, x, buf, &mut y)?;
        }
        at += rectangle(b);
    }
    let mut buffers: Vec<DeviceTenant<T>> = (l.ring.iter())
        .map(|&at| buf.tenant(&l.r.span::<T>(at, l.most)))
        .collect();
    let mut homes: Vec<Option<PinnedTenant<T>>> = (l.h_ring.iter())
        .map(|&at| Some(pinned.tenant(&l.p.span::<T>(at, l.most))))
        .collect();
    let ring = &*ring;
    // Each streamed batch of each slab in turn.
    let turns = (streamed.iter()).flat_map(|b| (0..slabs.len()).map(move |k| (k, b)));
    rotate(
        ring.len(),
        turns,
        &mut homes,
        |homes, s, (k, b)| {
            let host = slabs[k].1;
            let fork = &ring[s];
            let n = rectangle(b);
            // INVARIANT: the ring lands a buffer's last copy, bringing its
            // pinned end home, before the buffer's next batch.
            let mut h = homes[s].take().expect("the buffer's pinned end is home");
            for r in b.clone() {
                let to = (r - b.start) * b.end;
                let row = &host[pidx(r, 0)..=pidx(r, r)];
                for (h, &x) in h[to..=to + r].iter_mut().zip(row) {
                    *h = T::of(x.into());
                }
            }
            let up = fork
                .stream()
                .upload(&mut part_mut(&mut buffers[s], 0, n), h)?;
            fork.record_join()?;
            fork.join_into(gpu.stream())?;
            let t = part(&buffers[s], 0, n);
            T::onto(gpu, (&t, b), l, &xs[k], buf, &mut y)?;
            fork.fork_from(gpu.stream())?;
            Ok(up)
        },
        |homes, s, up| {
            homes[s] = Some(ring_wait!(up)?);
            Ok(())
        },
    )?;
    ring[0].fork_from(gpu.stream())
}

/// One batch `b`'s products onto `y` on `gpu`'s stream, `t` its rectangle
/// (the module's three lines): gemv and symv for one vector, gemm and symm
/// for several. A batch at the first row has no `L`. `beta` scales what
/// `y` held where the batch first writes it, rows `0..b.end` of each
/// vector: `1` adds onto it, `0` overwrites it, whatever it held.
///
/// # Errors
/// The library's refusal.
#[debug_requires(eq!(t.len(), rectangle(b)), "t is the batch's rectangle")]
#[debug_requires(le!(b.end, l.n_pp), "the batch is inside the slab")]
fn apply<T: Element>(
    gpu: &GpuResources,
    t: &Part<'_, T>,
    b: &Range<usize>,
    l: &PassLayout,
    x: &impl DeviceSlice<T>,
    y: &mut impl DeviceSliceMut<T>,
    beta: T,
) -> Status {
    let (start, end) = (b.start, b.end);
    let (s, w, e) = (start as i32, b.len() as i32, end as i32);
    let (n_pp, k) = (l.n_pp as i32, l.k as i32);
    let (op_n, op_t) = (
        wwr_blas_operation::WWR_BLAS_OP_N,
        wwr_blas_operation::WWR_BLAS_OP_T,
    );
    let upper = wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_UPPER;
    let one = T::ONE;
    // The square's `beta`: onto what `L x` wrote, when there is an `L`.
    let square = if start > 0 { one } else { beta };
    // The square: Tᵀ's rows from `start` on.
    let q = part(t, start, t.len() - start);
    // x's and y's rows from `start` on, every column.
    let tail = l.n_pp * l.k - start;
    if l.k == 1 {
        if start > 0 {
            let lower = part(x, 0, start);
            gpu.gemv(
                op_t,
                s,
                w,
                one,
                t,
                e,
                &lower,
                beta,
                &mut part_mut(y, start, b.len()),
            )?;
            let rows = part(x, start, b.len());
            gpu.gemv(
                op_n,
                s,
                w,
                one,
                t,
                e,
                &rows,
                beta,
                &mut part_mut(y, 0, start),
            )?;
        }
        let rows = part(x, start, b.len());
        return gpu.symv(
            upper,
            w,
            one,
            &q,
            e,
            &rows,
            square,
            &mut part_mut(y, start, b.len()),
        );
    }
    if start > 0 {
        let mut y_rows = part_mut(y, start, tail);
        gpu.gemm(
            op_t,
            op_n,
            w,
            k,
            s,
            one,
            t,
            e,
            x,
            n_pp,
            beta,
            &mut y_rows,
            n_pp,
        )?;
        let x_rows = part(x, start, tail);
        gpu.gemm(op_n, op_n, s, k, w, one, t, e, &x_rows, n_pp, beta, y, n_pp)?;
    }
    let left = wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT;
    let x_rows = part(x, start, tail);
    let mut y_rows = part_mut(y, start, tail);
    gpu.symm(
        left,
        upper,
        w,
        k,
        one,
        &q,
        e,
        &x_rows,
        n_pp,
        square,
        &mut y_rows,
        n_pp,
    )
}

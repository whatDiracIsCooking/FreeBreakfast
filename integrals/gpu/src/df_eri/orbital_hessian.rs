//! The explicit orbital Hessian: the two-electron part of the CPHF's
//! operator written out from the MO store's blocks into a caller's host
//! triangle, and its product a pass over that triangle
//! (`docs/hessian.md`, "The explicit orbital Hessian"). The triangle is
//! held, batched and passed as the conventional ERI's slabs are
//! (`docs/conventional_eri.md`, "What it holds", "The pass"): packed rows
//! of its lower triangle on the host heap, row batches cut at whole row
//! blocks, each GPU its run of rows cut by area, the vectors broadcast
//! from gpu0 and the fragments reduced onto it, through the manager's ERI
//! buffer, staging and ring.

use std::ops::Range;

use contracts::requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::{chunk_ranges, lower_index, triangle_len, unpack_lower};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceTenant, LockId, ManagerId, widest_in};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, LEFT, OP_N, OP_T, Part, PartMut, blas_extent, part, part_mut,
};
use fb_core_gpu::flow::{Held, fan_out};

use super::layout::Regions;
use super::manager::GpuState;
use super::{EriDims, EriManager, GPU0, PASS_STAGING_BYTES};
use crate::conventional::{
    GpuRows, cut_batches, largest_block, pass, pass_layout, rectangle, runs_by_area,
};
use crate::stride;

/// Where each virtual orbital's row block starts, `n_vo` last: row
/// `(a, i)` is `i + n_occ a`, so a block is one virtual orbital with every
/// occupied one, and a batch a run of virtual orbitals.
pub(super) fn cuts(Orbitals { o, v }: Orbitals) -> Vec<usize> {
    (0..=v).map(|a| a * o).collect()
}

/// The most elements a ring buffer's rectangle takes at `n_vo` rows: the
/// whole triangle's square, what one pinned buffer of a pass holds, or an
/// `i32`, whichever is least.
fn most_cap(n_vo: usize) -> usize {
    (n_vo.saturating_mul(n_vo))
        .min(PASS_STAGING_BYTES / size_of::<f64>())
        .min(i32::MAX as usize)
}

/// The build's tenants of the ERI buffer and its staging at rectangles of
/// `most` elements and aux batches of `rows` rows: the rectangle and its
/// host end, and an aux batch of each block, `(ai|Q)` twice (as stored and
/// with the occupied index fastest), `(ab|Q)` packed and `(ij|Q)`
/// unpacked to its square, with their host ends but the transposed copy's.
struct BuildLayout {
    r: Regions,
    p: Regions,
    rect: usize,
    vo: usize,
    vot: usize,
    vv: usize,
    oo: usize,
    h_rect: usize,
    h_vo: usize,
    h_vv: usize,
    h_oo: usize,
}

fn build_layout(Orbitals { o, v }: Orbitals, most: usize, rows: usize) -> BuildLayout {
    let (n_vo, n_vv) = (v * o, triangle_len(v));
    let (mut r, mut p) = (Regions::default(), Regions::default());
    BuildLayout {
        rect: r.add::<f64>(most),
        vo: r.add::<f64>(rows * n_vo),
        vot: r.add::<f64>(rows * n_vo),
        vv: r.add::<f64>(rows * n_vv),
        oo: r.add::<f64>(rows * o * o),
        h_rect: p.add::<f64>(most),
        h_vo: p.add::<f64>(rows * n_vo),
        h_vv: p.add::<f64>(rows * n_vv),
        h_oo: p.add::<f64>(rows * o * o),
        r,
        p,
    }
}

/// A call's two widths within the room `device` and `pinned`, the ERI
/// buffer's and its staging's bytes, `bytes(most, width)` its tenants':
/// the widest rectangle `most`, from `least` to `most_cap`, whose tenants
/// at a width of one fit half the room (the whole room when half holds
/// none), then the widest width beside it, from one to `width_cap`, within
/// the whole room. Half, so a rectangle never starves the width. `None`
/// when the least rectangle at a width of one does not fit.
fn widths(
    least: usize,
    most_cap: usize,
    width_cap: usize,
    device: usize,
    pinned: usize,
    bytes: &dyn Fn(usize, usize) -> (usize, usize),
) -> Option<(usize, usize)> {
    let room = (device, pinned);
    let within = |share: (usize, usize), m: usize, w: usize| {
        let b = bytes(m, w);
        b.0 <= share.0 && b.1 <= share.1
    };
    if !within(room, least, 1) {
        return None;
    }
    let half = (room.0 / 2, room.1 / 2);
    let share = if within(half, least, 1) { half } else { room };
    let most = widest_in(least, most_cap, |m| within(share, m, 1)).unwrap_or(least);
    let width = widest_in(1, width_cap, |w| within(room, most, w)).unwrap_or(1);
    Some((most, width))
}

impl EriManager {
    /// The `(device, pinned)` bytes of [`Self::orbital_hessian`] and
    /// [`Self::orbital_hessian_product`] at `(n_occ, n_vir)` orbitals and
    /// a ring of `ring`: the larger of each, the build at one aux row and
    /// the product at one column in either precision, each with a ring
    /// buffer holding the last virtual orbital's row block, `n_occ × n_vir
    /// n_occ`, the largest. What a plan that calls them hands
    /// [`Self::new`] as its `least`.
    ///
    /// ```
    /// use fb_integrals::df_eri::EriManager;
    ///
    /// let (device, pinned) = EriManager::orbital_hessian_least((5, 19), 2);
    /// // At least the rectangle of the last row block, five rows of 95.
    /// assert!(device >= 8 * 5 * 95 && pinned >= 8 * 5 * 95);
    /// ```
    #[must_use]
    pub fn orbital_hessian_least((o, v): (usize, usize), ring: usize) -> (usize, usize) {
        let least = largest_block(&cuts(Orbitals { o, v }));
        let b = build_layout(Orbitals { o, v }, least, 1);
        // The fp32 product's layout is the fp64 one's with its `f32`
        // vectors after it.
        let p = pass_layout((v * o, 0), (1, 1), least, ring, true);
        (b.r.bytes().max(p.r.bytes()), b.p.bytes().max(p.p.bytes()))
    }

    /// The explicit orbital Hessian's two-electron part from the MO store
    /// ([`Self::mo_store`]'s `oo`, `vo` and `vv` blocks, `n_aux` rows each)
    /// into `store`, its lower triangle in packed rows:
    ///
    /// ```text
    /// A_ai,bj = 4 (ai|bj) − (ab|ij) − (aj|bi),   (pq|rs) = Σ_Q (pq|Q) (rs|Q)
    /// ```
    ///
    /// row `(a, i)` at `r = i + n_occ a`, its `r + 1` elements, columns
    /// `0..=r`, at `r (r + 1) / 2`: the CPHF's `M = diag(ε_a − ε_i) + A`
    /// with the diagonal left out, so the store depends on the integrals
    /// alone. The aux batch width it ran at is returned, a measurement.
    /// The locks are the caller's, as for [`Self::transform`].
    ///
    /// # The build
    ///
    /// Each GPU builds its run of rows (whole row blocks, cut by the
    /// triangle's area), a row batch at a time in the ERI buffer: the
    /// batch's rectangle zeroed, then for each aux batch the blocks' rows
    /// up from the host, `(ij|Q)` unpacked to its square on the way and
    /// `(ai|Q)` transposed on the GPU, and three products into the
    /// rectangle: one gemm for `4 (ai|bj)` over the batch's rows and every
    /// column before its end, and, for each virtual orbital `a` of the
    /// batch, two strided-batched gemms over its occupied orbitals for
    /// `(ab|ij)` and `(aj|bi)` at `b ≤ a`, every column of the row's lower
    /// triangle and some of the upper one, which no pass reads. The
    /// rectangle then comes down and its rows land in `store`. About
    /// `1.5 n_aux (n_vir n_occ)²` multiply-adds; the blocks stream once a
    /// row batch. Nothing crosses between GPUs, and each element is one
    /// GPU's sum over the aux rows, so the store does not depend on the
    /// GPU count but to the rounding of the gemms' order.
    ///
    /// # Errors
    /// `Unsupported` before anything is enqueued when the ERI buffer and
    /// its staging hold no row block at one aux row (the manager was not
    /// made with [`Self::orbital_hessian_least`]); a copy's or the
    /// library's failure.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not
    /// declare the manager's lock.
    #[requires(
        fits_i32!(v.checked_mul(o)) && fits_i32!(v.checked_mul(v + 1)) && fits_i32!(o.checked_mul(o)),
        "the blocks' rows are 32-bit extents"
    )]
    #[debug_requires(le!(1, o) && le!(1, v), "an occupied and a virtual orbital")]
    #[debug_requires(
        Self::mo_store_lens(dims.n_aux, (o, v))
            .is_some_and(|l| oo.len() == l[0] && vo.len() == l[1] && vv.len() == l[2]),
        "the blocks are mo_store_lens' lengths"
    )]
    #[debug_requires(eq!(store.len(), lower_index(o * v, 0)), "the store is the packed triangle")]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        le!(Self::orbital_hessian_least((o, v), self.depth).0, self.least.0)
            && le!(Self::orbital_hessian_least((o, v), self.depth).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn orbital_hessian(
        &self,
        dims: &EriDims,
        held: &mut Held<'_>,
        (o, v): (usize, usize),
        (oo, vo, vv): (&[f64], &[f64], &[f64]),
        store: &mut [f64],
    ) -> Result<usize> {
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let blocks = Blocks { oo, vo, vv };
        let orbitals = Orbitals { o, v };
        build(&mut gpus, &mut state, orbitals, dims.n_aux, &blocks, store)
    }

    /// `output = M input` for the `m` columns of `input`, side by side,
    /// each `n_vir n_occ` with `U_ai` at `a + n_vir i`: `(ε_a − ε_i) ∘ U`
    /// from `gap`, the differences at `a + n_vir i`, plus `A U` by a pass
    /// over `store`, the triangle [`Self::orbital_hessian`] built. Each run
    /// of columns the ERI buffer holds is transposed on gpu0 into the
    /// store's row order (`i + n_occ a`), passed over every GPU's run of
    /// rows as the conventional ERI's slabs are, every row streamed from
    /// `store` through the GPU's ring (the vectors broadcast from gpu0 and
    /// the fragments summed onto it), and transposed back onto the
    /// diagonal's product, on gpu0's stream. Its order and batch cuts move
    /// only rounding. The locks are the caller's, as for
    /// [`Self::build_jk`].
    ///
    /// With `fp32`, `A U` is the pass's `f32` form, the CPHF's early
    /// sweeps' (`docs/hessian.md`, "The solver"): the store's rows cast to
    /// `f32` as they are staged into the ring, so the stream carries half
    /// the bytes and no `f32` copy of the triangle is held, the columns
    /// cast once on each GPU, and each row batch's `f32` products folded
    /// into the fp64 fragment, so an `f32` sum spans one batch; the
    /// diagonal's term stays fp64.
    ///
    /// # Errors
    /// `Unsupported` before anything is enqueued when the ERI buffer holds
    /// no row block of one column (the manager was not made with
    /// [`Self::orbital_hessian_least`]); a copy's or the library's failure.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not
    /// declare the manager's lock.
    #[requires(
        fits_i32!(v.checked_mul(o)) && fits_i32!(Some(m)),
        "n_vir n_occ and the columns are 32-bit extents"
    )]
    #[debug_requires(le!(1, o) && le!(1, v) && le!(1, m), "an orbital of each kind, a column")]
    #[debug_requires(eq!(store.len(), lower_index(o * v, 0)), "the store is the packed triangle")]
    #[debug_requires(eq!(gap.len(), o * v), "a difference a rotation")]
    #[debug_requires(
        le!(m * o * v, input.len()) && le!(m * o * v, output.len()),
        "m columns in and out"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        le!(Self::orbital_hessian_least((o, v), self.depth).0, self.least.0)
            && le!(Self::orbital_hessian_least((o, v), self.depth).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn orbital_hessian_product(
        &self,
        held: &mut Held<'_>,
        (o, v): (usize, usize),
        store: &[f64],
        gap: &Part<'_, f64>,
        (input, m, fp32): (&Part<'_, f64>, usize, bool),
        output: &mut PartMut<'_, f64>,
    ) -> Status {
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let depth = self.depth;
        let operator = Operator {
            orbitals: Orbitals { o, v },
            store,
            gap,
        };
        let columns = Columns { input, m, fp32 };
        product(&mut gpus, &mut state, depth, &operator, &columns, output)
    }
}

/// [`EriManager::orbital_hessian`] over `gpus` and their `state`, the
/// widths read off gpu0's ERI buffer and staging.
///
/// # Errors
/// [`EriManager::orbital_hessian`]'s.
pub(super) fn build(
    gpus: &mut [&mut GpuResources],
    state: &mut [GpuState],
    Orbitals { o, v }: Orbitals,
    q: usize,
    blocks: &Blocks<'_>,
    store: &mut [f64],
) -> Result<usize> {
    let room = (state[GPU0].buf.len(), state[GPU0].pinned.len());
    let cuts = cuts(Orbitals { o, v });
    let bytes = |m: usize, w: usize| {
        let l = build_layout(Orbitals { o, v }, m, w);
        (l.r.bytes(), l.p.bytes())
    };
    let least = largest_block(&cuts);
    let Some((most, rows)) = widths(least, most_cap(o * v), q, room.0, room.1, &bytes) else {
        let need = bytes(least, 1);
        return Err(Error::unsupported(format!(
            "[eri] mem_per_gpu: the explicit orbital Hessian of {o} occupied and {v} virtual \
             orbitals takes {} bytes of the ERI buffer and {} of its staging to build a row \
             block at one aux row, and they hold {} and {}; make the manager with \
             EriManager::orbital_hessian_least",
            need.0, need.1, room.0, room.1
        )));
    };
    let l = build_layout(Orbitals { o, v }, most, rows);
    let runs = runs_by_area(&cuts, gpus.len());
    let mut parts = Vec::new();
    let mut rest = store;
    for run in &runs {
        let (here, after) = rest.split_at_mut(lower_index(run.end, 0) - lower_index(run.start, 0));
        parts.push(here);
        rest = after;
    }
    // INVARIANT: `most` is at least the largest block's rectangle.
    let batches: Vec<Vec<Range<usize>>> = (runs.iter())
        .map(|run| cut_batches(&cuts, run.clone(), most).expect("a block fits a batch"))
        .collect();
    let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
        .zip(batches.iter().zip(parts))
        .collect();
    let l = &l;
    fan_out(work, |((gpu, st), (batches, out))| {
        let shape = Shape {
            o,
            v,
            q,
            rows_max: rows,
        };
        gpu_build(gpu, st, l, shape, blocks, batches, out)
    })?;
    Ok(rows)
}

/// [`EriManager::orbital_hessian_product`] over `gpus` and their `state`
/// at a ring of `depth`, the widths read off gpu0's ERI buffer and
/// staging.
///
/// # Errors
/// [`EriManager::orbital_hessian_product`]'s.
pub(super) fn product(
    gpus: &mut [&mut GpuResources],
    state: &mut [GpuState],
    depth: usize,
    operator: &Operator<'_>,
    columns: &Columns<'_>,
    output: &mut PartMut<'_, f64>,
) -> Status {
    let (Orbitals { o, v }, store, gap) = (operator.orbitals, operator.store, operator.gap);
    let (input, m, fp32) = (columns.input, columns.m, columns.fp32);
    let n_vo = o * v;
    let room = (state[GPU0].buf.len(), state[GPU0].pinned.len());
    let cuts = cuts(Orbitals { o, v });
    let bytes = |most: usize, k: usize| {
        let l = pass_layout((n_vo, 0), (1, k), most, depth, fp32);
        (l.r.bytes(), l.p.bytes())
    };
    let least = largest_block(&cuts);
    let Some((most, k)) = widths(least, most_cap(n_vo), m, room.0, room.1, &bytes) else {
        let need = bytes(least, 1);
        return Err(Error::unsupported(format!(
            "[eri] mem_per_gpu: a product of the explicit orbital Hessian of {o} occupied and \
             {v} virtual orbitals takes {} bytes of the ERI buffer and {} of its staging at \
             one column, and they hold {} and {}; make the manager with \
             EriManager::orbital_hessian_least",
            need.0, need.1, room.0, room.1
        )));
    };
    // INVARIANT: `most` is at least the largest block's rectangle.
    let rows: Vec<GpuRows> = (runs_by_area(&cuts, gpus.len()).into_iter())
        .map(|run| GpuRows {
            batches: cut_batches(&cuts, run, most).expect("a block fits a batch"),
            resident: 0,
        })
        .collect();
    let (oi, vi, vo_i) = (
        blas_extent("o", o)?,
        blas_extent("v", v)?,
        blas_extent("n_vo", n_vo)?,
    );
    for cut in chunk_ranges(0..m, k) {
        let (c0, kc) = (cut.start, cut.len());
        let l = pass_layout((n_vo, 0), (1, kc), most, depth, fp32);
        let st0 = &mut state[GPU0];
        let mut x = st0.buf.tenant(&l.r.span::<f64>(l.xs, l.x_len()));
        let mut y = st0.buf.tenant(&l.r.span::<f64>(l.ys, l.y_len()));
        let cols = part(input, c0 * n_vo, kc * n_vo);
        let gpu0 = &*gpus[GPU0];
        // Each column into the store's row order: U as n_occ × n_vir.
        fb_recipes::transpose(gpu0, (v, o, kc), &cols, &mut part_mut(&mut x, 0, kc * n_vo))?;
        let x_all = part(&x, 0, l.x_len());
        let mut y_all = part_mut(&mut y, 0, l.y_len());
        // No row is resident: every GPU streams the host's, cast to `f32`
        // as they are staged in the fp32 form.
        if fp32 {
            let slab = [(&[][..], store)];
            pass::<f32, f64>(gpus, state, &slab, &rows, &l, x_all, &mut y_all)?;
        } else {
            let slab = [(&[][..], store)];
            pass::<f64, f64>(gpus, state, &slab, &rows, &l, x_all, &mut y_all)?;
        }
        let gpu0 = &*gpus[GPU0];
        // The diagonal's product into x, which the pass has read, then
        // each column of A U back to U's order onto it.
        let left = LEFT;
        gpu0.dgmm(
            left,
            vo_i,
            blas_extent("kc", kc)?,
            &cols,
            vo_i,
            gap,
            &mut x,
            vo_i,
        )?;
        let mut out = part_mut(output, c0 * n_vo, kc * n_vo);
        for c in 0..kc {
            let (a_u, d_u) = (part(&y, c * n_vo, n_vo), part(&x, c * n_vo, n_vo));
            let mut to = part_mut(&mut out, c * n_vo, n_vo);
            gpu0.geam(
                OP_T, OP_N, vi, oi, 1.0, &a_u, oi, 1.0, &d_u, vi, &mut to, vi,
            )?;
        }
    }
    Ok(())
}

/// One GPU's part of [`EriManager::orbital_hessian`]: its row `batches`,
/// each built in its rectangle over the aux batches of `rows` rows of the
/// host `blocks` and landed in `out`, its run's packed rows from the run's
/// first, all on the GPU's stream. Each aux batch's copies are joined
/// after its products are enqueued, so the host stages the next while the
/// GPU computes; the stream orders the next upload behind them.
///
/// # Errors
/// A copy's or the library's failure.
fn gpu_build(
    gpu: &GpuResources,
    st: &mut GpuState,
    l: &BuildLayout,
    shape: Shape,
    blocks: &Blocks<'_>,
    batches: &[Range<usize>],
    out: &mut [f64],
) -> Status {
    let Shape { o, v, q, rows_max } = shape;
    let (n_vo, n_oo, n_vv, o2) = (v * o, triangle_len(o), triangle_len(v), o * o);
    let first = batches.first().map_or(0, |b| lower_index(b.start, 0));
    let stream = gpu.stream();
    let GpuState { buf, pinned, .. } = st;
    let rect_len = batches.iter().map(rectangle).max().unwrap_or(0);
    let mut rect = buf.tenant(&l.r.span::<f64>(l.rect, rect_len));
    let mut dev = Device {
        vo: buf.tenant(&l.r.span::<f64>(l.vo, rows_max * n_vo)),
        vot: buf.tenant(&l.r.span::<f64>(l.vot, rows_max * n_vo)),
        vv: buf.tenant(&l.r.span::<f64>(l.vv, rows_max * n_vv)),
        oo: buf.tenant(&l.r.span::<f64>(l.oo, rows_max * o2)),
    };
    let mut h_rect = Some(pinned.tenant(&l.p.span::<f64>(l.h_rect, rect_len)));
    let mut h_vo = Some(pinned.tenant(&l.p.span::<f64>(l.h_vo, rows_max * n_vo)));
    let mut h_vv = Some(pinned.tenant(&l.p.span::<f64>(l.h_vv, rows_max * n_vv)));
    let mut h_oo = Some(pinned.tenant(&l.p.span::<f64>(l.h_oo, rows_max * o2)));
    // In range: `orbital_hessian`'s contracts hold each block's row to i32.
    let n = Counts {
        o,
        v,
        n_vo,
        n_oo,
        n_vv,
        o2,
        oi: blas_extent("o", o)?,
        vo_i: blas_extent("n_vo", n_vo)?,
        vv_i: blas_extent("n_vv", n_vv)?,
        o2_i: blas_extent("o2", o2)?,
    };
    for b in batches {
        let (start, end) = (b.start, b.end);
        let len = rectangle(b);
        let (w, e) = (blas_extent("b.len()", b.len())?, blas_extent("end", end)?);
        {
            let mut t = part_mut(&mut rect, 0, len);
            stream.zero(&mut t)?;
            for cut in chunk_ranges(0..q, rows_max) {
                let (q0, rows) = (cut.start, cut.len());
                let cut = Cut {
                    start,
                    end,
                    rows,
                    w,
                    e,
                    r: blas_extent("rows", rows)?,
                };
                let (n_up, n_vv_up, n_oo_up) = (rows * n_vo, rows * n_vv, rows * o2);
                // INVARIANT: each host end is joined home before the next
                // aux batch takes it.
                let mut hvo = h_vo.take().expect("the host end is home");
                let mut hvv = h_vv.take().expect("the host end is home");
                let mut hoo = h_oo.take().expect("the host end is home");
                stage_blocks(blocks, &n, q0, rows, &mut hvo, &mut hvv, &mut hoo);
                let up_vo = stream.upload(&mut part_mut(&mut dev.vo, 0, n_up), hvo)?;
                let up_vv = stream.upload(&mut part_mut(&mut dev.vv, 0, n_vv_up), hvv)?;
                let up_oo = stream.upload(&mut part_mut(&mut dev.oo, 0, n_oo_up), hoo)?;
                products(gpu, &n, &cut, &mut dev, &mut t)?;
                let ((hvo, hvv), hoo) = ring_wait!(up_vo.join(up_vv)?.join(up_oo)?)?;
                (h_vo, h_vv, h_oo) = (Some(hvo), Some(hvv), Some(hoo));
            }
        }
        // INVARIANT: as the blocks' host ends'.
        let hr = h_rect.take().expect("the host end is home");
        let hr = ring_wait!(stream.download(hr, &part(&rect, 0, len))?)?;
        for row in start..end {
            let (to, at) = ((row - start) * end, lower_index(row, 0) - first);
            out[at..=at + row].copy_from_slice(&hr[to..=to + row]);
        }
        h_rect = Some(hr);
    }
    Ok(())
}

/// A build's extents: `o` occupied and `v` virtual orbitals, `q` aux rows,
/// at most `rows_max` of them an aux batch.
#[derive(Clone, Copy)]
struct Shape {
    o: usize,
    v: usize,
    q: usize,
    rows_max: usize,
}

/// The orbitals a call is over: `o` occupied and `v` virtual.
#[derive(Clone, Copy)]
pub(super) struct Orbitals {
    pub(super) o: usize,
    pub(super) v: usize,
}

/// The host blocks a build reads, an aux row at a time: `(ij|Q)` packed,
/// `(ai|Q)` and `(ab|Q)` packed.
pub(super) struct Blocks<'a> {
    pub(super) oo: &'a [f64],
    pub(super) vo: &'a [f64],
    pub(super) vv: &'a [f64],
}

/// The operator a product applies: its orbitals, the packed triangle
/// `store` of A and the orbital-energy differences `gap` on the card.
pub(super) struct Operator<'a> {
    pub(super) orbitals: Orbitals,
    pub(super) store: &'a [f64],
    pub(super) gap: &'a Part<'a, f64>,
}

/// The vectors a product is applied to: the `m` columns of `input`, side
/// by side, and whether A's pass over them is the `f32` form.
pub(super) struct Columns<'a> {
    pub(super) input: &'a Part<'a, f64>,
    pub(super) m: usize,
    pub(super) fp32: bool,
}

/// The blocks' row lengths: `n_vo = v o`, the packed `n_oo` and `n_vv`
/// and the square `o2 = o²`.
///
/// `oi`, `vo_i`, `vv_i` and `o2_i` are `o`, `n_vo`, `n_vv` and `o2` as the
/// BLAS takes them.
struct Counts {
    o: usize,
    v: usize,
    n_vo: usize,
    n_oo: usize,
    n_vv: usize,
    o2: usize,
    oi: i32,
    vo_i: i32,
    vv_i: i32,
    o2_i: i32,
}

/// An aux batch's rows of the blocks on the card: `(ai|Q)`, its transpose
/// `vot`, `(ab|Q)` and `(ij|Q)`'s squares.
struct Device {
    vo: DeviceTenant<f64>,
    vot: DeviceTenant<f64>,
    vv: DeviceTenant<f64>,
    oo: DeviceTenant<f64>,
}

/// A row batch `[start, end)` against one aux batch of `rows` rows.
///
/// `w`, `e` and `r` are the batch's length, `end` and `rows` as the BLAS
/// takes them.
struct Cut {
    start: usize,
    end: usize,
    rows: usize,
    w: i32,
    e: i32,
    r: i32,
}

/// The blocks' `rows` aux rows from `q0` into their host ends, `(ij|Q)`'s
/// packed rows unpacked into squares.
fn stage_blocks(
    blocks: &Blocks<'_>,
    n: &Counts,
    q0: usize,
    rows: usize,
    hvo: &mut [f64],
    hvv: &mut [f64],
    hoo: &mut [f64],
) {
    let (n_up, n_vv_up, n_oo_up) = (rows * n.n_vo, rows * n.n_vv, rows * n.o2);
    hvo[..n_up].copy_from_slice(&blocks.vo[q0 * n.n_vo..][..n_up]);
    hvv[..n_vv_up].copy_from_slice(&blocks.vv[q0 * n.n_vv..][..n_vv_up]);
    for (row, square) in (blocks.oo[q0 * n.n_oo..][..rows * n.n_oo].chunks_exact(n.n_oo))
        .zip(hoo[..n_oo_up].chunks_exact_mut(n.o2))
    {
        square[..n.n_oo].copy_from_slice(row);
        unpack_lower(n.o, square);
    }
}

/// One aux batch's three products into the row batch's rectangle `t`:
/// `4 (ai|bj)`, `−(ab|ij)` and `−(aj|bi)`.
fn products(
    gpu: &GpuResources,
    n: &Counts,
    cut: &Cut,
    dev: &mut Device,
    t: &mut PartMut<'_, f64>,
) -> Status {
    let Counts {
        o,
        v,
        n_vo,
        n_vv,
        o2,
        oi,
        vo_i,
        vv_i,
        o2_i,
        ..
    } = *n;
    let Cut {
        start,
        end,
        rows,
        w,
        e,
        r,
    } = *cut;
    let (d_vo, d_vot, d_vv, d_oo) = (&dev.vo, &mut dev.vot, &dev.vv, &dev.oo);
    let (n_up, n_vv_up, n_oo_up) = (rows * n_vo, rows * n_vv, rows * o2);
    // (ai|Q) with the occupied index fastest, an aux row at a
    // time: each n_vir × n_occ row as n_occ × n_vir.
    fb_recipes::transpose(gpu, (v, o, rows), d_vo, d_vot)?;
    let vot = part(&*d_vot, 0, n_up);
    // 4 (ai|bj): Tᵀ[c, r − start] += 4 Σ_Q X[c, Q] X[r, Q], X
    // the transposed rows, n_vo × rows at leading dimension
    // n_vo.
    gpu.gemm(
        OP_N,
        OP_T,
        e,
        w,
        r,
        4.0,
        &vot,
        vo_i,
        &part(&vot, start, n_up - start),
        vo_i,
        1.0,
        t,
        e,
    )?;
    for a in start / o..end / o {
        // Row (i, a)'s column of Tᵀ at (i + o a − start) end,
        // a batch over i at that stride; columns (j, b) for
        // b ≤ a, an n_occ × (a + 1) matrix at leading
        // dimension n_occ.
        let at = (o * a - start) * end;
        let mut c = part_mut(t, at, (o - 1) * end + o * (a + 1));
        let (ai, row_a) = (blas_extent("a + 1", a + 1)?, lower_index(a, 0));
        // −(ab|ij): (ij|Q) squares against row a of (ab|Q).
        let end_64 = stride("end", end)?;
        gpu.gemm_strided_batched(
            OP_N,
            OP_T,
            oi,
            ai,
            r,
            -1.0,
            &part(d_oo, 0, n_oo_up),
            o2_i,
            stride("o", o)?,
            &part(d_vv, row_a, n_vv_up - row_a),
            vv_i,
            0,
            1.0,
            &mut c,
            oi,
            end_64,
            oi,
        )?;
        // −(aj|bi): (aj|Q) against (bi|Q).
        gpu.gemm_strided_batched(
            OP_N,
            OP_T,
            oi,
            ai,
            r,
            -1.0,
            &part(&vot, o * a, n_up - o * a),
            vo_i,
            0,
            &part(d_vo, 0, n_up),
            vo_i,
            stride("v", v)?,
            1.0,
            &mut c,
            oi,
            end_64,
            oi,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    //! The widths and the least (host arithmetic, no device).

    use super::*;

    /// The least holds a build and a product of the last row block, and
    /// the widths take half the room for the rectangle and the rest for
    /// the width, at gly5's orbitals.
    #[test]
    fn the_widths_fit_the_room_and_the_least_holds_a_block() {
        let (o, v) = (80, 299);
        let least = EriManager::orbital_hessian_least((o, v), 2);
        let block = largest_block(&cuts(Orbitals { o, v }));
        assert_eq!(block, o * o * v, "the last block's rectangle");
        let bytes = |m: usize, w: usize| {
            let l = build_layout(Orbitals { o, v }, m, w);
            (l.r.bytes(), l.p.bytes())
        };
        assert!(bytes(block, 1).0 <= least.0 && bytes(block, 1).1 <= least.1);
        // At the build's own least, one block at one aux row; a byte under, none.
        let own = bytes(block, 1);
        assert_eq!(
            widths(block, most_cap(o * v), 1861, own.0, own.1, &bytes),
            Some((block, 1))
        );
        let under = (own.0 - 1, own.1);
        assert!(widths(block, most_cap(o * v), 1861, under.0, under.1, &bytes).is_none());
        let room = (2 << 30, 256 << 20);
        let (most, rows) = widths(block, most_cap(o * v), 1861, room.0, room.1, &bytes).unwrap();
        assert!(most > block && most <= most_cap(o * v), "{most}");
        assert!(bytes(most, 1).0 <= room.0 / 2 && bytes(most, rows).0 <= room.0);
        assert!(
            rows > 1 && (rows == 1861 || bytes(most, rows + 1).1 > room.1),
            "{rows}"
        );
    }
}

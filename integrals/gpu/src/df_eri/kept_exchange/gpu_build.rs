//! Builds one GPU's part of the kept exchange's blocks.

use std::ops::Range;

use fb_core::error_handling::Status;
use fb_core::primitives::{chunk_ranges, triangle_len};
use fb_core_gpu::budget::{DeviceTenant, PinnedBuf};
use fb_core_gpu::device::{GpuResources, OP_N, OP_T, PartMut, Stream, blas_extent, part, part_mut};

use super::{BuildLayout, build_layout, unpack_squares};
use crate::df_eri::manager::GpuState;
use crate::stride;

/// A build's extents: `o` occupied and `v` virtual orbitals, `q` aux rows,
/// at most `pb_max` pairs a batch and `rows_max` aux rows a batch.
#[derive(Clone, Copy)]
pub(super) struct Shape {
    pub(super) o: usize,
    pub(super) v: usize,
    pub(super) q: usize,
    pub(super) pb_max: usize,
    pub(super) rows_max: usize,
}

/// A GPU's share of a build: its `rows` of `(ai|Q)` and its kept `pairs`.
pub(super) struct Share<'a> {
    pub(super) rows: Range<usize>,
    pub(super) pairs: &'a [(usize, usize)],
}

/// The host inputs of a build: the store's `(ij|Q)` and `(ab|Q)` packed,
/// its `(ai|Q)`, and the rotation `u`.
pub(super) struct Inputs<'a> {
    pub(super) oo: &'a [f64],
    pub(super) vo: &'a [f64],
    pub(super) vv: &'a [f64],
    pub(super) u: &'a [f64],
}

/// The blocks' row lengths: the squares `o2` and `v2`, `n_vo = v o`, the
/// packed `n_oo` and `n_vv`.
///
/// `oi`, `vi`, `vo_i`, `o2_i` and `v2_i` are `o`, `v`, `n_vo`, `o2` and
/// `v2` as the BLAS takes them.
struct Counts {
    o: usize,
    v: usize,
    o2: usize,
    n_vo: usize,
    v2: usize,
    n_oo: usize,
    n_vv: usize,
    oi: i32,
    vi: i32,
    vo_i: i32,
    o2_i: i32,
    v2_i: i32,
}

/// The build's tenants of the ERI buffer: U, a pair batch's selector `z`,
/// its localized rows `sel` and its sums `acc`, and an aux batch's
/// `(ij|Q)` squares, `(ai|Q)` rows `w`, their rotation `wloc` and
/// `(ab|Q)` squares.
struct Device {
    u: DeviceTenant<f64>,
    z: DeviceTenant<f64>,
    sel: DeviceTenant<f64>,
    acc: DeviceTenant<f64>,
    osq: DeviceTenant<f64>,
    w: DeviceTenant<f64>,
    wloc: DeviceTenant<f64>,
    vsq: DeviceTenant<f64>,
}

/// A pair batch against one aux batch of `nr` rows.
///
/// `ri` and `pbi` are `nr` and the batch's pairs as the BLAS takes them.
struct Cut<'a> {
    batch: &'a [(usize, usize)],
    nr: usize,
    ri: i32,
    pbi: i32,
}

/// One GPU's part of the build into its buffer `out`: U and its `rows`
/// of `(ai|Q)` cast to `f32` on the host and uploaded, then its `pairs`'
/// blocks, a batch of `widths.0` pairs at a time over every aux row in
/// batches of `widths.1`, each batch's fp64 sums cast into `out` once,
/// all on the GPU's stream. Each aux batch's uploads are joined after its
/// products are enqueued, so the host stages the next while the GPU
/// computes; the stream orders the next upload behind them.
///
/// # Errors
/// A copy's, a launch's or the library's failure.
pub(super) fn gpu_build(
    gpu: &GpuResources,
    st: &mut GpuState,
    shape: Shape,
    share: &Share<'_>,
    inputs: &Inputs<'_>,
    out: &mut PartMut<'_, f32>,
) -> Status {
    let Shape {
        o,
        v,
        q,
        pb_max,
        rows_max,
    } = shape;
    let (rows, pairs, u) = (&share.rows, share.pairs, inputs.u);
    let (o2, n_vo, v2, n_oo, n_vv) = (o * o, v * o, v * v, triangle_len(o), triangle_len(v));
    let l = build_layout((o, v), (pb_max, rows_max));
    let GpuState { buf, pinned, .. } = st;
    let stream = gpu.stream();
    narrowed_up(stream, pinned, &l, shape, rows, inputs, out)?;
    if pairs.is_empty() {
        return Ok(());
    }
    let blocks_at = o2 + rows.len() * n_vo;
    let mut dev = Device {
        u: buf.tenant(&l.r.span::<f64>(l.u, o2)),
        z: buf.tenant(&l.r.span::<f64>(l.z, o2 * pb_max)),
        sel: buf.tenant(&l.r.span::<f64>(l.sel, rows_max * pb_max)),
        acc: buf.tenant(&l.r.span::<f64>(l.acc, v2 * pb_max)),
        osq: buf.tenant(&l.r.span::<f64>(l.osq, rows_max * o2)),
        w: buf.tenant(&l.r.span::<f64>(l.w, rows_max * n_vo)),
        wloc: buf.tenant(&l.r.span::<f64>(l.wloc, rows_max * n_vo)),
        vsq: buf.tenant(&l.r.span::<f64>(l.vsq, rows_max * v2)),
    };
    let mut h_u = pinned.tenant(&l.p.span::<f64>(l.h_u, o2));
    let mut h_z = Some(pinned.tenant(&l.p.span::<f64>(l.h_z, o2 * pb_max)));
    let mut h_osq = Some(pinned.tenant(&l.p.span::<f64>(l.h_osq, rows_max * o2)));
    let mut h_w = Some(pinned.tenant(&l.p.span::<f64>(l.h_w, rows_max * n_vo)));
    let mut h_vsq = Some(pinned.tenant(&l.p.span::<f64>(l.h_vsq, rows_max * v2)));
    h_u.copy_from_slice(u);
    let up_u = stream.upload(&mut dev.u, h_u)?;
    // In range: the caller's contracts hold each square and row to i32,
    // and a batch of pairs is at most n_occ², of rows at most n_aux.
    let n = Counts {
        o,
        v,
        o2,
        n_vo,
        v2,
        n_oo,
        n_vv,
        oi: blas_extent("o", o)?,
        vi: blas_extent("v", v)?,
        vo_i: blas_extent("n_vo", n_vo)?,
        o2_i: blas_extent("o2", o2)?,
        v2_i: blas_extent("v2", v2)?,
    };
    for slice in chunk_ranges(0..pairs.len(), pb_max) {
        let (p0, pb) = (slice.start, slice.len());
        let batch = &pairs[p0..p0 + pb];
        let pbi = blas_extent("pb", pb)?;
        let mut hz = h_z.take().expect("the host end is home");
        selector(o, u, batch, &mut hz);
        let up_z = stream.upload(&mut part_mut(&mut dev.z, 0, o2 * pb), hz)?;
        stream.zero(&mut part_mut(&mut dev.acc, 0, v2 * pb))?;
        for cut in chunk_ranges(0..q, rows_max) {
            let (q0, nr) = (cut.start, cut.len());
            let ri = blas_extent("nr", nr)?;
            let (mut hosq, mut hw, mut hvsq) = (
                h_osq.take().expect("the host end is home"),
                h_w.take().expect("the host end is home"),
                h_vsq.take().expect("the host end is home"),
            );
            stage_rows(inputs, &n, q0, nr, &mut hosq, &mut hw, &mut hvsq);
            let up_osq = stream.upload(&mut part_mut(&mut dev.osq, 0, nr * o2), hosq)?;
            let up_w = stream.upload(&mut part_mut(&mut dev.w, 0, nr * n_vo), hw)?;
            let up_vsq = stream.upload(&mut part_mut(&mut dev.vsq, 0, nr * v2), hvsq)?;
            let cut = Cut { batch, nr, ri, pbi };
            products(gpu, &n, &cut, &mut dev)?;
            let ((hosq, hw), hvsq) = ring_wait!(up_osq.join(up_w)?.join(up_vsq)?)?;
            (h_osq, h_w, h_vsq) = (Some(hosq), Some(hw), Some(hvsq));
        }
        fb_recipes::cast(
            gpu,
            &part(&dev.acc, 0, v2 * pb),
            &mut part_mut(out, blocks_at + p0 * v2, v2 * pb),
        )?;
        h_z = Some(ring_wait!(up_z)?);
    }
    drop(ring_wait!(up_u)?);
    Ok(())
}

/// U and the GPU's `rows` of `(ai|Q)`, cast to `f32` on the host and up
/// into the head of `out`.
fn narrowed_up(
    stream: &Stream,
    pinned: &mut PinnedBuf<u8>,
    l: &BuildLayout,
    shape: Shape,
    rows: &Range<usize>,
    inputs: &Inputs<'_>,
    out: &mut PartMut<'_, f32>,
) -> Status {
    let (o2, n_vo, rows_max) = (shape.o * shape.o, shape.v * shape.o, shape.rows_max);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the product holds U and (ai|Q) in f32"
    )]
    let narrow = |x: f64| x as f32;
    let mut h_u32 = pinned.tenant(&l.p.span::<f32>(l.h_u32, o2));
    for (to, &from) in h_u32.iter_mut().zip(inputs.u) {
        *to = narrow(from);
    }
    drop(ring_wait!(
        stream.upload(&mut part_mut(out, 0, o2), h_u32)?
    )?);
    let mut h_w32 = Some(pinned.tenant(&l.p.span::<f32>(l.h_w32, rows_max * n_vo)));
    for cut in chunk_ranges(rows.clone(), rows_max) {
        let (r0, nr) = (cut.start, cut.len());
        let mut hw = h_w32.take().expect("the host end is home");
        for (to, &from) in hw.iter_mut().zip(&inputs.vo[r0 * n_vo..(r0 + nr) * n_vo]) {
            *to = narrow(from);
        }
        let at = o2 + (r0 - rows.start) * n_vo;
        let up = stream.upload(&mut part_mut(out, at, nr * n_vo), hw)?;
        h_w32 = Some(ring_wait!(up)?);
    }
    Ok(())
}

/// The selector of a pair batch into `hz`: column p is `vec(U_i U_jᵀ)`, so
/// its dot with a row's square is `(Uᵀ O_Q U)_ij`.
fn selector(o: usize, u: &[f64], batch: &[(usize, usize)], hz: &mut [f64]) {
    for (col, &(i, j)) in hz.chunks_exact_mut(o * o).zip(batch) {
        for k in 0..o {
            for m in 0..o {
                col[k + o * m] = u[k + o * i] * u[m + o * j];
            }
        }
    }
}

/// The store's `nr` aux rows from `q0` into their host ends: `(ij|Q)` and
/// `(ab|Q)` unpacked into squares, `(ai|Q)` as it lies.
fn stage_rows(
    inputs: &Inputs<'_>,
    n: &Counts,
    q0: usize,
    nr: usize,
    hosq: &mut [f64],
    hw: &mut [f64],
    hvsq: &mut [f64],
) {
    let (n_oo, n_vo, n_vv) = (n.n_oo, n.n_vo, n.n_vv);
    unpack_squares(
        n.o,
        &inputs.oo[q0 * n_oo..(q0 + nr) * n_oo],
        &mut hosq[..nr * n.o2],
    );
    hw[..nr * n_vo].copy_from_slice(&inputs.vo[q0 * n_vo..(q0 + nr) * n_vo]);
    unpack_squares(
        n.v,
        &inputs.vv[q0 * n_vv..(q0 + nr) * n_vv],
        &mut hvsq[..nr * n.v2],
    );
}

/// One aux batch's products into the pair batch's sums `acc`: the pairs'
/// localized rows, `(ab|ij)` and `(aj|bi)`.
fn products(gpu: &GpuResources, n: &Counts, cut: &Cut<'_>, dev: &mut Device) -> Status {
    let Counts {
        v,
        n_vo,
        v2,
        oi,
        vi,
        vo_i,
        o2_i,
        v2_i,
        ..
    } = *n;
    let Cut { batch, nr, ri, pbi } = *cut;
    let Device {
        u: d_u,
        z,
        sel,
        acc,
        osq,
        w,
        wloc,
        vsq,
    } = dev;
    // The pairs' localized rows, nr × pb: O_Qᵀ Z.
    gpu.gemm(
        OP_T, OP_N, ri, pbi, o2_i, 1.0, &*osq, o2_i, &*z, o2_i, 0.0, sel, ri,
    )?;
    // (ab|ij) for the batch: the squares against the rows.
    gpu.gemm(
        OP_N, OP_N, v2_i, pbi, ri, 1.0, &*vsq, v2_i, &*sel, ri, 1.0, acc, v2_i,
    )?;
    // (aj|bi): (ai|Q) U a row, then V_j V_iᵀ a pair, V_j the v × nr
    // run of column j's block at ld n_vir n_occ.
    let n_vo_64 = stride("n_vo", n_vo)?;
    gpu.gemm_strided_batched(
        OP_N, OP_N, vi, oi, oi, 1.0, &*w, vi, n_vo_64, &*d_u, oi, 0, 0.0, wloc, vi, n_vo_64, ri,
    )?;
    let span = (nr - 1) * n_vo + v;
    for (p, &(i, j)) in batch.iter().enumerate() {
        gpu.gemm(
            OP_N,
            OP_T,
            vi,
            vi,
            ri,
            1.0,
            &part(&*wloc, v * j, span),
            vo_i,
            &part(&*wloc, v * i, span),
            vo_i,
            1.0,
            &mut part_mut(acc, p * v2, v2),
            vi,
        )?;
    }
    Ok(())
}

//! Contracts one GPU's rows of the MO store with a product's columns.

use std::ops::Range;

use fb_core::error_handling::Status;
use fb_core::primitives::chunk_ranges;
use fb_core_gpu::budget::DeviceTenant;
use fb_core_gpu::device::{GpuResources, LEFT, OP_N, OP_T, Part, blas_extent, part, part_mut};

use super::{Kind, Precision, ProductLayout, stage};
use crate::df_eri::manager::GpuState;
use crate::stride;

/// A product's extents on one GPU: `o` occupied and `v` virtual orbitals,
/// `kc` columns of its `kind`, at most `rows_max` aux rows a batch.
#[derive(Clone, Copy)]
pub(super) struct Shape {
    pub(super) kind: Kind,
    pub(super) o: usize,
    pub(super) v: usize,
    pub(super) kc: usize,
    pub(super) rows_max: usize,
}

/// The store's host blocks: `(ij|Q)` packed, `(ai|Q)`, and `(ab|Q)`
/// packed.
pub(super) struct Blocks<'a> {
    pub(super) oo: &'a [f64],
    pub(super) vo: &'a [f64],
    pub(super) vv: &'a [f64],
}

/// gpu0's view of the columns: the caller's `here`, and the `gap` its
/// vir-occ fragment starts at; neither on a GPU past it.
pub(super) struct Columns<'a> {
    pub(super) here: Option<&'a Part<'a, f64>>,
    pub(super) gap: Option<&'a Part<'a, f64>>,
}

/// The blocks' row lengths: `n_vo = v o` and the squares `o2` and `v2`.
///
/// `oi`, `vi`, `vo_i`, `o2_i` and `ki` are `o`, `v`, `n_vo`, `o2` and `kc`
/// as the BLAS takes them.
struct Counts {
    o: usize,
    kc: usize,
    n_vo: usize,
    o2: usize,
    v2: usize,
    oi: i32,
    vi: i32,
    vo_i: i32,
    o2_i: i32,
    ki: i32,
}

/// A product's tenants of the ERI buffer: the fp32 batch sum, the two
/// fragments, the scratch `y`, `pp` and `gamma`, and an aux batch's
/// `(ij|Q)` squares, `(ai|Q)` rows and `(ab|Q)` squares.
struct Tenants<T> {
    sum32: DeviceTenant<f32>,
    vo_frag: DeviceTenant<f64>,
    oo_frag: DeviceTenant<f64>,
    y: DeviceTenant<T>,
    pp: DeviceTenant<T>,
    osq: DeviceTenant<T>,
    w: DeviceTenant<T>,
    vsq: DeviceTenant<T>,
    gamma: DeviceTenant<T>,
}

/// An aux batch of `nr` rows, `ri` as the BLAS takes it.
#[derive(Clone, Copy)]
struct Cut {
    nr: usize,
    ri: i32,
}

/// One GPU's part of a product: its `rows` of the store, in aux batches
/// of `rows_max`, contracted with the `kc` columns (gpu0 the caller's
/// `here`, every other GPU its copy) into its fragments, gpu0's vir-occ
/// one starting at `gap ∘ U`, every other at zero, all on the GPU's
/// stream. Each batch's uploads are joined after its products are
/// enqueued, so the host stages the next while the GPU computes; the
/// stream orders the next upload behind them. In `f32` the columns are
/// cast first, and each batch's sum is zeroed, formed and folded into
/// the vir-occ fragment.
///
/// # Errors
/// A copy's, a launch's or the library's failure.
pub(super) fn gpu_product<T: Precision>(
    gpu: &GpuResources,
    st: &mut GpuState,
    l: &ProductLayout,
    shape: Shape,
    rows: Range<usize>,
    store: &Blocks<'_>,
    columns: &Columns<'_>,
) -> Status {
    let Shape {
        kind,
        o,
        v,
        kc,
        rows_max,
    } = shape;
    let (n_vo, o2, v2) = (v * o, o * o, v * v);
    let rotation = kind != Kind::Occupied;
    let width = if rotation { n_vo } else { o2 };
    let fp32 = |len: usize| if T::FP32 { len } else { 0 };
    let GpuState { buf, pinned, .. } = st;
    let copy = buf.tenant(&l.r.span::<f64>(l.input, kc * width));
    let x64 = match columns.here {
        Some(cols) => part(cols, 0, kc * width),
        None => part(&copy, 0, kc * width),
    };
    let mut cols32 = buf.tenant(&l.r.span::<f32>(l.cols32, fp32(kc * width)));
    let mut t = Tenants {
        sum32: buf.tenant(&l.r.span::<f32>(l.sum32, fp32(kc * n_vo))),
        vo_frag: buf.tenant(&l.r.span::<f64>(l.vo_frag, kc * n_vo)),
        oo_frag: buf.tenant(&l.r.span::<f64>(l.oo_frag, if rotation { 0 } else { kc * o2 })),
        y: buf.tenant(&l.r.span::<T>(l.y, if rotation { kc * n_vo } else { 0 })),
        pp: buf.tenant(&l.r.span::<T>(l.pp, kc * o2)),
        osq: buf.tenant(&l.r.span::<T>(l.osq, rows_max * o2)),
        w: buf.tenant(&l.r.span::<T>(l.w, rows_max * n_vo)),
        vsq: buf.tenant(&l.r.span::<T>(l.vsq, if rotation { rows_max * v2 } else { 0 })),
        gamma: buf.tenant(&l.r.span::<T>(l.gamma, rows_max * kc)),
    };
    let mut h_osq = Some(pinned.tenant(&l.p.span::<T>(l.h_osq, rows_max * o2)));
    let mut h_w = Some(pinned.tenant(&l.p.span::<T>(l.h_w, rows_max * n_vo)));
    let mut h_vsq =
        Some(pinned.tenant(&l.p.span::<T>(l.h_vsq, if rotation { rows_max * v2 } else { 0 })));
    let stream = gpu.stream();
    seeded(gpu, &x64, columns.gap, n_vo, kc, rotation, &mut t)?;
    if T::FP32 {
        fb_recipes::cast(gpu, &x64, &mut cols32)?;
    }
    let x = T::columns(x64, &cols32);
    // In range: the callers' contracts hold each block and the columns to i32.
    let n = Counts {
        o,
        kc,
        n_vo,
        o2,
        v2,
        oi: blas_extent("o", o)?,
        vi: blas_extent("v", v)?,
        vo_i: blas_extent("n_vo", n_vo)?,
        o2_i: blas_extent("o2", o2)?,
        ki: blas_extent("kc", kc)?,
    };
    for cut in chunk_ranges(rows, rows_max) {
        let (q0, nr) = (cut.start, cut.len());
        let cut = Cut {
            nr,
            ri: blas_extent("nr", nr)?,
        };
        // INVARIANT: each host end is joined home before the next aux
        // batch takes it.
        let mut hosq = h_osq.take().expect("the host end is home");
        let mut hw = h_w.take().expect("the host end is home");
        let mut hvsq = h_vsq.take().expect("the host end is home");
        stage(
            (o, v),
            (store.oo, store.vo, rotation.then_some(store.vv)),
            q0..q0 + nr,
            (&mut hosq, &mut hw, &mut hvsq),
        );
        let up_osq = stream.upload(&mut part_mut(&mut t.osq, 0, nr * o2), hosq)?;
        let up_w = stream.upload(&mut part_mut(&mut t.w, 0, nr * n_vo), hw)?;
        let up_vsq = if rotation {
            Some(stream.upload(&mut part_mut(&mut t.vsq, 0, nr * v2), hvsq)?)
        } else {
            h_vsq = Some(hvsq);
            None
        };
        if T::FP32 {
            stream.zero(&mut t.sum32)?;
        }
        if rotation {
            rotation_coulomb(gpu, &n, cut, &x, &mut t)?;
            rotation_exchange(gpu, &n, cut, &x, &mut t)?;
        } else {
            occupied_coulomb(gpu, &n, cut, &x, &mut t)?;
            occupied_exchange(gpu, &n, cut, &x, &mut t)?;
        }
        if T::FP32 {
            fb_recipes::axpy(gpu, 1.0, &t.sum32, &mut t.vo_frag)?;
        }
        let (hosq, hw) = ring_wait!(up_osq.join(up_w)?)?;
        (h_osq, h_w) = (Some(hosq), Some(hw));
        if let Some(up) = up_vsq {
            h_vsq = Some(ring_wait!(up)?);
        }
    }
    Ok(())
}

/// The fragments' start: the vir-occ one at `gap ∘ U` of the fp64 columns
/// `x64`, or zero without a `gap`, and an occupied product's occ-occ one
/// at zero.
fn seeded<T>(
    gpu: &GpuResources,
    x64: &Part<'_, f64>,
    gap: Option<&Part<'_, f64>>,
    n_vo: usize,
    kc: usize,
    rotation: bool,
    t: &mut Tenants<T>,
) -> Status {
    let stream = gpu.stream();
    match gap {
        Some(gap) => {
            let left = LEFT;
            let vo_i = blas_extent("n_vo", n_vo)?;
            let kc_i = blas_extent("kc", kc)?;
            gpu.dgmm(left, vo_i, kc_i, x64, vo_i, gap, &mut t.vo_frag, vo_i)?;
        }
        None => stream.zero(&mut t.vo_frag)?,
    }
    if !rotation {
        stream.zero(&mut t.oo_frag)?;
    }
    Ok(())
}

/// A rotation's Coulomb part over one aux batch: `γ = Wᵀ U`, then `4 W γ`
/// into the vir-occ sum.
fn rotation_coulomb<T: Precision>(
    gpu: &GpuResources,
    n: &Counts,
    cut: Cut,
    x: &Part<'_, T>,
    t: &mut Tenants<T>,
) -> Status {
    let (n_vo, vo_i, ki) = (n.n_vo, n.vo_i, n.ki);
    let (nr, ri) = (cut.nr, cut.ri);
    let c = T::of;
    let Tenants {
        sum32,
        vo_frag,
        w,
        gamma,
        ..
    } = t;
    let w = part(&*w, 0, nr * n_vo);
    // J: γ = Wᵀ U, then 4 W γ.
    gpu.gemm(
        OP_T,
        OP_N,
        ri,
        ki,
        vo_i,
        c(1.0),
        &w,
        vo_i,
        x,
        vo_i,
        c(0.0),
        gamma,
        ri,
    )?;
    gpu.gemm(
        OP_N,
        OP_N,
        vo_i,
        ki,
        ri,
        c(4.0),
        &w,
        vo_i,
        &*gamma,
        ri,
        c(1.0),
        T::sums(vo_frag, sum32),
        vo_i,
    )?;
    Ok(())
}

/// A rotation's exchange part over one aux batch, an aux row at a time:
/// `−(ab|Q) U (ij|Q)` and `−(aj|Q) Uᵀ (bi|Q)` into the vir-occ sum.
fn rotation_exchange<T: Precision>(
    gpu: &GpuResources,
    n: &Counts,
    cut: Cut,
    x: &Part<'_, T>,
    t: &mut Tenants<T>,
) -> Status {
    let Counts {
        o,
        kc,
        n_vo,
        o2,
        v2,
        oi,
        vi,
        ki,
        ..
    } = *n;
    let nr = cut.nr;
    let c = T::of;
    let Tenants {
        sum32,
        vo_frag,
        y,
        pp,
        osq,
        w,
        vsq,
        ..
    } = t;
    let (w, osq) = (part(&*w, 0, nr * n_vo), part(&*osq, 0, nr * o2));
    let oi_ki = blas_extent("o * kc", o * kc)?;
    for r in 0..nr {
        let (w_q, o_q) = (part(&w, r * n_vo, n_vo), part(&osq, r * o2, o2));
        // −(ab|Q) U (ij|Q): Y = V_Q U for every column, then each
        // column's Y_c O_Q.
        let mut v_q = part_mut(vsq, r * v2, v2);
        T::square(gpu, (vi, oi_ki), &mut v_q, x, y)?;
        let n_vo_64 = stride("n_vo", n_vo)?;
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            vi,
            oi,
            oi,
            c(-1.0),
            &*y,
            vi,
            n_vo_64,
            &o_q,
            oi,
            0,
            c(1.0),
            T::sums(vo_frag, sum32),
            vi,
            n_vo_64,
            ki,
        )?;
        // −(aj|Q) Uᵀ (bi|Q): P = Uᵀ W_Q for every column, rows
        // o c.. of an o kc × o matrix, then each column's W_Q P_c.
        gpu.gemm(
            OP_T,
            OP_N,
            oi_ki,
            oi,
            vi,
            c(1.0),
            x,
            vi,
            &w_q,
            vi,
            c(0.0),
            pp,
            oi_ki,
        )?;
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            vi,
            oi,
            oi,
            c(-1.0),
            &w_q,
            vi,
            0,
            &*pp,
            oi_ki,
            stride("o", o)?,
            c(1.0),
            T::sums(vo_frag, sum32),
            vi,
            n_vo_64,
            ki,
        )?;
    }
    Ok(())
}

/// An occupied block's Coulomb part over one aux batch: `γ = Oᵀ T`, then
/// `2 O γ` and `2 W γ` into the two fragments.
fn occupied_coulomb<T: Precision>(
    gpu: &GpuResources,
    n: &Counts,
    cut: Cut,
    x: &Part<'_, T>,
    t: &mut Tenants<T>,
) -> Status {
    let (n_vo, o2, vo_i, o2_i, ki) = (n.n_vo, n.o2, n.vo_i, n.o2_i, n.ki);
    let (nr, ri) = (cut.nr, cut.ri);
    let c = T::of;
    let Tenants {
        sum32,
        vo_frag,
        oo_frag,
        osq,
        w,
        gamma,
        ..
    } = t;
    let (w, osq) = (part(&*w, 0, nr * n_vo), part(&*osq, 0, nr * o2));
    // `Kind::Occupied` has no fp32 form: in fp64 its sums are
    // its fragments.
    // J: γ = Oᵀ T, then 2 O γ and 2 W γ.
    gpu.gemm(
        OP_T,
        OP_N,
        ri,
        ki,
        o2_i,
        c(1.0),
        &osq,
        o2_i,
        x,
        o2_i,
        c(0.0),
        gamma,
        ri,
    )?;
    gpu.gemm(
        OP_N,
        OP_N,
        o2_i,
        ki,
        ri,
        c(2.0),
        &osq,
        o2_i,
        &*gamma,
        ri,
        c(1.0),
        T::sums(oo_frag, sum32),
        o2_i,
    )?;
    gpu.gemm(
        OP_N,
        OP_N,
        vo_i,
        ki,
        ri,
        c(2.0),
        &w,
        vo_i,
        &*gamma,
        ri,
        c(1.0),
        T::sums(vo_frag, sum32),
        vo_i,
    )?;
    Ok(())
}

/// An occupied block's exchange part over one aux batch, an aux row at a
/// time: `−(pk|Q) T (li|Q)` into the two fragments.
fn occupied_exchange<T: Precision>(
    gpu: &GpuResources,
    n: &Counts,
    cut: Cut,
    x: &Part<'_, T>,
    t: &mut Tenants<T>,
) -> Status {
    let Counts {
        o,
        kc,
        n_vo,
        o2,
        oi,
        vi,
        ki,
        ..
    } = *n;
    let nr = cut.nr;
    let c = T::of;
    let Tenants {
        sum32,
        vo_frag,
        oo_frag,
        pp,
        osq,
        w,
        ..
    } = t;
    let (w, osq) = (part(&*w, 0, nr * n_vo), part(&*osq, 0, nr * o2));
    for r in 0..nr {
        let (w_q, o_q) = (part(&w, r * n_vo, n_vo), part(&osq, r * o2, o2));
        // −(pk|Q) T (li|Q): P_c = T_c O_Q, then W_Q P and O_Q P
        // over every column at once.
        let o2_64 = stride("o2", o2)?;
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            oi,
            oi,
            oi,
            c(1.0),
            x,
            oi,
            o2_64,
            &o_q,
            oi,
            0,
            c(0.0),
            pp,
            oi,
            o2_64,
            ki,
        )?;
        gpu.gemm(
            OP_N,
            OP_N,
            vi,
            blas_extent("o * kc", o * kc)?,
            oi,
            c(-1.0),
            &w_q,
            vi,
            &*pp,
            oi,
            c(1.0),
            T::sums(vo_frag, sum32),
            vi,
        )?;
        gpu.gemm(
            OP_N,
            OP_N,
            oi,
            blas_extent("o * kc", o * kc)?,
            oi,
            c(-1.0),
            &o_q,
            oi,
            &*pp,
            oi,
            c(1.0),
            T::sums(oo_frag, sum32),
            oi,
        )?;
    }
    Ok(())
}

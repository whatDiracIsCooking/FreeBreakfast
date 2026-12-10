//! The explicit orbital Hessian's triangle held in fp32 (#3191, #3027's
//! triangle half): built as `EriManager::orbital_hessian` builds it, a row
//! batch at a time in fp64 on the GPU, and cast to fp32 as each batch comes
//! down, so the host holds the packed lower triangle in `f32`,
//! `n (n + 1) / 2` floats at `n = n_vir n_occ`, and never the fp64
//! triangle; and its product, a pass over it in fp32.
//!
//! Both are the harness's own copies over the safe BLAS wrappers:
//! `EriManager::orbital_hessian` lands its rows in a caller's `&mut [f64]`
//! and `orbital_hessian_product`'s fp32 form streams an fp64 triangle (its
//! rows cast as they are staged), so neither takes an fp32 triangle. The
//! build is the manager's `gpu_build` on gpu0 alone, its products and
//! orders unchanged; the rows land cast. Row `(a, i)` is `r = i + n_occ a`,
//! its `r + 1` elements at `r (r + 1) / 2`, as the manager's store.
//!
//! [`Split`] is the operator the harness's PCG takes for the row: the fp32
//! triangle's product for its fp32 sweeps, the MO store's fp64 product for
//! the restart, the last sweeps and the true residuals.

use std::ops::Range;

use fb_core::error_handling::Status;
use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
use fb_core_gpu::device::{
    DeviceSlice, Part, PartMut, part, part_mut, wwr_blas_operation, wwr_blas_side_mode,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;

use crate::operator::{MoStore, Operator};

const GPU0: usize = 0;
const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
/// The build's rectangle, fp64 elements: 256 MiB.
pub const BUILD_MOST: usize = 32 << 20;
/// The build's aux rows a batch.
pub const AUX_ROWS: usize = 64;
/// The pass's rectangle, fp32 elements: 8 MiB, two of them, at least
/// the largest row block.
pub const PASS_MOST: usize = 2 << 20;
/// The build's rectangle's host end, fp64 elements: 16 MiB, a run of rows
/// at a time.
pub const RECT_DOWN: usize = 2 << 20;

/// `r (r + 1) / 2`, row `r`'s first element in the packed triangle.
#[must_use]
pub fn pidx(r: usize) -> usize {
    r * (r + 1) / 2
}

/// Row batches of whole row blocks (a virtual orbital's `n_occ` rows),
/// each rectangle, `rows × end`, at most `most` elements, a block at least.
#[must_use]
pub fn batches((o, v): (usize, usize), most: usize) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut start = 0;
    while start < v * o {
        let mut end = start + o;
        while end + o <= v * o && (end + o - start) * (end + o) <= most {
            end += o;
        }
        out.push(start..end);
        start = end;
    }
    out
}

/// The build's buffers on gpu0 and their host ends.
pub struct BuildBuffers {
    pub rect: DeviceBuf<f64>,
    pub vo: DeviceBuf<f64>,
    pub vot: DeviceBuf<f64>,
    pub vv: DeviceBuf<f64>,
    pub oo: DeviceBuf<f64>,
    pub h_rect: Option<PinnedBuf<f64>>,
    pub h_vo: Option<PinnedBuf<f64>>,
    pub h_vv: Option<PinnedBuf<f64>>,
    pub h_oo: Option<PinnedBuf<f64>>,
}

impl BuildBuffers {
    /// `[rect, vo, vot, vv, oo]`, the device ones' lengths; the host ends
    /// are the same but `vot`'s.
    #[must_use]
    pub fn lens((o, v): (usize, usize)) -> [usize; 5] {
        let n_vo = v * o;
        [
            BUILD_MOST.min(n_vo * n_vo),
            AUX_ROWS * n_vo,
            AUX_ROWS * n_vo,
            AUX_ROWS * v * (v + 1) / 2,
            AUX_ROWS * o * o,
        ]
    }
}

/// The pass's buffers on gpu0: two rectangles and their pinned host
/// ends, the columns in the triangle's row order in each precision and
/// the batch's fp32 product.
pub struct PassBuffers {
    pub rect: [DeviceBuf<f32>; 2],
    pub h: [Option<PinnedBuf<f32>>; 2],
    pub x64: DeviceBuf<f64>,
    pub x32: DeviceBuf<f32>,
    pub y32: DeviceBuf<f32>,
    pub y64: DeviceBuf<f64>,
}

/// The triangle into `tri`, fp32, from the MO store's host blocks; the
/// manager's `gpu_build` on gpu0. Waits on its last copy.
///
/// # Errors
/// A copy's or the library's failure.
#[allow(clippy::too_many_lines, reason = "the build, step for step")]
pub fn build(
    held: &mut Held<'_>,
    (o, v, q): (usize, usize, usize),
    (oo, vo, vv): (&[f64], &[f64], &[f64]),
    bb: &mut BuildBuffers,
    tri: &mut [f32],
) -> Status {
    let gpu = held.gpu(GPU0);
    let stream = gpu.stream();
    let (n_vo, n_oo, n_vv, o2) = (v * o, o * (o + 1) / 2, v * (v + 1) / 2, o * o);
    let (oi, vi, vo_i, vv_i, o2_i) = (o as i32, v as i32, n_vo as i32, n_vv as i32, o2 as i32);
    let rows_max = AUX_ROWS;
    for b in batches((o, v), BuildBuffers::lens((o, v))[0]) {
        let (start, end) = (b.start, b.end);
        let len = b.len() * end;
        let (w, e) = (b.len() as i32, end as i32);
        let mut t = part_mut(&mut bb.rect, 0, len);
        stream.zero(&mut t)?;
        let mut q0 = 0;
        while q0 < q {
            let rows = rows_max.min(q - q0);
            let r = rows as i32;
            let (n_up, n_vv_up, n_oo_up) = (rows * n_vo, rows * n_vv, rows * o2);
            let mut hvo = bb.h_vo.take().expect("the host end is home");
            let mut hvv = bb.h_vv.take().expect("the host end is home");
            let mut hoo = bb.h_oo.take().expect("the host end is home");
            hvo[..n_up].copy_from_slice(&vo[q0 * n_vo..][..n_up]);
            hvv[..n_vv_up].copy_from_slice(&vv[q0 * n_vv..][..n_vv_up]);
            for (row, square) in (oo[q0 * n_oo..][..rows * n_oo].chunks_exact(n_oo))
                .zip(hoo[..n_oo_up].chunks_exact_mut(o2))
            {
                for i in 0..o {
                    for j in 0..=i {
                        let x = row[i * (i + 1) / 2 + j];
                        square[j + o * i] = x;
                        square[i + o * j] = x;
                    }
                }
            }
            let up_vo = stream.upload(&mut part_mut(&mut bb.vo, 0, n_up), hvo)?;
            let up_vv = stream.upload(&mut part_mut(&mut bb.vv, 0, n_vv_up), hvv)?;
            let up_oo = stream.upload(&mut part_mut(&mut bb.oo, 0, n_oo_up), hoo)?;
            // (ai|Q) with the occupied index fastest.
            for k in 0..rows {
                let src = part(&bb.vo, k * n_vo, n_vo);
                let mut to = part_mut(&mut bb.vot, k * n_vo, n_vo);
                gpu.geam(
                    OP_T, OP_T, oi, vi, 1.0, &src, vi, 0.0, &src, vi, &mut to, oi,
                )?;
            }
            let vot = part(&bb.vot, 0, n_up);
            // 4 (ai|bj).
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
                &mut t,
                e,
            )?;
            for a in start / o..end / o {
                let at = (o * a - start) * end;
                let mut c = part_mut(&mut t, at, (o - 1) * end + o * (a + 1));
                let (ai, row_a) = ((a + 1) as i32, pidx(a));
                // −(ab|ij).
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_T,
                    oi,
                    ai,
                    r,
                    -1.0,
                    &part(&bb.oo, 0, n_oo_up),
                    o2_i,
                    o as i64,
                    &part(&bb.vv, row_a, n_vv_up - row_a),
                    vv_i,
                    0,
                    1.0,
                    &mut c,
                    oi,
                    end as i64,
                    oi,
                )?;
                // −(aj|bi).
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
                    &part(&bb.vo, 0, n_up),
                    vo_i,
                    v as i64,
                    1.0,
                    &mut c,
                    oi,
                    end as i64,
                    oi,
                )?;
            }
            let ((hvo, hvv), hoo) = turn_read!(up_vo.join(up_vv)?.join(up_oo)?)?;
            (bb.h_vo, bb.h_vv, bb.h_oo) = (Some(hvo), Some(hvv), Some(hoo));
            q0 += rows;
        }
        // Down a piece of whole rows at a time through the small host
        // end, each row cast into its packed place.
        let mut hr = bb.h_rect.take().expect("the host end is home");
        let piece = (hr.len() / end).max(1);
        let mut r0 = start;
        while r0 < end {
            let r1 = (r0 + piece).min(end);
            hr = turn_read!(
                stream.download(hr, &part(&bb.rect, (r0 - start) * end, (r1 - r0) * end))?
            )?;
            for row in r0..r1 {
                let (from, at) = ((row - r0) * end, pidx(row));
                for (to, x) in tri[at..=at + row].iter_mut().zip(&hr[from..=from + row]) {
                    *to = *x as f32;
                }
            }
            r0 = r1;
        }
        bb.h_rect = Some(hr);
    }
    Ok(())
}

/// `M x` with `A x` a pass over the fp32 triangle: the columns turned to
/// the triangle's row order and cast once, then per row batch its
/// rectangle staged from the packed rows (the upper part of its diagonal
/// block zero, its diagonal halved) and two sgemms,
/// `y[rows] += Rᵀ x[..end]` and `y[..end] += R x[rows]`, folded into the
/// fp64 sum a batch; `(ε_a − ε_i) ∘ x` in fp64. Two rectangles alternate,
/// so the host stages the next batch while the GPU takes this one.
pub struct Fp32Triangle<'a> {
    pub orbitals: (usize, usize),
    pub tri: &'a [f32],
    pub gap: Part<'a, f64>,
    pub b: &'a mut PassBuffers,
}

impl Operator for Fp32Triangle<'_> {
    #[allow(clippy::too_many_lines, reason = "the pass, step for step")]
    fn apply(
        &mut self,
        held: &mut Held<'_>,
        input: &Part<'_, f64>,
        m: usize,
        _fp32: bool,
        output: &mut PartMut<'_, f64>,
    ) -> Status {
        let (o, v) = self.orbitals;
        let n = v * o;
        let (oi, vi, ni, mi) = (o as i32, v as i32, n as i32, m as i32);
        let b = &mut *self.b;
        let gpu = held.gpu(GPU0);
        let stream = gpu.stream();
        // Each column into the row order: U (n_vir × n_occ) as n_occ × n_vir.
        for c in 0..m {
            let col = part(input, c * n, n);
            let mut to = part_mut(&mut b.x64, c * n, n);
            gpu.geam(
                OP_T, OP_T, oi, vi, 1.0, &col, vi, 0.0, &col, vi, &mut to, oi,
            )?;
        }
        fb_recipes::cast(
            gpu,
            &part(&b.x64, 0, n * m),
            &mut part_mut(&mut b.x32, 0, n * m),
        )?;
        stream.zero(&mut part_mut(&mut b.y64, 0, n * m))?;
        let most = b.rect[0].len().min(b.h[0].as_ref().map_or(0, |h| h.len()));
        let mut pending: [Option<fb_core_gpu::device::Pending<'_, PinnedBuf<f32>>>; 2] =
            [None, None];
        for (k, bt) in batches((o, v), most).into_iter().enumerate() {
            let slot = k % 2;
            let (s, e) = (bt.start, bt.end);
            let w = e - s;
            // The host end is home once its last upload has landed.
            if let Some(p) = pending[slot].take() {
                b.h[slot] = Some(turn_read!(p)?);
            }
            let mut h = b.h[slot].take().expect("the host end is home");
            for row in s..e {
                let to = &mut h[(row - s) * e..][..e];
                to[..=row].copy_from_slice(&self.tri[pidx(row)..=pidx(row) + row]);
                to[row] *= 0.5;
                to[row + 1..].fill(0.0);
            }
            let rect = &mut b.rect[slot];
            let up = stream.upload(&mut part_mut(rect, 0, w * e), h)?;
            let r = part(&b.rect[slot], 0, w * e);
            let (wi, ei) = (w as i32, e as i32);
            stream.zero(&mut part_mut(&mut b.y32, 0, n * m))?;
            // y[s..e] += Rᵀ x[..e]: R is e × w at ld e (row r's elements
            // a column).
            gpu.gemm(
                OP_T,
                OP_N,
                wi,
                mi,
                ei,
                1.0f32,
                &r,
                ei,
                &part(&b.x32, 0, (m - 1) * n + e),
                ni,
                1.0f32,
                &mut part_mut(&mut b.y32, s, (m - 1) * n + w),
                ni,
            )?;
            // y[..e] += R x[s..e].
            gpu.gemm(
                OP_N,
                OP_N,
                ei,
                mi,
                wi,
                1.0f32,
                &r,
                ei,
                &part(&b.x32, s, (m - 1) * n + w),
                ni,
                1.0f32,
                &mut part_mut(&mut b.y32, 0, (m - 1) * n + e),
                ni,
            )?;
            fb_recipes::axpy(
                gpu,
                1.0,
                &part(&b.y32, 0, n * m),
                &mut part_mut(&mut b.y64, 0, n * m),
            )?;
            pending[slot] = Some(up);
        }
        for (home, p) in b.h.iter_mut().zip(&mut pending) {
            if let Some(p) = p.take() {
                *home = Some(turn_read!(p)?);
            }
        }
        // The diagonal's product into x64, then A x back to U's order.
        let left = wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT;
        gpu.dgmm(
            left,
            ni,
            mi,
            &part(input, 0, n * m),
            ni,
            &self.gap,
            &mut part_mut(&mut b.x64, 0, n * m),
            ni,
        )?;
        for c in 0..m {
            let (a_u, d_u) = (part(&b.y64, c * n, n), part(&b.x64, c * n, n));
            let mut to = part_mut(output, c * n, n);
            gpu.geam(
                OP_T, OP_N, vi, oi, 1.0, &a_u, oi, 1.0, &d_u, vi, &mut to, vi,
            )?;
        }
        Ok(())
    }
}

/// The row's operator: the fp32 triangle's product when the solver asks
/// fp32, the MO store's fp64 product otherwise.
pub struct Split<'a> {
    pub fp32: Fp32Triangle<'a>,
    pub fp64: MoStore<'a>,
}

impl Operator for Split<'_> {
    fn apply(
        &mut self,
        held: &mut Held<'_>,
        input: &Part<'_, f64>,
        m: usize,
        fp32: bool,
        output: &mut PartMut<'_, f64>,
    ) -> Status {
        if fp32 {
            self.fp32.apply(held, input, m, true, output)
        } else {
            self.fp64.apply(held, input, m, false, output)
        }
    }
}

/// The process's resident peak and now, kB (`VmHWM`, `VmRSS` of
/// `/proc/self/status`).
#[must_use]
pub fn resident() -> (u64, u64) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let field = |name: &str| {
        status
            .lines()
            .find(|l| l.starts_with(name))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|x| x.parse().ok())
            .unwrap_or(0)
    };
    (field("VmHWM:"), field("VmRSS:"))
}

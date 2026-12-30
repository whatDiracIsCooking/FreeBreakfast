//! Forms the fitted block `c = L⁻ᵀ C_leftᵀ B C_right` across the GPUs.
//!
//! Step 1 of [`EriManager::transform_derivative`]: every GPU's pass over
//! its share of B's rows, the sum onto gpu0 and the solve there.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::{DeviceBuf, DeviceTenant};
use fb_core_gpu::device::{
    GpuResources, LEFT, LOWER, NON_UNIT, OP_N, OP_T, Part, blas_extent, part, part_mut,
};
use fb_core_gpu::flow::fan_out;

use super::crossing;
#[cfg(doc)]
use crate::df_eri::EriManager;
use crate::df_eri::fragments::broadcast;
use crate::df_eri::jk_derivative::{sum_onto_gpu0, walk_b};
use crate::df_eri::layout::Regions;
use crate::df_eri::manager::GpuState;
use crate::df_eri::{EriDims, GPU0};

/// Step 1 of [`EriManager::transform_derivative`], the fitted block `c =
/// L⁻ᵀ C_leftᵀ B C_right` into `cf`, gpu0's tenant of it: on several GPUs
/// the two blocks to the others through the host first; every GPU's pass
/// over its share of B's rows, `C_leftᵀ B_Q C_right` into its rows of c,
/// the rest zero; summed onto gpu0 on the host in GPU order, then `c =
/// L⁻ᵀ c` by `l_fac`, the metric's factor. Its regions are the caller's
/// layout's: of `r` the gather weights, the tables, a batch's packed rows,
/// its squares, its half-transform, c and the two blocks' copies; of `p`
/// the tables', the packed rows' and the crossing's host ends.
#[expect(
    clippy::too_many_arguments,
    reason = "the fit's inputs and its regions spelled out"
)]
#[expect(clippy::type_complexity, reason = "the pass's reads and the shares")]
#[expect(
    clippy::too_many_lines,
    reason = "one fit across the GPUs: every stage waits on the streams the last one forked"
)]
pub(super) fn fit(
    gpus: &mut [&mut GpuResources],
    state: &mut [GpuState],
    (reads, shares): (
        (&EriDims, &BasisSet, &[f64], usize),
        &[(Range<usize>, usize)],
    ),
    (
        r,
        [
            weights,
            tables,
            staging,
            squares,
            half,
            cf_at,
            left_at,
            right_at,
        ],
    ): (&Regions, [usize; 8]),
    (p, [h_tables, h_packed, h_x]): (&Regions, [usize; 3]),
    ((left, n_left), (right, n_right)): ((Part<'_, f64>, usize), (Part<'_, f64>, usize)),
    l_fac: &DeviceBuf<f64>,
    cf: &mut DeviceTenant<f64>,
) -> Status {
    let (d, rows) = (reads.0, reads.3);
    let (n, q) = (d.n_ao, d.n_aux);
    let (ni, qi, li, ri) = (
        blas_extent("n", n)?,
        blas_extent("q", q)?,
        blas_extent("n_left", n_left)?,
        blas_extent("n_right", n_right)?,
    );
    let (blocks, lr) = ((n_left, n_right), n_left * n_right);
    let blk = q * lr;
    let several = gpus.len() > 1;
    // Every ring stream forked behind its GPU's work so far, which may
    // still read the regions this pass writes.
    for (gpu, st) in gpus.iter().zip(state.iter()) {
        st.ring[0].fork_from(gpu.stream())?;
    }
    if several {
        for (src, at, cols) in [(left, left_at, n_left), (right, right_at, n_right)] {
            let (to, h) = (r.span(at, n * cols), p.span(h_x, n * cols));
            broadcast(state, &src, &to, &h)?;
        }
    }
    let mut theirs: Vec<DeviceTenant<f64>> = (state.iter_mut().skip(1))
        .map(|st| st.buf.tenant(&r.span::<f64>(cf_at, blk)))
        .collect();
    let ins = std::iter::once(&mut *cf).chain(theirs.iter_mut());
    let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
        .zip(shares)
        .zip(ins)
        .collect();
    fan_out(work, |(((gpu, st), share), cf)| {
        let ring = &st.ring[0];
        let buf = &mut st.buf;
        let mut half = buf.tenant(&r.span::<f64>(half, rows * n * n_left));
        let copies = (gpu.gpu() != GPU0).then(|| {
            (
                buf.tenant(&r.span::<f64>(left_at, n * n_left)),
                buf.tenant(&r.span::<f64>(right_at, n * n_right)),
            )
        });
        let (left, right) = match &copies {
            Some((cl, cr)) => (part(cl, 0, n * n_left), part(cr, 0, n * n_right)),
            None => (left, right),
        };
        gpu.stream().zero(cf)?;
        walk_b(
            reads,
            share.clone(),
            gpu,
            ring,
            (&mut st.buf, &mut st.pinned, &st.resident),
            (r, [weights, tables, staging, squares]),
            (p, [h_tables, h_packed]),
            |gpu, p0, r, sq| {
                let ri_rows = blas_extent("r", r)?;
                if n_right < n_left {
                    // The narrower block first, as the orbital-block
                    // transform takes it: X_Q = B_Q C_right, n × n_right
                    // a row, at m + n (q + n_right Q).
                    gpu.gemm_strided_batched(
                        OP_N,
                        OP_N,
                        ni,
                        ri,
                        ni,
                        1.0,
                        &sq,
                        ni,
                        i64::from(ni) * i64::from(ni),
                        &right,
                        ni,
                        0,
                        0.0,
                        &mut part_mut(&mut half, 0, r * n * n_right),
                        ni,
                        i64::from(ni) * i64::from(ri),
                        ri_rows,
                    )?;
                    // c_(Q, q), p = Σ_m X_Q(m, q) C_left(m, p) into c's
                    // rows at Q + n_aux (q + n_right p): a gemm a right
                    // orbital q, whose columns of c interleave.
                    for qr in 0..n_right {
                        gpu.gemm(
                            OP_T,
                            OP_N,
                            ri_rows,
                            li,
                            ni,
                            1.0,
                            &part(&half, n * qr, r * n * n_right - n * qr),
                            blas_extent("n * n_right", n * n_right)?,
                            &left,
                            ni,
                            0.0,
                            &mut part_mut(&mut *cf, p0 + q * qr, blk - p0 - q * qr),
                            blas_extent("q * n_right", q * n_right)?,
                        )?;
                    }
                    return Ok(());
                }
                // X_Q = B_Q C_left, n × n_left a row, at m + n (p + n_left Q).
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    ni,
                    li,
                    ni,
                    1.0,
                    &sq,
                    ni,
                    i64::from(ni) * i64::from(ni),
                    &left,
                    ni,
                    0,
                    0.0,
                    &mut part_mut(&mut half, 0, r * n * n_left),
                    ni,
                    i64::from(ni) * i64::from(li),
                    ri_rows,
                )?;
                // c_(Q, q), p = Σ_m X_Q(m, p) C_right(m, q) into c's rows
                // at Q + n_aux (q + n_right p): a gemm a left orbital p.
                gpu.gemm_strided_batched(
                    OP_T,
                    OP_N,
                    ri_rows,
                    ri,
                    ni,
                    1.0,
                    &part(&half, 0, r * n * n_left),
                    blas_extent("n * n_left", n * n_left)?,
                    i64::from(ni),
                    &right,
                    ni,
                    0,
                    0.0,
                    &mut part_mut(&mut *cf, p0, blk - p0),
                    qi,
                    i64::from(qi) * i64::from(ri),
                    li,
                )
            },
        )
    })?;
    drop(theirs);
    // On several GPUs, c summed onto gpu0 on the host in GPU order, a
    // run of whole columns at a time; then c = L⁻ᵀ c on gpu0.
    if several {
        let cols = crossing(d, blocks) / q;
        for c0 in (0..lr).step_by(cols) {
            let len = q * cols.min(lr - c0);
            sum_onto_gpu0(gpus, state, (r, p, h_x), (cf_at, q * c0, len), cf)?;
        }
    }
    fb_recipes::trsm(
        gpus[GPU0],
        LEFT,
        LOWER,
        OP_T,
        NON_UNIT,
        qi,
        blas_extent("lr", lr)?,
        1.0,
        l_fac,
        qi,
        cf,
        qi,
    )
}

//! Forms the fitted block `c = L⁻ᵀ C_leftᵀ B C_right` across the GPUs.
//!
//! Step 1 of [`EriManager::transform_derivative`]: every GPU's pass over
//! its share of B's rows, the sum onto gpu0 and the solve there.

use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::DeviceTenant;
use fb_core_gpu::device::{
    GpuResources, LEFT, LOWER, NON_UNIT, OP_N, OP_T, Part, blas_extent, part, part_mut,
};
use fb_core_gpu::flow::fan_out;

use super::{Pass, Widths, crossing};
#[cfg(doc)]
use crate::df_eri::EriManager;
use crate::df_eri::GPU0;
use crate::df_eri::fragments::broadcast;
use crate::df_eri::jk_derivative::{sum_onto_gpu0, walk_b};
use crate::df_eri::lambda::Share;
use crate::df_eri::manager::GpuState;

/// Step 1 of [`EriManager::transform_derivative`], the fitted block `c =
/// L⁻ᵀ C_leftᵀ B C_right` into `cf`, gpu0's tenant of it: on several GPUs
/// the two blocks to the others through the host first; every GPU's pass
/// over its share of B's rows, `C_leftᵀ B_Q C_right` into its rows of c,
/// the rest zero; summed onto gpu0 on the host in GPU order, then `c =
/// L⁻ᵀ c` by `pass.l_fac`, the metric's factor. Its regions are the
/// call's layout's: of `r` the gather weights, the tables, a batch's
/// packed rows, its squares, its half-transform, c and the two blocks'
/// copies; of `p` the tables', the packed rows' and the crossing's host
/// ends.
pub(super) fn fit(
    gpus: &mut [&mut GpuResources],
    state: &mut [GpuState],
    pass: &Pass<'_>,
    cf: &mut DeviceTenant<f64>,
) -> Status {
    let (d, l) = (pass.d, pass.layout);
    let (r, p) = (&l.r, &l.p);
    let e = Extents::of(pass)?;
    let (n, q, blk) = (e.n, e.q, e.blk);
    let (n_left, n_right) = (pass.left.cols, pass.right.cols);
    let lr = n_left * n_right;
    let several = gpus.len() > 1;
    // Every ring stream forked behind its GPU's work so far, which may
    // still read the regions this pass writes.
    for (gpu, st) in gpus.iter().zip(state.iter()) {
        st.ring[0].fork_from(gpu.stream())?;
    }
    if several {
        for (src, at, cols) in [
            (pass.left.c, l.left, n_left),
            (pass.right.c, l.right, n_right),
        ] {
            let (to, h) = (r.span(at, n * cols), p.span(l.h_x, n * cols));
            broadcast(state, &src, &to, &h)?;
        }
    }
    let mut theirs: Vec<DeviceTenant<f64>> = (state.iter_mut().skip(1))
        .map(|st| st.buf.tenant(&r.span::<f64>(l.cf, blk)))
        .collect();
    let ins = std::iter::once(&mut *cf).chain(theirs.iter_mut());
    let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
        .zip(pass.shares)
        .zip(ins)
        .collect();
    fan_out(work, |(((gpu, st), share), cf)| {
        gpu_pass(gpu, st, share, pass, &e, cf)
    })?;
    drop(theirs);
    // On several GPUs, c summed onto gpu0 on the host in GPU order, a
    // run of whole columns at a time; then c = L⁻ᵀ c on gpu0.
    if several {
        let widths = Widths {
            left: n_left,
            right: n_right,
        };
        let cols = crossing(d, widths) / q;
        for c0 in (0..lr).step_by(cols) {
            let len = q * cols.min(lr - c0);
            sum_onto_gpu0(gpus, state, (r, p, l.h_x), (l.cf, q * c0, len), cf)?;
        }
    }
    fb_recipes::trsm(
        gpus[GPU0],
        LEFT,
        LOWER,
        OP_T,
        NON_UNIT,
        e.qi,
        blas_extent("lr", lr)?,
        1.0,
        pass.l_fac,
        e.qi,
        cf,
        e.qi,
    )
}

/// The extents of a pass: `n_ao`, `n_aux`, c's length `blk`, and the BLAS
/// forms of `n_ao`, `n_aux` and the two blocks' widths.
#[derive(Clone, Copy)]
struct Extents {
    n: usize,
    q: usize,
    blk: usize,
    ni: i32,
    qi: i32,
    li: i32,
    ri: i32,
}

impl Extents {
    /// The extents of `pass`, refused past the BLAS's 32-bit dispatch.
    fn of(pass: &Pass<'_>) -> Result<Self, Error> {
        let (n, q) = (pass.d.n_ao, pass.d.n_aux);
        let (n_left, n_right) = (pass.left.cols, pass.right.cols);
        let (ni, qi, li, ri) = (
            blas_extent("n", n)?,
            blas_extent("q", q)?,
            blas_extent("n_left", n_left)?,
            blas_extent("n_right", n_right)?,
        );
        let blk = q * n_left * n_right;
        Ok(Self {
            n,
            q,
            blk,
            ni,
            qi,
            li,
            ri,
        })
    }
}

/// One GPU's pass over its `share` of B's rows: `C_leftᵀ B_Q C_right` into
/// its rows of `cf`, zeroed first, through its copies of the blocks on a
/// GPU past gpu0.
fn gpu_pass(
    gpu: &GpuResources,
    st: &mut GpuState,
    share: &Share<'_>,
    pass: &Pass<'_>,
    e: &Extents,
    cf: &mut DeviceTenant<f64>,
) -> Status {
    let l = pass.layout;
    let (r, p) = (&l.r, &l.p);
    let (n, rows) = (e.n, pass.rows);
    let (n_left, n_right) = (pass.left.cols, pass.right.cols);
    let ring = &st.ring[0];
    let buf = &mut st.buf;
    let mut half = buf.tenant(&r.span::<f64>(l.half, rows * n * n_left));
    let copies = (gpu.gpu() != GPU0).then(|| {
        (
            buf.tenant(&r.span::<f64>(l.left, n * n_left)),
            buf.tenant(&r.span::<f64>(l.right, n * n_right)),
        )
    });
    let (left, right) = match &copies {
        Some((cl, cr)) => (part(cl, 0, n * n_left), part(cr, 0, n * n_right)),
        None => (pass.left.c, pass.right.c),
    };
    let blocks = Blocks {
        left,
        right,
        n_left,
        n_right,
    };
    gpu.stream().zero(cf)?;
    walk_b(
        (pass.d, pass.basis, share.b, rows),
        (share.rows.clone(), share.on_card),
        gpu,
        ring,
        (&mut st.buf, &mut st.pinned, &st.resident),
        (r, [l.weights, l.tables, l.staging, l.squares]),
        (p, [l.h_tables, l.h_packed]),
        |gpu, p0, r, sq| {
            let batch = Batch { p0, rows: r, sq };
            if n_right < n_left {
                right_first(gpu, e, &blocks, &batch, &mut half, cf)
            } else {
                left_first(gpu, e, &blocks, &batch, &mut half, cf)
            }
        },
    )
}

/// A GPU's operands of a batch's contraction: the two blocks of orbitals
/// there and their widths.
struct Blocks<'a> {
    left: Part<'a, f64>,
    right: Part<'a, f64>,
    n_left: usize,
    n_right: usize,
}

/// A batch of B's rows: its first row `p0`, their count and their squares.
struct Batch<'a> {
    p0: usize,
    rows: usize,
    sq: Part<'a, f64>,
}

/// A batch's `r` rows of c from `p0` with the right block the narrower,
/// taken first as the orbital-block transform takes it: `half` holds `X_Q
/// = B_Q C_right` of the squares `sq`.
fn right_first(
    gpu: &GpuResources,
    e: &Extents,
    b: &Blocks<'_>,
    batch: &Batch<'_>,
    half: &mut DeviceTenant<f64>,
    cf: &mut DeviceTenant<f64>,
) -> Status {
    let &Extents {
        n,
        q,
        blk,
        ni,
        li,
        ri,
        ..
    } = e;
    let n_right = b.n_right;
    let (p0, r, sq) = (batch.p0, batch.rows, &batch.sq);
    let ri_rows = blas_extent("r", r)?;
    // X_Q = B_Q C_right, n × n_right a row, at m + n (q + n_right Q).
    gpu.gemm_strided_batched(
        OP_N,
        OP_N,
        ni,
        ri,
        ni,
        1.0,
        sq,
        ni,
        i64::from(ni) * i64::from(ni),
        &b.right,
        ni,
        0,
        0.0,
        &mut part_mut(half, 0, r * n * n_right),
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
            &part(&*half, n * qr, r * n * n_right - n * qr),
            blas_extent("n * n_right", n * n_right)?,
            &b.left,
            ni,
            0.0,
            &mut part_mut(&mut *cf, p0 + q * qr, blk - p0 - q * qr),
            blas_extent("q * n_right", q * n_right)?,
        )?;
    }
    Ok(())
}

/// A batch's `r` rows of c from `p0` with the left block taken first:
/// `half` holds `X_Q = B_Q C_left` of the squares `sq`.
fn left_first(
    gpu: &GpuResources,
    e: &Extents,
    b: &Blocks<'_>,
    batch: &Batch<'_>,
    half: &mut DeviceTenant<f64>,
    cf: &mut DeviceTenant<f64>,
) -> Status {
    let &Extents {
        n,
        blk,
        ni,
        qi,
        li,
        ri,
        ..
    } = e;
    let n_left = b.n_left;
    let (p0, r, sq) = (batch.p0, batch.rows, &batch.sq);
    let ri_rows = blas_extent("r", r)?;
    // X_Q = B_Q C_left, n × n_left a row, at m + n (p + n_left Q).
    gpu.gemm_strided_batched(
        OP_N,
        OP_N,
        ni,
        li,
        ni,
        1.0,
        sq,
        ni,
        i64::from(ni) * i64::from(ni),
        &b.left,
        ni,
        0,
        0.0,
        &mut part_mut(half, 0, r * n * n_left),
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
        &part(&*half, 0, r * n * n_left),
        blas_extent("n * n_left", n * n_left)?,
        i64::from(ni),
        &b.right,
        ni,
        0,
        0.0,
        &mut part_mut(&mut *cf, p0, blk - p0),
        qi,
        i64::from(qi) * i64::from(ri),
        li,
    )
}

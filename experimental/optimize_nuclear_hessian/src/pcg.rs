//! The lockstep preconditioned conjugate gradient, the harness's own copy
//! of `recipes/gpu/src/pcg.rs`'s recurrence (`Solver::recurrence`, the
//! CPHF's solver, `docs/hessian.md`, "The solver"), turn for turn: from
//! `x = 0`, every column its own recurrence, a sweep's product over the
//! active columns (`‖r‖` above the tolerance) gathered side by side,
//! Fletcher-Reeves β, the fp32 phase and its fp64 restart where asked, and
//! one closing fp64 product over every column for the true residuals.
//! Copied rather than called so that a prototype (#3190) can replace the
//! loop, and so that it counts what the recipe does not report: the
//! product-columns in each precision.
//!
//! Its vectors are the [`Vectors`] the caller's step owns, on gpu0.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, part, part_mut, wwr_blas_operation,
    wwr_blas_side_mode,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;

use crate::operator::Operator;

const GPU0: usize = 0;
const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
const LEFT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT;

/// The recipe's fp32 bound ρ: fp32 products while some column's `‖r‖` is
/// above `ρ ‖b‖` and the tolerance.
const FP32_UNTIL: f64 = 1e-7;

/// The solver's vectors on gpu0 for at most `k` columns of order `n`:
/// `r`, `p`, the gathered block and the product, `n k` each, the `2 k`
/// scalars and the device `1.0`, with the scalars' pinned host end.
pub struct Vectors {
    pub r: DeviceBuf<f64>,
    pub p: DeviceBuf<f64>,
    pub gathered: DeviceBuf<f64>,
    pub product: DeviceBuf<f64>,
    pub scalars: DeviceBuf<f64>,
    pub one: DeviceBuf<f64>,
    pub h: Option<PinnedBuf<f64>>,
    pub h_one: Option<PinnedBuf<f64>>,
}

/// What a solve did.
#[derive(Default, Clone, Debug)]
pub struct Counts {
    /// Sweeps, the restart's product not counted as one.
    pub sweeps: usize,
    /// Sweeps whose product was fp32.
    pub fp32_sweeps: usize,
    /// fp64 product-columns: every active column of every fp64 sweep, the
    /// restart's columns and the closing true residuals' columns.
    pub fp64_columns: usize,
    /// fp32 product-columns.
    pub fp32_columns: usize,
    /// Each column's true residual `‖M x − b‖`.
    pub residuals: Vec<f64>,
}

/// `M X = B` from zero for the `k` columns of `b` (each `n` long, one
/// after another) into `x`, preconditioner `diag(diagonal)`, until every
/// column's recurrence `‖r‖` is at or under `tolerance`; with `fp32` the
/// recipe's fp32 sweeps first. `op` is M.
///
/// # Errors
/// `MaxIterationsExceeded` after `max_iterations` sweeps; `Divergence` at
/// `p·Mp ≤ 0`; the operator's, an enqueue's or a read's failure.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "the recipe's recurrence, turn for turn"
)]
pub fn solve(
    held: &mut Held<'_>,
    vectors: &mut Vectors,
    (n, k): (usize, usize),
    (b, diagonal): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    x: &mut impl DeviceSliceMut<f64>,
    (tolerance, max_iterations, fp32_allowed): (f64, usize, bool),
    op: &mut dyn Operator,
) -> Result<Counts> {
    let Vectors {
        r,
        p,
        gathered,
        product,
        scalars,
        one,
        h: home,
        h_one: home_one,
    } = vectors;
    assert!(
        r.len() >= n * k && p.len() >= n * k && gathered.len() >= n * k && product.len() >= n * k,
        "the solver's vectors hold k columns: the budget handed back short buffers"
    );
    let mut counts = Counts {
        residuals: vec![0.0; k],
        ..Counts::default()
    };
    let mut h = home.take().expect("the scalars' host end is home");
    let h_one = home_one.take().expect("the 1.0's host end is home");
    let (ni, ki, nk) = (n as i32, k as i32, n * k);
    let (mut norm, mut rs) = (vec![0.0; k], vec![0.0; k]);
    let mut active: Vec<usize> = Vec::with_capacity(k);

    // x = 0, r = b, p = s = M r, and the device 1.0.
    let gpu = held.gpu(GPU0);
    gpu.stream().zero(&mut part_mut(x, 0, nk))?;
    gpu.stream()
        .copy_device(&mut part_mut(r, 0, nk), &part(b, 0, nk))?;
    gpu.dgmm(LEFT, ni, ki, &*r, ni, diagonal, &mut part_mut(p, 0, nk), ni)?;
    dots(gpu, n, k, (&*r, &*r), &mut part_mut(scalars, 0, k))?;
    dots(gpu, n, k, (&*r, &*p), &mut part_mut(scalars, k, k))?;
    let mut h_one = h_one;
    h_one[0] = 1.0;
    let staged_one = gpu.stream().upload(one, h_one)?;
    let read = gpu.stream().download(h, &part(&*scalars, 0, 2 * k))?;
    let (read, h_one) = turn_read!(read.join(staged_one)?)?;
    h = read;
    *home_one = Some(h_one);
    for j in 0..k {
        (norm[j], rs[j]) = (h[j].sqrt(), h[k + j]);
    }

    let b_norm = norm.clone();
    let mut fp32 = fp32_allowed;
    let rho = FP32_UNTIL;
    loop {
        if fp32
            && (counts.sweeps >= max_iterations / 2
                || (0..k).all(|j| norm[j] <= rho * b_norm[j] || norm[j] <= tolerance))
        {
            // The restart: r = b − M x by an fp64 product over every
            // column, p = s = M r.
            fp32 = false;
            active.clear();
            active.extend(0..k);
            op.apply(
                held,
                &part(&*x, 0, nk),
                k,
                false,
                &mut part_mut(product, 0, nk),
            )?;
            counts.fp64_columns += k;
            let gpu = held.gpu(GPU0);
            gpu.geam(
                OP_N,
                OP_N,
                ni,
                ki,
                1.0,
                &part(b, 0, nk),
                ni,
                -1.0,
                &part(&*product, 0, nk),
                ni,
                &mut part_mut(r, 0, nk),
                ni,
            )?;
            gpu.dgmm(LEFT, ni, ki, &*r, ni, diagonal, &mut part_mut(p, 0, nk), ni)?;
            dots(gpu, n, k, (&*r, &*r), &mut part_mut(scalars, 0, k))?;
            dots(gpu, n, k, (&*r, &*p), &mut part_mut(scalars, k, k))?;
            h = turn_read!(gpu.stream().download(h, &part(&*scalars, 0, 2 * k))?)?;
            for j in 0..k {
                (norm[j], rs[j]) = (h[j].sqrt(), h[k + j]);
            }
        }
        active.clear();
        active.extend((0..k).filter(|&j| norm[j] > tolerance || norm[j].is_nan()));
        if active.is_empty() {
            break;
        }
        if counts.sweeps == max_iterations {
            *home = Some(h);
            return Err(Error::max_iterations_exceeded(format!(
                "harness: {} of {k} columns above {tolerance:.1e} after {max_iterations} sweeps",
                active.len()
            )));
        }
        counts.sweeps += 1;
        let (m, every) = (active.len(), active.len() == k);
        let mi = m as i32;

        let gpu = held.gpu(GPU0);
        if !every {
            gather(gpu, n, &active, &*p, gathered)?;
        }
        {
            let directions = part(if every { &*p } else { &*gathered }, 0, n * m);
            op.apply(held, &directions, m, fp32, &mut part_mut(product, 0, n * m))?;
            if fp32 {
                counts.fp32_sweeps += 1;
                counts.fp32_columns += m;
            } else {
                counts.fp64_columns += m;
            }
            let gpu = held.gpu(GPU0);
            dots(
                gpu,
                n,
                m,
                (&directions, &*product),
                &mut part_mut(scalars, 0, m),
            )?;
        }
        let gpu = held.gpu(GPU0);
        h = turn_read!(gpu.stream().download(h, &part(&*scalars, 0, m))?)?;
        if let Some((i, &j)) = active
            .iter()
            .enumerate()
            .find(|&(i, _)| h[i] <= 0.0 || h[i].is_nan())
        {
            let curvature = h[i];
            *home = Some(h);
            return Err(Error::divergence(format!(
                "harness: p·Mp = {curvature:.3e} in column {j} at sweep {}",
                counts.sweeps
            )));
        }
        for (i, &j) in active.iter().enumerate() {
            let alpha = rs[j] / h[i];
            axpy(
                gpu,
                n,
                alpha,
                &part(&*p, j * n, n),
                one,
                (1.0, &mut part_mut(x, j * n, n)),
            )?;
            axpy(
                gpu,
                n,
                -alpha,
                &part(&*product, i * n, n),
                one,
                (1.0, &mut part_mut(r, j * n, n)),
            )?;
        }

        if !every {
            gather(gpu, n, &active, &*r, gathered)?;
        }
        {
            let residual = part(if every { &*r } else { &*gathered }, 0, n * m);
            let mut s = part_mut(product, 0, n * m);
            gpu.dgmm(LEFT, ni, mi, &residual, ni, diagonal, &mut s, ni)?;
            dots(
                gpu,
                n,
                m,
                (&residual, &residual),
                &mut part_mut(scalars, 0, m),
            )?;
            dots(gpu, n, m, (&residual, &s), &mut part_mut(scalars, m, m))?;
        }
        h = turn_read!(gpu.stream().download(h, &part(&*scalars, 0, 2 * m))?)?;
        let last = counts.sweeps == max_iterations;
        for (i, &j) in active.iter().enumerate() {
            norm[j] = h[i].sqrt();
            if last || norm[j] <= tolerance {
                continue;
            }
            let beta = h[m + i] / rs[j];
            axpy(
                gpu,
                n,
                1.0,
                &part(&*product, i * n, n),
                one,
                (beta, &mut part_mut(p, j * n, n)),
            )?;
            rs[j] = h[m + i];
        }
    }

    // The true residuals: M x − b over every column, one more product.
    op.apply(
        held,
        &part(&*x, 0, nk),
        k,
        false,
        &mut part_mut(product, 0, nk),
    )?;
    counts.fp64_columns += k;
    let gpu = held.gpu(GPU0);
    gpu.geam(
        OP_N,
        OP_N,
        ni,
        ki,
        1.0,
        &part(&*product, 0, nk),
        ni,
        -1.0,
        &part(b, 0, nk),
        ni,
        &mut part_mut(gathered, 0, nk),
        ni,
    )?;
    dots(
        gpu,
        n,
        k,
        (&*gathered, &*gathered),
        &mut part_mut(scalars, 0, k),
    )?;
    h = turn_read!(gpu.stream().download(h, &part(&*scalars, 0, k))?)?;
    for (residual, square) in counts.residuals.iter_mut().zip(&h[..k]) {
        *residual = square.sqrt();
    }
    *home = Some(h);
    Ok(counts)
}

/// `into[i] = u_i · v_i` for `m` columns of order `n`: one batched GEMM.
pub(crate) fn dots(
    gpu: &GpuResources,
    n: usize,
    m: usize,
    (u, v): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    into: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (ni, mi, stride) = (n as i32, m as i32, n as i64);
    gpu.gemm_strided_batched(
        OP_T, OP_N, 1, 1, ni, 1.0, u, ni, stride, v, ni, stride, 0.0, into, 1, 1, mi,
    )
}

/// `y = alpha u + beta y`, one column, a GEMM against the device `1.0`.
pub(crate) fn axpy(
    gpu: &GpuResources,
    n: usize,
    alpha: f64,
    u: &impl DeviceSlice<f64>,
    one: &DeviceBuf<f64>,
    (beta, y): (f64, &mut impl DeviceSliceMut<f64>),
) -> Status {
    let ni = n as i32;
    gpu.gemm(OP_N, OP_N, ni, 1, 1, alpha, u, ni, one, 1, beta, y, ni)
}

/// The listed `columns` of `from` copied side by side into `into`'s head.
pub(crate) fn gather(
    gpu: &GpuResources,
    n: usize,
    columns: &[usize],
    from: &DeviceBuf<f64>,
    into: &mut DeviceBuf<f64>,
) -> Status {
    for (i, &j) in columns.iter().enumerate() {
        gpu.stream()
            .copy_device(&mut part_mut(into, i * n, n), &part(from, j * n, n))?;
    }
    Ok(())
}

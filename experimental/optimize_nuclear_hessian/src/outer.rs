//! The inner-outer solve (#3188's, the README's "Probe"): the outer
//! flexible PCG on the exact fp64 operator, Polak-Ribière β, its
//! preconditioner an approximate solve of `Ã z = r` a column by the inner
//! operator; the inner, the baseline's PCG (Fletcher-Reeves, the floored
//! `(ε_a − ε_i)⁻¹`), a column stopped once its recurrence `‖r‖` is at or
//! under [`INNER_RELATIVE`] of the outer residual's norm. The count of an
//! exact product is the probe's: every active column of every outer sweep
//! and the closing true residual's product over every column.
//!
//! The inner recurrence is in fp64 on the device; its product is the inner
//! operator's, fp32 (`crate::kept`). The probe ran its inner vectors in
//! fp32 too; only the product's flops are counted, so the counts read the
//! same.

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
use fb_core_gpu::device::{Part, part, part_mut, wwr_blas_operation, wwr_blas_side_mode};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;

use crate::operator::Operator;
use crate::pcg::{axpy, dots, gather};

const GPU0: usize = 0;
const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const LEFT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT;
/// The inner solve's stop, relative to the outer residual's norm a column.
pub const INNER_RELATIVE: f64 = 1e-2;
/// The inner's sweeps at most a call.
const INNER_MAX: usize = 200;

/// The solve's vectors on gpu0, `n k` each but the scalars.
pub struct Vectors {
    /// The outer's: r, p, the residual before the sweep, the gathered
    /// block, the product, a second gathered block.
    pub r: DeviceBuf<f64>,
    pub p: DeviceBuf<f64>,
    pub r_old: DeviceBuf<f64>,
    pub gathered: DeviceBuf<f64>,
    pub product: DeviceBuf<f64>,
    pub second: DeviceBuf<f64>,
    /// The inner's: z, r, p, the product and the gathered block.
    pub z: DeviceBuf<f64>,
    pub ri: DeviceBuf<f64>,
    pub pi: DeviceBuf<f64>,
    pub qi: DeviceBuf<f64>,
    pub gi: DeviceBuf<f64>,
    /// `2 k` scalars and the device 1.0, with their host ends.
    pub scalars: DeviceBuf<f64>,
    pub one: DeviceBuf<f64>,
    pub h: Option<PinnedBuf<f64>>,
    pub h_one: Option<PinnedBuf<f64>>,
}

/// What an inner-outer solve did.
#[derive(Default, Clone, Debug)]
pub struct Counts {
    pub outer_sweeps: usize,
    /// Exact fp64 product-columns, the closing one's in.
    pub exact_columns: usize,
    /// The inner's product-columns (fp32) and its sweeps, all calls.
    pub inner_columns: usize,
    pub inner_sweeps: usize,
    /// Each column's true residual `‖M x − b‖`.
    pub residuals: Vec<f64>,
}

/// Read the first `len` scalars back.
fn read(held: &mut Held<'_>, v: &mut Vectors, len: usize) -> Result<Vec<f64>> {
    let gpu = held.gpu(GPU0);
    let h = v.h.take().expect("the scalars' host end is home");
    let h = turn_read!(gpu.stream().download(h, &part(&v.scalars, 0, len))?)?;
    let out = h[..len].to_vec();
    v.h = Some(h);
    Ok(out)
}

/// Copy column `i` of `from` into column `j` of `into`.
fn copy_column(
    held: &mut Held<'_>,
    n: usize,
    (from, i): (&DeviceBuf<f64>, usize),
    (into, j): (&mut DeviceBuf<f64>, usize),
) -> Result<()> {
    held.gpu(GPU0)
        .stream()
        .copy_device(&mut part_mut(into, j * n, n), &part(from, i * n, n))
}

/// `M X = B` from zero for the `k` columns of `b` into `x` by the
/// flexible outer PCG on `exact`, preconditioned by `inner`'s PCG.
///
/// # Errors
/// `MaxIterationsExceeded`, `Divergence` at `p·Mp ≤ 0` in either loop,
/// an operator's, an enqueue's or a read's failure.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "the two loops"
)]
pub fn solve(
    held: &mut Held<'_>,
    v: &mut Vectors,
    (n, k): (usize, usize),
    (b, inverse): (&Part<'_, f64>, &Part<'_, f64>),
    x: &mut DeviceBuf<f64>,
    (tolerance, max_iterations): (f64, usize),
    exact: &mut dyn Operator,
    inner: &mut dyn Operator,
) -> Result<Counts> {
    let mut counts = Counts {
        residuals: vec![0.0; k],
        ..Counts::default()
    };
    let nk = n * k;
    {
        let gpu = held.gpu(GPU0);
        gpu.stream().zero(&mut part_mut(x, 0, nk))?;
        gpu.stream()
            .copy_device(&mut part_mut(&mut v.r, 0, nk), &part(b, 0, nk))?;
        let mut h_one = v.h_one.take().expect("home");
        h_one[0] = 1.0;
        v.h_one = Some(turn_read!(gpu.stream().upload(&mut v.one, h_one)?)?);
        dots(gpu, n, k, (&v.r, &v.r), &mut part_mut(&mut v.scalars, 0, k))?;
    }
    let mut norm: Vec<f64> = read(held, v, k)?.iter().map(|x| x.sqrt()).collect();
    let mut rs = vec![0.0; k];
    let mut active: Vec<usize> = (0..k).filter(|&j| norm[j] > tolerance).collect();

    // s = inner(r), p = s, rs = r·s over the active columns.
    if !active.is_empty() {
        precondition(held, v, n, &active, &norm, inverse, inner, &mut counts)?;
        let m = active.len();
        for (i, &j) in active.iter().enumerate() {
            copy_column(held, n, (&v.z, i), (&mut v.p, j))?;
        }
        {
            let gpu = held.gpu(GPU0);
            gather(gpu, n, &active, &v.r, &mut v.gathered)?;
            dots(
                gpu,
                n,
                m,
                (&v.gathered, &v.z),
                &mut part_mut(&mut v.scalars, 0, m),
            )?;
        }
        for (i, x) in read(held, v, m)?.into_iter().enumerate() {
            rs[active[i]] = x;
        }
    }

    while !active.is_empty() {
        if counts.outer_sweeps == max_iterations {
            return Err(Error::max_iterations_exceeded(format!(
                "inner-outer: {} of {k} columns above {tolerance:.1e} after {max_iterations} \
                 outer sweeps",
                active.len()
            )));
        }
        counts.outer_sweeps += 1;
        let m = active.len();
        gather(held.gpu(GPU0), n, &active, &v.p, &mut v.gathered)?;
        exact.apply(
            held,
            &part(&v.gathered, 0, n * m),
            m,
            false,
            &mut part_mut(&mut v.product, 0, n * m),
        )?;
        counts.exact_columns += m;
        {
            let gpu = held.gpu(GPU0);
            dots(
                gpu,
                n,
                m,
                (&v.gathered, &v.product),
                &mut part_mut(&mut v.scalars, 0, m),
            )?;
        }
        let curvature = read(held, v, m)?;
        if let Some((i, c)) = curvature
            .iter()
            .enumerate()
            .find(|(_, c)| **c <= 0.0 || c.is_nan())
        {
            return Err(Error::divergence(format!(
                "inner-outer: p·Mp = {c:.3e} in column {} at outer sweep {}",
                active[i], counts.outer_sweeps
            )));
        }
        {
            let gpu = held.gpu(GPU0);
            for (i, &j) in active.iter().enumerate() {
                let alpha = rs[j] / curvature[i];
                axpy(
                    gpu,
                    n,
                    alpha,
                    &part(&v.p, j * n, n),
                    &v.one,
                    (1.0, &mut part_mut(x, j * n, n)),
                )?;
                gpu.stream()
                    .copy_device(&mut part_mut(&mut v.r_old, j * n, n), &part(&v.r, j * n, n))?;
                axpy(
                    gpu,
                    n,
                    -alpha,
                    &part(&v.product, i * n, n),
                    &v.one,
                    (1.0, &mut part_mut(&mut v.r, j * n, n)),
                )?;
            }
            gather(gpu, n, &active, &v.r, &mut v.gathered)?;
            dots(
                gpu,
                n,
                m,
                (&v.gathered, &v.gathered),
                &mut part_mut(&mut v.scalars, 0, m),
            )?;
        }
        for (i, x) in read(held, v, m)?.into_iter().enumerate() {
            norm[active[i]] = x.sqrt();
        }
        let going: Vec<usize> = active
            .iter()
            .copied()
            .filter(|&j| norm[j] > tolerance || norm[j].is_nan())
            .collect();
        if !going.is_empty() && counts.outer_sweeps < max_iterations {
            precondition(held, v, n, &going, &norm, inverse, inner, &mut counts)?;
            let g = going.len();
            {
                // rs_new = r·s and (r − r_old)·s, the Polak-Ribière β's.
                let gpu = held.gpu(GPU0);
                gather(gpu, n, &going, &v.r, &mut v.gathered)?;
                gather(gpu, n, &going, &v.r_old, &mut v.second)?;
                gpu.geam(
                    OP_N,
                    OP_N,
                    n as i32,
                    g as i32,
                    1.0,
                    &part(&v.gathered, 0, n * g),
                    n as i32,
                    -1.0,
                    &part(&v.second, 0, n * g),
                    n as i32,
                    &mut part_mut(&mut v.product, 0, n * g),
                    n as i32,
                )?;
                dots(
                    gpu,
                    n,
                    g,
                    (&v.gathered, &v.z),
                    &mut part_mut(&mut v.scalars, 0, g),
                )?;
                dots(
                    gpu,
                    n,
                    g,
                    (&v.product, &v.z),
                    &mut part_mut(&mut v.scalars, g, g),
                )?;
            }
            let h = read(held, v, 2 * g)?;
            let gpu = held.gpu(GPU0);
            for (i, &j) in going.iter().enumerate() {
                let beta = h[g + i] / rs[j];
                // p = s + β p.
                axpy(
                    gpu,
                    n,
                    1.0,
                    &part(&v.z, i * n, n),
                    &v.one,
                    (beta, &mut part_mut(&mut v.p, j * n, n)),
                )?;
                rs[j] = h[i];
            }
        }
        active = going;
    }

    // The true residuals: one exact product over every column.
    exact.apply(
        held,
        &part(&*x, 0, nk),
        k,
        false,
        &mut part_mut(&mut v.product, 0, nk),
    )?;
    counts.exact_columns += k;
    {
        let gpu = held.gpu(GPU0);
        gpu.geam(
            OP_N,
            OP_N,
            n as i32,
            k as i32,
            1.0,
            &part(&v.product, 0, nk),
            n as i32,
            -1.0,
            &part(b, 0, nk),
            n as i32,
            &mut part_mut(&mut v.gathered, 0, nk),
            n as i32,
        )?;
        dots(
            gpu,
            n,
            k,
            (&v.gathered, &v.gathered),
            &mut part_mut(&mut v.scalars, 0, k),
        )?;
    }
    for (r, x) in counts.residuals.iter_mut().zip(read(held, v, k)?) {
        *r = x.sqrt();
    }
    Ok(counts)
}

/// The inner solve of `Ã z = r` for the outer's `columns` (their `r` in
/// `v.r`), into `v.z`'s head side by side: the baseline's PCG from zero
/// with the floored diagonal `inverse`, Fletcher-Reeves β, a column
/// stopped once its `‖r‖` is at or under [`INNER_RELATIVE`] of `norm`.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "the inner loop"
)]
fn precondition(
    held: &mut Held<'_>,
    v: &mut Vectors,
    n: usize,
    columns: &[usize],
    norm: &[f64],
    inverse: &Part<'_, f64>,
    inner: &mut dyn Operator,
    counts: &mut Counts,
) -> Result<()> {
    let k = columns.len();
    let (ni, ki, nk) = (n as i32, k as i32, n * k);
    let stop: Vec<f64> = columns.iter().map(|&j| INNER_RELATIVE * norm[j]).collect();
    let (mut rs, mut inorm) = (vec![0.0; k], vec![0.0; k]);
    {
        let gpu = held.gpu(GPU0);
        gpu.stream().zero(&mut part_mut(&mut v.z, 0, nk))?;
        gather(gpu, n, columns, &v.r, &mut v.ri)?;
        gpu.dgmm(
            LEFT,
            ni,
            ki,
            &part(&v.ri, 0, nk),
            ni,
            inverse,
            &mut part_mut(&mut v.pi, 0, nk),
            ni,
        )?;
        dots(
            gpu,
            n,
            k,
            (&v.ri, &v.ri),
            &mut part_mut(&mut v.scalars, 0, k),
        )?;
        dots(
            gpu,
            n,
            k,
            (&v.ri, &v.pi),
            &mut part_mut(&mut v.scalars, k, k),
        )?;
    }
    let h = read(held, v, 2 * k)?;
    for j in 0..k {
        (inorm[j], rs[j]) = (h[j].sqrt(), h[k + j]);
    }
    let mut active: Vec<usize> = (0..k).filter(|&j| inorm[j] > stop[j]).collect();
    let mut sweeps = 0;
    while !active.is_empty() {
        if sweeps == INNER_MAX {
            return Err(Error::max_iterations_exceeded(format!(
                "inner: {} of {k} columns above their stop after {INNER_MAX} sweeps",
                active.len()
            )));
        }
        sweeps += 1;
        let m = active.len();
        gather(held.gpu(GPU0), n, &active, &v.pi, &mut v.gi)?;
        inner.apply(
            held,
            &part(&v.gi, 0, n * m),
            m,
            true,
            &mut part_mut(&mut v.qi, 0, n * m),
        )?;
        counts.inner_columns += m;
        dots(
            held.gpu(GPU0),
            n,
            m,
            (&v.gi, &v.qi),
            &mut part_mut(&mut v.scalars, 0, m),
        )?;
        let curvature = read(held, v, m)?;
        if let Some(c) = curvature.iter().find(|c| **c <= 0.0 || c.is_nan()) {
            return Err(Error::divergence(format!(
                "inner: p·Ãp = {c:.3e} at inner sweep {sweeps}"
            )));
        }
        {
            let gpu = held.gpu(GPU0);
            for (i, &j) in active.iter().enumerate() {
                let alpha = rs[j] / curvature[i];
                axpy(
                    gpu,
                    n,
                    alpha,
                    &part(&v.pi, j * n, n),
                    &v.one,
                    (1.0, &mut part_mut(&mut v.z, j * n, n)),
                )?;
                axpy(
                    gpu,
                    n,
                    -alpha,
                    &part(&v.qi, i * n, n),
                    &v.one,
                    (1.0, &mut part_mut(&mut v.ri, j * n, n)),
                )?;
            }
            gather(gpu, n, &active, &v.ri, &mut v.gi)?;
            // s = D⁻¹ r into the product's room.
            gpu.dgmm(
                LEFT,
                ni,
                m as i32,
                &part(&v.gi, 0, n * m),
                ni,
                inverse,
                &mut part_mut(&mut v.qi, 0, n * m),
                ni,
            )?;
            dots(
                gpu,
                n,
                m,
                (&v.gi, &v.gi),
                &mut part_mut(&mut v.scalars, 0, m),
            )?;
            dots(
                gpu,
                n,
                m,
                (&v.gi, &v.qi),
                &mut part_mut(&mut v.scalars, m, m),
            )?;
        }
        let h = read(held, v, 2 * m)?;
        let gpu = held.gpu(GPU0);
        let mut going = Vec::with_capacity(m);
        for (i, &j) in active.iter().enumerate() {
            inorm[j] = h[i].sqrt();
            if inorm[j] <= stop[j] {
                continue;
            }
            going.push(j);
            let beta = h[m + i] / rs[j];
            axpy(
                gpu,
                n,
                1.0,
                &part(&v.qi, i * n, n),
                &v.one,
                (beta, &mut part_mut(&mut v.pi, j * n, n)),
            )?;
            rs[j] = h[m + i];
        }
        active = going;
    }
    counts.inner_sweeps += sweeps;
    Ok(())
}

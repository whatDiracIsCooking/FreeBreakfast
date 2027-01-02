//! The rotation terms with X(t_i) formed a batch of Ḃ at a time.
//!
//! `mrpt/gpu/src/nevpt2/hessian/rotation.rs`'s `rotation_terms`, whose
//! parts are private, copied at 1bc1a84f4 and cut in two: [`x_of`] over
//! each batch's Ḃ_J while it is there, then [`rows`] over the `n_mo²`
//! stacks alone.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, OP_T, Part, part, part_mut, split_at_mut,
};
use fb_core_gpu::turn_read;
use fb_recipes::einsum::{Block, permute};

use crate::transform::Extents;

/// The point and the adjoint.
pub struct Point<'a> {
    pub h_mo: Part<'a, f64>,
    pub b_mo: Part<'a, f64>,
    pub h_bar: Part<'a, f64>,
    pub lambda: Part<'a, f64>,
}

/// τκ, κκ and the κ_oo rows, `k × k` column-major.
#[derive(Clone)]
pub struct Terms {
    pub tau: Vec<f64>,
    pub kappa: Vec<f64>,
    pub kappa_oo: Vec<f64>,
}

/// The doubles [`rows`] takes over `k` coordinates.
#[must_use]
pub fn scratch_len(e: Extents, k: usize) -> usize {
    let m2 = e.m * e.m;
    (2 + 3 * k + e.q) * m2 + k * k
}

/// X(M) = 2 (M_h h̄ + Σ_Q M_Q Λ_Q) into `out`, a walk-free `2 n_aux n_mo³`
/// flops.
///
/// # Errors
/// A gemm's.
pub fn x_of(
    gpu: &GpuResources,
    e: Extents,
    at: &Point<'_>,
    (m_h, m_b): (&Part<'_, f64>, &Part<'_, f64>),
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (mi, qmi) = (e.mi, e.qmi);
    gpu.gemm(
        OP_N, OP_N, mi, mi, mi, 2.0, m_h, mi, &at.h_bar, mi, 0.0, out, mi,
    )?;
    gpu.gemm(
        OP_T, OP_N, mi, mi, qmi, 2.0, m_b, qmi, &at.lambda, qmi, 1.0, out, mi,
    )
}

/// The three parts from every coordinate's X(t) in `x_t`, which is
/// overwritten, κ and κ_nr.
///
/// # Errors
/// A gemm's, a copy's or a read's.
pub fn rows(
    gpu: &GpuResources,
    e: Extents,
    at: &Point<'_>,
    (x_t, kappa, kappa_nr): (&mut impl DeviceSliceMut<f64>, Part<'_, f64>, Part<'_, f64>),
    host: &mut Option<PinnedScratch<'_, f64>>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Terms> {
    let Extents { m, q, mi, qi, qmi } = e;
    let (m2, bq, stride) = (m * m, q * m * m, i64::from(qmi));
    let k = kappa.len() / m2;
    let narrow = |n: usize| i32::try_from(n).expect("a 32-bit extent");
    let (ki, m2i) = (narrow(k), narrow(m2));
    let (mut x_n, mut rest) = split_at_mut(scratch, m2);
    let (mut y, mut rest) = split_at_mut(&mut rest, k * m2);
    let (mut v, mut rest) = split_at_mut(&mut rest, k * m2);
    let (mut t_oo, mut rest) = split_at_mut(&mut rest, k * m2);
    let (mut work, mut rest) = split_at_mut(&mut rest, m2);
    let (mut kl, mut gram_out) = split_at_mut(&mut rest, bq);

    x_of(gpu, e, at, (&at.h_mo, &at.b_mo), &mut x_n)?;
    for i in 0..k {
        let (ki_, nr) = (part(&kappa, i * m2, m2), part(&kappa_nr, i * m2, m2));
        // Y_i = κᵀ X_N + 2 h κ h̄ + 2 Σ_Q B_Q κ Λ_Q.
        let mut yi = part_mut(&mut y, i * m2, m2);
        gpu.gemm(
            OP_T, OP_N, mi, mi, mi, 1.0, &ki_, mi, &x_n, mi, 0.0, &mut yi, mi,
        )?;
        gpu.gemm(
            OP_N, OP_N, mi, mi, mi, 1.0, &at.h_mo, mi, &ki_, mi, 0.0, &mut work, mi,
        )?;
        gpu.gemm(
            OP_N, OP_N, mi, mi, mi, 2.0, &work, mi, &at.h_bar, mi, 1.0, &mut yi, mi,
        )?;
        gpu.gemm_strided_batched(
            OP_N, OP_T, qi, mi, mi, 1.0, &at.lambda, qi, stride, &ki_, mi, 0, 0.0, &mut kl, qi,
            stride, mi,
        )?;
        gpu.gemm(
            OP_T, OP_N, mi, mi, qmi, 2.0, &at.b_mo, qmi, &kl, qmi, 1.0, &mut yi, mi,
        )?;
        // V_i = X_N κ_nr − κ_nr X_N.
        let mut vi = part_mut(&mut v, i * m2, m2);
        gpu.gemm(
            OP_N, OP_N, mi, mi, mi, 1.0, &x_n, mi, &nr, mi, 0.0, &mut vi, mi,
        )?;
        gpu.gemm(
            OP_N, OP_N, mi, mi, mi, -1.0, &nr, mi, &x_n, mi, 1.0, &mut vi, mi,
        )?;
    }
    // X(I^i) = X(t_i) − Y_i, and κ_oo = κ − κ_nr.
    let flat = Block::whole(&[k * m2]);
    permute(gpu, -1.0, (&y, &flat), 1.0, (&mut *x_t, &flat))?;
    gpu.stream().copy_device(&mut t_oo, &kappa)?;
    permute(gpu, -1.0, (&kappa_nr, &flat), 1.0, (&mut t_oo, &flat))?;

    let mut gram = |a: &Part<'_, f64>, b: &Part<'_, f64>, scale: f64| -> Result<Vec<f64>> {
        let mut out = part_mut(&mut gram_out, 0, k * k);
        gpu.gemm(
            OP_T, OP_N, ki, ki, m2i, 1.0, a, m2i, b, m2i, 0.0, &mut out, ki,
        )?;
        let g = read(gpu, &out, host)?;
        Ok((0..k * k)
            .map(|at| scale * (g[at] + g[(at % k) * k + at / k]))
            .collect())
    };
    Ok(Terms {
        tau: gram(&kappa, &part(&*x_t, 0, k * m2), 1.0)?,
        kappa: gram(&kappa, &part(&y, 0, k * m2), 0.5)?,
        kappa_oo: gram(&part(&t_oo, 0, k * m2), &part(&v, 0, k * m2), 0.5)?,
    })
}

/// `from` on the host through the pinned end.
///
/// # Errors
/// The copy's.
pub fn read(
    gpu: &GpuResources,
    from: &impl DeviceSlice<f64>,
    host: &mut Option<PinnedScratch<'_, f64>>,
) -> Result<Vec<f64>> {
    let end = host.take().expect("the host end is home");
    let end = turn_read!(gpu.stream().download(end, from)?)?;
    let got = end[..from.len()].to_vec();
    *host = Some(end);
    Ok(got)
}

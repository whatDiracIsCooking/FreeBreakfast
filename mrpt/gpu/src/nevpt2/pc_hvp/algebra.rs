//! Sizes the product's d² algebra on the device and moves its operands
//! through the host end.
//!
//! # On the device
//!
//! Every `d²`- or `m²`-sized matrix of the product is on the device, in
//! [`couplings_hvp_scratch`]'s scratch, `ALGEBRA` (21) slots of `d²` (2 MiB
//! each at n_act = 8, past the allocation record a step's body is held
//! to, `docs/memory.md`, "The budget"), and its products are the guard's
//! gemms: the base walk's U, V, M and M_Δ, put up once; Ṡ and K̇, summed
//! from the polarization's two S and K as `c S · 1 + Ṡ`; Ṡ′ and K̇′; the
//! kept span's E, Θ, Θ′, U̇ and `Vᵀ K U`, and its `Ẏ`; the multipliers'
//! tangent's Ṁ = Ȧ Wᵀ + A Ẇᵀ and Ṁ_Δ = (A Δ̇ + Ȧ Δ) Wᵀ + A Δ Ẇᵀ, `Ȧ g =
//! K̇′ G + Δ Ṡ′ G + Δ̇ g` and `aᵀ Ṡ′ w`, each over a run of tuples a tile
//! of the walks' own scratch holds, which that stage takes between two. Every fixed walk's held set has its four d²-sized fields there,
//! [`Part`]s ([`super::super::pc_adjoint::HeldField`]): a rung's `c M` and `c M_Δ`
//! are scaled on the device, not cloned on the host. The host keeps the
//! rows (below) and the elementwise steps no gemm is, the division by
//! λ + Δ and by the gaps Γ (`nd × m`, a quarter of `d²` at most). The
//! multipliers g = y / (λ + Δ) are not held but read where they are used,
//! and each tuple's a and w, with their tangents, go up a run of tuples at
//! a time through the host end, never a row long on the heap. The
//! arithmetic is the host's up to each gemm's order of summation.

use std::ops::DerefMut;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, Part, part_mut,
};
use fb_core_gpu::turn_read;

use super::super::pc_adjoint::Held;
#[cfg(doc)]
use super::energy::couplings_hvp_scratch;
use crate::integrals::Counts;

/// The `d²` slots of the product's d² algebra on the device (the module's
/// "On the device"): the base walk's U, V, M and M_Δ, the held sets' M and
/// M_Δ, Ṡ′ and K̇′, the kept span's E, Θ, Θ′, U̇, `Vᵀ K U` and Ū's rows
/// `Vᵀ Ū`, and seven tiles, which hold Ṡ and K̇, then the span bar's
/// operands.
const ALGEBRA: usize = 21;

/// The doubles of the product's d² algebra at a class's `d`: [`ALGEBRA`]
/// slots of `d²` and the one a sum by gemm reads.
pub(in crate::nevpt2) fn algebra_len(d: usize) -> usize {
    ALGEBRA * d * d + 1
}

/// The Euclidean norm.
pub(in crate::nevpt2) fn norm(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// A held set at `base`'s λ and σ over the device's `u`, `v`, `m` and
/// `m_delta`, its orbital-energy bars zero and its rows `none`, empty:
/// its walk takes them a batch at a time.
#[expect(
    clippy::disallowed_macros,
    reason = "the orbital-energy bars on the host, n_core and n_virt long"
)]
pub(in crate::nevpt2) fn at_base<'a, B>(
    base: &Held<B>,
    counts: &Counts,
    (u, v): (Part<'a, f64>, Part<'a, f64>),
    (m, m_delta, none): (Part<'a, f64>, Part<'a, f64>, Part<'a, f64>),
) -> Held<Part<'a, f64>> {
    Held {
        u,
        lambda: base.lambda.clone(),
        v,
        sigma: base.sigma.clone(),
        y: none,
        delta: none,
        y_bar: none,
        m,
        m_delta,
        core_bar: vec![0.0; counts.core],
        virt_bar: vec![0.0; counts.virt],
        ys: none,
        ys_bar: none,
        h_frame: Vec::new(),
    }
}

/// `to = c x`, `x` `m × m`, into the head of `to`.
#[track_caller]
pub(in crate::nevpt2) fn scale(
    gpu: &GpuResources,
    (c, x, m): (f64, &impl DeviceSlice<f64>, i32),
    to: &mut impl DeviceSliceMut<f64>,
) -> Status {
    gpu.geam(OP_N, OP_N, m, m, c, x, m, 0.0, x, m, to, m)
}

/// `y += c x`, `n` long, as the gemm `c x · 1 + y` over `one`, which holds
/// 1.
#[track_caller]
pub(in crate::nevpt2) fn add(
    gpu: &GpuResources,
    (c, x, n): (f64, &impl DeviceSlice<f64>, i32),
    one: &impl DeviceSlice<f64>,
    y: &mut impl DeviceSliceMut<f64>,
) -> Status {
    // Not fb_recipes::axpy: the BLAS's epilogue need not round c x + y as one fma.
    gpu.gemm(OP_N, OP_N, n, 1, 1, c, x, n, one, 1, 1.0, y, n)
}

/// `from` up into the head of `dst` through the host end, its length at a
/// time.
#[track_caller]
pub(in crate::nevpt2) fn put<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    host: &mut Option<H>,
    dst: &mut impl DeviceSliceMut<f64>,
    from: &[f64],
) -> Status {
    // Not Ring::upload_chunked: that copies on a fork stream, this on the GPU's own.
    let mut at = 0;
    while at < from.len() {
        let mut end = fb_mcscf::home(host, "nevpt2 PC Hessian-vector product's");
        let len = end.len().min(from.len() - at);
        end[..len].copy_from_slice(&from[at..at + len]);
        let mut to = part_mut(dst, at, len);
        *host = Some(turn_read!(gpu.stream().upload(&mut to, end)?)?);
        at += len;
    }
    Ok(())
}

/// `dst` filled on the host end by `fill`, then up.
#[track_caller]
pub(in crate::nevpt2) fn put_with<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    host: &mut Option<H>,
    dst: &mut impl DeviceSliceMut<f64>,
    fill: impl FnOnce(&mut [f64]),
) -> Status {
    let mut end = fb_mcscf::home(host, "nevpt2 PC Hessian-vector product's");
    fill(&mut end[..dst.len()]);
    *host = Some(turn_read!(gpu.stream().upload(dst, end)?)?);
    Ok(())
}

/// `f` of `src` read back through the host end.
#[track_caller]
pub(in crate::nevpt2) fn with_read<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, R>(
    gpu: &GpuResources,
    host: &mut Option<H>,
    src: &impl DeviceSlice<f64>,
    f: impl FnOnce(&[f64]) -> R,
) -> Result<R> {
    let end = fb_mcscf::home(host, "nevpt2 PC Hessian-vector product's");
    let end = turn_read!(gpu.stream().download(end, src)?)?;
    let out = f(&end[..src.len()]);
    *host = Some(end);
    Ok(out)
}

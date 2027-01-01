//! Carries a functional's symmetric adjoints h̄ and Λ onto the orbitals:
//! the orbital source term X and its antisymmetric part A, and the
//! symmetrization each adjoint takes first.
//!
//! # The orbital source term
//!
//! Along C → C (1 + θ), h = Cᵀ h_AO C and B^L = Cᵀ B^L_AO C moving with C
//! and c held, a functional of (h, B) with symmetric adjoints moves by
//! Σ θ_xy X_xy (`docs/nevpt2_gradient.md`, "The reverse pass and the
//! orbital source term"; `nevpt2.tex` eqs. `X`, `Xao`):
//!
//! ```text
//! X = 2 h h̄ + 2 Σ_L B^L Λ_L = 2 Cᵀ D + 2 h h̄,   D_μy = Σ_L Σ_ν B^L_AO,μν (C Λ_L)_νy
//! A = X − Xᵀ
//! ```
//!
//! [`orbital_source`] forms D by the AO half-transform, which never forms
//! B over every orbital pair: `EriManager::lambda` with Λ, brought to the
//! host, as its slab over every orbital twice and C as its factor, gives D
//! (`n_ao × n_mo`, Λ̃_L = C Λ_L inside the manager's pass); D goes up and
//! two gemms finish X, and a copy and a transposed permute A. Λ is the
//! whole frame's with a frozen core, so X and A are over every orbital, the
//! frozen ones' rows and columns included.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::eq;
use fb_core::error_handling::{Error, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T, Part, part,
    part_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_recipes::einsum::{Block, permute};

use super::{Functional, LambdaRead};
use crate::integrals::{BMo, rows};

/// Builds the orbital source term of a functional of (h, B) whose adjoints
/// h̄ and Λ are symmetric (the module's "The orbital source term").
///
/// It writes `x` = X = 2 Cᵀ D + 2 h h̄ and `a` = A = X − Xᵀ, each `n_mo²`
/// column-major on gpu0, X_xy at `x + n_mo y`, so the functional moves by
/// Σ θ_xy X_xy along C → C (1 + θ), as `fb_mcscf::gradient::MoAdjoint`
/// takes it. `c` is the orbitals, `n_ao × n_mo` column-major on gpu0,
/// every orbital the functional reads, a frozen core's included; `h_mo` is
/// `Cᵀ h_AO C`, `h_bar` h̄ (`n_mo²`), on gpu0, and `lambda` Λ (`n_aux
/// n_mo²` in B_MO's layout, a [`LambdaRead`]), as [`sc_adjoint`] leaves
/// them. D is `EriManager::lambda`'s over Λ a batch of its orbital columns
/// at a time (Λ_L's second index, the slowest of B_MO's layout, Λ_L
/// symmetric, so a batch is one run of Λ's rows), each batch the slab over
/// every orbital and the batch's, against C, into the batch's columns of
/// D: Λ whole on gpu0 brought down through the host end a batch at a time;
/// Λ by its rows cut at its pieces' ends, each device piece's batches
/// handed to the manager as the slab's device part and the host rows' read
/// where they lie; `scratch` and the host end hold
/// [`Functional::source_scratch`]'s doubles, the batch the widest they and
/// the tile's cap hold. The manager is the one B_MO was transformed from,
/// made at a least holding `EriManager::lambda_least(dims, (n_mo, n_mo))`;
/// it takes no lock: the manager's and the GPUs' come in `held`, as for
/// `EriManager::lambda`.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a `scratch` under
/// D's, a host end under one column's beside D, or an extent past the
/// BLAS's 32-bit dispatch; `EriManager::lambda`'s; a copy's, a gemm's or a
/// permute's failure.
///
/// # Panics
/// `EriManager::lambda`'s: the manager's state held elsewhere. If the host
/// end is not home: an earlier read failed and took it.
///
/// [`sc_adjoint`]: crate::nevpt2::adjoint::sc_adjoint
#[debug_requires(eq!(f.counts.aux, dims.n_aux), "the counts are the manager's")]
#[debug_requires(eq!(c.len(), dims.n_ao * f.n_mo()), "C is n_ao × n_mo")]
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(h_bar.len(), f.n_mo() * f.n_mo()),
    "h and h̄ are n_mo²"
)]
#[debug_requires(
    eq!(Into::<LambdaRead<'_>>::into(lambda).len(), f.n_mo() * f.n_mo() * f.counts.aux),
    "Λ is n_aux n_mo²"
)]
#[debug_requires(
    eq!(x.len(), f.n_mo() * f.n_mo()) && eq!(a.len(), f.n_mo() * f.n_mo()),
    "X and A are n_mo²"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the manager's call, the functional, its adjoints and the two outputs"
)]
#[track_caller]
pub fn orbital_source<'l, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    manager: &EriManager,
    (dims, basis): (&EriDims, &BasisSet),
    held: &mut Held<'_>,
    f: &Functional,
    c: Part<'_, f64>,
    (h_mo, h_bar, lambda): (
        Part<'_, f64>,
        Part<'_, f64>,
        impl Into<LambdaRead<'l>> + Copy,
    ),
    (x, a): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (n, m, q) = (dims.n_ao, f.n_mo(), f.counts.aux);
    let (need, pinned) = (n * m, q * m + n * m);
    let room = host.as_ref().map_or(0, HostSlice::len);
    if scratch.len() < need || room < pinned {
        return Err(Error::config(format!(
            "nevpt2 orbital source: the scratch is {} doubles and the host end {room}, under the \
             {need} and {pinned} it takes",
            scratch.len()
        )));
    }
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let blas = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "nevpt2 orbital source: {what} of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let (ni, mi) = (blas("n_ao", n)?, blas("n_mo", m)?);
    let (column, nm) = (q * m, n * m);
    let lambda: LambdaRead<'l> = lambda.into();

    // Λ a batch of columns at a time, down from gpu0 where it is whole
    // there, else on a device piece or read where it lies on the host:
    // each is the manager's slab as it lies, (Q, r, l) at
    // Q + n_aux (r + n_mo l), every orbital r back-transformed and the
    // batch's l free, into D's columns l, then at the end's head.
    let mut end = fb_mcscf::home(host, "nevpt2 orbital source's");
    let mut at = 0;
    let by_rows = match lambda {
        LambdaRead::Whole(BMo::Device(lambda)) => {
            let width = rows(f.tile_bytes, column, m).min((room - nm) / column);
            while at < m {
                let w = width.min(m - at);
                let len = column * w;
                let batch = part(&lambda, column * at, len);
                let down = scope!(trace, "Λ's columns down");
                end = turn_read!(held.gpu(0).stream().download(end, &batch)?)?;
                drop(down);
                let (slab, d) = end.split_at_mut(width * column);
                let into = &mut d[n * at..n * (at + w)];
                let _back = scope!(trace, "D, Λ back-transformed against B");
                manager.lambda(dims, basis, held, ((None, &slab[..len]), w), (c, m), into)?;
                at += w;
            }
            end.copy_within(width * column..width * column + nm, 0);
            None
        }
        LambdaRead::Whole(BMo::Host(lambda)) => Some(([None, None], lambda)),
        LambdaRead::Rows(device, lambda) => Some((device, lambda)),
    };
    if let Some((device, lambda)) = by_rows {
        let width = rows(f.tile_bytes, column, m);
        // Cut at the pieces' ends: a device piece's batches are the slab's
        // device part, the manager's two-part slab with no host part.
        for piece in device.iter().flatten() {
            let (first, last) = (at, at + piece.len() / column);
            while at < last {
                let w = width.min(last - at);
                let slab = part(piece, column * (at - first), column * w);
                let into = &mut end[n * at..n * (at + w)];
                let _back = scope!(trace, "D, Λ's device rows back-transformed against B");
                manager.lambda(dims, basis, held, ((Some(slab), &[]), w), (c, m), into)?;
                at += w;
            }
        }
        while at < m {
            let w = width.min(m - at);
            let slab = &lambda[column * at..column * (at + w)];
            let into = &mut end[n * at..n * (at + w)];
            let _back = scope!(trace, "D, Λ back-transformed against B");
            manager.lambda(dims, basis, held, ((None, slab), w), (c, m), into)?;
            at += w;
        }
    }
    // D up.
    let _x = scope!(trace, "D up, X and A");
    let gpu = held.gpu(0);
    let mut d = part_mut(scratch, 0, nm);
    *host = Some(turn_read!(gpu.stream().upload(&mut d, end)?)?);

    // X = 2 Cᵀ D + 2 h h̄, h and h̄ symmetric, so either major.
    gpu.gemm(OP_T, OP_N, mi, mi, ni, 2.0, &c, ni, &d, ni, 0.0, x, mi)?;
    gpu.gemm(
        OP_N, OP_N, mi, mi, mi, 2.0, &h_mo, mi, &h_bar, mi, 1.0, x, mi,
    )?;
    // A = X − Xᵀ.
    gpu.stream().copy_device(a, &part(x, 0, m * m))?;
    let transposed = Block::whole(&[m, m]).permuted(&[1, 0]);
    permute(
        gpu,
        -1.0,
        (&part(x, 0, m * m), &transposed),
        1.0,
        (a, &Block::whole(&[m, m])),
    )
}

/// `x = (x + xᵀ) / 2` over its first two axes, `x` `[n][n][rest]`, through
/// `copy`'s head, a batch of the last axis at a time, as many as `copy`
/// holds and [`rows`] admits under `cap` bytes: exactly symmetric, each
/// pair the same two products summed, so the batches change no element.
pub(crate) fn symmetrize(
    gpu: &GpuResources,
    x: &mut impl DeviceSliceMut<f64>,
    (n, rest): (usize, usize),
    copy: &mut impl DeviceSliceMut<f64>,
    cap: usize,
) -> Status {
    let nn = n * n;
    let width = rows(cap, nn, rest).min(copy.len() / nn.max(1)).max(1);
    let whole = [n, n, rest];
    let mut at = 0;
    while at < rest {
        let w = width.min(rest - at);
        let (block, packed) = (
            Block::of(&whole, &[0, 0, at], &[n, n, w]),
            Block::whole(&[n, n, w]),
        );
        let mut tmp = part_mut(copy, 0, nn * w);
        permute(
            gpu,
            1.0,
            (&part(&*x, 0, x.len()), &block),
            0.0,
            (&mut tmp, &packed),
        )?;
        let from = packed.permuted(&[1, 0, 2]);
        permute(gpu, 0.5, (&tmp, &from), 0.5, (&mut *x, &block))?;
        at += w;
    }
    Ok(())
}

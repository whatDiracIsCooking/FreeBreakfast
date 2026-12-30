//! Shifts the class walk's inputs along a line and picks the line's step.
//!
//! The sections its items cite are [`super`]'s header's.

use std::ops::DerefMut;

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, HostSliceMut, OP_N, Part, PartMut, part, part_mut, split_at_mut,
};
use fb_core_gpu::turn_read;
use fb_recipes::einsum::{Block, permute};

use super::STEP_DIVISOR;
use crate::integrals::MoBlocks;
use crate::nevpt2::sc::EnergyInputs;

/// B_aa, B_ca, B_va and B_cv whole (B_vc is B_cv's swap).
fn whole_blocks(b: &MoBlocks<impl DeviceSlice<f64>>) -> [Part<'_, f64>; 4] {
    [&b.aa, &b.ca, &b.va, &b.cv].map(|x| part(x, 0, x.len()))
}

/// `x + Σ_i t c_i ẋ_i` on the host, `ẋ_i` each of `along`'s directions'
/// field `of`, in `along`'s order.
pub(in crate::nevpt2) fn moved<D: DeviceSlice<f64>>(
    x: &[f64],
    along: &[((&MoBlocks<D>, &EnergyInputs<'_>), f64)],
    t: f64,
    of: impl for<'a> Fn(&'a EnergyInputs<'_>) -> &'a [f64],
) -> Vec<f64> {
    let mut out = x.to_vec();
    for &((_, d), c) in along {
        for (a, b) in out.iter_mut().zip(of(d)) {
            *a += c * t * b;
        }
    }
    out
}

/// The fields [`shift`] moves, in its order: [`EnergyInputs`]' on the
/// device but δ, then the five B blocks whole.
fn fields<'a>(b: &'a MoBlocks<impl DeviceSlice<f64>>, i: &EnergyInputs<'a>) -> [Part<'a, f64>; 15] {
    [
        i.h1e,
        i.h2e,
        i.h1e_v_sr,
        i.h1e_v_si,
        i.h1e_v_sir,
        i.dm1,
        i.dm2,
        i.dm3,
        i.f3ca,
        i.f3ac,
        part(&b.aa, 0, b.aa.len()),
        part(&b.ca, 0, b.ca.len()),
        part(&b.va, 0, b.va.len()),
        part(&b.cv, 0, b.cv.len()),
        part(&b.vc, 0, b.vc.len()),
    ]
}

/// The inputs and blocks moved by `t` along the line Σ_i c_i ẋ_i of
/// `along`'s directions and coefficients, into `held` (laid as `lens`,
/// each field at its whole length, the input's own length used), with the
/// moved orbital energies `e`; δ is the inputs'.
#[track_caller]
pub(in crate::nevpt2) fn shift<'h, 'i, D: DeviceSlice<f64>>(
    gpu: &GpuResources,
    lens: &[usize; 15],
    (blocks, inputs): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'i>),
    along: &[((&MoBlocks<D>, &EnergyInputs<'_>), f64)],
    t: f64,
    held: &'h mut PartMut<'_, f64>,
    (e_core, e_virt): (&'h [f64], &'h [f64]),
) -> Result<(EnergyInputs<'h>, MoBlocks<Part<'h, f64>>)>
where
    'i: 'h,
{
    let from = fields(blocks, inputs);
    let dots: Vec<([Part<'_, f64>; 15], f64)> =
        along.iter().map(|&((b, i), c)| (fields(b, i), c)).collect();
    let mut at = 0;
    let mut runs = [(0, 0); 15];
    for (k, x) in from.iter().enumerate() {
        let len = x.len().min(lens[k]);
        runs[k] = (at, len);
        if len > 0 {
            let mut to = part_mut(held, at, len);
            let whole = Block::whole(&[len]);
            permute(gpu, 1.0, (x, &whole), 0.0, (&mut to, &whole))?;
            for (d, c) in &dots {
                permute(gpu, c * t, (&d[k], &whole), 1.0, (&mut to, &whole))?;
            }
        }
        at += lens[k];
    }
    let held: &'h PartMut<'_, f64> = held;
    let get = |k: usize| part(held, runs[k].0, runs[k].1);
    Ok((
        EnergyInputs {
            h1e: get(0),
            h2e: get(1),
            h1e_v_sr: get(2),
            h1e_v_si: get(3),
            h1e_v_sir: get(4),
            dm1: get(5),
            dm2: get(6),
            dm3: get(7),
            f3ca: get(8),
            f3ac: get(9),
            delta: inputs.delta,
            e_core,
            e_virt,
        },
        MoBlocks {
            aa: get(10),
            ca: get(11),
            va: get(12),
            cv: get(13),
            vc: get(14),
        },
    ))
}

/// The step the line is taken at (the module's "Exact by degree"): the
/// power of two nearest a [`STEP_DIVISOR`]-th of the smallest ‖x‖ / ‖ẋ‖ over the groups
/// the direction moves, B's alone when `b_only`, or none when it moves
/// none of them. Its squares are summed on the device into `work`'s head
/// and read through the host end.
#[track_caller]
pub(in crate::nevpt2) fn line_step<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    point: (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    along: (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    b_only: bool,
    host: &mut Option<H>,
    work: &mut PartMut<'_, f64>,
) -> Result<Option<f64>> {
    let pairs = group_squares(gpu, point, along, host, work)?;
    Ok(nearest(
        &pairs[..if b_only { 1 } else { pairs.len() }],
        STEP_DIVISOR,
    ))
}

/// The step PC's class metrics S and K are differenced at, by their central
/// polarization (`pc_hvp`'s "Exact by degree"): the power of two nearest
/// the smallest ‖x‖ / ‖ẋ‖ over the integrals and the RDMs the direction
/// moves, which they read, or none when it moves neither.
#[track_caller]
pub(in crate::nevpt2) fn metric_step<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    point: (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    along: (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    host: &mut Option<H>,
    work: &mut PartMut<'_, f64>,
) -> Result<Option<f64>> {
    let pairs = group_squares(gpu, point, along, host, work)?;
    Ok(nearest(&pairs[1..3], 1.0))
}

/// The power of two nearest a `divisor`-th of the smallest ‖x‖ / ‖ẋ‖ over
/// `pairs`' (Σ x², Σ ẋ²), those ẋ moves; none when it moves none.
fn nearest(pairs: &[(f64, f64)], divisor: f64) -> Option<f64> {
    let ratio = pairs
        .iter()
        .filter(|(_, d)| *d > 0.0)
        .map(|&(x, d)| {
            let x = if x > 0.0 { x } else { 1.0 };
            (x / d).sqrt()
        })
        .fold(f64::INFINITY, f64::min);
    ratio
        .is_finite()
        .then(|| (ratio / divisor).log2().round().exp2())
}

/// Per group (B, the integrals, the RDMs, the orbital energies), the point's
/// Σ x² and the direction's Σ ẋ², summed on the device into `work`'s head
/// and read through the host end.
#[track_caller]
fn group_squares<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    (blocks, inputs): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    (dot_blocks, dot_inputs): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    host: &mut Option<H>,
    work: &mut PartMut<'_, f64>,
) -> Result<[(f64, f64); 4]> {
    let (mut acc, _) = split_at_mut(work, 6);
    gpu.stream().zero(&mut acc)?;
    // [v][g]: v = 0 the point, 1 the direction; g = 0 B, 1 the integrals,
    // 2 the RDMs.
    let (bx, bd) = (whole_blocks(blocks), whole_blocks(dot_blocks));
    let (i, d) = (inputs, dot_inputs);
    let groups: [[&[Part<'_, f64>]; 3]; 2] = [
        [
            &bx,
            &[i.h1e, i.h2e, i.h1e_v_sr, i.h1e_v_si, i.h1e_v_sir],
            &[i.dm1, i.dm2, i.dm3, i.f3ca, i.f3ac],
        ],
        [
            &bd,
            &[d.h1e, d.h2e, d.h1e_v_sr, d.h1e_v_si, d.h1e_v_sir],
            &[d.dm1, d.dm2, d.dm3, d.f3ca, d.f3ac],
        ],
    ];
    for (v, gs) in groups.iter().enumerate() {
        for (g, xs) in gs.iter().enumerate() {
            for x in xs.iter().filter(|x| x.len() > 0) {
                // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
                let k = i32::try_from(x.len()).map_err(|_| {
                    Error::config(format!(
                        "nevpt2 SC Hessian-vector product: an input of {} is past the BLAS's \
                         32-bit dispatch",
                        x.len()
                    ))
                })?;
                let mut to = part_mut(&mut acc, 3 * v + g, 1);
                // Not fb_recipes::dot: the gemm adds onto `to` and sums in the BLAS's order.
                gpu.gemm(OP_N, OP_N, 1, 1, k, 1.0, x, 1, x, k, 1.0, &mut to, 1)?;
            }
        }
    }
    let end = fb_mcscf::home(host, "nevpt2 SC Hessian-vector product's");
    let end = turn_read!(gpu.stream().download(end, &part(&acc, 0, 6))?)?;
    let mut sq = [0.0; 8];
    sq[..6].copy_from_slice(&end[..6]);
    *host = Some(end);
    let host_sq = |x: &[f64]| x.iter().map(|v| v * v).sum::<f64>();
    sq[6] = host_sq(inputs.e_core) + host_sq(inputs.e_virt);
    sq[7] = host_sq(dot_inputs.e_core) + host_sq(dot_inputs.e_virt);
    Ok([
        (sq[0], sq[3]),
        (sq[1], sq[4]),
        (sq[2], sq[5]),
        (sq[6], sq[7]),
    ])
}

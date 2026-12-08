//! The `df_cubic` step's helpers over a run of coordinates on gpu0 and
//! the host: its `C^z`, its fits transposed and `M¹_k d^z`, apart from
//! the step's work so `df_cubic.rs` stays within its length's ceiling.

use std::ops::Range;

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut};
use fb_core_gpu::turn_read;

use crate::steps::cubes::first_order_orbitals;
use crate::steps::{OP_N, OP_T};

/// A run's `C^z = C U^z_o` into `into` on gpu0, `U^z_o` up through `uo`
/// by the staging, which it hands back.
pub(super) fn first_orders<'s>(
    gpu: &GpuResources,
    (zs, (n, o)): (Range<usize>, (usize, usize)),
    orders: (&[f64], &[f64]),
    c_all: &impl DeviceSlice<f64>,
    mut h: PinnedScratch<'s, f64>,
    (uo, into): (&mut DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
) -> Result<PinnedScratch<'s, f64>> {
    let (no, k) = (n * o, zs.len());
    for (zl, z) in zs.enumerate() {
        first_order_orbitals(z, (n, o), orders, &mut h[no * zl..no * (zl + 1)]);
    }
    let h = turn_read!(gpu.stream().upload(&mut part_mut(uo, 0, no * k), h)?)?;
    // In range: `mem_budget` held `n_ao n_occ w` to an i32.
    let ni = n as i32;
    gpu.gemm(
        OP_N,
        OP_N,
        ni,
        (o * k) as i32,
        ni,
        1.0,
        &part(c_all, 0, n * n),
        ni,
        &*uo,
        ni,
        0.0,
        &mut part_mut(into, 0, no * k),
        ni,
    )?;
    Ok(h)
}

/// A run's `k` fits `c^z` up from the host into `zt`, `n_aux × n_occ²`
/// a coordinate, and each transposed into `yt`, `n_occ² × n_aux`, a pair
/// of occupied orbitals fastest; the host end handed back.
pub(super) fn transposed<'s>(
    gpu: &GpuResources,
    (h, k): (PinnedScratch<'s, f64>, usize),
    (q, oo): (usize, usize),
    zt: &mut DeviceScratch<'_, f64>,
    yt: &mut DeviceScratch<'_, f64>,
) -> Result<PinnedScratch<'s, f64>> {
    let blk = q * oo;
    let h = turn_read!(gpu.stream().upload(&mut part_mut(zt, 0, blk * k), h)?)?;
    // In range: `mem_budget` held `n_aux n_occ²` to an i32.
    let (qi, ooi) = (q as i32, oo as i32);
    for zl in 0..k {
        let from = part(&*zt, blk * zl, blk);
        gpu.geam(
            OP_T,
            OP_N,
            ooi,
            qi,
            1.0,
            &from,
            qi,
            0.0,
            &from,
            ooi,
            &mut part_mut(yt, blk * zl, blk),
            ooi,
        )?;
    }
    Ok(h)
}

/// `M¹_k d^z` for the run's coordinates z, `n_aux` at `(k 3 n_atom + z)
/// n_aux` of `into`, on the host: Coulomb's metric row-dots read it.
pub(super) fn metric_first(
    m1: &[f64],
    dz: &[f64],
    into: &mut [f64],
    (zs, q, x): (Range<usize>, usize, usize),
) {
    for axis in 0..3 {
        for z in zs.clone() {
            let d = &dz[q * z..q * (z + 1)];
            for p in 0..q {
                into[q * (axis * x + z) + p] =
                    (0..q).map(|r| m1[axis * q * q + p + q * r] * d[r]).sum();
            }
        }
    }
}

//! Sums Sijrs's energy, the same in every theory, and sizes its scratch.
//!
//! Sijrs has no active label, so it has no metric and no solve: its norm
//! and its energy are `Σ g θ` and `Σ g θ / D` over the canonical orbital
//! energies, `θ = 2 g_iajb − g_ibja` and `D = ε_i + ε_j − ε_a − ε_b`. It
//! is the fold of the C++'s `sijrs_kernel`: each slab `[i, a, j, b]`
//! permuted to `[j, i, a, b]`, θ by two permutes, its norm a dot, θ
//! divided by `fb_recipes::divide_t1` over the occupied `ε_j` and the
//! "virtual" `ε_a + ε_b − ε_i` of each `(i, a, b)` (the denominator is
//! `ε_j − (ε_a + ε_b − ε_i)`), and its energy a second dot; PySCF applies
//! no guard to it.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::widest_in;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, part, part_mut,
    split_at_mut,
};
use fb_core_gpu::turn_read;
use fb_recipes::divide_t1;
use fb_recipes::einsum::{Block, permute};

use crate::class::{Batch, slab_dims};
use crate::inputs::EnergyInputs;
use crate::integrals::{BlockSource, Counts, ExtBlock, slab};

/// Sijrs's walk over `counts` at a batch of `width`, 0 the whole extent:
/// its step, at most the extent, and its `(device, pinned)` doubles, none
/// with no perturber.
fn plan(counts: &Counts, width: usize) -> (usize, (usize, usize)) {
    let (nc, nv) = (counts.core, counts.virt);
    let step = if width == 0 { nc } else { width.min(nc) }.max(1);
    if nc == 0 || nv == 0 {
        return (step, (0, 0));
    }
    let len: usize = slab_dims(ExtBlock::Sijrs, counts, step).iter().product();
    let device = 2 * len + nc * nv * nv + nc + 2;
    (step, (device, (nc * nv * nv).max(2)))
}

/// The `(device, pinned)` doubles of scratch [`sijrs`] takes over `counts`
/// at `batch`, [`Batch::Budget`]'s least a batch of one.
pub(crate) fn sijrs_scratch(counts: &Counts, batch: Batch) -> (usize, usize) {
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => 1,
    };
    plan(counts, width).1
}

/// Sijrs's norm and energy, `(Σ g θ, Σ g θ / D)`, over the MO blocks
/// `blocks` and `inputs`' orbital energies, all it reads of the state.
///
/// Its slabs are walked `batch` core orbitals at a time, both sums kept on
/// gpu0 and read back once through `host`. `scratch` and `host` hold
/// [`sijrs_scratch`]'s doubles. Both are 0 with no perturber.
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under [`sijrs_scratch`]'s,
/// before anything is enqueued, or a slab past the BLAS's 32-bit dispatch;
/// a slab's, a permute's, a gemm's, a copy's or the divide's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(eq!(inputs.e_core.len(), counts.core), "e_core is n_core long")]
#[debug_requires(eq!(inputs.e_virt.len(), counts.virt), "e_virt is n_virt long")]
#[track_caller]
pub(crate) fn sijrs<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(f64, f64)> {
    let (e_core, e_virt) = (inputs.e_core, inputs.e_virt);
    if counts.core == 0 || counts.virt == 0 {
        return Ok((0.0, 0.0));
    }
    let (device_len, host_len) = (scratch.len(), host.as_ref().map_or(0, HostSlice::len));
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => fit(counts, device_len, host_len)?,
    };
    let (step, (device, pinned)) = plan(counts, width);
    if device_len < device || host_len < pinned {
        return Err(Error::config(format!(
            "nevpt2 Sijrs: its scratch is {device_len} doubles and its host end {host_len}, under \
             the {device} and {pinned} it takes"
        )));
    }
    let (nc, nv) = (counts.core, counts.virt);
    let len = step * nv * nc * nv;
    let (mut slab_buf, mut rest) = split_at_mut(scratch, len);
    let (mut gp, mut rest) = split_at_mut(&mut rest, len);
    let (mut w, mut rest) = split_at_mut(&mut rest, nc * nv * nv);
    let (mut eps, mut acc) = split_at_mut(&mut rest, nc);
    // The "virtual" energy of each (i, a, b): ε_a + ε_b − ε_i.
    let values = e_core.iter().flat_map(|&ei| {
        e_virt
            .iter()
            .flat_map(move |&ea| e_virt.iter().map(move |&eb| ea + eb - ei))
    });
    let mut end = fb_mcscf::home(host, "nevpt2 SC's");
    for (to, v) in end[..w.len()].iter_mut().zip(values) {
        *to = v;
    }
    *host = Some(turn_read!(gpu.stream().upload(&mut w, end)?)?);
    let mut end = fb_mcscf::home(host, "nevpt2 SC's");
    for (to, &v) in end[..eps.len()].iter_mut().zip(e_core) {
        *to = v;
    }
    *host = Some(turn_read!(gpu.stream().upload(&mut eps, end)?)?);
    gpu.stream().zero(&mut part_mut(&mut acc, 0, 2))?;
    let mut b0 = 0;
    while b0 < nc {
        let b1 = (b0 + step).min(nc);
        let nb = b1 - b0;
        let len = nb * nv * nc * nv;
        // Not `blas_extent`, whose refusal is `Unsupported`.
        let k = i32::try_from(len).map_err(|_| {
            Error::config(format!(
                "nevpt2 Sijrs: a slab of {len} is past the BLAS's 32-bit dispatch"
            ))
        })?;
        let mut g = part_mut(&mut slab_buf, 0, len);
        slab(
            gpu,
            counts,
            blocks,
            ExtBlock::Sijrs,
            b0..b1,
            &mut g,
            &mut part_mut(&mut gp, 0, 0),
        )?;
        // gp[j, i, a, b] = g[i, a, j, b]; θ = 2 gp − gp[j, i, b, a],
        // into the slab's buffer.
        let laid = Block::whole(&[nc, nb, nv, nv]);
        let from = Block::whole(&[nb, nv, nc, nv]).permuted(&[2, 0, 1, 3]);
        let mut gpl = part_mut(&mut gp, 0, len);
        permute(gpu, 1.0, (&g, &from), 0.0, (&mut gpl, &laid))?;
        let gpr = part(&gpl, 0, len);
        permute(gpu, 2.0, (&gpr, &laid), 0.0, (&mut g, &laid))?;
        let swapped = laid.permuted(&[0, 1, 3, 2]);
        permute(gpu, -1.0, (&gpr, &swapped), 1.0, (&mut g, &laid))?;
        // Σ g θ, then θ / D, then Σ g θ / D, each a 1 × 1 gemm, not
        // `fb_recipes::dot`: it sums onto the slabs before, in its order.
        let mut norm = part_mut(&mut acc, 0, 1);
        gpu.gemm(OP_N, OP_N, 1, 1, k, 1.0, &gpr, 1, &g, k, 1.0, &mut norm, 1)?;
        let eps_vir = part(&w, b0 * nv * nv, nb * nv * nv);
        divide_t1(gpu, &part(&eps, 0, nc), &eps_vir, &mut g)?;
        let mut energy = part_mut(&mut acc, 1, 1);
        gpu.gemm(
            OP_N,
            OP_N,
            1,
            1,
            k,
            1.0,
            &gpr,
            1,
            &g,
            k,
            1.0,
            &mut energy,
            1,
        )?;
        b0 = b1;
    }
    let end = fb_mcscf::home(host, "nevpt2 SC's");
    let end = turn_read!(gpu.stream().download(end, &part(&acc, 0, 2))?)?;
    let sums = (end[0], end[1]);
    *host = Some(end);
    Ok(sums)
}

/// The widest batch whose [`plan`] fits `device_len` and `host_len`
/// doubles.
fn fit(counts: &Counts, device_len: usize, host_len: usize) -> Result<usize> {
    let fits = widest_in(1, counts.core, |w| {
        let (_, (device, pinned)) = plan(counts, w);
        device <= device_len && pinned <= host_len
    });
    fits.ok_or_else(|| {
        let (_, least) = plan(counts, 1);
        Error::config(format!(
            "nevpt2 Sijrs: a batch of one row takes {} doubles of scratch and {} of its host end, \
             and the budget holds {device_len} and {host_len}",
            least.0, least.1
        ))
    })
}

/// Sijrs's smallest denominator, `min |ε_a + ε_b − ε_i − ε_j|` over every
/// `(i, j)` of the core energies `e_core` and `(a, b)` of the virtual
/// `e_virt` (PySCF guards none of them): for each hole pair and each `a`,
/// the `b` nearest `ε_i + ε_j − ε_a` by a search of the sorted virtual
/// energies, `n_virt` doubles held. Infinite with either empty, NaN with a
/// NaN energy.
pub(crate) fn sijrs_nearest(e_core: &[f64], e_virt: &[f64]) -> f64 {
    if e_core.iter().chain(e_virt).any(|e| e.is_nan()) {
        return f64::NAN;
    }
    let mut sorted = e_virt.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mut nearest = f64::INFINITY;
    for (i, &e_i) in e_core.iter().enumerate() {
        for &e_j in &e_core[i..] {
            let hole = e_i + e_j;
            for &e_a in &sorted {
                let at = sorted.partition_point(|&e_b| e_b < hole - e_a);
                for &e_b in &sorted[at.saturating_sub(1)..(at + 1).min(sorted.len())] {
                    nearest = nearest.min((e_a + e_b - hole).abs());
                }
            }
        }
    }
    nearest
}

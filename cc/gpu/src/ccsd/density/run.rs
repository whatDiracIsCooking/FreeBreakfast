//! The densities' body (`docs/ccsd_gradient.md`, "The dressed
//! densities", "The generalized Fock matrix and the invariance", "The
//! Z-vector"): h in the orbitals on gpu0, the dress phase, the density
//! phase's three families on every GPU ([`densities`]), and on the host
//! the right-hand side's three-index part, x and the asymmetries
//! ([`finish`]).

use std::sync::Mutex;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_core_gpu::device::{DeviceSlice, ForkStream, GpuResources, part, part_mut};
use fb_core_gpu::flow::fan_out;
use fb_core_gpu::turn_read;

use super::cut::{Gpu0, OnGpu, Phases, Work};
use crate::ccsd::dress::Dressed;
use crate::ccsd::iteration::{Cut, h_mo, home};

/// gpu0, where D lands.
const GPU0: usize = 0;

/// Forms the unrelaxed densities at the converged amplitudes and multipliers
/// over every GPU, and returns their electronic energy.
///
/// The densities are at the converged amplitudes `t1`, `t2` and multipliers
/// `l1`, `l2` over the MO store's blocks `store`: h in the orbitals on gpu0
/// from the core Hamiltonian `core_h` and the orbitals `c_mo`, each `n_mo ×
/// n_mo` column-major there, into `work.h`; on every GPU the amplitudes and
/// the multipliers up and the dress phase's batches, `B̃_vv` gathered on the
/// host; the ladder's part of Γ̃3 by virtual row block; the densities by aux
/// batch, D from gpu0 into `d` and Γ3 into `g3`; `F^g` into `fg` and the
/// energy by aux batch, their shares added on the host in batch order. Each
/// family's tasks are dealt `p mod n`, each slice of a result one task's, so
/// the result is the same on any GPU count. `gpus` and `rings` are every
/// GPU's guard and ring stream, gpu0 first, `on` their tenants
/// ([`OnGpu::carve`]) and `zero` gpu0's ([`Gpu0::carve`]), of one
/// [`layout_of`](super::layout_of) layout at `cut` and `p`. The electronic
/// energy of the densities, `Σ h D + ½ Σ Γ3 · B`.
///
/// **The host waits** are the phases' own, each on one ring buffer's
/// copy, and the uploads' and h's, each one read of joined copies after
/// the GPU's last enqueue (`fb_core_gpu::turn_read!`).
///
/// # Errors
/// A phase's, a copy's or a product's failure.
#[debug_requires(!gpus.is_empty(), "the densities run on a device")]
#[debug_requires(eq!(rings.len(), gpus.len()), "a ring stream a GPU")]
#[debug_requires(eq!(on.len(), gpus.len()), "a GPU's tenants a GPU")]
#[expect(
    clippy::too_many_arguments,
    reason = "the densities' GPUs, buffers, store, h's operands, amplitudes, multipliers and results"
)]
#[expect(
    clippy::too_many_lines,
    reason = "four passes over the same buffers, each reading what the pass before left on the devices"
)]
pub fn densities(
    (cut, p): (&Cut, &Phases),
    (gpus, rings): (&mut [&mut GpuResources], &[&ForkStream]),
    (on, zero): (&mut [OnGpu<'_>], &mut Gpu0<'_>),
    work: &mut Work,
    store: [&[f64]; 3],
    (core_h, c_mo): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    (t1, t2): (&[f64], &[f64]),
    (l1, l2): (&[f64], &[f64]),
    (d, g3, fg): (&mut [f64], &mut [f64], &mut [f64]),
) -> Result<f64> {
    let n = gpus.len();
    let (len2, ov) = (cut.l2(), cut.o * cut.v);
    let Work {
        oo,
        vo,
        ov: b_ov,
        vv,
        shares,
        lad,
        fock,
        h,
    } = work;
    let staging = home(&mut zero.h_h)?;
    let back = h_mo(
        &*gpus[GPU0],
        (core_h, c_mo),
        (&mut zero.hc, &mut zero.h),
        staging,
        (cut.f + cut.o + cut.v, h),
    )?;
    zero.h_h = Some(back);
    // The amplitudes and the multipliers up, and the dress phase.
    let dressed = Mutex::new(Dressed {
        oo,
        vo,
        ov: b_ov,
        vv,
        shares,
    });
    let items: Vec<_> = (gpus.iter_mut().map(|g| &mut **g))
        .zip(rings)
        .zip(on.iter_mut())
        .collect();
    fan_out(items, |((gpu, ring), on)| {
        let mut h = home(&mut on.h_amps)?;
        h[..len2].copy_from_slice(t2);
        h[len2..].copy_from_slice(t1);
        let amps = gpu.stream().upload(&mut on.amps, h)?;
        let mut h = home(&mut on.h_lam)?;
        h[..len2].copy_from_slice(l2);
        h[len2..].copy_from_slice(l1);
        let lam = gpu.stream().upload(&mut on.lam, h)?;
        let mut s = part_mut(&mut on.phases, 0, p.dress.device_len());
        let back = (p.dress).run_share(
            (gpu.gpu(), n),
            gpu,
            ring,
            home(&mut on.h_dress)?,
            store,
            t1,
            &mut s,
            &dressed,
            None,
        )?;
        on.h_dress = Some(back);
        let (h_amps, h_lam) = turn_read!(amps.join(lam)?)?;
        (on.h_amps, on.h_lam) = (Some(h_amps), Some(h_lam));
        Ok(())
    })?;
    // The ladder's part of Γ̃3_vv by virtual row block.
    let b_vv: &[f64] = vv;
    let rows = p.density.deal_ladder(n, lad);
    let items: Vec<_> = (gpus.iter_mut().map(|g| &mut **g))
        .zip(rings)
        .zip(on.iter_mut())
        .zip(rows)
        .collect();
    fan_out(items, |(((gpu, ring), on), mut rows)| {
        let (staging, landing) = (p.density).run_ladder_share(
            (gpu.gpu(), n),
            gpu,
            ring,
            home(&mut on.h_stage)?,
            home(&mut on.h_land)?,
            b_vv,
            &part(&on.amps, 0, len2),
            &part(&on.lam, 0, len2),
            &mut on.phases,
            &mut rows,
        )?;
        (on.h_stage, on.h_land) = (Some(staging), Some(landing));
        Ok(())
    })?;
    // The densities by aux batch, D from gpu0.
    let lad: &[f64] = lad;
    let batches = p.density.deal_batches(n, g3);
    let mut d_end = Some(&mut d[..]);
    let items: Vec<_> = (gpus.iter_mut().map(|g| &mut **g))
        .zip(rings)
        .zip(on.iter_mut())
        .zip(batches)
        .map(|(((gpu, ring), on), tasks)| {
            let d = if gpu.gpu() == GPU0 {
                d_end.take()
            } else {
                None
            };
            (gpu, ring, on, tasks, d)
        })
        .collect();
    fan_out(items, |(gpu, ring, on, mut tasks, d)| {
        let (t2, t1) = (part(&on.amps, 0, len2), part(&on.amps, len2, ov));
        let (l2, l1) = (part(&on.lam, 0, len2), part(&on.lam, len2, ov));
        let (staging, landing) = (p.density).run_share(
            (gpu.gpu(), n),
            gpu,
            ring,
            home(&mut on.h_stage)?,
            home(&mut on.h_land)?,
            store,
            lad,
            &t1,
            &t2,
            &l1,
            &l2,
            &mut on.phases,
            d,
            &mut tasks,
        )?;
        (on.h_stage, on.h_land) = (Some(staging), Some(landing));
        Ok(())
    })?;
    // F^g and the energy by aux batch.
    let (h, d_mo, g3): (&[f64], &[f64], &[f64]) = (h, d, g3);
    let dealt = p.density.deal_fock(n, fock);
    let items: Vec<_> = (gpus.iter_mut().map(|g| &mut **g))
        .zip(rings)
        .zip(on.iter_mut())
        .zip(dealt)
        .collect();
    fan_out(items, |(((gpu, ring), on), mut tasks)| {
        let (staging, landing) = (p.density).run_fock_share(
            (gpu.gpu(), n),
            gpu,
            ring,
            home(&mut on.h_stage)?,
            home(&mut on.h_land)?,
            store,
            h,
            d_mo,
            g3,
            &mut on.phases,
            &mut tasks,
        )?;
        (on.h_stage, on.h_land) = (Some(staging), Some(landing));
        Ok(())
    })?;
    Ok(p.density.gather_fock(fock, fg))
}

/// Forms the three-index part of the Z-vector's right-hand side and the
/// frozen-active block from the generalized Fock matrix, on the host.
///
/// From `F^g` (`n_mo × n_mo`) and the orbital energies `eps` on the host: the
/// Z-vector's right-hand side's three-index part ℓ³ into `rhs` (`v × (f +
/// o)`), the frozen-active block x into `x` (`o × f`), and the largest
/// elements of `F^g − F^gᵀ` on the active-occupied and the virtual-virtual
/// blocks, zero at the converged Λ.
#[must_use]
pub fn finish(
    cut: &Cut,
    eps: &[f64],
    fg: &[f64],
    (rhs, x): (&mut [f64], &mut [f64]),
) -> (f64, f64) {
    let (f, o, v) = (cut.f, cut.o, cut.v);
    let (no, n) = (f + o, f + o + v);
    let a = |p: usize, q: usize| fg[q + n * p] - fg[p + n * q];
    for i in 0..no {
        for b in 0..v {
            rhs[b + v * i] = -a(no + b, i);
        }
    }
    for j in 0..o {
        for c in 0..f {
            x[c + f * j] = -a(c, f + j) / (eps[c] - eps[f + j]);
        }
    }
    let largest = |range: std::ops::Range<usize>| {
        (range.clone())
            .flat_map(|p| range.clone().map(move |q| (p, q)))
            .fold(0.0_f64, |m, (p, q)| m.max(a(p, q).abs()))
    };
    (largest(f..no), largest(no..n))
}

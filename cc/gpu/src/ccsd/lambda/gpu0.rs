//! The Λ turn's end on gpu0 (`docs/ccsd_gradient.md`, "Λ"): g summed
//! from every GPU's results, as the CCSD turn's Ω is
//! (`crate::ccsd::iteration`'s `sum_on_gpu0`); the update, DIIS and λ
//! read back; and the stopping rule's measure of the update. Moved from
//! `fb-steps`' `ccsd/gradient/lambda/gpu0.rs` (#3677).

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{GpuResources, Pending, part, part_mut, split_at_mut};
use fb_core_gpu::{scope, turn_read};
use fb_recipes::diis::{Diis, Spins};

use super::cut::{Gpu0, OnGpu};
use super::turn::{Context, GPU0};
use crate::ccsd::iteration::{home, up_at};

impl Context<'_> {
    /// On gpu0, g from the turn's results into `zero.omega`, whose head
    /// holds gpu0's ladder share: over `n > 1` GPUs first the other GPUs'
    /// Λ rows (each read into its `h_out`) and their ladder `slices` up
    /// through gpu0's pinned ends into `zero.star` and placed by task;
    /// g1, gathered on the host from its batches' `g1` shares, up into the
    /// Λ1 part of gpu0's result; then `g = t̄^lad + Ŝ^Λ + P Ŝ^Λ` by the
    /// permute-add, in the host's order an element, and g1 beside it. Over
    /// `n > 1` GPUs one host wait, for those copies, since gpu0's pinned
    /// ends are the update's; on one GPU none, g1's upload handed back to
    /// be read with the update's ([`update`](Context::update)).
    ///
    /// # Errors
    /// A copy's, a permute's or a pinned end's failure.
    pub(super) fn sum<'g, 'l>(
        &self,
        gpu: &'g GpuResources,
        gpus: &mut [OnGpu<'_>],
        zero: &mut Gpu0<'l>,
        (slices, g1): (&[f64], &[f64]),
    ) -> Result<Option<Pending<'g, PinnedScratch<'l, f64>>>> {
        let stage = scope!("sum");
        let (c, p, n) = (&self.cut, &self.phases, gpus.len());
        let (len2, ov, column) = (c.l2(), c.o * c.v, c.column());
        let mut h = home(&mut zero.h_g1)?;
        p.density.gather_lambda(g1, &mut h[..ov]);
        let on = &mut gpus[GPU0];
        let up = (gpu.stream()).upload(&mut part_mut(&mut on.out, len2, ov), h)?;
        if n > 1 {
            // The other GPUs' rows into gpu0's pinned multipliers' end, its
            // own read from its stale results' end and never placed.
            let mut rows = home(&mut gpus[GPU0].h_amps)?;
            let shares: Option<Vec<&[f64]>> = (gpus.iter())
                .map(|on| on.h_out.as_deref().map(|h| &h[..column]))
                .collect();
            let shares = shares.ok_or_else(|| {
                Error::config("the ccsd_lambda step's results are held by a copy")
            })?;
            p.lambda.gather(&shares, &mut rows[..column]);
            let mut lands = home(&mut gpus[GPU0].h_out)?;
            lands[..len2].copy_from_slice(slices);
            let on = &mut gpus[GPU0];
            let star = &mut zero.star;
            let lands = (gpu.stream()).upload(&mut part_mut(star, 0, len2), lands)?;
            let mut lad = part_mut(&mut zero.omega, 0, len2);
            (p.ladder).gather_rest(gpu, n, &part(star, 0, len2), &mut lad)?;
            let rows = gpu.stream().upload(star, rows)?;
            p.lambda.gather_rest(gpu, n, star, &mut on.out)?;
            let ((h_g1, h_out), h_amps) = turn_read!(up.join(lands)?.join(rows)?)?;
            (zero.h_g1, on.h_out, on.h_amps) = (Some(h_g1), Some(h_out), Some(h_amps));
            p.residual.sum(gpu, &gpus[GPU0].out, &mut zero.omega)?;
            stage.end([gpu.stream()])?;
            return Ok(None);
        }
        p.residual.sum(gpu, &gpus[GPU0].out, &mut zero.omega)?;
        stage.end([gpu.stream()])?;
        Ok(Some(up))
    }

    /// On gpu0, from the turn's g: the Jacobi update `λ += g / D`, DIIS
    /// over `[λ2, λ1]`, the update, λ and the ring's flag read, λ into
    /// `l1` and `l2`, the ring restarted at the update's scale where its
    /// subspace was singular; `g1`, the [`sum`](Context::sum)'s upload on
    /// one GPU, read with them, so its pinned end is back for the next
    /// turn. The update's largest element and 2-norm, from the update read
    /// on the host.
    pub(super) fn update<'l>(
        &self,
        gpu: &GpuResources,
        gpus: &mut [OnGpu<'_>],
        zero: &mut Gpu0<'l>,
        diis: &mut Diis,
        g1: Option<Pending<'_, PinnedScratch<'l, f64>>>,
        (l1, l2): (&mut [f64], &mut [f64]),
    ) -> Result<(f64, f64)> {
        let (c, p) = (&self.cut, &self.phases);
        let (o, v, len2, column) = (c.o, c.v, c.l2(), c.column());
        let _update = scope!("update");
        let on = &mut gpus[GPU0];
        let stage = scope!("jacobi");
        {
            let (mut l2d, mut l1d) = split_at_mut(&mut on.lam, len2);
            let e = up_at(c)[6].0;
            let (e_occ, e_vir) = (part(&on.up, e, o), part(&on.up, e + o, v));
            (p.residual).update(gpu, &e_occ, &e_vir, &mut zero.omega, &mut l1d, &mut l2d)?;
        }
        // The update, before the ring reads it.
        let step = gpu.stream().download(home(&mut on.h_out)?, &zero.omega)?;
        stage.end([gpu.stream()])?;
        let stage = scope!("diis");
        let turn = diis.advance();
        // The ring has no energy half, so the energy it is handed is not
        // read.
        let unread = part(&zero.phi, 0, 1);
        (zero.ring).extrapolate(
            gpu,
            column,
            turn,
            (&on.lam, &zero.omega),
            (Spins::Closed(&on.lam), &unread),
            &mut zero.star,
        )?;
        gpu.stream().copy_device(&mut on.lam, &zero.star)?;
        stage.end([gpu.stream()])?;
        let stage = scope!("download");
        let lam = gpu.stream().download(home(&mut on.h_amps)?, &on.lam)?;
        let flag = gpu
            .stream()
            .download(home(&mut zero.h_singular)?, &zero.ring.singular)?;
        let read = step.join(lam)?.join(flag)?;
        let ((h_step, h_lam), h_flag) = match g1 {
            Some(up) => {
                let (read, h_g1) = turn_read!(read.join(up)?)?;
                zero.h_g1 = Some(h_g1);
                read
            }
            None => turn_read!(read)?,
        };
        stage.end([gpu.stream()])?;
        let found = measure(&h_step[..column]);
        l2.copy_from_slice(&h_lam[..len2]);
        l1.copy_from_slice(&h_lam[len2..column]);
        if h_flag[0] != 0 && found.1 > 0.0 {
            // The solve's pivot test is absolute and the Gram is squares
            // of the updates: restart at the update's scale, as the
            // amplitudes' ring does.
            log::info!("step 'ccsd_lambda': the DIIS subspace is singular; restarting it");
            diis.reset(1.0 / found.1);
        }
        zero.h_singular = Some(h_flag);
        (on.h_amps, on.h_out) = (Some(h_lam), Some(h_step));
        Ok(found)
    }
}

/// The Jacobi update `[Δλ2, Δλ1] = g / D`'s largest element's magnitude
/// and its 2-norm.
fn measure(step: &[f64]) -> (f64, f64) {
    let largest = step.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let squares: f64 = step.iter().map(|x| x * x).sum();
    (largest, squares.sqrt())
}

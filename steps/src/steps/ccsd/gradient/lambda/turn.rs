//! The `ccsd_lambda` step's iteration (`docs/ccsd_gradient.md`, "Λ", the
//! iteration). Once: h in the orbitals on gpu0; the dress phase at the
//! converged `t1` on every GPU and F̃ on the host; on every GPU `(ia|jb)`,
//! the amplitudes, `u` and `λ = t`, and on gpu0 Φ, for the host's `F′ =
//! F̃ ∓ Φ`, then F̃'s blocks up to every GPU. A turn: on every GPU Λ2's
//! ladder (the ladder phase over `B̃_vv` with its virtual indices
//! exchanged, λ2 in `t2`'s place), the Λ phase's rows and the density
//! phase's ladder part of Γ̃3; on the host their gathers; on every GPU
//! Λ1's residual by aux batch; on the host g1 into the result and
//! `g = t̄^lad + Ŝ^Λ + P Ŝ^Λ`; on gpu0 the Jacobi update and DIIS over
//! `[λ2, λ1]`, λ then down for the next turn's upload to every other GPU.
//!
//! **The host waits** are the amplitude step's: each GPU's rows down
//! before the host's gather, Λ1's shares down before g1, and gpu0's λ
//! down before the next turn reads it, each one read of joined downloads
//! after the GPU's last enqueue (`fb_core_gpu::turn_read!`); the phases'
//! rings wait on their own copies inside them.

use fb_cc::ccsd::Vv;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::Lease;
use fb_core_gpu::device::{part, split_at_mut};
use fb_core_gpu::flow::{Held, StepStreams, View, fan_out};
use fb_core_gpu::turn_read;
use fb_recipes::diis::{Diis, Spins};

use super::cut::{Gpu0, OnGpu, Phases, Work, gpu_of, gpu0_of, layout_of};
use super::{CcsdLambdaOutput, CcsdLambdaStep};
use crate::bus::MainBus;
use crate::steps::ccsd::CcsdStep;
use crate::steps::ccsd::buffers::{home, up_at};
use crate::steps::ccsd::cut::Cut;
use crate::steps::ccsd::turn::ring_of;
use crate::steps::mo_store::MoStoreStep;
use crate::steps::scf::ScfStep;
use crate::steps::{GPU0, log_widths};

/// The iteration into `out`: the start, then turns until the update's
/// largest element is under `[ccsd_lambda] tolerance`.
///
/// # Errors
/// A phase's, a copy's or the update's failure; `InvalidConfig` with no
/// device; `MaxIterationsExceeded` at `[ccsd_lambda] max_iterations`, naming the last
/// update's largest element.
pub(super) fn iterate(
    out: &mut CcsdLambdaOutput,
    view: &View<'_, MainBus, CcsdLambdaStep>,
    held: &mut Held<'_>,
    streams: &StepStreams,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let options = shared.options::<CcsdLambdaStep>();
    let space = shared.options::<CcsdStep>().diis_space;
    if streams.gpus().is_empty() {
        return Err(Error::config("the ccsd_lambda step runs on a device"));
    }
    let (cut, p) = (out.cut, out.phases);
    log_widths::<CcsdLambdaStep>(
        format_args!(
            "Λ blocks of {} occupied (B_vv {}), ladder blocks of {} virtuals, density batches \
             of {} aux rows and ladder rows of {} virtuals",
            p.lambda.width(),
            if p.lambda.resident() {
                "resident"
            } else {
                "streamed"
            },
            p.ladder.width(),
            p.density.batch(),
            p.density.width(),
        ),
        p.lambda.width() == 1 && cut.o > 1,
    );
    let scf = view.read(ScfStep);
    let store = view.read(MoStoreStep);
    let ccsd = view.read(CcsdStep);
    let layout = || layout_of(&cut, &p, space);
    let n = streams.gpus().len();
    let mut gpus: Vec<OnGpu<'_>> = (0..n).map(|k| gpu_of(scratch, k, layout())).collect();
    let mut zero = gpu0_of(scratch, layout());
    let ctx = Context {
        cut,
        p,
        n,
        eps: scf.epsilon(),
        store: [store.oo(), store.vo(), store.vv()],
    };
    let CcsdLambdaOutput { l1, l2, work, .. } = out;
    ctx.h_mo(held, view, &mut zero, work)?;
    ctx.dress(held, streams, &mut gpus, ccsd.t1(), work)?;
    ctx.start(held, &mut gpus, &mut zero, work, (ccsd.t1(), ccsd.t2()))?;
    l1.copy_from_slice(ccsd.t1());
    l2.copy_from_slice(ccsd.t2());
    let mut diis = Diis::new(space);
    let mut last = (f64::NAN, f64::NAN);
    let mut ended = None;
    for iteration in 1..=options.max_iterations {
        ctx.turn(
            held,
            streams,
            &mut gpus,
            work,
            iteration == 1,
            (&l1[..], &l2[..]),
        )?;
        last = ctx.update(
            held,
            &mut gpus,
            &mut zero,
            &mut diis,
            work,
            (&mut l1[..], &mut l2[..]),
        )?;
        log::debug!(
            "step 'ccsd_lambda': iteration {iteration}: max |dλ| = {:.2e}, |dλ| = {:.2e}",
            last.0,
            last.1
        );
        if last.0 < options.tolerance {
            ended = Some(iteration);
            break;
        }
    }
    let Some(iterations) = ended else {
        return Err(Error::max_iterations_exceeded(format!(
            "ccsd_lambda: not converged in [ccsd_lambda] max_iterations = {}: the last update's \
             largest element is {:.3e} (tolerance {:.1e})",
            options.max_iterations, last.0, options.tolerance
        )));
    };
    out.iterations = iterations;
    (out.update, out.update_norm) = last;
    Ok(())
}

/// What every turn reads: the cut and its phases, the GPUs dealt over,
/// every orbital's energy and the MO store's three blocks.
pub(super) struct Context<'a> {
    pub(super) cut: Cut,
    pub(super) p: Phases,
    pub(super) n: usize,
    pub(super) eps: &'a [f64],
    pub(super) store: [&'a [f64]; 3],
}

impl Context<'_> {
    /// On every GPU, with λ up from the host past the first turn on
    /// another GPU than gpu0: Λ2's ladder, the Λ phase's rows and the
    /// density phase's ladder part; on the host their gathers; then on
    /// every GPU Λ1's shares; on the host g1 and `g = t̄^lad + Ŝ^Λ + P
    /// Ŝ^Λ` into the slices' buffer.
    fn turn(
        &self,
        held: &mut Held<'_>,
        streams: &StepStreams,
        gpus: &mut [OnGpu<'_>],
        work: &mut Work,
        first: bool,
        (l1, l2): (&[f64], &[f64]),
    ) -> Status {
        let (c, p) = (&self.cut, &self.p);
        let (len2, ov, column) = (c.l2(), c.o * c.v, c.column());
        let at = up_at(c);
        let Work {
            vv,
            exchanged,
            slices,
            ladder,
            residual,
            lad,
            g1,
            h,
            ..
        } = work;
        let (vv, exchanged, h): (&[f64], &[f64], &[f64]) = (vv, exchanged, h);
        let dealt = p.ladder.deal(self.n, &mut slices[..len2]);
        let rows = p.density.deal_ladder(self.n, lad);
        let items: Vec<_> = (held.all_gpus().into_iter())
            .zip(streams.gpus())
            .zip(gpus.iter_mut())
            .zip(dealt.into_iter().zip(rows))
            .collect();
        fan_out(items, |(((gpu, its), on), (mut tasks, mut rows))| {
            let (k, ring) = (gpu.gpu(), ring_of(its)?);
            let lambda = if k > GPU0 && !first {
                let mut h = home(&mut on.h_amps)?;
                h[..len2].copy_from_slice(l2);
                h[len2..].copy_from_slice(l1);
                Some(gpu.stream().upload(&mut on.lam, h)?)
            } else {
                None
            };
            let t2 = part(&on.amps, 0, len2);
            let (l2d, l1d) = (part(&on.lam, 0, len2), part(&on.lam, len2, ov));
            let (staging, landing) = (home(&mut on.h_stage)?, home(&mut on.h_land)?);
            let share = (k, self.n);
            let (staging, landing) = (p.ladder).run_share(
                share,
                gpu,
                ring,
                staging,
                landing,
                Vv::Host(exchanged),
                &l2d,
                &mut on.phases,
                &mut tasks,
            )?;
            let block = |i: usize| part(&on.up, at[i].0, at[i].1);
            let staging = (p.lambda).run_share(
                share,
                gpu,
                ring,
                staging,
                vv,
                (&t2, &on.u),
                (&l1d, &l2d),
                (&on.g, &block(4), &block(7), &block(5)),
                (&block(0), &block(2), &block(3)),
                &mut on.phases,
                &mut on.out,
            )?;
            let (staging, landing) = (p.density).run_ladder_share(
                share,
                gpu,
                ring,
                staging,
                landing,
                vv,
                &t2,
                &l2d,
                &mut on.phases,
                &mut rows,
            )?;
            (on.h_stage, on.h_land) = (Some(staging), Some(landing));
            let down = gpu.stream().download(home(&mut on.h_out)?, &on.out)?;
            let h_out = match lambda {
                Some(copy) => {
                    let (read, h_amps) = turn_read!(down.join(copy)?)?;
                    on.h_amps = Some(h_amps);
                    read
                }
                None => turn_read!(down)?,
            };
            on.h_out = Some(h_out);
            Ok(())
        })?;
        p.ladder.gather(&slices[..len2], ladder);
        let shares: Option<Vec<&[f64]>> = (gpus.iter())
            .map(|on| on.h_out.as_deref().map(|h| &h[..column]))
            .collect();
        let shares = shares
            .ok_or_else(|| Error::config("the ccsd_lambda step's results are held by a copy"))?;
        p.lambda.gather(&shares, residual);
        let lad: &[f64] = lad;
        let dealt = p.density.deal_lambda(self.n, g1);
        let items: Vec<_> = (held.all_gpus().into_iter())
            .zip(streams.gpus())
            .zip(gpus.iter_mut())
            .zip(dealt)
            .collect();
        fan_out(items, |(((gpu, its), on), mut tasks)| {
            let (k, ring) = (gpu.gpu(), ring_of(its)?);
            let (t2, t1) = (part(&on.amps, 0, len2), part(&on.amps, len2, ov));
            let (l2d, l1d) = (part(&on.lam, 0, len2), part(&on.lam, len2, ov));
            let (staging, landing) = (p.density).run_lambda_share(
                (k, self.n),
                gpu,
                ring,
                home(&mut on.h_stage)?,
                home(&mut on.h_land)?,
                self.store,
                lad,
                h,
                &t1,
                &t2,
                &l1d,
                &l2d,
                &mut on.phases,
                &mut tasks,
            )?;
            (on.h_stage, on.h_land) = (Some(staging), Some(landing));
            Ok(())
        })?;
        p.density.gather_lambda(g1, &mut residual[len2..]);
        p.residual.omega(ladder, residual, slices);
        Ok(())
    }

    /// On gpu0: g (the slices' buffer) up, the Jacobi update `λ += g / D`,
    /// DIIS over `[λ2, λ1]`, λ and the ring's flag read into `l1` and
    /// `l2`, the ring restarted at the update's scale where its subspace
    /// was singular. The update's largest element and 2-norm, from g and
    /// the orbital energies on the host.
    fn update(
        &self,
        held: &mut Held<'_>,
        gpus: &mut [OnGpu<'_>],
        zero: &mut Gpu0<'_>,
        diis: &mut Diis,
        work: &Work,
        (l1, l2): (&mut [f64], &mut [f64]),
    ) -> Result<(f64, f64)> {
        let (c, p) = (&self.cut, &self.p);
        let (o, v, len2, column) = (c.o, c.v, c.l2(), c.column());
        let found = self.measure(&work.slices);
        let gpu = held.gpu(GPU0);
        let on = &mut gpus[GPU0];
        let mut h = home(&mut on.h_out)?;
        h[..column].copy_from_slice(&work.slices);
        let up = gpu.stream().upload(&mut zero.omega, h)?;
        {
            let (mut l2d, mut l1d) = split_at_mut(&mut on.lam, len2);
            let e = up_at(c)[6].0;
            let (e_occ, e_vir) = (part(&on.up, e, o), part(&on.up, e + o, v));
            (p.residual).update(gpu, &e_occ, &e_vir, &mut zero.omega, &mut l1d, &mut l2d)?;
        }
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
        let lam = gpu.stream().download(home(&mut on.h_amps)?, &on.lam)?;
        let flag = gpu
            .stream()
            .download(home(&mut zero.h_singular)?, &zero.ring.singular)?;
        let ((h_lam, h_flag), h_out) = turn_read!(lam.join(flag)?.join(up)?)?;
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
        (on.h_amps, on.h_out) = (Some(h_lam), Some(h_out));
        Ok(found)
    }

    /// The Jacobi update `g / D` of `g`, `[g2, g1]`, over the active
    /// orbitals' energies, `D_ij^ab = ε_i + ε_j − ε_a − ε_b` and `D_i^a =
    /// ε_i − ε_a`: its largest element's magnitude and its 2-norm.
    fn measure(&self, g: &[f64]) -> (f64, f64) {
        let c = &self.cut;
        let (f, o, v) = (c.f, c.o, c.v);
        let (occ, vir) = (&self.eps[f..f + o], &self.eps[f + o..f + o + v]);
        let (g2, g1) = g.split_at(c.l2());
        let mut largest = 0.0_f64;
        let mut squares = 0.0;
        let mut add = |x: f64| {
            largest = largest.max(x.abs());
            squares += x * x;
        };
        for (ij, row) in g2.chunks_exact(v * v).enumerate() {
            let d_ij = occ[ij / o] + occ[ij % o];
            for (ab, x) in row.iter().enumerate() {
                add(x / (d_ij - vir[ab / v] - vir[ab % v]));
            }
        }
        for (ia, x) in g1.iter().enumerate() {
            add(x / (occ[ia / v] - vir[ia % v]));
        }
        (largest, squares.sqrt())
    }
}

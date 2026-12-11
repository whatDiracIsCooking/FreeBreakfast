//! The `ccsd_lambda` step's iteration (`docs/ccsd_gradient.md`, "Λ", the
//! iteration). Once: h in the orbitals on gpu0; the dress phase at the
//! converged `t1` on every GPU and F̃ on the host; on every GPU `(ia|jb)`,
//! the amplitudes, `u` and `λ = t`, and on gpu0 Φ, for the host's `F′ =
//! F̃ ∓ Φ`, then F̃'s blocks up to every GPU. A turn: on every GPU Λ2's
//! ladder (the ladder phase over `B̃_vv` with its virtual indices
//! exchanged, λ2 in `t2`'s place; gpu0's share straight into g), the Λ
//! phase's rows and the density phase's ladder part of Γ̃3; on every GPU
//! Λ1's residual by aux batch; on the host g1; on gpu0
//! `g = t̄^lad + Ŝ^Λ + P Ŝ^Λ` with g1 beside it, then the Jacobi update
//! and DIIS over `[λ2, λ1]`, λ then down for the next turn's upload to
//! every other GPU. On one GPU nothing of g2 crosses the link.
//!
//! **The host waits** are the amplitude step's: each other GPU's rows
//! down before they go up to gpu0, and gpu0's copies up (g1, and the
//! other GPUs' slices and rows) before their pinned ends are reused, and
//! gpu0's update and λ down before the next turn reads them, each one read
//! of joined copies after the GPU's last enqueue
//! (`fb_core_gpu::turn_read!`); on one GPU g1's upload is read with the
//! update's, so a turn there waits on the host for nothing but its
//! phases' rings, which wait on their own copies inside them.
//!
//! **Its scopes** (`docs/diagnostics.md`, "Scopes"): `start`; a `turn`
//! each iteration, holding on each GPU's thread `ladder` (with λ's upload
//! on another GPU than gpu0), `lambda`, `density`, on another GPU than
//! gpu0 `download` (its rows, read), and `lambda1` (Λ1's batches, their
//! g1 shares read), then on gpu0 `sum` (g1 gathered and up, the other
//! GPUs' slices and rows up and placed, and g); and its `update` on gpu0,
//! holding `jacobi`, `diis` and `download` (the update, λ and the ring's
//! flag, read). Each but `update` is a stage ended over the streams it
//! ran on; `steps/tests/device/ccsd_lambda_device.rs` keeps the rows.
//!
//! The sum on gpu0 and the update are `gpu0.rs`'s.

use fb_cc::ccsd::Vv;
use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::Lease;
use fb_core_gpu::device::{ForkStream, part, part_mut};
use fb_core_gpu::flow::{Held, StepStreams, View, fan_out};
use fb_core_gpu::{scope, turn_read};
use fb_recipes::diis::Diis;

use super::cut::{Gpu0, OnGpu, Phases, Work, gpu_of, gpu0_of, layout_of};
use super::{CcsdLambdaOutput, CcsdLambdaStep};
use crate::bus::MainBus;
use crate::steps::ccsd::CcsdStep;
use crate::steps::ccsd::buffers::{home, up_at};
use crate::steps::ccsd::cut::Cut;
use crate::steps::ccsd::scopes::everywhere;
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
    let stage = scope!("start");
    ctx.h_mo(held, view, &mut zero, work)?;
    ctx.dress(held, streams, &mut gpus, ccsd.t1(), work)?;
    ctx.start(held, &mut gpus, &mut zero, work, (ccsd.t1(), ccsd.t2()))?;
    everywhere(stage, held, streams)?;
    l1.copy_from_slice(ccsd.t1());
    l2.copy_from_slice(ccsd.t2());
    let mut diis = Diis::new(space);
    let mut last = (f64::NAN, f64::NAN);
    let mut ended = None;
    for iteration in 1..=options.max_iterations {
        let stage = scope!("turn");
        ctx.turn(
            held,
            streams,
            &mut gpus,
            &mut zero,
            work,
            iteration == 1,
            (&l1[..], &l2[..]),
        )?;
        // gpu0's sum and update under one borrow of the guards, so g1's
        // upload on one GPU is read with the update's.
        let all = held.all_gpus();
        let gpu = &*all[GPU0];
        let g1 = ctx.sum(gpu, &mut gpus, &mut zero, (&work.slices[..], &work.g1[..]))?;
        let rings = (streams.gpus().iter())
            .flat_map(|its| its.streams())
            .map(ForkStream::stream);
        stage.end(all.iter().map(|gpu| gpu.stream()).chain(rings))?;
        last = ctx.update(
            gpu,
            &mut gpus,
            &mut zero,
            &mut diis,
            g1,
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
    /// another GPU than gpu0: Λ2's ladder, gpu0's share straight into
    /// g's buffer, the Λ phase's rows, kept on gpu0 and down from every
    /// other GPU, and the density phase's ladder part; then on every GPU
    /// Λ1's shares. The host's g1 and gpu0's
    /// `g = t̄^lad + Ŝ^Λ + P Ŝ^Λ` are the turn's last stage, [`sum`](Context::sum),
    /// which `iterate` runs after this.
    #[allow(
        clippy::too_many_arguments,
        reason = "the turn's GPUs, buffers and multipliers"
    )]
    fn turn(
        &self,
        held: &mut Held<'_>,
        streams: &StepStreams,
        gpus: &mut [OnGpu<'_>],
        zero: &mut Gpu0<'_>,
        work: &mut Work,
        first: bool,
        (l1, l2): (&[f64], &[f64]),
    ) -> Status {
        let (c, p) = (&self.cut, &self.p);
        let (len2, ov) = (c.l2(), c.o * c.v);
        let at = up_at(c);
        let Work {
            vv,
            exchanged,
            slices,
            lad,
            g1,
            h,
            ..
        } = work;
        let (vv, exchanged, h): (&[f64], &[f64], &[f64]) = (vv, exchanged, h);
        let dealt = p.ladder.deal(self.n, slices);
        let rows = p.density.deal_ladder(self.n, lad);
        // gpu0's ladder share lands in g's head.
        let mut lands = Some(part_mut(&mut zero.omega, 0, len2));
        let items: Vec<_> = (held.all_gpus().into_iter())
            .zip(streams.gpus())
            .zip(gpus.iter_mut())
            .zip(dealt.into_iter().zip(rows))
            .map(|(item, dealt)| {
                let to = if item.0.0.gpu() == GPU0 {
                    lands.take()
                } else {
                    None
                };
                (item, dealt, to)
            })
            .collect();
        fan_out(items, |(((gpu, its), on), (mut tasks, mut rows), to)| {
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
            let staging = home(&mut on.h_stage)?;
            let share = (k, self.n);
            let stage = scope!("ladder");
            let vv_x = Vv::Host(exchanged);
            let staging = match to {
                Some(mut omega) => (p.ladder).run_share_into(
                    share,
                    gpu,
                    ring,
                    staging,
                    vv_x,
                    &l2d,
                    &mut on.phases,
                    &mut omega,
                )?,
                None => {
                    let (staging, landing) = (p.ladder).run_share(
                        share,
                        gpu,
                        ring,
                        staging,
                        home(&mut on.h_land)?,
                        vv_x,
                        &l2d,
                        &mut on.phases,
                        &mut tasks,
                    )?;
                    on.h_land = Some(landing);
                    staging
                }
            };
            stage.end([gpu.stream(), ring.stream()])?;
            let stage = scope!("lambda");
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
            stage.end([gpu.stream(), ring.stream()])?;
            let stage = scope!("density");
            let (staging, landing) = (p.density).run_ladder_share(
                share,
                gpu,
                ring,
                staging,
                home(&mut on.h_land)?,
                vv,
                &t2,
                &l2d,
                &mut on.phases,
                &mut rows,
            )?;
            (on.h_stage, on.h_land) = (Some(staging), Some(landing));
            stage.end([gpu.stream(), ring.stream()])?;
            // gpu0's rows stay where g is summed; the rest come down.
            if k == GPU0 {
                return Ok(());
            }
            let stage = scope!("download");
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
            stage.end([gpu.stream()])
        })?;
        let lad: &[f64] = lad;
        let dealt = p.density.deal_lambda(self.n, g1);
        let items: Vec<_> = (held.all_gpus().into_iter())
            .zip(streams.gpus())
            .zip(gpus.iter_mut())
            .zip(dealt)
            .collect();
        fan_out(items, |(((gpu, its), on), mut tasks)| {
            let (k, ring) = (gpu.gpu(), ring_of(its)?);
            let stage = scope!("lambda1");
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
            stage.end([gpu.stream(), ring.stream()])
        })?;
        Ok(())
    }
}

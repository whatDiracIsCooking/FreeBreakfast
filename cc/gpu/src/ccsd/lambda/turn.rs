//! The Λ iteration (`docs/ccsd_gradient.md`, "Λ", the iteration), the
//! `ccsd_lambda` step's body. Once: h in the orbitals on gpu0; the dress phase at the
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
//! **The host waits** are the CCSD iteration's: each other GPU's rows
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
//! ran on; `fb-steps`' `tests/device/ccsd_lambda_device.rs` keeps the rows.
//!
//! The sum on gpu0 and the update are `gpu0.rs`'s.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{DeviceSlice, ForkStream, GpuResources, part, part_mut};
use fb_core_gpu::flow::fan_out;
use fb_core_gpu::{scope, turn_read};
use fb_recipes::diis::Diis;

use super::cut::{Gpu0, OnGpu, Phases, Work};
use crate::ccsd::Vv;
use crate::ccsd::iteration::{Cut, everywhere, home, up_at};

/// gpu0, where the sum and the update run.
pub(super) const GPU0: usize = 0;

/// The Λ iteration's stopping rule and its DIIS ring (`[ccsd_lambda]`'s
/// `tolerance` and `max_iterations`, `[ccsd] diis_space`).
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// The bar on the last update's largest element.
    pub tolerance: f64,
    /// The turns before the iteration is an error.
    pub max_iterations: usize,
    /// The DIIS ring's pairs, as [`layout_of`](super::layout_of) laid it out.
    pub diis_space: usize,
}

/// What a converged Λ iteration found beside its multipliers.
#[derive(Clone, Copy, Debug)]
pub struct Converged {
    /// The turns it took.
    pub iterations: usize,
    /// The last update's largest element.
    pub update: f64,
    /// The last update's 2-norm over `[λ2, λ1]`.
    pub update_norm: f64,
}

/// Runs the iteration at `ctx` into `l1` and `l2`: the start at the converged
/// amplitudes `t1` and `t2`, then turns until the update's largest element is
/// under `options.tolerance`.
///
/// `gpus` and `rings` are every GPU's guard and ring stream, gpu0 first, `on`
/// their tenants ([`gpu_of`](super::gpu_of)) and `zero` gpu0's
/// ([`gpu0_of`](super::gpu0_of)), all of one [`layout_of`](super::layout_of)
/// layout at `ctx`'s cut and phases and `options.diis_space`; `work` the
/// turn's host buffers; `core_h` and `c_mo` the core Hamiltonian and the
/// orbitals on gpu0, each `n_mo × n_mo` column-major, for h in the orbitals.
///
/// # Errors
/// A phase's, a copy's or the update's failure; `MaxIterationsExceeded`
/// at `max_iterations`, naming the last update's largest element.
#[debug_requires(!gpus.is_empty(), "the iteration runs on a device")]
#[debug_requires(eq!(rings.len(), gpus.len()), "a ring stream a GPU")]
#[debug_requires(eq!(on.len(), gpus.len()), "a GPU's tenants a GPU")]
#[expect(
    clippy::too_many_arguments,
    reason = "the iteration's GPUs, buffers, amplitudes, h's operands and multipliers"
)]
pub fn iterate(
    ctx: &Context<'_>,
    (gpus, rings): (&mut [&mut GpuResources], &[&ForkStream]),
    (on, zero): (&mut [OnGpu<'_>], &mut Gpu0<'_>),
    work: &mut Work,
    (t1, t2): (&[f64], &[f64]),
    (core_h, c_mo): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    (l1, l2): (&mut [f64], &mut [f64]),
    options: &Options,
) -> Result<Converged> {
    let stage = scope!("start");
    ctx.h_mo_into(&*gpus[GPU0], (core_h, c_mo), zero, work)?;
    ctx.dress((&mut *gpus, rings), on, t1, work)?;
    ctx.start(gpus, on, zero, work, (t1, t2))?;
    everywhere(stage, gpus, rings)?;
    l1.copy_from_slice(t1);
    l2.copy_from_slice(t2);
    let mut diis = Diis::new(options.diis_space);
    let mut last = (f64::NAN, f64::NAN);
    let mut ended = None;
    for iteration in 1..=options.max_iterations {
        let stage = scope!("turn");
        ctx.turn(
            (&mut *gpus, rings),
            on,
            zero,
            work,
            iteration == 1,
            (&l1[..], &l2[..]),
        )?;
        // gpu0's sum and update under one borrow of the guards, so g1's
        // upload on one GPU is read with the update's.
        let gpu = &*gpus[GPU0];
        let g1 = ctx.sum(gpu, on, zero, (&work.slices[..], &work.g1[..]))?;
        everywhere(stage, gpus, rings)?;
        last = ctx.update(gpu, on, zero, &mut diis, g1, (&mut l1[..], &mut l2[..]))?;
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
    Ok(Converged {
        iterations,
        update: last.0,
        update_norm: last.1,
    })
}

/// What every turn reads: the cut and its phases, every orbital's energy
/// and the MO store's three blocks, as the CCSD iteration's
/// [`Context`](crate::ccsd::iteration::Context) reads them.
pub struct Context<'a> {
    /// The dimensions.
    pub cut: Cut,
    /// The five phases cut from the grant.
    pub phases: Phases,
    /// Every orbital's energy, frozen ones first.
    pub eps: &'a [f64],
    /// The MO store's blocks, `[oo, vo, vv]`.
    pub store: [&'a [f64]; 3],
}

impl Context<'_> {
    /// On every GPU, with λ up from the host past the first turn on
    /// another GPU than gpu0: Λ2's ladder, gpu0's share straight into
    /// g's buffer, the Λ phase's rows, kept on gpu0 and down from every
    /// other GPU, and the density phase's ladder part; then on every GPU
    /// Λ1's shares. The host's g1 and gpu0's
    /// `g = t̄^lad + Ŝ^Λ + P Ŝ^Λ` are the turn's last stage, [`sum`](Context::sum),
    /// which `iterate` runs after this.
    #[expect(
        clippy::too_many_lines,
        reason = "one turn's order of uploads, phases and downloads, which the overlaps between them rest on"
    )]
    pub(crate) fn turn(
        &self,
        (gpus, rings): (&mut [&mut GpuResources], &[&ForkStream]),
        on: &mut [OnGpu<'_>],
        zero: &mut Gpu0<'_>,
        work: &mut Work,
        first: bool,
        (l1, l2): (&[f64], &[f64]),
    ) -> Status {
        let (c, p, n) = (&self.cut, &self.phases, gpus.len());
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
        let dealt = p.ladder.deal(n, slices);
        let rows = p.density.deal_ladder(n, lad);
        // gpu0's ladder share lands in g's head.
        let mut lands = Some(part_mut(&mut zero.omega, 0, len2));
        let items: Vec<_> = (gpus.iter_mut().map(|g| &mut **g))
            .zip(rings)
            .zip(on.iter_mut())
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
        fan_out(items, |(((gpu, ring), on), (mut tasks, mut rows), to)| {
            let k = gpu.gpu();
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
            let share = (k, n);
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
        let dealt = p.density.deal_lambda(n, g1);
        let items: Vec<_> = (gpus.iter_mut().map(|g| &mut **g))
            .zip(rings)
            .zip(on.iter_mut())
            .zip(dealt)
            .collect();
        fan_out(items, |(((gpu, ring), on), mut tasks)| {
            let k = gpu.gpu();
            let stage = scope!("lambda1");
            let (t2, t1) = (part(&on.amps, 0, len2), part(&on.amps, len2, ov));
            let (l2d, l1d) = (part(&on.lam, 0, len2), part(&on.lam, len2, ov));
            let (staging, landing) = (p.density).run_lambda_share(
                (k, n),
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

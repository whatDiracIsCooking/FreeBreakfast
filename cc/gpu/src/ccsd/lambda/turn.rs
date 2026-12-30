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
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{DeviceSlice, ForkStream, GpuResources, PartMut, part, part_mut};
use fb_core_gpu::flow::fan_out;
use fb_core_gpu::{scope, turn_read};
use fb_recipes::diis::Diis;

use super::cut::{Gpu0, OnGpu, Phases, Work};
use crate::ccsd::Vv;
use crate::ccsd::iteration::{Cut, everywhere, home, up_at};

/// gpu0, where the sum and the update run.
pub(super) const GPU0: usize = 0;

/// λ on the host for a turn's upload to every GPU but gpu0, which the first
/// turn does not make.
struct Multipliers<'a> {
    /// Whether the turn is the iteration's first, λ then `t` on every GPU.
    first: bool,
    /// λ1, `o × v`.
    l1: &'a [f64],
    /// λ2, `o × o × v × v`.
    l2: &'a [f64],
}

/// One GPU's place in a turn: its guard, its ring stream and the GPUs the
/// turn is dealt over.
struct Share<'a> {
    gpu: &'a GpuResources,
    ring: &'a ForkStream,
    n: usize,
}

impl Share<'_> {
    /// The share as a phase takes it: this GPU of the `n`.
    fn pair(&self) -> (usize, usize) {
        (self.gpu.gpu(), self.n)
    }
}

/// What one GPU's phases of a turn write on the host and on gpu0.
struct Dealt<'a, 'd> {
    /// The ladder's slices of this GPU's tasks.
    tasks: Vec<&'a mut [f64]>,
    /// The density phase's ladder rows of this GPU's tasks.
    rows: Vec<&'a mut [f64]>,
    /// g's head, where gpu0's ladder share lands.
    to: Option<PartMut<'d, f64>>,
}

/// `F̃_ov`'s index among the blocks of `up` ([`up_at`]).
const UP_F_OV: usize = 0;
/// `F′_oo`'s index among the blocks of `up`.
const UP_F_OO: usize = 2;
/// `F′_vv`'s index among the blocks of `up`.
const UP_F_VV: usize = 3;
/// `B̃_oo`'s index among the blocks of `up`.
const UP_OO: usize = 4;
/// `B̃_vo`'s index among the blocks of `up`.
const UP_VO: usize = 5;
/// `B_ov`'s index among the blocks of `up`.
const UP_OV: usize = 7;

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
    pub(crate) fn turn(
        &self,
        (gpus, rings): (&mut [&mut GpuResources], &[&ForkStream]),
        on: &mut [OnGpu<'_>],
        zero: &mut Gpu0<'_>,
        work: &mut Work,
        first: bool,
        (l1, l2): (&[f64], &[f64]),
    ) -> Status {
        let (p, n) = (&self.phases, gpus.len());
        let lambda = Multipliers { first, l1, l2 };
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
        let mut lands = Some(part_mut(&mut zero.omega, 0, self.cut.l2()));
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
        fan_out(items, |(((gpu, ring), on), (tasks, rows), to)| {
            let share = Share { gpu, ring, n };
            let dealt = Dealt { tasks, rows, to };
            self.rows_on(&share, on, &lambda, vv, exchanged, dealt)
        })?;
        self.lambda1(gpus, rings, on, lad, h, g1)
    }

    /// One GPU's phases of a turn, in order: λ up on another GPU than gpu0
    /// past the first turn, Λ2's ladder, the Λ phase's rows and the density
    /// phase's ladder part, then on another GPU than gpu0 the rows down, read
    /// with λ's upload.
    fn rows_on(
        &self,
        share: &Share<'_>,
        on: &mut OnGpu<'_>,
        lambda: &Multipliers<'_>,
        vv: &[f64],
        exchanged: &[f64],
        dealt: Dealt<'_, '_>,
    ) -> Status {
        let (gpu, len2) = (share.gpu, self.cut.l2());
        let Dealt {
            mut tasks,
            mut rows,
            to,
        } = dealt;
        let k = gpu.gpu();
        let lambda = if k > GPU0 && !lambda.first {
            let mut h = home(&mut on.h_amps)?;
            h[..len2].copy_from_slice(lambda.l2);
            h[len2..].copy_from_slice(lambda.l1);
            Some(gpu.stream().upload(&mut on.lam, h)?)
        } else {
            None
        };
        let staging = home(&mut on.h_stage)?;
        let staging = self.ladder_on(share, on, staging, exchanged, &mut tasks, to)?;
        let staging = self.lambda_on(share, on, staging, vv)?;
        self.density_on(share, on, staging, vv, &mut rows)?;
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
    }

    /// Λ2's ladder on one GPU over `exchanged`, `B̃_vv` with its virtual
    /// indices exchanged: its share into `to` on gpu0, into `tasks` through
    /// the landing elsewhere; the staging back.
    fn ladder_on<'l>(
        &self,
        share: &Share<'_>,
        on: &mut OnGpu<'l>,
        staging: PinnedScratch<'l, f64>,
        exchanged: &[f64],
        tasks: &mut Vec<&mut [f64]>,
        to: Option<PartMut<'_, f64>>,
    ) -> Result<PinnedScratch<'l, f64>> {
        let (gpu, ring, p) = (share.gpu, share.ring, &self.phases);
        let l2d = part(&on.lam, 0, self.cut.l2());
        let stage = scope!("ladder");
        let vv_x = Vv::Host(exchanged);
        let staging = if let Some(mut omega) = to {
            (p.ladder).run_share_into(
                share.pair(),
                gpu,
                ring,
                staging,
                vv_x,
                &l2d,
                &mut on.phases,
                &mut omega,
            )?
        } else {
            let (staging, landing) = (p.ladder).run_share(
                share.pair(),
                gpu,
                ring,
                staging,
                home(&mut on.h_land)?,
                vv_x,
                &l2d,
                &mut on.phases,
                tasks,
            )?;
            on.h_land = Some(landing);
            staging
        };
        stage.end([gpu.stream(), ring.stream()])?;
        Ok(staging)
    }

    /// The Λ phase's rows on one GPU, over `vv`, `B̃_vv`'s host slab, into
    /// the GPU's result; the staging back.
    fn lambda_on<'l>(
        &self,
        share: &Share<'_>,
        on: &mut OnGpu<'l>,
        staging: PinnedScratch<'l, f64>,
        vv: &[f64],
    ) -> Result<PinnedScratch<'l, f64>> {
        let (gpu, ring, p) = (share.gpu, share.ring, &self.phases);
        let (len2, ov, at) = (self.cut.l2(), self.cut.o * self.cut.v, up_at(&self.cut));
        let t2 = part(&on.amps, 0, len2);
        let (l2d, l1d) = (part(&on.lam, 0, len2), part(&on.lam, len2, ov));
        let stage = scope!("lambda");
        let block = |i: usize| part(&on.up, at[i].0, at[i].1);
        let staging = (p.lambda).run_share(
            share.pair(),
            gpu,
            ring,
            staging,
            vv,
            (&t2, &on.u),
            (&l1d, &l2d),
            (&on.g, &block(UP_OO), &block(UP_OV), &block(UP_VO)),
            (&block(UP_F_OV), &block(UP_F_OO), &block(UP_F_VV)),
            &mut on.phases,
            &mut on.out,
        )?;
        stage.end([gpu.stream(), ring.stream()])?;
        Ok(staging)
    }

    /// The density phase's ladder part of Γ̃3 on one GPU into `rows`, its
    /// staging and landing then home.
    fn density_on<'l>(
        &self,
        share: &Share<'_>,
        on: &mut OnGpu<'l>,
        staging: PinnedScratch<'l, f64>,
        vv: &[f64],
        rows: &mut Vec<&mut [f64]>,
    ) -> Status {
        let (gpu, ring, p) = (share.gpu, share.ring, &self.phases);
        let len2 = self.cut.l2();
        let (t2, l2d) = (part(&on.amps, 0, len2), part(&on.lam, 0, len2));
        let stage = scope!("density");
        let (staging, landing) = (p.density).run_ladder_share(
            share.pair(),
            gpu,
            ring,
            staging,
            home(&mut on.h_land)?,
            vv,
            &t2,
            &l2d,
            &mut on.phases,
            rows,
        )?;
        (on.h_stage, on.h_land) = (Some(staging), Some(landing));
        stage.end([gpu.stream(), ring.stream()])
    }

    /// Λ1's residual by aux batch on every GPU, over the density's ladder
    /// part `lad` and h in the orbitals `h`, each batch's g1 share into `g1`.
    fn lambda1(
        &self,
        gpus: &mut [&mut GpuResources],
        rings: &[&ForkStream],
        on: &mut [OnGpu<'_>],
        lad: &[f64],
        h: &[f64],
        g1: &mut [f64],
    ) -> Status {
        let (c, p, n) = (&self.cut, &self.phases, gpus.len());
        let (len2, ov) = (c.l2(), c.o * c.v);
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

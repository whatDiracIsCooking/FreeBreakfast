//! Holds the closed-shell DF-CCSD iteration (`docs/ccsd.md`, "The phases", a
//! turn).
//!
//! A turn is the dress phase at the turn's `t1` on every GPU, F̃ and `F′ = F̃
//! ∓ Φ` on the host, the ladder and residual phases on every GPU, their
//! slices summed on gpu0 by index, and there the Jacobi update, DIIS over
//! `[t2, t1]`, `u`, the energy and Φ; the amplitudes then up to every other
//! GPU at the next turn's start. The start is the dress phase at `t1 = 0` and
//! the MP2 amplitudes on every GPU, their energy and Φ on gpu0 ([`iterate`]).
//!
//! Its cut and layout are beside it: [`Cut`], the dimensions, and
//! [`Phases`], the three phases cut from one grant; [`tenants`], the one
//! layout of each GPU's scratch a caller's budget declares and its lease
//! carves ([`carve`], [`carve_gpu0`]); [`Work`], the turn's host
//! buffers. The `ccsd` step of `fb-steps` declares them in its
//! `mem_budget`, carves its lease and calls [`iterate`]; the Λ iteration
//! and the EOM solve read [`home`], [`up_at`] and [`fill_fock`].
//!
//! **The host waits** are the page's: each other GPU's slices and
//! residual rows down before they go up to gpu0, and those copies up
//! before their pinned ends are reused, and gpu0's turn down before the
//! next turn reads its amplitudes, each one read of joined copies after
//! the GPU's last enqueue (`fb_core_gpu::turn_read!`); the phases' rings
//! wait on their own copies inside them. On one GPU nothing of Ω crosses
//! the link. Its scopes are the `ccsd` step's (`fb-steps`'
//! `ccsd/scopes.rs` names them): `start`, a `turn` and its `update`.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, OP_N, OP_T, PartMut, Pending, blas_extent, part,
    part_mut, split_at_mut,
};
use fb_core_gpu::flow::{Scope, fan_out};
use fb_core_gpu::{scope, turn_read};
use fb_recipes::diis::{Diis, Spins};

mod buffers;
mod cut;
mod start;

use buffers::sum_on_gpu0;
pub use buffers::{Gpu0, OnGpu, Work, carve, carve_gpu0, energy_and_phi, fill_fock, home, up_at};
pub(crate) use buffers::{UP_F_OO, UP_F_OV, UP_F_VO, UP_F_VV, UP_OO, UP_OV, UP_VO, b_vv, h_mo};
pub use cut::{Cut, DENSITY_BATCH, Phases, RESIDUAL_BLOCK, Tenants, tenants};

use crate::ccsd::residual::Operands;
use crate::ccsd::{self, Carved, Gpus, Pinned, Vector};

/// gpu0, where the update runs.
const GPU0: usize = 0;

/// The iteration's stopping rule and its DIIS ring (`[ccsd]`'s keys of
/// those names).
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// The bar on the last turn's `|ΔE|`, hartree.
    pub energy_tolerance: f64,
    /// The bar on the last update's 2-norm over `[t1, t2]`.
    pub amplitude_tolerance: f64,
    /// The turns before the iteration is an error.
    pub max_iterations: usize,
    /// The DIIS ring's pairs, as [`tenants`] laid it out.
    pub diis_space: usize,
}

/// What a converged iteration found beside its amplitudes.
#[derive(Clone, Copy, Debug)]
pub struct Converged {
    /// The start's correlation energy, the DF-MP2 one over the same fit.
    pub mp2: f64,
    /// The CCSD correlation energy.
    pub correlation: f64,
    /// The turns it took.
    pub iterations: usize,
    /// The last turn's `|ΔE|`.
    pub energy_change: f64,
    /// The last update's 2-norm over `[t1, t2]`.
    pub update_norm: f64,
}

/// Runs the iteration at `ctx` into `t`: the start, then turns
/// until `|ΔE|` and `‖Δt‖` are under `options`' tolerances.
///
/// `gpus` are every GPU's guard and ring stream, gpu0 first, `carved.on`
/// their tenants ([`carve`]) and `carved.zero` gpu0's update's
/// ([`carve_gpu0`]), all of one [`tenants`] layout at `ctx`'s cut and phases
/// and `options.diis_space`; `work` the turn's host buffers
/// ([`Work::budget`]).
///
/// # Errors
/// A phase's, a copy's or the update's failure; `Numerical` at
/// `max_iterations`, naming the last two.
#[debug_requires(!gpus.guards.is_empty(), "the iteration runs on a device")]
#[debug_requires(eq!(gpus.rings.len(), gpus.guards.len()), "a ring stream a GPU")]
#[debug_requires(eq!(carved.on.len(), gpus.guards.len()), "a GPU's tenants a GPU")]
pub fn iterate(
    ctx: &Context<'_>,
    gpus: Gpus<'_, '_>,
    carved: Carved<'_, OnGpu<'_>, Gpu0<'_>>,
    work: &mut Work,
    t: Vector<&mut [f64]>,
    options: &Options,
) -> Result<Converged> {
    let Gpus {
        guards: gpus,
        rings,
    } = gpus;
    let Carved { on, zero } = carved;
    let (t1, t2) = (t.singles, t.doubles);
    t1.fill(0.0);
    let stage = scope!("start");
    ctx.dress((&mut *gpus, rings), on, t1, work)?;
    let mp2 = ctx.start(gpus, on, zero, work)?;
    everywhere(stage, gpus, rings)?;
    let mut diis = Diis::new(options.diis_space);
    let (mut previous, mut last) = (mp2, (f64::NAN, f64::NAN));
    let mut ended = None;
    for iteration in 1..=options.max_iterations {
        let stage = scope!("turn");
        if iteration > 1 {
            ctx.dress((&mut *gpus, rings), on, t1, work)?;
        }
        let first = iteration == 1;
        let all = Gpus {
            guards: &mut *gpus,
            rings,
        };
        let carved = Carved {
            on: &mut *on,
            zero: &mut *zero,
        };
        let t = Vector {
            singles: &*t1,
            doubles: &*t2,
        };
        ctx.turn(all, carved, work, first, t)?;
        everywhere(stage, gpus, rings)?;
        let energy = ctx.update(gpus, on, zero, &mut diis, t1, t2)?;
        last = ((energy.0 - previous).abs(), energy.1);
        previous = energy.0;
        log::debug!(
            "step 'ccsd': iteration {iteration}: E_corr = {:.12}, |dE| = {:.2e}, |dt| = {:.2e}",
            energy.0,
            last.0,
            last.1
        );
        if last.0 < options.energy_tolerance && last.1 < options.amplitude_tolerance {
            ended = Some(iteration);
            break;
        }
    }
    let Some(iterations) = ended else {
        return Err(Error::numerical(format!(
            "ccsd: not converged in [ccsd] max_iterations = {}: the last |dE| = {:.3e} \
             (energy_tolerance {:.1e}) and |dt| = {:.3e} (amplitude_tolerance {:.1e})",
            options.max_iterations,
            last.0,
            options.energy_tolerance,
            last.1,
            options.amplitude_tolerance
        )));
    };
    Ok(Converged {
        mp2,
        correlation: previous,
        iterations,
        energy_change: last.0,
        update_norm: last.1,
    })
}

/// `stage` ended over every GPU's stream and ring: a stage of the
/// caller's thread whose work ran on all of them.
pub(crate) fn everywhere(
    stage: Scope,
    gpus: &[&mut GpuResources],
    rings: &[&ForkStream],
) -> Status {
    let streams = gpus.iter().map(|gpu| gpu.stream());
    stage.end(streams.chain(rings.iter().map(|ring| ring.stream())))
}

/// What every turn reads: the cut and its phases, every orbital's energy
/// and the MO store's three blocks, `(ij|Q)`, `(ai|Q)` and `(ab|Q)` as the
/// MO store step holds them.
pub struct Context<'a> {
    /// The dimensions.
    pub cut: Cut,
    /// The phases cut from the grant.
    pub phases: Phases,
    /// Every orbital's energy, frozen ones first.
    pub eps: &'a [f64],
    /// The MO store's blocks, `[oo, vo, vv]`.
    pub store: [&'a [f64]; 3],
}

/// What one GPU's share of a turn reads besides its tenants: the cut, its
/// phases and the deal, the last update's amplitudes and the turn's host
/// slabs.
struct Share<'a> {
    /// The dimensions.
    c: &'a Cut,
    /// The phases cut from the grant.
    p: &'a Phases,
    /// The GPUs the turn is dealt over.
    n: usize,
    /// Whether this is the first turn, whose amplitudes every GPU holds.
    first: bool,
    /// The singles.
    t1: &'a [f64],
    /// The doubles.
    t2: &'a [f64],
    /// `B̃_oo`.
    oo: &'a [f64],
    /// `B̃_vo`.
    vo: &'a [f64],
    /// `B̃_vv`'s host slab.
    vv: &'a [f64],
    /// F̃.
    fock: &'a [f64],
    /// Φ.
    phi: &'a [f64],
}

/// A pinned buffer's copy on its GPU's stream.
type Up<'s, 'l> = Pending<'s, PinnedScratch<'l, f64>>;

impl Share<'_> {
    /// Uploads the turn's F̃ blocks and slabs, and on another GPU than gpu0
    /// past the first turn the amplitudes, whose `u` it forms; the copies
    /// are returned unread.
    fn upload<'s, 'l>(
        &self,
        gpu: &'s GpuResources,
        on: &mut OnGpu<'l>,
    ) -> Result<(Up<'s, 'l>, Option<Up<'s, 'l>>)> {
        let (c, p, l2) = (self.c, self.p, self.c.l2());
        let (at, turn_len) = (up_at(c), c.up_lens().0);
        let stage = scope!("upload");
        let mut h = home(&mut on.h_up)?;
        fill_fock(c, self.fock, self.phi, &mut h);
        h[at[4].0..][..at[4].1].copy_from_slice(self.oo);
        h[at[5].0..][..at[5].1].copy_from_slice(self.vo);
        let up = gpu
            .stream()
            .upload(&mut part_mut(&mut on.up, 0, turn_len), h)?;
        let amps = if gpu.gpu() > GPU0 && !self.first {
            let mut h = home(&mut on.h_amps)?;
            h[..l2].copy_from_slice(self.t2);
            h[l2..].copy_from_slice(self.t1);
            let copy = gpu.stream().upload(&mut on.amps, h)?;
            p.residual.form_u(gpu, &part(&on.amps, 0, l2), &mut on.u)?;
            Some(copy)
        } else {
            None
        };
        stage.end([gpu.stream()])?;
        Ok((up, amps))
    }

    /// Runs the GPU's ladder share: into `to`, Ω's head on gpu0, or down
    /// into `tasks`.
    fn ladder(
        &self,
        gpu: &GpuResources,
        ring: &ForkStream,
        on: &mut OnGpu<'_>,
        tasks: &mut [&mut [f64]],
        to: Option<PartMut<'_, f64>>,
    ) -> Status {
        let (p, k, n) = (self.p, gpu.gpu(), self.n);
        let stage = scope!("ladder");
        let x = part(&on.amps, 0, self.c.l2());
        let b_vv = b_vv(p.held, &on.vv, self.vv);
        let staging = home(&mut on.h_ladder)?;
        let share = ccsd::Share {
            k,
            n_gpus: n,
            gpu,
            ring,
        };
        on.h_ladder = Some(if let Some(mut omega) = to {
            (p.ladder).run_share_into(share, staging, b_vv, &x, &mut on.phases, &mut omega)?
        } else {
            let pinned = Pinned {
                staging,
                landing: home(&mut on.h_landing)?,
            };
            let Pinned { staging, landing } =
                (p.ladder).run_share(share, pinned, b_vv, &x, &mut on.phases, tasks)?;
            on.h_landing = Some(landing);
            staging
        });
        stage.end([gpu.stream(), ring.stream()])
    }

    /// Runs the GPU's residual share into its rows.
    fn residual(&self, gpu: &GpuResources, ring: &ForkStream, on: &mut OnGpu<'_>) -> Status {
        let (p, k, n) = (self.p, gpu.gpu(), self.n);
        let at = up_at(self.c);
        let x = part(&on.amps, 0, self.c.l2());
        let b_vv = b_vv(p.held, &on.vv, self.vv);
        let stage = scope!("residual");
        let block = |i: usize| part(&on.up, at[i].0, at[i].1);
        let share = ccsd::Share {
            k,
            n_gpus: n,
            gpu,
            ring,
        };
        let at = Operands {
            t2: x,
            u: part(&on.u, 0, on.u.len()),
            g: part(&on.g, 0, on.g.len()),
            oo: block(UP_OO),
            ov: block(UP_OV),
            vo: block(UP_VO),
            f_ov: block(UP_F_OV),
            f_vo: block(UP_F_VO),
            fp_oo: block(UP_F_OO),
            fp_vv: block(UP_F_VV),
        };
        let staging = home(&mut on.h_residual)?;
        let staging =
            (p.residual).run_share(share, staging, b_vv, &at, &mut on.phases, &mut on.out)?;
        on.h_residual = Some(staging);
        stage.end([gpu.stream(), ring.stream()])
    }

    /// Reads the turn's copies `up` and `amps`, and on another GPU than
    /// gpu0 brings its rows down: gpu0's stay where Ω is summed.
    fn download<'l>(
        &self,
        gpu: &GpuResources,
        on: &mut OnGpu<'l>,
        up: Up<'_, 'l>,
        amps: Option<Up<'_, 'l>>,
    ) -> Status {
        // gpu0's rows stay where Ω is summed; the rest come down.
        let stage = scope!("download");
        let h_up = if gpu.gpu() == GPU0 {
            turn_read!(up)?
        } else {
            let down = gpu
                .stream()
                .download(home(&mut on.h_out)?, &on.out)?
                .join(up)?;
            let (h_out, h_up) = match amps {
                Some(copy) => {
                    let (read, h_amps) = turn_read!(down.join(copy)?)?;
                    on.h_amps = Some(h_amps);
                    read
                }
                None => turn_read!(down)?,
            };
            on.h_out = Some(h_out);
            h_up
        };
        on.h_up = Some(h_up);
        stage.end([gpu.stream()])
    }
}

impl Context<'_> {
    /// The ladder and residual phases on every GPU, each with the turn's
    /// F̃ blocks and slabs up first, and on another GPU than gpu0 past the
    /// first turn the last update's amplitudes and their `u`; gpu0's
    /// ladder share straight into Ω's buffer and its residual rows kept,
    /// every other GPU's slices and rows down; then on gpu0 the other
    /// GPUs' slices and rows up and placed, and Ω summed there. `gpus`
    /// are every GPU's guard and ring stream, gpu0 first, `carved.on`
    /// their tenants and `carved.zero` gpu0's, whose Ω the turn leaves
    /// summed; `first` the first turn, whose amplitudes `t` every GPU holds
    /// from the start.
    ///
    /// # Errors
    /// A phase's or a copy's failure.
    pub fn turn(
        &self,
        gpus: Gpus<'_, '_>,
        carved: Carved<'_, OnGpu<'_>, Gpu0<'_>>,
        work: &mut Work,
        first: bool,
        t: Vector<&[f64]>,
    ) -> Status {
        let Gpus {
            guards: gpus,
            rings,
        } = gpus;
        let Carved { on, zero } = carved;
        let (t1, t2) = (t.singles, t.doubles);
        let (c, p, n) = (&self.cut, &self.phases, gpus.len());
        let l2 = c.l2();
        let Gpu0 {
            omega,
            star,
            h_scalars,
            ..
        } = zero;
        let phi = &h_scalars
            .as_deref()
            .ok_or_else(|| Error::config("the ccsd step's scalars are held by a copy"))?[2..];
        let Work {
            oo,
            vo,
            vv,
            fock,
            slices,
            ..
        } = work;
        let share = Share {
            c,
            p,
            n,
            first,
            t1,
            t2,
            oo,
            vo,
            vv,
            fock,
            phi,
        };
        let dealt = p.ladder.deal(n, slices);
        // gpu0's ladder share lands in Ω's head.
        let mut lands = Some(part_mut(omega, 0, l2));
        let items: Vec<_> = (gpus.iter_mut().map(|g| &mut **g))
            .zip(rings)
            .zip(on.iter_mut())
            .zip(dealt)
            .map(|(item, tasks)| {
                let to = if item.0.0.gpu() == GPU0 {
                    lands.take()
                } else {
                    None
                };
                (item, tasks, to)
            })
            .collect();
        fan_out(items, |(((gpu, ring), on), mut tasks, to)| {
            let gpu = &*gpu;
            let (up, amps) = share.upload(gpu, on)?;
            share.ladder(gpu, ring, on, &mut tasks, to)?;
            share.residual(gpu, ring, on)?;
            share.download(gpu, on, up, amps)
        })?;
        let stage = scope!("sum");
        let gpu = &*gpus[GPU0];
        sum_on_gpu0(gpu, (c, p), n, on, (omega, star), slices)?;
        stage.end([gpu.stream()])
    }

    /// On gpu0, from the turn's Ω: the Jacobi update, `‖Δt‖²`,
    /// DIIS over `[t2, t1]`, `u`, the energy and Φ; the scalars, the
    /// amplitudes and the ring's flag read into `t1` and `t2`, the ring
    /// restarted at the update's scale where its subspace was singular.
    /// The energy and `‖Δt‖`.
    fn update(
        &self,
        gpus: &mut [&mut GpuResources],
        on: &mut [OnGpu<'_>],
        zero: &mut Gpu0<'_>,
        diis: &mut Diis,
        t1: &mut [f64],
        t2: &mut [f64],
    ) -> Result<(f64, f64)> {
        let (c, p) = (&self.cut, &self.phases);
        let (o, v, l2, column) = (c.o, c.v, c.l2(), c.column());
        let ci = blas_extent("column", column)?;
        let _update = scope!("update");
        let gpu = &*gpus[GPU0];
        let on = &mut on[GPU0];
        let stage = scope!("jacobi");
        {
            let (mut t2d, mut t1d) = split_at_mut(&mut on.amps, l2);
            let e = up_at(c)[6].0;
            let (e_occ, e_vir) = (part(&on.up, e, o), part(&on.up, e + o, v));
            (p.residual).update(gpu, &e_occ, &e_vir, &mut zero.omega, &mut t1d, &mut t2d)?;
        }
        let norm = &mut part_mut(&mut zero.scalars, 1, 1);
        gpu.gemm(
            OP_T,
            OP_N,
            1,
            1,
            ci,
            1.0,
            &zero.omega,
            ci,
            &zero.omega,
            ci,
            0.0,
            norm,
            1,
        )?;
        stage.end([gpu.stream()])?;
        let stage = scope!("diis");
        let turn = diis.advance();
        let spins = Spins::Closed(&on.amps);
        let energy = part(&zero.scalars, 0, 1);
        (zero.ring).extrapolate(
            gpu,
            column,
            turn,
            (&on.amps, &zero.omega),
            (spins, &energy),
            &mut zero.star,
        )?;
        gpu.stream().copy_device(&mut on.amps, &zero.star)?;
        stage.end([gpu.stream()])?;
        let stage = scope!("energy");
        p.residual.form_u(gpu, &part(&on.amps, 0, l2), &mut on.u)?;
        energy_and_phi(gpu, (c, p), on, zero)?;
        stage.end([gpu.stream()])?;
        let stage = scope!("download");
        let scalars = gpu
            .stream()
            .download(home(&mut zero.h_scalars)?, &zero.scalars)?;
        let amps = gpu.stream().download(home(&mut on.h_amps)?, &on.amps)?;
        let flag = gpu
            .stream()
            .download(home(&mut zero.h_singular)?, &zero.ring.singular)?;
        let ((h_scalars, h_amps), h_flag) = turn_read!(scalars.join(amps)?.join(flag)?)?;
        stage.end([gpu.stream()])?;
        t2.copy_from_slice(&h_amps[..l2]);
        t1.copy_from_slice(&h_amps[l2..]);
        let found = (h_scalars[0], h_scalars[1].max(0.0).sqrt());
        if h_flag[0] != 0 && found.1 > 0.0 {
            // The solve's pivot test is absolute and the Gram is squares
            // of the updates: restart at the update's scale, as the SCF's
            // ring does.
            log::info!("step 'ccsd': the DIIS subspace is singular; restarting it");
            diis.reset(1.0 / found.1);
        }
        (zero.h_scalars, zero.h_singular) = (Some(h_scalars), Some(h_flag));
        on.h_amps = Some(h_amps);
        Ok(found)
    }
}

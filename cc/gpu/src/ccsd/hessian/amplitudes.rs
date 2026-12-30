//! Holds the first-order amplitudes' solve, `A t^x = −ξ^x` for a batch of
//! columns (`docs/ccsd_hessian.md`, "The first-order quantities", "What it
//! holds").
//!
//! A is EOM's right sigma ([`Sigma`], `docs/eom_ccsd.md`, "The right sigma")
//! at the converged amplitudes, started once by the caller for every batch,
//! and each column in turn is the amplitudes' Jacobi step with Ω replaced by
//! `A t^x + ξ^x`, with `fb-recipes`' DIIS ring on gpu0 over `[t2^x, t1^x]`
//! ([`solve`]).
//!
//! **A column's turn**, on gpu0 but the sigma: the residual `r = A t^x +
//! ξ^x`, at the first turn `t^x = 0` and `r = ξ^x`, with no sigma, so the
//! first step is the start `t^x = −ξ^x / D`; the Jacobi update `t^x −= r
//! / D` ([`ResidualPhase::update`]), D the amplitudes' denominators; DIIS
//! over t^x and the update; and the update and the ring's flag down, the
//! one host wait a turn beside the sigma's own. The column stops when the
//! update's largest element is under the tolerance, as Λ does, and t^x
//! comes down.
//!
//! **Its layout** is EOM's sigma's ([`tenants`], cut from the grant by
//! [`phases`]) with this solve's tenants on gpu0 after it ([`layout`]):
//! t^x, ξ^x, the residual, the extrapolation, the orbital energies and
//! the ring, and their pinned ends. Both sit within `[ccsd] mem_per_gpu`,
//! so the sigma is cut from the limit less gpu0's tenants ([`least`]).

#![forbid(unsafe_code)]

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{DeviceScratch, Layout as Spans, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{ForkStream, GpuResources, part, split_at_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_recipes::diis::{Diis, DiisRing, Spins};
use fb_recipes::einsum::{Block, permute};

use crate::ccsd::iteration::{Cut, home};
use crate::ccsd::residual::ResidualPhase;
use crate::eom::solve::{Context, Phases, Sigma, Tenants, tenants};

/// gpu0, where the columns are solved.
const GPU0: usize = 0;

/// The solve's stopping rule (`[ccsd_hessian_amplitudes]`' `tolerance`
/// and `max_iterations`), and the caller's index of its first column.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// The bar on a column's last update's largest element.
    pub tolerance: f64,
    /// A column's turns before the solve is an error.
    pub max_iterations: usize,
    /// The caller's index of `xi`'s first column, which the DIIS log line
    /// and the error name a column by: a coordinate's for the step.
    pub first: usize,
}

/// What a converged batch found beside its columns.
#[derive(Clone, Copy, Debug)]
pub struct Converged {
    /// The most turns any column took.
    pub iterations: usize,
    /// The largest of the columns' last updates' largest elements.
    pub update: f64,
}

/// The device bytes of gpu0's tenants past the sigma's common ones: EOM's
/// own on gpu0, its sum's landing (a column) and Φᴿ (`v² + o²`), then
/// this solve's ([`layout`]), from a 64-byte boundary.
fn gpu0_bytes(cut: &Cut, space: usize) -> u64 {
    let mut l = Spans::new();
    let _ = l.span::<f64>(cut.column());
    let _ = l.span::<f64>(cut.v * cut.v + cut.o * cut.o);
    let _ = device_spans(cut, space, &mut l);
    l.bytes() as u64
}

/// The fewest bytes of each GPU the solve runs at with a DIIS ring of
/// `space` pairs: the sigma's least ([`Phases::least`]), at a 64-byte
/// boundary, and gpu0's tenants beside it.
#[must_use]
pub fn least(cut: &Cut, space: usize) -> u64 {
    (Phases::least(cut).next_multiple_of(64)).saturating_add(gpu0_bytes(cut, space))
}

/// The sigma's phases within `limit` bytes of each GPU with a DIIS ring of
/// `space` pairs: [`Phases::new`] at the limit less gpu0's tenants, at a
/// 64-byte boundary, so gpu0's whole layout is within the limit.
///
/// # Errors
/// `InvalidConfig` for a limit under [`least`], naming `[ccsd]
/// mem_per_gpu`, the limit and the least.
pub fn phases(cut: &Cut, limit: u64, space: usize) -> Result<Phases> {
    let least = least(cut, space);
    if limit < least {
        return Err(Error::config(format!(
            "[ccsd] mem_per_gpu = {limit}: the first-order amplitudes' solve takes at least \
             {least} bytes of each GPU, the EOM-CCSD right sigma's least and gpu0's column, \
             residual and DIIS ring of {space} pairs"
        )));
    }
    let grant = (limit - gpu0_bytes(cut, space)) / 64 * 64;
    Phases::new(cut, grant)
}

/// This solve's device spans on gpu0, into `l`: t^x, ξ^x, the residual,
/// the extrapolation, the active orbital energies, and the ring's
/// iterates, residuals, Gram, coefficients and flag.
fn device_spans(cut: &Cut, space: usize, l: &mut Spans) -> Device {
    let column = cut.column();
    Device {
        t: l.span(column),
        xi: l.span(column),
        r: l.span(column),
        star: l.span(column),
        eps: l.span(cut.o + cut.v),
        iterates: l.span(space * column),
        residuals: l.span(space * column),
        gram: l.span(space * space),
        coefficients: l.span(space),
        singular: l.span(1),
    }
}

/// This solve's device spans on gpu0 ([`device_spans`]).
struct Device {
    t: Span<f64>,
    xi: Span<f64>,
    r: Span<f64>,
    star: Span<f64>,
    eps: Span<f64>,
    iterates: Span<f64>,
    residuals: Span<f64>,
    gram: Span<f64>,
    coefficients: Span<f64>,
    singular: Span<i32>,
}

/// Holds the layout of the solve's scratch.
///
/// It covers the sigma's tenants ([`Tenants`], its `device` and `pinned`
/// layouts holding gpu0's whole), this solve's on gpu0 after them, and their
/// pinned ends: a column's, the update's and the ring's flag.
pub struct Layout {
    /// The sigma's tenants, this solve's after them.
    pub tenants: Tenants,
    device: Device,
    staging: Span<f64>,
    step: Span<f64>,
    flag: Span<i32>,
    space: usize,
}

/// The layout at `cut`, the sigma's phases `p` and a DIIS ring of `space`
/// pairs.
#[must_use]
pub fn layout(cut: &Cut, p: &Phases, space: usize) -> Layout {
    let mut t = tenants(cut, p);
    let device = device_spans(cut, space, &mut t.device);
    let column = cut.column();
    let staging = t.pinned.span(column);
    let step = t.pinned.span(column);
    let flag = t.pinned.span(1);
    Layout {
        tenants: t,
        device,
        staging,
        step,
        flag,
        space,
    }
}

impl Layout {
    /// This solve's tenants on gpu0, carved from `scratch`; the sigma's are
    /// [`Tenants::carve`]'s and [`Tenants::carve_gpu0`]'s, from [`tenants`]
    /// at the same cut and phases.
    #[must_use]
    pub fn carve<'l>(self, scratch: &'l Lease<'_>) -> Solver<'l> {
        let d = self.device;
        Solver {
            t: scratch.device(GPU0, d.t),
            xi: scratch.device(GPU0, d.xi),
            r: scratch.device(GPU0, d.r),
            star: scratch.device(GPU0, d.star),
            eps: scratch.device(GPU0, d.eps),
            ring: DiisRing {
                iterates: scratch.device(GPU0, d.iterates),
                residuals: scratch.device(GPU0, d.residuals),
                gram: scratch.device(GPU0, d.gram),
                coefficients: scratch.device(GPU0, d.coefficients),
                singular: scratch.device(GPU0, d.singular),
                energy: None,
            },
            staging: Some(scratch.pinned(GPU0, self.staging)),
            step: Some(scratch.pinned(GPU0, self.step)),
            flag: Some(scratch.pinned(GPU0, self.flag)),
            space: self.space,
        }
    }
}

/// This solve's tenants on gpu0, carved once ([`Layout::carve`]).
pub struct Solver<'l> {
    t: DeviceScratch<'l, f64>,
    xi: DeviceScratch<'l, f64>,
    r: DeviceScratch<'l, f64>,
    star: DeviceScratch<'l, f64>,
    eps: DeviceScratch<'l, f64>,
    ring: DiisRing<'l>,
    staging: Option<PinnedScratch<'l, f64>>,
    step: Option<PinnedScratch<'l, f64>>,
    flag: Option<PinnedScratch<'l, i32>>,
    space: usize,
}

/// What a column's solve reads beside the solver's tenants.
struct Column<'a> {
    /// The dimensions.
    cut: &'a Cut,
    /// The phase whose Jacobi update the solve takes.
    jacobi: &'a ResidualPhase,
    /// The stopping rule.
    options: &'a Options,
    /// The caller's index of the column.
    k: usize,
}

impl Solver<'_> {
    /// Uploads the active orbitals' energies to gpu0 and returns the phase
    /// whose Jacobi update the columns take.
    fn start(&mut self, ctx: &Context<'_>, held: &mut Held<'_>) -> Result<ResidualPhase> {
        let cut = ctx.cut;
        let (f, o, v) = (cut.f, cut.o, cut.v);
        let stage = scope!("start");
        // The Jacobi update reads the orbital counts alone; any grant's cut
        // serves.
        let jacobi = ResidualPhase::new(cut.q, o, v, usize::MAX)?;
        let gpu = held.gpu(GPU0);
        let mut h = home(&mut self.staging)?;
        h[..o + v].copy_from_slice(&ctx.eps[f..f + o + v]);
        let up = gpu.stream().upload(&mut self.eps, h)?;
        self.staging = Some(turn_read!(up)?);
        stage.end([gpu.stream()])?;
        Ok(jacobi)
    }

    /// Solves the column `xi` into `t` and returns its turns and its last
    /// update's largest element.
    fn column(
        &mut self,
        turns: &Column<'_>,
        held: &mut Held<'_>,
        rings: &[&ForkStream],
        sigma: &mut Sigma<'_, '_>,
        xi: &[f64],
        t: &mut [f64],
    ) -> Result<(usize, f64)> {
        let (options, k, column) = (turns.options, turns.k, turns.cut.column());
        let stage = scope!("column");
        {
            let gpu = held.gpu(GPU0);
            let mut h = home(&mut self.staging)?;
            h.copy_from_slice(xi);
            let up = gpu.stream().upload(&mut self.xi, h)?;
            gpu.stream().zero(&mut self.t)?;
            self.staging = Some(turn_read!(up)?);
        }
        let mut diis = Diis::new(self.space);
        let mut last = f64::NAN;
        let mut ended = None;
        for iteration in 1..=options.max_iterations {
            // r = A t^x + ξ^x; at t^x = 0, ξ^x.
            if iteration > 1 {
                sigma.apply(held, rings, &self.t, &mut self.r)?;
            }
            let largest = self.update(turns, held.gpu(GPU0), iteration, &mut diis)?;
            last = largest;
            if largest < options.tolerance {
                ended = Some(iteration);
                break;
            }
        }
        let Some(iterations) = ended else {
            return Err(Error::max_iterations_exceeded(format!(
                "ccsd_hessian_amplitudes: column {k} not converged in [ccsd_hessian_amplitudes] \
                 max_iterations = {}: the last update's largest element is {last:.3e} \
                 (tolerance {:.1e})",
                options.max_iterations, options.tolerance
            )));
        };
        let gpu = held.gpu(GPU0);
        let down = gpu.stream().download(home(&mut self.staging)?, &self.t)?;
        let h = turn_read!(down)?;
        t.copy_from_slice(&h[..column]);
        self.staging = Some(h);
        stage.end([gpu.stream()])?;
        Ok((iterations, last))
    }

    /// Takes one turn's update on gpu0 from the sigma in `r`: the residual,
    /// the Jacobi update and the DIIS step; returns the update's largest
    /// element's magnitude.
    fn update(
        &mut self,
        turns: &Column<'_>,
        gpu: &GpuResources,
        iteration: usize,
        diis: &mut Diis,
    ) -> Result<f64> {
        let (o, v, l2, column) = (turns.cut.o, turns.cut.v, turns.cut.l2(), turns.cut.column());
        let k = turns.k;
        let whole = Block::whole(&[column]);
        let _update = scope!("update");
        if iteration > 1 {
            permute(gpu, 1.0, (&self.xi, &whole), 1.0, (&mut self.r, &whole))?;
        } else {
            gpu.stream().copy_device(&mut self.r, &self.xi)?;
        }
        {
            let (mut t2, mut t1) = split_at_mut(&mut self.t, l2);
            let (e_occ, e_vir) = (part(&self.eps, 0, o), part(&self.eps, o, v));
            (turns.jacobi).update(gpu, &e_occ, &e_vir, &mut self.r, &mut t1, &mut t2)?;
        }
        // The update, before the ring reads it.
        let down = gpu.stream().download(home(&mut self.step)?, &self.r)?;
        let turn = diis.advance();
        // The ring has no energy half, so the energy it is handed is
        // not read.
        let unread = part(&self.eps, 0, 1);
        self.ring.extrapolate(
            gpu,
            column,
            turn,
            (&self.t, &self.r),
            (Spins::Closed(&self.t), &unread),
            &mut self.star,
        )?;
        gpu.stream().copy_device(&mut self.t, &self.star)?;
        let singular = gpu
            .stream()
            .download(home(&mut self.flag)?, &self.ring.singular)?;
        let (h_step, h_flag) = turn_read!(down.join(singular)?)?;
        // The update's largest element's magnitude and its 2-norm.
        let largest = max_abs(&h_step);
        let norm = h_step.iter().map(|x| x * x).sum::<f64>().sqrt();
        if h_flag[0] != 0 && norm > 0.0 {
            // The solve's pivot test is absolute and the Gram is
            // squares of the updates: restart at the update's scale, as
            // the amplitudes' ring does.
            log::info!(
                "step 'ccsd_hessian_amplitudes': column {k}: the DIIS subspace is singular; \
                 restarting it"
            );
            diis.reset(1.0 / norm);
        }
        (self.step, self.flag) = (Some(h_step), Some(h_flag));
        log::debug!(
            "step 'ccsd_hessian_amplitudes': column {k}, iteration {iteration}: max |dt| = \
             {largest:.2e}, |dt| = {norm:.2e}"
        );
        Ok(largest)
    }
}

/// A batch of columns, each `[ξ2, ξ1]` in the amplitudes' `[t2, t1]`
/// layout, ξ2 with the pair symmetry.
#[derive(Debug)]
pub struct Batch<'a> {
    /// The right-hand sides ξ^x, a column after the other.
    pub xi: &'a [f64],
    /// The solutions t^x, each in its ξ^x's place.
    pub t: &'a mut [f64],
}

/// Solves each column of `batch.xi` in turn into the same column of
/// `batch.t`.
///
/// `ctx` is the converged amplitudes'. A column is solved by
/// `sigma`, started at `ctx` ([`Sigma::start`]), and `solver`, of one
/// [`layout`] at `ctx`'s cut and phases. `held` holds every GPU and `rings`
/// their ring streams, gpu0 first. One start serves every call, and the
/// columns' [`Sigma::xi`] between them.
///
/// # Errors
/// A phase's, a copy's or a DIIS step's failure; `MaxIterationsExceeded`
/// for a column past `options.max_iterations`, naming the column and its
/// last update's largest element.
#[debug_requires(!rings.is_empty(), "the solve runs on a device")]
#[debug_requires(
    eq!(batch.xi.len(), batch.t.len()) && eq!(batch.xi.len() % ctx.cut.column(), 0),
    "ξ and t are whole columns of o² v² + o v, as many of each"
)]
pub fn solve(
    ctx: &Context<'_>,
    held: &mut Held<'_>,
    rings: &[&ForkStream],
    sigma: &mut Sigma<'_, '_>,
    solver: &mut Solver<'_>,
    batch: Batch<'_>,
    options: &Options,
) -> Result<Converged> {
    let Batch { xi, t } = batch;
    let column = ctx.cut.column();
    let jacobi = solver.start(ctx, held)?;
    let mut found = Converged {
        iterations: 0,
        update: 0.0,
    };
    for (k, (xi, t)) in xi
        .chunks_exact(column)
        .zip(t.chunks_exact_mut(column))
        .enumerate()
    {
        let turns = Column {
            cut: &ctx.cut,
            jacobi: &jacobi,
            options,
            k: options.first + k,
        };
        let (iterations, last) = solver.column(&turns, held, rings, sigma, xi, t)?;
        found.iterations = found.iterations.max(iterations);
        found.update = found.update.max(last);
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use fb_core::error_handling::ErrorKind;

    use super::*;

    /// A limit a byte under the least is refused, naming `[ccsd]
    /// mem_per_gpu` and the least; at the least the sigma's tenants and
    /// gpu0's after them are within the limit.
    #[test]
    fn a_limit_under_the_least_is_refused_and_the_least_holds_gpu0s_whole() {
        let cut = Cut::extents(116, (1, 4, 19)).unwrap();
        let least = least(&cut, 8);
        let refused = phases(&cut, least - 1, 8).unwrap_err();
        assert_eq!(refused.kind, ErrorKind::InvalidConfig);
        let message = refused.to_string();
        assert!(message.contains("[ccsd] mem_per_gpu"), "{message}");
        assert!(message.contains(&least.to_string()), "{message}");
        for limit in [least, least + 4096, u64::MAX / 2] {
            let p = phases(&cut, limit, 8).unwrap();
            let gpu0 = layout(&cut, &p, 8).tenants.device.bytes() as u64;
            assert!(gpu0 <= limit, "{gpu0} bytes on gpu0 at {limit}");
        }
    }
}

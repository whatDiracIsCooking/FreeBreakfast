//! The copied loop of `amplitudes::solve`, its residual by sigmas of
//! either precision.
//!
//! [`Solver::column`], [`Solver::update`] and the tenants are
//! `cc/gpu/src/ccsd/hessian/amplitudes.rs`' `Solver::column`, `update` and
//! `device_spans`, and [`Solver::extrapolate`] is
//! `recipes/gpu/src/diis/ring.rs`' `DiisRing::extrapolate` and `Diis`'
//! cursor without the energy half, all at 38adbe8d9, as `ccsd_solves` has
//! them. The iterate, ξ, the update and DIIS are fp64 throughout.

use std::time::Instant;

use fb_cc::ccsd::iteration::{Cut, home};
use fb_cc::ccsd::residual::ResidualPhase;
use fb_cc::eom::solve::Sigma;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{ForkStream, GpuResources, OP_N, OP_T, part, part_mut, split_at_mut};
use fb_core_gpu::flow::Held;
use fb_recipes::axpy;
use fb_recipes::diis::diis_solve;

use crate::sigma::Right;

/// Where a solve's sigmas are fp32.
///
/// A is linear, so the residual at t is `r(t_ref) + A (t − t_ref)`, and an
/// fp32 sigma of the difference is off by fp32's rounding of the
/// difference, not of t. `t_ref` is 0 at first, where `r = ξ`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scheme {
    /// Every sigma fp64.
    Fp64,
    /// fp32 until the update is under the threshold or stalls, then fp64.
    Switch(f64),
    /// Iterative refinement: once under the threshold, `t_ref ← t` and its
    /// residual by one fp64 sigma, then fp32 sigmas of the difference, the
    /// DIIS subspace begun again.
    Refine(f64),
    /// [`Refine`](Scheme::Refine) with the DIIS subspace kept.
    Carry(f64),
}

/// A column's solve.
#[derive(Clone, Debug, Default)]
pub struct Solved {
    pub turns: usize,
    /// The sigmas, and their seconds to the device's end, fp32 and fp64.
    pub sigmas: [usize; 2],
    pub sigma_seconds: [f64; 2],
    pub seconds: f64,
    /// `max |r / D|` at each turn.
    pub updates: Vec<f64>,
    /// The turns whose DIIS system was singular.
    pub restarts: Vec<usize>,
}

pub struct Spans {
    vectors: [Span<f64>; 6],
    eps: Span<f64>,
    ring: [Span<f64>; 2],
    gram: Span<f64>,
    coefficients: Span<f64>,
    singular: Span<i32>,
    host: [Span<f64>; 2],
    flag: Span<i32>,
    space: usize,
}

/// The loop's tenants: the original's, then `t_ref` and its residual.
pub fn spans(cut: &Cut, space: usize, device: &mut Layout, pinned: &mut Layout) -> Spans {
    let column = cut.column();
    Spans {
        vectors: [(); 6].map(|()| device.span(column)),
        eps: device.span(cut.o + cut.v),
        ring: [(); 2].map(|()| device.span(space * column)),
        gram: device.span(space * space),
        coefficients: device.span(space),
        singular: device.span(1),
        host: [(); 2].map(|()| pinned.span(column)),
        flag: pinned.span(1),
        space,
    }
}

pub struct Solver<'l> {
    cut: Cut,
    t: DeviceScratch<'l, f64>,
    xi: DeviceScratch<'l, f64>,
    r: DeviceScratch<'l, f64>,
    star: DeviceScratch<'l, f64>,
    t_ref: DeviceScratch<'l, f64>,
    r_ref: DeviceScratch<'l, f64>,
    eps: DeviceScratch<'l, f64>,
    iterates: DeviceScratch<'l, f64>,
    residuals: DeviceScratch<'l, f64>,
    gram: DeviceScratch<'l, f64>,
    coefficients: DeviceScratch<'l, f64>,
    singular: DeviceScratch<'l, i32>,
    staging: Option<PinnedScratch<'l, f64>>,
    step: Option<PinnedScratch<'l, f64>>,
    flag: Option<PinnedScratch<'l, i32>>,
    space: usize,
    jacobi: ResidualPhase,
}

/// The ring's cursor, and the scale of the residuals it takes.
struct Cursor {
    cap: usize,
    size: usize,
    head: usize,
    scale: f64,
}

/// The fp64 sigma: today's, or this crate's at fp64.
pub enum Double<'s, 'a, 'l> {
    Today(&'s mut Sigma<'a, 'l>),
    Own(&'s mut Right<'l, f64>),
}

/// The sigmas a solve takes, and the column they work through.
pub struct Sigmas<'s, 'a, 'l> {
    pub double: Double<'s, 'a, 'l>,
    pub single: &'s mut Right<'l, f32>,
    pub temp: &'s mut DeviceScratch<'l, f64>,
}

impl<'l> Solver<'l> {
    /// Carved from `scratch`, with the active orbitals' energies up.
    pub fn new(
        scratch: &'l Lease<'_>,
        s: Spans,
        cut: Cut,
        eps: &[f64],
        held: &mut Held<'_>,
    ) -> Result<Solver<'l>> {
        let [t, xi, r, star, t_ref, r_ref] = s.vectors.map(|v| scratch.device(0, v));
        let [iterates, residuals] = s.ring.map(|v| scratch.device(0, v));
        let [staging, step] = s.host.map(|v| Some(scratch.pinned(0, v)));
        let mut new = Solver {
            cut,
            t,
            xi,
            r,
            star,
            t_ref,
            r_ref,
            eps: scratch.device(0, s.eps),
            iterates,
            residuals,
            gram: scratch.device(0, s.gram),
            coefficients: scratch.device(0, s.coefficients),
            singular: scratch.device(0, s.singular),
            staging,
            step,
            flag: Some(scratch.pinned(0, s.flag)),
            space: s.space,
            jacobi: ResidualPhase::new(cut.q, cut.o, cut.v, usize::MAX)?,
        };
        let mut h = home(&mut new.staging)?;
        h[..cut.o + cut.v].copy_from_slice(&eps[cut.f..]);
        let up = held.gpu(0).stream().upload(&mut new.eps, h)?;
        new.staging = Some(up.sync()?);
        Ok(new)
    }

    /// `A t = −ξ` from 0 into `t`, until the Jacobi update's largest
    /// element, `max |r / D|`, is under `tolerance`.
    #[allow(clippy::too_many_arguments, reason = "a prototype's one call")]
    pub fn column(
        &mut self,
        held: &mut Held<'_>,
        rings: &[&ForkStream],
        sigmas: &mut Sigmas<'_, '_, 'l>,
        (scheme, tolerance): (Scheme, f64),
        xi: &[f64],
        t: &mut [f64],
    ) -> Result<Solved> {
        let start = Instant::now();
        let mut out = Solved::default();
        {
            let gpu = held.gpu(0);
            let mut h = home(&mut self.staging)?;
            h.copy_from_slice(xi);
            self.staging = Some(gpu.stream().upload(&mut self.xi, h)?.sync()?);
            gpu.stream().zero(&mut self.t)?;
            gpu.stream().zero(&mut self.t_ref)?;
            gpu.stream().copy_device(&mut self.r, &self.xi)?;
            gpu.stream().copy_device(&mut self.r_ref, &self.xi)?;
        }
        let mut cursor = Cursor {
            cap: self.space,
            size: 0,
            head: 0,
            scale: 1.0,
        };
        // Whether the sigmas are still fp32's, and whether t_ref is past 0.
        let (mut single, mut moved) = (scheme != Scheme::Fp64, false);
        loop {
            out.turns += 1;
            if out.turns > 100 {
                return Err(Error::max_iterations_exceeded(format!(
                    "{scheme:?}: 100 turns, {:?}",
                    out.updates
                )));
            }
            if out.turns > 1 {
                let under = |bar: f64| out.updates.last().is_some_and(|&u| u < bar);
                let mut refer = false;
                match scheme {
                    Scheme::Fp64 => {}
                    Scheme::Switch(bar) => {
                        single &= !under(bar) && !stalled(&out.updates);
                    }
                    Scheme::Refine(bar) | Scheme::Carry(bar) => {
                        refer = !moved && under(bar);
                    }
                }
                let at = usize::from(!single || refer);
                let clock = Instant::now();
                if at == 1 {
                    self.double(held, rings, sigmas)?;
                } else {
                    self.single(held.gpu(0), sigmas)?;
                }
                let gpu = held.gpu(0);
                gpu.stream().sync()?;
                out.sigma_seconds[at] += clock.elapsed().as_secs_f64();
                out.sigmas[at] += 1;
                if refer {
                    moved = true;
                    gpu.stream().copy_device(&mut self.t_ref, &self.t)?;
                    gpu.stream().copy_device(&mut self.r_ref, &self.r)?;
                    if matches!(scheme, Scheme::Refine(_)) {
                        (cursor.size, cursor.head) = (0, 0);
                    }
                }
            }
            let largest = self.update(held.gpu(0), &mut cursor, &mut out)?;
            out.updates.push(largest);
            if largest < tolerance {
                break;
            }
        }
        let h = home(&mut self.staging)?;
        let h = held.gpu(0).stream().download(h, &self.t)?.sync()?;
        t.copy_from_slice(&h[..t.len()]);
        self.staging = Some(h);
        out.seconds = start.elapsed().as_secs_f64();
        Ok(out)
    }

    /// `r ← A t + ξ` in fp64.
    fn double(
        &mut self,
        held: &mut Held<'_>,
        rings: &[&ForkStream],
        sigmas: &mut Sigmas<'_, '_, 'l>,
    ) -> Status {
        match &mut sigmas.double {
            Double::Today(sigma) => sigma.apply(held, rings, &self.t, &mut self.r)?,
            Double::Own(sigma) => {
                sigma.apply(held.gpu(0), &self.t, &mut self.r, sigmas.temp)?;
            }
        }
        axpy(held.gpu(0), 1.0, &self.xi, &mut self.r)
    }

    /// `r ← r_ref + A (t − t_ref)`, A's sigma in fp32.
    fn single(&mut self, gpu: &GpuResources, sigmas: &mut Sigmas<'_, '_, 'l>) -> Status {
        gpu.stream().copy_device(&mut self.star, &self.t)?;
        axpy(gpu, -1.0, &self.t_ref, &mut self.star)?;
        (sigmas.single).apply(gpu, &self.star, &mut self.r, sigmas.temp)?;
        axpy(gpu, 1.0, &self.r_ref, &mut self.r)
    }

    /// One turn from the residual in `r`: the Jacobi update and the DIIS
    /// step; the update's largest element, `max |r / D|`.
    fn update(&mut self, gpu: &GpuResources, cursor: &mut Cursor, out: &mut Solved) -> Result<f64> {
        let (o, v, l2) = (self.cut.o, self.cut.v, self.cut.l2());
        {
            let (mut t2, mut t1) = split_at_mut(&mut self.t, l2);
            let (e_occ, e_vir) = (part(&self.eps, 0, o), part(&self.eps, o, v));
            (self.jacobi).update(gpu, &e_occ, &e_vir, &mut self.r, &mut t1, &mut t2)?;
        }
        let down = gpu.stream().download(home(&mut self.step)?, &self.r)?;
        let (slot, held) = cursor.advance();
        self.extrapolate(gpu, (slot, held, cursor.cap), cursor.scale)?;
        gpu.stream().copy_device(&mut self.t, &self.star)?;
        let flag = gpu
            .stream()
            .download(home(&mut self.flag)?, &self.singular)?;
        let (h_step, h_flag) = down.join(flag)?.sync()?;
        let largest = max_abs(&h_step);
        let norm = h_step.iter().map(|x| x * x).sum::<f64>().sqrt();
        if h_flag[0] != 0 && norm > 0.0 {
            out.restarts.push(out.turns);
            (cursor.size, cursor.head, cursor.scale) = (0, 0, 1.0 / norm);
        }
        (self.step, self.flag) = (Some(h_step), Some(h_flag));
        Ok(largest)
    }

    /// The pair `(t, r)` into the ring's column `slot`, the Gram of the
    /// `held` ones, its solve, and `Σ_i c_i t_i` into `star`.
    fn extrapolate(
        &mut self,
        gpu: &GpuResources,
        (slot, held, cap): (usize, usize, usize),
        scale: f64,
    ) -> Status {
        let len = self.cut.column();
        let int = |x: usize| i32::try_from(x).map_err(|_| Error::config("past an i32"));
        let (n, m, ld) = (int(len)?, int(held)?, int(cap)?);
        gpu.stream()
            .copy_device(&mut part_mut(&mut self.iterates, slot * len, len), &self.t)?;
        let mut into = part_mut(&mut self.residuals, slot * len, len);
        gpu.geam(
            OP_N, OP_N, n, 1, scale, &self.r, n, 0.0, &self.r, n, &mut into, n,
        )?;
        if held < 2 {
            gpu.stream().copy_device(&mut self.star, &self.t)?;
            return gpu.stream().zero(&mut self.singular);
        }
        let of = part(&self.residuals, 0, len * held);
        let gram = &mut self.gram;
        gpu.gemm(OP_T, OP_N, m, m, n, 1.0, &of, n, &of, n, 0.0, gram, ld)?;
        diis_solve(
            gpu,
            held,
            cap,
            slot,
            &self.gram,
            &mut self.coefficients,
            &mut self.singular,
        )?;
        gpu.gemv(
            OP_N,
            n,
            m,
            1.0,
            &part(&self.iterates, 0, len * held),
            n,
            &part(&self.coefficients, 0, held),
            0.0,
            &mut self.star,
        )
    }

    /// σ by `of` at `r`, on the host: its seconds are the last of
    /// `repeats`.
    pub fn sigma_at(
        &mut self,
        held: &mut Held<'_>,
        r: &[f64],
        repeats: usize,
        mut of: impl FnMut(
            &mut Held<'_>,
            &DeviceScratch<'_, f64>,
            &mut DeviceScratch<'_, f64>,
        ) -> Status,
    ) -> Result<(Vec<f64>, f64)> {
        let mut h = home(&mut self.staging)?;
        h.copy_from_slice(r);
        self.staging = Some(held.gpu(0).stream().upload(&mut self.t, h)?.sync()?);
        let mut seconds = 0.0;
        for _ in 0..repeats {
            let clock = Instant::now();
            of(held, &self.t, &mut self.r)?;
            held.gpu(0).stream().sync()?;
            seconds = clock.elapsed().as_secs_f64();
        }
        let h = home(&mut self.staging)?;
        let h = held.gpu(0).stream().download(h, &self.r)?.sync()?;
        let out = h.to_vec();
        self.staging = Some(h);
        Ok((out, seconds))
    }
}

/// Whether the last update is no lower than both before it, near fp32's
/// floor.
fn stalled(updates: &[f64]) -> bool {
    match updates {
        [.., a, b, c] => *c < 1e-5 && *c > 0.7 * a.min(*b),
        _ => false,
    }
}

impl Cursor {
    /// The column the next pair takes, and the pairs held after it.
    fn advance(&mut self) -> (usize, usize) {
        if self.size < self.cap {
            self.size += 1;
            (self.size - 1, self.size)
        } else {
            let slot = self.head;
            self.head = (self.head + 1) % self.cap;
            (slot, self.cap)
        }
    }
}

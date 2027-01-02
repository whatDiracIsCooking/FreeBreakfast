//! The solve `A t^x = −ξ^x` of many columns, m at a time through one sigma.
//!
//! Each of the m places is today's column loop: Jacobi steps from zero with
//! a DIIS ring of its own, and its own stop. A place whose column has
//! converged takes the next column at once, and that column's first step,
//! which needs no sigma, before the others' next turn.
//!
//! [`Solver::update`] is `cc/gpu/src/ccsd/hessian/amplitudes.rs`'
//! `Solver::update`, and [`Solver::extrapolate`] is
//! `recipes/gpu/src/diis/ring.rs`' `DiisRing::extrapolate` and `Diis`'
//! cursor without the energy half, both at e33a4f5ff.

use std::time::Instant;

use fb_cc::ccsd::iteration::{Cut, home};
use fb_cc::ccsd::residual::ResidualPhase;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, OP_N, OP_T, part, part_mut, split_at_mut, sync_meter,
};
use fb_recipes::diis::diis_solve;
use rayon::prelude::*;

use super::sigma::Sigma;

pub struct Plan {
    places: Vec<PlaceSpans>,
    columns: [Span<f64>; 2],
    io: [Span<f64>; 2],
    eps: Span<f64>,
    staging: Span<f64>,
    space: usize,
}

struct PlaceSpans {
    vectors: [Span<f64>; 2],
    ring: [Span<f64>; 2],
    gram: Span<f64>,
    coefficients: Span<f64>,
    singular: Span<i32>,
    step: Span<f64>,
    flag: Span<i32>,
}

/// The layout of `m` places with DIIS rings of `space` pairs.
pub fn plan(cut: &Cut, m: usize, space: usize, device: &mut Layout, pinned: &mut Layout) -> Plan {
    let column = cut.column();
    let places = (0..m)
        .map(|_| PlaceSpans {
            vectors: [(); 2].map(|()| device.span(column)),
            ring: [(); 2].map(|()| device.span(space * column)),
            gram: device.span(space * space),
            coefficients: device.span(space),
            singular: device.span(1),
            step: pinned.span(column),
            flag: pinned.span(1),
        })
        .collect();
    Plan {
        places,
        columns: [(); 2].map(|()| device.span(column)),
        io: [(); 2].map(|()| device.span(m * column)),
        eps: device.span(cut.o + cut.v),
        staging: pinned.span(column),
        space,
    }
}

struct Place<'l> {
    t: DeviceScratch<'l, f64>,
    xi: DeviceScratch<'l, f64>,
    iterates: DeviceScratch<'l, f64>,
    residuals: DeviceScratch<'l, f64>,
    gram: DeviceScratch<'l, f64>,
    coefficients: DeviceScratch<'l, f64>,
    singular: DeviceScratch<'l, i32>,
    step: Option<PinnedScratch<'l, f64>>,
    flag: Option<PinnedScratch<'l, i32>>,
    /// The ring's pairs, its oldest, and the scale of what it takes.
    size: usize,
    head: usize,
    scale: f64,
    /// The index of the column it solves among those asked for.
    column: Option<usize>,
    turns: usize,
}

pub struct Solver<'l> {
    cut: Cut,
    places: Vec<Place<'l>>,
    r: DeviceScratch<'l, f64>,
    star: DeviceScratch<'l, f64>,
    /// The sigma's R and σ: the doubles of every column, then the singles.
    input: DeviceScratch<'l, f64>,
    output: DeviceScratch<'l, f64>,
    eps: DeviceScratch<'l, f64>,
    staging: Option<PinnedScratch<'l, f64>>,
    space: usize,
    jacobi: ResidualPhase,
}

/// What a solve of several columns took.
#[derive(Debug, Default)]
pub struct Solved {
    /// Each column's turns, in the order asked for.
    pub turns: Vec<usize>,
    /// Sigma-columns, and the sigmas they came in.
    pub columns: usize,
    pub sigmas: usize,
    pub restarts: usize,
    pub seconds: f64,
    /// The host waits, and the seconds blocked in them.
    pub waits: u64,
    pub blocked: f64,
    /// Host seconds of the updates' norms and the columns' copies.
    pub host: f64,
    /// Bytes up and down.
    pub moved: u64,
}

impl<'l> Solver<'l> {
    pub fn new(
        scratch: &'l Lease<'_>,
        plan: Plan,
        cut: &Cut,
        eps: &[f64],
        gpu: &GpuResources,
    ) -> Result<Solver<'l>> {
        let places = (plan.places.into_iter())
            .map(|s| {
                let [t, xi] = s.vectors.map(|v| scratch.device(0, v));
                let [iterates, residuals] = s.ring.map(|v| scratch.device(0, v));
                Place {
                    t,
                    xi,
                    iterates,
                    residuals,
                    gram: scratch.device(0, s.gram),
                    coefficients: scratch.device(0, s.coefficients),
                    singular: scratch.device(0, s.singular),
                    step: Some(scratch.pinned(0, s.step)),
                    flag: Some(scratch.pinned(0, s.flag)),
                    size: 0,
                    head: 0,
                    scale: 1.0,
                    column: None,
                    turns: 0,
                }
            })
            .collect();
        let [r, star] = plan.columns.map(|v| scratch.device(0, v));
        let [input, output] = plan.io.map(|v| scratch.device(0, v));
        let mut new = Solver {
            cut: *cut,
            places,
            r,
            star,
            input,
            output,
            eps: scratch.device(0, plan.eps),
            staging: Some(scratch.pinned(0, plan.staging)),
            space: plan.space,
            jacobi: ResidualPhase::new(cut.q, cut.o, cut.v, usize::MAX)?,
        };
        let mut h = home(&mut new.staging)?;
        h[..cut.o + cut.v].copy_from_slice(&eps[cut.f..]);
        new.staging = Some(gpu.stream().upload(&mut new.eps, h)?.sync()?);
        Ok(new)
    }

    /// A square order and two disjoint buffers of its square, for a timing.
    pub fn work(&mut self) -> (usize, [&mut DeviceScratch<'l, f64>; 2]) {
        let place = &mut self.places[0];
        let order = place.iterates.len().isqrt();
        (order, [&mut place.iterates, &mut place.residuals])
    }

    /// Solves `A t = −ξ` from zero for each column of `xi` into `t`, until
    /// its Jacobi update's largest element is under `tolerance`, `m` at a
    /// time.
    pub fn solve(
        &mut self,
        gpu: &GpuResources,
        sigma: &mut Sigma<'_>,
        m: usize,
        tolerance: f64,
        xi: &[&[f64]],
        t: &mut [f64],
    ) -> Result<Solved> {
        let (clock, before) = (Instant::now(), sync_meter());
        let (column, l2, ov) = (self.cut.column(), self.cut.l2(), self.cut.o * self.cut.v);
        let mut out = Solved {
            turns: vec![0; xi.len()],
            ..Solved::default()
        };
        let mut next = 0;
        for place in &mut self.places {
            place.column = None;
        }
        loop {
            // A free place takes the next column and its first step.
            let mut fresh = Vec::new();
            for p in 0..m {
                if self.places[p].column.is_none() && next < xi.len() {
                    self.begin(gpu, p, next, xi[next], &mut out)?;
                    fresh.push(p);
                    next += 1;
                }
            }
            if !fresh.is_empty() {
                for &p in &fresh {
                    gpu.stream().copy_device(&mut self.r, &self.places[p].xi)?;
                    self.update(gpu, p)?;
                }
                self.land(gpu, &fresh, tolerance, t, &mut out)?;
                if self.places[..m].iter().any(|p| p.column.is_none()) && next < xi.len() {
                    continue;
                }
            }
            let busy: Vec<usize> = (0..m)
                .filter(|&p| self.places[p].column.is_some())
                .collect();
            if busy.is_empty() {
                break;
            }
            let n = busy.len();
            for (x, &p) in busy.iter().enumerate() {
                let (t2, t1) = (
                    part(&self.places[p].t, 0, l2),
                    part(&self.places[p].t, l2, ov),
                );
                gpu.stream()
                    .copy_device(&mut part_mut(&mut self.input, x * l2, l2), &t2)?;
                gpu.stream()
                    .copy_device(&mut part_mut(&mut self.input, n * l2 + x * ov, ov), &t1)?;
            }
            {
                let (r2, r1) = (
                    part(&self.input, 0, n * l2),
                    part(&self.input, n * l2, n * ov),
                );
                let (mut s2, mut s1) = split_at_mut(&mut self.output, n * l2);
                sigma.apply(gpu, n, [&r2, &r1], [&mut s2, &mut s1])?;
            }
            out.sigmas += 1;
            out.columns += n;
            for (x, &p) in busy.iter().enumerate() {
                let ld = i32::try_from(column).map_err(|_| Error::config("past an i32"))?;
                for (at, from, len) in [(0, x * l2, l2), (l2, n * l2 + x * ov, ov)] {
                    let len_i = ld.min(i32::try_from(len).unwrap_or(ld));
                    let (s, k) = (
                        part(&self.output, from, len),
                        part(&self.places[p].xi, at, len),
                    );
                    let mut r = part_mut(&mut self.r, at, len);
                    gpu.geam(
                        OP_N, OP_N, len_i, 1, 1.0, &s, len_i, 1.0, &k, len_i, &mut r, len_i,
                    )?;
                }
                self.update(gpu, p)?;
            }
            self.land(gpu, &busy, tolerance, t, &mut out)?;
        }
        let after = sync_meter();
        out.seconds = clock.elapsed().as_secs_f64();
        out.waits = after.0 - before.0;
        out.blocked = (after.1 - before.1).as_secs_f64();
        Ok(out)
    }

    /// Column `k`'s ξ into place `p`, its t zero and its ring empty.
    fn begin(
        &mut self,
        gpu: &GpuResources,
        p: usize,
        k: usize,
        xi: &[f64],
        out: &mut Solved,
    ) -> Status {
        let place = &mut self.places[p];
        let clock = Instant::now();
        let mut h = home(&mut self.staging)?;
        h.copy_from_slice(xi);
        out.host += clock.elapsed().as_secs_f64();
        let up = gpu.stream().upload(&mut place.xi, h)?;
        gpu.stream().zero(&mut place.t)?;
        self.staging = Some(up.sync()?);
        out.moved += size_of_val(xi) as u64;
        (place.size, place.head, place.scale) = (0, 0, 1.0);
        (place.column, place.turns) = (Some(k), 0);
        Ok(())
    }

    /// Place `p`'s Jacobi update and DIIS step from the residual in `r`.
    fn update(&mut self, gpu: &GpuResources, p: usize) -> Status {
        let (o, v, l2) = (self.cut.o, self.cut.v, self.cut.l2());
        {
            let (mut t2, mut t1) = split_at_mut(&mut self.places[p].t, l2);
            let (e_occ, e_vir) = (part(&self.eps, 0, o), part(&self.eps, o, v));
            (self.jacobi).update(gpu, &e_occ, &e_vir, &mut self.r, &mut t1, &mut t2)?;
        }
        self.extrapolate(gpu, p)?;
        gpu.stream().copy_device(&mut self.places[p].t, &self.star)
    }

    /// The updates of `places` down in one wait: each column's stop, its t
    /// then down and its place free, or its ring's restart.
    fn land(
        &mut self,
        gpu: &GpuResources,
        places: &[usize],
        tolerance: f64,
        t: &mut [f64],
        out: &mut Solved,
    ) -> Status {
        let column = self.cut.column();
        let mut steps = Vec::new();
        let mut flags = Vec::new();
        for &p in places {
            let place = &mut self.places[p];
            // The newest update is the ring's newest residual, over its scale.
            let newest = part(&place.residuals, place.newest(self.space) * column, column);
            steps.push(gpu.stream().download(home(&mut place.step)?, &newest)?);
            flags.push((gpu.stream()).download(home(&mut place.flag)?, &place.singular)?);
        }
        let last = (steps.pop(), flags.pop());
        let (Some(step), Some(flag)) = last else {
            return Ok(());
        };
        let steps = step.join_all(steps)?;
        let flags = flag.join_all(flags)?;
        let ((step, mut steps), (flag, mut flags)) = steps.join(flags)?.sync()?;
        steps.push(step);
        flags.push(flag);
        out.moved += (places.len() * column * size_of::<f64>()) as u64;
        let clock = Instant::now();
        let norms: Vec<(f64, f64)> = steps
            .iter()
            .map(|h| &h[..])
            .collect::<Vec<&[f64]>>()
            .par_iter()
            .map(|h| (max_abs(h), h.iter().map(|x| x * x).sum::<f64>().sqrt()))
            .collect();
        out.host += clock.elapsed().as_secs_f64();
        for (((&p, (largest, norm)), step), flag) in
            (places.iter().zip(norms)).zip(steps).zip(flags)
        {
            let place = &mut self.places[p];
            let (largest, norm) = (largest / place.scale, norm / place.scale);
            let singular = flag[0] != 0;
            (place.step, place.flag) = (Some(step), Some(flag));
            place.turns += 1;
            if place.turns > 100 {
                return Err(Error::max_iterations_exceeded(format!(
                    "a column past 100 turns at {largest:.1e}"
                )));
            }
            if singular && norm > 0.0 {
                (place.size, place.head, place.scale) = (0, 0, 1.0 / norm);
                out.restarts += 1;
            }
            let Some(k) = place.column.filter(|_| largest < tolerance) else {
                continue;
            };
            let h = home(&mut self.staging)?;
            let h = gpu.stream().download(h, &place.t)?.sync()?;
            let clock = Instant::now();
            t[k * column..][..column].copy_from_slice(&h[..column]);
            out.host += clock.elapsed().as_secs_f64();
            out.moved += (column * size_of::<f64>()) as u64;
            self.staging = Some(h);
            out.turns[k] = place.turns;
            place.column = None;
        }
        Ok(())
    }

    /// The pair `(t, r)` into place `p`'s ring, the Gram of the pairs held,
    /// its solve, and `Σ_i c_i t_i` into `star`.
    fn extrapolate(&mut self, gpu: &GpuResources, p: usize) -> Status {
        let (len, cap) = (self.cut.column(), self.space);
        let int = |x: usize| i32::try_from(x).map_err(|_| Error::config("past an i32"));
        let place = &mut self.places[p];
        if place.size < cap {
            place.size += 1;
        } else {
            place.head = (place.head + 1) % cap;
        }
        let (slot, held) = (place.newest(cap), place.size);
        let (n, m, ld) = (int(len)?, int(held)?, int(cap)?);
        gpu.stream().copy_device(
            &mut part_mut(&mut place.iterates, slot * len, len),
            &place.t,
        )?;
        let mut into = part_mut(&mut place.residuals, slot * len, len);
        gpu.geam(
            OP_N,
            OP_N,
            n,
            1,
            place.scale,
            &self.r,
            n,
            0.0,
            &self.r,
            n,
            &mut into,
            n,
        )?;
        if held < 2 {
            gpu.stream().copy_device(&mut self.star, &place.t)?;
            return gpu.stream().zero(&mut place.singular);
        }
        let of = part(&place.residuals, 0, len * held);
        gpu.gemm(
            OP_T,
            OP_N,
            m,
            m,
            n,
            1.0,
            &of,
            n,
            &of,
            n,
            0.0,
            &mut place.gram,
            ld,
        )?;
        let (gram, coefficients) = (&place.gram, &mut place.coefficients);
        diis_solve(
            gpu,
            held,
            cap,
            slot,
            gram,
            coefficients,
            &mut place.singular,
        )?;
        gpu.gemv(
            OP_N,
            n,
            m,
            1.0,
            &part(&place.iterates, 0, len * held),
            n,
            &part(&place.coefficients, 0, held),
            0.0,
            &mut self.star,
        )
    }
}

impl Place<'_> {
    /// The ring's newest pair's slot: `head` is the one after it once full.
    fn newest(&self, cap: usize) -> usize {
        if self.size < cap {
            self.size - 1
        } else {
            (self.head + cap - 1) % cap
        }
    }
}

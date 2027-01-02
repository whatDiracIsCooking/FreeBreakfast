//! The solve `A t^x = −ξ^x` of many columns, m at a time, by sigmas of
//! either precision.
//!
//! It is `../ccsd_columns/solver.rs` (m places, each with its own DIIS ring
//! and stop, a free place taking the next column) with the two other levers:
//!
//! - `../ccsd_fp32/solver.rs`' `Carry`: A is linear, so the residual at t is
//!   `r(t_ref) + A (t − t_ref)`, its sigma fp32. Once, near 1e-4 to 1e-6,
//!   `t_ref ← t` and its residual by an fp64 sigma, the DIIS history kept.
//!   The places wait for each other there ([`Solver::due`]), so that one
//!   fp64 sigma serves several.
//! - `../ccsd_solves/solver.rs`' Gram scaled by the last update's norm, and
//!   a start: a column given one takes its first residual by an fp64 sigma.
//!
//! [`Solver::update`] and [`Solver::extrapolate`] are copied from the crates
//! as `../ccsd_columns/solver.rs` says.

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
use fb_recipes::{axpy, cast};
use rayon::prelude::*;

use super::sigma::{Gpu, Sigma, Temps};

/// A place is ready for its fp64 residual under the first, and waits for no
/// other under the second, which is above an fp32 sigma's floor.
const READY: f64 = 1e-4;
const WAITS_NOT: f64 = 1e-6;

/// How a solve runs: whether its sigmas are fp32 but one a column, the
/// columns at once, and the DIIS history.
#[derive(Clone, Copy, Debug)]
pub struct How {
    pub single: bool,
    pub m: usize,
    pub space: usize,
    pub tolerance: f64,
}

/// The sigma at both precisions.
pub struct Sigmas<'s, 'l> {
    pub double: &'s mut Sigma<'l, f64>,
    pub single: &'s mut Sigma<'l, f32>,
}

pub struct Plan {
    places: Vec<PlaceSpans>,
    columns: [Span<f64>; 2],
    io: [Span<f64>; 2],
    /// The fp32 sigma's R and σ.
    io_single: [Span<f32>; 2],
    eps: Span<f64>,
    staging: Span<f64>,
}

struct PlaceSpans {
    vectors: [Span<f64>; 2],
    t_ref: Span<f64>,
    ring: [Span<f64>; 2],
    gram: Span<f64>,
    coefficients: Span<f64>,
    singular: Span<i32>,
    step: Span<f64>,
    flag: Span<i32>,
}

/// The layout of `how`'s places.
pub fn plan(cut: &Cut, how: &How, device: &mut Layout, pinned: &mut Layout) -> Plan {
    let (column, m, space) = (cut.column(), how.m, how.space);
    let single = usize::from(how.single);
    let places = (0..m)
        .map(|_| PlaceSpans {
            vectors: [(); 2].map(|()| device.span(column)),
            t_ref: device.span(single * column),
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
        io_single: [(); 2].map(|()| device.span(single * m * column)),
        eps: device.span(cut.o + cut.v),
        staging: pinned.span(column),
    }
}

struct Place<'l> {
    t: DeviceScratch<'l, f64>,
    /// The residual at `t_ref`: ξ while that is zero.
    xi: DeviceScratch<'l, f64>,
    t_ref: DeviceScratch<'l, f64>,
    iterates: DeviceScratch<'l, f64>,
    residuals: DeviceScratch<'l, f64>,
    gram: DeviceScratch<'l, f64>,
    coefficients: DeviceScratch<'l, f64>,
    singular: DeviceScratch<'l, i32>,
    step: Option<PinnedScratch<'l, f64>>,
    flag: Option<PinnedScratch<'l, i32>>,
    /// The ring's pairs, and its oldest.
    size: usize,
    head: usize,
    /// The last update's norm.
    norm: f64,
    /// The last update's largest element.
    largest: f64,
    /// Whether `t_ref` is past zero.
    moved: bool,
    /// Whether it began from a start, whose residual is fp64's.
    started: bool,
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
    io_single: [DeviceScratch<'l, f32>; 2],
    eps: DeviceScratch<'l, f64>,
    staging: Option<PinnedScratch<'l, f64>>,
    jacobi: ResidualPhase,
}

/// What a solve of several columns took.
#[derive(Debug, Default)]
pub struct Solved {
    /// Each column's turns, in the order asked for.
    pub turns: Vec<usize>,
    /// Sigma-columns, and the sigmas they came in, fp32 and fp64.
    pub columns: [usize; 2],
    pub sigmas: [usize; 2],
    pub restarts: usize,
    pub seconds: f64,
    /// The host waits, and the seconds blocked in them.
    pub waits: u64,
    pub blocked: f64,
    /// The DIIS Gram gemms' flops, fp64.
    pub diis: f64,
    /// Host seconds of the updates' norms and the columns' copies.
    pub host: f64,
    /// Bytes up and down.
    pub moved: u64,
}

impl Solved {
    /// `other`, run after it, counted in.
    pub fn add(&mut self, other: Solved) {
        self.turns.extend(other.turns);
        for p in 0..2 {
            self.columns[p] += other.columns[p];
            self.sigmas[p] += other.sigmas[p];
        }
        self.restarts += other.restarts;
        self.seconds += other.seconds;
        self.waits += other.waits;
        self.blocked += other.blocked;
        self.diis += other.diis;
        self.host += other.host;
        self.moved += other.moved;
    }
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
                    t_ref: scratch.device(0, s.t_ref),
                    iterates,
                    residuals,
                    gram: scratch.device(0, s.gram),
                    coefficients: scratch.device(0, s.coefficients),
                    singular: scratch.device(0, s.singular),
                    step: Some(scratch.pinned(0, s.step)),
                    flag: Some(scratch.pinned(0, s.flag)),
                    size: 0,
                    head: 0,
                    norm: 1.0,
                    largest: f64::INFINITY,
                    moved: false,
                    started: false,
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
            io_single: plan.io_single.map(|v| scratch.device(0, v)),
            eps: scratch.device(0, plan.eps),
            staging: Some(scratch.pinned(0, plan.staging)),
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

    /// Solves `A t = −ξ` for each column of `xi` into `t`, until its Jacobi
    /// update's largest element is under the tolerance: from zero, or from
    /// what `t` holds where `started`.
    pub fn solve(
        &mut self,
        gpu: &GpuResources,
        sigmas: &mut Sigmas<'_, '_>,
        how: &How,
        xi: &[&[f64]],
        t: &mut [f64],
        started: bool,
    ) -> Result<Solved> {
        let (clock, before) = (Instant::now(), sync_meter());
        let column = self.cut.column();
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
            for p in 0..how.m {
                if self.places[p].column.is_none() && next < xi.len() {
                    let start = started.then(|| &t[next * column..][..column]);
                    self.begin(gpu, p, next, xi[next], start, &mut out)?;
                    fresh.push(p);
                    next += 1;
                }
            }
            if !fresh.is_empty() && !started {
                for &p in &fresh {
                    gpu.stream().copy_device(&mut self.r, &self.places[p].xi)?;
                    self.update(gpu, p, how.space, &mut out)?;
                }
                self.land(gpu, &fresh, how, t, &mut out)?;
                if self.places[..how.m].iter().any(|p| p.column.is_none()) && next < xi.len() {
                    continue;
                }
            }
            let busy: Vec<usize> = (0..how.m)
                .filter(|&p| self.places[p].column.is_some())
                .collect();
            if busy.is_empty() {
                break;
            }
            let (double, single) = self.due(&busy, how);
            if !double.is_empty() {
                self.by_double(gpu, sigmas.double, &double, how, &mut out)?;
            }
            if !single.is_empty() {
                self.by_single(gpu, sigmas, &single, how, &mut out)?;
            }
            self.land(gpu, &busy, how, t, &mut out)?;
        }
        let after = sync_meter();
        out.seconds = clock.elapsed().as_secs_f64();
        out.waits = after.0 - before.0;
        out.blocked = (after.1 - before.1).as_secs_f64();
        Ok(out)
    }

    /// The places whose next sigma is fp64, and those whose is fp32. A
    /// place's one fp64 sigma comes once it is ready and no place is still
    /// on its way there, or once one ready place can wait no longer.
    fn due(&self, busy: &[usize], how: &How) -> (Vec<usize>, Vec<usize>) {
        if !how.single {
            return (busy.to_vec(), Vec::new());
        }
        let owed = || busy.iter().map(|&p| &self.places[p]).filter(|p| !p.moved);
        let now = owed().all(|p| p.largest < READY) || owed().any(|p| p.largest < WAITS_NOT);
        busy.iter().partition(|&&p| {
            let place = &self.places[p];
            !place.moved && (place.started || (now && place.largest < READY))
        })
    }

    /// `r ← A t + ξ` in fp64 and a turn from it, for `places`; where the
    /// sigmas are fp32, `t_ref` and its residual too.
    fn by_double(
        &mut self,
        gpu: &GpuResources,
        sigma: &mut Sigma<'_, f64>,
        places: &[usize],
        how: &How,
        out: &mut Solved,
    ) -> Status {
        let (n, l2, ov) = (places.len(), self.cut.l2(), self.cut.o * self.cut.v);
        for (x, &p) in places.iter().enumerate() {
            for (at, to, len) in [(0, x * l2, l2), (l2, n * l2 + x * ov, ov)] {
                let mut to = part_mut(&mut self.input, to, len);
                gpu.stream()
                    .copy_device(&mut to, &part(&self.places[p].t, at, len))?;
            }
        }
        {
            let on = Gpu {
                on: gpu,
                temps: &Temps::none(),
            };
            let (r2, r1) = (
                part(&self.input, 0, n * l2),
                part(&self.input, n * l2, n * ov),
            );
            let (mut s2, mut s1) = split_at_mut(&mut self.output, n * l2);
            sigma.apply(on, n, [&r2, &r1], [&mut s2, &mut s1])?;
        }
        (out.sigmas[1], out.columns[1]) = (out.sigmas[1] + 1, out.columns[1] + n);
        for (x, &p) in places.iter().enumerate() {
            self.residual(gpu, p, x, n)?;
            if how.single {
                let place = &mut self.places[p];
                gpu.stream().copy_device(&mut place.t_ref, &place.t)?;
                gpu.stream().copy_device(&mut place.xi, &self.r)?;
                place.moved = true;
            }
            self.update(gpu, p, how.space, out)?;
        }
        Ok(())
    }

    /// `r ← r_ref + A (t − t_ref)`, A's sigma fp32, and a turn from it, for
    /// `places`.
    fn by_single(
        &mut self,
        gpu: &GpuResources,
        sigmas: &mut Sigmas<'_, '_>,
        places: &[usize],
        how: &How,
        out: &mut Solved,
    ) -> Status {
        let (n, l2, ov) = (places.len(), self.cut.l2(), self.cut.o * self.cut.v);
        for (x, &p) in places.iter().enumerate() {
            let place = &self.places[p];
            for (at, to, len) in [(0, x * l2, l2), (l2, n * l2 + x * ov, ov)] {
                let mut to = part_mut(&mut self.input, to, len);
                gpu.stream()
                    .copy_device(&mut to, &part(&place.t, at, len))?;
                if place.moved {
                    axpy(gpu, -1.0, &part(&place.t_ref, at, len), &mut to)?;
                }
            }
        }
        let all = n * self.cut.column();
        {
            let [r, s] = &mut self.io_single;
            cast(gpu, &part(&self.input, 0, all), &mut part_mut(r, 0, all))?;
            let temps = sigmas.double.lend();
            let on = Gpu {
                on: gpu,
                temps: &temps,
            };
            let (r2, r1) = (part(r, 0, n * l2), part(r, n * l2, n * ov));
            {
                let (mut s2, mut s1) = split_at_mut(s, n * l2);
                (sigmas.single).apply(on, n, [&r2, &r1], [&mut s2, &mut s1])?;
            }
            cast(
                gpu,
                &part(s, 0, all),
                &mut part_mut(&mut self.output, 0, all),
            )?;
        }
        (out.sigmas[0], out.columns[0]) = (out.sigmas[0] + 1, out.columns[0] + n);
        for (x, &p) in places.iter().enumerate() {
            self.residual(gpu, p, x, n)?;
            self.update(gpu, p, how.space, out)?;
        }
        Ok(())
    }

    /// Column `x` of the `n` in `output` plus place `p`'s `xi`, into `r`.
    fn residual(&mut self, gpu: &GpuResources, p: usize, x: usize, n: usize) -> Status {
        let (l2, ov) = (self.cut.l2(), self.cut.o * self.cut.v);
        for (at, from, len) in [(0, x * l2, l2), (l2, n * l2 + x * ov, ov)] {
            let mut r = part_mut(&mut self.r, at, len);
            gpu.stream()
                .copy_device(&mut r, &part(&self.output, from, len))?;
        }
        axpy(gpu, 1.0, &self.places[p].xi, &mut self.r)
    }

    /// Column `k`'s ξ into place `p`, its t zero or `start`, its ring empty.
    fn begin(
        &mut self,
        gpu: &GpuResources,
        p: usize,
        k: usize,
        xi: &[f64],
        start: Option<&[f64]>,
        out: &mut Solved,
    ) -> Status {
        let place = &mut self.places[p];
        let clock = Instant::now();
        let mut h = home(&mut self.staging)?;
        h.copy_from_slice(xi);
        out.host += clock.elapsed().as_secs_f64();
        let mut h = gpu.stream().upload(&mut place.xi, h)?.sync()?;
        if let Some(start) = start {
            h.copy_from_slice(start);
            h = gpu.stream().upload(&mut place.t, h)?.sync()?;
            out.moved += size_of_val(start) as u64;
        } else {
            gpu.stream().zero(&mut place.t)?;
        }
        self.staging = Some(h);
        out.moved += size_of_val(xi) as u64;
        (place.size, place.head, place.norm) = (0, 0, 1.0);
        (place.moved, place.started, place.largest) = (false, start.is_some(), f64::INFINITY);
        (place.column, place.turns) = (Some(k), 0);
        Ok(())
    }

    /// Place `p`'s Jacobi update and DIIS step from the residual in `r`.
    fn update(&mut self, gpu: &GpuResources, p: usize, space: usize, out: &mut Solved) -> Status {
        let (o, v, l2) = (self.cut.o, self.cut.v, self.cut.l2());
        {
            let (mut t2, mut t1) = split_at_mut(&mut self.places[p].t, l2);
            let (e_occ, e_vir) = (part(&self.eps, 0, o), part(&self.eps, o, v));
            (self.jacobi).update(gpu, &e_occ, &e_vir, &mut self.r, &mut t1, &mut t2)?;
        }
        self.extrapolate(gpu, p, space, out)?;
        gpu.stream().copy_device(&mut self.places[p].t, &self.star)
    }

    /// The updates of `places` down in one wait: each column's stop, its t
    /// then down and its place free, or its ring's restart.
    fn land(
        &mut self,
        gpu: &GpuResources,
        places: &[usize],
        how: &How,
        t: &mut [f64],
        out: &mut Solved,
    ) -> Status {
        let column = self.cut.column();
        let mut steps = Vec::new();
        let mut flags = Vec::new();
        for &p in places {
            let place = &mut self.places[p];
            // The newest update is the ring's newest residual.
            let newest = part(&place.residuals, place.newest(how.space) * column, column);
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
            let singular = flag[0] != 0;
            (place.step, place.flag) = (Some(step), Some(flag));
            place.turns += 1;
            if place.turns > 100 {
                return Err(Error::max_iterations_exceeded(format!(
                    "a column past 100 turns at {largest:.1e}"
                )));
            }
            (place.norm, place.largest) = (norm, largest);
            if singular {
                (place.size, place.head) = (0, 0);
                out.restarts += 1;
            }
            let Some(k) = place.column.filter(|_| largest < how.tolerance) else {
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

    /// The pair `(t, r)` into place `p`'s ring, the Gram of the pairs held
    /// over the last update's squared norm, its solve, and `Σ_i c_i t_i` into `star`.
    fn extrapolate(
        &mut self,
        gpu: &GpuResources,
        p: usize,
        cap: usize,
        out: &mut Solved,
    ) -> Status {
        let len = self.cut.column();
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
        gpu.stream().copy_device(
            &mut part_mut(&mut place.residuals, slot * len, len),
            &self.r,
        )?;
        if held < 2 {
            gpu.stream().copy_device(&mut self.star, &place.t)?;
            return gpu.stream().zero(&mut place.singular);
        }
        let of = part(&place.residuals, 0, len * held);
        out.diis += 2.0 * (held * held * len) as f64;
        gpu.gemm(
            OP_T,
            OP_N,
            m,
            m,
            n,
            1.0 / (place.norm * place.norm),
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

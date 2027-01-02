//! The copied loop of `amplitudes::solve`, with the levers.
//!
//! [`Solver::column`], [`Solver::update`] and the tenants are
//! `cc/gpu/src/ccsd/hessian/amplitudes.rs`' `Solver::column`, `update`
//! and `device_spans`, and [`Solver::extrapolate`] is
//! `recipes/gpu/src/diis/ring.rs`' `DiisRing::extrapolate` and `Diis`'
//! cursor without the energy half, all at 38adbe8d9. With [`Levers`] at
//! their default every device call is the original's.

use std::time::Instant;

use fb_cc::ccsd::iteration::{Cut, home};
use fb_cc::ccsd::residual::ResidualPhase;
use fb_cc::eom::solve::Sigma;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    ForkStream, GpuResources, LEFT, OP_N, OP_T, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_recipes::diis::diis_solve;
use fb_recipes::einsum::{Block, permute};

use super::levers::{Guess, pivots};

/// What a solve does apart from today's.
#[derive(Clone, Copy, Debug)]
pub struct Levers {
    /// The Gram scaled by the last update's squared norm before its solve,
    /// so the solve's absolute pivot test reads a system of order 1.
    pub scaled: bool,
    /// The DIIS pairs held, at most the layout's.
    pub space: usize,
    /// Divide by the uploaded diagonal and not by D.
    pub diagonal: bool,
}

/// A turn whose DIIS system the solve called singular.
#[derive(Clone, Copy, Debug)]
pub struct Restart {
    pub turn: usize,
    pub held: usize,
    /// The turn's update's 2-norm, and the largest held one's.
    pub norm: f64,
    pub largest: f64,
    /// The least pivot, of the Gram and of the updates at unit norm.
    pub pivots: [f64; 2],
}

/// A column's solve.
#[derive(Clone, Debug, Default)]
pub struct Solved {
    pub turns: usize,
    pub sigmas: usize,
    pub seconds: f64,
    /// `max |r / D|` at each turn.
    pub updates: Vec<f64>,
    pub restarts: Vec<Restart>,
}

pub struct Spans {
    vectors: [Span<f64>; 5],
    eps: Span<f64>,
    ring: [Span<f64>; 2],
    gram: Span<f64>,
    coefficients: Span<f64>,
    singular: Span<i32>,
    host: [Span<f64>; 2],
    h_gram: Span<f64>,
    flag: Span<i32>,
    space: usize,
}

/// The loop's tenants after what `device` and `pinned` hold: the
/// original's and the diagonal's column.
pub fn spans(cut: &Cut, space: usize, device: &mut Layout, pinned: &mut Layout) -> Spans {
    let column = cut.column();
    Spans {
        vectors: [(); 5].map(|()| device.span(column)),
        eps: device.span(cut.o + cut.v),
        ring: [(); 2].map(|()| device.span(space * column)),
        gram: device.span(space * space),
        coefficients: device.span(space),
        singular: device.span(1),
        host: [(); 2].map(|()| pinned.span(column)),
        h_gram: pinned.span(space * space),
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
    /// `−1 / D′`.
    diagonal: DeviceScratch<'l, f64>,
    eps: DeviceScratch<'l, f64>,
    iterates: DeviceScratch<'l, f64>,
    residuals: DeviceScratch<'l, f64>,
    gram: DeviceScratch<'l, f64>,
    coefficients: DeviceScratch<'l, f64>,
    singular: DeviceScratch<'l, i32>,
    staging: Option<PinnedScratch<'l, f64>>,
    step: Option<PinnedScratch<'l, f64>>,
    h_gram: Option<PinnedScratch<'l, f64>>,
    flag: Option<PinnedScratch<'l, i32>>,
    space: usize,
    jacobi: ResidualPhase,
}

/// The ring's cursor.
struct Cursor {
    cap: usize,
    size: usize,
    head: usize,
    /// The scale of the residuals it takes.
    scale: f64,
    /// The last update's 2-norm.
    norm: f64,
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
        let [t, xi, r, star, diagonal] = s.vectors.map(|v| scratch.device(0, v));
        let [iterates, residuals] = s.ring.map(|v| scratch.device(0, v));
        let [staging, step] = s.host.map(|v| Some(scratch.pinned(0, v)));
        let mut new = Solver {
            cut,
            t,
            xi,
            r,
            star,
            diagonal,
            eps: scratch.device(0, s.eps),
            iterates,
            residuals,
            gram: scratch.device(0, s.gram),
            coefficients: scratch.device(0, s.coefficients),
            singular: scratch.device(0, s.singular),
            staging,
            step,
            h_gram: Some(scratch.pinned(0, s.h_gram)),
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

    /// `1 / D′` for [`Levers::diagonal`].
    pub fn set_diagonal(&mut self, held: &mut Held<'_>, inverse: &[f64]) -> Status {
        let mut h = home(&mut self.staging)?;
        for (h, x) in h.iter_mut().zip(inverse) {
            *h = -x;
        }
        let up = held.gpu(0).stream().upload(&mut self.diagonal, h)?;
        self.staging = Some(up.sync()?);
        Ok(())
    }

    /// `A t = −ξ` from `guess`, or from 0, into `t`, until the Jacobi
    /// update's largest element, `max |r / D|`, is under `tolerance`.
    #[allow(clippy::too_many_arguments, reason = "a prototype's one call")]
    pub fn column(
        &mut self,
        held: &mut Held<'_>,
        rings: &[&ForkStream],
        sigma: &mut Sigma<'_, '_>,
        (levers, tolerance): (Levers, f64),
        d_inv: &[f64],
        xi: &[f64],
        guess: Option<&Guess>,
        t: &mut [f64],
    ) -> Result<Solved> {
        let start = Instant::now();
        let mut out = Solved::default();
        {
            let gpu = held.gpu(0);
            let mut h = home(&mut self.staging)?;
            h.copy_from_slice(xi);
            h = gpu.stream().upload(&mut self.xi, h)?.sync()?;
            match guess {
                None => {
                    gpu.stream().zero(&mut self.t)?;
                    gpu.stream().copy_device(&mut self.r, &self.xi)?;
                }
                Some(guess) => {
                    h.copy_from_slice(&guess.t);
                    h = gpu.stream().upload(&mut self.t, h)?.sync()?;
                    h.copy_from_slice(&guess.r);
                    h = gpu.stream().upload(&mut self.r, h)?.sync()?;
                }
            }
            self.staging = Some(h);
        }
        let mut cursor = Cursor {
            cap: levers.space.min(self.space),
            size: 0,
            head: 0,
            scale: 1.0,
            norm: 1.0,
        };
        let column = Block::whole(&[self.cut.column()]);
        loop {
            out.turns += 1;
            if out.turns > 100 {
                return Err(Error::max_iterations_exceeded(format!(
                    "{levers:?}: 100 turns, {:?}",
                    out.updates
                )));
            }
            if out.turns > 1 {
                sigma.apply(held, rings, &self.t, &mut self.r)?;
                out.sigmas += 1;
                let (xi, r) = ((&self.xi, &column), (&mut self.r, &column));
                permute(held.gpu(0), 1.0, xi, 1.0, r)?;
            }
            if levers.diagonal {
                // The stop is D's measure whatever the step divides by, and
                // a step by another diagonal can raise it, so the solve
                // ends at the t measured.
                let h = home(&mut self.step)?;
                let h = held.gpu(0).stream().download(h, &self.r)?.sync()?;
                let largest =
                    (h.iter().zip(d_inv)).fold(0.0_f64, |most, (r, d)| most.max((r * d).abs()));
                self.step = Some(h);
                out.updates.push(largest);
                if largest < tolerance && out.turns > 1 {
                    break;
                }
                self.update(held.gpu(0), levers, &mut cursor, &mut out)?;
                continue;
            }
            let largest = self.update(held.gpu(0), levers, &mut cursor, &mut out)?;
            out.updates.push(largest);
            // A start's first residual is the donors' equations', each off
            // by its own solve's: only a sigma's ends the solve.
            if largest < tolerance && (out.turns > 1 || guess.is_none()) {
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

    /// One turn from the residual in `r`: the preconditioned update and the
    /// DIIS step; the update's largest element, by D `max |r / D|`.
    fn update(
        &mut self,
        gpu: &GpuResources,
        levers: Levers,
        cursor: &mut Cursor,
        out: &mut Solved,
    ) -> Result<f64> {
        let (o, v, l2, column) = (self.cut.o, self.cut.v, self.cut.l2(), self.cut.column());
        let whole = Block::whole(&[column]);
        if levers.diagonal {
            let n = i32::try_from(column).map_err(|_| Error::config("past an i32"))?;
            gpu.dgmm(LEFT, n, 1, &self.r, n, &self.diagonal, &mut self.star, n)?;
            gpu.stream().copy_device(&mut self.r, &self.star)?;
            permute(gpu, 1.0, (&self.r, &whole), 1.0, (&mut self.t, &whole))?;
        } else {
            let (mut t2, mut t1) = split_at_mut(&mut self.t, l2);
            let (e_occ, e_vir) = (part(&self.eps, 0, o), part(&self.eps, o, v));
            (self.jacobi).update(gpu, &e_occ, &e_vir, &mut self.r, &mut t1, &mut t2)?;
        }
        let down = gpu.stream().download(home(&mut self.step)?, &self.r)?;
        let alpha = if levers.scaled {
            1.0 / (cursor.norm * cursor.norm)
        } else {
            1.0
        };
        let (slot, held) = cursor.advance();
        self.extrapolate(gpu, (slot, held, cursor.cap), cursor.scale, alpha)?;
        gpu.stream().copy_device(&mut self.t, &self.star)?;
        let flag = gpu
            .stream()
            .download(home(&mut self.flag)?, &self.singular)?;
        let gram = gpu.stream().download(home(&mut self.h_gram)?, &self.gram)?;
        let (h_step, (h_flag, h_gram)) = down.join(flag.join(gram)?)?.sync()?;
        let largest = max_abs(&h_step);
        let norm = h_step.iter().map(|x| x * x).sum::<f64>().sqrt();
        if h_flag[0] != 0 && norm > 0.0 {
            let most = (0..held).fold(0.0_f64, |m, i| m.max(h_gram[i * cursor.cap + i]));
            out.restarts.push(Restart {
                turn: out.turns,
                held,
                norm,
                largest: (most / alpha).sqrt() / cursor.scale,
                pivots: pivots(&h_gram, held, cursor.cap),
            });
            (cursor.size, cursor.head) = (0, 0);
            if !levers.scaled {
                cursor.scale = 1.0 / norm;
            }
        }
        cursor.norm = norm;
        (self.step, self.flag, self.h_gram) = (Some(h_step), Some(h_flag), Some(h_gram));
        Ok(largest)
    }

    /// The pair `(t, r)` into the ring's column `slot`, the Gram of the
    /// `held` ones times `alpha`, its solve, and `Σ_i c_i t_i` into `star`.
    fn extrapolate(
        &mut self,
        gpu: &GpuResources,
        (slot, held, cap): (usize, usize, usize),
        scale: f64,
        alpha: f64,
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
        gpu.gemm(
            OP_T,
            OP_N,
            m,
            m,
            n,
            alpha,
            &of,
            n,
            &of,
            n,
            0.0,
            &mut self.gram,
            ld,
        )?;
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

    /// `(max |r / D|, max |r|)` of `r = A t + ξ` formed afresh by the
    /// sigma at `t`.
    pub fn residual(
        &mut self,
        held: &mut Held<'_>,
        rings: &[&ForkStream],
        sigma: &mut Sigma<'_, '_>,
        d_inv: &[f64],
        xi: &[f64],
        t: &[f64],
    ) -> Result<(f64, f64)> {
        let mut h = home(&mut self.staging)?;
        h.copy_from_slice(t);
        self.staging = Some(held.gpu(0).stream().upload(&mut self.t, h)?.sync()?);
        sigma.apply(held, rings, &self.t, &mut self.r)?;
        let h = home(&mut self.staging)?;
        let h = held.gpu(0).stream().download(h, &self.r)?.sync()?;
        let most = (h.iter().zip(xi).zip(d_inv)).fold((0.0_f64, 0.0_f64), |m, ((s, x), d)| {
            let r = s + x;
            (m.0.max((r * d).abs()), m.1.max(r.abs()))
        });
        self.staging = Some(h);
        Ok(most)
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

//! The run's follow of an instability (`[scf] follow_instability`).
//!
//! A converged follow's record, the orbital Hessian's lowest eigenvalue
//! by the Davidson, and the line search along its eigenvector.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{Density, JkSum};
use fb_orbital_opt::follow::{Follower, MAX_FOLLOWS, davidson_start};
use fb_orbital_opt::gdm::{GdmTenants, MAX_BACKTRACKS, MAX_ROTATION, rise_bar, shortened};
use fb_recipes::diis::Diis;

use super::decisions::{MAX_FOLLOW_ROTATION, not_converged};
use super::passes::{JkCall, jk_pass};
use super::{Run, home};
use crate::GPU0;
use crate::orbital_hessian::{HessianTenants, OrbitalHessian};
use crate::roothaan::closed_density;
use crate::turn::Turn;

impl<'a, J> Run<'_, 'a, '_, J>
where
    J: FnMut(&mut Held<'_>, (&[Density<'_>], bool), &mut [JkSum<'_, '_>]) -> Status,
{
    /// `[scf] follow_instability` (the crate doc's): a follow converged
    /// after is recorded, and ends the follows unless it lowered the
    /// energy, as the most follows do.
    pub(super) fn record_follow(&mut self) {
        let out = &mut *self.out;
        if let Some((lambda, before)) = self.taken.take() {
            let lowered = before - out.energy;
            out.followed[out.follows] = (lambda, lowered);
            out.follows += 1;
            log::info!(
                "scf: follow {}: converged at E = {:.12}, {lowered:.3e} Eh under the saddle \
                     point's",
                out.follows,
                out.energy
            );
            if lowered <= self.options.energy_tolerance {
                log::info!(
                    "scf: the follow did not lower the energy by more than [scf] \
                         energy_tolerance; the follows end"
                );
                self.follower = None;
            }
        }
        if out.follows == MAX_FOLLOWS && self.follower.is_some() {
            log::info!(
                "scf: {MAX_FOLLOWS} follows made, the most; the solution's stability is not \
                     checked again"
            );
            self.follower = None;
        }
    }

    /// The follow at the converged `turn`: the orbital Hessian's lowest
    /// eigenvalue, and under the tolerance the line search along its
    /// eigenvector. Whether the loop resumes, from the rotated orbitals
    /// by GDM or from the converged ones again, in place of publishing.
    ///
    /// # Errors
    /// An enqueue's, a read's or `jk`'s failure; `Numerical` for a failed
    /// eigensolve; `MaxIterationsExceeded` at `[scf] max_iterations`.
    pub(super) fn follow(&mut self, turn: &Turn) -> Result<bool> {
        let Some((mut f, mut p)) = self.follower.take() else {
            return Ok(false);
        };
        let Some((mut tenants, m)) = self.gdm.take() else {
            self.follower = Some((f, p));
            return Ok(false);
        };
        let (n, n_beta) = (self.n, self.n_beta);
        let tolerance = f.follow.tolerance;
        let lambda = self.follow_davidson(&mut f, &mut p, turn)?;
        let Some(lambda) = lambda.filter(|&lambda| lambda < -tolerance) else {
            if let Some(lambda) = lambda {
                log::info!(
                    "scf: stable: the orbital Hessian's lowest eigenvalue {lambda:.6e} is \
                         above -{tolerance:.1e}"
                );
            }
            self.follower = Some((f, p));
            return Ok(false);
        };
        let e0 = self.out.energy;
        let lower = self.follow_search(&f, &mut tenants, lambda, e0)?;
        if let Some((_, energy)) = lower {
            // GDM from the rotated orbitals: an energy
            // descent, which cannot climb back to the
            // saddle point it left, as DIIS can.
            log::info!(
                "scf: follow {}: E = {energy:.12}, {:.3e} Eh under the saddle \
                             point's; GDM from here",
                self.out.follows + 1,
                e0 - energy
            );
            self.taken = Some((lambda, e0));
            self.resumed = Some((*turn, (tenants, m)));
            self.last_energy = energy;
            self.follower = Some((f, p));
        } else {
            // No lower energy along x: the converged
            // orbitals back, and the loop converges again
            // from them to publish.
            log::info!(
                "scf: [scf] follow_instability: no energy under {e0:.12} along \
                             the eigenvector in {MAX_BACKTRACKS} trials; the follows end"
            );
            self.gdm = Some((tenants, m));
            let (gpu, lp) = (self.held.gpu(GPU0), &mut self.lp);
            gpu.stream().copy_device(&mut *lp.c, &lp.f_star)?;
            closed_density(gpu, n, n_beta, &*lp.c, &mut *lp.d)?;
            self.last_energy = e0;
        }
        // The loop resumes from C, the DIIS ring and GDM's
        // history reset.
        self.diis = Diis::new(self.options.diis_history);
        (self.cols, self.pass) = (self.n_alpha, self.after_roothaan);
        (self.from_factor, self.since) = (false, self.iteration);
        Ok(true)
    }

    /// The follow's Davidson at the converged `turn`: the converged
    /// orbitals on gpu0, canonical in F as built, M's diagonal there
    /// formed on the host in `p`, and its lowest pairs in `f`, its
    /// product by passes of at most the width. The lowest eigenvalue, or
    /// `None` when the Davidson did not converge, which is recorded.
    ///
    /// # Errors
    /// An enqueue's, a read's or `jk`'s failure; `Numerical` for a failed
    /// eigensolve.
    fn follow_davidson(
        &mut self,
        f: &mut Follower<'_>,
        p: &mut HessianTenants<'_>,
        turn: &Turn,
    ) -> Result<Option<f64>> {
        let (n, n_beta, lp) = (self.n, self.n_beta, &mut self.lp);
        lp.publish(self.held.gpu(GPU0), turn)?;
        let h_info = home(&mut self.h_info);
        let h_info = p.host_gaps(self.held, (&*lp.epsilon, &lp.info), h_info)?;
        self.h_info = Some(h_info);
        let (gaps_h, inverse_h) = p.host_diagonal();
        let (v, no) = (n - n_beta, n * n_beta);
        let vo = v * n_beta;
        let (gaps, prec) = (part(&p.diagonal, 0, vo), part(&p.diagonal, vo, vo));
        let c = (part(&*lp.c, 0, no), part(&*lp.c, no, n * v));
        let hessian = OrbitalHessian::new((n, n_beta), c, gaps, &p.h_weights);
        let start = davidson_start(gaps_h, inverse_h, f.follow.roots);
        let w = p.sums.len();
        let (left, half, sums) = (&mut p.left, &mut p.half, &mut p.sums[..]);
        let jk = &mut self.jk;
        let mut product = |held: &mut Held<'_>,
                           columns: &[usize],
                           input: &Part<'_, f64>,
                           output: &mut PartMut<'_, f64>,
                           fp32: bool|
         -> Status {
            for (c0, pass) in (0..).step_by(w).zip(columns.chunks(w)) {
                let mc = pass.len();
                hessian.with_fp32(fp32).apply(
                    held,
                    &mut *jk,
                    (&mut *left, &mut *half, &mut *sums),
                    (&part(input, c0 * vo, mc * vo), mc),
                    &mut part_mut(output, c0 * vo, mc * vo),
                )?;
            }
            Ok(())
        };
        let solved = f.lowest(self.held, &mut product, (&start.0, start.1), &prec)?;
        // A Davidson that did not converge leaves the converged
        // solution standing, its stability unchecked.
        Ok(match solved {
            Ok((values, largest, iterations)) => {
                log::info!(
                    "scf: the orbital Hessian's lowest eigenvalues {values:.8?} Eh, \
                             largest residual {largest:.2e}, {iterations} Davidson iterations"
                );
                Some(values[0])
            }
            Err(e) => {
                log::warn!(
                    "{}; the follow is skipped and the converged solution stands, its \
                             stability unchecked",
                    e.message
                );
                self.out.follow_unconverged = true;
                None
            }
        })
    }

    /// The line search along `f`'s eigenvector of eigenvalue `lambda`,
    /// from the converged orbitals of energy `e0`, kept in F*'s tenant:
    /// GDM's rotation in `g` and backtracking, in u = t². The lowest
    /// trial's t and energy, its orbitals in C, or `None` when no trial
    /// was lower.
    ///
    /// # Errors
    /// An enqueue's, a read's or `jk`'s failure; `Numerical` for a failed
    /// eigensolve; `MaxIterationsExceeded` at `[scf] max_iterations`.
    #[expect(
        clippy::float_cmp,
        reason = "whether the lowest trial is the last one, the same stored number"
    )]
    fn follow_search(
        &mut self,
        f: &Follower<'_>,
        g: &mut GdmTenants<'a>,
        lambda: f64,
        e0: f64,
    ) -> Result<Option<(f64, f64)>> {
        let (n, n_alpha, n_beta) = (self.n, self.n_alpha, self.n_beta);
        let (lp, options) = (&mut self.lp, self.options);
        self.held
            .gpu(GPU0)
            .stream()
            .copy_device(&mut lp.f_star, &*lp.c)?;
        let mut t = MAX_ROTATION;
        // The lowest trial so far, its t and energy; the last
        // trial's t.
        let mut lower: Option<(f64, f64)> = None;
        let mut last = t;
        for _ in 0..MAX_BACKTRACKS {
            let gpu = self.held.gpu(GPU0);
            g.rotate_along(
                gpu,
                (n, n_beta),
                (t, &f.vectors),
                &lp.f_star,
                [&mut lp.t1, &mut lp.t2],
                &mut lp.work,
                &mut *lp.c,
            )?;
            closed_density(gpu, n, n_beta, &*lp.c, &mut *lp.d)?;
            let trial = JkCall {
                pass: self.after_roothaan,
                cols: n_alpha,
                fp32: false,
            };
            jk_pass(&mut self.jk, self.held, lp, n, n_alpha, n_beta, trial)?;
            let gpu = self.held.gpu(GPU0);
            lp.fock(gpu, n, self.after_roothaan)?;
            let on = gpu.stream();
            let read = on
                .download(home(&mut self.h_scalars), &lp.scalars)?
                .join(on.download(home(&mut self.h_info), &part(g.info(), 0, 1))?)?;
            let (h_scalars, h_info) = turn_read!(read)?;
            let (flag, energy, residual) = (h_info[0], h_scalars[0] + self.e_nuc, h_scalars[1]);
            (self.h_scalars, self.h_info) = (Some(h_scalars), Some(h_info));
            if flag != 0 {
                return Err(Error::numerical(format!(
                    "scf: [scf] follow_instability's rotation: the syevd of κᵀκ: \
                                 info = {flag}"
                )));
            }
            let rise = energy - e0;
            log::info!(
                "scf: iteration {:3}  E = {energy:.12}  dE = {rise:+.3e}  \
                             (follow {} along λ = {lambda:.6e}, t = {t:.4})",
                self.iteration,
                self.out.follows + 1
            );
            (self.out.energy, self.out.residual) = (energy, residual.sqrt());
            self.iteration += 1;
            self.out.iterations = self.iteration;
            last = t;
            if self.iteration >= options.max_iterations {
                let (iteration, norm) = (self.iteration, self.out.residual);
                return Err(not_converged(&options, iteration, rise, norm));
            }
            let bar = rise_bar(n, e0);
            match lower {
                // Lower than the best by more than the
                // rounding: kept, and the step doubled while
                // it stays under the largest follow.
                Some((_, best)) if energy >= best - bar => break,
                _ if rise < -bar => {
                    lower = Some((t, energy));
                    if 2.0 * t > MAX_FOLLOW_ROTATION {
                        break;
                    }
                    t *= 2.0;
                }
                // E(u) = E₀ + 2λ t² u + c u² through the trial
                // at u = 1: its minimum, between a tenth and a
                // half.
                _ => t *= shortened(rise, 2.0 * lambda * t * t).sqrt(),
            }
        }
        // The lowest trial's orbitals, if the last was not it.
        if let Some((best, _)) = lower.filter(|&(best, _)| best != last) {
            let gpu = self.held.gpu(GPU0);
            g.rotate_along(
                gpu,
                (n, n_beta),
                (best, &f.vectors),
                &lp.f_star,
                [&mut lp.t1, &mut lp.t2],
                &mut lp.work,
                &mut *lp.c,
            )?;
            closed_density(gpu, n, n_beta, &*lp.c, &mut *lp.d)?;
        }
        Ok(lower)
    }
}

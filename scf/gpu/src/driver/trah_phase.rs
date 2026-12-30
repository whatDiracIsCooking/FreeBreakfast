//! The run's TRAH turns: the trials, a rejected one's shorter step and an
//! accepted one's macro-iteration.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{Part, PartMut, part};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{Density, JkSum};
use fb_orbital_opt::gdm::{GdmTenants, MAX_BACKTRACKS, Minimiser, rise_bar};
use fb_orbital_opt::trah::{INITIAL_RADIUS, Newton, SHRINK, Scaled, Trah};

use super::decisions::{not_converged, radius_after};
use super::passes::{JkCall, jk_pass};
use super::{Run, home};
use crate::GPU0;
use crate::orbital_hessian::{HessianTenants, OrbitalHessian};
use crate::roothaan::closed_density;

/// A descent's trial as read: its total energy, `‖e‖`, and the energy's
/// change from its reference's.
#[derive(Clone, Copy)]
struct Trial {
    energy: f64,
    norm: f64,
    change: f64,
}

/// TRAH's accepted reference: its energy, its eigenpair and the step
/// taken from it.
#[derive(Clone, Copy)]
struct Reference {
    energy: f64,
    newton: Newton,
    step: Scaled,
}

/// TRAH's trust region between its trials: the reference, the radius, and
/// the trials rejected in a row.
struct TrustRegion {
    reference: Option<Reference>,
    radius: f64,
    rejected: usize,
}

impl<'r, 'a, J> Run<'r, 'a, '_, J>
where
    J: FnMut(&mut Held<'_>, (&[Density<'_>], bool), &mut [JkSum<'_, '_>]) -> Status,
{
    /// TRAH to convergence in `t` and its product's `p`, from the
    /// hand-off's orbitals in GDM's `tenants` and `m`, which go back to
    /// their slot.
    ///
    /// # Errors
    /// An enqueue's, a read's or `jk`'s failure; `Numerical` for a failed
    /// eigensolve, the trust region finding no lower energy or the
    /// Davidson stagnating; `MaxIterationsExceeded` at `[scf]
    /// max_iterations`.
    pub(super) fn trah_phase(
        &mut self,
        t: &mut Trah<'_>,
        p: &mut HessianTenants<'_>,
        mut tenants: GdmTenants<'a>,
        mut m: Minimiser<'r>,
    ) -> Status {
        let g = &mut tenants;
        // The reference's energy and eigenpair, the step taken
        // from it, the radius, and the trials rejected in a row.
        let mut region = TrustRegion {
            reference: None,
            radius: INITIAL_RADIUS,
            rejected: 0,
        };
        loop {
            let trial;
            (m, trial) = self.trah_trial(g, m, region.reference.map(|r| r.energy))?;
            let Some(trial) = trial else {
                self.gdm = Some((tenants, m));
                return Ok(());
            };
            if let Some(from) = region.reference {
                let bar = rise_bar(self.n, from.energy);
                if trial.change > bar {
                    self.trah_shorten(t, g, &mut region, &from, trial.change)?;
                    continue;
                }
                region.radius = radius_after(region.radius, &from.step, trial.change, bar);
                self.out.largest_rise = self.out.largest_rise.max(trial.change);
                log::debug!(
                    "scf: TRAH: the ratio {:.3}, the trust radius {:.3e}",
                    trial.change / (4.0 * from.step.predicted),
                    region.radius
                );
            }
            self.trah_macro(t, p, g, &mut region, &trial)?;
        }
    }

    /// One TRAH trial: the J/K call at C's occupied columns, the Fock
    /// matrix made pseudo-canonical in `g`, and its read, logged and
    /// recorded against the reference's energy `e_ref`. `m` handed back,
    /// and the trial, or `None` once converged.
    ///
    /// # Errors
    /// An enqueue's, the read's or `jk`'s failure; `Numerical` for a
    /// failed eigensolve; `MaxIterationsExceeded` at `[scf]
    /// max_iterations`.
    fn trah_trial(
        &mut self,
        g: &mut GdmTenants<'a>,
        m: Minimiser<'r>,
        e_ref: Option<f64>,
    ) -> Result<(Minimiser<'r>, Option<Trial>)> {
        let (n, n_alpha, n_beta) = (self.n, self.n_alpha, self.n_beta);
        let (lp, options, iteration) = (&mut self.lp, self.options, self.iteration);
        let gpu = self.held.gpu(GPU0);
        closed_density(gpu, n, n_beta, &*lp.c, &mut *lp.d)?;
        let trial = JkCall {
            pass: self.after_roothaan,
            cols: n_alpha,
            fp32: false,
        };
        jk_pass(&mut self.jk, self.held, lp, n, n_alpha, n_beta, trial)?;
        let gpu = self.held.gpu(GPU0);
        lp.fock(gpu, n, self.after_roothaan)?;
        g.canonical(gpu, (n, n_beta), (&lp.f, &*lp.c), &mut lp.t1, &mut lp.work)?;
        let (m, h_scalars) = m.read_flags(gpu, g, (home(&mut self.h_scalars), &lp.scalars))?;
        let energy = h_scalars[0] + self.e_nuc;
        let norm = h_scalars[1].sqrt();
        self.h_scalars = Some(h_scalars);
        let change = energy - e_ref.unwrap_or(self.last_energy);
        log::info!(
            "scf: iteration {iteration:3}  E = {energy:.12}  dE = {change:+.3e}  \
                             |e| = {norm:.3e}  (TRAH)"
        );
        (self.out.energy, self.out.residual) = (energy, norm);
        self.iteration += 1;
        self.out.iterations = self.iteration;
        if change.abs() < options.energy_tolerance && norm < options.commutator_tolerance {
            let rise = e_ref.map_or(0.0, |_| change);
            self.out.largest_rise = self.out.largest_rise.max(rise);
            log::info!(
                "scf: TRAH converged: {} macro-iterations, {} J/K calls",
                self.out.macro_iterations,
                self.passes.get()
            );
            return Ok((m, None));
        }
        if self.iteration >= options.max_iterations {
            return Err(not_converged(&options, self.iteration, change, norm));
        }
        Ok((
            m,
            Some(Trial {
                energy,
                norm,
                change,
            }),
        ))
    }

    /// A TRAH trial rejected, its energy risen by `change` over the
    /// reference `from`'s: the same eigenvector, shorter, in a radius
    /// shrunk in `region`, and the orbitals rotated along it in `g`.
    ///
    /// # Errors
    /// An enqueue's or a read's failure; `Numerical` at
    /// [`MAX_BACKTRACKS`] trials rejected in a row.
    fn trah_shorten(
        &mut self,
        t: &mut Trah<'_>,
        g: &mut GdmTenants<'a>,
        region: &mut TrustRegion,
        from: &Reference,
        change: f64,
    ) -> Status {
        let (n, n_beta, lp) = (self.n, self.n_beta, &mut self.lp);
        let e_ref = from.energy;
        // Rejected: the same eigenvector, shorter.
        region.rejected += 1;
        if region.rejected >= MAX_BACKTRACKS {
            return Err(Error::numerical(format!(
                "scf: TRAH found no energy under {e_ref:.12} in \
                                         {MAX_BACKTRACKS} trials, the trust radius {:.2e}",
                region.radius
            )));
        }
        region.radius = SHRINK * from.step.length;
        let radius = region.radius;
        let s = t.within(self.held.gpu(GPU0), &from.newton, radius)?;
        log::info!(
            "scf: iteration {} rejected: its energy rose {change:.3e} \
                                     against a predicted {:.3e}; the trust radius {radius:.3e}",
            self.iteration - 1,
            4.0 * s.predicted
        );
        region.reference = Some(Reference { step: s, ..*from });
        g.rotate_along(
            self.held.gpu(GPU0),
            (n, n_beta),
            (s.t, &part(&t.vectors, 1, (n - n_beta) * n_beta)),
            &lp.f_star,
            [&mut lp.t1, &mut lp.t2],
            &mut lp.work,
            &mut *lp.c,
        )
    }

    /// A TRAH trial accepted, and the macro-iteration at it: the
    /// reference's orbitals kept, M's gaps on gpu0 in `p`, the Davidson
    /// over the augmented Hessian in `t`, the step within `region`'s
    /// radius, and the orbitals rotated along it in `g`.
    ///
    /// # Errors
    /// An enqueue's, a read's or `jk`'s failure; `Numerical` for the
    /// Davidson stagnating.
    fn trah_macro(
        &mut self,
        t: &mut Trah<'_>,
        p: &mut HessianTenants<'_>,
        g: &mut GdmTenants<'a>,
        region: &mut TrustRegion,
        trial: &Trial,
    ) -> Status {
        let (n, n_beta, lp) = (self.n, self.n_beta, &mut self.lp);
        let radius = region.radius;
        // Accepted: the reference, its pseudo-canonical
        // orbitals kept in F*'s tenant, and its eigenpair.
        region.rejected = 0;
        self.held
            .gpu(GPU0)
            .stream()
            .copy_device(&mut lp.f_star, g.frame().0)?;
        // M at the reference: its gaps and their floored
        // inverse, the preconditioner's tail, on gpu0 from
        // the frame's ε, and its product, one J/K call a
        // column.
        let (c_pc, epsilon, gradient, constants) = g.frame();
        p.device_gaps(self.held.gpu(GPU0), (epsilon, constants))?;
        let (v, no) = (n - n_beta, n * n_beta);
        let vo = v * n_beta;
        let (gaps, inverse) = (part(&p.diagonal, 0, vo), part(&p.diagonal, vo, vo));
        let f = part(gradient, 0, vo);
        let c = (part(c_pc, 0, no), part(c_pc, no, n * v));
        let hessian = OrbitalHessian::new((n, n_beta), c, gaps, &p.h_weights);
        let (left, half, sums) = (&mut p.left, &mut p.half, &mut p.sums[..]);
        let jk = &mut self.jk;
        let mut product = |held: &mut Held<'_>,
                           columns: &[usize],
                           input: &Part<'_, f64>,
                           output: &mut PartMut<'_, f64>,
                           fp32: bool| {
            hessian.with_fp32(fp32).apply(
                held,
                &mut *jk,
                (&mut *left, &mut *half, &mut *sums),
                (input, columns.len()),
                output,
            )
        };
        let newton = t.solve(
            self.held,
            "scf: TRAH",
            &mut product,
            (&f, &inverse),
            trial.norm,
        )?;
        self.out.macro_iterations += 1;
        let s = t.within(self.held.gpu(GPU0), &newton, radius)?;
        log::info!(
            "scf: TRAH macro-iteration {}: mu = {:.6e}, {} micro-iterations, \
                             |r| = {:.2e}; the step {:.3e} in the trust radius {radius:.3e}, \
                             predicting {:+.3e}",
            self.out.macro_iterations,
            newton.mu,
            newton.micro,
            newton.residual,
            s.length,
            4.0 * s.predicted
        );
        region.reference = Some(Reference {
            energy: trial.energy,
            newton,
            step: s,
        });
        g.rotate_along(
            self.held.gpu(GPU0),
            (n, n_beta),
            (s.t, &part(&t.vectors, 1, (n - n_beta) * n_beta)),
            &lp.f_star,
            [&mut lp.t1, &mut lp.t2],
            &mut lp.work,
            &mut *lp.c,
        )
    }
}

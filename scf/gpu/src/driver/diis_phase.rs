//! The run's DIIS turns and the host's decisions on each.
//!
//! A turn's J/K call and its work on gpu0, its read and record, the
//! hand-off to GDM or TRAH, and the subspace's resets.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_integrals::df_eri::{Density, JkSum};
use fb_orbital_opt::gdm::Algorithm;

use super::decisions::not_converged;
use super::passes::{JkCall, jk_pass, read_turn};
use super::{Descent, Run, home};
use crate::diis::drop_the_guess;
use crate::turn::Turn;
use crate::{Accelerator, GPU0};

/// What a DIIS turn's read left the host to decide on.
struct DiisRead {
    /// `‖e‖`.
    norm: f64,
    /// The energy's change from the last turn's.
    change: f64,
    converged: bool,
    /// Whether the DIIS solve found its subspace singular.
    singular: bool,
}

impl<'r, 'a, J> Run<'r, 'a, '_, J>
where
    J: FnMut(&mut Held<'_>, (&[Density<'_>], bool), &mut [JkSum<'_, '_>]) -> Status,
{
    /// DIIS's turns, until one converges or hands off: the turn, and at a
    /// hand-off GDM's tenants and host side.
    ///
    /// # Errors
    /// An enqueue's, a read's or `jk`'s failure; `Numerical` for a failed
    /// eigensolve; `MaxIterationsExceeded` at `[scf] max_iterations`.
    pub(super) fn diis_phase(&mut self) -> Result<(Turn, Option<Descent<'a, 'r>>)> {
        loop {
            let turn = self.diis_turn()?;

            // The turn's read and the host's decisions on it,
            // to the iteration's end.
            let _read = scope!("read");
            let read = self.diis_read()?;
            if read.converged {
                return Ok((turn, None));
            }
            if self.iteration >= self.options.max_iterations {
                let (iteration, change) = (self.iteration, read.change);
                return Err(not_converged(&self.options, iteration, change, read.norm));
            }
            if let Some(x) = self.hand_off(read.norm) {
                return Ok((turn, Some(x)));
            }
            self.diis_restart(&read);
        }
    }

    /// One DIIS turn's J/K call and the rest of the turn on gpu0.
    ///
    /// # Errors
    /// An enqueue's or `jk`'s failure.
    fn diis_turn(&mut self) -> Result<Turn> {
        let (n, n_alpha, n_beta) = (self.n, self.n_alpha, self.n_beta);
        let diis_turn = self.diis.advance();
        // J and K of the carried D, from its factor: the
        // manager's, into this step's scratch on gpu0.
        let call = JkCall {
            pass: self.pass,
            cols: self.cols,
            fp32: self.fp32,
        };
        jk_pass(
            &mut self.jk,
            self.held,
            &mut self.lp,
            n,
            n_alpha,
            n_beta,
            call,
        )?;
        // The rest of the turn, on gpu0.
        let turn = Turn {
            n,
            n_alpha,
            n_beta,
            pass: self.pass,
            diis: diis_turn,
        };
        self.lp.turn(self.held.gpu(GPU0), &turn)?;
        (self.cols, self.pass) = (n_alpha, self.after_roothaan);
        Ok(turn)
    }

    /// A DIIS turn's read, logged and recorded: whether it converged, and
    /// what the host decides on next.
    ///
    /// # Errors
    /// An enqueue's or the read's failure; `Numerical` for a failed
    /// eigensolve.
    fn diis_read(&mut self) -> Result<DiisRead> {
        let (options, iteration) = (self.options, self.iteration);
        let (h_scalars, h_singular, h_info) = read_turn(
            self.held,
            &self.lp,
            home(&mut self.h_scalars),
            home(&mut self.h_singular),
            home(&mut self.h_info),
            iteration,
        )?;
        let energy = h_scalars[0] + self.e_nuc;
        let norm = h_scalars[1].sqrt();
        let singular = h_singular[0] != 0;
        (self.h_scalars, self.h_singular, self.h_info) =
            (Some(h_scalars), Some(h_singular), Some(h_info));
        let change = energy - self.last_energy;
        log::info!(
            "scf: iteration {iteration:3}  E = {energy:.12}  dE = {change:+.3e}  \
                         |e| = {norm:.3e}"
        );
        if options.accelerator == Accelerator::EdiisCdiis {
            // The blend's weight on EDIIS, from the norm the
            // device read off the Gram: the same ‖e‖.
            let w = match norm {
                e if e > options.ediis_above => 1.0,
                e if e < options.cdiis_below => 0.0,
                e => e / options.ediis_above,
            };
            log::debug!("scf: iteration {iteration:3}  EDIIS weight {w:.3}");
        }
        // Never on an fp32 pass: the converged loop's are fp64;
        // and never on a descent's first turn.
        let converged = !self.fp32
            && iteration > self.since
            && change.abs() < options.energy_tolerance
            && norm < options.commutator_tolerance;
        (self.out.energy, self.out.residual, self.last_energy) = (energy, norm, energy);
        if iteration == 0 {
            self.out.first_residual = norm;
        }
        self.iteration += 1;
        self.out.iterations = self.iteration;
        self.out.fp32_iterations += usize::from(self.fp32);
        Ok(DiisRead {
            norm,
            change,
            converged,
            singular,
        })
    }

    /// GDM's hand-off at the residual `norm`: after the guess's Roothaan
    /// step, or at the bar or the cap; never back. GDM's tenants and host
    /// side at a hand-off.
    fn hand_off(&mut self, norm: f64) -> Option<Descent<'a, 'r>> {
        let (options, iteration, since) = (self.options, self.iteration, self.since);
        let switch = match options.algorithm {
            Algorithm::Diis => None,
            Algorithm::Gdm => Some("[scf] algorithm = \"gdm\""),
            Algorithm::Trah => Some("[scf] algorithm = \"trah\""),
            Algorithm::DiisGdm | Algorithm::DiisTrah if norm < options.switch_below => {
                Some("the bar, [scf] switch_below")
            }
            Algorithm::DiisGdm | Algorithm::DiisTrah
                if iteration - since >= options.max_diis_iterations =>
            {
                Some("the cap, [scf] max_diis_iterations")
            }
            Algorithm::DiisGdm | Algorithm::DiisTrah => None,
        };
        if let Some(rule) = switch
            && let Some(x) = self.gdm.take()
        {
            log::info!(
                "scf: {} from iteration {iteration}, after {} DIIS turns, by \
                             {rule}: |e| = {norm:.3e}{}",
                if options.algorithm.trah() {
                    "TRAH"
                } else {
                    "GDM"
                },
                iteration - since,
                if self.fp32 {
                    "; the fp32 passes end"
                } else {
                    ""
                }
            );
            return Some(x);
        }
        None
    }

    /// The DIIS subspace after a turn that neither converged nor handed
    /// off: the guess's pair dropped, and a reset where the fp32 passes
    /// end or the solve found it singular.
    fn diis_restart(&mut self, read: &DiisRead) {
        let (options, iteration, norm) = (self.options, self.iteration, read.norm);
        let ediis = options.accelerator == Accelerator::EdiisCdiis;
        let rule = match self.fp32 {
            true if norm < options.fp32_until => Some("the bar, [scf] fp32_until"),
            true if self.out.fp32_iterations >= options.max_fp32_iterations => {
                Some("the cap, [scf] max_fp32_iterations")
            }
            _ => None,
        };
        // With EDIIS, the guess's pair dropped; a reset below
        // supersedes it.
        drop_the_guess(&mut self.diis, ediis, self.from_factor, iteration);
        if let Some(rule) = rule {
            // The switch: the subspace's fp32 builds dropped, at
            // the residual's scale as a singular restart is.
            log::info!(
                "scf: fp32 passes end after iteration {} by {rule}: |e| = {norm:.3e} \
                             against {:.1e}, {} fp32 turns of at most {}; DIIS reset, fp64 \
                             passes from iteration {iteration}",
                iteration - 1,
                options.fp32_until,
                self.out.fp32_iterations,
                options.max_fp32_iterations
            );
            self.fp32 = false;
            self.diis.reset(1.0 / norm);
        } else if read.singular {
            // The solve's pivot test is absolute and the Gram is
            // squares of the residuals: restart at the
            // residual's scale.
            log::info!("scf: DIIS subspace singular at iteration {iteration}; restarting");
            self.diis.reset(1.0 / norm);
        }
    }
}

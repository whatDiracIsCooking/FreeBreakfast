//! Runs the loop's macro iterations over the tenants, [`Tenants::solve`].

use std::time::Instant;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, fits_i32};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Part, part};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_orbital_opt::trah::{INITIAL_RADIUS, Newton, SHRINK, Scaled};

use super::{Over, Point, Start, Tenants};
use crate::relaxed_hessian::ResponseCounts;
use crate::solve::{
    CI_FLOOR, ENERGY_RISE, GPU0, Iteration, Options, Solution, TRUST_AGREEMENT, WEIGHTS_TOL,
    ci_tolerance_for, log_step, radius_after, resolved, scheduled,
};

impl<'t> Tenants<'t> {
    /// The state-averaged CASSCF of the roots the tenants were laid out
    /// for, over the manager `manager` of `dims` and `basis` (the SCF's,
    /// its J/K calls over every GPU, with the GPU guards and the
    /// manager's in `held`, as for [`EriManager::build_jk`], made at a
    /// least holding [`EriManager::active_space_least`]'s and
    /// `EriManager::jk_least(dims, (Some(n_core + n_act), 1), (2, ring))`),
    /// from the orbitals in `c` (`n_ao × n_mo`, the core, the active space
    /// and the virtuals), by the module's loop. `h` is the core
    /// Hamiltonian on gpu0, `e_nuc` the nuclear repulsion; `sigma` holds each iteration's H₀ and `response` each product's H′,
    /// both over `alpha` and `beta`, the device copies of the sets the
    /// tenants were laid out for. `weights` are the roots' (empty for
    /// equal ones); `ci_guess`, the roots' block in the full layout,
    /// starts the first CI in place of the solver's own guesses.
    ///
    /// On return `c` holds the solution's orbitals and `vectors` its CI
    /// vectors, root r at `[r L, (r + 1) L)` in the full layout.
    ///
    /// # Errors
    /// `InvalidConfig` for weights that are not `n_roots` non-negative
    /// numbers summing to 1 within 1e-12, or any beside
    /// `options.dynamic_weights` ([`resolved`]); `MaxIterationsExceeded` once
    /// `options.max_cycle` macro iterations have run; and the first error
    /// of the integrals, the CI, the Fock, the Hessians, TRAH or the
    /// rotation, or of an enqueue or a read.
    ///
    /// # Panics
    /// If an earlier solve's read failed, which took a host end with it;
    /// and as [`EriManager::build_jk`], if the manager's state is held
    /// elsewhere.
    #[debug_requires(
        eq!(h.len(), dims.n_ao * dims.n_ao) && eq!(dims.n_ao, self.shape.n_ao),
        "h is n_ao × n_ao over the AOs the tenants were laid out for"
    )]
    #[debug_requires(
        eq!(c.len(), self.shape.n_ao * self.shape.n_mo)
            && eq!(vectors.len(), self.shape.dim * self.shape.roots)
            && ci_guess.as_ref().is_none_or(|g| g.len() == vectors.len()),
        "C is n_ao × n_mo, and the vectors and a guess the roots' block"
    )]
    #[debug_requires(
        fits_i32!(self.shape.n_ao.checked_mul(self.shape.n_mo)),
        "C is a 32-bit extent"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager, the orbitals, the CI's sigmas and sets, the weights and the outputs"
    )]
    #[expect(clippy::too_many_lines, reason = "the loop, step by step")]
    pub fn solve(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (h, e_nuc): (Part<'_, f64>, f64),
        (sigma, response): (&mut Sigma, &mut Sigma<'t>),
        (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
        (weights, options): (&[f64], &Options),
        ci_guess: Option<Part<'_, f64>>,
        (c, vectors): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    ) -> Result<Solution> {
        let s = self.shape;
        let dynamic = options.dynamic_weights;
        let mut over = Over {
            manager,
            dims,
            basis,
            h,
            e_nuc,
            sets: (alpha, beta),
            weights: resolved(weights, s.roots, dynamic)?,
            dynamic,
        };
        let pairs = s.pairs;
        let (n, m) = (s.n_ao, s.n_mo);

        #[expect(clippy::disallowed_macros, reason = "one record a macro iteration")]
        let mut iterations: Vec<Iteration> = vec![];
        // The last accepted iteration's energy, and the step from it with
        // the Davidson's eigenpair, which a rejection searches again.
        let mut accepted: Option<f64> = None;
        let mut step: Option<(Scaled, Newton)> = None;
        let mut radius = INITIAL_RADIUS;
        // The schedule's inputs: the last iteration's ‖g‖ and energy (0
        // before the first, whose schedule is CI_LOOSEST anyway).
        let (mut last_norm, mut last_energy) = (f64::INFINITY, 0.0);
        // The last step's model gradient at its trial, |μ| ‖x‖: a step
        // along negative curvature lands where ‖g‖ is far above the last
        // (`docs/casscf.md`, "The loop").
        let mut trial_norm = 0.0_f64;
        // Whether the last accepted step's change agreed with its model,
        // the negative-curvature cut's ([`Tenants::negative_curvature_cut`]):
        // so before the first, and not after a rejection.
        let mut agreed = true;
        let mut guess = ci_guess;
        for cycle in 1..=options.max_cycle {
            let started = Instant::now();
            let passes = manager.passes();
            // 1. The integrals at C, H₀ into the sigma.
            let e_core = self.integrals(&over, held, &*c, sigma)?;

            // 2.–3. The CI from the last roots, or the guess, then the RDMs,
            // the energy and g.
            let floor = |energy: f64| ci_tolerance_for(options.conv_tol_grad, energy, CI_FLOOR);
            let tolerance = scheduled(floor(last_energy), last_norm, trial_norm);
            let start = match cycle {
                1 => Start::Guess(guess.take()),
                _ => Start::Last,
            };
            let mut point = self.point(
                &mut over,
                held,
                sigma,
                (&*c, e_core),
                tolerance,
                start,
                vectors,
            )?;
            let mut ci_iterations = point.roots.iterations;
            let ci_floor = floor(if cycle == 1 {
                point.energy
            } else {
                last_energy
            });
            let mut change = accepted.map_or(0.0, |e| point.energy - e);
            let converged = |p: &Point, change: f64, moved: f64| {
                accepted.is_some()
                    && change.abs() < options.conv_tol
                    && p.norm < options.conv_tol_grad
                    && moved < WEIGHTS_TOL
            };
            let mut moved = over.weights_change(&point.roots.energies);
            let mut done = converged(&point, change, moved);
            // The final CI: converged on a looser CI than the floor, the CI
            // again at these orbitals to the floor, warm from these roots.
            if done && tolerance > ci_floor {
                let start = Start::Last;
                point = self.point(
                    &mut over,
                    held,
                    sigma,
                    (&*c, e_core),
                    ci_floor,
                    start,
                    vectors,
                )?;
                ci_iterations += point.roots.iterations;
                change = accepted.map_or(0.0, |e| point.energy - e);
                moved = over.weights_change(&point.roots.energies);
                done = converged(&point, change, moved);
                log::debug!(
                    "mcscf: macro {cycle}: the final CI from {tolerance:.1e} to {ci_floor:.1e}: \
                     E {:.12} |g| {:.3e}",
                    point.energy,
                    point.norm
                );
            }
            (last_norm, last_energy) = (point.norm, point.energy);
            let mut record = Iteration {
                energy: point.energy,
                energy_change: change,
                gradient_norm: point.norm,
                weights_change: moved,
                trust_radius: radius,
                ci_iterations,
                micro_iterations: 0,
                hessian_products: 0,
                jk_passes: 0,
                step_jk_passes: 0,
                response: ResponseCounts::default(),
                response_tolerance: 0.0,
                seconds: 0.0,
                step_seconds: 0.0,
                accepted: true,
            };

            // 5. A rise rejects the trial: the same subspace, shorter.
            if let (false, Some(_), Some((s_last, newton))) = (done, accepted, step)
                && change > ENERGY_RISE
            {
                radius = SHRINK * s_last.length;
                let s_new = self.trah.within(held.gpu(GPU0), &newton, radius)?;
                step = Some((s_new, newton));
                trial_norm = newton.mu.abs() * s_new.length;
                record.accepted = false;
                agreed = false;
                record.trust_radius = radius;
                record.jk_passes = manager.passes() - passes;
                record.seconds = started.elapsed().as_secs_f64();
                iterations.push(record);
                log::info!(
                    "mcscf: macro {cycle:3}  E = {:.12}  dE = {change:+.3e}  |g| = {:.3e}  \
                     rejected; the step searched again in the trust radius {radius:.3e}",
                    point.energy,
                    point.norm
                );
                self.rotate(held, &pairs, (n, m), s_new.t, c)?;
                continue;
            }
            if let (Some(_), Some((s_last, _))) = (accepted, step) {
                radius = radius_after(radius, &s_last, change);
                record.trust_radius = radius;
                agreed = s_last.predicted < 0.0
                    && (change / s_last.predicted - 1.0).abs() < TRUST_AGREEMENT;
            }
            if done {
                record.jk_passes = manager.passes() - passes;
                record.seconds = started.elapsed().as_secs_f64();
                iterations.push(record);
                log::info!(
                    "mcscf: converged in {cycle} macro iterations: E = {:.12}  |g| = {:.3e}",
                    point.energy,
                    point.norm
                );
                return self.solution(
                    held,
                    sigma,
                    (alpha, beta),
                    point,
                    over.weights,
                    iterations,
                    vectors,
                );
            }
            // Dynamic weights set from the accepted roots, and the point
            // at them: the step from here, and the next trial, are at them.
            if let Some(d) = over.dynamic {
                over.weights = d.weights(&point.roots.energies);
                point = self.evaluate(&over, held, (&*c, e_core), point.roots, vectors)?;
                log::debug!(
                    "mcscf: macro {cycle}: the weights {:?}, moved {moved:.3e}: E {:.12} |g| {:.3e}",
                    over.weights,
                    point.energy,
                    point.norm
                );
            }
            accepted = Some(point.energy);
            held.gpu(GPU0)
                .stream()
                .copy_device(&mut self.c_accepted, &part(&*c, 0, n * m))?;

            // 6. The step over H̃ at C, and the trial C exp(κ(x)).
            let (stepping, step_passes) = (Instant::now(), manager.passes());
            let (newton, products, response_counts, response_tolerance) = self.newton(
                &over,
                held,
                (&*sigma, response),
                (&*c, &point),
                &*vectors,
                options.conv_tol_grad,
            )?;
            record.step_seconds = stepping.elapsed().as_secs_f64();
            record.step_jk_passes = manager.passes() - step_passes;
            let mut s_new = self.trah.within(held.gpu(GPU0), &newton, radius)?;
            if self.curvature_cut {
                s_new = self.cut(held, cycle, &newton, s_new, radius, agreed)?;
            }
            step = Some((s_new, newton));
            trial_norm = newton.mu.abs() * s_new.length;
            record.micro_iterations = newton.micro;
            record.hessian_products = products;
            record.response = response_counts;
            record.response_tolerance = response_tolerance;
            record.jk_passes = manager.passes() - passes;
            record.seconds = started.elapsed().as_secs_f64();
            iterations.push(record);
            log_step(cycle, &record);
            log::info!(
                "mcscf: macro {cycle:3}  E = {:.12}  dE = {change:+.3e}  |g| = {:.3e}  dw = \
                 {moved:.1e}  ci {}  micro {}  Hx {products}  step {:.3e} in {radius:.3e}, \
                 predicting {:+.3e}",
                point.energy,
                point.norm,
                ci_iterations,
                newton.micro,
                s_new.length,
                s_new.predicted
            );
            self.rotate(held, &pairs, (n, m), s_new.t, c)?;
        }
        Err(Error::max_iterations_exceeded(format!(
            "mcscf: not converged in {} macro iterations (the last |g| {last_norm:.3e})",
            options.max_cycle
        )))
    }
}

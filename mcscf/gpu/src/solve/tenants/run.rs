//! Runs the loop's macro iterations over the tenants, [`Tenants::solve`].

use std::time::Instant;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, fits_i32};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Part, part};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_orbital_opt::trah::{INITIAL_RADIUS, Newton, SHRINK, Scaled};

use super::point::Step;
use super::{Operands, Over, Point, Start, Tenants};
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
    /// `EriManager::jk_least(dims, (Some(n_core + n_act), 1), PassSize::new(2, ring))`),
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
        reason = "its callers are outside this file group"
    )]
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
        let dynamic = options.dynamic_weights;
        let over = Over {
            manager,
            dims,
            basis,
            h,
            e_nuc,
            sets: (alpha, beta),
            weights: resolved(weights, self.shape.roots, dynamic)?,
            dynamic,
        };
        let mut run = Operands {
            over,
            held,
            sigma,
            response,
            c,
            vectors,
            options,
        };
        let mut carried = Carried::new(ci_guess);
        for cycle in 1..=options.max_cycle {
            if let Some(point) = self.macro_iteration(&mut run, &mut carried, cycle)? {
                return self.solution(run, point, carried.iterations);
            }
        }
        let last_norm = carried.last_norm;
        Err(Error::max_iterations_exceeded(format!(
            "mcscf: not converged in {} macro iterations (the last |g| {last_norm:.3e})",
            options.max_cycle
        )))
    }

    /// Macro iteration `cycle` at the orbitals in `run`'s C, the module's 1.
    /// to 6.: the converged point, or `None` with the trial orbitals in C.
    fn macro_iteration<C, V>(
        &mut self,
        run: &mut Operands<'_, '_, '_, 't, C, V>,
        carried: &mut Carried<'_>,
        cycle: usize,
    ) -> Result<Option<Point>>
    where
        C: DeviceSliceMut<f64>,
        V: DeviceSliceMut<f64>,
    {
        let at = Cycle {
            number: cycle,
            started: Instant::now(),
            passes: run.over.manager.passes(),
        };
        // 1. The integrals at C, H₀ into the sigma.
        let e_core = self.integrals(&run.over, run.held, &*run.c, run.sigma)?;

        // 2.–3. The CI from the last roots, or the guess, then the RDMs,
        // the energy and g.
        let Trial {
            mut point,
            change,
            moved,
            done,
            ci_iterations,
        } = self.trial(run, carried, cycle, e_core)?;
        (carried.last_norm, carried.last_energy) = (point.norm, point.energy);
        let mut record = Iteration {
            energy: point.energy,
            energy_change: change,
            gradient_norm: point.norm,
            weights_change: moved,
            trust_radius: carried.radius,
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
        if let (false, Some(_), Some((s_last, newton))) = (done, carried.accepted, carried.step)
            && change > ENERGY_RISE
        {
            self.reject(run, carried, &at, record, &s_last, &newton)?;
            return Ok(None);
        }
        if let (Some(_), Some((s_last, _))) = (carried.accepted, carried.step) {
            carried.radius = radius_after(carried.radius, &s_last, change);
            record.trust_radius = carried.radius;
            carried.agreed =
                s_last.predicted < 0.0 && (change / s_last.predicted - 1.0).abs() < TRUST_AGREEMENT;
        }
        if done {
            record.jk_passes = run.over.manager.passes() - at.passes;
            record.seconds = at.started.elapsed().as_secs_f64();
            carried.iterations.push(record);
            log::info!(
                "mcscf: converged in {cycle} macro iterations: E = {:.12}  |g| = {:.3e}",
                point.energy,
                point.norm
            );
            return Ok(Some(point));
        }
        // Dynamic weights set from the accepted roots, and the point
        // at them: the step from here, and the next trial, are at them.
        if let Some(d) = run.over.dynamic {
            run.over.weights = d.weights(&point.roots.energies);
            point = self.evaluate(run, e_core, point.roots)?;
            log::debug!(
                "mcscf: macro {cycle}: the weights {:?}, moved {moved:.3e}: E {:.12} |g| {:.3e}",
                run.over.weights,
                point.energy,
                point.norm
            );
        }
        carried.accepted = Some(point.energy);
        let (n, m) = (self.shape.n_ao, self.shape.n_mo);
        (run.held.gpu(GPU0).stream())
            .copy_device(&mut self.c_accepted, &part(&*run.c, 0, n * m))?;

        // 6. The step over H̃ at C, and the trial C exp(κ(x)).
        self.step(run, carried, &at, &point, record)?;
        Ok(None)
    }

    /// The module's 2. and 3. at macro iteration `cycle`: the CI to the
    /// schedule's tolerance from the last roots, or the guess, and the point
    /// at it over the integrals of `e_core`; and, converged on a CI looser
    /// than the floor, the final CI.
    fn trial<C, V>(
        &mut self,
        run: &mut Operands<'_, '_, '_, 't, C, V>,
        carried: &mut Carried<'_>,
        cycle: usize,
        e_core: f64,
    ) -> Result<Trial>
    where
        C: DeviceSliceMut<f64>,
        V: DeviceSliceMut<f64>,
    {
        let options = run.options;
        let (accepted, last_energy) = (carried.accepted, carried.last_energy);
        let floor = |energy: f64| ci_tolerance_for(options.conv_tol_grad, energy, CI_FLOOR);
        let tolerance = scheduled(floor(last_energy), carried.last_norm, carried.trial_norm);
        let start = match cycle {
            1 => Start::Guess(carried.guess.take()),
            _ => Start::Last,
        };
        let mut point = self.point(run, e_core, tolerance, start)?;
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
        let mut moved = run.over.weights_change(&point.roots.energies);
        let mut done = converged(&point, change, moved);
        // The final CI: converged on a looser CI than the floor, the CI
        // again at these orbitals to the floor, warm from these roots.
        if done && tolerance > ci_floor {
            let start = Start::Last;
            point = self.point(run, e_core, ci_floor, start)?;
            ci_iterations += point.roots.iterations;
            change = accepted.map_or(0.0, |e| point.energy - e);
            moved = run.over.weights_change(&point.roots.energies);
            done = converged(&point, change, moved);
            log::debug!(
                "mcscf: macro {cycle}: the final CI from {tolerance:.1e} to {ci_floor:.1e}: \
                 E {:.12} |g| {:.3e}",
                point.energy,
                point.norm
            );
        }
        Ok(Trial {
            point,
            change,
            moved,
            done,
            ci_iterations,
        })
    }

    /// The module's 5., a rejected trial's: the last step, `s_last` in
    /// `newton`'s subspace, searched again at [`SHRINK`] of its length,
    /// `record` pushed as rejected, and C at the shorter step.
    fn reject<C, V>(
        &mut self,
        run: &mut Operands<'_, '_, '_, 't, C, V>,
        carried: &mut Carried<'_>,
        at: &Cycle,
        mut record: Iteration,
        s_last: &Scaled,
        newton: &Newton,
    ) -> Status
    where
        C: DeviceSliceMut<f64>,
        V: DeviceSliceMut<f64>,
    {
        let (cycle, change) = (at.number, record.energy_change);
        let radius = SHRINK * s_last.length;
        carried.radius = radius;
        let s_new = self.trah.within(run.held.gpu(GPU0), newton, radius)?;
        carried.step = Some((s_new, *newton));
        carried.trial_norm = newton.mu.abs() * s_new.length;
        record.accepted = false;
        carried.agreed = false;
        record.trust_radius = radius;
        record.jk_passes = run.over.manager.passes() - at.passes;
        record.seconds = at.started.elapsed().as_secs_f64();
        carried.iterations.push(record);
        log::info!(
            "mcscf: macro {cycle:3}  E = {:.12}  dE = {change:+.3e}  |g| = {:.3e}  \
             rejected; the step searched again in the trust radius {radius:.3e}",
            record.energy,
            record.gradient_norm
        );
        self.rotate(run.held, s_new.t, run.c)
    }

    /// The module's 6. from the accepted `point`: the step over H̃ at C in
    /// the trust radius, `record` pushed with its cost, and the trial
    /// `C exp(κ(x))` into C.
    fn step<C, V>(
        &mut self,
        run: &mut Operands<'_, '_, '_, 't, C, V>,
        carried: &mut Carried<'_>,
        at: &Cycle,
        point: &Point,
        mut record: Iteration,
    ) -> Status
    where
        C: DeviceSliceMut<f64>,
        V: DeviceSliceMut<f64>,
    {
        let (cycle, radius) = (at.number, carried.radius);
        let (change, moved) = (record.energy_change, record.weights_change);
        let (stepping, step_passes) = (Instant::now(), run.over.manager.passes());
        let Step {
            newton,
            products,
            response,
            tolerance,
        } = self.newton(run, point)?;
        record.step_seconds = stepping.elapsed().as_secs_f64();
        record.step_jk_passes = run.over.manager.passes() - step_passes;
        let mut s_new = self.trah.within(run.held.gpu(GPU0), &newton, radius)?;
        if self.curvature_cut {
            s_new = self.cut(run.held, cycle, &newton, s_new, radius, carried.agreed)?;
        }
        carried.step = Some((s_new, newton));
        carried.trial_norm = newton.mu.abs() * s_new.length;
        record.micro_iterations = newton.micro;
        record.hessian_products = products;
        record.response = response;
        record.response_tolerance = tolerance;
        record.jk_passes = run.over.manager.passes() - at.passes;
        record.seconds = at.started.elapsed().as_secs_f64();
        carried.iterations.push(record);
        log_step(cycle, &record);
        log::info!(
            "mcscf: macro {cycle:3}  E = {:.12}  dE = {change:+.3e}  |g| = {:.3e}  dw = \
             {moved:.1e}  ci {}  micro {}  Hx {products}  step {:.3e} in {radius:.3e}, \
             predicting {:+.3e}",
            point.energy,
            point.norm,
            record.ci_iterations,
            newton.micro,
            s_new.length,
            s_new.predicted
        );
        self.rotate(run.held, s_new.t, run.c)
    }
}

/// The loop's state between macro iterations.
struct Carried<'g> {
    /// One record per macro iteration run.
    iterations: Vec<Iteration>,
    /// The last accepted iteration's energy.
    accepted: Option<f64>,
    /// The step from it with the Davidson's eigenpair, which a rejection
    /// searches again.
    step: Option<(Scaled, Newton)>,
    /// The trust radius.
    radius: f64,
    /// The schedule's inputs: the last iteration's ‖g‖ and energy (0
    /// before the first, whose schedule is `CI_LOOSEST` anyway).
    last_norm: f64,
    last_energy: f64,
    /// The last step's model gradient at its trial, |μ| ‖x‖: a step
    /// along negative curvature lands where ‖g‖ is far above the last
    /// (`docs/casscf.md`, "The loop").
    trial_norm: f64,
    /// Whether the last accepted step's change agreed with its model,
    /// the negative-curvature cut's ([`Tenants::negative_curvature_cut`]):
    /// so before the first, and not after a rejection.
    agreed: bool,
    /// The caller's guess, which the first CI takes.
    guess: Option<Part<'g, f64>>,
}

impl<'g> Carried<'g> {
    /// The state before the first macro iteration, its CI from `guess`.
    fn new(guess: Option<Part<'g, f64>>) -> Self {
        #[expect(clippy::disallowed_macros, reason = "one record a macro iteration")]
        let iterations = vec![];
        Self {
            iterations,
            accepted: None,
            step: None,
            radius: INITIAL_RADIUS,
            last_norm: f64::INFINITY,
            last_energy: 0.0,
            trial_norm: 0.0,
            agreed: true,
            guess,
        }
    }
}

/// A macro iteration's number, and its start: the time and the manager's
/// J/K calls then.
struct Cycle {
    number: usize,
    started: Instant,
    passes: usize,
}

/// A macro iteration's point and what the loop judges it by.
struct Trial {
    point: Point,
    /// The energy less the last accepted iteration's; 0 for the first.
    change: f64,
    /// The largest change of a weight the roots' energies give over the
    /// held ones.
    moved: f64,
    /// Whether the loop is converged at the point.
    done: bool,
    /// The CI's Davidson iterations, the final CI's among them.
    ci_iterations: usize,
}

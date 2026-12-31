//! `fb_mrpt::caspt2::multipliers` and the shifts' seeds on GPU 0 (tier 4;
//! `docs/caspt2_gradient.md`, "The amplitudes' multiplier"), over cases of
//! `tests/data/caspt2/`, the operator `M = D + Σ + C` rebuilt here from the
//! couplings' own functions ([`Coupled`]), not the solve's.
//!
//! - **The equation** (`the_multipliers_solve_the_coupled_equation`): no
//!   active orbital and CAS(2,2) unshifted, at each shift and at IPEA, and
//!   CAS(4,4) with a frozen core at the imaginary shift. At a seeded
//!   right-hand side over every coordinate, the reported residual is
//!   at most the 1e-10 it was asked, and `‖M λ − s‖` over the rebuilt
//!   operator is the reported one within 1e-12: the rounding of `M λ`,
//!   2e-16 of ‖s‖, under 1e2, for each of the tens of products a
//!   coordinate sums.
//! - **λ's stationarity** (`the_functional_is_stationary_at_the_multipliers`):
//!   `L(y) = w E2(y) + s̄·y + λ·(M y + V)` differenced along a seeded dy,
//!   unshifted and at each shift, for one state alone (w = 1, s̄ = 0) and
//!   for a multistate's: w = 0 unshifted, where λ does not read w, and a
//!   negative w at the shifts, where 2 w Σ y and s̄ are both there. The
//!   five-point stencil is exact on a quadratic, so what is left is
//!   `(2 |w| r_y + r_λ) ‖dy‖`, the two solves' residuals: at 1e-13 each,
//!   under 1e-10 of `|(w ∂E2/∂y + s̄)·dy|`, the bar, which is 1e-3 or more
//!   here. Unshifted and alone λ is 0 and no sweep runs.
//! - **The refusals** (`a_multiplier_solve_that_cannot_end_is_refused`): a
//!   cap of two sweeps and a seed that is not a number are each
//!   `Numerical`; a seed of zeros is not solved.
//!
//! One run each, the bars by that analysis (`docs/testing.md`,
//! "Acceptance criteria: one run, a bar from analysis").

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_core::error_handling::{ErrorKind, Result};
use fb_core::stencil::FIRST_5;
use fb_core::testing::Seeded;
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::{GpuResources, part, part_mut};
use fb_mrpt::caspt2::classes::{block_scratch, class_block};
use fb_mrpt::caspt2::sigma_ta::{TaPair, Toward, sigma_ta, sigma_ta_scratch};
use fb_mrpt::caspt2::{
    Inputs, Multipliers, Options, Shift, Solution, multipliers, sigma_ia, sigma_it, solve_scratch,
};
use fb_mrpt::class::Class;

use crate::caspt2_fixture::{Case, OnCard, device, ledger, read, runs, solved};

/// The residual the response asks (`docs/caspt2_gradient.md`).
const RESIDUAL: f64 = 1e-10;
/// The reported residual against the rebuilt operator's.
const ROUNDING: f64 = 1e-12;
/// The residual of the solves under the difference.
const TIGHT: f64 = 1e-13;
/// L's derivative over its two halves' own.
const STATIONARY: f64 = 1e-10;

/// The f_ta pairs.
const TA: [TaPair; 5] = [
    TaPair::SiSir,
    TaPair::SrSrs,
    TaPair::SijSijr,
    TaPair::SirSrsi,
    TaPair::SijrSijrs,
];
/// The f_ia pairs.
const IA: [(Class, Class); 3] = [
    (Class::Si, Class::Sijr),
    (Class::Sr, Class::Srsi),
    (Class::Sir, Class::Sijrs),
];

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// `solution`'s multipliers at `seed`, over `solve_scratch`'s doubles at no
/// syevd work.
fn multiplied(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    inputs: &Inputs<'_>,
    solution: &Solution,
    seed: &[f64],
    options: &Options,
) -> Result<Multipliers> {
    let (len, pinned) = solve_scratch(&inputs.space, 0).unwrap();
    let mut work = budget.device::<f64>(0, len.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    multipliers(gpu, inputs, solution, seed, options, &mut host, &mut work)
}

/// Options that stop at `tolerance`.
fn to(tolerance: f64) -> Options {
    Options {
        tolerance,
        ..Options::default()
    }
}

/// `M = D + Σ + C` over a solution's bases, each coupling by its public
/// function over blocks built here.
struct Coupled<'a> {
    budget: &'a Budget<'a>,
    gpu: &'a GpuResources,
    inputs: &'a Inputs<'a>,
    solution: &'a Solution,
    /// Each class's U.
    u: Vec<DeviceBuf<f64>>,
    /// Each f_it pair's factors, and each f_ta pair's lower class's S.
    factors: Vec<DeviceBuf<f64>>,
    metrics: Vec<DeviceBuf<f64>>,
}

impl<'a> Coupled<'a> {
    fn new(
        budget: &'a Budget<'a>,
        gpu: &'a GpuResources,
        inputs: &'a Inputs<'a>,
        solution: &'a Solution,
    ) -> Self {
        let c = inputs.space.counts;
        let u = (solution.classes.iter())
            .map(|s| device(budget, gpu.stream(), &s.u))
            .collect();
        let mut all = Self {
            budget,
            gpu,
            inputs,
            solution,
            u,
            factors: Vec::new(),
            metrics: Vec::new(),
        };
        if c.act == 0 {
            return all;
        }
        let mut host = Some(budget.pinned::<f64>(0, c.act.pow(2)));
        for pair in sigma_it::PAIRS {
            let mut h = budget.device::<f64>(0, sigma_it::factor_len(pair, &c).unwrap());
            let mut work = budget.device::<f64>(0, sigma_it::scratch(pair, &c).unwrap());
            let [p, q] = [pair.0, pair.1].map(|class| {
                let k = all.at(class);
                part(&all.u[k], 0, solution.classes[k].u.len())
            });
            let kept = (all.modes(pair.0), all.modes(pair.1));
            sigma_it::factor(
                gpu,
                pair,
                inputs,
                (p, q),
                kept,
                &mut host,
                &mut h,
                &mut work,
            )
            .unwrap();
            all.factors.push(h);
        }
        for pair in TA {
            let lower = pair.classes().0;
            let d = all.basis(lower);
            let mut s = budget.device::<f64>(0, d * d);
            let mut a = budget.device::<f64>(0, d * d);
            let mut work = budget.device::<f64>(0, block_scratch(lower, &c).unwrap());
            class_block(gpu, lower, inputs, &mut host, &mut s, &mut a, &mut work).unwrap();
            all.metrics.push(s);
        }
        all
    }

    /// The place of `class` among the solution's.
    fn at(&self, class: Class) -> usize {
        (self.solution.classes.iter())
            .position(|s| s.class == class)
            .unwrap()
    }

    /// PC's basis of `class`.
    fn basis(&self, class: Class) -> usize {
        let n = self.inputs.space.counts.act;
        match class {
            Class::Sijrs => 1,
            Class::Sijr | Class::Srsi => n,
            Class::Srs | Class::Sij => n * n,
            Class::Sir => 2 * n * n,
            Class::Sr | Class::Si => n.pow(3),
        }
    }

    /// The modes a tuple of `class` keeps, U's columns.
    fn modes(&self, class: Class) -> usize {
        self.solution.classes[self.at(class)].u.len() / self.basis(class)
    }

    /// `M x`.
    fn apply(&self, x: &[f64]) -> Vec<f64> {
        let (gpu, stream) = (self.gpu, self.gpu.stream());
        let classes = &self.solution.classes;
        // Each class's per-tuple coordinates, T z for a paired one, and σ.
        let y: Vec<Vec<f64>> = (classes.iter())
            .map(|s| {
                let own = &x[s.at..s.at + s.len];
                s.paired.as_ref().map_or_else(
                    || own.to_vec(),
                    |pm| {
                        let plus = pm.pairs(0) * pm.lambda[0].len();
                        pm.to_tuples([&own[..plus], &own[plus..]])
                    },
                )
            })
            .collect();
        let from: Vec<_> = (y.iter()).map(|y| device(self.budget, stream, y)).collect();
        let mut sigma: Vec<_> = (y.iter())
            .map(|y| device(self.budget, stream, &vec![0.0; y.len()]))
            .collect();
        if self.inputs.space.counts.act > 0 {
            for (k, &(p, q)) in sigma_it::PAIRS.iter().enumerate() {
                for (to, of) in [(p, q), (q, p)] {
                    self.it(k, to, of, &from, &y, &mut sigma);
                }
            }
            for (k, pair) in TA.into_iter().enumerate() {
                for toward in [Toward::Lower, Toward::Upper] {
                    self.ta(k, pair, toward, &from, &y, &mut sigma);
                }
            }
            for (small, big) in IA {
                for (of, to) in [(small, big), (big, small)] {
                    self.ia(of, to, &from, &y, &mut sigma);
                }
            }
        }
        gpu.stream().sync().unwrap();
        let mut out = Vec::with_capacity(x.len());
        for (k, s) in classes.iter().enumerate() {
            let covariant = read(self.budget, stream, &part(&sigma[k], 0, y[k].len()));
            match &s.paired {
                Some(pm) => out.extend(pm.to_pm(&covariant).concat()),
                None => out.extend(covariant),
            }
        }
        let (d, shift) = (&self.solution.denominators, self.solution.shift);
        (out.iter().enumerate())
            .map(|(k, c)| c + (d[k] + shift.sigma(d[k])) * x[k])
            .collect()
    }

    /// The f_it pair `k`'s σ of `to` from `of`.
    fn it(
        &self,
        k: usize,
        to: Class,
        of: Class,
        from: &[DeviceBuf<f64>],
        y: &[Vec<f64>],
        sigma: &mut [DeviceBuf<f64>],
    ) {
        let (t, f) = (self.at(to), self.at(of));
        if y[t].is_empty() || y[f].is_empty() {
            return;
        }
        let need = sigma_it::scratch((to, of), &self.inputs.space.counts).unwrap();
        sigma_it::sigma(
            self.gpu,
            (to, of),
            self.inputs,
            &self.factors[k],
            (self.modes(to), self.modes(of)),
            &part(&from[f], 0, y[f].len()),
            &mut part_mut(&mut sigma[t], 0, y[t].len()),
            &mut self.budget.device::<f64>(0, need),
        )
        .unwrap();
    }

    /// The f_ta pair `pair`'s σ `toward` one side from the other.
    fn ta(
        &self,
        k: usize,
        pair: TaPair,
        toward: Toward,
        from: &[DeviceBuf<f64>],
        y: &[Vec<f64>],
        sigma: &mut [DeviceBuf<f64>],
    ) {
        let (lower, upper) = pair.classes();
        let (lo, up) = (self.at(lower), self.at(upper));
        if y[lo].is_empty() || y[up].is_empty() {
            return;
        }
        let (f, t) = match toward {
            Toward::Lower => (up, lo),
            Toward::Upper => (lo, up),
        };
        let modes = (self.modes(lower), self.modes(upper));
        let need = sigma_ta_scratch(pair, &self.inputs.space, modes).unwrap();
        let u = [lo, up].map(|k| part(&self.u[k], 0, self.solution.classes[k].u.len()));
        sigma_ta(
            self.gpu,
            self.inputs,
            pair,
            toward,
            &self.metrics[k],
            (&u[0], modes.0),
            (&u[1], modes.1),
            &part(&from[f], 0, y[f].len()),
            &mut part_mut(&mut sigma[t], 0, y[t].len()),
            &mut self.budget.device::<f64>(0, need),
        )
        .unwrap();
    }

    /// The f_ia coupling's σ of `to` from `of`.
    fn ia(
        &self,
        of: Class,
        to: Class,
        from: &[DeviceBuf<f64>],
        y: &[Vec<f64>],
        sigma: &mut [DeviceBuf<f64>],
    ) {
        let (f, t) = (self.at(of), self.at(to));
        if y[t].is_empty() || y[f].is_empty() {
            return;
        }
        let need = sigma_ia::sigma_scratch(&self.inputs.space, of, to).unwrap();
        let u = [f, t].map(|k| part(&self.u[k], 0, self.solution.classes[k].u.len()));
        sigma_ia::sigma(
            self.gpu,
            self.inputs,
            (of, &u[0], &part(&from[f], 0, y[f].len())),
            (to, &u[1], &mut part_mut(&mut sigma[t], 0, y[t].len())),
            &mut self.budget.device::<f64>(0, need.max(1)),
        )
        .unwrap();
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_multipliers_solve_the_coupled_equation() {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for (name, only) in [
        ("h2o_631g_cas00_rhf", None),
        ("h2o_631g_cas22_random", None),
        ("h2o_631g_cas44_casscf_fc", Some("imaginary")),
    ] {
        let case = Case::read(name);
        let ledger = ledger();
        let budget = ledger.budget("t");
        let card = OnCard::new(&budget, &gpu, &case);
        let inputs = card.inputs(&case);
        for (key, shift, ipea) in runs(&case.record) {
            if only.is_some_and(|only| only != key) {
                continue;
            }
            let solution = solved(&budget, &gpu, &inputs, (shift, ipea), RESIDUAL);
            let m = Coupled::new(&budget, &gpu, &inputs, &solution);
            let seed = Seeded::splitmix64(7249).uniform(solution.amplitudes.len());
            let started = std::time::Instant::now();
            let got = multiplied(&budget, &gpu, &inputs, &solution, &seed, &to(RESIDUAL)).unwrap();
            let seconds = started.elapsed().as_secs_f64();
            let off: Vec<f64> = (m.apply(&got.lambda).iter().zip(&seed))
                .map(|(a, s)| a - s)
                .collect();
            let miss = (norm(&off) - got.residual).abs();
            println!(
                "{name} {key}: {} coordinates, {} sweeps, residual {:.2e}, {miss:.1e} off the \
                 rebuilt operator's, {seconds:.3} s",
                seed.len(),
                got.iterations,
                got.residual
            );
            assert!(
                got.residual <= RESIDUAL,
                "{name} {key}: a residual of {:e}",
                got.residual
            );
            assert!(
                miss <= ROUNDING,
                "{name} {key}: the reported residual is off by {miss:e}"
            );
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_functional_is_stationary_at_the_multipliers() {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let name = "h2o_631g_cas44_random";
    let case = Case::read(name);
    let ledger = ledger();
    let budget = ledger.budget("t");
    let card = OnCard::new(&budget, &gpu, &case);
    let inputs = card.inputs(&case);
    for (key, shift, ipea) in runs(&case.record) {
        if ipea != 0.0 {
            continue;
        }
        let solution = solved(&budget, &gpu, &inputs, (shift, 0.0), TIGHT);
        let y = &solution.amplitudes;
        let m = Coupled::new(&budget, &gpu, &inputs, &solution);
        let v = &solution.rhs;
        // dy near y's own shape, so no sum along it cancels, and over
        // the coordinates y leaves at zero; s̄ near V's.
        let mut seeded = Seeded::splitmix64(7249);
        let mut near = |x: &[f64]| -> Vec<f64> {
            let flat = norm(x) / (x.len() as f64).sqrt();
            let [a, b] = [0; 2].map(|_| seeded.uniform(x.len()));
            (0..x.len())
                .map(|k| x[k] * (1.0 + 0.5 * a[k]) + 0.5 * flat * b[k])
                .collect()
        };
        let dy = near(y);
        let outside: Vec<f64> = near(v).iter().map(|s| 0.3 * s).collect();
        // The stencil's four points, and M at each.
        let h = 0.25;
        let points: Vec<(i32, Vec<f64>, Vec<f64>)> = (FIRST_5.points().iter())
            .map(|&(k, _)| {
                let t = f64::from(k) * h;
                let at: Vec<f64> = y.iter().zip(&dy).map(|(y, d)| y + t * d).collect();
                let applied = m.apply(&at);
                (k, at, applied)
            })
            .collect();
        let coupled = if shift == Shift::None { 0.0 } else { -0.7 };
        for (weight, outside) in [(1.0, None), (coupled, Some(&outside))] {
            let what = format!("{name} {key} w = {weight}");
            let outside = outside.map(Vec::as_slice);
            let seed = solution.multiplier_seed(weight, outside);
            let got = multiplied(&budget, &gpu, &inputs, &solution, &seed, &to(TIGHT)).unwrap();
            let along = |k: i32| -> [f64; 1] {
                let (_, y, my) = points.iter().find(|p| p.0 == k).unwrap();
                let sigma: f64 = (y.iter().zip(&solution.denominators))
                    .map(|(y, d)| shift.sigma(*d) * y * y)
                    .sum();
                let e2 = 2.0 * dot(y, v) + dot(y, my) - sigma;
                let bound = dot(&got.lambda, my) + dot(&got.lambda, v);
                [weight * e2 + outside.map_or(0.0, |s| dot(s, y)) + bound]
            };
            let miss = FIRST_5.accumulate(h, along)[0].abs();
            let alone = shift == Shift::None && outside.is_none();
            // The gradient λ answers for, or alone, where that is 0,
            // the larger of E2's own two terms.
            let scale = if alone {
                (2.0 * weight * dot(v, &dy)).abs()
            } else {
                dot(&seed, &dy).abs()
            };
            let left = (2.0 * weight.abs() * solution.residual + got.residual) * norm(&dy);
            println!(
                "{what}: dL {miss:.2e} of {scale:.2e}, the residuals' {left:.1e}, {} sweeps",
                got.iterations
            );
            assert!(
                miss <= STATIONARY * scale,
                "{what}: L moves by {miss:e} along dy, of {scale:e}"
            );
            assert_eq!(alone, got.iterations == 0, "{what}: solved only where owed");
            assert_eq!(alone, norm(&got.lambda) == 0.0, "{what}: λ");
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_multiplier_solve_that_cannot_end_is_refused() {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let case = Case::read("h2o_631g_cas22_random");
    let ledger = ledger();
    let budget = ledger.budget("t");
    let card = OnCard::new(&budget, &gpu, &case);
    let inputs = card.inputs(&case);
    let solution = solved(&budget, &gpu, &inputs, (Shift::None, 0.0), 1e-8);
    let mut seed = Seeded::splitmix64(7249).uniform(solution.amplitudes.len());
    let run = |seed: &[f64], max_iterations: usize| {
        let options = Options {
            max_iterations,
            ..Options::default()
        };
        multiplied(&budget, &gpu, &inputs, &solution, seed, &options)
    };
    let refused = |seed: &[f64], cap: usize, says: &str| {
        let error = run(seed, cap).expect_err("the solve cannot end");
        assert_eq!(error.kind, ErrorKind::Numerical, "{error}");
        let message = error.to_string();
        assert!(
            message.contains("caspt2 multipliers") && message.contains(says),
            "the refusal names the solve and says {says:?}: {message}"
        );
    };
    refused(&seed, 2, "after 2 sweeps");
    let zeros = run(&vec![0.0; seed.len()], 0).unwrap();
    assert_eq!((zeros.iterations, zeros.residual), (0, 0.0));
    assert_eq!(zeros.lambda, vec![0.0; seed.len()]);
    seed[3] = f64::NAN;
    refused(&seed, 200, "p·Ap is NaN");
}

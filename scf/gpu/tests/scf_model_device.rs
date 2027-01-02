//! `fb_scf::Loop` over a model J/K call, on the card: the branches a
//! molecule's chain does not reach (the follow's line search, GDM's and
//! TRAH's backtracking caps, TRAH's Davidson stagnating and at its cap,
//! GDM's history dropped at negative curvature) driven by a pass whose
//! energy surface and Hessian products the test sets
//! (`docs/testing.md`, "Levels": a node's inputs from a fixture, not the
//! sub-DAG upstream of it).
//!
//! **The model.** `n = 9` orthonormal AOs (S = X = I), 3 occupied
//! orbitals, a fixed symmetric H and no nuclear energy. A J/K call's sum
//! is `Σ jᵢ J(Dᵢ)` with K zero: J is `s D` of an energy's density (a
//! factor `D = 2 C Cᵀ`), so `E = tr D H + 2 s n_occ` at an idempotent D,
//! whose minimum is the aufbau state of H, and `h D` of a Hessian
//! product's (`L Rᵀ + R Lᵀ`), which sets the orbital Hessian's
//! two-electron part, `h = −10` making every pair unstable. Each energy
//! pass's J may add `c I`, which raises the energy by `c n_occ` and moves
//! no gradient: the test's lever on which trials rise and fall. A pass
//! counts as a trial of the follow's line search when it follows a
//! Hessian product, the follow's Davidson, with no energy pass between.
//! A fixed symmetric A, the model's `kernel`, adds `A D A` terms to J: to
//! a Hessian product's, a spectrum spread over many decades, or to every
//! pass's, a concave surface.

#![expect(clippy::unwrap_used, reason = "a test binary")]
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "test sizes are literals"
)]

use std::sync::Arc;

use fb_core::error_handling::{Error, ErrorKind, Result, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, HeapBuf, Kind, Lease, Ledger, LockId, PinnedBuf,
};
use fb_core_gpu::device::{GpuResources, wwr_blas_operation};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View, WriteScratch,
};
use fb_integrals::df_eri::{Density, JkSum};
use fb_orbital_opt::follow::Follow;
use fb_orbital_opt::gdm::Algorithm;
use fb_scf::{Accelerator, Loop, Outcome, Results, ScfLayout, Start, layout};

/// The allocation record: every body the wrapper calls in this binary is
/// watched (`docs/memory.md`, "The budget").
#[global_allocator]
static RECORD: fb_core_gpu::budget::AllocationRecord = fb_core_gpu::budget::AllocationRecord;

/// The model's AOs and occupied orbitals.
const N: usize = 9;
const O: usize = 3;
/// An energy pass's J, `S D`.
const S: f64 = 0.2;
/// A shift's step, hartree on `c`: `O` times it on the energy.
const DELTA: f64 = 100.0;
/// The spread products' weight on `A D A`.
const SPREAD: f64 = 1e-4;
/// GDM's and the follow's trials before they give up (`fb_scf`'s
/// `MAX_BACKTRACKS`).
const MAX_BACKTRACKS: usize = 8;
/// The loop's energy tolerance.
const ENERGY_TOLERANCE: f64 = 1e-10;

/// What the follow's trials do to the energy.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Trials {
    /// Nothing: the model's own energy.
    Model,
    /// The first two of each line search fall by `DELTA` each, for good:
    /// the step doubles to π/2 and each follow lowers the energy.
    Fall,
    /// The first two fall, and the descent after is back at the model's:
    /// the follow lowers nothing.
    FallThenBack,
    /// Each rises by `DELTA`: no lower energy along the eigenvector.
    Rise,
}

/// One model run's settings: the loop's options, the Hessian product's
/// J, the energy passes after which every one rises by `DELTA` for good
/// (`None` for never), and the follow's trials.
#[derive(Clone, Copy)]
struct Model {
    options: fb_scf::Options,
    hessian: f64,
    /// With a positive value, each Hessian product's J is `hessian A D A`
    /// at a scale that varies call to call between 1 and 1 plus it, A
    /// [`coupled`]'s, a fixed coupling of every AO: no fixed operator, and
    /// no diagonal one, so the Davidson's products disagree and its
    /// preconditioner is not exact.
    vary: f64,
    /// The first `spread` Hessian products' J is `SPREAD A D A` alone.
    spread: usize,
    /// Each pass's J adds `concave A D A`, a Hessian product's as its
    /// energy's, unless `spread` or `vary` sets it.
    concave: f64,
    /// A, uploaded: the coupling of `vary`, `spread` and `concave`.
    kernel: fn() -> [f64; N * N],
    rise_after: Option<usize>,
    trials: Trials,
    /// Every syevd's work, doubles: gpu0's query at the largest of the
    /// model's orders, filled in by [`run`], so the layout is the same in
    /// `mem_budget` and the body.
    lwork: usize,
}

/// The loop's options at the step's defaults, with `algorithm`, `follow`
/// and `max_iterations`.
fn options(algorithm: Algorithm, follow: bool, max_iterations: usize) -> fb_scf::Options {
    fb_scf::Options {
        max_iterations,
        energy_tolerance: ENERGY_TOLERANCE,
        commutator_tolerance: 1e-7,
        diis_history: 8,
        accelerator: Accelerator::Cdiis,
        cdiis_below: 1e-4,
        ediis_above: 1e-1,
        fp32_until: 1e-3,
        max_fp32_iterations: 20,
        fp32: false,
        algorithm,
        switch_below: 1e-2,
        max_diis_iterations: 50,
        follow: follow.then_some(Follow {
            roots: 1,
            tolerance: 1e-5,
            max_iterations: 50,
            width: 1,
        }),
    }
}

/// The model's bus: one GPU, the model shared.
struct ModelBus {
    ledger: Ledger,
    locks: Locks,
    model: Model,
    probe: Slot<ModelOutput>,
}

impl Bus for ModelBus {
    type Shared = Model;
    fn shared(&self) -> &Model {
        &self.model
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

/// The loop's buffers and what its run left: its outcome, and its error.
struct ModelOutput {
    s: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    x: DeviceBuf<f64>,
    guess: DeviceBuf<f64>,
    identity: DeviceBuf<f64>,
    coupling: DeviceBuf<f64>,
    density: DeviceBuf<f64>,
    sum: DeviceBuf<f64>,
    c: DeviceBuf<f64>,
    epsilon: DeviceBuf<f64>,
    d: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    hosts: [HeapBuf<f64>; 3],
    layout: Option<ScfLayout>,
    outcome: Outcome,
    error: Option<Error>,
    /// The Hessian products before the first energy pass after one: TRAH's
    /// first Davidson's.
    first_solve: Option<usize>,
}

/// The model's loop, run once.
#[derive(Clone, Copy)]
struct ModelProbe;

/// The identity, column-major.
fn identity() -> [f64; N * N] {
    let mut a = [0.0; N * N];
    (0..N).for_each(|i| a[i * (N + 1)] = 1.0);
    a
}

/// The varying products' A: the identity and 0.3 between every pair of
/// AOs, symmetric.
fn coupled() -> [f64; N * N] {
    let mut a = [0.3; N * N];
    (0..N).for_each(|i| a[i * (N + 1)] = 1.0);
    a
}

/// The spread A: `U diag(8ᵏ) Uᵀ`, U the sine transform.
fn spread() -> [f64; N * N] {
    let u = |j: usize, k: usize| {
        (2.0 / (N + 1) as f64).sqrt()
            * (std::f64::consts::PI * ((j + 1) * (k + 1)) as f64 / (N + 1) as f64).sin()
    };
    let mut a = [0.0; N * N];
    for j in 0..N {
        for i in 0..N {
            a[i + N * j] = (0..N)
                .map(|k| u(i, k) * 8f64.powi(k as i32) * u(j, k))
                .sum();
        }
    }
    a
}

/// The concave A: `diag(1.5ᵏ⁻⁸)`.
fn graded() -> [f64; N * N] {
    let mut a = [0.0; N * N];
    (0..N).for_each(|i| a[i * (N + 1)] = 1.5f64.powi(i as i32 - 8));
    a
}

/// H: a spread diagonal, the occupied three under the rest by a gap of
/// 1.5 at least, coupled by at most 0.1.
fn core_hamiltonian() -> [f64; N * N] {
    let diagonal = [-3.0, -2.0, -1.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
    let mut a = [0.0; N * N];
    for j in 0..N {
        for i in 0..N {
            a[i + N * j] = if i == j {
                diagonal[i]
            } else {
                0.05 * ((((i + j) * 7 + i * j) % 5) as f64 - 2.0)
            };
        }
    }
    a
}

/// The guess, `2 (e₀e₀ᵀ + e₃e₃ᵀ + e₅e₅ᵀ)`: three orbitals, one of them
/// H's lowest.
fn guess() -> [f64; N * N] {
    let mut a = [0.0; N * N];
    [0, 3, 5].iter().for_each(|&i| a[i * (N + 1)] = 2.0);
    a
}

impl Step<ModelBus> for ModelProbe {
    const NAME: &'static str = "model";
    type Output = ModelOutput;
    type Reads = ();
    type Request = ();

    fn slot(bus: &ModelBus) -> &Slot<ModelOutput> {
        &bus.probe
    }

    fn placement(_: &Model) -> Placement {
        Placement::Gpu0
    }

    fn mem_budget(model: &Model, budget: &Budget<'_>) -> Result<ModelOutput> {
        let l = layout(N, (O, O), &model.options, 0, |_| Ok(model.lwork))?;
        budget.scratch(0, Kind::Device, l.device_bytes);
        budget.scratch(0, Kind::Pinned, l.pinned_bytes);
        budget.locks(std::iter::once(LockId::Gpu(0)));
        let square = || budget.device(0, N * N);
        Ok(ModelOutput {
            s: square(),
            h: square(),
            x: square(),
            guess: square(),
            identity: square(),
            coupling: square(),
            density: square(),
            sum: square(),
            c: square(),
            epsilon: budget.device(0, N),
            d: square(),
            staging: Some(budget.pinned(0, N * N)),
            hosts: [budget.heap(N * N), budget.heap(N), budget.heap(N * N)],
            layout: Some(l),
            outcome: Outcome::default(),
            error: None,
            first_solve: None,
        })
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "the model's matrices uploaded before the loop it tests"
    )]
    fn compute(
        out: &mut ModelOutput,
        view: &View<'_, ModelBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let model = *view.shared();
        let ModelOutput {
            s,
            h,
            x,
            guess: g,
            identity: eye,
            coupling,
            density,
            sum,
            c,
            epsilon,
            d,
            staging,
            hosts,
            layout: l,
            outcome,
            error,
            first_solve,
        } = out;
        let mut pinned = staging.take().expect("the staging is home");
        for (into, from) in [
            (&mut *s, identity()),
            (&mut *x, identity()),
            (&mut *eye, identity()),
            (&mut *coupling, (model.kernel)()),
            (&mut *h, core_hamiltonian()),
            (&mut *g, guess()),
        ] {
            pinned.copy_from_slice(&from);
            pinned = held.gpu(0).stream().upload(into, pinned)?.sync()?;
        }
        *staging = Some(pinned);
        let l = l.take().expect("one run");
        let lp = Loop::carve([c, epsilon, d], None, [s, h, x], held.gpu(0), scratch, l)?;
        let [hc, he, hd] = hosts;
        let mut pass = Pass::new(model);
        let run = lp.run(
            held,
            scratch,
            Start::Density(g),
            |held, (densities, _), sums| {
                pass.fill(
                    held.gpu(0),
                    (densities, sums),
                    (eye, coupling),
                    density,
                    sum,
                )
            },
            0.0,
            Results {
                record: outcome,
                c: hc,
                epsilon: he,
                d: hd,
            },
        );
        *error = run.err();
        *first_solve = pass.first_solve;
        Ok(())
    }
    fn load(
        _: &mut Self::Output,
        _: &View<'_, ModelBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, ModelBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The model pass's state: the energy passes so far, those since the
/// last Hessian product (a line search's trials), and the lasting shift.
struct Pass {
    model: Model,
    energy_passes: usize,
    since_product: Option<usize>,
    shift: f64,
    products: usize,
    first_solve: Option<usize>,
}

impl Pass {
    fn new(model: Model) -> Self {
        Self {
            model,
            energy_passes: 0,
            since_product: None,
            shift: 0.0,
            products: 0,
            first_solve: None,
        }
    }

    /// The shift `c` of the next energy pass.
    fn next_shift(&mut self) -> f64 {
        self.energy_passes += 1;
        if self
            .model
            .rise_after
            .is_some_and(|p| self.energy_passes > p)
        {
            self.shift += DELTA;
        }
        let trial = self.since_product.map(|k| k + 1);
        self.since_product = trial;
        let this = match (self.model.trials, trial) {
            (Trials::Fall, Some(k)) if k <= 2 => {
                self.shift -= DELTA;
                0.0
            }
            (Trials::FallThenBack, Some(k)) if k <= 2 => -DELTA * k as f64,
            (Trials::Rise, Some(k)) if k <= MAX_BACKTRACKS => DELTA,
            _ => 0.0,
        };
        self.shift + this
    }

    /// One pass: each sum `Σ jᵢ J(Dᵢ)` into its matrix, each density
    /// formed in `density`, the sum built through `sum`.
    fn fill(
        &mut self,
        gpu: &GpuResources,
        (densities, sums): (&[Density<'_>], &mut [JkSum<'_, '_>]),
        (eye, coupling): (&DeviceBuf<f64>, &DeviceBuf<f64>),
        density: &mut DeviceBuf<f64>,
        sum: &mut DeviceBuf<f64>,
    ) -> Status {
        let (op_n, op_t) = (
            wwr_blas_operation::WWR_BLAS_OP_N,
            wwr_blas_operation::WWR_BLAS_OP_T,
        );
        let n = N as i32;
        let product = matches!(densities.first(), Some(Density::Shared(..)));
        let (scale, coupled, shift) = if product {
            self.since_product = Some(0);
            self.products += 1;
            let at = (self.products as f64 * 0.618_034).fract();
            let vary = 1.0 + self.model.vary * at;
            if self.products <= self.model.spread {
                (0.0, SPREAD, 0.0)
            } else if self.model.vary > 0.0 {
                (0.0, self.model.hessian * vary, 0.0)
            } else {
                (self.model.hessian, self.model.concave, 0.0)
            }
        } else {
            if self.since_product == Some(0) && self.first_solve.is_none() {
                self.first_solve = Some(self.products);
            }
            (S, self.model.concave, self.next_shift())
        };
        for into in sums.iter_mut() {
            gpu.stream().zero(&mut into.into)?;
            for (i, &dens) in densities.iter().enumerate() {
                let w = into.j[i];
                if w == 0.0 {
                    continue;
                }
                match dens {
                    Density::Dense(m) => {
                        gpu.geam(op_n, op_n, n, n, 1.0, &m, n, 0.0, &m, n, density, n)?;
                    }
                    Density::Occupied(c, k) => {
                        let k = k as i32;
                        gpu.gemm(op_n, op_t, n, n, k, 2.0, &c, n, &c, n, 0.0, density, n)?;
                    }
                    Density::Shared(l, r, k) => {
                        let k = k as i32;
                        gpu.gemm(op_n, op_t, n, n, k, 1.0, &l, n, &r, n, 0.0, density, n)?;
                        gpu.gemm(op_n, op_t, n, n, k, 1.0, &r, n, &l, n, 1.0, density, n)?;
                    }
                }
                let mut weight = scale;
                if coupled != 0.0 {
                    gpu.gemm(
                        op_n, op_n, n, n, n, 1.0, coupling, n, &*density, n, 0.0, sum, n,
                    )?;
                    gpu.gemm(
                        op_n, op_n, n, n, n, coupled, &*sum, n, coupling, n, scale, density, n,
                    )?;
                    weight = 1.0;
                }
                gpu.geam(
                    op_n,
                    op_n,
                    n,
                    n,
                    1.0,
                    &into.into,
                    n,
                    w * weight,
                    &*density,
                    n,
                    sum,
                    n,
                )?;
                gpu.geam(
                    op_n,
                    op_n,
                    n,
                    n,
                    1.0,
                    &*sum,
                    n,
                    w * shift,
                    eye,
                    n,
                    &mut into.into,
                    n,
                )?;
            }
        }
        Ok(())
    }
}

/// The model's loop run once on the card: its outcome, or its error.
fn run(model: Model) -> std::result::Result<Outcome, Error> {
    solved(model).0
}

/// [`run`], and the products of TRAH's first Davidson.
fn solved(mut model: Model) -> (std::result::Result<Outcome, Error>, Option<usize>) {
    let _card = fb_core_gpu::device::hold_the_card();
    let gpu = GpuResources::new(0, 0);
    let query = gpu.lock().unwrap();
    model.lwork = (1..=N)
        .map(|n| query.syevd_lwork(n).unwrap())
        .max()
        .unwrap();
    drop(query);
    drop(gpu);
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(ModelBus {
        ledger: Ledger::new(caps, Backing::Real, Vec::from([0]), false),
        locks: Locks::new(&[0]),
        model,
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(ModelProbe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(1);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let out = plan.output(ModelProbe);
    let result = match &out.error {
        Some(e) => Err(e.clone()),
        None => Ok(out.outcome),
    };
    (result, out.first_solve)
}

/// The model's own run, DIIS and no follow: converged, its energy and
/// iterations.
fn plain() -> Outcome {
    let o = run(Model {
        options: options(Algorithm::Diis, false, 100),
        hessian: S,
        vary: 0.0,
        spread: 0,
        concave: 0.0,
        kernel: coupled,
        rise_after: None,
        trials: Trials::Model,
        lwork: 0,
    })
    .expect("the model converges");
    assert!(o.converged);
    o
}

/// A run with the follow, the Hessian product unstable, and `trials`.
fn followed(trials: Trials, max_iterations: usize) -> std::result::Result<Outcome, Error> {
    run(Model {
        options: options(Algorithm::Diis, true, max_iterations),
        hessian: -10.0,
        vary: 0.0,
        spread: 0,
        concave: 0.0,
        kernel: coupled,
        rise_after: None,
        trials,
        lwork: 0,
    })
}

/// Line searches whose trials fall: the step doubles until the next would
/// pass π/2, two trials, and the descent from there converges `2 DELTA
/// O` under the solution followed. Each follow lowers the energy by that,
/// so the follows stop at `MAX_FOLLOWS`, the most, each eigenvalue under
/// `−tolerance`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn falling_trials_follow_to_the_most_follows() {
    let e0 = plain().energy;
    let o = followed(Trials::Fall, 300).expect("the follows converge");
    let drop = 2.0 * DELTA * O as f64;
    println!(
        "follows {:?}, E = {:.10} against {e0:.10}",
        &o.followed[..o.follows],
        o.energy
    );
    assert!(o.converged);
    assert_eq!(o.follows, fb_orbital_opt::follow::MAX_FOLLOWS);
    for &(lambda, lowered) in &o.followed {
        assert!(lambda < -1e-5, "{lambda}");
        assert!((lowered - drop).abs() < 1e-6, "{lowered} against {drop}");
    }
    assert!((o.energy - (e0 - 3.0 * drop)).abs() < 1e-6, "{}", o.energy);
}

/// A follow whose descent lands back at the energy it left lowered
/// nothing by more than `energy_tolerance`: the follows end after it, the
/// one recorded, the solution the model's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_follow_that_lowers_nothing_ends_the_follows() {
    let e0 = plain().energy;
    let o = followed(Trials::FallThenBack, 300).expect("the follow converges");
    println!(
        "follows {:?}, E = {:.12}",
        &o.followed[..o.follows],
        o.energy
    );
    assert!(o.converged);
    assert_eq!(o.follows, 1);
    assert!(o.followed[0].1 <= ENERGY_TOLERANCE, "{:?}", o.followed[0]);
    assert!((o.energy - e0).abs() < 1e-9, "{} against {e0}", o.energy);
}

/// Trials that all rise find no lower energy along the eigenvector: the
/// follows end, the converged orbitals come back, and the loop converges
/// again from them to the model's energy, no follow made.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn rising_trials_leave_the_converged_solution() {
    let e0 = plain().energy;
    let o = followed(Trials::Rise, 300).expect("the loop converges again");
    println!("E = {:.12} in {} iterations", o.energy, o.iterations);
    assert!(o.converged);
    assert_eq!(o.follows, 0);
    assert!(!o.follow_unconverged);
    assert!((o.energy - e0).abs() < 1e-9, "{} against {e0}", o.energy);
}

/// `max_iterations` reached by the follow's first trial is the loop's
/// `MaxIterationsExceeded`, as any turn's: the plain run's turns and one.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_follows_trial_stops_at_max_iterations() {
    let cap = plain().iterations + 1;
    let e = followed(Trials::Rise, cap).expect_err("the cap");
    println!("{e}");
    assert_eq!(e.kind, ErrorKind::MaxIterationsExceeded, "{e}");
    assert!(
        e.message
            .contains(&format!("not converged in {cap} iterations")),
        "{e}"
    );
}

/// GDM and TRAH when every energy after the first few rises: GDM's line
/// search drops its history after `MAX_BACKTRACKS` rejected trials and
/// gives up after as many more, TRAH's trust region after as many, each
/// `Numerical`, naming the energy it could not get under.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn gdm_and_trah_give_up_when_every_trial_rises() {
    for (algorithm, says) in [
        (Algorithm::Gdm, "GDM's line search found no energy under"),
        (Algorithm::Trah, "TRAH found no energy under"),
    ] {
        let e = run(Model {
            options: options(algorithm, false, 200),
            hessian: S,
            vary: 0.0,
            spread: 0,
            concave: 0.0,
            kernel: coupled,
            rise_after: Some(4),
            trials: Trials::Model,
            lwork: 0,
        })
        .expect_err("every trial rises");
        println!("{algorithm:?}: {e}");
        assert_eq!(e.kind, ErrorKind::Numerical, "{algorithm:?}: {e}");
        assert!(e.message.contains(says), "{algorithm:?}: {e}");
    }
}

/// TRAH over Hessian products that are no fixed operator, `vary`'s
/// scale: its augmented Hessian of order `n_vir n_occ + 1 = 19`, past
/// the Davidson's subspace of 16.
fn varied(vary: f64) -> std::result::Result<Outcome, Error> {
    run(Model {
        options: options(Algorithm::Trah, false, 300),
        hessian: 2.0,
        vary,
        spread: 0,
        concave: 0.0,
        kernel: coupled,
        rise_after: None,
        trials: Trials::Model,
        lwork: 0,
    })
}

/// Products that disagree by up to four times leave the Davidson no
/// correction outside its subspace before its tolerance: it stagnates,
/// and TRAH ends the run in its `Numerical` error, never a step from a
/// solve that found nothing.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_stagnating_trah_davidson_ends_the_run() {
    let e = varied(3.0).expect_err("the Davidson stagnates");
    println!("{e}");
    assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
    assert!(e.message.contains("TRAH's micro-iterations"), "{e}");
    assert!(e.message.contains("stagnated"), "{e}");
}

/// TRAH's micro-iterations' cap (`fb_scf`'s `MAX_MICRO`).
const MAX_MICRO: usize = 16;

/// A Davidson that makes slow, steady progress stops at its cap and the
/// step comes from its last Ritz pair: the first macro-iteration's
/// products are `SPREAD A D A`, A [`spread`]'s, a fixed operator whose
/// spectrum spans many decades, so its residual stays above the tolerance
/// for all `MAX_MICRO` products of the subspace of 19. The trust region
/// keeps that step, and the loop, its later products the model's own,
/// converges to the model's energy.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_trah_davidson_at_its_cap_steps_from_its_last_ritz_pair() {
    let e0 = plain().energy;
    let (o, first) = solved(Model {
        options: options(Algorithm::Trah, false, 300),
        hessian: S,
        vary: 0.0,
        spread: MAX_MICRO,
        concave: 0.0,
        kernel: spread,
        rise_after: None,
        trials: Trials::Model,
        lwork: 0,
    });
    let o = o.expect("TRAH converges after the cap");
    println!(
        "E = {:.12} in {} macro-iterations, the first Davidson's products {first:?}",
        o.energy, o.macro_iterations
    );
    assert_eq!(first, Some(MAX_MICRO));
    assert!(o.converged);
    assert!(o.macro_iterations > 1, "{}", o.macro_iterations);
    assert!((o.energy - e0).abs() < 1e-9, "{} against {e0}", o.energy);
}

/// GDM on a concave surface: each energy pass's J adds `−20 A D A`, A
/// [`graded`]'s, so the descent from the guess's Roothaan step meets
/// pairs whose curvature `sᵀy` is negative (the first −0.037), and GDM
/// drops its history at each and steps along the preconditioned gradient.
/// It still converges, and to a minimum: the follow's stability check,
/// over the same J, finds no negative eigenvalue there.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn gdm_drops_its_history_at_negative_curvature() {
    let o = run(Model {
        options: options(Algorithm::Gdm, true, 300),
        hessian: S,
        vary: 0.0,
        spread: 0,
        concave: -20.0,
        kernel: graded,
        rise_after: None,
        trials: Trials::Model,
        lwork: 0,
    })
    .expect("GDM converges");
    println!("E = {:.12} in {} GDM turns", o.energy, o.gdm_iterations);
    assert!(o.converged);
    assert_eq!(o.follows, 0);
    assert!(!o.follow_unconverged);
}

//! The response's solve on gpu0 (tier 4) over CAS(6,6) at N_α = N_β, its H₀ from seeded
//! integrals, two roots of `fb_ci::solver`'s and seeded right-hand sides off them, with no
//! orbital Hessian: what keeps a solve in the singlets, and what leaves one alone.
//!
//! **The bars.** The solve's own stop, [`STOP`] of a unit right-hand side, on a true residual taken
//! here by one more product, and the put-back's share of it. [`PUT_BACK`] on ‖S² v‖ of a vector just
//! put back: ε times the few pivots an element reads and S²'s tens of terms. [`SPIN`] on the
//! solution's: that at b's size, a sum over the sweeps, over an x no smaller than a tenth of b.

#![expect(
    clippy::disallowed_methods,
    reason = "a test's own step and host arrays; it reads its results back"
)]

use std::sync::Arc;

use fb_ci::sigma::SigmaSpans;
use fb_ci::solver::{MAX_ITERATIONS, Solver as CiSolver, Solving};
use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core::testing::{Seeded, relative_diff};
use fb_core_gpu::budget::{
    Budget, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, PinnedBuf, Span,
};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Locks, Placement, Slot, Step, StepStreams, View, WriteScratch,
};
use fb_core_gpu::testing::{download_at, ledger, upload_at};

use super::super::{DEFLATION, Response, settle};
use super::*;

/// The active orbitals, and the electrons of each spin.
const N: usize = 6;
const ELECTRONS: usize = 3;
/// The roots.
const R: usize = 2;
/// The solves' stop, on a unit right-hand side.
const STOP: f64 = 1e-10;
/// ‖S² x‖ of a unit solution.
const SPIN: f64 = 1e-11;
/// ‖S² v‖ of a unit vector just put back.
const PUT_BACK: f64 = 1e-14;

/// The seeded H₀ of a case: levels a hartree apart, a factorized repulsion, and Hund's exchange
/// `exchange` a pair of orbitals with four times it on each, which puts a quintet under every
/// singlet.
fn integrals(exchange: f64) -> (Vec<f64>, Vec<f64>) {
    let mut rng = Seeded::splitmix64(7755);
    let mut h: Vec<f64> = rng.symmetric(N).iter().map(|v| 0.2 * v).collect();
    for p in 0..N {
        h[p * N + p] += p as f64;
    }
    let factors = [(); 3].map(|()| rng.symmetric(N));
    let eri = (0..N.pow(4))
        .map(|e| {
            let (tu, vw) = (e / (N * N), e % (N * N));
            let ([t, u], [v, w]) = ([tu / N, tu % N], [vw / N, vw % N]);
            let hund = match t == u {
                true if tu == vw => 4.0 * exchange,
                false if [t, u] == [v, w] || [t, u] == [w, v] => exchange,
                _ => 0.0,
            };
            hund + 0.1 * factors.iter().map(|b| b[tu] * b[vw]).sum::<f64>()
        })
        .collect();
    (h, eri)
}

/// What a case asks of the probe.
struct Case {
    /// Hund's exchange ([`integrals`]).
    exchange: f64,
    /// Whether the right-hand sides are singlets.
    singlets: bool,
    /// The part outside the singlets root 1 is given, once the right-hand sides are off it.
    outside: f64,
}

/// What one solve left.
#[derive(Debug)]
struct Solved {
    sweeps: usize,
    /// The largest `‖P (H₀ − E_r) P x − b‖` over the roots, b the right-hand side as given.
    residual: f64,
    /// The largest ‖S² x‖ / ‖x‖.
    spin: f64,
}

/// What the probe found.
struct Found {
    /// Each root's preconditioner, and it averaged once more.
    precondition: [Vec<f64>; 2],
    /// The vectors a root the first solve harvested.
    harvested: Vec<usize>,
    /// The solve as the crate runs it, harvesting, then deflated by what that left; then with no
    /// put-back.
    solved: [Result<Solved>; 3],
    /// The largest ‖S² v‖ / ‖v‖ of root 0's W, then AW.
    space: [f64; 2],
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: (Case, StringSet),
    probe: Slot<Output>,
}

impl Bus for Run {
    type Shared = (Case, StringSet);
    fn shared(&self) -> &(Case, StringSet) {
        &self.shared
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

struct Output {
    roots: DeviceBuf<f64>,
    /// A product's block, and S² on one.
    vectors: [DeviceBuf<f64>; 2],
    staging: Option<PinnedBuf<f64>>,
    strings: Option<PinnedBuf<u64>>,
    found: Option<Arc<Found>>,
}

#[derive(Clone, Copy)]
struct Probe;

/// The probe's scratch: its bytes, and the strings, the sigma, the CI's solver and the response's
/// tenants in it.
struct Laid {
    device: Layout,
    pinned: Layout,
    strings: Span<u64>,
    sigma: SigmaSpans,
    ci: CiSolver,
    response: Response,
}

impl Laid {
    fn new(set: &StringSet) -> Result<Self> {
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let strings = device.span(DeviceStringSet::staging_len(set));
        let sigma = SigmaSpans::new(&mut device, set, set)?;
        let no_vendor = |_| Err(Error::config("a subspace of 32 takes no syevd"));
        let ci = CiSolver::new(&mut device, &mut pinned, &sigma, (set, set), R, no_vendor)?;
        let sizes = (N, 0, N);
        let response = Response::new(&mut device, &mut pinned, &sigma, (set, set), sizes, (R, 1))
            .deflating(&mut device, &mut pinned);
        Ok(Self {
            device,
            pinned,
            strings,
            sigma,
            ci,
            response,
        })
    }
}

/// Which solve of the right-hand sides.
#[derive(Clone, Copy, PartialEq)]
enum Which {
    /// The crate's, harvesting.
    Harvesting,
    /// The crate's, deflated by what that left.
    Deflated,
    /// With no tables, so nothing put back.
    Plain,
}

/// The host ends and S².
struct Meter<'t, 'a> {
    ci: &'t Solving<'a>,
    set: &'t DeviceStringSet<'a>,
    /// S² on a block.
    image: &'t mut DeviceBuf<f64>,
    io: Option<PinnedBuf<f64>>,
    /// A packed vector's length.
    l: usize,
}

impl Meter<'_, '_> {
    /// `from`, read back.
    fn down(&mut self, gpu: &GpuResources, from: &impl DeviceSlice<f64>) -> Result<Vec<f64>> {
        let staging = self.io.take().expect("home");
        let (host, staging) = download_at(gpu.stream(), from, (0, from.len()), staging)?;
        self.io = Some(staging);
        Ok(host)
    }

    /// The largest ‖S² v‖ / ‖v‖ of the packed vectors `v`.
    fn spin(&mut self, gpu: &GpuResources, v: &Part<'_, f64>) -> Result<f64> {
        let mut image = part_mut(self.image, 0, v.len());
        (self.ci).spin_square(gpu, (self.set, self.set), v, &mut image)?;
        let (s2, io) = download_at(
            gpu.stream(),
            &image,
            (0, v.len()),
            self.io.take().expect("home"),
        )?;
        self.io = Some(io);
        let v = self.down(gpu, v)?;
        let each = s2.chunks(self.l).zip(v.chunks(self.l));
        Ok((each.map(|(s2, v)| norm(s2) / norm(v))).fold(0.0, f64::max))
    }
}

/// `n` vectors of `length`, off the roots.
fn extents(length: usize, n: usize) -> Extents {
    Extents {
        length,
        roots: R,
        vectors: n,
    }
}

/// A body's carved tenants and H₀.
struct Bench<'t, 'a> {
    operator: Operator<'t>,
    t: &'t mut Responding<'a>,
    product: &'t mut DeviceBuf<f64>,
    meter: Meter<'t, 'a>,
    /// The right-hand sides off the roots, before their scale.
    b: Vec<f64>,
}

impl Bench<'_, '_> {
    /// The seeded right-hand sides, singlets or of every even spin, off the roots.
    fn seed(&mut self, gpu: &GpuResources, singlets: bool) -> Status {
        let l = self.t.shape.length;
        let seeded = Seeded::splitmix64(7756).uniform(l * R);
        let staging = self.meter.io.take().expect("home");
        self.meter.io = Some(upload_at(gpu.stream(), &seeded, &mut self.t.b, 0, staging)?);
        let tables = self.t.singlets.as_ref().expect("a CAS's");
        let mut b = part_mut(&mut self.t.b, 0, l * R);
        if singlets {
            tables.put_back(gpu, &mut b)?;
        }
        off_roots(
            gpu,
            &self.t.c,
            &mut self.t.projection,
            extents(l, R),
            &mut b,
        )?;
        self.b = self.meter.down(gpu, &b)?;
        Ok(())
    }

    /// A unit vector of the other even spins alone, packed: S² of a seeded one.
    fn other_spins(&mut self, gpu: &GpuResources) -> Result<Vec<f64>> {
        let l = self.t.shape.length;
        let seeded = Seeded::splitmix64(7787).uniform(l);
        let io = self.meter.io.take().expect("home");
        self.meter.io = Some(upload_at(gpu.stream(), &seeded, &mut self.t.x, 0, io)?);
        let (v, mut image) = (part(&self.t.x, 0, l), part_mut(self.product, 0, l));
        let sets = (self.meter.set, self.meter.set);
        self.meter.ci.spin_square(gpu, sets, &v, &mut image)?;
        let mut other = self.meter.down(gpu, &image)?;
        let size = norm(&other);
        other.iter_mut().for_each(|v| *v /= size);
        Ok(other)
    }

    /// The harvested W made ready with AW, and root 0's spins.
    fn space(&mut self, gpu: &GpuResources) -> Result<[f64; 2]> {
        let l = self.t.shape.length;
        let (m, mut w, mut aw, counts) = self.t.deflation.take().expect("deflating");
        for root in 0..R {
            let t = &mut *self.t;
            let mut off = Projector {
                c: &t.c,
                drift: &t.drift,
                projection: &mut t.projection,
                sigma_scratch: &mut t.sigma_scratch,
                singlets: t.singlets.as_ref().filter(|_| t.singlet_roots),
            };
            let (mut w, mut aw) = (
                part_mut(&mut w, root * m * l, m * l),
                part_mut(&mut aw, root * m * l, m * l),
            );
            let one = extents(l, 1);
            images(gpu, &self.operator, &mut off, root, one, &mut w, &mut aw)?;
        }
        let spins = [
            self.meter.spin(gpu, &part(&w, 0, m * l))?,
            self.meter.spin(gpu, &part(&aw, 0, m * l))?,
        ];
        self.t.deflation = Some((m, w, aw, counts));
        Ok(spins)
    }

    /// One solve of the right-hand sides, each made unit, by [`Solve::run`].
    fn solve(&mut self, held: &mut Held<'_>, which: Which) -> Result<Solved> {
        let l = self.t.shape.length;
        let vectors = [0, 1].map(|root| Vector {
            column: 0,
            root,
            scale: 1.0 / norm(&self.b[root * l..][..l]),
        });
        let (m, mut w, aw, mut harvested) = self.t.deflation.take().expect("deflating");
        let (mut into, by);
        let deflation = match which {
            Which::Harvesting => {
                into = part_mut(&mut w, 0, l * m * R);
                Some(Deflation::Harvest(&mut into, &mut harvested))
            }
            Which::Deflated => {
                by = (part(&w, 0, l * m * R), part(&aw, 0, l * m * R));
                Some(Deflation::By(&by.0, &by.1))
            }
            Which::Plain => None,
        };
        let solve = Solve {
            step: "the probe",
            operator: self.operator,
            length: l,
            roots: R,
            tolerance: STOP,
        };
        let t = &mut *self.t;
        let tenants = SolveTenants {
            b: &t.b,
            rhs: &mut t.rhs,
            x: &mut t.x,
            precondition: &t.precondition,
            off: Projector {
                c: &t.c,
                drift: &t.drift,
                projection: &mut t.projection,
                sigma_scratch: &mut t.sigma_scratch,
                singlets: (t.singlets.as_ref())
                    .filter(|_| t.singlet_roots && which != Which::Plain),
            },
            solver: &mut t.solver,
            h_io: &mut t.h_io,
        };
        let mut counts = ResponseCounts::default();
        let mut residuals = [0.0; R];
        let ran = solve.run(
            held,
            &vectors,
            tenants,
            &mut residuals,
            deflation,
            &mut counts,
        );
        self.t.deflation = Some((m, w, aw, harvested));
        ran?;
        let (residual, spin) = self.left(held.gpu(GPU0), &vectors)?;
        Ok(Solved {
            sweeps: counts.sweeps,
            residual,
            spin,
        })
    }

    /// The largest `‖P (H₀ − E_r) P x − b‖` of the solution by one more product, nothing put back,
    /// b as seeded; and its spin.
    fn left(&mut self, gpu: &GpuResources, vectors: &[Vector]) -> Result<(f64, f64)> {
        let l = self.t.shape.length;
        let both = extents(l, R);
        let mut y = part_mut(self.product, 0, l * R);
        let t = &mut *self.t;
        let mut off = Projector {
            c: &t.c,
            drift: &t.drift,
            projection: &mut t.projection,
            sigma_scratch: &mut t.sigma_scratch,
            singlets: None,
        };
        let x = part(&t.x, 0, l * R);
        shifted(gpu, &self.operator, &mut off, &|i| i, both, &x, &mut y)?;
        let y = self.meter.down(gpu, &y)?;
        let each = y.chunks(l).zip(self.b.chunks(l)).zip(vectors);
        let residual = each.map(|((y, b), v)| {
            norm(&(y.iter().zip(b).map(|(y, b)| y - v.scale * b)).collect::<Vec<_>>())
        });
        let residual = residual.fold(0.0, f64::max);
        Ok((residual, self.meter.spin(gpu, &x)?))
    }
}
impl Step<Run> for Probe {
    const NAME: &'static str = "response probe";
    type Output = Output;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Output> {
        &bus.probe
    }

    fn placement(_: &(Case, StringSet)) -> Placement {
        Placement::Gpu0
    }

    fn mem_budget((_, set): &(Case, StringSet), budget: &Budget<'_>) -> Result<Output> {
        let laid = Laid::new(set)?;
        budget.scratch(0, Kind::Device, laid.device.bytes());
        budget.scratch(0, Kind::Pinned, laid.pinned.bytes());
        budget.locks([LockId::Gpu(0)]);
        let full = R * set.count().pow(2);
        Ok(Output {
            roots: budget.device(0, full),
            vectors: [(); 2].map(|()| budget.device(0, 2 * full)),
            staging: Some(budget.pinned(0, (2 * full).max(N.pow(4)))),
            strings: Some(budget.pinned(0, DeviceStringSet::staging_len(set))),
            found: None,
        })
    }

    fn compute(
        out: &mut Output,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let (case, set) = view.shared();
        let laid = Laid::new(set)?;
        let mut on = DeviceStringSet::new(scratch.device(0, laid.strings), set);
        let staged = out.strings.take().expect("home");
        out.strings = Some(on.upload(held.gpu(0).stream(), set, staged)?.sync()?);
        let mut sigma = laid.sigma.carve(scratch, 0);
        let (mut ci, mut t) = (laid.ci.carve(scratch), laid.response.carve(scratch));
        let (h, eri) = integrals(case.exchange);
        let io = out.staging.take().expect("home");
        let io = (sigma.set_integrals(held.gpu(0).stream(), 0.0, &h, &eri, io)?).sync()?;
        // Hund's exchange of 1 slows the Davidson's mean diagonal, so the cap is every solve's.
        let limits = (1e-12, MAX_ITERATIONS);
        let energies = ci
            .solve(held, &sigma, (&on, &on), limits, None, &mut out.roots)?
            .energies;
        let operator = Operator {
            sigma: &sigma,
            alpha: &on,
            beta: &on,
            layout: CiLayout::Symmetric,
            penalized: false,
            energies: &energies,
        };
        let whole = part(&out.roots, 0, out.roots.len());
        settle(held.gpu(0), &operator, &whole, &mut t)?;
        let (l, strings) = (t.shape.length, t.shape.strings);
        let [product, image] = &mut out.vectors;
        let mut bench = Bench {
            operator,
            t: &mut t,
            product,
            meter: Meter {
                ci: &ci,
                set: &on,
                image,
                io: Some(io),
                l,
            },
            b: Vec::new(),
        };
        let gpu = held.gpu(0);
        let own = (bench.meter).down(gpu, &part(&bench.t.precondition, 0, l * R))?;
        let mut averaged = own.clone();
        let host = set.singlets().expect("a CAS's");
        averaged.chunks_mut(l).for_each(|d| host.average(d));
        bench.seed(gpu, case.singlets)?;
        if case.outside > 0.0 {
            let gpu = held.gpu(0);
            let other = bench.other_spins(gpu)?;
            let mut roots = bench.meter.down(gpu, &out.roots)?;
            let (m, full) = (strings, roots.len() / R);
            for (at, v) in roots[full..].iter_mut().enumerate() {
                let (ia, ib) = (at / m, at % m);
                let whole = if ia == ib { 1.0 } else { 0.5_f64.sqrt() };
                *v += case.outside * whole * other[lower_index(ia.max(ib), ia.min(ib))];
            }
            let io = bench.meter.io.take().expect("home");
            bench.meter.io = Some(upload_at(gpu.stream(), &roots, &mut out.roots, 0, io)?);
            let whole = part(&out.roots, 0, out.roots.len());
            settle(gpu, &operator, &whole, bench.t)?;
        }
        let harvesting = bench.solve(held, Which::Harvesting);
        let space = bench.space(held.gpu(0))?;
        let deflated = bench.solve(held, Which::Deflated);
        let plain = bench.solve(held, Which::Plain);
        out.staging = bench.meter.io.take();
        let harvested = bench.t.deflation.as_ref().expect("deflating").3.clone();
        out.found = Some(Arc::new(Found {
            precondition: [own, averaged],
            harvested,
            solved: [harvesting, deflated, plain],
            space,
        }));
        Ok(())
    }

    fn load(
        _: &mut Output,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Output,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// `case` in one step on GPU 0.
fn run(case: Case) -> Arc<Found> {
    fb_core_gpu::check_library().expect("the library");
    fb_recipes::check_library().expect("the library");
    fb_ci::check_library().expect("the library");
    let bus = Arc::new(Run {
        ledger: ledger(&[0]).expect("a card"),
        locks: Locks::new(&[0]),
        shared: (case, StringSet::new(N, ELECTRONS).expect("the strings")),
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(Probe);
    let plan = dag.build(bus).expect("the plan");
    let executor = Executor::new(2);
    plan.budget(&executor).expect("the budget");
    plan.execute(&executor).expect("the step");
    Arc::clone(plan.output(Probe).found.as_ref().expect("found"))
}

/// The largest residual and ‖S² x‖ of a solve that converged.
fn within(what: &str, solved: &Result<Solved>, spin: f64) {
    let solved = solved.as_ref().unwrap_or_else(|e| panic!("{what}: {e}"));
    let (left, bar) = (solved.residual, (1.0 + MOVED) * STOP);
    assert!(left <= bar, "{what}: the residual {left:e} over {bar:e}");
    assert!(solved.spin <= spin, "{what}: ‖S² x‖ {:e}", solved.spin);
}

/// Hund's exchange puts a quintet under the singlets, so H₀ − E_r has a negative direction over the
/// layout. A solve kept in the singlets does not meet it, harvesting or deflated by a space that is
/// itself put back; the same solve with nothing put back does, from a right-hand side that is a
/// singlet to rounding, which is the case's guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_solve_over_a_quintet_stays_in_the_singlets() {
    let found = run(Case {
        exchange: 1.0,
        singlets: true,
        outside: 0.0,
    });
    let [harvesting, deflated, plain] = &found.solved;
    within("harvesting", harvesting, SPIN);
    within("deflated", deflated, SPIN);
    assert_eq!(found.harvested, [DEFLATION; R]);
    for (what, spin) in ["W", "AW"].iter().zip(found.space) {
        assert!(spin <= PUT_BACK, "{what}: ‖S² v‖ {spin:e}");
    }
    let refused = plain.as_ref().expect_err("the quintet is met");
    assert_eq!(refused.kind, ErrorKind::Divergence);
}

/// A solve over the pivots' product takes the sweeps of one over the product right on any vector, to
/// within one, and solves that one's equation: the residual here is by that product.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_solve_over_the_pivots_takes_the_whole_products_sweeps() {
    let found = run(Case {
        exchange: 0.0,
        singlets: true,
        outside: 0.0,
    });
    let what = ["harvesting", "deflated", "plain"];
    for (what, solved) in what.iter().zip(&found.solved) {
        within(what, solved, SPIN);
    }
    let sweeps = |at: usize| found.solved[at].as_ref().expect("solved").sweeps;
    let (kept, plain) = (sweeps(0), sweeps(2));
    assert!(kept.abs_diff(plain) <= 1, "{kept} sweeps, {plain} plain");
}

/// The response over N orbitals plans the sigma's scratch over the pivots at N_α = N_β, one string's
/// block in it for a vector that is no singlet, and the whole G's at another spin.
#[test]
fn each_spin_plans_its_own_sigma_scratch() {
    let planned = |na: usize, nb: usize| {
        let (alpha, beta) = (
            StringSet::new(N, na).expect("the strings"),
            StringSet::new(N, nb).expect("the strings"),
        );
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sigma = SigmaSpans::new(&mut device, &alpha, &beta).expect("a sigma");
        let (sets, sizes) = ((&alpha, &beta), (N, 0, N));
        let response = Response::new(&mut device, &mut pinned, &sigma, sets, sizes, (R, 1));
        (response.sigma_scratch.len(), sigma)
    };
    let (scratch, sigma) = planned(ELECTRONS, ELECTRONS);
    let set = StringSet::new(N, ELECTRONS).expect("the strings");
    let singlets = set.singlets().expect("a CAS's");
    assert_eq!(scratch, sigma.singlets_scratch_len(singlets));
    assert!(scratch < sigma.scratch_len(CiLayout::Symmetric));
    assert!(scratch >= sigma.block_scratch_len(CiLayout::Symmetric, 1));
    let (scratch, sigma) = planned(ELECTRONS + 1, ELECTRONS - 1);
    assert_eq!(scratch, sigma.scratch_len(CiLayout::Full));
}

/// A right-hand side of every even spin is solved as it was given, by the solve with nothing put
/// back: the same sweeps, its true residual against the side itself, and the other spins in x.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_right_hand_side_outside_the_singlets_is_not_put_back() {
    let found = run(Case {
        exchange: 0.0,
        singlets: false,
        outside: 0.0,
    });
    let what = ["harvesting", "deflated", "plain"];
    for (what, solved) in what.iter().zip(&found.solved) {
        within(what, solved, f64::INFINITY);
        let spin = solved.as_ref().expect("solved").spin;
        assert!(spin > 0.1, "{what}: ‖S² x‖ {spin:e}, taken to the singlets");
    }
    let sweeps = |at: usize| found.solved[at].as_ref().expect("solved").sweeps;
    assert_eq!(sweeps(0), sweeps(2), "a solve of its own");
}

/// A root 1e-7 outside the singlets, as the CI's penalized solve leaves one at a loose stop, takes
/// no put-back at its point: put back, the residual stops falling at a few times 1e-7, a thousand
/// times the stop, and then grows. The right-hand sides are singlets, so that only the root tells.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_root_outside_the_singlets_takes_no_put_back() {
    let found = run(Case {
        exchange: 0.0,
        singlets: true,
        outside: 1e-7,
    });
    for (what, solved) in ["harvesting", "deflated", "plain"]
        .iter()
        .zip(&found.solved)
    {
        within(what, solved, f64::INFINITY);
    }
}

/// A root's preconditioner is one value over each spatial configuration, to the mean's rounding:
/// it maps a singlet to one.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_preconditioner_is_averaged_over_each_configuration() {
    let found = run(Case {
        exchange: 0.0,
        singlets: true,
        outside: 0.0,
    });
    let [own, averaged] = &found.precondition;
    let off = relative_diff(own, averaged);
    assert!(off <= 1e-14, "averaged again it moves by {off:e}");
}

//! `fb_ci::solver` on GPU 0 (tier 4), in a step of its own, since the
//! Davidson runs on a step's guards: the roots of `direct_spin1.json`'s
//! cases against PySCF's `fci.direct_spin1`, singlets and triplets, a warm
//! start from a solve's own roots and one of other spins, the singlets of an
//! exchange that puts quintets past the penalty's reach below them, those of
//! seeded sectors against the dense spectrum and by their iterations, and S²
//! on a vector against the host oracle (`oracles/`); and over a restricted
//! space (`docs/rasscf.md`, "The CI"), the roots of
//! `ras_direct_spin1.json`'s cases against the masked `fci.direct_spin1`,
//! those at one hole at least against a dense P H P, and S² against the
//! oracle over the space.
//!
//! The bars, by analysis (`docs/casscf.md`, "The bars"):
//!
//! - the energies at 1e-10 hartree. The residual is 1e-12 relative to
//!   `max |H̃_ii|`, about 1e-10 hartree, and the energy is second order in
//!   it, `‖r‖² / gap`, ~1e-20 over the cases' gaps of 1e-2 and more; the
//!   reference is converged to 1e-13 and checked against the dense
//!   spectrum. What is left is the energies' own roundoff, ~1e-13 at
//!   |E| ~ 100. The singlets are solved in the M_s = 0 sector, where every
//!   case has a triplet below its second singlet, so they come out in
//!   order only if the penalty works; the triplets in M_s = 1, where the
//!   lowest states are triplets and quintets lie above.
//! - a solve started from its own converged roots returns after one
//!   iteration, the start's products alone.
//! - S² against the oracle at 1e-12 of the largest element: the same
//!   terms, of order one, a few tens a row, summed in another order.
//! - over a space (`docs/rasscf.md`, "The bars"), the energies at 1e-10
//!   hartree by the same argument, the masked reference's roots
//!   diagonalized dense and refused above a residual of 1e-10, and each
//!   ⟨S²⟩ at 1e-8: ⟨S²⟩ − S(S+1) is second order in the residual over the
//!   penalty's gap of 2λ, ~1e-20, so 1e-8 leaves room for the roundoff of
//!   a few hundred terms of order one alone.

#![expect(clippy::unwrap_used, clippy::print_stdout, reason = "a test binary")]
#![expect(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]
#![expect(clippy::cast_possible_truncation, reason = "test sizes are literals")]

mod oracles;

use std::f64::consts::FRAC_1_SQRT_2;
use std::sync::Arc;

use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::solver::{Roots, Solver};
use fb_ci::strings::{DeviceStringSet, Space, StringSet};
use fb_core::dense::{ascending, jacobi};
use fb_core::error_handling::{Error, ErrorKind, Result, Status};
use fb_core::primitives::{lower_index, max_abs, triangle_len};
use fb_core::testing::{Seeded, max_abs_diff};
use fb_core_gpu::budget::{
    Budget, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, PinnedBuf, Span,
};
use fb_core_gpu::device::{DeviceSlice, part};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View, WriteScratch,
};
use fb_core_gpu::testing::ledger;
use oracles::space::host_spin_square_space;
use oracles::{host_sigma, host_spin_square};

/// The solves' relative tolerance, the C++ tree's.
const TOLERANCE: f64 = 1e-12;

/// The solves' limits but where a case takes its own.
const LIMITS: (f64, usize) = (TOLERANCE, 100);

/// A CAS root's ⟨S²⟩ from S(S+1). Another spin's share q of a root is
/// under the residual over the penalty's gap, `1e-10 / 2`, and enters as
/// `6 q²`, ~1e-20: what is left is the roundoff of `xᵀ S² x`, at most
/// 36 links' terms of order one an element, under 100 ε, ~2e-14.
const SPIN: f64 = 1e-12;

/// One solve, or one S² product, over a sector.
struct Job {
    name: String,
    alpha: StringSet,
    beta: StringSet,
    /// E_core, h_eff and (tu|vw); empty for an S² job.
    integrals: (f64, Vec<f64>, Vec<f64>),
    roots: usize,
    /// For an S² job, the block in the solver's layout.
    x: Option<Vec<f64>>,
    /// The warm solve's start in the full layout, or `None` for the cold
    /// solve's roots.
    start: Option<Vec<f64>>,
    /// A restricted space and its extended space over the two sets, or
    /// `None` for the CAS.
    spaces: Option<(Space, Space)>,
    /// The relative tolerance and the most iterations.
    limits: (f64, usize),
}

impl Job {
    fn symmetric(&self) -> bool {
        self.alpha.n_electrons() == self.beta.n_electrons()
    }
}

/// What a job gave: the cold solve's roots and the warm one's, or S² x.
#[derive(Clone, Default)]
struct Outcome {
    cold: Option<Roots>,
    warm: Option<Roots>,
    spin: Vec<f64>,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    jobs: Vec<Job>,
    probe: Slot<Solved>,
}

impl Bus for Run {
    type Shared = Vec<Job>;
    fn shared(&self) -> &Vec<Job> {
        &self.jobs
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

/// A job's buffers.
struct Buffers {
    /// The sets' device copies, tenants of the step's scratch.
    sets: Option<(Span<u64>, Option<Span<u64>>)>,
    sigma: Option<SigmaSpans>,
    solver: Option<Solver>,
    /// The roots of the cold solve, then the warm one's.
    cold: DeviceBuf<f64>,
    warm: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
}

struct Solved {
    held: Vec<Buffers>,
    results: Vec<Outcome>,
}

#[derive(Clone, Copy)]
struct Probe;

/// The upload of `set` into `copy`, with the tables of `spaces` when it is
/// their α set, synced.
fn upload_set(
    held: &mut Held<'_>,
    copy: &mut DeviceStringSet,
    set: &StringSet,
    spaces: Option<&(Space, Space)>,
    staging: PinnedBuf<u64>,
) -> Result<PinnedBuf<u64>> {
    let stream = held.gpu(0).stream();
    match spaces {
        Some((space, extended)) => copy.upload_space(stream, set, (space, extended), staging),
        None => copy.upload(stream, set, staging),
    }?
    .sync()
}

impl Step<Run> for Probe {
    const NAME: &'static str = "ci solver probe";
    type Output = Solved;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Solved> {
        &bus.probe
    }

    fn placement(_: &Vec<Job>) -> Placement {
        Placement::Gpu0
    }

    fn mem_budget(jobs: &Vec<Job>, budget: &Budget<'_>) -> Result<Solved> {
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let mut held = Vec::new();
        for job in jobs {
            let one = job.symmetric();
            let sets = (
                device.span(DeviceStringSet::staging_len(&job.alpha)),
                (!one).then(|| device.span(DeviceStringSet::staging_len(&job.beta))),
            );
            let sigma = match &job.spaces {
                Some((space, extended)) => {
                    SigmaSpans::restricted(&mut device, &job.alpha, &job.beta, (space, extended))?
                }
                None => SigmaSpans::new(&mut device, &job.alpha, &job.beta)?,
            };
            let solver = Solver::new(
                &mut device,
                &mut pinned,
                &sigma,
                (&job.alpha, &job.beta),
                job.roots,
                |order| Err(Error::config(format!("no syevd at order {order}"))),
            )?;
            let dim = sigma.dim(CiLayout::Full);
            let width = dim * job.roots;
            let staging = sigma
                .staging_len()
                .max(width)
                .max(job.x.as_ref().map_or(0, Vec::len));
            let strings = DeviceStringSet::staging_len(&job.alpha)
                .max(DeviceStringSet::staging_len(&job.beta));
            held.push(Buffers {
                sets: Some(sets),
                sigma: Some(sigma),
                solver: Some(solver),
                cold: budget.device(0, width.max(job.x.as_ref().map_or(0, Vec::len))),
                warm: budget.device(0, width.max(job.x.as_ref().map_or(0, Vec::len))),
                staging: Some(budget.pinned(0, staging)),
                strings_staging: Some(budget.pinned(0, strings)),
            });
        }
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        budget.locks([LockId::Gpu(0)]);
        Ok(Solved {
            held,
            results: Vec::new(),
        })
    }

    fn compute(
        out: &mut Solved,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        for (job, h) in view.shared().iter().zip(&mut out.held) {
            let (on_a, on_b) = h.sets.take().expect("home");
            let mut sets = (
                DeviceStringSet::new(scratch.device(0, on_a), &job.alpha),
                on_b.map(|on| DeviceStringSet::new(scratch.device(0, on), &job.beta)),
            );
            let mut sigma = h.sigma.take().expect("home").carve(scratch, 0);
            let mut strings = h.strings_staging.take().expect("home");
            strings = upload_set(held, &mut sets.0, &job.alpha, job.spaces.as_ref(), strings)?;
            if let Some(beta) = sets.1.as_mut() {
                strings = upload_set(held, beta, &job.beta, None, strings)?;
            }
            h.strings_staging = Some(strings);
            let (alpha, beta) = (&sets.0, sets.1.as_ref().unwrap_or(&sets.0));
            let mut solving = h.solver.take().expect("home").carve(scratch);
            let mut staging = h.staging.take().expect("home");
            let mut result = Outcome::default();
            if let Some(x) = &job.x {
                staging[..x.len()].copy_from_slice(x);
                let stream = held.gpu(0).stream();
                staging = stream.upload(&mut h.cold, staging)?.sync()?;
                let (xd, mut yd) = (part(&h.cold, 0, x.len()), part_of(&mut h.warm, x.len()));
                solving.spin_square(&*held.gpu(0), (alpha, beta), &xd, &mut yd)?;
                staging = held.gpu(0).stream().download(staging, &yd)?.sync()?;
                result.spin = staging[..x.len()].to_vec();
            } else {
                let (e_core, hh, eri) = &job.integrals;
                staging = sigma
                    .set_integrals(held.gpu(0).stream(), *e_core, hh, eri, staging)?
                    .sync()?;
                result.cold = Some(solving.solve(
                    held,
                    &sigma,
                    (alpha, beta),
                    job.limits,
                    None,
                    &mut h.cold,
                )?);
                if let Some(start) = &job.start {
                    staging[..start.len()].copy_from_slice(start);
                    let stream = held.gpu(0).stream();
                    staging = stream.upload(&mut h.cold, staging)?.sync()?;
                }
                let start = part(&h.cold, 0, h.cold.len());
                result.warm = Some(solving.solve(
                    held,
                    &sigma,
                    (alpha, beta),
                    job.limits,
                    Some(start),
                    &mut h.warm,
                )?);
            }
            h.staging = Some(staging);
            out.results.push(result);
        }
        Ok(())
    }
    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The head of `buf`, `len` long, writable.
fn part_of(buf: &mut DeviceBuf<f64>, len: usize) -> fb_core_gpu::device::PartMut<'_, f64> {
    fb_core_gpu::device::part_mut(buf, 0, len)
}

/// Every job run in one step on GPU 0, its results in order.
fn run(jobs: Vec<Job>) -> Vec<Outcome> {
    try_run(jobs).unwrap()
}

/// [`run`], or the first solve's error.
fn try_run(jobs: Vec<Job>) -> Result<Vec<Outcome>> {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    fb_ci::check_library().unwrap();
    let bus = Arc::new(Run {
        ledger: ledger(&[0]).unwrap(),
        locks: Locks::new(&[0]),
        jobs,
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(Probe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor)?;
    Ok(plan.output(Probe).results.clone())
}

/// The cases of `direct_spin1.json`.
fn cases() -> Vec<serde_json::Value> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/direct_spin1.json");
    let text = std::fs::read_to_string(path).unwrap();
    let doc: serde_json::Value = serde_json::from_str(&text).unwrap();
    doc["cases"].as_array().unwrap().clone()
}

/// The `values` of an array of `direct_spin1.json`.
fn values(v: &serde_json::Value) -> Vec<f64> {
    v["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// A case's sector moved by `shift` electrons from β to α, and its lowest
/// `roots` reference energies of spin `two_s / 2`.
fn job(case: &serde_json::Value, shift: usize, roots: usize) -> (Job, Vec<f64>) {
    let n = case["n_orbitals"].as_u64().unwrap() as usize;
    let na = case["n_alpha"].as_u64().unwrap() as usize + shift;
    let nb = case["n_beta"].as_u64().unwrap() as usize - shift;
    let s2 = if shift == 0 { 0.0 } else { 2.0 };
    let want: Vec<f64> = case["roots"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| (r["s2"].as_f64().unwrap() - s2).abs() < 1e-6)
        .map(|r| r["energy"].as_f64().unwrap())
        .take(roots)
        .collect();
    assert_eq!(
        want.len(),
        roots,
        "{}: too few reference roots",
        case["name"]
    );
    let job = Job {
        name: format!("{} ({na}, {nb})", case["name"].as_str().unwrap()),
        alpha: StringSet::new(n, na).unwrap(),
        beta: StringSet::new(n, nb).unwrap(),
        integrals: (
            case["e_core"].as_f64().unwrap(),
            values(&case["h1"]),
            values(&case["eri"]),
        ),
        roots,
        x: None,
        start: None,
        spaces: None,
        limits: LIMITS,
    };
    (job, want)
}

/// The lowest singlets, three of each case, and its lowest triplets, two,
/// at 1e-10 hartree of PySCF's, each ⟨S²⟩ at S(S+1); and a solve from its
/// own roots returns after one iteration at the same energies.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_roots_match_pyscfs_singlets_and_triplets() {
    let (mut jobs, mut wants) = (Vec::new(), Vec::new());
    for case in cases() {
        for (shift, roots) in [(0, 3), (1, 2)] {
            let (job, want) = job(&case, shift, roots);
            jobs.push(job);
            wants.push((want, if shift == 0 { 0.0 } else { 2.0 }));
        }
    }
    let names: Vec<String> = jobs.iter().map(|j| j.name.clone()).collect();
    let results = run(jobs);
    for ((name, (want, s2)), result) in names.iter().zip(&wants).zip(&results) {
        let cold = result.cold.as_ref().unwrap();
        let warm = result.warm.as_ref().unwrap();
        println!(
            "{name}: {} iterations cold, {} warm",
            cold.iterations, warm.iterations
        );
        for (r, w) in want.iter().enumerate() {
            for (what, roots) in [("cold", cold), ("warm", warm)] {
                let error = (roots.energies[r] - w).abs();
                assert!(
                    error < 1e-10,
                    "{name}, {what} root {r}: {} against {w}, off {error:e}",
                    roots.energies[r]
                );
                let off = (roots.spin_squares[r] - s2).abs();
                assert!(off < SPIN, "{name}, {what} root {r}: <S^2> off by {off:e}");
            }
        }
        assert_eq!(
            warm.iterations, 1,
            "{name}: a start from converged roots iterated"
        );
    }
}

/// Two singlets of each singlet sector, the CAS(6,6)s kept in the
/// singlets and the CAS(4,4)s too small to be: started from seeded
/// symmetric vectors, of every even spin, a solve takes the penalty's path
/// and gives the cold solve's roots, neither a quintet nor a missed one.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_start_of_other_spins_gives_the_singlets() {
    let (mut jobs, mut wants) = (Vec::new(), Vec::new());
    for case in cases() {
        let (mut job, want) = job(&case, 0, 2);
        let m = job.alpha.count();
        let mut state = Seeded::splitmix64(7429);
        let mut start = Vec::new();
        for _ in 0..2 {
            // Of both signs: a positive one is nearly the closed shells'.
            let a: Vec<f64> = (0..m * m).map(|_| state.next_f64() - 0.5).collect();
            let x: Vec<f64> = (0..m * m).map(|e| a[e] + a[e % m * m + e / m]).collect();
            let spin = host_spin_square(&job.alpha, &job.beta, &x);
            let norm: f64 = x.iter().map(|v| v * v).sum();
            let s2: f64 = x.iter().zip(&spin).map(|(x, y)| x * y).sum::<f64>() / norm;
            assert!(s2 > 1e-3, "{}: the start's <S^2> is {s2}", job.name);
            start.extend(x.iter().map(|v| v / norm.sqrt()));
        }
        job.start = Some(start);
        jobs.push(job);
        wants.push(want);
    }
    let names: Vec<String> = jobs.iter().map(|j| j.name.clone()).collect();
    for ((name, want), result) in names.iter().zip(&wants).zip(run(jobs)) {
        let warm = result.warm.unwrap();
        for (r, w) in want.iter().enumerate() {
            let error = (warm.energies[r] - w).abs();
            assert!(error < 1e-10, "{name}, root {r}: off {error:e}");
            let s2 = warm.spin_squares[r].abs();
            assert!(s2 < SPIN, "{name}, root {r}: <S^2> is {s2:e}");
        }
    }
}

/// Hund's exchange over five orbitals, `(pq|pq) = (pq|qp) = 1.5` hartree
/// and `(pp|pp) = 15`, in orbitals turned by a seeded rotation, two
/// electrons of each spin. Before the turn four singly occupied orbitals
/// are closed under H, at `Σ ε − 1.5 S(S + 1)`: the lowest singlets are the
/// two of the lowest four orbitals and one of the next choice, and the
/// quintets lie 9 below them, past the 6 the penalty lifts. So the penalty
/// alone refuses its roots, and so does a solve whose directions are not
/// put back, whose rounding grows into a quintet.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_quintet_past_the_penaltys_reach_leaves_the_singlets() {
    const N: usize = 5;
    let levels = [-1.0, -0.8, -0.5, -0.3, 0.1];
    let (exchange, repulsion) = (1.5, 15.0);
    let turn = Seeded::splitmix64(7429).orthogonal(N);
    let turn: Vec<&[f64]> = turn.chunks(N).collect();
    let mut h = vec![0.0; N * N];
    for (e, h) in h.iter_mut().enumerate() {
        let (a, b) = (e / N, e % N);
        *h = (0..N).map(|p| levels[p] * turn[p][a] * turn[p][b]).sum();
    }
    let mut eri = vec![0.0; N.pow(4)];
    for (e, v) in eri.iter_mut().enumerate() {
        let [a, b, c, d] = [e / N.pow(3), e / N.pow(2) % N, e / N % N, e % N];
        for p in 0..N {
            for q in 0..N {
                let (on_p, on_q) = (turn[p], turn[q]);
                *v += match p == q {
                    true => repulsion * on_p[a] * on_p[b] * on_p[c] * on_p[d],
                    false => exchange * on_p[a] * on_q[b] * (on_p[c] * on_q[d] + on_q[c] * on_p[d]),
                };
            }
        }
    }
    let results = run(vec![Job {
        name: "Hund".to_owned(),
        alpha: StringSet::new(N, 2).unwrap(),
        beta: StringSet::new(N, 2).unwrap(),
        integrals: (0.0, h, eri),
        roots: 3,
        x: None,
        start: None,
        spaces: None,
        limits: LIMITS,
    }]);
    let (cold, warm) = (&results[0].cold, &results[0].warm);
    for roots in [cold.as_ref().unwrap(), warm.as_ref().unwrap()] {
        for (r, want) in [-2.6, -2.6, -2.2].into_iter().enumerate() {
            let error = (roots.energies[r] - want).abs();
            assert!(
                error < 1e-10,
                "root {r}: {}, off {error:e}",
                roots.energies[r]
            );
            let s2 = roots.spin_squares[r].abs();
            assert!(s2 < SPIN, "root {r}: <S^2> is {s2:e}");
        }
    }
}

/// A singlet sector of levels from −1 to 1 hartree with `(pp|pp) = 4` and
/// `(pp|qq) = 0.3`, its hops and its exchange seeded.
#[derive(Clone, Copy, Debug)]
struct Model {
    /// The active orbitals.
    n: usize,
    /// The electrons of each spin.
    electrons: usize,
    seed: u64,
    /// The most `(pq|pq) = (pq|qp)`, each at least half of it.
    exchange: f64,
    /// The most `h_pq`.
    hop: f64,
}

/// `model`'s solve for its lowest `roots` roots at `tolerance`.
fn model_job(model: &Model, roots: usize, tolerance: f64) -> Job {
    let &Model {
        n,
        electrons,
        seed,
        exchange,
        hop,
    } = model;
    let mut state = Seeded::splitmix64(seed);
    let (mut h, mut eri) = (vec![0.0; n * n], vec![0.0; n.pow(4)]);
    let at = |t: usize, u: usize, v: usize, w: usize| ((t * n + u) * n + v) * n + w;
    for p in 0..n {
        h[p * n + p] = 2.0 * p as f64 / (n - 1) as f64 - 1.0;
        eri[at(p, p, p, p)] = 4.0;
        for q in 0..p {
            let v = hop * state.next_f64();
            (h[p * n + q], h[q * n + p]) = (v, v);
            let k = 0.5 * exchange * (1.0 + state.next_f64());
            (eri[at(p, p, q, q)], eri[at(q, q, p, p)]) = (0.3, 0.3);
            for on in [
                at(p, q, p, q),
                at(p, q, q, p),
                at(q, p, p, q),
                at(q, p, q, p),
            ] {
                eri[on] = k;
            }
        }
    }
    Job {
        name: format!("({electrons}, {electrons}) in {n}, seed {seed}, K {exchange}, {roots}"),
        alpha: StringSet::new(n, electrons).unwrap(),
        beta: StringSet::new(n, electrons).unwrap(),
        integrals: (0.0, h, eri),
        roots,
        x: None,
        start: None,
        spaces: None,
        limits: (tolerance, 200),
    }
}

/// The lowest singlets' energies by the dense spectrum of `H + 100 S²`
/// over the packed vectors, both by the host oracles: S² is zero on a
/// singlet and lifts every other spin of the layout by 600.
fn dense_singlets(job: &Job) -> Vec<f64> {
    let (m, length) = (job.alpha.count(), triangle_len(job.alpha.count()));
    let (e_core, h, eri) = &job.integrals;
    let mut a = vec![0.0; length * length];
    for (j, column) in a.chunks_mut(length).enumerate() {
        let mut unit = vec![0.0; length];
        unit[j] = 1.0;
        let x = host_unpack(m, &unit);
        let mut y = host_sigma(&job.alpha, &job.beta, *e_core, h, eri, &x);
        let s2 = host_spin_square(&job.alpha, &job.beta, &x);
        y.iter_mut().zip(&s2).for_each(|(y, s)| *y += 100.0 * s);
        column.copy_from_slice(&host_pack(m, &y));
    }
    let mut vectors = vec![0.0; length * length];
    jacobi(&mut a, &mut vectors, length);
    (ascending(&a, length).iter())
        .map(|&i| a[i * (length + 1)])
        .collect()
}

/// The lowest singlets of seeded sectors of 105 of them, at weak and at
/// strong exchange, are the dense spectrum's, none missed: at the solves'
/// tolerance within 1e-10, and at the loosest one a solve takes within the
/// residual's bar, which is how far a Ritz value may be from an eigenvalue.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn no_singlet_is_missed_at_the_loosest_tolerance() {
    const LOOSEST: f64 = 1e-7;
    let mut jobs = Vec::new();
    for (seed, exchange) in [(7775, 0.1), (7776, 1.0)] {
        for roots in [1, 2, 3] {
            for tolerance in [TOLERANCE, LOOSEST] {
                let model = Model {
                    n: 6,
                    electrons: 2,
                    seed,
                    exchange,
                    hop: 0.1,
                };
                jobs.push(model_job(&model, roots, tolerance));
            }
        }
    }
    // Six jobs a Hamiltonian.
    let dense: Vec<Vec<f64>> = jobs.iter().step_by(6).map(dense_singlets).collect();
    let of: Vec<(String, f64)> = (jobs.iter())
        .map(|j| (j.name.clone(), j.limits.0))
        .collect();
    for (at, ((name, tolerance), result)) in of.iter().zip(run(jobs)).enumerate() {
        let cold = result.cold.unwrap();
        // `max |H̃_ii|` is under 16: (pp|pp) twice, six of the rest and λ.
        let bar = (16.0 * tolerance).max(1e-10);
        let off = max_abs_diff(&cold.energies, &dense[at / 6][..cold.energies.len()]);
        println!(
            "{name} at {tolerance:e}: {} iterations, {off:.1e}",
            cold.iterations
        );
        assert!(
            off <= bar,
            "{name} at {tolerance:e}: off {off:e} of {bar:e}"
        );
    }
}

/// The singlets' solve takes the iterations of its own diagonal: diag(H)'s
/// mean over each spatial configuration, no penalty in it. At weak exchange
/// it takes 30, and 129 with the penalty left in; at strong exchange 65,
/// and over 200 with each determinant's own element in the mean's place.
/// Each bound is twice the first and at most two thirds of the second, so
/// rounding's few iterations do not reach it.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_singlets_diagonal_is_the_mean_without_the_penalty() {
    let cases = [(7776, 0.05, 60), (7771, 1.0, 130)].map(|(seed, exchange, most)| {
        let model = Model {
            n: 7,
            electrons: 3,
            seed,
            exchange,
            hop: 0.1,
        };
        (model, most)
    });
    let jobs = cases
        .iter()
        .map(|(model, _)| model_job(model, 1, TOLERANCE));
    let results = run(jobs.collect());
    for ((model, most), result) in cases.into_iter().zip(results) {
        let cold = result.cold.unwrap().iterations;
        println!("{model:?}: {cold} iterations");
        assert!(cold <= most, "{model:?}: {cold} iterations, over {most}");
    }
}

/// A solve that reaches its cap, kept in the singlets or by the penalty
/// alone, fails naming the cap and the largest residual.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_solve_at_its_cap_names_it_and_the_residual() {
    let case = &cases()[1];
    for shift in [0, 1] {
        let (mut job, _) = job(case, shift, 1);
        job.limits = (TOLERANCE, 3);
        let name = job.name.clone();
        let error = try_run(vec![job]).map(|_| name).unwrap_err();
        assert_eq!(error.kind, ErrorKind::MaxIterationsExceeded);
        let text = error.to_string();
        println!("{text}");
        assert!(
            text.contains("ci solve") && text.contains("after 3 iterations, the largest |r| "),
            "{text}"
        );
    }
}

/// The packed vectors of `x`, `m (m + 1) / 2` each, unpacked: element
/// `(a, b)` the triangle's `(max, min)`, over √2 off the diagonal.
// Not fb_core::primitives::unpack_lower: each off-diagonal element is over √2.
fn host_unpack(m: usize, x: &[f64]) -> Vec<f64> {
    x.chunks(triangle_len(m))
        .flat_map(|v| {
            (0..m * m).map(move |e| {
                let (a, b) = (e / m, e % m);
                let (hi, lo) = (a.max(b), a.min(b));
                let value = v[lower_index(hi, lo)];
                if a == b { value } else { FRAC_1_SQRT_2 * value }
            })
        })
        .collect()
}

/// The full vectors of `x`, `m²` each, packed.
// Not fb_core::primitives::pack_lower: each off-diagonal pair is summed over √2.
fn host_pack(m: usize, x: &[f64]) -> Vec<f64> {
    x.chunks(m * m)
        .flat_map(|v| {
            (0..m).flat_map(move |a| {
                (0..=a).map(move |b| {
                    if a == b {
                        v[a * m + a]
                    } else {
                        FRAC_1_SQRT_2 * (v[a * m + b] + v[b * m + a])
                    }
                })
            })
        })
        .collect()
}

/// S² of a random block within 1e-12 of the largest element of the
/// oracle's, over closed and open sectors, an empty β spin, a full α one,
/// and both layouts: the symmetric one's packed vectors against the
/// oracle's product of their unpacking, packed again (S² commutes with the
/// swap of the two strings).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn s2_on_a_vector_matches_the_host_oracle() {
    let shapes = [
        (4, 2, 2),
        (6, 3, 3),
        (6, 3, 2),
        (6, 4, 1),
        (5, 3, 0),
        (5, 5, 2),
        (8, 4, 4),
        (7, 5, 3),
    ];
    let k = 2;
    let mut jobs = Vec::new();
    let mut fulls = Vec::new();
    for (n, na, nb) in shapes {
        let (alpha, beta) = (
            StringSet::new(n, na).unwrap(),
            StringSet::new(n, nb).unwrap(),
        );
        let symmetric = na == nb;
        let m = alpha.count();
        let length = if symmetric {
            triangle_len(m)
        } else {
            m * beta.count()
        };
        let mut rng = Seeded::splitmix64(3062 + 10 * n as u64 + na as u64);
        let x = rng.uniform(length * k);
        fulls.push(if symmetric {
            host_unpack(m, &x)
        } else {
            x.clone()
        });
        jobs.push(Job {
            name: format!("n {n}, ({na}, {nb})"),
            alpha,
            beta,
            integrals: (0.0, Vec::new(), Vec::new()),
            roots: 1,
            x: Some(x),
            start: None,
            spaces: None,
            limits: LIMITS,
        });
    }
    let shapes: Vec<(String, StringSet, StringSet)> = jobs
        .iter()
        .map(|j| (j.name.clone(), j.alpha.clone(), j.beta.clone()))
        .collect();
    let results = run(jobs);
    for (((name, alpha, beta), full), result) in shapes.iter().zip(&fulls).zip(&results) {
        let dim = alpha.count() * beta.count();
        let want: Vec<f64> = full
            .chunks(dim)
            .flat_map(|c| host_spin_square(alpha, beta, c))
            .collect();
        let want = if alpha.n_electrons() == beta.n_electrons() {
            host_pack(alpha.count(), &want)
        } else {
            want
        };
        let top = max_abs(&want);
        let off = max_abs_diff(&result.spin, &want);
        assert!(off <= 1e-12 * top, "{name}: S^2 off by {off:e} of {top:e}");
    }
}

/// The sets of a restricted space of N_α and N_β in n orbitals, RAS1 and
/// RAS3 of `n1` and `n3`, `fewest` to `holes` holes and at most `electrons`
/// electrons, built at one more of each, and the space and its extended
/// space.
fn restricted(
    n: usize,
    (na, nb): (usize, usize),
    (n1, n3): (usize, usize),
    (fewest, holes, electrons): (usize, usize, usize),
) -> (StringSet, StringSet, (Space, Space)) {
    let set = |e| StringSet::restricted(n, e, n1, n3, holes + 1, electrons + 1).unwrap();
    let (alpha, beta) = (set(na), set(nb));
    let space = Space::new(&alpha, &beta, fewest, holes, electrons).unwrap();
    let below = fewest.saturating_sub(1);
    let extended = Space::new(&alpha, &beta, below, holes + 1, electrons + 1).unwrap();
    (alpha, beta, (space, extended))
}

/// The cases of `ras_direct_spin1.json`, each a solve of its stored roots'
/// count over its space and its integrals (`direct_spin1.json`'s case it
/// names), with the roots' energies and the sector's ⟨S²⟩. With `lower`,
/// over the spaces of its `lower_limit` in their stead: a case's limits
/// and `min_holes`, and the dense P H P's roots.
fn ras_jobs(lower: bool) -> Vec<(Job, Vec<f64>, f64)> {
    let read = |name: &str| -> serde_json::Value {
        let path = format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"));
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    };
    let spin1 = cases();
    let doc = read("ras_direct_spin1.json");
    let cases = doc["cases"].as_array().unwrap();
    let limited = doc["lower_limit"].as_array().unwrap();
    let of = |name: &serde_json::Value| cases.iter().find(|c| c["name"] == *name).unwrap();
    // Each case and what overrides its space and its roots.
    let picked: Vec<_> = if lower {
        limited.iter().map(|l| (of(&l["case"]), Some(l))).collect()
    } else {
        cases.iter().map(|c| (c, None)).collect()
    };
    picked
        .into_iter()
        .map(|(case, limit)| {
            let int = |key: &str| case[key].as_u64().unwrap() as usize;
            let ras: Vec<usize> = (case["ras"].as_array().unwrap().iter())
                .map(|x| x.as_u64().unwrap() as usize)
                .collect();
            let (alpha, beta, spaces) = restricted(
                int("n_orbitals"),
                (int("n_alpha"), int("n_beta")),
                (ras[0], ras[2]),
                (
                    limit.map_or(0, |l| l["min_holes"].as_u64().unwrap() as usize),
                    int("max_holes"),
                    int("max_electrons"),
                ),
            );
            let dimension = &limit.unwrap_or(case)["dimension"];
            assert_eq!(spaces.0.dimension() as u64, dimension.as_u64().unwrap());
            let source = spin1
                .iter()
                .find(|c| c["name"] == case["integrals"])
                .unwrap();
            let energy = |r: &serde_json::Value| r["energy"].as_f64().unwrap();
            let want: Vec<f64> = match limit {
                Some(l) => (l["energies"].as_array().unwrap().iter())
                    .map(|e| e.as_f64().unwrap())
                    .collect(),
                None => case["roots"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(energy)
                    .collect(),
            };
            let job = Job {
                name: case["name"].as_str().unwrap().to_owned(),
                alpha,
                beta,
                integrals: (
                    source["e_core"].as_f64().unwrap(),
                    values(&source["h1"]),
                    values(&source["eri"]),
                ),
                roots: want.len(),
                x: None,
                start: None,
                spaces: Some(spaces),
                limits: LIMITS,
            };
            (job, want, case["target_s2"].as_f64().unwrap())
        })
        .collect()
}

/// Over each of `count` spaces of `cases`, every reference root within
/// 1e-10 hartree at a residual of 1e-12 relative to `max |H̃_ii|`, each ⟨S²⟩
/// the sector's at 1e-8; and a solve from its own roots returns after one
/// iteration at the same energies.
fn restricted_roots(cases: Vec<(Job, Vec<f64>, f64)>, count: usize) {
    let (mut jobs, mut wants) = (Vec::new(), Vec::new());
    for (job, want, s2) in cases {
        let (space, _) = job.spaces.as_ref().unwrap();
        assert!(
            space.blocks().len() > 1,
            "{}: a space of one block",
            job.name
        );
        jobs.push(job);
        wants.push((want, s2));
    }
    assert_eq!(jobs.len(), count, "every case of the fixture");
    let names: Vec<String> = jobs.iter().map(|j| j.name.clone()).collect();
    let results = run(jobs);
    for ((name, (want, s2)), result) in names.iter().zip(&wants).zip(&results) {
        let cold = result.cold.as_ref().unwrap();
        let warm = result.warm.as_ref().unwrap();
        println!(
            "{name}: {} iterations cold, {} warm",
            cold.iterations, warm.iterations
        );
        for (r, w) in want.iter().enumerate() {
            for (what, roots) in [("cold", cold), ("warm", warm)] {
                let error = (roots.energies[r] - w).abs();
                assert!(
                    error < 1e-10,
                    "{name}, {what} root {r}: {} against {w}, off {error:e}",
                    roots.energies[r]
                );
                let off = (roots.spin_squares[r] - s2).abs();
                assert!(off < 1e-8, "{name}, {what} root {r}: <S^2> off by {off:e}");
            }
        }
        assert_eq!(
            warm.iterations, 1,
            "{name}: a start from converged roots iterated"
        );
    }
}

/// [`restricted_roots`] over each space of `ras_direct_spin1.json` (three
/// singlets, among them one over an empty RAS1 and one over an empty RAS3,
/// the triplet in M_s = 1 and the doublet, N_α ≠ N_β), against the masked
/// `fci.direct_spin1`'s.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_restricted_roots_match_the_masked_fci() {
    restricted_roots(ras_jobs(false), 5);
}

/// [`restricted_roots`] at one hole at least, over the four of
/// `ras_direct_spin1.json`'s cases with a RAS1, against the dense
/// diagonalization of P H P, H built element by element.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn under_a_lower_limit_the_roots_are_the_dense_ones() {
    restricted_roots(ras_jobs(true), 4);
}

/// S² of a random block of two vectors of a space within 1e-12 of the
/// largest element of the oracle's over the space, on the five spaces of
/// `ras_direct_spin1.json` and on larger ones: (4, 4) in 8 orbitals at one
/// hole and one electron, (5, 3) in 9 at two of each, (5, 5) in 10 at two
/// of each, and (6, 2) in 8 with an empty RAS3 at two holes.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn s2_over_a_space_matches_the_host_oracle() {
    let k = 2;
    let mut jobs: Vec<Job> = ras_jobs(false).into_iter().map(|(job, _, _)| job).collect();
    for (n, sector, subspaces, limits) in [
        (8, (4, 4), (2, 2), (0, 1, 1)),
        (9, (5, 3), (3, 3), (0, 2, 2)),
        (10, (5, 5), (3, 3), (0, 2, 2)),
        (8, (6, 2), (3, 0), (0, 2, 0)),
    ] {
        let (alpha, beta, spaces) = restricted(n, sector, subspaces, limits);
        jobs.push(Job {
            name: format!("n {n}, {sector:?}, RAS1 and RAS3 {subspaces:?} at {limits:?}"),
            alpha,
            beta,
            integrals: (0.0, Vec::new(), Vec::new()),
            roots: 1,
            x: None,
            start: None,
            spaces: Some(spaces),
            limits: LIMITS,
        });
    }
    for job in &mut jobs {
        let dim = job.spaces.as_ref().unwrap().0.dimension();
        assert!(
            job.spaces.as_ref().unwrap().0.blocks().len() > 1,
            "{}: a space of one block",
            job.name
        );
        let mut rng = Seeded::splitmix64(4471 + dim as u64);
        job.x = Some(rng.uniform(dim * k));
        job.roots = 1;
    }
    let inputs: Vec<(String, StringSet, StringSet, Space, Vec<f64>)> = jobs
        .iter()
        .map(|j| {
            (
                j.name.clone(),
                j.alpha.clone(),
                j.beta.clone(),
                j.spaces.as_ref().unwrap().0.clone(),
                j.x.clone().unwrap(),
            )
        })
        .collect();
    let results = run(jobs);
    for ((name, alpha, beta, space, x), result) in inputs.iter().zip(&results) {
        let want: Vec<f64> = x
            .chunks(space.dimension())
            .flat_map(|c| host_spin_square_space((alpha, beta, space), c))
            .collect();
        let top = max_abs(&want);
        let off = max_abs_diff(&result.spin, &want);
        assert!(off <= 1e-12 * top, "{name}: S^2 off by {off:e} of {top:e}");
    }
}

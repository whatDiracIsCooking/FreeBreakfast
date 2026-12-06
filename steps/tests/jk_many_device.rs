//! `EriManager::build_jk` over as many densities as its ERI buffer holds
//! (tier 4), on a skew water (no symmetry to hide a sign) in cc-pVDZ /
//! cc-pVDZ-JKFIT, unscreened, at six fixed symmetric indefinite densities
//! `D_i = L_i Rᵀ + R L_iᵀ`, each L_i and R `n_ao × 5` (water's occupied
//! count) of fixed pseudo-random entries of mixed sign, R standing for
//! C_o: the pass's arithmetic does not ask R to be orthonormal. Each run
//! is a plan of two steps, as the steps run them: one that builds the
//! manager's B from the host's metric, for a pass of one density as a
//! closed shell's SCF makes it, and a probe that reads the manager and
//! makes the passes.
//!
//! - **One pass of six against six passes of one.** Every density's J and
//!   K from one pass over all six against the pass of that density alone,
//!   within 1e-11 of the largest element: the same rows of B contracted
//!   with the same density, but the six-density pass runs at the
//!   narrower aux batch that fits beside them, so its aux sum is cut and
//!   reassociated in another order, `√N ε` of it.
//! - **At the least `[eri] mem_per_gpu` that holds the pass** (forced
//!   narrow aux batches), by bisection over
//!   [`EriManager::jk_densities`]: the six-density pass there against the
//!   six single passes at the default limit, within 1e-11; and a pass of
//!   one density more than the plan's question allows is refused
//!   `Unsupported`, naming the key, before anything is enqueued.
//! - **On two logical GPUs of one card**: the six-density pass at the
//!   default limit against the same on one GPU, within 1e-11: each GPU's
//!   share of the rows, the fragments summed on the host.
//! - **A left factor against a shared right factor**
//!   ([`Density::Shared`]): the six as `(L_i, R)` in one pass against the
//!   same densities formed on the host and passed [`Density::Dense`],
//!   within 1e-11 of the largest element: the same sums over the same
//!   rows, from `B_Q R` and `B_Q L_i` rather than `B_Q D_i`, `√N ε` of
//!   them. Then at the least `[eri] mem_per_gpu` that holds six such
//!   densities (forced narrow aux batches), and over two logical GPUs,
//!   each against the plain run at the default limit, within 1e-11; and at
//!   that least limit a pass of one factor more than the plan's question
//!   allows is refused.
//! - **The same left factors by the fp32 pass** (`build_jk` given
//!   `fp32`, B's fp32 copy kept), the pass the CPHF's early sweeps make,
//!   against the fp64 pass of them, within `L ε_f32` of the largest
//!   element, `L = n_ao² + n_aux O` the longest of its fp32 sums: γ's
//!   over a density's `n_ao²` elements, K's over a batch's rows times the
//!   factors' columns, each a sum of `ε_f32`-rounded terms of B and the
//!   factors cast to `f32`, every batch's fp32 J and K then folded in
//!   fp64 (`EriManager`, "The fp32 pass"). Catches the fold of a shared
//!   pass's K (`Y Xᵀ` then its transpose) wrong in the fp32 pass alone.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::error_handling::{Error, ErrorKind, Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{GpuResources, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, FlowBuilder, Held, Locks, Placement, Slot, Step, StepStreams, Subflow,
    Taskflow, View,
};
use fb_integrals::df_eri::{Density, EriDims, EriManager, JkCaller, JkSum};

/// The densities of the many-density pass.
const K: usize = 6;
/// The columns of each factor.
const O: usize = 5;
/// The bar of every comparison, relative to the largest element.
const BAR: f64 = 1e-11;

/// What a plan's probe makes.
#[derive(Clone, Copy, PartialEq)]
enum Job {
    /// One pass over all `K` densities.
    Many,
    /// One pass of each density alone.
    Singles,
    /// One pass over all `K` densities as left factors against the shared
    /// right one.
    Shared,
    /// [`Job::Shared`] by the fp32 pass, B's fp32 copy kept.
    Shared32,
    /// SPIKE (shape B1): [`Job::Many`]'s pass as the manager's J/K tasks
    /// emplaced into a subflow of the probe's graph (`EriManager::jk_into`),
    /// the pass lent around its run (`EriManager::jk_lend`).
    Into,
}

/// What every step of a plan reads.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    /// The metric (P|Q), square, column-major.
    metric: Vec<f64>,
    /// `[eri] mem_per_gpu`, unset the default.
    mem_per_gpu: Option<u64>,
    job: Job,
    /// SPIKE: the plan's executor, the manager's J/K graph's.
    executor: Arc<Executor>,
    /// Whether the probe also makes a pass of one density more than the
    /// plan's question allows, which is refused.
    refuse: bool,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    probe: Slot<ProbeOutput>,
}

impl Bus for Run {
    type Shared = Shared;
    fn shared(&self) -> &Shared {
        &self.shared
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

/// The manager and the metric it is built from, on every GPU.
struct Eri {
    manager: Arc<EriManager>,
    metric: Vec<DeviceBuf<f64>>,
    staging: Option<PinnedBuf<f64>>,
}

/// The manager's lock and every GPU's, which a builder and a reader of it
/// declare.
fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
}

#[derive(Clone, Copy)]
struct EriS;

impl Step<Run> for EriS {
    const NAME: &'static str = "eri";
    const STREAMS: usize = 2;
    type Output = Eri;
    type Reads = ();

    fn slot(bus: &Run) -> &Slot<Eri> {
        &bus.eri
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Eri> {
        let q = s.dims.n_aux;
        let manager = EriManager::new(
            &s.dims,
            1,
            2,
            s.mem_per_gpu,
            (0.0, s.job == Job::Shared32, false),
            (0, 0),
            budget,
        )
        .with_executor(Some(Arc::clone(&s.executor)));
        lock_eri_and_every_gpu(budget);
        Ok(Eri {
            manager: Arc::new(manager),
            metric: (0..budget.gpus())
                .map(|g| budget.device(g, q * q))
                .collect(),
            staging: Some(budget.pinned(0, q * q)),
        })
    }

    fn run(
        out: &mut Eri,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let mut staging = out.staging.take().expect("the staging is home");
        staging.copy_from_slice(&s.metric);
        for (g, metric) in out.metric.iter_mut().enumerate() {
            staging = held.gpu(g).stream().upload(metric, staging)?.sync()?;
        }
        out.staging = Some(staging);
        Arc::get_mut(&mut out.manager)
            .expect("the manager is unshared while built")
            .build(
                &s.dims,
                (&s.basis, &s.aux),
                &out.metric,
                held,
                streams,
                scratch,
            )
    }
}

/// The probe's buffers on gpu0 and what it leaves on the host.
struct ProbeOutput {
    /// The densities: `K`, or one more than the plan's question allows
    /// when the probe makes the refused pass.
    d: Vec<DeviceBuf<f64>>,
    /// Each density's left factor, as many, and the shared right factor.
    l: Vec<DeviceBuf<f64>>,
    r: DeviceBuf<f64>,
    /// Each density's J and K, in turn: `2 K`, or those of the refused
    /// pass.
    jk: Vec<DeviceBuf<f64>>,
    h_n2: Option<PinnedBuf<f64>>,
    /// Each density's J and K on the host.
    found: Vec<Vec<f64>>,
    /// The manager's J/K width, and the aux width of a pass of `K`.
    jk_width: usize,
    pass_width: Option<usize>,
    /// The refused pass's error.
    refused: Option<Error>,
}

/// Factor `i`, `n × O` column-major, of mixed sign: `L_i`, and `R` at
/// `i = R`.
fn factor(n: usize, i: usize) -> Vec<f64> {
    (0..n * O)
        .map(|at| {
            let h = (i * 104_729 + at * 7919) % 1013;
            h as f64 / 1013.0 - 0.5
        })
        .collect()
}

/// The shared right factor's index, past every left factor's.
const R: usize = 1000;

/// Density `i`, `D_i = L_i Rᵀ + R L_iᵀ`, `n × n`, formed on the host.
fn density(n: usize, i: usize) -> Vec<f64> {
    let (l, r) = (factor(n, i), factor(n, R));
    (0..n * n)
        .map(|at| {
            let (m, nn) = (at % n, at / n);
            (0..O)
                .map(|c| l[m + n * c] * r[nn + n * c] + r[m + n * c] * l[nn + n * c])
                .sum()
        })
        .collect()
}

/// The plan's question for `job`'s densities, each with its J and K.
fn question(job: Job) -> (Option<usize>, usize) {
    match job {
        Job::Shared | Job::Shared32 => (Some(O), 2),
        _ => (None, 2),
    }
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);

    fn slot(bus: &Run) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let n2 = s.dims.n_ao * s.dims.n_ao;
        let n = s.dims.n_ao;
        let count = if s.refuse {
            let plan = (1, 2);
            1 + EriManager::jk_densities(
                &s.dims,
                question(s.job),
                plan,
                s.mem_per_gpu,
                (0, 0),
                budget.gpus(),
            )
        } else {
            K
        };
        lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            d: (0..count.max(K)).map(|_| budget.device(0, n2)).collect(),
            l: (0..count.max(K)).map(|_| budget.device(0, n * O)).collect(),
            r: budget.device(0, n * O),
            jk: (0..2 * count.max(K))
                .map(|_| budget.device(0, n2))
                .collect(),
            h_n2: Some(budget.pinned(0, n2)),
            found: Vec::new(),
            jk_width: 0,
            pass_width: None,
            refused: None,
        })
    }

    fn run(
        out: &mut ProbeOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let n = s.dims.n_ao;
        let n2 = n * n;
        let mut up = |dst: &mut DeviceBuf<f64>, v: &[f64]| -> Status {
            let mut h = out.h_n2.take().expect("the staging is home");
            h[..v.len()].copy_from_slice(v);
            out.h_n2 = Some(held.gpu(0).stream().upload(dst, h)?.sync()?);
            Ok(())
        };
        for (i, d) in out.d.iter_mut().enumerate() {
            up(d, &density(n, i))?;
        }
        for (i, l) in out.l.iter_mut().enumerate() {
            up(l, &factor(n, i))?;
        }
        up(&mut out.r, &factor(n, R))?;
        let eri = &view.read(EriS).manager;
        let (d_of, r) = (&out.d, &out.r);
        let all: Vec<_> = (out.l.iter().enumerate())
            .map(|(i, l)| match s.job {
                Job::Shared | Job::Shared32 => {
                    Density::Shared(part(l, 0, n * O), part(r, 0, n * O), O)
                }
                _ => Density::Dense(part(&d_of[i], 0, n2)),
            })
            .collect();
        out.jk_width = eri.jk_width();
        out.pass_width = eri.pass_width(&s.dims, &all[..K], 2 * K, false);
        if s.refuse {
            // Every density's J and K, as the plan's question counts them.
            let weights: Vec<(Vec<f64>, Vec<f64>)> = (0..all.len())
                .flat_map(|i| {
                    let mut one = vec![0.0; all.len()];
                    one[i] = 1.0;
                    let zero = vec![0.0; all.len()];
                    [(one.clone(), zero.clone()), (zero, one)]
                })
                .collect();
            let mut sums: Vec<_> = (out.jk.iter_mut().zip(&weights))
                .map(|(b, (j, k))| JkSum {
                    j,
                    k,
                    into: part_mut(b, 0, n2),
                })
                .collect();
            let refused = eri.build_jk(&s.dims, &s.basis, held, (&all, false), &mut sums);
            out.refused = refused.err();
        }
        // Each sum one density's J or K alone, weights of the whole pass.
        let ones = |of: &[usize], at: usize| -> Vec<f64> {
            of.iter()
                .map(|&i| if i == at { 1.0 } else { 0.0 })
                .collect()
        };
        let passes: Vec<Vec<usize>> = match s.job {
            Job::Many | Job::Shared | Job::Shared32 | Job::Into => vec![(0..K).collect()],
            Job::Singles => (0..K).map(|i| vec![i]).collect(),
        };
        for of in &passes {
            let d: Vec<_> = of.iter().map(|&i| all[i]).collect();
            let weights: Vec<(Vec<f64>, Vec<f64>)> = of
                .iter()
                .flat_map(|&i| {
                    let (one, zero) = (ones(of, i), vec![0.0; of.len()]);
                    [(one.clone(), zero.clone()), (zero, one)]
                })
                .collect();
            let mut targets: Vec<_> = out
                .jk
                .iter_mut()
                .enumerate()
                .filter(|(t, _)| of.contains(&(t / 2)))
                .map(|(_, b)| b)
                .collect();
            let mut sums: Vec<_> = (targets.iter_mut())
                .zip(&weights)
                .map(|(b, (j, k))| JkSum {
                    j,
                    k,
                    into: part_mut(&mut **b, 0, n2),
                })
                .collect();
            let fp32 = s.job == Job::Shared32;
            if s.job == Job::Into {
                into_subflow(eri, s, held, &d, &mut sums)?;
            } else {
                eri.build_jk(&s.dims, &s.basis, held, (&d, fp32), &mut sums)?;
            }
        }
        drop(all);
        for b in &out.jk[..2 * K] {
            let h = out.h_n2.take().expect("the staging is home");
            let h = held.gpu(0).stream().download(h, b)?.sync()?;
            out.found.push(h.to_vec());
            out.h_n2 = Some(h);
        }
        Ok(())
    }
}

/// SPIKE (shape B1): the pass of `d` into `sums` as the manager's J/K
/// tasks emplaced into a subflow, `[probe.subflow: jk.broadcast →
/// jk.gpu0..N → jk.reduce] → [probe.after]`, the probe's graph corun on its
/// worker inside the manager's lend of the pass.
fn into_subflow(
    eri: &Arc<EriManager>,
    s: &Shared,
    held: &mut Held<'_>,
    d: &[Density<'_>],
    sums: &mut [JkSum<'_, '_>],
) -> Status {
    let weights: Vec<(&[f64], &[f64])> = sums.iter().map(|s| (s.j, s.k)).collect();
    let caller = Caller {
        gpus: held.all_gpus().into_iter().map(Mutex::new).collect(),
        d,
        weights,
        sums: Mutex::new(sums),
    };
    let emplaced = Arc::new(AtomicBool::new(false));
    let mut flow = Taskflow::with_name("probe");
    let sub = {
        let (eri, emplaced) = (Arc::clone(eri), Arc::clone(&emplaced));
        flow.emplace_subflow(move |sf: &mut Subflow<'_>| {
            if let Some(tasks) = eri.jk_into(sf) {
                let after = sf.emplace(|| {});
                sf.task(after).name("probe.after");
                sf.task(tasks.last).precede([after]);
                emplaced.store(true, Ordering::Relaxed);
            }
        })
    };
    flow.task(sub).name("probe.subflow");
    let executor = eri
        .jk_executor()
        .expect("the probe runs on a worker of the manager's executor");
    let ran = eri.jk_lend(&caller, &s.dims, &s.basis, |passes| {
        passes.fill();
        executor.corun(&flow).expect("on a worker");
        passes.drain()
    });
    assert!(
        emplaced.load(Ordering::Relaxed),
        "the J/K tasks were emplaced"
    );
    ran.expect("two GPUs and an executor give a J/K graph")
}

/// SPIKE: the probe's pass as a [`JkCaller`].
struct Caller<'a, 'd, 's, 'w> {
    gpus: Vec<Mutex<&'a mut GpuResources>>,
    d: &'a [Density<'d>],
    weights: Vec<(&'w [f64], &'w [f64])>,
    sums: Mutex<&'a mut [JkSum<'s, 'w>]>,
}

impl JkCaller for Caller<'_, '_, '_, '_> {
    fn gpus(
        &self,
        gpu: Option<usize>,
        f: &mut dyn FnMut(&mut [&mut GpuResources]) -> Status,
    ) -> Status {
        let mut guards: Vec<_> = match gpu {
            Some(g) => vec![locked(&self.gpus[g])],
            None => self.gpus.iter().map(locked).collect(),
        };
        let mut refs: Vec<&mut GpuResources> = guards.iter_mut().map(|g| &mut ***g).collect();
        f(&mut refs)
    }

    fn inputs(
        &self,
        f: &mut dyn FnMut(&[Density<'_>], bool, &[(&[f64], &[f64])]) -> Status,
    ) -> Status {
        f(self.d, false, &self.weights)
    }

    fn sums(&self, f: &mut dyn FnMut(&mut [JkSum<'_, '_>]) -> Status) -> Status {
        f(&mut self.sums.lock().unwrap())
    }
}

/// A GPU's guard out of its cell.
fn locked<'m, 'g>(m: &'m Mutex<&'g mut GpuResources>) -> MutexGuard<'m, &'g mut GpuResources> {
    m.lock().unwrap()
}

/// A water with no symmetry, bohr: `fb-integrals-host`'s gradients' own.
fn water() -> Molecule {
    let at = |element, [x, y, z]: [f64; 3]| Atom {
        position: Double3 { x, y, z },
        element,
    };
    Molecule::new(
        Vec::from([
            at(Element::O, [0.0, 0.0, 0.0]),
            at(Element::H, [1.43, 0.21, -1.07]),
            at(Element::H, [-1.38, 0.35, -1.12]),
        ]),
        0,
        1,
    )
}

/// The orbital and fitting bases of the water.
fn bases() -> (BasisSet, BasisSet) {
    let m = water();
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(&m)
        .unwrap();
    let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
        .unwrap()
        .primitive_normalized()
        .place(&m)
        .unwrap();
    (basis, aux)
}

/// What a plan left.
struct Found {
    /// Each density's J and K, in turn.
    jk: Vec<Vec<f64>>,
    jk_width: usize,
    pass_width: Option<usize>,
    refused: Option<Error>,
}

/// The plan of `job` at `mem_per_gpu` on a GPU on each of `devices`.
fn run_on(devices: &[i32], mem_per_gpu: Option<u64>, job: Job, refuse: bool) -> Found {
    let (basis, aux) = bases();
    let dims = EriDims::count(&basis, Some(&aux));
    let q = dims.n_aux;
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            metric[p + q * r] = v;
            metric[r + q * p] = v;
        }
    }
    let caps = Caps::read(devices, &vec![None; devices.len()], None, Backing::Real).unwrap();
    // SPIKE: one worker more than the GPUs, as the binary's host_task_threads
    // + G: each GPU's task blocks its worker on a device sync.
    let executor = Arc::new(Executor::new(devices.len() + 1));
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(devices),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
            mem_per_gpu,
            job,
            executor: Arc::clone(&executor),
            refuse,
        },
        eri: Slot::new(),
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(Probe);
    let plan = dag.build(bus).unwrap();
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let probe = plan.output(Probe);
    Found {
        jk: probe.found.clone(),
        jk_width: probe.jk_width,
        pass_width: probe.pass_width,
        refused: probe.refused.clone(),
    }
}

/// Every density's J and K of `got` against `want`, each within `BAR` of
/// its largest element.
fn agree(what: &str, got: &Found, want: &Found) {
    agree_within(what, got, want, BAR);
}

/// [`agree`] within `bar` of the largest element.
fn agree_within(what: &str, got: &Found, want: &Found, bar: f64) {
    for (t, (g, w)) in got.jk.iter().zip(&want.jk).enumerate() {
        assert!(g.iter().all(|v| v.is_finite()), "{what}: not finite");
        let largest = w.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let off = g
            .iter()
            .zip(w)
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        let name = if t % 2 == 0 { "J" } else { "K" };
        println!(
            "{what}: density {}'s {name}: max |{name}| {largest:.3e}, off {:.2e} of it",
            t / 2,
            off / largest
        );
        assert!(largest > 1e-1, "{what}: {name} {} is not empty", t / 2);
        assert!(
            off <= bar * largest,
            "{what}: {name} {}: {off:e} of {largest:e}",
            t / 2
        );
    }
}

/// One pass over six densities against six passes of one, at the default
/// limit, within 1e-11 of each J's and K's largest element.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn one_pass_of_six_densities_matches_six_passes_of_one() {
    let singles = run_on(&[0], None, Job::Singles, false);
    let many = run_on(&[0], None, Job::Many, false);
    println!(
        "aux batches of {} rows for one density, {:?} for {K}",
        many.jk_width, many.pass_width
    );
    assert!(many.pass_width.is_some(), "the default limit holds {K}");
    agree("one pass of six", &many, &singles);
}

/// At the least `[eri] mem_per_gpu` whose buffer holds a pass of six
/// densities, that pass, at narrow aux batches, against six passes of one
/// at the default limit, within 1e-11; and a pass of one density more than
/// the plan's question allows there is refused `Unsupported`, naming the
/// key.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_least_mem_per_gpu_holding_six_densities_gives_their_j_and_k() {
    let singles = run_on(&[0], None, Job::Singles, false);
    at_the_least_mem_per_gpu(Job::Many, &singles);
}

/// The least `[eri] mem_per_gpu` whose buffer holds a pass of six of
/// `job`'s densities, by bisection over [`EriManager::jk_densities`]: that
/// pass there, at narrow aux batches, against `want`, within 1e-11; and a
/// pass of one density more than the plan's question allows refused
/// `Unsupported`, naming the key.
fn at_the_least_mem_per_gpu(job: Job, want: &Found) {
    let (basis, aux) = bases();
    let dims = EriDims::count(&basis, Some(&aux));
    let holds = |mem: u64| {
        EriManager::jk_densities(&dims, question(job), (1, 2), Some(mem), (0, 0), 1) >= K
    };
    // The least limit that holds the pass, by bisection: the buffer grows
    // with the limit, and never under the manager's own least, which may
    // already hold the six.
    let floor = EriManager::least_mem_per_gpu(&dims, 1, 2);
    let (mut lo, mut hi) = (floor, 1 << 30);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if holds(mid) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    assert!(
        holds(lo) && (lo == floor || !holds(lo - 1)),
        "{lo} is the least"
    );
    let least = run_on(&[0], Some(lo), job, true);
    println!(
        "mem_per_gpu {lo}: aux batches of {} rows for one density, {:?} for {K}, of {}",
        least.jk_width, least.pass_width, dims.n_aux
    );
    let width = least.pass_width.expect("the least limit holds the pass");
    assert!(
        width < least.jk_width || width == 1,
        "the pass of {K} is at narrow aux batches"
    );
    agree("at the least mem_per_gpu", &least, want);
    let refused = least.refused.expect("one density more is refused");
    println!("one density more: {}", refused.message);
    assert_eq!(refused.kind, ErrorKind::Unsupported, "{}", refused.message);
    assert!(
        refused.message.contains("[eri] mem_per_gpu"),
        "{}",
        refused.message
    );
}

/// The pass of six over two logical GPUs of one card against the same on
/// one GPU, within 1e-11: each GPU's share of the rows, the fragments
/// summed on the host.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_gpus_of_one_card_give_one_gpus_six_densities() {
    let one = run_on(&[0], None, Job::Many, false);
    let two = run_on(&[0, 0], None, Job::Many, false);
    agree("two logical GPUs", &two, &one);
}

/// SPIKE (shape B1): the pass of six as the manager's J/K tasks emplaced
/// into a subflow over two logical GPUs of one card, against `build_jk`'s
/// on one GPU, within 1e-11, as the plain two-GPU pass is.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_jk_tasks_in_a_callers_subflow_give_build_jks_six_densities() {
    let one = run_on(&[0], None, Job::Many, false);
    let into = run_on(&[0, 0], None, Job::Into, false);
    agree("shape B1 on two logical GPUs", &into, &one);
}

/// Six left factors against a shared right one in one pass against the
/// same densities formed on the host and passed whole, within 1e-11; then
/// at the least `[eri] mem_per_gpu` that holds the six, and over two
/// logical GPUs of one card, each against the plain run, within 1e-11.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn six_left_factors_against_a_shared_one_give_their_densities_j_and_k() {
    let dense = run_on(&[0], None, Job::Many, false);
    let shared = run_on(&[0], None, Job::Shared, false);
    agree("left factors against the dense pass", &shared, &dense);
    at_the_least_mem_per_gpu(Job::Shared, &shared);
    let two = run_on(&[0, 0], None, Job::Shared, false);
    agree("left factors on two logical GPUs", &two, &shared);
}

/// The six left factors against the shared one by the fp32 pass against
/// the fp64 pass of them, within `(n_ao² + n_aux O) ε_f32` of each J's
/// and K's largest element (the module's bar).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn six_left_factors_by_the_fp32_pass_give_the_fp64_passs_j_and_k() {
    let (basis, aux) = bases();
    let dims = EriDims::count(&basis, Some(&aux));
    let bar = (dims.n_ao * dims.n_ao + dims.n_aux * O) as f64 * f64::from(f32::EPSILON) / 2.0;
    let fp64 = run_on(&[0], None, Job::Shared, false);
    let fp32 = run_on(&[0], None, Job::Shared32, false);
    println!("the fp32 pass's bar {bar:.2e} of the largest element");
    agree_within("left factors by the fp32 pass", &fp32, &fp64, bar);
}

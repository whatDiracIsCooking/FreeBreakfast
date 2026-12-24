//! `EriManager::gradient`, the gradient pass (tier 4, and tier 5 on two
//! devices), on a skew water (no symmetry to hide a sign) in cc-pVDZ /
//! cc-pVDZ-JKFIT, unscreened (`schwarz_threshold = 0`), at a fixed
//! `D = 2 C Cᵀ`, `C` a fixed `n_ao × 5` of mixed sign. Each run is a plan
//! of two steps on one GPU, or on every GPU of a list, as the steps run
//! them: one that builds the
//! manager's B from the host's metric, and a probe that reads the manager
//! and calls the pass, or a J/K call, as a reader does.
//!
//! Each case's doc comment holds its bar and the bar's derivation.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

// The references alone, not `common`: its allocation record would watch
// the probes' bodies, which stage on the heap as a test's may.
use crate::common::fd;

use std::collections::BTreeMap;
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::fast_tests;
use fb_core_gpu::device::{part, part_mut, wwr_blas_operation};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{
    Density, EriDims, EriManager, GradientInto, JkSum, ResidentScratch, Store,
};
use fb_integrals_host::df_metric_gradient::metric_gradient;

/// The step of the central difference, bohr.
const H: f64 = 1e-4;
/// The seeds of the two directions the difference is taken along.
const DIRECTIONS: [u64; 2] = [0x2506_0001, 0x2506_0002];
/// This file's reference, `tests/data/df_gradient_device_fd.json`.
const TEST: &str = "df_gradient_device";
/// What the reference was taken at: no random Γ, the C is [`c_of`]'s.
const TAKEN: fd::Taken = fd::Taken {
    h: H,
    seed: 0,
    directions: DIRECTIONS,
};
/// The reference's one case.
const KEY: &str = "h2o/cc-pvdz/cc-pvdz-jkfit";
/// The bar against the difference, hartree/bohr.
const BAR: f64 = 1e-7;
/// The bar of the narrowest, split and resident passes against the
/// widest fused or streamed one.
const SAME_BAR: f64 = 1e-11;
/// The occupied columns of C.
const N_OCC: usize = 5;

/// Pass two's least batch over the probes' stores, `N_OCC` by at most
/// `n_ao` columns, at two Coulomb pairs: what each probe demands of the
/// manager.
fn pass_two_least(s: &Shared) -> (usize, usize) {
    EriManager::three_center_least(&s.dims, &s.aux, (N_OCC, s.dims.n_ao), 2, 1)
}

/// What a plan computes at its geometry.
#[derive(Clone, Copy, PartialEq)]
enum Job {
    /// `½ tr(D J) − ¼ tr(D K)` from one J/K call.
    Energy,
    /// The gradient pass, fused or split.
    Gradient { split: bool },
    /// A J/K call, which fills the resident rows, then the fused pass
    /// over them.
    Resident,
    /// The split pass with every `f64` syrk emulated at fp64's 53 bits
    /// (`[resources] fp64_emulation_bits`), the fit's product among them.
    Emulated,
    /// The MO store over a C of every orbital whose first columns are the
    /// probe's C, then the pass, fused or split, with A and u from its
    /// occupied block and no pass one.
    Store { split: bool },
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
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    probe: Slot<ProbeOutput>,
    fit: [Slot<FitOutput>; 2],
    fit_parts: Slot<FitPartsOutput>,
    store: [Slot<StoreOutput>; 5],
    dens: Slot<DensOutput>,
    no_pair: Slot<NoPairOutput>,
    stores: [Slot<StoresOutput>; 4],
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
    manager: EriManager,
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
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Eri> {
        &bus.eri
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Eri> {
        let q = s.dims.n_aux;
        // The MO store's least where the probe builds the store, the
        // demand of its call; none for the passes alone.
        let least = match s.job {
            Job::Store { .. } => EriManager::mo_store_least(&s.dims, (N_OCC, s.dims.n_ao - N_OCC)),
            _ => (0, 0),
        };
        // And the probes' declared demands: pass two's.
        let demand = budget.demand();
        let least = (least.0.max(demand.device), least.1.max(demand.pinned));
        let manager = EriManager::new(
            &s.dims,
            1,
            2,
            s.mem_per_gpu,
            (0.0, false, false),
            least,
            budget,
        );
        lock_eri_and_every_gpu(budget);
        Ok(Eri {
            manager,
            metric: (0..budget.gpus())
                .map(|g| budget.device(g, q * q))
                .collect(),
            staging: Some(budget.pinned(0, q * q)),
        })
    }

    fn compute(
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
        out.manager.build(
            &s.dims,
            (&s.basis, &s.aux),
            &out.metric,
            held,
            streams,
            scratch,
        )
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
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The probe's buffers and what it leaves on the host.
struct ProbeOutput {
    c: DeviceBuf<f64>,
    d: DeviceBuf<f64>,
    g: DeviceBuf<f64>,
    /// C of every orbital, `n × n`, its first `N_OCC` columns C's, for
    /// `Job::Store`; and the MO store's blocks and chunk on the host.
    c_all: DeviceBuf<f64>,
    store: [Vec<f64>; 4],
    h_c: Option<PinnedBuf<f64>>,
    h_n2: Option<PinnedBuf<f64>>,
    pairs: Vec<f64>,
    /// `½ tr(D J) − ¼ tr(D K)`, for `Job::Energy`.
    energy: f64,
    /// The three-center terms and the Ws: fused, the first of each; split,
    /// Coulomb's then exchange's.
    three_center: [Vec<f64>; 2],
    w: [Vec<f64>; 2],
    jk_width: usize,
    gradient_width: usize,
    /// Every GPU's resident rows, summed, and whether B's host copy was
    /// given back before the gradient pass.
    resident: usize,
    given_back: bool,
    /// Each GPU's fill bytes and own columns after the gradient pass
    /// (`EriManager::filled`).
    filled: Vec<(usize, std::ops::Range<usize>)>,
}

#[derive(Clone, Copy)]
struct Probe;

/// C, a fixed `n × n_occ` of mixed sign.
fn c_of(n: usize, n_occ: usize) -> Vec<f64> {
    (0..n * n_occ)
        .map(|i| ((i * 7919 % 1013) as f64 / 1013.0 - 0.5) * 0.4)
        .collect()
}

impl Step<Run> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (n, q, n_atom) = (s.dims.n_ao, s.dims.n_aux, s.basis.natoms() as usize);
        let (device, pinned) = EriManager::gradient_scratch(&s.dims, n_atom);
        for gpu in 0..budget.gpus() {
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            c: budget.device(0, n * N_OCC),
            d: budget.device(0, n * n),
            g: budget.device(0, n * n),
            c_all: budget.device(0, n * n),
            store: EriManager::mo_store_lens(q, (N_OCC, n - N_OCC))
                .expect("water's store has a length")
                .map(|len| vec![0.0; len]),
            h_c: Some(budget.pinned(0, n * N_OCC)),
            h_n2: Some(budget.pinned(0, n * n)),
            pairs: vec![0.0; q * N_OCC * N_OCC],
            energy: 0.0,
            three_center: [vec![0.0; 3 * n_atom], vec![0.0; 3 * n_atom]],
            w: [vec![0.0; q * q], vec![0.0; q * q]],
            jk_width: 0,
            gradient_width: 0,
            resident: 0,
            given_back: false,
            filled: Vec::new(),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let n = s.dims.n_ao;
        let ni = n as i32;
        let mut h_c = out.h_c.take().expect("C's staging is home");
        h_c.copy_from_slice(&c_of(n, N_OCC));
        let gpu = held.gpu(0);
        let up = gpu.stream().upload(&mut out.c, h_c)?;
        out.h_c = Some(up.sync()?);
        let op_n = wwr_blas_operation::WWR_BLAS_OP_N;
        let op_t = wwr_blas_operation::WWR_BLAS_OP_T;
        gpu.gemm(
            op_n,
            op_t,
            ni,
            ni,
            N_OCC as i32,
            2.0,
            &out.c,
            ni,
            &out.c,
            ni,
            0.0,
            &mut out.d,
            ni,
        )?;
        let eri = view.read(EriS);
        out.jk_width = eri.manager.jk_width();
        if !matches!(
            s.job,
            Job::Gradient { .. } | Job::Emulated | Job::Store { .. }
        ) {
            eri.manager.build_jk(
                &s.dims,
                &s.basis,
                held,
                (&[Density::Dense(part(&out.d, 0, n * n))], false),
                &mut [JkSum {
                    j: &[1.0],
                    k: &[-0.5],
                    into: part_mut(&mut out.g, 0, n * n),
                }],
            )?;
            let h = out.h_n2.take().expect("the staging is home");
            let g = held.gpu(0).stream().download(h, &out.g)?.sync()?;
            let c = c_of(n, N_OCC);
            let mut energy = 0.0;
            for (i, gi) in g.iter().enumerate() {
                let (row, col) = (i % n, i / n);
                let d: f64 = (0..N_OCC)
                    .map(|o| 2.0 * c[row + n * o] * c[col + n * o])
                    .sum();
                energy += 0.5 * gi * d;
            }
            out.energy = energy;
            out.h_n2 = Some(g);
        }
        match s.job {
            Job::Energy => {}
            Job::Gradient { split } => {
                fused_or_split(&eri.manager, s, held, scratch, out, (split, None))?;
            }
            Job::Resident => fused_or_split(&eri.manager, s, held, scratch, out, (false, None))?,
            Job::Emulated => fused_or_split(&eri.manager, s, held, scratch, out, (true, None))?,
            Job::Store { split } => {
                let mut h = out.h_n2.take().expect("the staging is home");
                h.copy_from_slice(&c_of(n, n));
                out.h_n2 = Some(held.gpu(0).stream().upload(&mut out.c_all, h)?.sync()?);
                let [oo, vo, vv, chunk] = &mut out.store;
                eri.manager.mo_store(
                    (&s.dims, &s.basis),
                    held,
                    (part(&out.c_all, 0, n * n), N_OCC, n - N_OCC),
                    chunk,
                    (oo, vo, vv),
                )?;
                let oo = std::mem::take(&mut out.store[0]);
                fused_or_split(&eri.manager, s, held, scratch, out, (split, Some(&oo)))?;
                out.store[0] = oo;
            }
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
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The gradient pass at the probe's D and C, fused into the first of each
/// term, or split into the first (Coulomb) and second (exchange), A and u
/// from the MO store's `occupied` block where given; and what it found of
/// the manager before it.
fn fused_or_split(
    manager: &EriManager,
    s: &Shared,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
    out: &mut ProbeOutput,
    (split, occupied): (bool, Option<&[f64]>),
) -> Status {
    let n = s.dims.n_ao;
    out.given_back = manager.b().is_none();
    out.resident = manager.resident_rows().iter().sum();
    let [three_center, g_k] = &mut out.three_center;
    let [w, w_k] = &mut out.w;
    let exchange = split.then_some((g_k.as_mut_slice(), w_k.as_mut_slice()));
    manager.gradient(
        &s.dims,
        (&s.basis, &s.aux),
        held,
        scratch,
        part(&out.d, 0, n * n),
        &[(part(&out.c, 0, n * N_OCC), N_OCC, -1.0)],
        occupied,
        &mut out.pairs,
        GradientInto {
            three_center,
            w,
            exchange,
        },
    )?;
    out.gradient_width = manager.gradient_width();
    out.filled = manager.filled();
    Ok(())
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

/// `m` with its atoms at `at`, bohr.
fn moved(m: &Molecule, at: &[[f64; 3]]) -> Molecule {
    let atoms = m
        .atoms()
        .iter()
        .zip(at)
        .map(|(atom, p)| {
            let mut atom = *atom;
            atom.position = Double3 {
                x: p[0],
                y: p[1],
                z: p[2],
            };
            atom
        })
        .collect();
    Molecule::new(atoms, m.charge(), m.multiplicity())
}

/// The plan of `job` on `m` at `mem_per_gpu`, run on GPU 0: the probe's
/// output and the aux basis.
fn run(m: &Molecule, mem_per_gpu: Option<u64>, job: Job) -> Result<(Found, BasisSet)> {
    run_on(&[0], m, mem_per_gpu, job)
}

/// The same on a GPU on each device of `devices`.
fn run_on(
    devices: &[i32],
    m: &Molecule,
    mem_per_gpu: Option<u64>,
    job: Job,
) -> Result<(Found, BasisSet)> {
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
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
    let shared = Shared {
        basis,
        aux: aux.clone(),
        dims,
        metric,
        mem_per_gpu,
        job,
    };
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(devices),
        shared,
        eri: Slot::new(),
        probe: Slot::new(),
        fit: [Slot::new(), Slot::new()],
        fit_parts: Slot::new(),
        store: std::array::from_fn(|_| Slot::new()),
        dens: Slot::new(),
        no_pair: Slot::new(),
        stores: std::array::from_fn(|_| Slot::new()),
    });
    if job == Job::Emulated && !bus.locks.emulate_fp64(53)? {
        println!("this backend has no fp64 emulation: the fit's product is native");
    }
    let mut dag = Dag::new();
    dag.add(EriS).add(Probe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor)?;
    plan.execute(&executor)?;
    let probe = plan.output(Probe);
    let found = Found {
        energy: probe.energy,
        three_center: probe.three_center.clone(),
        w: probe.w.clone(),
        jk_width: probe.jk_width,
        gradient_width: probe.gradient_width,
        resident: probe.resident,
        given_back: probe.given_back,
        filled: probe.filled.clone(),
        pairs: probe.pairs.clone(),
    };
    Ok((found, aux))
}

/// What a plan left: the probe's results, outside the plan.
struct Found {
    energy: f64,
    three_center: [Vec<f64>; 2],
    w: [Vec<f64>; 2],
    jk_width: usize,
    gradient_width: usize,
    resident: usize,
    given_back: bool,
    filled: Vec<(usize, std::ops::Range<usize>)>,
    /// The fitted pairs the pass left, `n_aux × n_occ²`.
    pairs: Vec<f64>,
}

/// The two-electron gradient of a gradient run: each term's three-center
/// part plus the host's metric part, summed over the terms it holds.
fn gradient(out: &Found, aux: &BasisSet, split: bool) -> Vec<f64> {
    let terms = if split { 2 } else { 1 };
    let mut g = vec![0.0; out.three_center[0].len()];
    for t in 0..terms {
        let metric = metric_gradient(aux, &out.w[t]);
        for (i, v) in g.iter_mut().enumerate() {
            *v += out.three_center[t][i] + metric[i];
        }
    }
    g
}

/// The largest difference of `a` from `b`.
fn worst(a: &[f64], b: &[f64]) -> f64 {
    assert!(a.iter().all(|v| v.is_finite()), "not finite: {a:?}");
    a.iter().zip(b).fold(0.0, |m, (x, y)| m.max((x - y).abs()))
}

/// The atoms of `m` moved by `by` along `v`, `3 A + k`, bohr.
fn displaced(m: &Molecule, by: f64, v: &[f64]) -> Molecule {
    let at: Vec<[f64; 3]> = m
        .atoms()
        .iter()
        .enumerate()
        .map(|(a, atom)| {
            let p = [atom.position.x, atom.position.y, atom.position.z];
            std::array::from_fn(|k| p[k] + by * v[3 * a + k])
        })
        .collect();
    moved(m, &at)
}

/// The pass's gradient along each direction against the committed central
/// difference of the energy from `build_jk`, within 1e-7 hartree/bohr,
/// after the energy's guard.
///
/// The gradient is the pass's three-center term plus the host's
/// `Σ W d(P|Q)/dR` (`fb_integrals_host`'s `metric_gradient`), `g · v` along
/// two seeded random unit directions v of all the atoms at once; the
/// difference is of `E = ½ tr(D J) − ¼ tr(D K)` at the same D, h = 1e-4
/// bohr, the manager built again at each displaced geometry. The bar is the
/// difference's truncation error `h² E‴(v, v, v) / 6` at an O(10) third
/// derivative along a unit direction; its rounding, about `ε |E| / h`, and
/// the analytic side's are far below it. Measured per coordinate (RTX
/// A6000): 1.6e-9, and the fourth-order difference's 2.7e-11, so the bar
/// holds the second-order one with room: no truncation to remove. The
/// guard holds E to the committed copy within 1e-11 of |E|: the same
/// arithmetic but for the order of its sums, `√N ε`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_pass_matches_the_energys_difference_on_a_skew_water() {
    let reference = fd::read(TEST, &TAKEN, KEY);
    let m = water();
    let energy = run(&m, None, Job::Energy).unwrap().0.energy;
    let guard_bar = SAME_BAR * energy.abs();
    let moved_by = fd::guard(TEST, &reference, &[energy], guard_bar);
    let (out, aux) = run(&m, None, Job::Gradient { split: false }).unwrap();
    let got = gradient(&out, &aux, false);
    let mut off = 0.0_f64;
    for (&seed, want) in DIRECTIONS.iter().zip(&reference.difference) {
        let v = fd::direction(seed, got.len());
        let along: f64 = got.iter().zip(&v).map(|(g, x)| g * x).sum();
        off = off.max((along - want[0]).abs());
    }
    let largest = got.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    println!(
        "directions {DIRECTIONS:#x?}: guard moved {moved_by:.2e} of {guard_bar:.2e}; max |g| = \
         {largest:.3e}; max |g · v - difference| = {off:.2e}"
    );
    assert!(largest > 1e-2, "the gradient is not empty: {got:?}");
    assert!(
        off <= BAR,
        "g · v misses the difference by {off:e}: {got:?}"
    );
}

/// The generator (`docs/testing.md`, "Finite-difference references are
/// generated, not recomputed"): E at the skew water, the guard's value,
/// and its central difference along each direction,
/// `(E(+h v) - E(-h v)) / 2h`, written to
/// `tests/data/df_gradient_device_fd.json`. It runs only under
/// `FB_WRITE_FD_REFERENCES=1` (`fd::command`); otherwise it returns at
/// once, so no gate takes a difference.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let m = water();
    let energy = |by: f64, v: &[f64]| {
        run(&displaced(&m, by, v), None, Job::Energy)
            .unwrap()
            .0
            .energy
    };
    let difference = DIRECTIONS
        .iter()
        .map(|&seed| {
            let v = fd::direction(seed, 3 * m.atoms().len());
            Vec::from([(energy(H, &v) - energy(-H, &v)) / (2.0 * H)])
        })
        .collect();
    let cases = BTreeMap::from([(
        KEY.to_owned(),
        fd::Case {
            value: Vec::from([run(&m, None, Job::Energy).unwrap().0.energy]),
            difference,
        },
    )]);
    fd::write(TEST, &TAKEN, &cases);
}

/// The pass at the narrowest batches the ERI buffer admits, and split into
/// its two terms there and at the widest, against the widest fused pass,
/// within 1e-11.
///
/// The narrowest is the least `[eri] mem_per_gpu`, whose J/K width of
/// three rows caps the batches of pass one, which stream B, while pass
/// two's, which read none, take a width of their own past it
/// ([`EriManager::gradient_width`], ten rows): many batches of water's 116
/// rows in both passes. No limit gives one aux shell a batch: a J/K width
/// of one row leaves a buffer that holds no gradient batch of water's
/// widest aux shell. The split's terms are each three-center term and W
/// apart, summed on the host; the widest is the default limit, one batch.
/// The bar is about `√N ε` of the kernels' atomic adds into the
/// accumulator over N of them and the aux sum's reassociation across
/// batches.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn narrowest_and_split_passes_agree_with_the_widest_fused_one() {
    let m = water();
    let (wide, aux) = run(&m, None, Job::Gradient { split: false }).unwrap();
    let n_aux = aux.nao_sphe() as usize;
    assert_eq!(wide.gradient_width, n_aux, "the widest pass is one batch");
    let fused = gradient(&wide, &aux, false);
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(&m)
        .unwrap();
    // The least limit: a J/K width of a few rows, which caps pass one's
    // batches and not pass two's.
    let least = EriManager::least_mem_per_gpu(&EriDims::count(&basis, Some(&aux)), 1, 2);
    let widest_shell = aux
        .shells()
        .iter()
        .map(|s| 2 * s.angular_momentum() as usize + 1)
        .max()
        .unwrap();
    for (what, mem, split) in [
        ("narrowest", Some(least), false),
        ("split", None, true),
        ("narrowest split", Some(least), true),
    ] {
        let (out, _) = run(&m, mem, Job::Gradient { split }).unwrap();
        println!(
            "{what}: mem_per_gpu {mem:?}, pass two's aux batches of at most {} rows of {n_aux} \
             (J/K {}, widest aux shell {widest_shell})",
            out.gradient_width, out.jk_width
        );
        if mem.is_some() {
            assert!(
                out.jk_width <= 3 && out.jk_width < widest_shell,
                "{what}: pass one's batches are a few rows, under the widest aux shell"
            );
            assert!(
                out.jk_width < out.gradient_width && 8 * out.gradient_width < n_aux,
                "{what}: pass two's batches are past the J/K width, and many"
            );
        }
        let got = gradient(&out, &aux, split);
        let off = worst(&got, &fused);
        println!("{what}: max |against widest fused| = {off:.2e}");
        assert!(off <= SAME_BAR, "{what}: {got:?} against {fused:?}");
    }
}

/// A carbon monoxide off its axis, bohr: the store's second molecule.
fn co() -> Molecule {
    let at = |element, [x, y, z]: [f64; 3]| Atom {
        position: Double3 { x, y, z },
        element,
    };
    Molecule::new(
        Vec::from([
            at(Element::C, [0.0, 0.0, 0.0]),
            at(Element::O, [0.31, -0.17, 2.11]),
        ]),
        0,
        1,
    )
}

/// The pass with A and u from the MO store's occupied block against the
/// pass with pass one at the same D and C, fused on water and on carbon
/// monoxide and split on water, within 1e-11 hartree/bohr: the store's
/// `(ij|Q)` is pass one's A by the same two gemms a row, summed in another
/// order, and u its trace where pass one's is a gemv over D, so the terms
/// are the same arithmetic but for the order of those sums, `√N ε`, as
/// the batchings' bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_pass_from_the_mo_store_is_the_pass_from_pass_one() {
    for (what, m, split) in [
        ("water", water(), false),
        ("water split", water(), true),
        ("carbon monoxide", co(), false),
    ] {
        let (plain, aux) = run(&m, None, Job::Gradient { split }).unwrap();
        let (stored, _) = run(&m, None, Job::Store { split }).unwrap();
        let want = gradient(&plain, &aux, split);
        let got = gradient(&stored, &aux, split);
        let (off, pairs) = (worst(&got, &want), worst(&stored.pairs, &plain.pairs));
        let largest = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        println!(
            "{what}: max |g| = {largest:.3e}, max |from the store - from pass one| = {off:.2e}, \
             the fitted pairs' {pairs:.2e}"
        );
        assert!(largest > 1e-2, "{what}: the gradient is not empty");
        assert!(off <= SAME_BAR, "{what}: {got:?} against {want:?}");
    }
}

/// gpu0's resident rows the manager plans for `m` at `mem_per_gpu`: a dry
/// budget.
fn planned(m: &Molecule, mem_per_gpu: u64) -> usize {
    planned_on(m, mem_per_gpu, 1)[0]
}

/// Each GPU's resident rows the manager plans for `m` at `mem_per_gpu` on
/// `gpus` GPUs: a dry budget.
fn planned_on(m: &Molecule, mem_per_gpu: u64, gpus: usize) -> Vec<usize> {
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    let caps = Caps::read(&vec![0; gpus], &vec![None; gpus], None, Backing::Dry).unwrap();
    let ledger = Ledger::new(caps, Backing::Dry, vec![0; gpus], false);
    let dims = EriDims::count(&basis, Some(&aux));
    let eri = EriManager::new(
        &dims,
        1,
        2,
        Some(mem_per_gpu),
        (0.0, false, false),
        (0, 0),
        &ledger.budget("test"),
    );
    eri.resident_rows().to_vec()
}

/// The pass over resident rows, every row resident and B's host copy given
/// back, and some resident and the rest streamed, against the pass at the
/// least limit, which holds no row and streams every one from the host
/// copy, within 1e-11: on one GPU the build places the resident rows, so
/// no pass at a limit that holds one streams them. The batches are cut
/// at other widths, which the bar holds
/// (`narrowest_and_split_passes_agree_with_the_widest_fused_one`).
///
/// Every row resident is `b()` `None`, no row streamed and every batch
/// read where it lies; half is the least limit whose plan holds half the
/// rows, its one batch half resident and half streamed. The order of the
/// atomic adds differs, `√N ε` of them.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_pass_over_resident_rows_agrees_with_the_streamed_one() {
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
    let dims = EriDims::count(&basis, Some(&aux));
    let q = dims.n_aux;
    // The least limit that holds half the rows resident, by bisection
    // (the rows grow with the limit): past the widths' ceiling, so the
    // pass's one batch is half resident rows and half streamed.
    let (mut lo, mut hi) = (EriManager::least_mem_per_gpu(&dims, 1, 2), 1 << 30);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if planned(&m, mid) >= q / 2 {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let some = lo;
    let least = EriManager::least_mem_per_gpu(&dims, 1, 2);
    let (streamed, aux) = run(&m, Some(least), Job::Gradient { split: false }).unwrap();
    assert_eq!(streamed.resident, 0, "the least limit holds no row");
    assert!(
        !streamed.given_back,
        "the streamed pass reads the host copy"
    );
    for (what, mem) in [
        ("every row resident", None),
        ("half the rows resident", Some(some)),
    ] {
        let (out, _) = run(&m, mem, Job::Resident).unwrap();
        println!(
            "{what}: mem_per_gpu {mem:?}, {} of {q} rows resident, aux batches of at most {} \
             rows (streamed {})",
            out.resident, out.gradient_width, streamed.gradient_width
        );
        if mem.is_none() {
            assert_eq!(out.resident, q, "{what}");
        } else {
            assert!((1..q).contains(&out.resident), "{what}: {}", out.resident);
        }
        assert!(
            out.given_back,
            "{what}: b() is None before the resident pass"
        );
        let want = gradient(&streamed, &aux, false);
        let got = gradient(&out, &aux, false);
        let off = worst(&got, &want);
        println!("{what}: max |resident - streamed| = {off:.2e}");
        assert!(off <= SAME_BAR, "{what}: {got:?} against {want:?}");
    }
}

/// The pass on a GPU on each of `devices` against the same plan on one
/// GPU, within 1e-11: streamed, every row resident, and split at the
/// narrowest batches.
///
/// Two logical GPUs of one card are tier 4, two devices, the clique, tier
/// 5; resident is each GPU's share on it and B's host copy given back.
/// Each GPU's rows are its own, so it is the same arithmetic but for the
/// order of the atomic adds and of the host's sums over the GPUs, `√N ε`.
fn across_gpus_against_one(devices: &[i32]) {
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
    let dims = EriDims::count(&basis, Some(&aux));
    let q = dims.n_aux;
    let least = EriManager::least_mem_per_gpu(&dims, 1, 2);
    for (what, mem, job) in [
        ("streamed", None, Job::Gradient { split: false }),
        ("every row resident", None, Job::Resident),
        (
            "narrowest split",
            Some(least),
            Job::Gradient { split: true },
        ),
    ] {
        let split = job == (Job::Gradient { split: true });
        let (one, aux) = run(&m, mem, job).unwrap();
        let (many, _) = run_on(devices, &m, mem, job).unwrap();
        println!(
            "{what} on {devices:?}: mem_per_gpu {mem:?}, {} of {q} rows resident, aux batches \
             of at most {} rows (one GPU {})",
            many.resident, many.gradient_width, one.gradient_width
        );
        assert!(
            many.gradient_width <= q.div_ceil(devices.len()),
            "{what}: a batch is never past a GPU's share of the rows"
        );
        if job == Job::Resident {
            assert_eq!(many.resident, q, "{what}: every GPU's share is resident");
            assert!(many.given_back, "{what}: B's host copy is given back");
        }
        let want = gradient(&one, &aux, split);
        let got = gradient(&many, &aux, split);
        let off = worst(&got, &want);
        println!("{what} on {devices:?}: max |against one GPU| = {off:.2e}");
        assert!(off <= SAME_BAR, "{what}: {got:?} against {want:?}");
    }
}

/// On two logical GPUs a gradient pass straight after the build, before
/// any J/K call, fills each GPU's resident rows with the other GPU's
/// columns itself (each GPU's own columns the build placed): with some of
/// every GPU's share resident, by a limit, and with every row, by the
/// grant, each within 1e-11 of one GPU's pass at the least limit, which
/// holds no row and streams every one. Each GPU's fill is its rows times
/// the columns not its own, 8 bytes an element. The batches are cut at
/// other widths and the rows shared, which the bar holds
/// (`two_gpus_of_one_card_give_one_gpus_gradient`).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_gpus_of_one_card_fill_the_resident_rows_for_a_gradient_before_any_pass() {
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
    let dims = EriDims::count(&basis, Some(&aux));
    let (q, n_col) = (dims.n_aux, dims.n_col);
    let least = EriManager::least_mem_per_gpu(&dims, 1, 2);
    // The least limit that holds a quarter of the rows on each GPU, about
    // half its share, by bisection (the rows grow with the limit).
    let (mut lo, mut hi) = (least, 1 << 30);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if planned_on(&m, mid, 2).iter().all(|&rows| rows >= q / 4) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let some = lo;
    let (streamed, aux) = run(&m, Some(least), Job::Gradient { split: false }).unwrap();
    assert_eq!(streamed.resident, 0, "the least limit holds no row");
    let want = gradient(&streamed, &aux, false);
    for (what, mem) in [
        ("every row resident", None),
        ("some of every share resident", Some(some)),
    ] {
        let (out, _) = run_on(&[0, 0], &m, mem, Job::Gradient { split: false }).unwrap();
        let rows = if mem.is_none() {
            assert_eq!(out.resident, q, "{what}");
            vec![q.div_ceil(2), q / 2]
        } else {
            assert!((1..q).contains(&out.resident), "{what}: {}", out.resident);
            planned_on(&m, some, 2)
        };
        assert!(
            out.given_back,
            "{what}: b() is None after the build, the GPUs' own columns on the card"
        );
        assert_eq!(out.filled.len(), 2, "{what}: both GPUs filled");
        for ((bytes, own), &r) in out.filled.iter().zip(&rows) {
            println!("{what}: {r} rows, columns {own:?} of {n_col} its own, {bytes} bytes filled");
            assert!(r > 0 && !own.is_empty() && own.len() < n_col, "{what}");
            assert_eq!(*bytes, 8 * r * (n_col - own.len()), "{what}: {own:?}");
        }
        let got = gradient(&out, &aux, false);
        let off = worst(&got, &want);
        println!("{what} on [0, 0]: max |against one GPU streamed| = {off:.2e}");
        assert!(off <= SAME_BAR, "{what}: {got:?} against {want:?}");
    }
}

/// Two logical GPUs of one card against one GPU: each GPU's share of the
/// rows, of the fit's columns and of the batches, summed on the host.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_gpus_of_one_card_give_one_gpus_gradient() {
    across_gpus_against_one(&[0, 0]);
}

/// And two devices, a clique.
#[test]
#[ignore = "tier 5: needs two GPUs"]
fn tier5_two_devices_give_one_gpus_gradient() {
    across_gpus_against_one(&[0, 1]);
}

/// The fit over packed pairs: the split pass's `Wᴷ`, summed over
/// the pairs `i ≤ j` a syrk at a time, against the host's sum over every
/// one of the `n_occ²` columns of the fitted pairs the pass left,
/// `Σ c cᵀ`, within `n_aux n_occ² ε` times its largest element: the same
/// products in another order, and each pair `i < j` once at twice the
/// weight. The fitted pairs are mirrored, column ij bit for bit column
/// ji, and `Wᴷ` is symmetric exactly. At the default limit (one chunk),
/// at the least (many), on two logical GPUs of one card at the least
/// (the packed pairs shared out, each GPU writing its own pairs' columns
/// and their mirrors'), and with the product emulated at 53 bits
/// (`[resources] fp64_emulation_bits`; native on a backend without it),
/// which is fp64-accurate, `k ε` relative of a positive sum, within the
/// same bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_packed_fit_is_the_sum_over_every_column() {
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
    let least = EriManager::least_mem_per_gpu(&EriDims::count(&basis, Some(&aux)), 1, 2);
    let split = Job::Gradient { split: true };
    for (what, devices, mem, job) in [
        ("one chunk", &[0][..], None, split),
        ("the least limit", &[0], Some(least), split),
        (
            "two logical GPUs at the least limit",
            &[0, 0],
            Some(least),
            split,
        ),
        ("emulated at 53 bits", &[0], None, Job::Emulated),
    ] {
        let (out, _) = run_on(devices, &m, mem, job).unwrap();
        let (w_k, c) = (&out.w[1], &out.pairs);
        let q = w_k.len().isqrt();
        let mut w = vec![0.0; q * q];
        for col in c.chunks(q) {
            for b in 0..q {
                for a in 0..q {
                    w[a + q * b] += col[a] * col[b];
                }
            }
        }
        let bar = (q * N_OCC * N_OCC) as f64 * f64::EPSILON * largest(&w);
        let off = worst(w_k, &w);
        println!("{what}: max |Wᴷ - Σ c cᵀ| = {off:.3e}, bar {bar:.3e}");
        assert!(
            off <= bar,
            "{what}: Wᴷ is off the sum over every column by {off:e}"
        );
        assert!(
            (0..q * q).all(|i| w_k[i] == w_k[i / q + q * (i % q)]),
            "{what}: Wᴷ is symmetric"
        );
        let column = |i: usize, j: usize| &c[q * (i + N_OCC * j)..][..q];
        for j in 0..N_OCC {
            for i in 0..j {
                assert!(
                    column(i, j) == column(j, i),
                    "{what}: pair ({i}, {j}) is mirrored"
                );
            }
        }
    }
}

/// The columns of the fit's store: Γ_ia's, `n_occ n_vir`.
fn fit_columns(n: usize) -> usize {
    N_OCC * (n - N_OCC)
}

/// A seeded `q × m` store of mixed sign, column-major.
fn seeded(q: usize, m: usize, seed: usize) -> Vec<f64> {
    (0..q * m)
        .map(|i| (((i + seed) * 6007 % 1009) as f64 / 1009.0 - 0.5) * 0.6)
        .collect()
}

/// The fit's partner B, and its store `A = B + ½ R`, R seeded apart: a
/// store that is its partner plus a correction, as the MP2 gradient's
/// `S⁰ = T D̄ − 2 Γ` is T plus one. So `W[A, B]` is `B Bᵀ`'s positive sum
/// plus a part that cancels, and its largest element is of the order of
/// its largest sum of magnitudes over the columns, which is what a bar of
/// `m ε` times that element against a reordered sum rests on.
fn store_and_partner(q: usize, m: usize) -> (Vec<f64>, Vec<f64>) {
    let partner = seeded(q, m, 17);
    let store = (partner.iter().zip(seeded(q, m, 0)))
        .map(|(b, r)| b + 0.5 * r)
        .collect();
    (store, partner)
}

/// What a fit's probe leaves on the host: the fitted store and the weight.
struct FitOutput {
    store: Vec<f64>,
    w: Vec<f64>,
}

/// A reader of the manager that calls `EriManager::fit` on the seeded
/// store and partner: at the widest chunk, or with `ONE` at a chunk of one
/// column. A step each, since a call carves its scratch once a step.
#[derive(Clone, Copy)]
struct FitProbe<const ONE: bool>;

impl<const ONE: bool> Step<Run> for FitProbe<ONE> {
    const NAME: &'static str = if ONE { "fit_one" } else { "fit_plain" };
    type Output = FitOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<FitOutput> {
        &bus.fit[usize::from(ONE)]
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<FitOutput> {
        let (q, m) = (s.dims.n_aux, fit_columns(s.dims.n_ao));
        let (device, pinned) = EriManager::fit_scratch(&s.dims, (0, 0));
        for gpu in 0..budget.gpus() {
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        lock_eri_and_every_gpu(budget);
        Ok(FitOutput {
            store: store_and_partner(q, m).0,
            w: vec![0.0; q * q],
        })
    }

    fn compute(
        out: &mut FitOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let partner = store_and_partner(s.dims.n_aux, fit_columns(s.dims.n_ao)).1;
        view.read(EriS).manager.fit(
            &s.dims,
            held,
            &mut ResidentScratch::new(scratch, (0, 0)),
            if ONE { 1 } else { usize::MAX },
            (None, &mut out.store),
            (None, &partner),
            &mut out.w,
        )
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
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The device parts' rows of [`FitParts`], occupied orbitals of
/// `n_vir` columns each: none, a leading run, and every one.
const FIT_PARTS: [usize; 3] = [0, 2, N_OCC];

/// The two stores of [`FitParts`] against [`store_and_partner`]'s
/// partner: its store, and the partner plus another seeded correction,
/// one after the other.
fn two_stores(q: usize, m: usize) -> Vec<f64> {
    let (store, partner) = store_and_partner(q, m);
    let other = (partner.iter().zip(seeded(q, m, 29))).map(|(b, r)| b + 0.5 * r);
    store.into_iter().chain(other).collect()
}

/// What [`FitParts`] leaves: at each of [`FIT_PARTS`], the two fitted
/// stores whole and their two weights; the stores' and the partner's
/// device parts on gpu0, and their staging.
struct FitPartsOutput {
    stores: Vec<Vec<f64>>,
    w: Vec<Vec<f64>>,
    dev_stores: DeviceBuf<f64>,
    dev_partner: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
}

/// A reader of the manager that fits [`two_stores`] against one partner
/// at each of [`FIT_PARTS`]: the leading rows of both stores and of the
/// partner up to gpu0 as the call's device parts, the rest on the host.
#[derive(Clone, Copy)]
struct FitParts;

impl Step<Run> for FitParts {
    const NAME: &'static str = "fit_parts";
    type Output = FitPartsOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<FitPartsOutput> {
        &bus.fit_parts
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<FitPartsOutput> {
        let (q, m) = (s.dims.n_aux, fit_columns(s.dims.n_ao));
        let (device, pinned) = EriManager::fit_scratch(&s.dims, (0, 0));
        for gpu in 0..budget.gpus() {
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        lock_eri_and_every_gpu(budget);
        Ok(FitPartsOutput {
            stores: Vec::new(),
            w: Vec::new(),
            dev_stores: budget.device(0, 2 * q * m),
            dev_partner: budget.device(0, q * m),
            staging: Some(budget.pinned(0, 2 * q * m)),
        })
    }

    fn compute(
        out: &mut FitPartsOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (q, n) = (s.dims.n_aux, s.dims.n_ao);
        let m = fit_columns(n);
        let (stores, partner) = (two_stores(q, m), store_and_partner(q, m).1);
        let mut fit = ResidentScratch::new(scratch, (0, 0));
        for rows in FIT_PARTS {
            // The device parts: each store's leading columns, store after
            // store, and the partner's.
            let c = q * rows * (n - N_OCC);
            let mut h = out.staging.take().expect("the staging is home");
            for z in 0..2 {
                h[z * c..][..c].copy_from_slice(&stores[z * q * m..][..c]);
            }
            let stream = held.gpu(0).stream();
            let mut h = stream
                .upload(&mut part_mut(&mut out.dev_stores, 0, 2 * c), h)?
                .sync()?;
            h[..c].copy_from_slice(&partner[..c]);
            let h = stream
                .upload(&mut part_mut(&mut out.dev_partner, 0, c), h)?
                .sync()?;
            let mut host: Vec<f64> = (0..2)
                .flat_map(|z| stores[z * q * m + c..][..q * m - c].iter().copied())
                .collect();
            let mut w = vec![0.0; 2 * q * q];
            let (store_dev, partner_dev) = match rows {
                0 => (None, None),
                _ => (
                    Some(part_mut(&mut out.dev_stores, 0, 2 * c)),
                    Some(part(&out.dev_partner, 0, c)),
                ),
            };
            view.read(EriS).manager.fit(
                &s.dims,
                held,
                &mut fit,
                usize::MAX,
                (store_dev, &mut host),
                (partner_dev, &partner[c..]),
                &mut w,
            )?;
            let h = held.gpu(0).stream().download(h, &out.dev_stores)?.sync()?;
            let whole = (0..2)
                .flat_map(|z| [&h[z * c..][..c], &host[z * (q * m - c)..][..q * m - c]].concat())
                .collect();
            out.staging = Some(h);
            out.stores.push(whole);
            out.w.push(w);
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
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The fit's probe on a GPU on each device of `devices`, on water: the
/// fitted stores, the weights, and the metric.
fn fit_on(devices: &[i32]) -> ([Vec<f64>; 2], [Vec<f64>; 2], Vec<f64>) {
    let (bus, metric) = fit_bus(devices);
    let mut dag = Dag::new();
    dag.add(EriS).add(FitProbe::<false>).add(FitProbe::<true>);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let (plain, one) = (
        plan.output(FitProbe::<false>),
        plan.output(FitProbe::<true>),
    );
    (
        [plain.store.clone(), one.store.clone()],
        [plain.w.clone(), one.w.clone()],
        metric,
    )
}

/// [`FitParts`] on a GPU on each device of `devices`, on water: at each
/// of [`FIT_PARTS`] the two fitted stores and their two weights.
fn fit_parts_on(devices: &[i32]) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let (bus, _) = fit_bus(devices);
    let mut dag = Dag::new();
    dag.add(EriS).add(FitParts);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let out = plan.output(FitParts);
    (out.stores.clone(), out.w.clone())
}

/// The fits' bus on a GPU on each device of `devices`, on water, and the
/// metric.
fn fit_bus(devices: &[i32]) -> (Arc<Run>, Vec<f64>) {
    let m = water();
    let place = |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&m).unwrap();
    let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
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
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(devices),
        shared: Shared {
            basis,
            aux,
            dims,
            metric: metric.clone(),
            mem_per_gpu: None,
            job: Job::Energy,
        },
        eri: Slot::new(),
        probe: Slot::new(),
        fit: [Slot::new(), Slot::new()],
        fit_parts: Slot::new(),
        store: std::array::from_fn(|_| Slot::new()),
        dens: Slot::new(),
        no_pair: Slot::new(),
        stores: std::array::from_fn(|_| Slot::new()),
    });
    (bus, metric)
}

/// The largest magnitude of `a`.
fn largest(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// `EriManager::fit` on water, a seeded store A and partner B
/// ([`store_and_partner`]) of Γ_ia's `n_occ n_vir` columns (`docs/mp2_gradient.md`, "The store", "The bars").
///
/// - The fitted store against the host's `L⁻ᵀ A`, L the host's Cholesky
///   factor of the case's metric and the solve a back substitution a
///   column: within `n_aux ε κ(L)` times its largest element. κ(L) is read
///   from the metric here, in the 1-norm, `‖L‖₁ ‖L⁻¹‖₁`, L⁻¹ by the same
///   substitution, and printed: the triangular solve's conditioning.
/// - The weight against the host's `½ (S Tᵀ + T Sᵀ)`, `S = L⁻ᵀ A` and
///   `T = L⁻ᵀ B` the host's, with no other factor: within the same bar
///   times the `n_occ n_vir` columns, and symmetric exactly.
/// - A chunk of one column, and two logical GPUs of one card (the columns
///   shared out, each GPU's sum added on the host), against the plain
///   run: the weight within `m ε` times its largest element, the order of
///   its sum over the m columns, and the fitted store within its bar. The
///   reordered sum's error is bounded by `m ε` times an element's sum of
///   magnitudes, which the store's seeding keeps of the order of the
///   weight's largest element; a store seeded apart from its partner,
///   whose weight is all cancellation, was 7.2e-12 off at a chunk of one
///   column against 5.0e-12 of this bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_fit_over_a_callers_store_leaves_the_solve_and_its_metric_weight() {
    let ([plain, one], [w_plain, w_one], metric) = fit_on(&[0]);
    let q = metric.len().isqrt();
    let m = plain.len() / q;
    // The host's L, lower, M = L Lᵀ, in place over the metric's copy.
    let mut l = metric;
    for j in 0..q {
        for k in 0..j {
            let ljk = l[j + q * k];
            for i in j..q {
                l[i + q * j] -= l[i + q * k] * ljk;
            }
        }
        let d = l[j + q * j].sqrt();
        assert!(d.is_finite() && d > 0.0, "the metric is positive definite");
        for i in j..q {
            l[i + q * j] /= d;
        }
        for i in 0..j {
            l[i + q * j] = 0.0;
        }
    }
    // x := L⁻ᵀ x, a back substitution over one column.
    let solve = |x: &mut [f64]| {
        for i in (0..q).rev() {
            let s: f64 = (i + 1..q).map(|k| l[k + q * i] * x[k]).sum();
            x[i] = (x[i] - s) / l[i + q * i];
        }
    };
    let (mut s, mut t) = store_and_partner(q, m);
    s.chunks_mut(q).for_each(&solve);
    t.chunks_mut(q).for_each(&solve);
    // κ₁(L) = ‖L‖₁ ‖L⁻¹‖₁; L⁻ᵀ's rows are L⁻¹'s columns, so ‖L⁻¹‖₁ is
    // L⁻ᵀ's largest row sum.
    let mut inverse = vec![0.0; q * q];
    (0..q).for_each(|i| inverse[i + q * i] = 1.0);
    inverse.chunks_mut(q).for_each(&solve);
    let norm = (0..q)
        .map(|j| (0..q).map(|i| l[i + q * j].abs()).sum::<f64>())
        .fold(0.0, f64::max);
    let inverse_norm = (0..q)
        .map(|i| (0..q).map(|j| inverse[i + q * j].abs()).sum::<f64>())
        .fold(0.0, f64::max);
    let kappa = norm * inverse_norm;
    let bar = q as f64 * f64::EPSILON * kappa * largest(&s);
    let mut w = vec![0.0; q * q];
    for (sc, tc) in s.chunks(q).zip(t.chunks(q)) {
        for qq in 0..q {
            for p in 0..q {
                w[p + q * qq] += 0.5 * (sc[p] * tc[qq] + tc[p] * sc[qq]);
            }
        }
    }
    let w_bar = q as f64 * f64::EPSILON * kappa * largest(&w) * m as f64;
    let same_bar = m as f64 * f64::EPSILON * largest(&w);
    let ([two, two_one], [w_two, w_two_one], _) = fit_on(&[0, 0]);
    println!(
        "{m} columns of {q} rows, κ₁(L) = {kappa:.3e}: the store's bar {bar:.3e}, the weight's \
         {w_bar:.3e}, against the plain run {same_bar:.3e}"
    );
    for (what, store, found) in [
        ("plain", &plain, &w_plain),
        ("a chunk of one column", &one, &w_one),
        ("two logical GPUs", &two, &w_two),
        (
            "two logical GPUs, a chunk of one column",
            &two_one,
            &w_two_one,
        ),
    ] {
        let (ds, dw, dp) = (worst(store, &s), worst(found, &w), worst(found, &w_plain));
        println!(
            "{what}: the store off the host's by {ds:.3e}, the weight by {dw:.3e}, off the \
             plain run's by {dp:.3e}"
        );
        assert!(ds <= bar, "{what}: the fitted store is off by {ds:e}");
        assert!(dw <= w_bar, "{what}: the weight is off by {dw:e}");
        assert!(dp <= same_bar, "{what}: off the plain run by {dp:e}");
        assert!(
            (0..q * q).all(|i| found[i] == found[i / q + q * (i % q)]),
            "{what}: the weight is symmetric"
        );
    }
}

/// `EriManager::fit` of [`two_stores`] against one partner with the
/// leading rows of both stores and of the partner on gpu0, a leading run
/// of two of the five occupied orbitals' columns and then every one,
/// against the all-host call, on one GPU and on two logical GPUs of one
/// card, where the host columns are shared out and gpu0 alone fits the
/// device ones.
///
/// - The fitted stores bitwise: a column's solve does not depend on the
///   chunk it is solved in, nor on the GPU (the fit's own doc).
/// - Each weight within 3.4e-8 of its Frobenius norm: the trsm's forward
///   error at κ₂(L) with the margin of the prototype's bar
///   (`experimental/derivative_pass_share/`, `fit`), where only the
///   order of the sum over the columns moves.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_fit_over_two_part_stores_is_the_all_host_fit() {
    for devices in [&[0][..], &[0, 0]] {
        let (stores, w) = fit_parts_on(devices);
        let (host_stores, host_w) = (&stores[0], &w[0]);
        let q = (host_w.len() / 2).isqrt();
        for ((rows, stores), w) in FIT_PARTS.iter().zip(&stores).zip(&w).skip(1) {
            let what = format!("{} GPU(s), {rows} device rows", devices.len());
            let differ = (stores.iter().zip(host_stores))
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            assert_eq!(
                differ, 0,
                "{what}: the fitted stores are the all-host fit's bits"
            );
            for (z, (w, host)) in w.chunks(q * q).zip(host_w.chunks(q * q)).enumerate() {
                let norm = host.iter().map(|x| x * x).sum::<f64>().sqrt();
                let off = (w.iter().zip(host))
                    .map(|(x, y)| (x - y) * (x - y))
                    .sum::<f64>()
                    .sqrt();
                println!(
                    "{what}: W_{z} off the all-host fit's by {:.2e} of its norm",
                    off / norm
                );
                assert!(norm > 0.0, "{what}: W_{z} is not empty");
                assert!(
                    off <= 3.4e-8 * norm,
                    "{what}: W_{z} is off by {off:e} of {norm:e}"
                );
            }
        }
    }
}

/// What a store probe computes ([`StoreProbe`]'s `WHICH`).
const WHOLE: usize = 0;
/// The store's occupied block, `k = n_occ`, with the first Coulomb pair.
const OCCUPIED: usize = 1;
/// The store's other columns with the second pair.
const REST: usize = 2;
/// The whole, its pairs' term and its store's apart.
const SPLIT: usize = 3;
/// The DF-RHF pass's fitted pairs in the occupied block, zeros past it,
/// and its one pair `(d, D)`.
const EMBEDDED: usize = 4;

/// What a store probe leaves: its right factor and second density on
/// gpu0, their staging, and on the host the three-center term (and, split,
/// the store's) with the pass's batch width.
struct StoreOutput {
    r: DeviceBuf<f64>,
    d2: DeviceBuf<f64>,
    h_n2: Option<PinnedBuf<f64>>,
    three_center: [Vec<f64>; 2],
    width: usize,
}

/// The right factor, `n × n` of mixed sign: its first `N_OCC` columns are
/// the probe's C ([`c_of`]).
fn factor_of(n: usize) -> Vec<f64> {
    c_of(n, n)
}

/// The second Coulomb pair's density, `n × n` of mixed sign, not
/// symmetric: Γ need not be.
fn density_of(n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|i| ((i * 4999 % 997) as f64 / 997.0 - 0.5) * 0.3)
        .collect()
}

/// A reader of the manager and of the DF-RHF probe that calls
/// `EriManager::three_center` at the piece `WHICH` names. A step each,
/// since a call carves its scratch once a step.
#[derive(Clone, Copy)]
struct StoreProbe<const WHICH: usize>;

impl<const WHICH: usize> Step<Run> for StoreProbe<WHICH> {
    const NAME: &'static str = ["whole", "occupied", "rest", "split", "embedded"][WHICH];
    type Output = StoreOutput;
    type Reads = (EriS, Probe);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<StoreOutput> {
        &bus.store[WHICH]
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = pass_two_least(s);
        on.bytes(EriS, device, pinned);
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<StoreOutput> {
        let (n, n_atom) = (s.dims.n_ao, s.basis.natoms() as usize);
        let pairs = if matches!(WHICH, WHOLE | SPLIT) { 2 } else { 1 };
        let (device, pinned) = EriManager::three_center_scratch(&s.dims, n_atom, pairs, (0, 0));
        for gpu in 0..budget.gpus() {
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        lock_eri_and_every_gpu(budget);
        Ok(StoreOutput {
            r: budget.device(0, n * n),
            d2: budget.device(0, n * n),
            h_n2: Some(budget.pinned(0, n * n)),
            three_center: [vec![0.0; 3 * n_atom], vec![0.0; 3 * n_atom]],
            width: 0,
        })
    }

    fn compute(
        out: &mut StoreOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (n, q, o) = (s.dims.n_ao, s.dims.n_aux, N_OCC);
        let mut h = out.h_n2.take().expect("the staging is home");
        h.copy_from_slice(&factor_of(n));
        let mut h = held.gpu(0).stream().upload(&mut out.r, h)?.sync()?;
        h.copy_from_slice(&density_of(n));
        out.h_n2 = Some(held.gpu(0).stream().upload(&mut out.d2, h)?.sync()?);
        let hf = view.read(Probe);
        // d = 2 Σ_i c_ii of the DF-RHF pass's fitted pairs, and a seeded
        // second vector.
        let d1: Vec<f64> = (0..q)
            .map(|row| 2.0 * (0..o).map(|i| hf.pairs[q * (i + o * i) + row]).sum::<f64>())
            .collect();
        let d2 = seeded(q, 1, 3);
        let first = (&d1[..], part(&hf.d, 0, n * n));
        let second = (&d2[..], part(&out.d2, 0, n * n));
        // The seeded store, `(Q, i, p)` at `Q + q (i + o p)`: its occupied
        // block is its first `o` columns p.
        let mut store = seeded(q, o * n, 5);
        if WHICH == EMBEDDED {
            store.fill(0.0);
            store[..q * o * o].copy_from_slice(&hf.pairs);
        }
        let left = part(&out.r, 0, n * o);
        let (columns, pairs): (std::ops::Range<usize>, &[_]) = match WHICH {
            OCCUPIED => (0..o, &[first]),
            REST => (o..n, &[second]),
            EMBEDDED => (0..n, &[first]),
            _ => (0..n, &[first, second]),
        };
        let right = part(&out.r, n * columns.start, n * columns.len());
        let slab = &store[q * o * columns.start..q * o * columns.end];
        let [three_center, apart] = &mut out.three_center;
        let manager = &view.read(EriS).manager;
        manager.three_center(
            &s.dims,
            (&s.basis, &s.aux),
            held,
            &mut ResidentScratch::new(scratch, (0, 0)),
            pairs,
            Store {
                slab,
                left,
                right,
                scale: -1.0,
            },
            three_center,
            (WHICH == SPLIT).then_some(apart.as_mut_slice()),
        )?;
        out.width = manager.gradient_width();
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
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// What a plan of the store probes left.
struct StoreFound {
    /// Each probe's three-center term, by `WHICH`; the split one's two.
    terms: [[Vec<f64>; 2]; 5],
    /// The DF-RHF pass's three-center term, fused.
    hf: Vec<f64>,
    /// The whole's batch width, and the aux functions.
    width: usize,
    n_aux: usize,
}

/// The bus of a plan over water in cc-pVDZ / cc-pVDZ-JKFIT, the metric
/// formed on the host, on a GPU on each device of `devices`, at
/// `mem_per_gpu`.
fn water_run(devices: &[i32], mem_per_gpu: Option<u64>) -> Arc<Run> {
    let m = water();
    let place = |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&m).unwrap();
    let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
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
    Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(devices),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
            mem_per_gpu,
            job: Job::Gradient { split: false },
        },
        eri: Slot::new(),
        probe: Slot::new(),
        fit: [Slot::new(), Slot::new()],
        fit_parts: Slot::new(),
        store: std::array::from_fn(|_| Slot::new()),
        dens: Slot::new(),
        no_pair: Slot::new(),
        stores: std::array::from_fn(|_| Slot::new()),
    })
}

/// The DF-RHF probe and the five store probes on water, on a GPU on each
/// device of `devices`, at `mem_per_gpu`.
fn store_on(devices: &[i32], mem_per_gpu: Option<u64>) -> StoreFound {
    let bus = water_run(devices, mem_per_gpu);
    let q = bus.shared.dims.n_aux;
    let mut dag = Dag::new();
    dag.add(EriS)
        .add(Probe)
        .add(StoreProbe::<WHOLE>)
        .add(StoreProbe::<OCCUPIED>)
        .add(StoreProbe::<REST>)
        .add(StoreProbe::<SPLIT>)
        .add(StoreProbe::<EMBEDDED>);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    StoreFound {
        terms: [
            plan.output(StoreProbe::<WHOLE>).three_center.clone(),
            plan.output(StoreProbe::<OCCUPIED>).three_center.clone(),
            plan.output(StoreProbe::<REST>).three_center.clone(),
            plan.output(StoreProbe::<SPLIT>).three_center.clone(),
            plan.output(StoreProbe::<EMBEDDED>).three_center.clone(),
        ],
        hf: plan.output(Probe).three_center[0].clone(),
        width: plan.output(StoreProbe::<WHOLE>).width,
        n_aux: q,
    }
}

/// `a + b`, element by element.
fn sum(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// `EriManager::three_center` on water at a seeded store of `k = n_mo`
/// columns and two Coulomb pairs (`docs/mp2_gradient.md`, "The store",
/// "The bars"), each within 1e-11 hartree/bohr, `√N ε` of the atomic adds:
///
/// - against the sum of its pieces, the store's occupied block at
///   `k = n_occ` with the first pair and its other columns with the second,
///   a call each: Γ is linear, so the split is exact but for the order of
///   the sums;
/// - its pairs' term and its store's apart, summed, against the fused
///   pass;
/// - at the DF-RHF pass's fitted pairs in the occupied block, zeros past
///   it, and that pass's one pair, against that pass's own term: the
///   DF-RHF gradient is the case `k = n_occ`;
/// - the whole at the narrowest batches the least `[eri] mem_per_gpu`
///   gives, many of them, and on two logical GPUs of one card, against
///   the plain run.
///
/// Slow (`docs/testing.md`, "Slow cases"): the store's pass in every split, at
/// the narrowest batches and on two logical GPUs;
/// `the_pass_matches_the_energys_difference_on_a_skew_water` is its family's
/// representative.
///
/// The store is `5 × n_mo` columns, the right factor a seeded
/// `n_ao × n_mo` whose first five columns are C, and the DF-RHF pass's one
/// pair `(d, D)`, `d = 2 Σ_i c_ii`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn pass_two_over_a_store_of_every_orbital_is_the_sum_of_its_pieces() {
    if fast_tests() {
        return;
    }
    let plain = store_on(&[0], None);
    let whole = &plain.terms[WHOLE][0];
    let size = largest(whole);
    println!(
        "max |term| = {size:.3e}, the DF-RHF pass's {:.3e}; one batch of {} rows",
        largest(&plain.hf),
        plain.width
    );
    assert!(size > 1e-2, "the term is not empty: {whole:?}");
    assert_eq!(plain.width, plain.n_aux, "the widest pass is one batch");
    let pieces = sum(&plain.terms[OCCUPIED][0], &plain.terms[REST][0]);
    assert!(
        largest(&plain.terms[OCCUPIED][0]) > 1e-3 && largest(&plain.terms[REST][0]) > 1e-3,
        "neither piece is empty"
    );
    let apart = sum(&plain.terms[SPLIT][0], &plain.terms[SPLIT][1]);
    for (what, got, want) in [
        ("the sum of the pieces", &pieces, whole),
        ("the split terms' sum", &apart, whole),
        (
            "the DF-RHF pass's pairs embedded",
            &plain.terms[EMBEDDED][0],
            &plain.hf,
        ),
    ] {
        let off = worst(got, want);
        println!("{what}: max |difference| = {off:.2e}");
        assert!(off <= SAME_BAR, "{what}: {got:?} against {want:?}");
    }
    let m = water();
    let place = |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&m).unwrap();
    let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let least = EriManager::least_mem_per_gpu(&EriDims::count(&basis, Some(&aux)), 1, 2);
    let narrow = store_on(&[0], Some(least));
    let two = store_on(&[0, 0], None);
    assert!(
        8 * narrow.width < narrow.n_aux,
        "the narrowest batches are many: {} rows of {}",
        narrow.width,
        narrow.n_aux
    );
    for (what, found) in [("narrowest", &narrow), ("two logical GPUs", &two)] {
        let off = worst(&found.terms[WHOLE][0], whole);
        println!(
            "{what}: aux batches of at most {} rows of {}, max |against the plain run| = {off:.2e}",
            found.width, found.n_aux
        );
        assert!(off <= SAME_BAR, "{what}: off the plain run by {off:e}");
    }
}

/// The stores [`DensityProbe`] passes in one call.
const DENSITIES: usize = 7;

/// What the several-density probe leaves: its right factor and second
/// pair's density on gpu0, their staging, and on the host the batch call's
/// terms and the per-store calls', `DENSITIES × n_atom × 3` each, with the
/// batch call's width.
struct DensOutput {
    r: DeviceBuf<f64>,
    d2: DeviceBuf<f64>,
    h_n2: Option<PinnedBuf<f64>>,
    batch: Vec<f64>,
    alone: Vec<f64>,
    width: usize,
}

/// A reader of the manager that calls `EriManager::three_center` once over
/// [`DENSITIES`] stores, then once a store, with the same scratch.
#[derive(Clone, Copy)]
struct DensityProbe;

impl Step<Run> for DensityProbe {
    const NAME: &'static str = "densities";
    type Output = DensOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<DensOutput> {
        &bus.dens
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = pass_two_least(s);
        on.bytes(EriS, device, pinned);
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<DensOutput> {
        let (n, n_atom) = (s.dims.n_ao, s.basis.natoms() as usize);
        let (device, pinned) = EriManager::three_center_scratch(&s.dims, n_atom, 2, (0, 0));
        for gpu in 0..budget.gpus() {
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        lock_eri_and_every_gpu(budget);
        Ok(DensOutput {
            r: budget.device(0, n * n),
            d2: budget.device(0, n * n),
            h_n2: Some(budget.pinned(0, n * n)),
            batch: vec![0.0; DENSITIES * 3 * n_atom],
            alone: vec![0.0; DENSITIES * 3 * n_atom],
            width: 0,
        })
    }

    fn compute(
        out: &mut DensOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (n, q, o) = (s.dims.n_ao, s.dims.n_aux, N_OCC);
        let len = 3 * s.basis.natoms() as usize;
        let mut h = out.h_n2.take().expect("the staging is home");
        h.copy_from_slice(&factor_of(n));
        let mut h = held.gpu(0).stream().upload(&mut out.r, h)?.sync()?;
        h.copy_from_slice(&density_of(n));
        out.h_n2 = Some(held.gpu(0).stream().upload(&mut out.d2, h)?.sync()?);
        // Two seeded pairs against the one seeded density, and seven
        // seeded stores, `(Q, i, p)` at `Q + q (i + o p)` each.
        let (d1, d2) = (seeded(q, 1, 3), seeded(q, 1, 4));
        let pairs = [
            (&d1[..], part(&out.d2, 0, n * n)),
            (&d2[..], part(&out.r, 0, n * n)),
        ];
        let stores = seeded(q, o * n * DENSITIES, 11);
        let (left, right) = (part(&out.r, 0, n * o), part(&out.r, 0, n * n));
        let manager = &view.read(EriS).manager;
        let mut pass = ResidentScratch::new(scratch, (0, 0));
        manager.three_center(
            &s.dims,
            (&s.basis, &s.aux),
            held,
            &mut pass,
            &pairs,
            Store {
                slab: &stores,
                left,
                right,
                scale: -1.0,
            },
            &mut out.batch,
            None,
        )?;
        out.width = manager.gradient_width();
        let per = q * o * n;
        for (slab, term) in stores
            .chunks_exact(per)
            .zip(out.alone.chunks_exact_mut(len))
        {
            manager.three_center(
                &s.dims,
                (&s.basis, &s.aux),
                held,
                &mut pass,
                &pairs,
                Store {
                    slab,
                    left,
                    right,
                    scale: -1.0,
                },
                term,
                None,
            )?;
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
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The several-density probe on water, on a GPU on each device of
/// `devices`, at `mem_per_gpu`: its batch call's terms, its per-store
/// calls', and the batch call's width.
fn densities_on(devices: &[i32], mem_per_gpu: Option<u64>) -> (Vec<f64>, Vec<f64>, usize) {
    let bus = water_run(devices, mem_per_gpu);
    let mut dag = Dag::new();
    dag.add(EriS).add(DensityProbe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let out = plan.output(DensityProbe);
    (out.batch.clone(), out.alone.clone(), out.width)
}

/// `EriManager::three_center` over seven stores in one call, a launch over
/// six densities and one over the seventh, against a call per store,
/// each within 1e-11 hartree/bohr, `√N ε` of the atomic adds; at the
/// least `[eri] mem_per_gpu`, where fewer densities share a batch, and on
/// two logical GPUs of one card, the same.
///
/// The seven are seeded stores of `5 × n_mo` columns against the same
/// factors and two seeded Coulomb pairs. Each density's Γ is the
/// one-density pass's, and the several-density kernel adds each density's
/// terms as the one-density kernel does, so only the order of the atomic
/// adds and the kernels' contractions differ.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn pass_two_over_several_densities_is_each_density_alone() {
    let m = water();
    let place = |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&m).unwrap();
    let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let least = EriManager::least_mem_per_gpu(&EriDims::count(&basis, Some(&aux)), 1, 2);
    for (what, devices, mem) in [
        ("one GPU", &[0][..], None),
        ("the least buffer", &[0][..], Some(least)),
        ("two logical GPUs", &[0, 0][..], None),
    ] {
        let (batch, alone, width) = densities_on(devices, mem);
        let len = batch.len() / DENSITIES;
        for (d, (got, want)) in batch
            .chunks_exact(len)
            .zip(alone.chunks_exact(len))
            .enumerate()
        {
            assert!(
                largest(want) > 1e-3,
                "{what}: density {d}'s term is not empty"
            );
            let off = worst(got, want);
            println!("{what}, density {d}: max |batch − alone| = {off:.2e}, width {width}");
            assert!(
                off <= SAME_BAR,
                "{what}: density {d} off its own call by {off:e}"
            );
        }
        let distinct = worst(&batch[..len], &batch[len..2 * len]);
        assert!(distinct > 1e-3, "{what}: the densities' terms differ");
    }
}

/// What the no-pair probe leaves on the host: each call's
/// [`DENSITIES`] terms, `n_atom × 3` each, and its split call's two terms
/// on the first store, by the count of pairs, none then one all-zero.
struct NoPairOutput {
    r: DeviceBuf<f64>,
    h_n2: Option<PinnedBuf<f64>>,
    batch: [Vec<f64>; 2],
    split: [[Vec<f64>; 2]; 2],
}

/// A reader of the manager that calls `EriManager::three_center` over
/// [`DensityProbe`]'s seven stores and factors, fused, then split on the
/// first store, with no Coulomb pair and then with one all-zero pair:
/// each count its own resident scratch, the empty list's first and the
/// zero pair's past it.
#[derive(Clone, Copy)]
struct NoPairProbe;

impl Step<Run> for NoPairProbe {
    const NAME: &'static str = "no pair";
    type Output = NoPairOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<NoPairOutput> {
        &bus.no_pair
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = pass_two_least(s);
        on.bytes(EriS, device, pinned);
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<NoPairOutput> {
        let (n, n_atom) = (s.dims.n_ao, s.basis.natoms() as usize);
        let none = EriManager::three_center_scratch(&s.dims, n_atom, 0, (0, 0));
        let (device, pinned) = EriManager::three_center_scratch(&s.dims, n_atom, 1, none);
        for gpu in 0..budget.gpus() {
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        lock_eri_and_every_gpu(budget);
        let len = 3 * n_atom;
        Ok(NoPairOutput {
            r: budget.device(0, n * n),
            h_n2: Some(budget.pinned(0, n * n)),
            batch: std::array::from_fn(|_| vec![0.0; DENSITIES * len]),
            split: std::array::from_fn(|_| [vec![0.0; len], vec![0.0; len]]),
        })
    }

    fn compute(
        out: &mut NoPairOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (n, q, o) = (s.dims.n_ao, s.dims.n_aux, N_OCC);
        let n_atom = s.basis.natoms() as usize;
        let mut h = out.h_n2.take().expect("the staging is home");
        h.copy_from_slice(&factor_of(n));
        out.h_n2 = Some(held.gpu(0).stream().upload(&mut out.r, h)?.sync()?);
        // [`DensityProbe`]'s stores and factors; the zero pair's density
        // the right factor, any `n_ao²` will do.
        let stores = seeded(q, o * n * DENSITIES, 11);
        let (left, right) = (part(&out.r, 0, n * o), part(&out.r, 0, n * n));
        let zero = vec![0.0; q];
        let zero_pair = [(&zero[..], part(&out.r, 0, n * n))];
        let none = EriManager::three_center_scratch(&s.dims, n_atom, 0, (0, 0));
        let manager = &view.read(EriS).manager;
        for ((pairs, past), (batch, [three_center, apart])) in
            [(&[][..], (0, 0)), (&zero_pair[..], none)]
                .into_iter()
                .zip(out.batch.iter_mut().zip(&mut out.split))
        {
            let mut pass = ResidentScratch::new(scratch, past);
            manager.three_center(
                &s.dims,
                (&s.basis, &s.aux),
                held,
                &mut pass,
                pairs,
                Store {
                    slab: &stores,
                    left,
                    right,
                    scale: -1.0,
                },
                batch,
                None,
            )?;
            manager.three_center(
                &s.dims,
                (&s.basis, &s.aux),
                held,
                &mut pass,
                pairs,
                Store {
                    slab: &stores[..q * o * n],
                    left,
                    right,
                    scale: -1.0,
                },
                three_center,
                Some(apart.as_mut_slice()),
            )?;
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
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// `EriManager::three_center` with no Coulomb pair against the same call
/// with one all-zero pair, on [`DensityProbe`]'s seven stores and, split,
/// on its first: each term within 1e-11 hartree/bohr, `√N ε` of the
/// atomic adds, since the two differ only by adding zeros and by that
/// order.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn pass_two_with_no_pair_is_the_pass_with_a_zero_pair() {
    let bus = water_run(&[0], None);
    let mut dag = Dag::new();
    dag.add(EriS).add(NoPairProbe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let out = plan.output(NoPairProbe);
    let [none, zero] = &out.batch;
    let len = none.len() / DENSITIES;
    for (d, (got, want)) in none
        .chunks_exact(len)
        .zip(zero.chunks_exact(len))
        .enumerate()
    {
        assert!(largest(want) > 1e-3, "density {d}'s term is not empty");
        let off = worst(got, want);
        println!("density {d}: max |no pair − zero pair| = {off:.2e}");
        assert!(
            off <= SAME_BAR,
            "density {d}: off the zero pair's call by {off:e}"
        );
    }
    let [[j_none, k_none], [j_zero, k_zero]] = &out.split;
    assert!(
        largest(k_zero) > 1e-3,
        "the store's split term is not empty"
    );
    for (what, got, want) in [("pairs'", j_none, j_zero), ("store's", k_none, k_zero)] {
        let off = worst(got, want);
        println!("split, the {what} term: max |no pair − zero pair| = {off:.2e}");
        assert!(off <= SAME_BAR, "split, the {what} term: off by {off:e}");
    }
}

/// What a probe of the twin over an unfitted store leaves
/// ([`StoresProbe`]): its right factor and second density on gpu0, their
/// staging, and on the host the fitted store, the three-center term, W and,
/// with the pairs, the store's term and `Wᴷ` apart.
struct StoresOutput {
    r: DeviceBuf<f64>,
    d2: DeviceBuf<f64>,
    h_n2: Option<PinnedBuf<f64>>,
    store: Vec<f64>,
    three_center: Vec<f64>,
    w: Vec<f64>,
    exchange: [Vec<f64>; 2],
}

/// The densities of a stores probe: one with the pairs, [`DENSITIES`]
/// with none.
fn stores_densities(pairs: bool) -> usize {
    if pairs { 1 } else { DENSITIES }
}

/// A stores probe's store and partner on `q` aux functions and `n`
/// orbitals. With the pairs, the MP2 Hessian's: `[S⁰ | T | Γ]` seeded
/// against `[T | 0 | 0]`, T the partner's first slab and S⁰ T plus a
/// correction ([`store_and_partner`]); with none, [`DENSITIES`] seeded
/// stores against partners of their own.
fn stores_inputs(q: usize, n: usize, pairs: bool) -> (Vec<f64>, Vec<f64>) {
    let per = N_OCC * n;
    if pairs {
        let (first, t) = store_and_partner(q, per);
        let mut store = seeded(q, 3 * per, 29);
        store[..q * per].copy_from_slice(&first);
        store[q * per..2 * q * per].copy_from_slice(&t);
        let mut partner = vec![0.0; 3 * q * per];
        partner[..q * per].copy_from_slice(&t);
        (store, partner)
    } else {
        store_and_partner(q, DENSITIES * per)
    }
}

/// A reader of the manager that runs the gradient's second half over an
/// unfitted store, by `EriManager::gradient_stores` when `TWIN` and by
/// hand otherwise: with `PAIRS` the MP2 gradient's two pairs, `(d, D_rel)`
/// and `(d_rel − d, D)`, d and d_rel seeded, split; without, no pair over
/// [`DENSITIES`] stores, fused. A step each, since a call carves its
/// scratch once a step.
#[derive(Clone, Copy)]
struct StoresProbe<const PAIRS: bool, const TWIN: bool>;

impl<const PAIRS: bool, const TWIN: bool> Step<Run> for StoresProbe<PAIRS, TWIN> {
    const NAME: &'static str = match (PAIRS, TWIN) {
        (true, true) => "twin, two pairs",
        (true, false) => "by hand, two pairs",
        (false, true) => "twin, no pair",
        (false, false) => "by hand, no pair",
    };
    type Output = StoresOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<StoresOutput> {
        &bus.stores[2 * usize::from(PAIRS) + usize::from(TWIN)]
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = pass_two_least(s);
        on.bytes(EriS, device, pinned);
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<StoresOutput> {
        let (n, q, n_atom) = (s.dims.n_ao, s.dims.n_aux, s.basis.natoms() as usize);
        let fit = EriManager::fit_scratch(&s.dims, (0, 0));
        let pairs = if PAIRS { 2 } else { 0 };
        let (device, pinned) = EriManager::three_center_scratch(&s.dims, n_atom, pairs, fit);
        for gpu in 0..budget.gpus() {
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        lock_eri_and_every_gpu(budget);
        let dens = stores_densities(PAIRS);
        Ok(StoresOutput {
            r: budget.device(0, n * n),
            d2: budget.device(0, n * n),
            h_n2: Some(budget.pinned(0, n * n)),
            store: stores_inputs(q, n, PAIRS).0,
            three_center: vec![0.0; dens * 3 * n_atom],
            w: vec![0.0; dens * q * q],
            exchange: if PAIRS {
                [vec![0.0; 3 * n_atom], vec![0.0; q * q]]
            } else {
                [Vec::new(), Vec::new()]
            },
        })
    }

    fn compute(
        out: &mut StoresOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (n, q, o) = (s.dims.n_ao, s.dims.n_aux, N_OCC);
        let mut h = out.h_n2.take().expect("the staging is home");
        h.copy_from_slice(&factor_of(n));
        let mut h = held.gpu(0).stream().upload(&mut out.r, h)?.sync()?;
        h.copy_from_slice(&density_of(n));
        out.h_n2 = Some(held.gpu(0).stream().upload(&mut out.d2, h)?.sync()?);
        let partner = stores_inputs(q, n, PAIRS).1;
        let (left, right) = (part(&out.r, 0, n * o), part(&out.r, 0, n * n));
        // D_rel the right factor and D the second density: any `n_ao²`
        // will do. d and d_rel seeded, and d_rel − d.
        let (d_rel_density, density) = (part(&out.r, 0, n * n), part(&out.d2, 0, n * n));
        let (d, d_rel) = (seeded(q, 1, 3), seeded(q, 1, 4));
        let diff: Vec<f64> = d_rel.iter().zip(&d).map(|(r, d)| r - d).collect();
        let pairs = if PAIRS {
            Vec::from([(&d[..], d_rel_density), (&diff[..], density)])
        } else {
            Vec::new()
        };
        let manager = &view.read(EriS).manager;
        let bases = (&s.basis, &s.aux);
        let [g_k, w_k] = &mut out.exchange;
        let apart = PAIRS.then_some((g_k.as_mut_slice(), w_k.as_mut_slice()));
        if TWIN {
            // Each pair beside its density's own fitted vector: D_rel's
            // d_rel, D's d.
            let coulomb: Vec<_> = pairs.iter().copied().zip([&d_rel[..], &d[..]]).collect();
            return manager.gradient_stores(
                &s.dims,
                bases,
                held,
                scratch,
                &coulomb,
                Store {
                    slab: &mut out.store,
                    left,
                    right,
                    scale: -1.0,
                },
                &partner,
                GradientInto {
                    three_center: &mut out.three_center,
                    w: &mut out.w,
                    exchange: apart,
                },
            );
        }
        // By hand: the fit a density, its tail with the last; the MP2
        // gradient's Wᴶ; then pass two over the densities' slabs.
        let per = q * o * n;
        let dens = stores_densities(PAIRS);
        let mut fit = ResidentScratch::new(scratch, (0, 0));
        let g_k = match apart {
            Some((g_k, w_k)) => {
                manager.fit(
                    &s.dims,
                    held,
                    &mut fit,
                    usize::MAX,
                    (None, &mut out.store),
                    (None, &partner),
                    w_k,
                )?;
                for (col, w) in out.w.chunks_mut(q).enumerate() {
                    for (row, x) in w.iter_mut().enumerate() {
                        *x = 0.5 * d[row] * d[col]
                            - 0.5 * (d_rel[row] * d[col] + d[row] * d_rel[col]);
                    }
                }
                Some(g_k)
            }
            None => {
                for ((slab, of), w) in (out.store.chunks_exact_mut(per))
                    .zip(partner.chunks_exact(per))
                    .zip(out.w.chunks_exact_mut(q * q))
                {
                    manager.fit(
                        &s.dims,
                        held,
                        &mut fit,
                        usize::MAX,
                        (None, slab),
                        (None, of),
                        w,
                    )?;
                }
                None
            }
        };
        manager.three_center(
            &s.dims,
            bases,
            held,
            &mut ResidentScratch::new(scratch, EriManager::fit_scratch(&s.dims, (0, 0))),
            &pairs,
            Store {
                slab: &out.store[..per * dens],
                left,
                right,
                scale: -1.0,
            },
            &mut out.three_center,
            g_k,
        )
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
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// `EriManager::gradient_stores` against the hand sequence it replaces, on
/// water (`docs/mp2_gradient.md`, "The store"). With the MP2 gradient's two
/// pairs over `[S⁰ | T | Γ]` against `[T | 0 | 0]`, split, and with no
/// pair over seven stores, fused: each three-center term within 1e-11
/// hartree/bohr, `√N ε` of the kernels' atomic adds, and the fitted store
/// and each W, `Wᴷ` and `Wᴶ` apart or each density's sum, within 1e-12 of
/// its largest element: the same products, `Wᴶ` summed pair by pair rather
/// than in the MP2 gradient's closed form, a few ε.
///
/// The hand sequence is `fit`, the host's weight sum and `three_center`,
/// a step each; the hand's `Wᴶ` over the MP2 gradient's pairs is
/// `½ d dᵀ − ½ (d_rel dᵀ + d d_relᵀ)`, and the seven stores take partners
/// of their own, a fit a store.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_stores_twin_is_the_fit_the_weight_and_pass_two_by_hand() {
    let bus = water_run(&[0], None);
    let q = bus.shared.dims.n_aux;
    let n_atom = bus.shared.basis.natoms() as usize;
    let mut dag = Dag::new();
    dag.add(EriS)
        .add(StoresProbe::<true, true>)
        .add(StoresProbe::<true, false>)
        .add(StoresProbe::<false, true>)
        .add(StoresProbe::<false, false>);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let relative = |what: &str, got: &[f64], want: &[f64]| {
        let scale = largest(want);
        assert!(scale > 1e-6, "{what} is not empty");
        let off = worst(got, want) / scale;
        println!("{what}: max |twin − hand| / largest = {off:.2e}");
        assert!(
            off <= 1e-12,
            "{what}: off the hand's by {off:e} of its largest"
        );
    };
    let absolute = |what: &str, got: &[f64], want: &[f64]| {
        assert!(largest(want) > 1e-3, "{what} is not empty");
        let off = worst(got, want);
        println!("{what}: max |twin − hand| = {off:.2e}");
        assert!(off <= SAME_BAR, "{what}: off the hand's by {off:e}");
    };
    let (twin, hand) = (
        plan.output(StoresProbe::<true, true>),
        plan.output(StoresProbe::<true, false>),
    );
    relative("two pairs, the fitted store", &twin.store, &hand.store);
    absolute(
        "two pairs, the pairs' term",
        &twin.three_center,
        &hand.three_center,
    );
    absolute(
        "two pairs, the store's term",
        &twin.exchange[0],
        &hand.exchange[0],
    );
    relative("two pairs, Wᴶ", &twin.w, &hand.w);
    relative("two pairs, Wᴷ", &twin.exchange[1], &hand.exchange[1]);
    let (twin, hand) = (
        plan.output(StoresProbe::<false, true>),
        plan.output(StoresProbe::<false, false>),
    );
    relative("no pair, the fitted stores", &twin.store, &hand.store);
    let len = 3 * n_atom;
    for d in 0..DENSITIES {
        absolute(
            &format!("no pair, density {d}'s term"),
            &twin.three_center[len * d..][..len],
            &hand.three_center[len * d..][..len],
        );
        relative(
            &format!("no pair, density {d}'s W"),
            &twin.w[q * q * d..][..q * q],
            &hand.w[q * q * d..][..q * q],
        );
    }
}

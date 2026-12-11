//! `EriManager::jk_derivative`, J^(x) and K^(x) over the fit (tier 4), on
//! a skew water and a skew formaldehyde (no symmetry to hide a sign) in
//! cc-pVDZ / cc-pVDZ-JKFIT, unscreened, at PySCF's converged DF-RHF
//! occupied orbitals (`data/jk_derivative_reference.py`). Each run is a
//! plan of two steps on GPU 0, or on every GPU of a list, as the steps run
//! them: one that builds the manager's B from the host's metric, and a
//! probe that reads the manager and calls the derivative J/K, twice, and
//! the gradient pass.
//!
//! - **Against PySCF.** Every coordinate's J^(x) and K^(x) against PySCF's
//!   `df.hessian.rhf._gen_jk` (auxbasis response 2), in the tree's
//!   normalization, within 1e-9: the two codes' fits differ by the
//!   rounding of their solves, which the JKFIT metric's conditioning
//!   (about 1e5 to 1e6 here) carries from ε to about 1e-10 of
//!   elements of a few units.
//! - **Against the gradient.** `½ tr(D (J^(x) − ½ K^(x)))`, D = 2 C Cᵀ,
//!   against the gradient pass's two-electron term at the same D and C
//!   (its three-center term plus the host's `Σ W d(P|Q)/dR`), within
//!   1e-10 hartree/bohr: the same derivative contracted in another order,
//!   both through the same fit, so they differ by rounding alone.
//! - **One atom a run against every atom in one.** The run of one atom
//!   at a time against the run of every atom, within 1e-11 of the largest
//!   element: the same arithmetic per coordinate, but for the length of
//!   the trsm and the gemm over B's rows that the run's coordinates
//!   share.
//!   The manager is made with room for a run of every atom
//!   (`jk_derivative_least`), and each plan's runs, as `carry` saw them,
//!   are held to one run and to one atom a run.
//!
//! - **Every GPU against one.** Over two logical GPUs of one card (tier
//!   4) and two devices (tier 5), each GPU over its share of B's rows,
//!   against the same plan on one GPU, within 1e-10 of each stack's
//!   largest element: streamed (every row from the host copy), every row
//!   resident after a J/K pass (each GPU's share on it, B's host copy
//!   given back, the case the one-GPU call refused), and at the least
//!   `[eri] mem_per_gpu`, a run of one atom and batches of a few rows.
//!   Each GPU's rows are its own, so the partial sums over B's rows are
//!   the one GPU's sums cut in two and added on the host, `√N ε` of the
//!   largest element apart; the rest of the call is gpu0's, the same.
//!
//! - **Two factors.** At the SCF's density given as two factors, `L = R =
//!   C` (`D = 2 L Rᵀ`), against the one factor `(C, None)` within 1e-10 of
//!   the largest element: the same sums but for R's pairs fitted beside
//!   L's, the metric term's left side L's. At a seeded symmetric P over
//!   every orbital on the skew water (`L = C`, `R = ½ C P`), J^(x) − ½
//!   K^(x) against the dense fitted derivative over PySCF's integrals
//!   (`data/jk_derivative_reference.py`, `factors`) within
//!   `n_aux n_ao ε κ(L)` of its largest element, κ(L) the metric's
//!   Cholesky factor's condition number: the fit's solves carry ε through
//!   κ(L) along sums of `n_aux n_ao` terms. A call a batch of one atom,
//!   each with the step's one `ResidentScratch`, against the call of every
//!   atom within 1e-11 of the largest element, the run's bar; and two
//!   logical GPUs against one within 1e-10, streamed and at the narrowest.
//! - **Column blocks.** At a limit that holds a run of one atom at a block
//!   of the factors' columns narrower than all of them (`column_blocks`),
//!   the call takes them in blocks: against the columns whole, one atom a
//!   run in both, within 1e-10 of each stack's largest element, at the
//!   occupied orbitals as one factor and at the general density's two;
//!   and two logical GPUs against one at the two factors' blocks.
//! - **Polarization.** A pair `(X, X̃)` whose `X X̃ᵀ` is not symmetric,
//!   which the call does not take as it is, passed as its symmetric part at
//!   twice the columns (the call's doc's recipe) against the polarization
//!   `¼ (G[X₊] − G[X₋])` of one-factor calls at `X± = X ± X̃`, within 1e-10
//!   of the polarization's scale `(|G[X₊]| + |G[X₋]|) / 4`: each call
//!   rounds to about 1e-11 of its largest element, and the difference
//!   carries both.
//!
//! The gradient pass's records are carved once a plan, so each plan's
//! probe makes one kind of manager's call: the derivative J/K, a call or a
//! call a batch of atoms, or the gradient pass.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::ops::Range;
use std::path::{Path, PathBuf};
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
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{Density, EriDims, EriManager, GradientInto, JkSum, ResidentScratch};
use fb_integrals_host::df_metric_gradient::metric_gradient;
use fb_integrals_host::df_metric_hessian::metric_derivative_into;

/// The bar against PySCF.
const PYSCF_BAR: f64 = 1e-9;
/// The bar of the trace against the gradient pass, hartree/bohr.
const GRADIENT_BAR: f64 = 1e-10;
/// The bar of one atom a run against every atom in one, relative.
const RUN_BAR: f64 = 1e-11;
/// The bar of several GPUs against one, relative to each stack's largest
/// element.
const GPUS_BAR: f64 = 1e-10;

/// One case of the reference.
struct Case {
    molecule: Molecule,
    n_occ: usize,
    /// The occupied orbitals, `n_ao × n_occ`, and PySCF's J^(x) and
    /// K^(x), `n_ao² × 3 n_atom`, all in the tree's normalization.
    c: Vec<f64>,
    jx: Vec<f64>,
    kx: Vec<f64>,
    /// The water's general density, as two factors.
    factors: Option<Factors>,
}

/// A general symmetric density `D = 2 L Rᵀ` and its J^(x) and K^(x), in
/// the tree's normalization.
struct Factors {
    k: usize,
    l: Vec<f64>,
    r: Vec<f64>,
    jx: Vec<f64>,
    kx: Vec<f64>,
    /// The condition number of the metric's Cholesky factor, and the aux
    /// functions.
    kappa_l: f64,
    n_aux: usize,
}

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

/// The case `name` of `jk_derivative.json`.
fn case(name: &str) -> Case {
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data().join("jk_derivative.json")).expect("the manifest"),
    )
    .expect("the manifest is JSON");
    let c = doc["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .find(|c| c["name"] == name)
        .expect("the case");
    let atoms = c["atoms"]
        .as_array()
        .expect("atoms")
        .iter()
        .map(|a| {
            let at: Vec<f64> = a["coord"]
                .as_array()
                .expect("a coordinate")
                .iter()
                .map(|v| v.as_f64().expect("a number"))
                .collect();
            Atom {
                position: Double3 {
                    x: at[0],
                    y: at[1],
                    z: at[2],
                },
                element: Element::from_symbol(a["symbol"].as_str().expect("a symbol")),
            }
        })
        .collect();
    let read = |c: &serde_json::Value, key: &str| {
        fb_io::npy::read_npy(&data().join(c[key].as_str().expect("a file")))
            .expect("the array")
            .data
    };
    let factors = c.get("factors").map(|f| Factors {
        k: f["k"].as_u64().expect("k") as usize,
        l: read(f, "l"),
        r: read(f, "r"),
        jx: read(f, "jx"),
        kx: read(f, "kx"),
        kappa_l: f["kappa_l"].as_f64().expect("kappa_l"),
        n_aux: c["naux"].as_u64().expect("naux") as usize,
    });
    Case {
        molecule: Molecule::new(atoms, 0, 1),
        n_occ: c["nocc"].as_u64().expect("nocc") as usize,
        c: read(c, "c"),
        jx: read(c, "jx"),
        kx: read(c, "kx"),
        factors,
    }
}

/// What every step of a plan reads.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    /// The metric (P|Q), square, column-major.
    metric: Vec<f64>,
    /// The factors' columns k, L (C, the occupied orbitals, for the
    /// gradient pass) and R, `None` for `R = L`.
    n_occ: usize,
    c: Vec<f64>,
    r: Option<Vec<f64>>,
    job: Job,
    /// `[eri] mem_per_gpu`, unset the default, and the atoms of the run
    /// and the columns a factor of the block the manager is made with room
    /// for (`jk_derivative_least`), `None` for every column.
    mem_per_gpu: Option<u64>,
    least_atoms: usize,
    least_block: Option<usize>,
}

/// What a plan's probe calls: a lease's records are carved once a run, so
/// one manager's call a plan.
#[derive(Clone, Copy)]
enum Job {
    /// The derivative J/K, at most this many atoms a run.
    Derivative(usize),
    /// The derivative J/K a call an atom, every call with one scratch.
    Batches,
    /// A J/K pass, which fills the resident rows, then the derivative J/K
    /// over them, at most this many atoms a run.
    Resident(usize),
    /// The gradient pass.
    Gradient,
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

/// The manager and the metric it is built from.
struct Eri {
    manager: EriManager,
    metric: Vec<DeviceBuf<f64>>,
    staging: Option<PinnedBuf<f64>>,
}

/// The manager's lock and every GPU's.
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
        // Room for a run of every atom, so the wide plan is one run, or of
        // as many as the plan asks.
        let least = EriManager::jk_derivative_least(&s.dims, &s.aux, cols(s), s.least_atoms);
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

/// The least block's columns of the factors in all: every column, k or
/// 2 k with R, unless the plan names a block.
fn cols(s: &Shared) -> usize {
    s.least_block.unwrap_or(s.n_occ) * if s.r.is_some() { 2 } else { 1 }
}

/// The probe's buffers and what it leaves on the host.
struct ProbeOutput {
    c: DeviceBuf<f64>,
    r: DeviceBuf<f64>,
    d: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    h_c: Option<PinnedBuf<f64>>,
    h_m1: Option<PinnedBuf<f64>>,
    h_stack: Option<PinnedBuf<f64>>,
    /// The J/K pass's sum, which fills the resident rows.
    jk: DeviceBuf<f64>,
    /// Whether B's host copy was given back before the derivative J/K.
    given_back: bool,
    pairs: Vec<f64>,
    /// The runs `carry` was handed, in order.
    runs: Vec<Range<usize>>,
    /// J^(x) and K^(x), `n_ao² × 3 n_atom`.
    jx: Vec<f64>,
    kx: Vec<f64>,
    /// The gradient pass's three-center term and W.
    three_center: Vec<f64>,
    w: Vec<f64>,
}

#[derive(Clone, Copy)]
struct Probe;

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
        let (n, q, o) = (s.dims.n_ao, s.dims.n_aux, s.n_occ);
        let n_atom = s.basis.natoms() as usize;
        let (device, pinned) = EriManager::gradient_scratch(&s.dims, n_atom);
        budget.scratch(0, Kind::Device, device);
        budget.scratch(0, Kind::Pinned, pinned);
        lock_eri_and_every_gpu(budget);
        assert!(
            EriManager::jk_derivative_fits(&s.dims, &s.aux, None, cols(s), budget.gpus()),
            "the plan holds a run of one atom"
        );
        let stack = 3 * n_atom * n * n;
        Ok(ProbeOutput {
            c: budget.device(0, n * o),
            r: budget.device(0, n * o),
            d: budget.device(0, n * n),
            m1: budget.device(0, 3 * q * q),
            h_c: Some(budget.pinned(0, n * o)),
            h_m1: Some(budget.pinned(0, 3 * q * q)),
            h_stack: Some(budget.pinned(0, stack)),
            jk: budget.device(0, n * n),
            given_back: false,
            pairs: vec![0.0; q * o * o],
            runs: Vec::new(),
            jx: vec![0.0; stack],
            kx: vec![0.0; stack],
            three_center: vec![0.0; 3 * n_atom],
            w: vec![0.0; q * q],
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
        let (n, o) = (s.dims.n_ao, s.n_occ);
        let n2 = n * n;
        let mut h_c = out.h_c.take().expect("C's staging is home");
        h_c.copy_from_slice(&s.c);
        let mut h_m1 = out.h_m1.take().expect("M¹'s staging is home");
        metric_derivative_into(&s.aux, &mut h_m1);
        let gpu = held.gpu(0);
        let mut h_c = gpu.stream().upload(&mut out.c, h_c)?.sync()?;
        if let Some(r) = &s.r {
            h_c.copy_from_slice(r);
            h_c = gpu.stream().upload(&mut out.r, h_c)?.sync()?;
        }
        out.h_c = Some(h_c);
        out.h_m1 = Some(gpu.stream().upload(&mut out.m1, h_m1)?.sync()?);
        let (op_n, op_t) = (
            wwr_blas_operation::WWR_BLAS_OP_N,
            wwr_blas_operation::WWR_BLAS_OP_T,
        );
        let ni = n as i32;
        gpu.gemm(
            op_n, op_t, ni, ni, o as i32, 2.0, &out.c, ni, &out.c, ni, 0.0, &mut out.d, ni,
        )?;
        let eri = view.read(EriS);
        let n_atom = s.basis.natoms() as usize;
        let (most, calls): (usize, Vec<Range<usize>>) = match s.job {
            Job::Derivative(most) => (most, std::iter::once(0..n_atom).collect()),
            Job::Batches => (1, (0..n_atom).map(|a| a..a + 1).collect()),
            Job::Resident(most) => {
                eri.manager.build_jk(
                    &s.dims,
                    &s.basis,
                    held,
                    (&[Density::Dense(part(&out.d, 0, n2))], false),
                    &mut [JkSum {
                        j: &[1.0],
                        k: &[-0.5],
                        into: part_mut(&mut out.jk, 0, n2),
                    }],
                )?;
                out.given_back = eri.manager.b().is_none();
                (most, std::iter::once(0..n_atom).collect())
            }
            Job::Gradient => {
                return eri.manager.gradient(
                    &s.dims,
                    (&s.basis, &s.aux),
                    held,
                    scratch,
                    part(&out.d, 0, n2),
                    &[(part(&out.c, 0, n * o), o, -1.0)],
                    None,
                    &mut out.pairs,
                    GradientInto {
                        three_center: &mut out.three_center,
                        w: &mut out.w,
                        exchange: None,
                    },
                );
            }
        };
        let (jx, kx, h_stack, runs) = (&mut out.jx, &mut out.kx, &mut out.h_stack, &mut out.runs);
        let r = s.r.as_ref().map(|_| part(&out.r, 0, n * o));
        let mut records = ResidentScratch::new(scratch, (0, 0));
        for atoms in calls {
            eri.manager.jk_derivative(
                &s.dims,
                (&s.basis, &s.aux),
                held,
                &mut records,
                atoms,
                (part(&out.c, 0, n * o), r, o),
                part(&out.m1, 0, 3 * s.dims.n_aux * s.dims.n_aux),
                most,
                |gpu, atoms, j, k| {
                    runs.push(atoms.clone());
                    let at = 3 * atoms.start * n2;
                    for (from, into) in [(j, &mut *jx), (k, &mut *kx)] {
                        let h = h_stack.take().expect("the stacks' staging is home");
                        let h = gpu.stream().download(h, &from)?.sync()?;
                        let len = 3 * atoms.len() * n2;
                        into[at..at + len].copy_from_slice(&h[..len]);
                        *h_stack = Some(h);
                    }
                    Ok(())
                },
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

/// What a plan left: J^(x) and K^(x), or the gradient pass's two-electron
/// term.
struct Found {
    given_back: bool,
    runs: Vec<Range<usize>>,
    jx: Vec<f64>,
    kx: Vec<f64>,
    gradient: Vec<f64>,
}

/// The plan of `job` on GPU 0 at `case`'s occupied orbitals, the manager
/// with room for a run of every atom.
fn run(case: &Case, job: Job) -> Found {
    let n_atom = case.molecule.atoms().len();
    run_on(&[0], case, Given::Occupied, job, (None, n_atom, None))
}

/// The density a plan's derivative J/K is given.
#[derive(Clone, Copy)]
enum Given<'a> {
    /// The occupied orbitals C as one factor, `(C, None)`.
    Occupied,
    /// C as both factors, `(C, Some(C))`.
    OccupiedTwice,
    /// The case's general density's two factors.
    Factors,
    /// These factors, `(L, R, k)`.
    Pair(&'a [f64], Option<&'a [f64]>, usize),
}

/// The plan of `job` on a GPU on each device of `devices` at `case`'s
/// density `given`, at `[eri] mem_per_gpu` with room for a run of
/// `least_atoms` atoms at blocks of `least_block` columns a factor.
fn run_on(
    devices: &[i32],
    case: &Case,
    given: Given<'_>,
    job: Job,
    (mem_per_gpu, least_atoms, least_block): (Option<u64>, usize, Option<usize>),
) -> Found {
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(&case.molecule)
        .unwrap();
    let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
        .unwrap()
        .primitive_normalized()
        .place(&case.molecule)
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
    let (n_occ, c, r) = match given {
        Given::Occupied => (case.n_occ, case.c.clone(), None),
        Given::OccupiedTwice => (case.n_occ, case.c.clone(), Some(case.c.clone())),
        Given::Factors => {
            let f = case.factors.as_ref().expect("the case's factors");
            (f.k, f.l.clone(), Some(f.r.clone()))
        }
        Given::Pair(l, r, k) => (k, l.to_vec(), r.map(<[f64]>::to_vec)),
    };
    let caps = Caps::read(devices, &vec![None; devices.len()], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(devices),
        shared: Shared {
            basis,
            aux: aux.clone(),
            dims,
            metric,
            n_occ,
            c,
            r,
            job,
            mem_per_gpu,
            least_atoms,
            least_block,
        },
        eri: Slot::new(),
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(Probe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let probe = plan.output(Probe);
    let metric = metric_gradient(&aux, &probe.w);
    Found {
        given_back: probe.given_back,
        runs: probe.runs.clone(),
        jx: probe.jx.clone(),
        kx: probe.kx.clone(),
        gradient: (probe.three_center.iter().zip(&metric))
            .map(|(a, b)| a + b)
            .collect(),
    }
}

/// The largest difference of `a` from `b`, and the largest `|b|`.
fn worst(a: &[f64], b: &[f64]) -> (f64, f64) {
    assert!(a.iter().all(|v| v.is_finite()), "not finite");
    let off = a
        .iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    (off, b.iter().fold(0.0_f64, |m, v| m.max(v.abs())))
}

/// Every check of the module's list on `name`.
fn check(name: &str) {
    let case = case(name);
    let n_atom = case.molecule.atoms().len();
    let all = run(&case, Job::Derivative(n_atom));
    let one = run(&case, Job::Derivative(1));
    let gradient = run(&case, Job::Gradient).gradient;
    assert_eq!(
        all.runs,
        std::iter::once(0..n_atom).collect::<Vec<_>>(),
        "every atom in one run"
    );
    let singles: Vec<_> = (0..n_atom).map(|a| a..a + 1).collect();
    assert_eq!(one.runs, singles, "one atom a run");
    let (n, o) = (case.c.len() / case.n_occ, case.n_occ);
    let n2 = n * n;

    for (got, want, what) in [(&all.jx, &case.jx, "J"), (&all.kx, &case.kx, "K")] {
        let (off, largest) = worst(got, want);
        println!("{name}: max |{what}^(x)| = {largest:.3e}, max |{what} − PySCF| = {off:.2e}");
        assert!(largest > 1e-1, "{what}^(x) is not empty");
        assert!(off <= PYSCF_BAR, "{what}^(x) against PySCF: {off:e}");
    }

    let density: Vec<f64> = (0..n2)
        .map(|i| {
            let (m, nn) = (i % n, i / n);
            (0..o)
                .map(|k| 2.0 * case.c[m + n * k] * case.c[nn + n * k])
                .sum()
        })
        .collect();
    let traced: Vec<f64> = (0..gradient.len())
        .map(|x| {
            let (j, k) = (&all.jx[x * n2..][..n2], &all.kx[x * n2..][..n2]);
            (0..n2)
                .map(|i| 0.5 * density[i] * (j[i] - 0.5 * k[i]))
                .sum()
        })
        .collect();
    let (off, largest) = worst(&traced, &gradient);
    println!("{name}: max |g| = {largest:.3e}, max |½ tr(D (J − K/2)) − gradient| = {off:.2e}");
    assert!(largest > 1e-2, "the gradient is not empty");
    assert!(off <= GRADIENT_BAR, "{traced:?} against {gradient:?}");

    for (one, all, what) in [(&one.jx, &all.jx, "J"), (&one.kx, &all.kx, "K")] {
        let (off, largest) = worst(one, all);
        println!(
            "{name}: {what}^(x) one atom a run against one run: {:.2e}",
            off / largest
        );
        assert!(
            off <= RUN_BAR * largest,
            "{what}^(x): {off:e} of {largest:e}"
        );
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn derivative_jk_matches_pyscf_the_gradient_and_itself_on_a_skew_water() {
    check("h2o");
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn derivative_jk_matches_pyscf_the_gradient_and_itself_on_a_skew_formaldehyde() {
    check("h2co");
}

/// The derivative J/K on a GPU on each of `devices` against the same plan
/// on one GPU, on the skew water, within 1e-10 of each stack's largest
/// element, at each placement `placed` takes by name: streamed, every row
/// resident, and at the narrowest; and at the general density's two
/// factors, streamed, at the narrowest and in column blocks.
fn across_gpus_against_one(devices: &[i32], placed: impl Fn(&str) -> bool) {
    let case = case("h2o");
    let n_atom = case.molecule.atoms().len();
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(&case.molecule)
        .unwrap();
    let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
        .unwrap()
        .primitive_normalized()
        .place(&case.molecule)
        .unwrap();
    // The least limit that holds a run of one atom: a J/K width of a few
    // rows, and the run's own least.
    let dims = EriDims::count(&basis, Some(&aux));
    let one_atom = EriManager::jk_derivative_least(&dims, &aux, case.n_occ, 1).0 as u64;
    let least = EriManager::least_mem_per_gpu(&dims, 1, 2).max(one_atom);
    // At the general density's two factors, the narrowest's least is 2 k
    // columns'.
    let k = case.factors.as_ref().expect("the water's factors").k;
    let two_atom = EriManager::jk_derivative_least(&dims, &aux, 2 * k, 1).0 as u64;
    let least_two = EriManager::least_mem_per_gpu(&dims, 1, 2).max(two_atom);
    // And a limit that holds a run of one atom at a block of columns alone.
    let blocks = column_blocks(&dims, &aux, k, true);
    for (what, given, job, plan) in [
        (
            "streamed",
            Given::Occupied,
            Job::Derivative(n_atom),
            (None, n_atom, None),
        ),
        (
            "every row resident",
            Given::Occupied,
            Job::Resident(n_atom),
            (None, n_atom, None),
        ),
        (
            "narrowest",
            Given::Occupied,
            Job::Derivative(n_atom),
            (Some(least), 1, None),
        ),
        (
            "two factors, streamed",
            Given::Factors,
            Job::Derivative(n_atom),
            (None, n_atom, None),
        ),
        (
            "two factors, narrowest",
            Given::Factors,
            Job::Derivative(n_atom),
            (Some(least_two), 1, None),
        ),
        (
            "two factors, column blocks",
            Given::Factors,
            Job::Derivative(n_atom),
            (Some(blocks.0), 1, Some(blocks.1)),
        ),
    ]
    .into_iter()
    .filter(|(what, ..)| placed(what))
    {
        let one = run_on(&[0], &case, given, job, plan);
        let many = run_on(devices, &case, given, job, plan);
        assert_eq!(many.runs, one.runs, "{what}: the runs cut alike");
        if matches!(job, Job::Resident(_)) {
            assert!(many.given_back, "{what}: B's host copy is given back");
        }
        for (got, want, stack) in [(&many.jx, &one.jx, "J"), (&many.kx, &one.kx, "K")] {
            let (off, largest) = worst(got, want);
            println!(
                "{what}, {stack}^(x) on {devices:?} ({} runs): max |against one GPU| = {off:.2e} \
                 of {largest:.3e}, {:.2e}",
                many.runs.len(),
                off / largest
            );
            assert!(largest > 1e-1, "{what}: {stack}^(x) is not empty");
            assert!(
                off <= GPUS_BAR * largest,
                "{what}: {stack}^(x) {off:e} of {largest:e}"
            );
        }
    }
}

/// The placements [`two_gpus_of_one_card_give_one_gpus_derivative_jk`]
/// takes, a run of one atom each, so the runs are dealt to the GPUs: one
/// factor and two at the narrowest. Column blocks, a run of one atom too,
/// cost as much as the rest together, and
/// [`derivative_jk_in_column_blocks_matches_the_columns_whole`] holds them
/// on one GPU.
const DEALT: [&str; 2] = ["narrowest", "two factors, narrowest"];

/// Two logical GPUs of one card against one GPU, at the placements whose
/// runs are dealt to them ([`DEALT`]).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_gpus_of_one_card_give_one_gpus_derivative_jk() {
    across_gpus_against_one(&[0, 0], |what| DEALT.contains(&what));
}

/// The same at the other placements: streamed, every row resident, the
/// two factors streamed and in column blocks. Slow (`docs/testing.md`,
/// "Slow cases"): eight plans, the column blocks' half the time.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_gpus_of_one_card_give_one_gpus_derivative_jk_at_every_other_placement() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    across_gpus_against_one(&[0, 0], |what| !DEALT.contains(&what));
}

/// And two devices, at every placement.
#[test]
#[ignore = "tier 5: needs two GPUs"]
fn tier5_two_devices_give_one_gpus_derivative_jk() {
    across_gpus_against_one(&[0, 1], |_| true);
}

/// The two-factor case's bar: the fit's solves carry ε through κ(L) along
/// sums of `n_aux n_ao` terms, of the largest element.
fn factors_bar(f: &Factors) -> f64 {
    let n = (f.l.len() / f.k) as f64;
    f.n_aux as f64 * n * f64::EPSILON * f.kappa_l
}

/// The derivative J/K at the SCF's density as two factors against one, at
/// a general symmetric density's two factors against the dense reference,
/// and a call a batch of atoms with one scratch against one call: the
/// module's "Two factors".
#[test]
#[ignore = "tier 4: needs a GPU"]
fn derivative_jk_at_two_factors_matches_one_factor_the_reference_and_itself() {
    let case = case("h2o");
    let n_atom = case.molecule.atoms().len();
    let all = |given| {
        run_on(
            &[0],
            &case,
            given,
            Job::Derivative(n_atom),
            (None, n_atom, None),
        )
    };
    let one = all(Given::Occupied);
    let twice = all(Given::OccupiedTwice);
    for (got, want, what) in [(&twice.jx, &one.jx, "J"), (&twice.kx, &one.kx, "K")] {
        let (off, largest) = worst(got, want);
        println!(
            "{what}^(x) at (C, C) against (C, None): {off:.2e} of {largest:.3e}, {:.2e}",
            off / largest
        );
        assert!(largest > 1e-1, "{what}^(x) is not empty");
        assert!(
            off <= GPUS_BAR * largest,
            "{what}^(x): {off:e} of {largest:e}"
        );
    }

    let f = case.factors.as_ref().expect("the water's factors");
    let general = all(Given::Factors);
    let fock =
        |j: &[f64], k: &[f64]| -> Vec<f64> { j.iter().zip(k).map(|(j, k)| j - 0.5 * k).collect() };
    let bar = factors_bar(f);
    let (off, largest) = worst(&fock(&general.jx, &general.kx), &fock(&f.jx, &f.kx));
    println!(
        "J^(x) − ½ K^(x) at the general density against the reference: {off:.2e} of \
         {largest:.3e}, {:.2e} (bar {bar:.2e})",
        off / largest
    );
    assert!(largest > 1e-1, "J^(x) − ½ K^(x) is not empty");
    assert!(off <= bar * largest, "{off:e} of {largest:e}");

    let batches = run_on(
        &[0],
        &case,
        Given::Factors,
        Job::Batches,
        (None, n_atom, None),
    );
    let singles: Vec<_> = (0..n_atom).map(|a| a..a + 1).collect();
    assert_eq!(batches.runs, singles, "a call an atom");
    for (got, want, what) in [
        (&batches.jx, &general.jx, "J"),
        (&batches.kx, &general.kx, "K"),
    ] {
        let (off, largest) = worst(got, want);
        println!(
            "{what}^(x) a call an atom against one call: {:.2e}",
            off / largest
        );
        assert!(
            off <= RUN_BAR * largest,
            "{what}^(x): {off:e} of {largest:e}"
        );
    }
}

/// The bar of the factors' columns in blocks against them whole, relative
/// to each stack's largest element.
const BLOCKS_BAR: f64 = 1e-10;

/// The least `[eri] mem_per_gpu` that holds a run of one atom at a block
/// of columns narrower than the factors' `k` (`two`: two factors), and
/// that block's columns a factor: the narrowest block whose run's least is
/// at least the J/K pass's least limit, so the ERI buffer is that run's
/// least and holds no wider block. At least two blocks, the last ragged
/// where `k` allows it.
fn column_blocks(dims: &EriDims, aux: &BasisSet, k: usize, two: bool) -> (u64, usize) {
    let in_all = |b: usize| if two { 2 * b } else { b };
    let floor = EriManager::least_mem_per_gpu(dims, 1, 2);
    let least = |b: usize| EriManager::jk_derivative_least(dims, aux, in_all(b), 1).0 as u64;
    let b = (1..k)
        .filter(|&b| !k.is_multiple_of(b) || k < 3)
        .find(|&b| least(b) >= floor)
        .expect("a block narrower than k whose run's least is past the floor");
    (least(b), b)
}

/// The derivative J/K with the factors' columns taken in blocks against
/// them whole, one atom a run in both, within [`BLOCKS_BAR`] of each
/// stack's largest element: at the occupied orbitals as one factor and at
/// the water's general density's two factors. The ERI buffer is the least
/// that holds a run of one atom at the block ([`column_blocks`]), so the
/// call cannot take the columns whole. K's sums over the columns are cut
/// into blocks and added block by block, each block's pairs fitted by its
/// own trsm, J's and G's terms in the first: the same terms in another
/// order, `√N ε` of the largest element apart.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn derivative_jk_in_column_blocks_matches_the_columns_whole() {
    let case = case("h2o");
    let n_atom = case.molecule.atoms().len();
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(&case.molecule)
        .unwrap();
    let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
        .unwrap()
        .primitive_normalized()
        .place(&case.molecule)
        .unwrap();
    let dims = EriDims::count(&basis, Some(&aux));
    let k_two = case.factors.as_ref().expect("the water's factors").k;
    for (what, given, k, two) in [
        ("one factor", Given::Occupied, case.n_occ, false),
        ("two factors", Given::Factors, k_two, true),
    ] {
        let (limit, b) = column_blocks(&dims, &aux, k, two);
        let whole = run_on(&[0], &case, given, Job::Derivative(1), (None, n_atom, None));
        let blocked = run_on(
            &[0],
            &case,
            given,
            Job::Derivative(n_atom),
            (Some(limit), 1, Some(b)),
        );
        let singles: Vec<_> = (0..n_atom).map(|a| a..a + 1).collect();
        assert_eq!(blocked.runs, singles, "{what}: one atom a run");
        for (got, want, stack) in [(&blocked.jx, &whole.jx, "J"), (&blocked.kx, &whole.kx, "K")] {
            let (off, largest) = worst(got, want);
            println!(
                "{what}, {stack}^(x) at {} blocks of {b} of {k} columns: {off:.2e} of \
                 {largest:.3e}, {:.2e}",
                k.div_ceil(b),
                off / largest
            );
            assert!(largest > 1e-1, "{what}: {stack}^(x) is not empty");
            assert!(
                off <= BLOCKS_BAR * largest,
                "{what}: {stack}^(x) {off:e} of {largest:e}"
            );
        }
    }
}

/// The bar of the stacked pair's call against the polarization of
/// one-factor calls, relative to the polarization's scale
/// `(|G[X₊]| + |G[X₋]|) / 4`: each call's rounding is about `1e-11` of its
/// largest element (two factors against one, [`GPUS_BAR`]), and the
/// polarization's difference carries both calls' to that scale.
const POLARIZATION_BAR: f64 = 1e-10;

/// A non-symmetric pair `(X, X̃)` as its symmetric part, the
/// [`EriManager::jk_derivative`] doc's recipe: the call at `L = ½ [X₊ X₋]`,
/// `R = ½ [X₊ −X₋]`, `X± = X ± X̃` (so `D = 2 L Rᵀ = X X̃ᵀ + X̃ Xᵀ`) against
/// the polarization `¼ (G[X₊] − G[X₋])` of the one-factor calls
/// `G[P] = G^x[2 P Pᵀ]`, within [`POLARIZATION_BAR`]: the module's
/// "Polarization". On the skew water's occupied orbitals X, X̃ a seeded
/// perturbation of them whose `X X̃ᵀ` is far from symmetric.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn derivative_jk_at_a_non_symmetric_pairs_stacked_factors_matches_its_polarization() {
    let case = case("h2o");
    let n_atom = case.molecule.atoms().len();
    let o = case.n_occ;
    let n = case.c.len() / o;
    let x = &case.c;
    let xt: Vec<f64> = (0..n * o)
        .map(|i| {
            let (m, j) = ((i % n) as f64, (i / n) as f64);
            0.7 * x[i] * (1.3 * m + 2.1 * j).cos() + 0.2 * (0.7 * m - 1.9 * j + 0.4).sin()
        })
        .collect();
    let plus: Vec<f64> = x.iter().zip(&xt).map(|(a, b)| a + b).collect();
    let minus: Vec<f64> = x.iter().zip(&xt).map(|(a, b)| a - b).collect();
    let all = |given| {
        run_on(
            &[0],
            &case,
            given,
            Job::Derivative(n_atom),
            (None, n_atom, None),
        )
    };
    let p = all(Given::Pair(&plus, None, o));
    let m = all(Given::Pair(&minus, None, o));
    let scaled = |v: &[f64], by: f64| -> Vec<f64> { v.iter().map(|v| by * v).collect() };
    let l = [scaled(&plus, 0.5), scaled(&minus, 0.5)].concat();
    let r = [scaled(&plus, 0.5), scaled(&minus, -0.5)].concat();
    let stacked = all(Given::Pair(&l, Some(&r), 2 * o));
    for (got, (a, b), stack) in [
        (&stacked.jx, (&p.jx, &m.jx), "J"),
        (&stacked.kx, (&p.kx, &m.kx), "K"),
    ] {
        let want: Vec<f64> = a
            .iter()
            .zip(b.iter())
            .map(|(a, b)| 0.25 * (a - b))
            .collect();
        let scale = (worst(a, a).1 + worst(b, b).1) / 4.0;
        let (off, largest) = worst(got, &want);
        println!(
            "{stack}^(x) at the stacked pair against the polarization: {off:.2e} of \
             {largest:.3e}, scale {scale:.3e}, {:.2e}",
            off / scale
        );
        assert!(largest > 1e-1, "{stack}^(x) is not empty");
        assert!(
            off <= POLARIZATION_BAR * scale,
            "{stack}^(x): {off:e} of {scale:e}"
        );
    }
}

//! What `fb-mp2`'s cases over a real manager share
//! (`mp2_density_device.rs`, `mp2_device.rs`): this crate's committed
//! data ([`data`], [`committed`], [`reference_case`]), a reference case's
//! system at its committed orbitals ([`System`]), and a plan of two steps
//! over it ([`Run`]): [`EriS`], which builds the manager's B from the
//! host's metric, unscreened, as the run that wrote the orbitals, and the
//! file's own probe, which reads it. Every probe holds the committed C to
//! the tree first ([`guard`], [`check_guard`]): one J/K call at its
//! density and, with the host's H and S, `max |F C − S C ε|` under
//! [`ROOTHAAN_BAR`], the generator's own check (the SCF's commutator of
//! 1e-10 times about `‖C⁻¹‖ < 1e2`).
//!
//! NaN-filled: the ledger fills every buffer and tenant with NaN bytes.

#![expect(
    dead_code,
    reason = "each test binary uses its own part of the shared helpers"
)]
#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plan and host arrays; it reads its results back, the harness waits"
)]

use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::dense::matmul;
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::{triangle_len, unpack_lower};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View, WriteScratch,
};
use fb_integrals::df_eri::{Bases, Density, EriDims, EriManager, JkSum};
use serde_json::Value;

/// The staleness guard's bar on `max |F C − S C ε|`.
pub(crate) const ROOTHAAN_BAR: f64 = 1e-8;
/// The command that writes the committed orbitals and z again.
pub(crate) const REGENERATE: &str = "CUDA_VISIBLE_DEVICES=<k> OMP_NUM_THREADS=6 uv run --frozen --group \
                              tools python mp2/gpu/tests/data/mp2_density_reference.py";
/// Where a probe's single-GPU work runs.
pub(crate) const GPU0: usize = 0;

/// This crate's test data.
pub(crate) fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

/// The case `name` of the reference document `file` of this crate's data.
pub(crate) fn reference_case(file: &str, name: &str) -> Value {
    let text = std::fs::read_to_string(data(file)).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    all["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no case {name} in {file}"))
        .clone()
}

/// `shape`'s doubles of the committed `name`, failing with the generator's
/// command.
pub(crate) fn committed(name: &str, shape: &[usize]) -> Vec<f64> {
    let mut out = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_into(&data(name), shape, &mut out)
        .unwrap_or_else(|e| panic!("{e}; write it again with {REGENERATE}"));
    out
}

/// A packed lower triangle `n (n + 1) / 2` as the full `n × n`.
pub(crate) fn unpack(n: usize, packed: &[f64]) -> Vec<f64> {
    let mut full = vec![0.0; n * n];
    full[..triangle_len(n)].copy_from_slice(&packed[..triangle_len(n)]);
    unpack_lower(n, &mut full);
    full
}

/// The molecule of `case`, bohr.
pub(crate) fn molecule(case: &Value) -> Molecule {
    let atoms = case["atoms"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| {
            let at: Vec<f64> = a["coord"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            Atom {
                position: Double3 {
                    x: at[0],
                    y: at[1],
                    z: at[2],
                },
                element: Element::from_symbol(a["symbol"].as_str().unwrap()),
            }
        })
        .collect();
    Molecule::new(atoms, case["charge"].as_i64().unwrap() as i32, 1)
}

/// The `i ≥ j` elements of a pair-energy buffer, `n_occ × n_occ × 2`,
/// the ones a phase writes.
pub(crate) fn lower_pairs(pairs: &[f64], a: usize) -> Vec<f64> {
    let mut out = Vec::new();
    for spin in [0, a * a] {
        for j in 0..a {
            for i in j..a {
                out.push(pairs[spin + i + a * j]);
            }
        }
    }
    out
}

/// A reference case's system at its committed orbitals: the two sets
/// placed, the host's metric, core Hamiltonian and overlap, and C and ε.
pub(crate) struct System {
    pub basis: BasisSet,
    pub aux: BasisSet,
    pub dims: EriDims,
    /// The metric (P|Q), square, column-major.
    pub metric: Vec<f64>,
    /// The committed C, `n × n` column-major, and ε.
    pub c: Vec<f64>,
    pub eps: Vec<f64>,
    /// The host's core Hamiltonian and overlap, `n × n` column-major.
    pub h: Vec<f64>,
    pub s: Vec<f64>,
    /// The frozen and the occupied orbitals.
    pub frozen: usize,
    pub o: usize,
}

impl System {
    /// `case`'s system, its sets, charge and frozen count the case's, at
    /// the committed `c` and `epsilon` arrays, its aux functions held to
    /// the case's `naux`.
    pub(crate) fn new(case: &Value, c: &str, epsilon: &str) -> Self {
        let name = case["name"].as_str().unwrap();
        let m = molecule(case);
        let place = |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&m).unwrap();
        let basis = place(fb_io::basis::resolve_basis(case["basis"].as_str().unwrap()).unwrap());
        let aux =
            place(fb_io::basis::resolve_aux_basis(case["aux_basis"].as_str().unwrap()).unwrap());
        let dims = EriDims::count(&basis, Some(&aux));
        let (n, q) = (dims.n_ao, dims.n_aux);
        assert_eq!(q as u64, case["naux"].as_u64().unwrap(), "{name}: naux");
        let metric = unpack(q, &fb_integrals_host::df_metric::metric(&aux));
        let charges = fb_integrals_host::v_potential_en::point_charges(&m);
        let t = fb_integrals_host::t_kinetic::kinetic(&basis);
        let v = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
        let h = unpack(n, &t.iter().zip(&v).map(|(t, v)| t + v).collect::<Vec<_>>());
        let s = unpack(n, &fb_integrals_host::s_overlap::overlap(&basis));
        Self {
            c: committed(c, &[n, n]),
            eps: committed(epsilon, &[n]),
            o: (m.electron_count() / 2) as usize,
            frozen: case["frozen"].as_u64().unwrap() as usize,
            basis,
            aux,
            dims,
            metric,
            h,
            s,
        }
    }

    /// `(n_ao, n_aux, frozen, n_act, n_vir)`.
    pub(crate) fn counts(&self) -> (usize, usize, usize, usize, usize) {
        let n = self.dims.n_ao;
        (
            n,
            self.dims.n_aux,
            self.frozen,
            self.o - self.frozen,
            n - self.o,
        )
    }
}

/// What every step of a plan reads: the system, the manager's limit and
/// the least of the plan's later calls, and the file's own inputs `X`.
pub(crate) struct Shared<X> {
    pub system: System,
    /// `[eri] mem_per_gpu`, unset the default.
    pub eri_limit: Option<u64>,
    /// The `(device, pinned)` bytes the plan's later manager calls need at
    /// their least.
    pub eri_least: (usize, usize),
    pub own: X,
}

impl<X> Deref for Shared<X> {
    type Target = System;
    fn deref(&self) -> &System {
        &self.system
    }
}

/// The bus of a plan of [`EriS`] and a probe whose `Output` is `P`.
pub(crate) struct Run<X, P> {
    ledger: Ledger,
    locks: Locks,
    shared: Shared<X>,
    eri: Slot<Eri>,
    probe: Slot<P>,
}

impl<X, P> Run<X, P> {
    /// The probe's slot, for its `Step::slot`.
    pub(crate) fn probe(&self) -> &Slot<P> {
        &self.probe
    }
}

impl<X: Send + Sync + 'static, P: Send + Sync + 'static> Bus for Run<X, P> {
    type Shared = Shared<X>;
    fn shared(&self) -> &Shared<X> {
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
pub(crate) struct Eri {
    pub manager: EriManager,
    metric: Vec<DeviceBuf<f64>>,
    staging: Option<PinnedBuf<f64>>,
}

/// The manager's lock and every GPU's.
pub(crate) fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
}

/// The step that builds the manager's B over every GPU.
#[derive(Clone, Copy)]
pub(crate) struct EriS;

impl<X: Send + Sync + 'static, P: Send + Sync + 'static> Step<Run<X, P>> for EriS {
    const NAME: &'static str = "eri";
    const STREAMS: usize = 2;
    type Output = Eri;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run<X, P>) -> &Slot<Eri> {
        &bus.eri
    }

    fn placement(_: &Shared<X>) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared<X>, budget: &Budget<'_>) -> Result<Eri> {
        let q = s.dims.n_aux;
        // Unscreened, as the run that wrote the orbitals.
        let manager = EriManager::new(
            &s.dims,
            1,
            2,
            s.eri_limit,
            (0.0, false, false),
            s.eri_least,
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
        view: &View<'_, Run<X, P>, Self>,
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
            Bases::new(&s.basis, &s.aux),
            &out.metric,
            held,
            streams,
            scratch,
        )
    }
    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<X, P>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", <Self as Step<Run<X, P>>>::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run<X, P>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The staleness guard's measure: C uploaded through `staging` into `c`
/// on gpu0, G of its occupied density by one J/K call into `g`, and
/// `max |F C − S C ε|`, `F = H + G`; the staging comes home.
pub(crate) fn guard(
    manager: &EriManager,
    s: &System,
    held: &mut Held<'_>,
    (c, g): (&mut DeviceBuf<f64>, &mut DeviceBuf<f64>),
    mut staging: PinnedBuf<f64>,
) -> Result<(f64, PinnedBuf<f64>)> {
    let (n, o) = (s.dims.n_ao, s.o);
    staging.copy_from_slice(&s.c);
    staging = held.gpu(GPU0).stream().upload(c, staging)?.sync()?;
    manager.build_jk(
        &s.dims,
        &s.basis,
        held,
        (&[Density::Occupied(part(c, 0, n * o), o)], false),
        &mut [JkSum {
            j: &[1.0],
            k: &[-0.5],
            into: part_mut(g, 0, n * n),
        }],
    )?;
    staging = held.gpu(GPU0).stream().download(staging, g)?.sync()?;
    let f: Vec<f64> = s.h.iter().zip(&staging[..]).map(|(h, g)| h + g).collect();
    let fc = matmul(&f, &s.c, n, n, n);
    let sc = matmul(&s.s, &s.c, n, n, n);
    let roothaan = (0..n * n)
        .map(|at| (fc[at] - sc[at] * s.eps[at / n]).abs())
        .fold(0.0, f64::max);
    Ok((roothaan, staging))
}

/// The guard's measure of case `name` held to [`ROOTHAAN_BAR`].
pub(crate) fn check_guard(name: &str, roothaan: f64) {
    println!("{name}: max |F C - S C eps| {roothaan:.3e} at the committed orbitals");
    assert!(
        roothaan <= ROOTHAAN_BAR,
        "{name}: the committed orbitals are stale against the tree: max |F C - S C eps| \
         {roothaan:e}; write them again with {REGENERATE}"
    );
}

/// The plan of [`EriS`] and `probe` over `shared` on `devices` logical
/// GPUs of card 0, budgeted and run.
pub(crate) fn ran<X, P, S>(shared: Shared<X>, devices: usize, probe: S) -> Plan<Run<X, P>>
where
    X: Send + Sync + 'static,
    P: Send + Sync + 'static,
    S: Step<Run<X, P>, Output = P>,
{
    planned(shared, &vec![0; devices], probe, Backing::Real)
}

/// The plan of [`EriS`] and `probe` over `shared` on the devices
/// `physical`, one logical GPU each, budgeted under `backing` and, on a
/// real one, run: a dry plan reads what the budget sized and runs nothing.
pub(crate) fn planned<X, P, S>(
    shared: Shared<X>,
    physical: &[i32],
    probe: S,
    backing: Backing,
) -> Plan<Run<X, P>>
where
    X: Send + Sync + 'static,
    P: Send + Sync + 'static,
    S: Step<Run<X, P>, Output = P>,
{
    fb_mp2::check_library().unwrap();
    let devices = physical.len();
    // Not fb_core_gpu::testing::ledger: a dry backing, and every buffer NaN-filled.
    let caps = Caps::read(physical, &vec![None; devices], None, backing).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, backing, physical.to_vec(), true),
        locks: Locks::new(physical),
        shared,
        eri: Slot::new(),
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(probe);
    let plan = dag.build(bus).expect("the graph builds");
    let executor = Executor::new(2);
    plan.budget(&executor).expect("the plan budgets");
    if backing == Backing::Real {
        plan.execute(&executor).expect("the probe runs");
    }
    plan
}

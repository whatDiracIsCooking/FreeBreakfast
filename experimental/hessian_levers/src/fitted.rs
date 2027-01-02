//! B built afresh over a reference: the step a prototype's bus takes, and
//! the tensor on the host.

use std::sync::Arc;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::DeviceSlice;
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View, WriteScratch,
};
use fb_integrals::df_eri::{Bases, EriDims, EriManager, pair_columns};

use crate::Reference;
use crate::reference::full;

/// What the manager is built from: the placed bases, their counts and
/// (P|Q).
pub struct Fit {
    pub basis: BasisSet,
    pub aux: BasisSet,
    pub dims: EriDims,
    /// (P|Q), `n_aux × n_aux`.
    pub metric: Vec<f64>,
}

impl Fit {
    /// `reference`'s.
    #[must_use]
    pub fn new(reference: &Reference) -> Fit {
        let (basis, aux) = (reference.basis.clone(), reference.aux.clone());
        let dims = EriDims::count(&basis, Some(&aux));
        let metric = full(dims.n_aux, fb_integrals_host::df_metric::metric(&aux));
        Fit {
            basis,
            aux,
            dims,
            metric,
        }
    }
}

/// What a bus asks of its manager: [`EriManager::new`]'s arguments.
#[derive(Clone, Copy, Debug)]
pub struct EriPlan {
    /// The densities a J/K pass is sized for.
    pub densities: usize,
    /// The depth of the build's and a pass's ring, 1 or 2.
    pub ring: usize,
    /// `[eri] mem_per_gpu`: unset, every row of B the card then holds is
    /// resident, and [`EriManager::b`] is `None`.
    pub mem_per_gpu: Option<u64>,
    pub schwarz_threshold: f64,
    pub fp32_copy: bool,
    /// Every row of B on the host whatever is resident, so
    /// [`EriManager::b`] is never `None`.
    pub whole: bool,
}

impl Default for EriPlan {
    fn default() -> EriPlan {
        EriPlan {
            densities: 1,
            ring: 2,
            mem_per_gpu: None,
            schwarz_threshold: 0.0,
            fp32_copy: false,
            whole: false,
        }
    }
}

/// A bus [`EriStep`] runs on.
pub trait EriBus: Bus {
    fn fit(shared: &Self::Shared) -> &Fit;
    fn eri(&self) -> &Slot<Eri>;
    fn eri_plan(_: &Self::Shared) -> EriPlan {
        EriPlan::default()
    }
}

/// The manager, and the metric it is built from.
pub struct Eri {
    pub manager: EriManager,
    metric: Vec<DeviceBuf<f64>>,
    staging: Option<PinnedBuf<f64>>,
}

/// `buf`, refused when it is short: past its cap the ledger hands out
/// empty buffers with no error of their own.
///
/// # Errors
/// `Allocation`, naming `what`.
pub fn checked<B: DeviceSlice<f64>>(what: &str, buf: B, len: usize) -> Result<B> {
    if buf.len() < len {
        return Err(Error::allocation(format!(
            "{what}: {} doubles of {len}: past the ledger's cap",
            buf.len()
        )));
    }
    Ok(buf)
}

/// `eri`: the manager's B on every GPU of the bus
/// (`experimental/zvector_solves/src/lib.rs`'s `EriS` at 938d3d80a, over
/// any bus). Its reader states what it calls by
/// `Demands::bytes(EriStep, …)`, as a reader of `fb-steps`' does.
#[derive(Clone, Copy)]
pub struct EriStep;

impl<B: EriBus> Step<B> for EriStep {
    const NAME: &'static str = "eri";
    const STREAMS: usize = 2;
    type Output = Eri;
    type Reads = ();
    type Request = ();

    fn slot(bus: &B) -> &Slot<Eri> {
        bus.eri()
    }

    fn placement(_: &B::Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &B::Shared, budget: &Budget<'_>) -> Result<Eri> {
        let (fit, plan) = (B::fit(s), B::eri_plan(s));
        let len = fit.metric.len();
        let demand = budget.demand();
        let manager = EriManager::new(
            &fit.dims,
            plan.densities,
            plan.ring,
            plan.mem_per_gpu,
            (plan.schwarz_threshold, plan.fp32_copy, plan.whole),
            (demand.device, demand.pinned),
            budget,
        );
        budget.locks(
            std::iter::once(LockId::Manager(ManagerId::Eri))
                .chain((0..budget.gpus()).map(LockId::Gpu)),
        );
        let metric = (0..budget.gpus())
            .map(|g| checked("the metric", budget.device(g, len), len))
            .collect::<Result<_>>()?;
        let staging = budget.pinned(0, len);
        if staging.len() < len {
            return Err(Error::allocation("the metric's staging: past the cap"));
        }
        Ok(Eri {
            manager,
            metric,
            staging: Some(staging),
        })
    }

    fn compute(
        out: &mut Eri,
        view: &View<'_, B, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let fit = B::fit(view.shared());
        let mut staging = out.staging.take().expect("the staging is home");
        staging.copy_from_slice(&fit.metric);
        for (g, metric) in out.metric.iter_mut().enumerate() {
            staging = held.gpu(g).stream().upload(metric, staging)?.sync()?;
        }
        out.staging = Some(staging);
        out.manager.build(
            &fit.dims,
            Bases::new(&fit.basis, &fit.aux),
            &out.metric,
            held,
            streams,
            scratch,
        )
    }

    fn load(
        _: &mut Eri,
        _: &View<'_, B, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("a prototype's bus loads no step")
    }

    fn write(
        _: &Eri,
        _: &View<'_, B, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// [`fitted`]'s bus: the manager alone.
struct Alone {
    ledger: Ledger,
    locks: Locks,
    fit: Arc<Fit>,
    eri: Slot<Eri>,
}

impl Bus for Alone {
    type Shared = Arc<Fit>;
    fn shared(&self) -> &Arc<Fit> {
        &self.fit
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

impl EriBus for Alone {
    fn fit(shared: &Arc<Fit>) -> &Fit {
        shared
    }
    fn eri(&self) -> &Slot<Eri> {
        &self.eri
    }
    fn eri_plan(_: &Arc<Fit>) -> EriPlan {
        EriPlan {
            whole: true,
            ..EriPlan::default()
        }
    }
}

/// B on the host, built on the first card in a ledger of its own that is
/// gone when this returns: `n_aux` rows of the pair columns
/// (`fb_integrals::df_eri::pair_columns`), a row contiguous, unscreened.
///
/// # Errors
/// The caps', the plan's budget and its execution.
pub fn fitted(fit: &Arc<Fit>) -> Result<Vec<f64>> {
    fb_core_gpu::check_library().map_err(Error::config)?;
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real)?;
    let bus = Arc::new(Alone {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        fit: Arc::clone(fit),
        eri: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriStep);
    let plan: Plan<Alone> = dag.build(bus)?;
    let executor = Executor::new(2);
    plan.budget(&executor)?;
    plan.execute(&executor)?;
    let eri = plan.output(EriStep);
    let b = (eri.manager.b()).ok_or_else(|| Error::numerical("B is not whole on the host"))?;
    Ok(b.to_vec())
}

/// B^Q_pq for p over `left`'s columns and q over `right`'s, each `n_ao` by
/// its columns column-major, at `(Q n_left + p) n_right + q`, from
/// [`fitted`]'s `b`. Plain host loops, `n_aux n_ao² n_left`: a check's, on
/// a small molecule.
#[must_use]
pub fn mo_block(fit: &Fit, b: &[f64], left: &[f64], right: &[f64]) -> Vec<f64> {
    let (n, q) = (fit.dims.n_ao, fit.dims.n_aux);
    let (l, r) = (left.len() / n, right.len() / n);
    let columns = b.len() / q;
    let mut pairs = vec![(0, 0); columns];
    pair_columns(&fit.dims, &fit.basis, |column, m, k, _| {
        pairs[column] = (m as usize, k as usize);
    });
    let mut out = vec![0.0; q * l * r];
    let mut square = vec![0.0; n * n];
    let mut half = vec![0.0; n];
    for (row, into) in b.chunks(columns).zip(out.chunks_mut((l * r).max(1))) {
        for (&(m, k), v) in pairs.iter().zip(row) {
            square[m * n + k] = *v;
            square[k * n + m] = *v;
        }
        for (p, c) in left.chunks(n).enumerate() {
            half.fill(0.0);
            for (x, line) in c.iter().zip(square.chunks(n)) {
                for (h, v) in half.iter_mut().zip(line) {
                    *h += x * v;
                }
            }
            for (q, c) in right.chunks(n).enumerate() {
                into[p * r + q] = half.iter().zip(c).map(|(x, y)| x * y).sum();
            }
        }
    }
    out
}

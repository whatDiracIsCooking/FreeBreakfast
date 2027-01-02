//! The step that runs today's cross terms, by `EriManager::hessian`, and
//! every variant of [`walk::cross_terms`] over one plan's L, M¹, C and
//! fitted pairs.

use std::sync::Arc;
use std::time::Instant;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, Span,
};
use fb_core_gpu::device::{DeviceSlice, LEFT, LOWER, NON_UNIT, OP_N, OP_T, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, ScopeTime, Slot, Step, StepStreams,
    View, WriteScratch,
};
use fb_hessian_levers::{Eri, EriBus, EriPlan, EriStep, Fit, checked};
use fb_integrals::df_eri::{
    Bases, CrossSide, EriManager, HessianInto, Past, ResidentScratch, Store,
};
use fb_recipes::CHOLESKY_TILE;

use crate::block::{self, Atom, RecordSpans, Records};
use crate::walk::{self, Ends, Home, Inputs, Meter, Regions, Sizes, Variant};

/// What one plan runs.
pub struct Case {
    pub fit: Arc<Fit>,
    /// C_o, `n_ao × n_occ` column-major.
    pub c: Vec<f64>,
    /// The fitted pairs; none forms them from B.
    pub store: Option<Arc<Vec<f64>>>,
    /// The columns a batch today's ERI buffer is sized for.
    pub today: usize,
    /// `[eri] mem_per_gpu` of that buffer's own size, so it holds no more.
    pub tight: bool,
    pub variants: Vec<Variant>,
}

/// `[eri] schwarz_threshold`'s default.
const SCREEN: f64 = 1e-12;

/// The ledger's device cap. The default leaves 4 GiB of the card free, and
/// gly5's plan holds today's buffer and the variants' side by side.
const DEVICE_CAP: u64 = 7 << 30;

impl Case {
    fn occupied(&self) -> usize {
        self.c.len() / self.fit.dims.n_ao
    }

    fn sizes(&self) -> Sizes {
        let d = &self.fit.dims;
        let atoms = block::atoms(&self.fit.aux);
        Sizes {
            n: d.n_ao,
            q: d.n_aux,
            o: self.occupied(),
            n_atom: atoms.len(),
            nb: atoms.iter().map(|a| a.funcs.len()).max().unwrap_or(0),
            // A launch is at most its cells and four targets; its cells at
            // most every pair against an atom's shells of one momentum.
            cells: 7 * self.most_cells(&atoms),
        }
    }

    fn most_cells(&self, atoms: &[Atom]) -> usize {
        let target = fb_integrals_sys::FB_THREE_CENTER_DERIVATIVE_CELL_TARGET as usize;
        let pairs = self.fit.dims.classes.iter().map(|c| c.n_pair).max();
        let shells = atoms.iter().map(|a| a.shells.len()).max();
        pairs.unwrap_or(0) * shells.unwrap_or(0) + 4 * target
    }

    /// The most bytes of one block's cells: every pair's and every launch's
    /// splits.
    fn cell_bytes(&self, atoms: &[Atom]) -> usize {
        let target = fb_integrals_sys::FB_THREE_CENTER_DERIVATIVE_CELL_TARGET as usize;
        let shells = atoms.iter().map(|a| a.shells.len()).max().unwrap_or(0);
        let launches = self.fit.dims.classes.len() * 9;
        28 * (self.fit.dims.n_shell_pair * shells + 4 * target * launches) + 64 * launches
    }

    fn least(&self) -> (usize, usize) {
        let (d, o) = (&self.fit.dims, self.occupied());
        let cross = EriManager::hessian_least(d, &self.fit.aux, o, self.today);
        let transform = EriManager::transform_least(d, (o, o));
        (cross.0.max(transform.0), cross.1.max(transform.1))
    }
}

/// A run's two terms and what it took.
#[derive(Clone)]
pub struct Ran {
    pub terms: [Vec<f64>; 2],
    pub seconds: f64,
    pub meter: Meter,
}

/// Today's call.
#[derive(Clone)]
pub struct Today {
    pub terms: [Vec<f64>; 2],
    /// The columns a batch it took.
    pub columns: usize,
    /// Its ERI buffer's least at them, on the card and pinned.
    pub bytes: (usize, usize),
}

/// The step's tenants and results.
pub struct Output {
    l: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    c: DeviceBuf<f64>,
    density: DeviceBuf<f64>,
    pool: DeviceBuf<u8>,
    ends: Option<Ends>,
    store: Arc<Vec<f64>>,
    today: Option<Today>,
    ran: Vec<Ran>,
}

struct Parts {
    ledger: Ledger,
    locks: Locks,
    case: Arc<Case>,
    eri: Slot<Eri>,
    cross: Slot<Output>,
}

impl Bus for Parts {
    type Shared = Arc<Case>;
    fn shared(&self) -> &Arc<Case> {
        &self.case
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
    fn sync_stages(&self) -> bool {
        true
    }
}

impl EriBus for Parts {
    fn fit(case: &Arc<Case>) -> &Fit {
        &case.fit
    }
    fn eri(&self) -> &Slot<Eri> {
        &self.eri
    }
    fn eri_plan(case: &Arc<Case>) -> EriPlan {
        EriPlan {
            mem_per_gpu: case.tight.then(|| case.least().0 as u64),
            schwarz_threshold: SCREEN,
            ..EriPlan::default()
        }
    }
}

/// The explicit pass's scratch, then the records, the Cholesky tile and its
/// flag.
fn scratch(case: &Case) -> (Layout, Layout, RecordSpans, Span<f64>, Span<i32>) {
    let d = &case.fit.dims;
    let n_atom = case.fit.basis.natoms() as usize;
    let pass = EriManager::hessian_scratch(d, n_atom, 1, Past::NONE);
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _: Span<u8> = device.span(pass.device);
    let _: Span<u8> = pinned.span(pass.pinned);
    let records = RecordSpans::new(d, &mut device, &mut pinned);
    let tile = device.span(CHOLESKY_TILE * CHOLESKY_TILE);
    let flag = device.span(1);
    (device, pinned, records, tile, flag)
}

#[derive(Clone, Copy)]
struct CrossStep;

impl Step<Parts> for CrossStep {
    const NAME: &'static str = "cross_terms";
    type Output = Output;
    type Reads = (EriStep,);
    type Request = ();

    fn slot(bus: &Parts) -> &Slot<Output> {
        &bus.cross
    }

    fn placement(_: &Arc<Case>) -> Placement {
        Placement::AllGpus
    }

    fn demands(case: &Arc<Case>, _: usize, on: &mut Demands<'_, Parts, Self>) {
        let (device, pinned) = case.least();
        on.bytes(EriStep, device, pinned);
    }

    fn mem_budget(case: &Arc<Case>, budget: &Budget<'_>) -> Result<Output> {
        let (s, atoms) = (case.sizes(), block::atoms(&case.fit.aux));
        let (device, pinned, ..) = scratch(case);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        budget.locks([LockId::Manager(ManagerId::Eri), LockId::Gpu(0)].into_iter());
        let dev = |what: &str, len: usize| checked(what, budget.device::<f64>(0, len), len);
        let has = |home: Home| case.variants.iter().any(|v| v.home == home);
        let most = |of: &dyn Fn(&Variant) -> usize| case.variants.iter().map(of).max();
        let mut pool = most(&|v| Regions::new(&s, v).device.bytes()).unwrap_or(0);
        if case.store.is_none() {
            pool = pool.max(8 * s.q * s.o * s.o);
        }
        let columns = most(&|v| v.columns).unwrap_or(1);
        let ends = [
            case.cell_bytes(&atoms),
            (s.q * s.o * columns).max(2 * (3 * s.n_atom).pow(2)),
            3 * s.n * s.o * s.nb,
            if has(Home::Pinned) {
                walk::host_blocks(s.n, s.o, &atoms).0.bytes()
            } else {
                64
            },
        ];
        let heap = if has(Home::Heap) {
            3 * s.n * s.o * s.q
        } else {
            0
        };
        let out = Output {
            l: dev("L", s.q * s.q)?,
            m1: dev("M¹", 3 * s.q * s.q)?,
            c: dev("C", s.n * s.o)?,
            density: dev("D", s.n * s.n)?,
            pool: budget.device(0, pool.max(64)),
            ends: Some(Ends {
                cells: budget.pinned(0, ends[0]),
                columns: Some(budget.pinned(0, ends[1])),
                block: budget.pinned(0, ends[2]),
                pinned: budget.pinned(0, ends[3]),
                heap: vec![0.0; heap],
            }),
            store: case.store.clone().unwrap_or_default(),
            today: None,
            ran: Vec::new(),
        };
        let got = out.ends.as_ref().expect("just made");
        let lens = [
            got.cells.len(),
            got.columns.as_ref().map_or(0, |c| c.len()),
            got.block.len(),
            got.pinned.len(),
        ];
        if out.pool.len() < pool || lens.iter().zip(&ends).any(|(got, want)| got < want) {
            return Err(Error::allocation(format!(
                "the variants' pool of {pool} bytes or the host ends {ends:?}: past a cap"
            )));
        }
        Ok(out)
    }

    fn compute(
        out: &mut Output,
        view: &View<'_, Parts, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let case = view.shared();
        let (fit, s) = (&case.fit, case.sizes());
        let Sizes { n, q, o, .. } = s;
        let eri = view.read(EriStep);
        let (_, _, records, tile, flag) = scratch(case);
        let mut ends = out.ends.take().expect("carved once");

        // L, M¹, C and D.
        {
            let gpu = held.gpu(0);
            let mut end = ends.columns.take().expect("home");
            let mut m1 = vec![0.0; 3 * q * q];
            fb_integrals_host::df_metric_hessian::metric_derivative_into(&fit.aux, &mut m1);
            for (from, to) in [
                (&fit.metric, &mut out.l),
                (&m1, &mut out.m1),
                (&case.c, &mut out.c),
            ] {
                let most = end.len();
                for (k, run) in from.chunks(most).enumerate() {
                    end[..run.len()].copy_from_slice(run);
                    let to = &mut part_mut(to, k * most, run.len());
                    end = gpu.stream().upload(to, end)?.sync()?;
                }
            }
            ends.columns = Some(end);
            let (mut tile, mut flag) = (lease.device(0, tile), lease.device(0, flag));
            fb_recipes::cholesky(gpu, q, &mut out.l, &mut tile, &mut flag)?;
            let (ni, oi) = (n as i32, o as i32);
            let c = &out.c;
            gpu.gemm(
                OP_N,
                OP_T,
                ni,
                ni,
                oi,
                2.0,
                c,
                ni,
                c,
                ni,
                0.0,
                &mut out.density,
                ni,
            )?;
        }

        // c = L⁻ᵀ (ij|Q), each pair and its mirror the same doubles, as
        // `df_gradient` leaves them.
        if out.store.is_empty() {
            let mut store = vec![0.0; q * o * o];
            let c = part(&out.c, 0, n * o);
            (eri.manager).transform(
                &fit.dims,
                &fit.basis,
                held,
                (c, o),
                (c, o),
                (None, &mut store),
            )?;
            let gpu = held.gpu(0);
            let mut on = out.pool.tenant(&Layout::new().span::<f64>(q * o * o));
            let mut end = ends.columns.take().expect("home");
            let most = end.len();
            for (k, run) in store.chunks(most).enumerate() {
                end[..run.len()].copy_from_slice(run);
                let to = &mut part_mut(&mut on, k * most, run.len());
                end = gpu.stream().upload(to, end)?.sync()?;
            }
            let (qi, cols) = (q as i32, (o * o) as i32);
            fb_recipes::trsm(
                gpu, LEFT, LOWER, OP_T, NON_UNIT, qi, cols, 1.0, &out.l, qi, &mut on, qi,
            )?;
            for (k, run) in store.chunks_mut(most).enumerate() {
                end = gpu
                    .stream()
                    .download(end, &part(&on, k * most, run.len()))?
                    .sync()?;
                run.copy_from_slice(&end[..run.len()]);
            }
            ends.columns = Some(end);
            for j in 0..o {
                for i in 0..j {
                    let (lower, upper) = (q * (j + o * i), q * (i + o * j));
                    store.copy_within(lower..lower + q, upper);
                }
            }
            out.store = Arc::new(store);
        }
        let store: &[f64] = &out.store;
        let fitted: Vec<f64> = (0..q)
            .map(|p| 2.0 * (0..o).map(|i| store[p + q * (i + o * i)]).sum::<f64>())
            .collect();

        // Today's.
        let h = (3 * s.n_atom).pow(2);
        let (mut explicit, mut coulomb, mut exchange) = (vec![0.0; h], vec![0.0; h], vec![0.0; h]);
        {
            let c = part(&out.c, 0, n * o);
            let pair = (&fitted[..], part(&out.density, 0, n * n));
            let side = CrossSide::new(store, c, c, pair);
            let cross = [[side, side]];
            eri.manager.hessian(
                &fit.dims,
                Bases::new(&fit.basis, &fit.aux),
                held,
                &mut ResidentScratch::new(lease, Past::NONE),
                &[pair],
                Store::new(store, c, c, -1.0),
                HessianInto {
                    three_center: &mut explicit,
                    exchange: None,
                    gradient: None,
                    cross: Some((
                        part(&out.m1, 0, 3 * q * q),
                        &cross,
                        [&mut coulomb, &mut exchange],
                    )),
                    localized: None,
                },
            )?;
        }
        let columns = eri.manager.hessian_columns();
        out.today = Some(Today {
            terms: [coulomb, exchange],
            columns,
            bytes: EriManager::hessian_least(&fit.dims, &fit.aux, o, columns),
        });

        // The variants'.
        if case.variants.is_empty() {
            return Ok(());
        }
        let gpu = held.gpu(0);
        let bases = (&fit.basis, &fit.aux);
        let records = Records::form(&fit.dims, bases, SCREEN, gpu.stream(), lease, records)?;
        let (atoms, orbital) = (block::atoms(&fit.aux), block::atoms(&fit.basis));
        let (most, bytes) = records.cells(&fit.aux, &atoms);
        assert!(
            most <= s.cells && bytes <= ends.cells.len(),
            "the cells' room"
        );
        let inputs = Inputs {
            dims: &fit.dims,
            aux: &fit.aux,
            orbital: &orbital,
            atoms: &atoms,
            records: &records,
            l: part(&out.l, 0, q * q),
            m1: part(&out.m1, 0, 3 * q * q),
            c: part(&out.c, 0, n * o),
            density: part(&out.density, 0, n * n),
            store,
            fitted: &fitted,
        };
        for &variant in &case.variants {
            gpu.stream().sync()?;
            let start = Instant::now();
            let (terms, meter) =
                walk::cross_terms(gpu, &inputs, s, variant, &mut out.pool, &mut ends)?;
            let seconds = start.elapsed().as_secs_f64();
            println!("{variant:?}: {seconds:.3} s");
            out.ran.push(Ran {
                terms,
                seconds,
                meter,
            });
        }
        Ok(())
    }

    fn load(
        _: &mut Output,
        _: &View<'_, Parts, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("a prototype's bus loads no step")
    }

    fn write(
        _: &Output,
        _: &View<'_, Parts, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// A plan's results.
pub struct Measured {
    pub sizes: Sizes,
    pub store: Arc<Vec<f64>>,
    pub today: Today,
    /// The step's scopes, today's stages among them.
    pub scopes: Vec<ScopeTime>,
    /// A variant's, in the case's order.
    pub ran: Vec<Ran>,
}

/// `case` on the first card in a ledger of its own.
///
/// # Errors
/// The caps', the plan's budget and its execution.
pub fn measure(case: Case) -> Result<Measured> {
    fb_core_gpu::check_library().map_err(Error::config)?;
    let devices = [0];
    let caps = Caps::read(&devices, &[Some(DEVICE_CAP)], None, Backing::Real)?;
    let sizes = case.sizes();
    let bus = Arc::new(Parts {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        case: Arc::new(case),
        eri: Slot::new(),
        cross: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriStep).add(CrossStep);
    let plan: Plan<Parts> = dag.build(bus)?;
    let executor = Executor::new(4);
    plan.budget(&executor)?;
    let times = plan.execute(&executor)?;
    let scopes = (times.into_iter())
        .find(|t| t.name == CrossStep::NAME)
        .map(|t| t.scopes)
        .unwrap_or_default();
    let out = plan.output(CrossStep);
    Ok(Measured {
        sizes,
        store: Arc::clone(&out.store),
        today: out.today.clone().expect("today ran"),
        scopes,
        ran: out.ran.clone(),
    })
}

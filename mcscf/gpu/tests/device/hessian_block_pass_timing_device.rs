//! The wall time of `fb_mcscf::hessian::Hessian`'s product at one column
//! against two over a lent `hessian::Block` (tier 4, #4164): the go/no-go
//! for folding the Z-vector's probe column into the first batch of the
//! block solve (#4165). A product's J/K is two `EriManager::build_jk`
//! passes, the core's and the active's, of a density a column: one
//! column's product makes two passes of one density each, two columns'
//! two passes of two. The ratio of a two-column product to a one-column
//! one is what folding a second column into a pass costs.
//!
//! It is timed where Track A's L-RSB runs, with B mostly not resident:
//! there 102 of B's 2578 rows are, and each pass streams the rest in about
//! 22 batches. Here gly5 (`tests/data/gly5.xyz`) in cc-pVDZ /
//! cc-pVDZ-JKFIT, 379 AOs, at `[eri] mem_per_gpu` [`MEM_PER_GPU`], which
//! leaves a few percent of B's rows resident beside the ERI buffer; the
//! case refuses to time a run whose resident share is past
//! [`MOST_RESIDENT`], since that is no longer the regime it measures.
//!
//! The product's cost does not depend on the values it multiplies, so the
//! point is no converged state: C is n_ao × n_ao pseudo-random
//! (`fd::direction`), as are h, γ and Γ, ppaa, papa and the Fock matrices
//! zero, with L-RSB's CAS(12,12) over the 74 lowest of gly5's 80
//! occupied orbitals as core. Each product is timed on the host around
//! `apply`, gpu0's stream synced before and after, the one-column and the
//! two-column product alternating after one warm call of each, so a
//! drift of the card's clocks lands on both. It prints the median and the
//! spread of each and the ratio of the medians, and checks no time: the
//! number is the deliverable, read by hand.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it times its products, the harness waits"
)]

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{ActiveSpaceInto, Density, EriDims, EriManager};
use fb_mcscf::fock::Matrices;
use fb_mcscf::hessian::{Block, Hessian, host_len, store_len};
use fb_mcscf::orbital_pairs::Pairs;
use fb_recipes::LinearOperator;

use crate::common::fd;

/// The ring of the manager's passes.
const RING: usize = 2;
/// L-RSB's active space, and gly5's core under it: 80 doubly occupied
/// orbitals less six.
const N_ACT: usize = 12;
const N_CORE: usize = 74;
/// The columns of the lent block.
const COLUMNS: usize = 2;
/// The manager's limit on gpu0, bytes: the ERI buffer, about 1020 MiB
/// here, and some 70 of B's 1861 rows beside it, about L-RSB's 4 %.
const MEM_PER_GPU: u64 = 1064 << 20;
/// The largest share of B's rows resident at which the case still times.
const MOST_RESIDENT: f64 = 0.1;
/// The timed products of each width, after one warm call of each.
const PASSES: usize = 7;

/// Whether the gates' fast mode is on: `FREE_BREAKFAST_FAST_TESTS` set,
/// non-empty and not starting with `0`, as `FBF_SKIP_IF_FAST_TESTS` reads it.
fn fast_tests() -> bool {
    std::env::var("FREE_BREAKFAST_FAST_TESTS").is_ok_and(|v| !v.is_empty() && !v.starts_with('0'))
}

/// What every step of the plan reads.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    /// The metric (P|Q), square, column-major.
    metric: Vec<f64>,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    probe: Slot<Timing>,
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
        let demand = budget.demand();
        let manager = EriManager::new(
            &s.dims,
            1,
            RING,
            Some(MEM_PER_GPU),
            (0.0, false, false),
            (demand.device, demand.pinned),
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

/// The probe's buffers, and what it measured.
struct Timing {
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    /// h_eff, the active ERIs, ppaa and papa.
    integrals: [DeviceBuf<f64>; 4],
    /// F^I, F^A, F and the packed gradient.
    matrices: [DeviceBuf<f64>; 4],
    store: DeviceBuf<f64>,
    input: DeviceBuf<f64>,
    output: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    block: Option<Block>,
    /// B's resident rows on gpu0, its rows, and the aux batch width of a
    /// core pass at one and at two densities.
    resident: usize,
    rows: usize,
    widths: [usize; 2],
    /// The timed products, seconds, at one column and at two.
    seconds: [Vec<f64>; 2],
}

#[derive(Clone, Copy)]
struct Probe;

/// Upload `host` into the head of `device` through `staging`.
fn upload(
    held: &mut Held<'_>,
    host: &[f64],
    device: &mut DeviceBuf<f64>,
    mut staging: PinnedBuf<f64>,
) -> Result<PinnedBuf<f64>> {
    staging[..host.len()].copy_from_slice(host);
    held.gpu(0)
        .stream()
        .upload(&mut part_mut(device, 0, host.len()), staging)?
        .sync()
}

/// `n × n` pseudo-random and symmetric, from `seed`.
fn symmetric(seed: u64, n: usize) -> Vec<f64> {
    let v = fd::direction(seed, n * n);
    (0..n * n)
        .map(|k| 0.5 * (v[k] + v[(k % n) * n + k / n]))
        .collect()
}

impl Step<Run> for Probe {
    const NAME: &'static str = "probe";
    type Output = Timing;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Timing> {
        &bus.probe
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        // The block's pass: a density a column.
        let pass = EriManager::jk_least(&s.dims, (Some(N_CORE + N_ACT), 1), (COLUMNS, RING));
        on.bytes(EriS, pass.0, pass.1);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Timing> {
        let n = s.dims.n_ao;
        let (m, nc, a) = (n, N_CORE, N_ACT);
        let count = Pairs::new(m, nc, a)?.count();
        let mut device = Layout::new();
        let block = Block::new(&mut device, (n, m, nc, a), COLUMNS);
        budget.scratch(0, Kind::Device, device.bytes());
        lock_eri_and_every_gpu(budget);
        let staging = [n * m, n * n, a.pow(4), COLUMNS * count, host_len(m, nc, a)]
            .into_iter()
            .max()
            .unwrap_or(0);
        Ok(Timing {
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            gamma: budget.device(0, a * a),
            gamma2: budget.device(0, a.pow(4)),
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a]
                .map(|len| budget.device(0, len)),
            matrices: [m * m, m * m, m * m, count].map(|len| budget.device(0, len)),
            store: budget.device(0, store_len(n, m, nc, a)),
            input: budget.device(0, COLUMNS * count),
            output: budget.device(0, COLUMNS * count),
            staging: Some(budget.pinned(0, staging)),
            block: Some(block),
            resident: 0,
            rows: 0,
            widths: [0; 2],
            seconds: [Vec::new(), Vec::new()],
        })
    }

    fn compute(
        out: &mut Timing,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let n = s.dims.n_ao;
        let (m, nc, a) = (n, N_CORE, N_ACT);
        let count = Pairs::new(m, nc, a)?.count();
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(
            held,
            &fd::direction(0x4164_0001, n * m),
            &mut out.c,
            staging,
        )?;
        staging = upload(held, &symmetric(0x4164_0002, n), &mut out.h, staging)?;
        staging = upload(held, &symmetric(0x4164_0003, a), &mut out.gamma, staging)?;
        staging = upload(
            held,
            &symmetric(0x4164_0004, a * a),
            &mut out.gamma2,
            staging,
        )?;
        let columns: Vec<f64> = (0..COLUMNS as u64)
            .flat_map(|j| fd::direction(0x4164_0010 + j, count))
            .collect();
        staging = upload(held, &columns, &mut out.input, staging)?;
        for buf in out.integrals.iter_mut().chain(&mut out.matrices) {
            held.gpu(0).stream().zero(buf)?;
        }

        out.resident = manager.resident_rows()[0];
        out.rows = s.dims.n_aux;
        for (k, width) in out.widths.iter_mut().enumerate() {
            let densities: Vec<Density<'_>> = (0..=k)
                .map(|_| Density::Shared(part(&out.c, 0, n * nc), part(&out.c, 0, n * nc), nc))
                .collect();
            *width = manager
                .pass_width(&s.dims, &densities, k + 1, false)
                .unwrap_or(0);
        }

        let mut blocking = out.block.take().expect("the layout is home").carve(lease);
        let [h_eff, eri, ppaa, papa] = &mut out.integrals;
        let integrals = ActiveSpaceInto {
            h_eff: part_mut(h_eff, 0, a * a),
            eri: part_mut(eri, 0, a.pow(4)),
            ppaa: part_mut(ppaa, 0, m * m * a * a),
            papa: part_mut(papa, 0, m * m * a * a),
        };
        let [inactive, active, generalized, gradient] = &mut out.matrices;
        let matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, count),
        };
        let (hessian, host) = Hessian::new(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            (nc, a),
            &integrals,
            (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
            &matrices,
            (&mut out.store, staging),
        )?;
        out.staging = Some(host);
        let mut hessian = hessian.block(&mut blocking);
        let mut timed = |held: &mut Held<'_>, k: usize| -> Result<f64> {
            let all: Vec<usize> = (0..k).collect();
            held.gpu(0).stream().sync()?;
            let started = Instant::now();
            hessian.apply(
                held,
                &all,
                &part(&out.input, 0, k * count),
                &mut part_mut(&mut out.output, 0, k * count),
                false,
            )?;
            held.gpu(0).stream().sync()?;
            Ok(started.elapsed().as_secs_f64())
        };
        // One warm call of each width, then the two alternating.
        timed(held, 1)?;
        timed(held, COLUMNS)?;
        for _ in 0..PASSES {
            for (j, k) in [1, COLUMNS].into_iter().enumerate() {
                let t = timed(held, k)?;
                out.seconds[j].push(t);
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

/// The plan over gly5 on gpu0, budgeted and run.
fn run() -> Plan<Run> {
    fb_core_gpu::check_library().unwrap();
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/gly5.xyz");
    let molecule = fb_io::xyz::read_xyz(&path, 0, 1).unwrap();
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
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
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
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
    plan
}

/// The median and the (least, greatest) of `x`, milliseconds.
fn summary(x: &[f64]) -> (f64, f64, f64) {
    let mut sorted = x.to_vec();
    sorted.sort_by(f64::total_cmp);
    let ms = |t: f64| 1e3 * t;
    (
        ms(sorted[sorted.len() / 2]),
        ms(sorted[0]),
        ms(sorted[sorted.len() - 1]),
    )
}

/// Slow (#4164): a timing with nothing to check against, run by hand;
/// `relaxed_hessian_blocks_device.rs`'
/// `the_block_and_the_coupled_product_are_the_relaxed_hessians`, the block
/// against its columns alone, covers the path in the gate.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_two_column_block_pass_against_one_column_with_b_mostly_streamed() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let plan = run();
    let t = plan.output(Probe);
    let share = t.resident as f64 / t.rows as f64;
    let n_ao = plan.bus().shared.dims.n_ao;
    let streamed = t.rows - t.resident;
    println!(
        "gly5 cc-pVDZ / cc-pVDZ-JKFIT: {n_ao} AOs, {} aux rows, {} resident ({:.1} %) at \
         mem_per_gpu {} MiB; core pass width {} rows at one density, {} at two, so {} and {} \
         streamed batches a pass; CAS({N_ACT},{N_ACT}) over {N_CORE} core",
        t.rows,
        t.resident,
        100.0 * share,
        MEM_PER_GPU >> 20,
        t.widths[0],
        t.widths[1],
        streamed.div_ceil(t.widths[0].max(1)),
        streamed.div_ceil(t.widths[1].max(1)),
    );
    assert!(
        share <= MOST_RESIDENT,
        "{:.1} % of B is resident, past the {:.0} % the case times at",
        100.0 * share,
        100.0 * MOST_RESIDENT
    );
    let one = summary(&t.seconds[0]);
    let two = summary(&t.seconds[1]);
    for (k, (median, least, most)) in [(1, one), (COLUMNS, two)] {
        println!(
            "{k} column(s), {} densities a pass: median {median:.1} ms, \
             spread {least:.1}–{most:.1} ms over {PASSES}",
            k
        );
    }
    let ratio = two.0 / one.0;
    println!("ratio, two columns' product over one's: {ratio:.3}");
    assert!(ratio.is_finite(), "the ratio is {ratio}");
}

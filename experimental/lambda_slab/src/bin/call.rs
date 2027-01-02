//! `EriManager::lambda` itself at L-RSB's dimensions (#5979), its slab in
//! two parts: the host part by the blocked host loop, the host part up
//! whole and permuted on the card, and the device part, Λ on gpu0, in one
//! process, beside `slab`'s ways 2, 4 and 5 (`../README.md`).
//!
//! One plan of two steps, as the device cases run it: B built over L-RSB's
//! molecule in cc-pVDZ / cc-pVDZ-JKFIT, the key unset (every row resident,
//! as in the carried step), then a probe that walks one seeded Λ,
//! `n_aux n_mo²`, as `orbital_source` walks a host Λ: calls of
//! `rows(tile, n_aux n_mo, n_mo)` columns, every orbital back-transformed
//! against a seeded `n_ao × n_mo` factor on gpu0, `--sources` times a way
//! (default 6, the step's). Each way's calls are timed whole by the host's
//! clock: a call returns with its Λ home, and the gathers and gemms are the
//! same calls in each way, so the ways differ by their staging alone. Every
//! call's Λ is held to the blocked loop's, bit for bit.
//!
//! ```text
//! bash -c '. devtools/lib.sh && with_gpu_card cuda \
//!     experimental/lambda_slab/target/release/call <lrsb_md.xyz> [--sources N]'
//! ```

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a harness's own plan and host arrays; it waits on its uploads"
)]

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View, WriteScratch,
};
use fb_integrals::df_eri::{Bases, EriDims, EriManager};

/// The tile cap, `fb_mcscf::nevpt2::adjoint::TILE_BYTES` (256 MiB).
const TILE_BYTES: usize = 1 << 28;

/// The ways, by name, and the test's cap on the host part's slab on the
/// card each takes; the device part's way takes none.
const WAYS: [(&str, Option<usize>, bool); 3] = [
    ("the host part, the blocked host loop", Some(0), false),
    (
        "the host part, up whole and permuted on the card",
        None,
        false,
    ),
    (
        "the device part, Λ on gpu0, permuted on the card",
        None,
        true,
    ),
];

struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    sources: usize,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    probe: Slot<Timed>,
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

struct Eri {
    manager: EriManager,
    metric: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
}

fn lock_eri_and_gpu0(budget: &Budget<'_>) {
    budget.locks([LockId::Manager(ManagerId::Eri), LockId::Gpu(0)]);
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
        let n = s.dims.n_ao;
        let manager = EriManager::new(
            &s.dims,
            1,
            2,
            None,
            (0.0, false, false),
            EriManager::lambda_least(&s.dims, (n, n)),
            budget,
        );
        lock_eri_and_gpu0(budget);
        Ok(Eri {
            manager,
            metric: budget.device(0, q * q),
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
        let staging = held
            .gpu(0)
            .stream()
            .upload(&mut out.metric, staging)?
            .sync()?;
        out.staging = Some(staging);
        out.manager.build(
            &s.dims,
            Bases::new(&s.basis, &s.aux),
            std::slice::from_ref(&out.metric),
            held,
            streams,
            scratch,
        )
    }
    fn load(
        _: &mut Eri,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Eri,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The probe's buffers and what it measured: each way's seconds, the
/// width of its calls, and the elements off the first way's bits.
struct Timed {
    factor: DeviceBuf<f64>,
    lam_dev: DeviceBuf<f64>,
    h_stage: Option<PinnedBuf<f64>>,
    lam: Vec<f64>,
    into: [Vec<f64>; 2],
    seconds: [Duration; 3],
    widths: [usize; 3],
    off: [usize; 3],
    calls: usize,
}

#[derive(Clone, Copy)]
struct Probe;

/// `fb_mcscf::nevpt2::adjoint::rows`: the columns of a `column`-long run
/// each a tile holds, at least one, at most `n`.
fn rows(tile: usize, column: usize, n: usize) -> usize {
    (tile / (column * 8)).clamp(1, n)
}

impl Step<Run> for Probe {
    const NAME: &'static str = "probe";
    type Output = Timed;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Timed> {
        &bus.probe
    }
    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }
    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Timed> {
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        lock_eri_and_gpu0(budget);
        let mut x = 0x5979_u64;
        let lam = (0..q * n * n)
            .map(|_| {
                x = x
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (x >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect();
        Ok(Timed {
            factor: budget.device(0, n * n),
            lam_dev: budget.device(0, q * n * n),
            h_stage: Some(budget.pinned(0, q * n)),
            lam,
            into: [vec![0.0; n * n], vec![0.0; n * n]],
            seconds: [Duration::ZERO; 3],
            widths: [0; 3],
            off: [0; 3],
            calls: 0,
        })
    }
    fn compute(
        out: &mut Timed,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let column = q * n;
        // The factor, then Λ on gpu0, a column of n_aux n_mo at a time
        // through one pinned staging (untimed).
        let mut stage = out.h_stage.take().expect("the staging is home");
        stage[..n * n].copy_from_slice(&out.lam[..n * n]);
        stage = held
            .gpu(0)
            .stream()
            .upload(&mut out.factor, stage)?
            .sync()?;
        for c in 0..n {
            stage.copy_from_slice(&out.lam[column * c..][..column]);
            let mut to = fb_core_gpu::device::part_mut(&mut out.lam_dev, column * c, column);
            stage = held.gpu(0).stream().upload(&mut to, stage)?.sync()?;
        }
        out.h_stage = Some(stage);
        let eri = view.read(EriS);
        let width = rows(TILE_BYTES, column, n);
        for (k, (_, cap, on_gpu)) in WAYS.iter().enumerate() {
            EriManager::cap_lambda_slab(*cap);
            let clock = Instant::now();
            let mut calls = 0;
            for _ in 0..s.sources {
                let mut at = 0;
                while at < n {
                    let w = width.min(n - at);
                    let len = column * w;
                    let into = &mut out.into[usize::from(k > 0)][n * at..n * (at + w)];
                    let slab = if *on_gpu {
                        (Some(part(&out.lam_dev, column * at, len)), &[][..])
                    } else {
                        (None, &out.lam[column * at..][..len])
                    };
                    out.widths[k] = eri.manager.lambda(
                        &s.dims,
                        &s.basis,
                        held,
                        (slab, w),
                        (part(&out.factor, 0, n * n), n),
                        into,
                    )?;
                    at += w;
                    calls += 1;
                }
            }
            out.seconds[k] = clock.elapsed();
            out.calls = calls;
            let up = EriManager::cap_lambda_slab(None);
            println!("{}: {calls} calls, host parts up whole {up}", WAYS[k].0);
            out.off[k] = out.into[0]
                .iter()
                .zip(&out.into[usize::from(k > 0)])
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
        }
        Ok(())
    }
    fn load(
        _: &mut Timed,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Timed,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

fn main() -> Result<()> {
    fb_core_gpu::check_library().map_err(Error::config)?;
    let mut args = std::env::args().skip(1);
    let xyz = PathBuf::from(
        args.next()
            .ok_or_else(|| Error::config("usage: call <lrsb_md.xyz> [--sources N]"))?,
    );
    let mut sources = 6;
    while let Some(a) = args.next() {
        match (a.as_str(), args.next()) {
            ("--sources", Some(v)) => {
                sources = v
                    .parse()
                    .map_err(|_| Error::config(format!("--sources {v}")))?;
            }
            _ => return Err(Error::config(format!("{a}: not an option"))),
        }
    }
    let molecule = fb_io::xyz::read_xyz(&xyz, 1, 1)?;
    let place = |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule);
    let basis = place(fb_io::basis::resolve_basis("cc-pvdz")?)?;
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")?)?;
    let dims = EriDims::count(&basis, Some(&aux));
    let q = dims.n_aux;
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let x = packed[p * (p + 1) / 2 + r];
            metric[p + q * r] = x;
            metric[r + q * p] = x;
        }
    }
    println!(
        "## EriManager::lambda at L-RSB's dimensions: {} AOs, {q} aux, {sources} sources\n",
        dims.n_ao
    );
    let caps = Caps::read(&[0], &[None], None, Backing::Real)?;
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, vec![0], false),
        locks: Locks::new(&[0]),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
            sources,
        },
        eri: Slot::new(),
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(Probe);
    let plan = dag.build(bus.clone())?;
    let executor = Executor::new(2);
    plan.budget(&executor)?;
    plan.execute(&executor)?;
    let t = plan.output(Probe);
    println!("\n| Way | Calls | Aux batch rows | Seconds | Elements off the blocked loop's bits |");
    println!("|---|---|---|---|---|");
    for (k, (name, _, _)) in WAYS.iter().enumerate() {
        println!(
            "| {name} | {} | {} | {:.3} | {} |",
            t.calls,
            t.widths[k],
            t.seconds[k].as_secs_f64(),
            t.off[k]
        );
    }
    if t.off.iter().any(|&o| o > 0) {
        return Err(Error::config("a way's Λ is off the blocked loop's bits"));
    }
    Ok(())
}

//! The step that holds a case on gpu0 and runs one way of the phase in a
//! ledger of its own.

use std::sync::Arc;
use std::time::Instant;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceScratch, Kind, Layout, Lease, Ledger, LockId, PinnedBuf, Span,
};
use fb_core_gpu::device::{ForkStream, GpuResources, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View, WriteScratch,
};
use fb_mp2::{Perturbed, Pinned, ResponsePhase, Share, Sources};

use crate::case::{Case, Results, Sizes};
use crate::walk::{Counts, Hold, STAGES, Walk};

/// How the phase is run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    /// `ResponsePhase` itself; `one` is its first task alone.
    Today { phase: ResponsePhase, one: bool },
    /// Today's walk, T̃'s rows read from the host.
    /// With `gram`, one product a density in place of two.
    Rows {
        width: usize,
        pass: usize,
        gram: bool,
    },
    /// By pairs of blocks over a held T̃.
    Pairs {
        width: usize,
        pass: usize,
        hold: Hold,
    },
}

impl Way {
    /// The card's doubles and the pinned ends' (staging, landing, T̃).
    pub fn lens(self, s: Sizes, k: usize) -> (usize, [usize; 3]) {
        let fixed = s.o + s.v + k * s.shares();
        match self {
            Way::Today { phase, .. } => (
                phase.device_len() + fixed,
                [phase.staging_len(), phase.landing_len(), 0],
            ),
            Way::Rows { width: w, pass, .. } => {
                let rows = 2 * w * s.slab() + pass * w * s.slab();
                let len = s.whole() + rows + pass * (2 * s.whole() + s.shares());
                let end = w * s.run();
                (len + 2 * w + fixed, [end, end, s.o * s.slab()])
            }
            Way::Pairs {
                width: w,
                pass,
                hold,
            } => {
                let (t, host) = match hold {
                    Hold::Device => (s.o * s.slab(), 0),
                    Hold::Host => (2 * w * s.slab(), s.o * s.slab()),
                };
                let tiles = (2 * w * w + w) * s.tile();
                let len = s.whole() + t + tiles + pass * (2 * s.whole() + s.shares());
                let end = w * s.run();
                (len + 2 * w + fixed, [end, end, host])
            }
        }
    }
}

/// What a run took.
#[derive(Clone, Default)]
pub struct Taken {
    /// T̃'s one formation, and the phase.
    pub form: f64,
    pub phase: f64,
    pub form_counts: Counts<f64>,
    pub counts: Counts<f64>,
    /// The walk by pairs' seconds by stage, zeros unless split.
    pub stages: [f64; STAGES.len()],
}

struct Output {
    spans: Option<Spans>,
    ends: [Option<PinnedBuf<f64>>; 3],
    results: Results,
    taken: Taken,
}

/// The card's spans, those of [`Walk`] or today's scratch.
struct Spans {
    eps: Span<f64>,
    fock: Span<f64>,
    parts: Vec<Span<f64>>,
}

impl Spans {
    fn lay(l: &mut Layout, s: Sizes, k: usize, way: Way) -> Self {
        let pair = match way {
            Way::Today { .. } => 0,
            Way::Rows { width, .. } | Way::Pairs { width, .. } => 2 * width,
        };
        let eps = l.span(s.o + s.v + pair);
        let fock = l.span(k * s.shares());
        let parts = match way {
            Way::Today { phase, .. } => vec![phase.device_len()],
            Way::Rows { width: w, pass, .. } => vec![
                s.whole(),
                2 * w * s.slab(),
                pass * s.whole(),
                pass * (s.whole() + s.shares()),
                pass * w * s.slab(),
            ],
            Way::Pairs {
                width: w,
                pass,
                hold,
            } => vec![
                s.whole(),
                match hold {
                    Hold::Device => s.o * s.slab(),
                    Hold::Host => 2 * w * s.slab(),
                },
                pass * s.whole(),
                pass * (s.whole() + s.shares()),
                (2 * w * w + w) * s.tile(),
            ],
        };
        Self {
            eps,
            fock,
            parts: parts.into_iter().map(|len| l.span(len)).collect(),
        }
    }
}

struct Shared {
    case: Arc<Case>,
    way: Way,
    /// The perturbations run, the case's first.
    run: usize,
    split: bool,
}

struct Alone {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    slot: Slot<Output>,
}

impl Bus for Alone {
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

#[derive(Clone, Copy)]
struct Phase;

/// `ResponsePhase` over the whole case, or its first task.
fn today(
    gpu: &GpuResources,
    ring: &ForkStream,
    (case, phase, one): (&Case, &ResponsePhase, bool),
    (eps, fock, scratch): (
        &DeviceScratch<'_, f64>,
        &DeviceScratch<'_, f64>,
        &mut DeviceScratch<'_, f64>,
    ),
    pinned: Pinned<PinnedBuf<f64>>,
    out: &mut Results,
) -> Status {
    let (s, k) = (case.sizes, case.k);
    let n_gpus = if one { phase.tasks() } else { 1 };
    let mut shares = vec![0.0; k * phase.blocks() * phase.shares_len()];
    let mut dealt = phase.deal(n_gpus, &mut out.gamma, &mut shares);
    let share = Share {
        k: 0,
        n_gpus,
        gpu,
        ring,
    };
    let from = Sources {
        b_ia: &case.b,
        eps_occ: part(eps, 0, s.o),
        eps_vir: part(eps, s.o, s.v),
    };
    let oo = k * s.o * s.o;
    let along = Perturbed {
        b_x: &case.bx,
        f_oo: part(fock, 0, oo),
        f_vv: part(fock, oo, k * s.tile()),
    };
    phase.run_share(share, pinned, &from, &along, scratch, &mut dealt[0])?;
    phase.add(&shares, &mut out.p_ij, &mut out.p_ab);
    gpu.stream().sync()
}

impl Step<Alone> for Phase {
    const NAME: &'static str = "response phase";
    type Output = Output;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Alone) -> &Slot<Output> {
        &bus.slot
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Output> {
        let (s, k) = (shared.case.sizes, shared.case.k);
        let mut device = Layout::new();
        let spans = Spans::lay(&mut device, s, k, shared.way);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.locks(std::iter::once(LockId::Gpu(0)));
        let (_, mut lens) = shared.way.lens(s, k);
        // The energies and the Fock blocks go up through it too.
        lens[0] = lens[0].max(k * s.shares() + s.o + s.v);
        let mut ends = [None, None, None];
        for (end, len) in ends.iter_mut().zip(lens) {
            let buf = budget.pinned(0, len);
            if buf.len() < len {
                return Err(Error::allocation("a pinned end: past the cap"));
            }
            *end = Some(buf);
        }
        Ok(Output {
            spans: Some(spans),
            ends,
            results: Results::zeroed(s, k),
            taken: Taken::default(),
        })
    }

    fn compute(
        out: &mut Output,
        view: &View<'_, Alone, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let Shared {
            case,
            way,
            run,
            split,
        } = view.shared();
        let gpu = &*held.gpu(0);
        let ring = ForkStream::new(gpu.physical());
        let spans = out.spans.take().expect("laid out once");
        let [mut staging, landing, host] = std::mem::take(&mut out.ends);
        let mut eps = lease.device(0, spans.eps);
        let mut fock = lease.device(0, spans.fock);
        for (src, dst) in [(&case.eps, &mut eps), (&case.fock, &mut fock)] {
            let mut end = staging.take().expect("home");
            end[..src.len()].copy_from_slice(src);
            let up = gpu.stream().upload(&mut part_mut(dst, 0, src.len()), end)?;
            staging = Some(up.sync()?);
        }
        let mut parts = spans.parts.into_iter().map(|span| lease.device(0, span));
        let mut next = || parts.next().expect("laid out");
        let (width, pass, hold) = match *way {
            Way::Today { phase, one } => {
                let pinned = Pinned {
                    staging: staging.expect("home"),
                    landing: landing.expect("made once"),
                };
                let mut scratch = next();
                let start = Instant::now();
                today(
                    gpu,
                    &ring,
                    (case, &phase, one),
                    (&eps, &fock, &mut scratch),
                    pinned,
                    &mut out.results,
                )?;
                out.taken.phase = start.elapsed().as_secs_f64();
                return Ok(());
            }
            Way::Rows { width, pass, .. } => (width, pass, Hold::Host),
            Way::Pairs { width, pass, hold } => (width, pass, hold),
        };
        let mut walk = Walk {
            gpu,
            ring: &ring,
            case,
            width,
            pass,
            hold,
            b: next(),
            t: next(),
            bx: next(),
            out: next(),
            tiles: next(),
            eps,
            fock,
            staging,
            landing,
            host,
            counts: Counts::default(),
            split: split.then(Default::default),
        };
        let start = Instant::now();
        walk.form()?;
        out.taken.form = start.elapsed().as_secs_f64();
        out.taken.form_counts = walk.counts.take();
        let formed = Instant::now();
        match way {
            Way::Rows { gram, .. } => walk.rows(*run, *gram, &mut out.results)?,
            _ => walk.pairs(*run, &mut out.results)?,
        }
        out.taken.phase = formed.elapsed().as_secs_f64();
        out.taken.counts = walk.counts.take();
        if let Some(split) = &walk.split {
            out.taken.stages = std::array::from_fn(|k| split[k].get());
        }
        Ok(())
    }

    fn load(
        _: &mut Output,
        _: &View<'_, Alone, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("a prototype's bus loads no step")
    }

    fn write(
        _: &Output,
        _: &View<'_, Alone, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The phase over `case`'s first `run` perturbations by `way`: the
/// results and what it took.
///
/// # Errors
/// The caps', the plan's budget and its execution.
pub fn measure(case: &Arc<Case>, way: Way, run: usize, split: bool) -> Result<(Results, Taken)> {
    fb_core_gpu::check_library().map_err(Error::config)?;
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real)?;
    let bus = Arc::new(Alone {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        shared: Shared {
            case: case.clone(),
            way,
            run,
            split,
        },
        slot: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(Phase);
    let plan: Plan<Alone> = dag.build(bus)?;
    let executor = Executor::new(1);
    plan.budget(&executor)?;
    plan.execute(&executor)?;
    let out = plan.output(Phase);
    let results = out.results.clone();
    Ok((results, out.taken.clone()))
}

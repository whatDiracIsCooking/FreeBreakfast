//! The step that holds a case on the card and runs both tangents over it.

use std::sync::Arc;
use std::time::Instant;

use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet, StringSpans};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, PinnedBuf, Span,
};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View, WriteScratch,
};
use fb_hessian_levers::{Row, checked};
use fb_mrpt::functional::Functional;
use fb_mrpt::integrals::{Counts, TILE_BYTES};
use fb_mrpt::nevpt2::hessian_product::{qd_phi_tangent, qd_phi_tangent_scratch};

use crate::tangent::{self, At, Directions};

/// A point, its directions, and the tile caps the batched tangent runs at.
pub struct Case {
    pub name: String,
    pub counts: Counts,
    pub sets: (StringSet, StringSet),
    pub weights: Vec<f64>,
    pub vectors: Vec<f64>,
    /// B_MO, `[p][r][Q]`.
    pub b: Vec<f64>,
    pub z: Vec<f64>,
    /// Every direction's Ḃ, u and ẇ, as `qd_phi_tangent` takes them.
    pub b_dot: Vec<f64>,
    pub c_dot: Vec<f64>,
    pub w_dot: Option<Vec<f64>>,
    pub tiles: Vec<usize>,
    /// Whether the third direction is the first two's sum, so that a
    /// tangent's own round-off shows as its third less its first two.
    pub additive: bool,
}

impl Case {
    fn functional(&self, tile_bytes: usize) -> Functional {
        Functional {
            counts: self.counts,
            frozen: 0,
            electrons: self.sets.0.n_electrons() + self.sets.1.n_electrons(),
            tile_bytes,
        }
    }

    fn directions(&self) -> usize {
        self.b_dot.len() / self.b.len()
    }
}

/// The double-precision operations of today's four adjoints a direction.
pub fn today_flops(f: &Functional) -> f64 {
    let [m, a, q] = [f.n_mo(), f.counts.act, f.counts.aux].map(|n| n as f64);
    4.0 * (8.0 * q * m.powi(3) + 2.0 * q * m * a * a + 10.0 * q * m * m + 2.0 * q * a * a)
}

/// The case on gpu0.
struct Bufs {
    h: DeviceBuf<f64>,
    b: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    vectors: DeviceBuf<f64>,
    b_dot: DeviceBuf<f64>,
    c_dot: DeviceBuf<f64>,
    lambda: DeviceBuf<f64>,
    y: DeviceBuf<f64>,
}

struct Output {
    bufs: Bufs,
    host: Option<PinnedBuf<f64>>,
    spans: Option<(SigmaSpans, StringSpans, Span<f64>)>,
    rows: Vec<Row>,
}

struct Alone {
    ledger: Ledger,
    locks: Locks,
    case: Arc<Case>,
    phi: Slot<Output>,
}

impl Bus for Alone {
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
}

/// One tangent's Λ̇, ẏ and 𝒲̇ on the host, and its seconds.
struct Tangent {
    lambda: Vec<f64>,
    y: Vec<f64>,
    w: Vec<f64>,
    seconds: f64,
}

fn up(
    gpu: &GpuResources,
    from: &[f64],
    to: &mut DeviceBuf<f64>,
    host: &mut Option<PinnedBuf<f64>>,
) -> Status {
    let mut end = host.take().expect("the host end is home");
    let most = end.len();
    for (k, run) in from.chunks(most).enumerate() {
        end[..run.len()].copy_from_slice(run);
        let to = &mut part_mut(to, k * most, run.len());
        end = gpu.stream().upload(to, end)?.sync()?;
    }
    *host = Some(end);
    Ok(())
}

fn down(
    gpu: &GpuResources,
    from: &DeviceBuf<f64>,
    len: usize,
    host: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<f64>> {
    let mut end = host.take().expect("the host end is home");
    let most = end.len();
    let mut out = Vec::with_capacity(len);
    for at in (0..len).step_by(most) {
        let run = most.min(len - at);
        end = gpu.stream().download(end, &part(from, at, run))?.sync()?;
        out.extend_from_slice(&end[..run]);
    }
    *host = Some(end);
    Ok(out)
}

/// `run` timed to the device's end over a zeroed Λ̇ and ẏ, and what it
/// left.
fn timed(
    gpu: &GpuResources,
    bufs: &mut Bufs,
    host: &mut Option<PinnedBuf<f64>>,
    run: impl FnOnce(&mut Bufs, &mut Option<PinnedBuf<f64>>) -> Result<Vec<f64>>,
) -> Result<Tangent> {
    gpu.stream().zero(&mut bufs.lambda)?;
    gpu.stream().zero(&mut bufs.y)?;
    gpu.stream().sync()?;
    let start = Instant::now();
    let w = run(bufs, host)?;
    gpu.stream().sync()?;
    let seconds = start.elapsed().as_secs_f64();
    let (bq, ny) = (bufs.b_dot.len(), bufs.c_dot.len());
    Ok(Tangent {
        lambda: down(gpu, &bufs.lambda, bq, host)?,
        y: down(gpu, &bufs.y, ny, host)?,
        w,
        seconds,
    })
}

/// The batched tangent of `case` at `f`'s tile, onto the case's Λ̇ and ẏ.
fn batched(
    case: &Case,
    gpu: &GpuResources,
    f: &Functional,
    (bufs, host): (&mut Bufs, &mut Option<PinnedBuf<f64>>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    work: &mut [f64],
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<f64>> {
    tangent::phi_tangent(
        gpu,
        f,
        &At {
            b: part(&bufs.b, 0, bufs.b.len()),
            z: part(&bufs.z, 0, bufs.z.len()),
            weights: &case.weights,
            vectors: part(&bufs.vectors, 0, bufs.vectors.len()),
        },
        (sigma, strings),
        &Directions {
            b: part(&bufs.b_dot, 0, bufs.b_dot.len()),
            c: part(&bufs.c_dot, 0, bufs.c_dot.len()),
            w: case.w_dot.as_deref(),
        },
        (&mut bufs.lambda, &mut bufs.y),
        (host, &mut work[..case.counts.act.pow(4)]),
        scratch,
    )
}

/// max |x − y| / max |y|; a NaN is kept.
fn relative(x: &[f64], y: &[f64]) -> f64 {
    let off = x.iter().zip(y).map(|(x, y)| (x - y).abs());
    off.fold(0.0, |w: f64, d| if d <= w { w } else { d }) / max_abs(y)
}

/// Λ̇ of `of`'s third direction against its first two's sum in `over`.
fn defect(of: &[f64], over: &[f64]) -> f64 {
    let n = of.len() / 3;
    let sum: Vec<f64> = (0..n).map(|i| over[i] + over[n + i]).collect();
    relative(&of[2 * n..], &sum)
}

#[derive(Clone, Copy)]
struct PhiStep;

impl Step<Alone> for PhiStep {
    const NAME: &'static str = "phi";
    type Output = Output;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Alone) -> &Slot<Output> {
        &bus.phi
    }

    fn placement(_: &Arc<Case>) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(case: &Arc<Case>, budget: &Budget<'_>) -> Result<Output> {
        let f = case.functional(TILE_BYTES);
        let roots = case.weights.len();
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sigma = SigmaSpans::new(&mut device, &case.sets.0, &case.sets.1)?;
        let strings = StringSpans::new(&mut device, &mut pinned, &case.sets, true);
        let today = qd_phi_tangent_scratch(&f, &sigma, roots);
        let most = (case.tiles.iter())
            .map(|&t| tangent::scratch(&case.functional(t), &sigma, roots))
            .fold((today.0, today.1), |m, s| (m.0.max(s.0), m.1.max(s.1)));
        let scratch = device.span(most.0);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        budget.locks(std::iter::once(LockId::Gpu(0)));
        let dev = |what: &str, len: usize| checked(what, budget.device::<f64>(0, len), len);
        let end = most.1.max(1 << 23);
        let host = budget.pinned(0, end);
        if host.len() < end {
            return Err(Error::allocation("the host end: past the cap"));
        }
        let m = f.n_mo();
        Ok(Output {
            bufs: Bufs {
                h: dev("h", m * m)?,
                b: dev("B", case.b.len())?,
                z: dev("z", m * m)?,
                vectors: dev("c", case.vectors.len())?,
                b_dot: dev("Ḃ", case.b_dot.len())?,
                c_dot: dev("u", case.c_dot.len())?,
                lambda: dev("Λ̇", case.b_dot.len())?,
                y: dev("ẏ", case.c_dot.len())?,
            },
            host: Some(host),
            spans: Some((sigma, strings, scratch)),
            rows: Vec::new(),
        })
    }

    fn compute(
        out: &mut Output,
        view: &View<'_, Alone, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let case = view.shared();
        let gpu = held.gpu(0);
        let roots = case.weights.len();
        let k = case.directions();
        let (sigma, strings, scratch) = out.spans.take().expect("laid out once");
        let f = case.functional(TILE_BYTES);
        let today = qd_phi_tangent_scratch(&f, &sigma, roots);
        let sizes: Vec<_> = (case.tiles.iter())
            .map(|&t| tangent::scratch(&case.functional(t), &sigma, roots))
            .collect();
        let mut sigma: Sigma<'_> = sigma.carve(lease, 0);
        let (alpha, beta) = strings.carve(gpu.stream(), &case.sets, lease)?;
        let beta = beta.expect("two copies");
        let strings: (&DeviceStringSet, &DeviceStringSet) = (&alpha, &beta);
        let mut scratch = lease.device(0, scratch);
        let (bufs, host) = (&mut out.bufs, &mut out.host);
        up(gpu, &vec![0.0; case.z.len()], &mut bufs.h, host)?;
        up(gpu, &case.b, &mut bufs.b, host)?;
        up(gpu, &case.z, &mut bufs.z, host)?;
        up(gpu, &case.vectors, &mut bufs.vectors, host)?;
        up(gpu, &case.b_dot, &mut bufs.b_dot, host)?;
        up(gpu, &case.c_dot, &mut bufs.c_dot, host)?;
        let n_act = case.counts.act;
        let bytes = |doubles: usize| 8 * doubles as u64;
        let arrays = bytes(
            2 * case.z.len()
                + case.b.len()
                + case.vectors.len()
                + 2 * (case.b_dot.len() + case.c_dot.len()),
        );

        let mut work = vec![0.0; today.2.max(n_act.pow(4))];
        // A call first, untimed: the BLAS's and the kernels' first use.
        if let Some(&tile) = case.tiles.first() {
            let f = case.functional(tile);
            batched(
                case,
                gpu,
                &f,
                (bufs, host),
                (&mut sigma, strings),
                &mut work,
                &mut scratch,
            )?;
        }
        let reference = timed(gpu, bufs, host, |bufs, host| {
            let whole = |b: &DeviceBuf<f64>| b.len();
            qd_phi_tangent(
                gpu,
                &f,
                (
                    part(&bufs.h, 0, whole(&bufs.h)),
                    part(&bufs.b, 0, whole(&bufs.b)),
                ),
                (&mut sigma, strings),
                (&case.weights, part(&bufs.vectors, 0, whole(&bufs.vectors))),
                part(&bufs.z, 0, whole(&bufs.z)),
                (
                    part(&bufs.b_dot, 0, whole(&bufs.b_dot)),
                    part(&bufs.c_dot, 0, whole(&bufs.c_dot)),
                    case.w_dot.as_deref(),
                ),
                (&mut bufs.lambda, &mut bufs.y),
                (host, &mut work),
                &mut part_mut(&mut scratch, 0, today.0),
            )
        })?;
        out.rows.push(Row {
            case: case.name.clone(),
            variant: "today".into(),
            device: (arrays, bytes(today.0)),
            host: bytes(today.1 + today.2),
            counts: vec![
                ("directions", k as f64),
                ("flops over B", k as f64 * today_flops(&f)),
                ("sigmas", (4 * k * roots) as f64),
                ("aux batches", 1.0),
            ],
            seconds: reference.seconds / k as f64,
            error: None,
        });
        for (&tile, &need) in case.tiles.iter().zip(&sizes) {
            let f = case.functional(tile);
            let got = timed(gpu, bufs, host, |bufs, host| {
                let scratch = &mut part_mut(&mut scratch, 0, need.0);
                batched(
                    case,
                    gpu,
                    &f,
                    (bufs, host),
                    (&mut sigma, strings),
                    &mut work,
                    scratch,
                )
            })?;
            if case.additive {
                println!(
                    "{}, Λ̇'s third direction against the first two's sum: today's {:.1e}, the \
                     closed form's {:.1e}, the closed form's third against today's sum {:.1e}",
                    case.name,
                    defect(&reference.lambda, &reference.lambda),
                    defect(&got.lambda, &got.lambda),
                    defect(&got.lambda, &reference.lambda)
                );
            }
            let errors = [
                relative(&got.lambda, &reference.lambda),
                relative(&got.y, &reference.y),
                relative(&got.w, &reference.w),
            ];
            let batches = case.counts.aux.div_ceil(tangent::width(&f));
            println!(
                "{}, {batches} batch(es): Λ̇ {:.1e}, ẏ {:.1e}, 𝒲̇ {:.1e}",
                case.name, errors[0], errors[1], errors[2]
            );
            let (each, once) = tangent::flops(&f);
            let slot = usize::from(case.w_dot.is_some());
            out.rows.push(Row {
                case: case.name.clone(),
                variant: format!("closed form, {batches} batch(es)"),
                device: (arrays, bytes(need.0)),
                host: bytes(need.1 + need.2),
                counts: vec![
                    ("directions", k as f64),
                    ("flops over B", k as f64 * each + once),
                    ("sigmas", ((2 * k + slot) * roots) as f64),
                    ("aux batches", batches as f64),
                ],
                seconds: got.seconds / k as f64,
                error: Some(
                    errors
                        .into_iter()
                        .fold(0.0, |w, e| if e <= w { w } else { e }),
                ),
            });
        }
        debug_assert_eq!(sigma.dim(CiLayout::Full) * roots, case.vectors.len());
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

/// Today's row of `case`, and the batched tangent's at each tile cap, on
/// the first card in a ledger of its own. Seconds are a direction's.
///
/// # Errors
/// The caps', the plan's budget and its execution.
pub fn measure(case: Case) -> Result<Vec<Row>> {
    fb_core_gpu::check_library().map_err(Error::config)?;
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real)?;
    let bus = Arc::new(Alone {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        case: Arc::new(case),
        phi: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(PhiStep);
    let plan: Plan<Alone> = dag.build(bus)?;
    let executor = Executor::new(2);
    plan.budget(&executor)?;
    plan.execute(&executor)?;
    Ok(plan.output(PhiStep).rows.clone())
}

//! The step that holds the case on the card and runs both walks over it.

use std::sync::Arc;
use std::time::Instant;

use fb_ci::strings::{StringSet, StringSpans};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, PinnedBuf, Span,
};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, part, part_mut, split_at_mut, syevd_lwork,
};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held as Gpus, Locks, Placement, Plan, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_hessian_levers::{Row, checked};
use fb_mrpt::class::{Batch, Class};
use fb_mrpt::functional::Functional;
use fb_mrpt::inputs::EnergyBars;
use fb_mrpt::integrals::{Counts, TILE_BYTES};
use fb_mrpt::nevpt2::pc_adjoint::{
    Held, class_couplings_walk, matrices_len, transition_matrices_len,
};
use fb_mrpt::nevpt2::pc_hvp::{Rotation, class_couplings_hvp_at};
use fb_mrpt::nevpt2::tangent::{QdOutputs, qd_builders_tangent, qd_outputs_len};

use crate::walk::{self, Base, Counted, Side, Small};

/// `[hessian] pc_floor`'s default.
const FLOOR: f64 = 1e-10;
/// The walks' scratch and host end `nevpt2_hessian_response` hands the
/// product on this case, read from a run of it: batches of two virtuals.
const STEP_SCRATCH: usize = 9_932_073;
const STEP_HOST: usize = 37_446;
/// A host end that holds Srsi's whole extent.
const WIDE_HOST: usize = 1 << 21;

/// The point, and the directions stacked.
pub struct Case {
    pub counts: Counts,
    pub sets: (StringSet, StringSet),
    pub weights: Vec<f64>,
    pub vectors: Vec<f64>,
    /// Over the orbitals, B `[p][r][Q]`.
    pub h: Vec<f64>,
    pub b: Vec<f64>,
    pub h_dot: Vec<f64>,
    pub b_dot: Vec<f64>,
    pub c_dot: Vec<f64>,
    /// W̄, n × n.
    pub elements: Vec<f64>,
    pub ket: usize,
}

impl Case {
    fn functional(&self) -> Functional {
        Functional {
            counts: self.counts,
            frozen: 0,
            electrons: self.sets.0.n_electrons() + self.sets.1.n_electrons(),
            tile_bytes: TILE_BYTES,
        }
    }

    fn directions(&self) -> usize {
        self.b_dot.len() / self.b.len()
    }

    /// The bars' lengths, [`EnergyBars`]' order, then a bra's RDMs'.
    fn bars(&self) -> [usize; 11] {
        let c = &self.counts;
        let n = c.act;
        let [n2, n4, n6] = [2, 4, 6].map(|k| n.pow(k));
        [
            n2,
            n4,
            c.virt * n,
            n * c.core,
            c.virt * c.core,
            n2,
            n4,
            n6,
            n6,
            n6,
            (self.weights.len() - 1) * (n2 + n4 + n6),
        ]
    }

    fn store(&self) -> usize {
        matrices_len(Class::Srsi, &self.counts)
            + (self.weights.len() - 1) * transition_matrices_len(Class::Srsi, &self.counts)
    }
}

struct Bufs {
    h: DeviceBuf<f64>,
    b: DeviceBuf<f64>,
    vectors: DeviceBuf<f64>,
    h_dot: DeviceBuf<f64>,
    b_dot: DeviceBuf<f64>,
    c_dot: DeviceBuf<f64>,
    value: DeviceBuf<f64>,
    tangents: DeviceBuf<f64>,
    lambdas: Vec<DeviceBuf<f64>>,
    bars: DeviceBuf<f64>,
    store: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
}

struct Output {
    bufs: Bufs,
    host: Option<PinnedBuf<f64>>,
    step_host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
    spans: Option<(StringSpans, Span<f64>)>,
    rows: Vec<Row>,
}

struct Alone {
    ledger: Ledger,
    locks: Locks,
    case: Arc<Case>,
    out: Slot<Output>,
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
    from: &impl DeviceSlice<f64>,
    host: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<f64>> {
    let mut end = host.take().expect("the host end is home");
    let (most, len) = (end.len(), from.len());
    let mut out = Vec::with_capacity(len);
    for at in (0..len).step_by(most) {
        let run = most.min(len - at);
        end = gpu.stream().download(end, &part(from, at, run))?.sync()?;
        out.extend_from_slice(&end[..run]);
    }
    *host = Some(end);
    Ok(out)
}

/// A direction's bars, Λ̇'s among them, on the host.
struct Bars {
    small: Small,
    lambda: Vec<f64>,
}

/// max |x − y| / max |y|; a NaN is kept.
fn relative(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len(), "the bars' lengths");
    let off = x.iter().zip(y).map(|(x, y)| (x - y).abs());
    off.fold(0.0, |w: f64, d| if d <= w { w } else { d }) / max_abs(y)
}

/// The nine bars' differences, each of its own largest element.
fn errors(got: &Bars, want: &Bars) -> [f64; 9] {
    let (g, w) = (&got.small, &want.small);
    [
        relative(&got.lambda, &want.lambda),
        relative(&g.h1e, &w.h1e),
        relative(&g.h2e, &w.h2e),
        relative(&g.dm1, &w.dm1),
        relative(&g.dm2, &w.dm2),
        relative(&g.pairs[0], &w.pairs[0]),
        relative(&g.pairs[1], &w.pairs[1]),
        relative(&g.e_core, &w.e_core),
        relative(&g.e_virt, &w.e_virt),
    ]
}

fn most(of: impl IntoIterator<Item = f64>) -> f64 {
    of.into_iter().fold(0.0, |w, e| if e <= w { w } else { e })
}

/// One ket's `Side` of the outputs `of`: its own entry and its pairs'.
fn side<'a>(of: &'a QdOutputs<'_>, roots: usize, ket: usize) -> Side<'a> {
    let pairs = of.qd.pairs();
    Side {
        blocks: of.qd.blocks(),
        ket: pairs[ket * roots + ket],
        bras: (0..roots)
            .filter(|&i| i != ket)
            .map(|i| pairs[ket * roots + i])
            .collect(),
    }
}

/// `f` over [`EnergyBars`] on `bufs`, laid as [`Case::bars`], and the
/// bras' RDMs' bars after them.
fn over_bars<R>(
    lens: &[usize; 11],
    bufs: &mut DeviceBuf<f64>,
    (e_core, e_virt): (&mut [f64], &mut [f64]),
    f: impl FnOnce(&mut EnergyBars<'_>, &mut fb_core_gpu::device::PartMut<'_, f64>) -> Result<R>,
) -> Result<R> {
    let (mut h1e, mut rest) = split_at_mut(bufs, lens[0]);
    let (mut h2e, mut rest) = split_at_mut(&mut rest, lens[1]);
    let (mut sr, mut rest) = split_at_mut(&mut rest, lens[2]);
    let (mut si, mut rest) = split_at_mut(&mut rest, lens[3]);
    let (mut sir, mut rest) = split_at_mut(&mut rest, lens[4]);
    let (mut dm1, mut rest) = split_at_mut(&mut rest, lens[5]);
    let (mut dm2, mut rest) = split_at_mut(&mut rest, lens[6]);
    let (mut dm3, mut rest) = split_at_mut(&mut rest, lens[7]);
    let (mut f3ca, mut rest) = split_at_mut(&mut rest, lens[8]);
    let (mut f3ac, mut pairs) = split_at_mut(&mut rest, lens[9]);
    let mut bars = EnergyBars {
        h1e: part_mut(&mut h1e, 0, lens[0]),
        h2e: part_mut(&mut h2e, 0, lens[1]),
        h1e_v_sr: part_mut(&mut sr, 0, lens[2]),
        h1e_v_si: part_mut(&mut si, 0, lens[3]),
        h1e_v_sir: part_mut(&mut sir, 0, lens[4]),
        dm1: part_mut(&mut dm1, 0, lens[5]),
        dm2: part_mut(&mut dm2, 0, lens[6]),
        dm3: part_mut(&mut dm3, 0, lens[7]),
        f3ca: part_mut(&mut f3ca, 0, lens[8]),
        f3ac: part_mut(&mut f3ac, 0, lens[9]),
        e_core,
        e_virt,
    };
    f(&mut bars, &mut part_mut(&mut pairs, 0, lens[10]))
}

/// Today's bars read back; the walk leaves the other fields alone, which
/// is checked.
fn small_of(case: &Case, flat: &[f64], e: (Vec<f64>, Vec<f64>)) -> Small {
    let lens = case.bars();
    let at = |k: usize| lens[..k].iter().sum::<usize>();
    let run = |k: usize| flat[at(k)..at(k) + lens[k]].to_vec();
    let n2 = lens[5];
    let pairs = run(10);
    let each = pairs.len() / (case.weights.len() - 1);
    for k in [2, 3, 4, 7, 8, 9] {
        assert!(run(k).iter().all(|&x| x == 0.0), "Srsi reads no field {k}");
    }
    assert!(
        pairs
            .chunks(each)
            .all(|p| p[n2..].iter().all(|&x| x == 0.0)),
        "Srsi reads no transition dm2 or dm3"
    );
    Small {
        h1e: run(0),
        h2e: run(1),
        dm1: run(5),
        dm2: run(6),
        pairs: pairs.chunks(each).map(|p| p[..n2].to_vec()).collect(),
        e_core: e.0,
        e_virt: e.1,
    }
}

#[derive(Clone, Copy)]
struct WalkStep;

impl Step<Alone> for WalkStep {
    const NAME: &'static str = "pc_walk";
    type Output = Output;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Alone) -> &Slot<Output> {
        &bus.out
    }

    fn placement(_: &Arc<Case>) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(case: &Arc<Case>, budget: &Budget<'_>) -> Result<Output> {
        let (f, c) = (case.functional(), &case.counts);
        let (roots, k) = (case.weights.len(), case.directions());
        let n_det = case.vectors.len() / roots;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let strings = StringSpans::new(&mut device, &mut pinned, &case.sets, true);
        let builders = f.tangent_scratch(n_det)?;
        let own = walk::scratch(c, c.act, roots - 1, k, c.virt).0;
        let scratch = device.span(builders.0.max(own).max(STEP_SCRATCH));
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        budget.locks(std::iter::once(LockId::Gpu(0)));
        let dev = |what: &str, len: usize| checked(what, budget.device::<f64>(0, len), len);
        let end = |len: usize| {
            let end = budget.pinned::<f64>(0, len);
            (end.len() >= len)
                .then_some(end)
                .ok_or_else(|| Error::allocation("a host end: past the cap"))
        };
        let wide = (builders.1)
            .max(WIDE_HOST)
            .max(walk::host_len(c, c.act, roots - 1, c.virt));
        let set = qd_outputs_len(&f, roots);
        Ok(Output {
            bufs: Bufs {
                h: dev("h", case.h.len())?,
                b: dev("B", case.b.len())?,
                vectors: dev("c", case.vectors.len())?,
                h_dot: dev("ḣ", case.h_dot.len())?,
                b_dot: dev("Ḃ", case.b_dot.len())?,
                c_dot: dev("ċ", case.c_dot.len())?,
                value: dev("the inputs", set)?,
                tangents: dev("their tangents", k * set)?,
                lambdas: (0..k)
                    .map(|_| dev("Λ̇", case.b.len()))
                    .collect::<Result<_>>()?,
                bars: dev("the bars", case.bars().iter().sum())?,
                store: dev("the matrices", case.store())?,
                info: budget.device(0, 1),
            },
            host: Some(end(wide)?),
            step_host: Some(end(STEP_HOST)?),
            host_info: Some(budget.pinned(0, 1)),
            spans: Some((strings, scratch)),
            rows: Vec::new(),
        })
    }

    fn compute(
        out: &mut Output,
        view: &View<'_, Alone, Self>,
        held: &mut Gpus<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let case: &Case = view.shared();
        let gpu = held.gpu(0);
        let (strings, scratch) = out.spans.take().expect("laid out once");
        let (alpha, beta) = strings.carve(gpu.stream(), &case.sets, lease)?;
        let beta = beta.expect("two copies");
        let mut scratch = lease.device(0, scratch);
        let (bufs, host) = (&mut out.bufs, &mut out.host);
        up(gpu, &case.h, &mut bufs.h, host)?;
        up(gpu, &case.b, &mut bufs.b, host)?;
        up(gpu, &case.vectors, &mut bufs.vectors, host)?;
        up(gpu, &case.h_dot, &mut bufs.h_dot, host)?;
        up(gpu, &case.b_dot, &mut bufs.b_dot, host)?;
        up(gpu, &case.c_dot, &mut bufs.c_dot, host)?;
        let roots = case.weights.len();
        let f = case.functional();
        let (value, tangents) = qd_builders_tangent(
            gpu,
            &f,
            &case.weights,
            (
                part(&bufs.h, 0, case.h.len()),
                part(&bufs.b, 0, case.b.len()),
            ),
            (&alpha, &beta),
            &bufs.vectors,
            (
                part(&bufs.h_dot, 0, case.h_dot.len()),
                part(&bufs.b_dot, 0, case.b_dot.len()),
                part(&bufs.c_dot, 0, case.c_dot.len()),
            ),
            None,
            (&mut bufs.value, &mut bufs.tangents),
            host,
            &mut scratch,
        )?;
        let mut run = Run {
            case,
            gpu,
            at: side(&value, roots, case.ket),
            dirs: (tangents.iter())
                .map(|t| side(t, roots, case.ket))
                .collect(),
            base: Held::default(),
            lambdas: &mut bufs.lambdas,
            bars: &mut bufs.bars,
            store: &mut bufs.store,
            info: &mut bufs.info,
            host,
            step_host: &mut out.step_host,
            host_info: &mut out.host_info,
        };
        out.rows = run.all(&mut scratch)?;
        Ok(())
    }

    fn load(
        _: &mut Output,
        _: &View<'_, Alone, Self>,
        _: &mut Gpus<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("a prototype's bus loads no step")
    }

    fn write(
        _: &Output,
        _: &View<'_, Alone, Self>,
        _: &mut Gpus<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The ket's point and directions on the card, and what the walks write.
struct Run<'a> {
    case: &'a Case,
    gpu: &'a GpuResources,
    at: Side<'a>,
    dirs: Vec<Side<'a>>,
    base: Held,
    lambdas: &'a mut Vec<DeviceBuf<f64>>,
    bars: &'a mut DeviceBuf<f64>,
    store: &'a mut DeviceBuf<f64>,
    info: &'a mut DeviceBuf<i32>,
    host: &'a mut Option<PinnedBuf<f64>>,
    step_host: &'a mut Option<PinnedBuf<f64>>,
    host_info: &'a mut Option<PinnedBuf<i32>>,
}

impl Run<'_> {
    fn weights(&self) -> (f64, Vec<f64>) {
        let (n, j) = (self.case.weights.len(), self.case.ket);
        let w = &self.case.elements;
        let bras = (0..n).filter(|&i| i != j).map(|i| w[i * n + j]).collect();
        (w[j * n + j], bras)
    }

    /// The base walk, its report and its matrices.
    fn base(&mut self, scratch: &mut impl DeviceSliceMut<f64>) -> Status {
        let (c, gpu) = (&self.case.counts, self.gpu);
        // The eigensolves are of S and K, n_act; the check is the budget's.
        let _ = syevd_lwork(1..=c.act, |k| gpu.syevd_lwork(k))?;
        let (w, wb) = self.weights();
        let bras: Vec<_> = self.at.bras.iter().zip(wb).collect();
        let (mut ec, mut ev) = (vec![0.0; c.core], vec![0.0; c.virt]);
        let len = self.case.store();
        let (at, store, info) = (&self.at, &mut *self.store, &mut *self.info);
        let (host, host_info) = (&mut *self.host, &mut *self.host_info);
        let lambda = &mut self.lambdas[0];
        let (_, _, base) = over_bars(
            &self.case.bars(),
            self.bars,
            (&mut ec, &mut ev),
            |bars, pairs| {
                class_couplings_walk(
                    gpu,
                    Class::Srsi,
                    c,
                    &at.blocks,
                    (&at.ket, w),
                    &bras,
                    (Batch::Budget, FLOOR),
                    None,
                    bars,
                    pairs,
                    (lambda, 0),
                    (Some(&mut part_mut(store, 0, len)), true),
                    (host, host_info),
                    scratch,
                    info,
                )
            },
        )?;
        self.base = base;
        Ok(())
    }

    /// Today's product along direction `x`, in the step's scratch and a
    /// host end that is the step's or a wide one: its bars and seconds.
    fn today(
        &mut self,
        x: usize,
        wide: bool,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<(Bars, f64)> {
        let (c, gpu) = (&self.case.counts, self.gpu);
        let (w, wb) = self.weights();
        let bras: Vec<_> = self.at.bras.iter().zip(wb).collect();
        let (mut ec, mut ev) = (vec![0.0; c.core], vec![0.0; c.virt]);
        gpu.stream().zero(self.bars)?;
        gpu.stream().zero(&mut self.lambdas[x])?;
        gpu.stream().sync()?;
        let (at, dir, base) = (&self.at, &self.dirs[x], &self.base);
        let along: Vec<_> = dir.bras.iter().collect();
        let (store, info) = (part(&*self.store, 0, self.case.store()), &mut *self.info);
        let lambda = &mut self.lambdas[x];
        let host = if wide {
            &mut *self.host
        } else {
            &mut *self.step_host
        };
        let host_info = &mut *self.host_info;
        let start = Instant::now();
        over_bars(
            &self.case.bars(),
            self.bars,
            (&mut ec, &mut ev),
            |bars, pairs| {
                class_couplings_hvp_at(
                    gpu,
                    Class::Srsi,
                    c,
                    &at.blocks,
                    ((&at.ket, w), &bras),
                    (&dir.blocks, &dir.ket, &along),
                    (Batch::Budget, FLOOR, Rotation::In),
                    (base, store),
                    bars,
                    pairs,
                    (lambda, 0),
                    (host, host_info),
                    &mut part_mut(scratch, 0, STEP_SCRATCH),
                    info,
                )
            },
        )?;
        gpu.stream().sync()?;
        let seconds = start.elapsed().as_secs_f64();
        let flat = down(gpu, &*self.bars, self.host)?;
        Ok((
            Bars {
                small: small_of(self.case, &flat, (ec, ev)),
                lambda: down(gpu, &self.lambdas[x], self.host)?,
            },
            seconds,
        ))
    }

    /// The prototype along the first `b` directions at batches of `nb`:
    /// its bars, seconds and counts.
    fn several(
        &mut self,
        b: usize,
        nb: usize,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<(Vec<Bars>, f64, [f64; 3])> {
        let (c, gpu) = (&self.case.counts, self.gpu);
        let (weight, bras) = self.weights();
        let base = Base {
            weight,
            bras: &bras,
            u: &self.base.u,
            lambda: &self.base.lambda,
            m: &self.base.m,
        };
        for l in &mut self.lambdas[..b] {
            gpu.stream().zero(l)?;
        }
        gpu.stream().sync()?;
        let dirs: Vec<&Side<'_>> = self.dirs[..b].iter().collect();
        let on = Counted::new(gpu);
        let len = walk::scratch(c, c.act, bras.len(), b, nb).0;
        let start = Instant::now();
        let small = walk::walk(
            &on,
            c,
            &self.at,
            &base,
            &dirs,
            nb,
            &mut self.lambdas[..b],
            self.host,
            &mut part_mut(scratch, 0, len),
        )?;
        gpu.stream().sync()?;
        let seconds = start.elapsed().as_secs_f64();
        let bars = small
            .into_iter()
            .zip(self.lambdas.iter())
            .map(|(small, l)| {
                Ok(Bars {
                    small,
                    lambda: down(gpu, l, self.host)?,
                })
            })
            .collect::<Result<_>>()?;
        let counts = [
            on.flops.get(),
            on.launches.get() as f64,
            on.moved.get() as f64,
        ];
        Ok((bars, seconds, counts))
    }

    fn all(&mut self, scratch: &mut impl DeviceSliceMut<f64>) -> Result<Vec<Row>> {
        let c = self.case.counts;
        self.base(scratch)?;
        let (k, bras) = (self.dirs.len(), self.at.bras.len());
        println!(
            "{c:?}, {} of {} modes kept, {k} directions, ket {} with {bras} bras",
            self.base.lambda.len(),
            self.base.sigma.len(),
            self.case.ket
        );
        // A call of each first, untimed: the kernels' first use.
        self.today(0, true, scratch)?;
        self.several(1, c.virt, scratch)?;

        let bytes = |doubles: usize| 8 * doubles as u64;
        let held = bytes(
            (1 + k) * self.case.b.len()
                + (1 + k) * qd_outputs_len(&self.case.functional(), self.case.weights.len()),
        );
        let row = |variant: String, b: usize, scratch, host, counts, seconds, error| Row {
            case: format!("H₂CO cc-pVTZ, Srsi, ket {}, b {b}", self.case.ket),
            variant,
            device: (held, scratch),
            host,
            counts,
            seconds,
            error,
        };
        let mut rows = Vec::new();
        let mut want = Vec::new();
        let mut seconds = Vec::new();
        for x in 0..k {
            let (bars, s) = self.today(x, false, scratch)?;
            println!("today, direction {x}: {s:.4} s");
            want.push(bars);
            seconds.push(s);
        }
        let (bars, wide) = self.today(0, true, scratch)?;
        println!(
            "today at a wide host end against today: {:.1e}",
            most(errors(&bars, &want[0]))
        );
        rows.push(row(
            "today, a wide host end".into(),
            1,
            bytes(STEP_SCRATCH),
            bytes(WIDE_HOST),
            vec![],
            wide,
            None,
        ));
        let mut shared = 0.0;
        for (b, nb) in [
            (0, c.virt),
            (1, c.virt),
            (2, c.virt),
            (4, c.virt),
            (8, c.virt),
            (8, 16),
        ] {
            let (got, s, [flops, launches, moved]) = self.several(b, nb, scratch)?;
            if b == 0 {
                shared = s;
                println!(
                    "the walk with no direction: {s:.5} s, {flops:.3e} flops, {launches} launches"
                );
                continue;
            }
            let worst: Vec<[f64; 9]> = got.iter().zip(&want).map(|(g, w)| errors(g, w)).collect();
            let each: Vec<String> = (0..9)
                .map(|e| format!("{:.1e}", most(worst.iter().map(|w| w[e]))))
                .collect();
            println!(
                "b {b}, batches of {nb}: {s:.5} s; Λ h1e h2e dm1 dm2 pair pair e_core e_virt: {}",
                each.join(" ")
            );
            if nb == c.virt {
                let mean = seconds[..b].iter().sum::<f64>() / b as f64;
                rows.push(row(
                    "today".into(),
                    b,
                    bytes(STEP_SCRATCH),
                    bytes(STEP_HOST),
                    vec![("calls", b as f64)],
                    mean,
                    None,
                ));
            }
            let (all, grows) = walk::scratch(&c, c.act, bras, b, nb);
            rows.push(row(
                format!("one walk, batches of {nb}"),
                b,
                bytes(all),
                bytes(walk::host_len(&c, c.act, bras, nb)),
                vec![
                    ("flops a direction", flops / b as f64),
                    ("launches a direction", launches / b as f64),
                    ("KiB moved a direction", moved / b as f64 / 1024.0),
                    (
                        "scratch a direction, KiB",
                        8.0 * all as f64 / b as f64 / 1024.0,
                    ),
                    (
                        "of it growing with b",
                        8.0 * grows as f64 / b as f64 / 1024.0,
                    ),
                ],
                s / b as f64,
                Some(most(worst.into_iter().flatten())),
            ));
        }
        println!(
            "the shared part is {shared:.5} s, {:.3e} of today's direction",
            shared / seconds[0]
        );
        Ok(rows)
    }
}

/// Both walks' rows of `case` on the first card, in a ledger of its own.
/// Seconds are a direction's.
///
/// # Errors
/// The caps', the plan's budget and its execution.
pub fn measure(case: Case) -> Result<Vec<Row>> {
    fb_core_gpu::check_library().map_err(Error::config)?;
    fb_recipes::check_library().map_err(Error::config)?;
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real)?;
    let bus = Arc::new(Alone {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        case: Arc::new(case),
        out: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(WalkStep);
    let plan: Plan<Alone> = dag.build(bus)?;
    let executor = Executor::new(2);
    plan.budget(&executor)?;
    plan.execute(&executor)?;
    Ok(plan.output(WalkStep).rows.clone())
}

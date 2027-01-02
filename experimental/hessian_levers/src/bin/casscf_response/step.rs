//! The step that takes one converged CASSCF's CP columns three ways: by
//! today's fitted products, and over the explicit orbital Hessian on the
//! card and on the host.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet, StringSpans};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::{max_abs, triangle_len};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceScratch, Kind, Layout, Lease, Ledger, LockId, ManagerId,
    PinnedScratch, Span,
};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_core_gpu::turn_read;
use fb_hessian_levers::{Eri, EriBus, EriStep, Fit};
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch, EriManager, PassSize};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian as fitted;
use fb_recipes::{LinearOperator, congruence};

use crate::explicit::{
    Blocks, Point, Sizes, Trapezoids, active_hessian, add_one_index, from_triangle, keep,
    scratch_lens, square_product, trapezoid_product, two_electron,
};
use crate::hessian::{Hessian, Meter};
use crate::orbital_pairs::Pairs;
use crate::relaxed_hessian::{RelaxedHessian, Responding, Response};
use crate::zvector::{BlockSpans, Lambda, response_tolerance_for};
use crate::{OP_N, OP_T, as_i32, relative, seeded};

const GPU0: usize = 0;
/// `[casscf] response_tolerance`'s default: the bound on a column's
/// unreduced residual.
pub const TOLERANCE: f64 = 1e-10;
/// A trapezoid's most bytes, and the ring's.
const RING: usize = 32 << 20;
/// The host columns' chunk, in doubles.
const CHUNK: usize = 4 << 20;

/// A converged CASSCF and its CP columns' right-hand sides.
pub struct State {
    pub fit: Fit,
    pub s: Sizes,
    pub sets: (StringSet, StringSet),
    pub c: Vec<f64>,
    pub h: Vec<f64>,
    pub e_nuc: f64,
    pub ci: Vec<f64>,
    pub energies: Vec<f64>,
    pub weights: Vec<f64>,
    /// `df_hessian`'s rows: over the pairs, the CI rows and Θ.
    pub rhs: [Vec<f64>; 3],
    /// The columns a product takes at once.
    pub k: usize,
    /// Whether the matrix is checked against the public triangle too.
    pub triangle: bool,
}

impl State {
    pub fn columns(&self) -> usize {
        self.rhs[0].len() / self.s.pairs()
    }
}

/// One way's solve.
#[derive(Clone, Default)]
pub struct Solved {
    pub seconds: f64,
    /// The orbital products', within it.
    pub orbital: f64,
    /// The block products, and the columns in them, the probe's among them.
    pub products: usize,
    pub columns: usize,
    /// The CP columns' own products of H̃, as `hessian.json` counts them.
    pub counted: usize,
    /// The largest unreduced residual by its own operator.
    pub residual: f64,
    /// Λ's largest difference from today's, of today's largest element.
    pub off: f64,
    /// The largest unreduced residual by today's operator at this Λ, and
    /// the products a correction took.
    pub cross: (f64, usize),
    lambda: [Vec<f64>; 3],
}

/// One way's product over a block of `k` seeded columns.
#[derive(Clone, Default)]
pub struct Producted {
    pub seconds: f64,
    /// Against today's, of today's largest element.
    pub error: f64,
}

#[derive(Clone, Default)]
pub struct Measured {
    /// Today's build of H_act and the diagonal.
    pub today_build: f64,
    /// The explicit build: B's blocks, the two-electron part, the one-index
    /// terms, and the trapezoids' way down.
    pub build: [f64; 4],
    pub products: [Producted; 3],
    pub solves: [Solved; 3],
    /// |H − Hᵀ| and the diagonal against today's, of H's largest element.
    pub asymmetry: f64,
    pub diagonal: f64,
    /// H against the one over `EriManager::orbital_hessian`'s triangle.
    pub triangle: Option<f64>,
    /// Bytes: the square, the build's scratch beside it, the trapezoids,
    /// today's store with B, and today's block.
    pub square: u64,
    pub scratch: u64,
    pub host: u64,
    pub today: (u64, u64),
}

struct Spans {
    c: Span<f64>,
    h: Span<f64>,
    vectors: Span<f64>,
    ints: [Span<f64>; 4],
    gamma: Span<f64>,
    gamma2: Span<f64>,
    matrices: [Span<f64>; 4],
    fock: Span<f64>,
    rdm: Span<f64>,
    store: Span<f64>,
    block: fitted::Block,
    strings: StringSpans,
    sigmas: (SigmaSpans, SigmaSpans),
    active_space: ActiveSpaceScratch<Span<f64>>,
    response: Response,
    solver: BlockSpans,
    square: Span<f64>,
    occ: Span<f64>,
    rot: Span<f64>,
    scratch: [Span<f64>; 5],
    own: [Span<f64>; 4],
    ring: Span<f64>,
    x: [Span<f64>; 2],
    slab: Span<f64>,
    h_energy: Span<f64>,
    h_sigma: Span<f64>,
    h_hessian: Span<f64>,
    io: Span<f64>,
    slabs: Vec<Span<f64>>,
}

fn layout(s: &State) -> Result<(Spans, Layout, Layout)> {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let (d, p) = (&mut device, &mut pinned);
    let Sizes { m, nc, a, q } = s.s;
    let n = s.fit.dims.n_ao;
    let (count, roots, k) = (s.s.pairs(), s.weights.len(), s.k);
    let dim = s.sets.0.count() * s.sets.1.count();
    let (m2a2, a4) = (m * m * a * a, a.pow(4));
    let sigmas = (
        SigmaSpans::new(d, &s.sets.0, &s.sets.1)?,
        SigmaSpans::new(d, &s.sets.0, &s.sets.1)?,
    );
    let response = Response::new(
        d,
        p,
        &sigmas.0,
        (&s.sets.0, &s.sets.1),
        (m, nc, a),
        (roots, k),
    )
    .deflating(d, p);
    let cut = Trapezoids::within(count, RING);
    let most = cut.cuts().map(|(_, r, c)| r * c).max().unwrap_or(0);
    let spans = Spans {
        c: d.span(n * m),
        h: d.span(n * n),
        vectors: d.span(dim * roots),
        ints: [a * a, a4, m2a2, m2a2].map(|len| d.span(len)),
        gamma: d.span(a * a),
        gamma2: d.span(a4),
        matrices: [m * m, m * m, m * m, count].map(|len| d.span(len)),
        fock: d.span(fock::scratch_len(n, m, a)),
        rdm: d.span(rdm::scratch_len(a, dim)),
        store: d.span(fitted::store_len(n, m, nc, a)),
        block: fitted::Block::new(d, (n, m, nc, a), k),
        strings: StringSpans::new(d, p, &s.sets, true),
        active_space: EriManager::active_space_scratch(d, &s.fit.dims, (m, a)),
        response,
        solver: BlockSpans::new(d, p, (count, roots, dim), k),
        square: d.span(count * count),
        occ: d.span(q * m * s.s.occ()),
        rot: d.span(q * s.s.rot() * s.s.rot()),
        scratch: scratch_lens(&s.s).map(|len| d.span(len)),
        own: [m * m, n * m, a4, m2a2].map(|len| d.span(len)),
        ring: d.span(most.max(CHUNK.max(count))),
        x: [(); 2].map(|()| d.span(count * k)),
        slab: p.span(q * a * m),
        h_energy: p.span(2),
        h_sigma: p.span(sigmas.0.staging_len()),
        h_hessian: p.span(fitted::host_len(m, nc, a)),
        io: p.span(CHUNK.max(count)),
        slabs: cut.cuts().map(|(_, r, c)| p.span(r * c)).collect(),
        sigmas,
    };
    Ok((spans, device, pinned))
}

pub struct Output {
    spans: Option<Spans>,
    made: Option<Measured>,
}

struct Alone {
    ledger: Ledger,
    locks: Locks,
    state: Arc<State>,
    eri: Slot<Eri>,
    response: Slot<Output>,
}

impl Bus for Alone {
    type Shared = Arc<State>;
    fn shared(&self) -> &Arc<State> {
        &self.state
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

impl EriBus for Alone {
    fn fit(shared: &Arc<State>) -> &Fit {
        &shared.fit
    }
    fn eri(&self) -> &Slot<Eri> {
        &self.eri
    }
}

type Io<'l> = Option<PinnedScratch<'l, f64>>;

fn up(gpu: &GpuResources, from: &[f64], to: &mut PartMut<'_, f64>, io: &mut Io<'_>) -> Status {
    let mut end = io.take().expect("the host end is home");
    let most = end.len();
    for (at, run) in from.chunks(most).enumerate() {
        end[..run.len()].copy_from_slice(run);
        let to = &mut part_mut(to, at * most, run.len());
        end = turn_read!(gpu.stream().upload(to, end)?)?;
    }
    *io = Some(end);
    Ok(())
}

fn down(gpu: &GpuResources, from: &impl DeviceSlice<f64>, io: &mut Io<'_>) -> Result<Vec<f64>> {
    let mut end = io.take().expect("the host end is home");
    let most = end.len();
    let mut out = Vec::with_capacity(from.len());
    for at in (0..from.len()).step_by(most) {
        let run = most.min(from.len() - at);
        end = turn_read!(gpu.stream().download(end, &part(from, at, run))?)?;
        out.extend_from_slice(&end[..run]);
    }
    *io = Some(end);
    Ok(out)
}

fn whole<'p>(of: &'p DeviceScratch<'_, f64>) -> Part<'p, f64> {
    part(of, 0, of.len())
}

fn all<'p>(of: &'p mut DeviceScratch<'_, f64>) -> PartMut<'p, f64> {
    let len = of.len();
    part_mut(of, 0, len)
}

/// The point every way is taken at.
#[derive(Clone, Copy)]
struct At<'p> {
    s: &'p State,
    eri: &'p EriManager,
    c: Part<'p, f64>,
    h: Part<'p, f64>,
    vectors: Part<'p, f64>,
    sets: (&'p DeviceStringSet<'p>, &'p DeviceStringSet<'p>),
    sigma: &'p Sigma<'p>,
    ints: &'p ActiveSpaceInto<'p>,
    rdms: (Part<'p, f64>, Part<'p, f64>),
    fock: &'p Matrices<'p>,
}

/// H written out, its tenants.
struct Written<'t, 'l> {
    square: &'t mut DeviceScratch<'l, f64>,
    occ: DeviceScratch<'l, f64>,
    rot: DeviceScratch<'l, f64>,
    scratch: [DeviceScratch<'l, f64>; 5],
    own: [DeviceScratch<'l, f64>; 4],
    ring: &'t mut DeviceScratch<'l, f64>,
}

/// H into `t.square`, its stages' seconds into `made`; the host's share of
/// it back, where the triangle is asked for.
fn write_out(
    at: &At<'_>,
    held: &mut Held<'_>,
    t: &mut Written<'_, '_>,
    io: &mut Io<'_>,
    made: &mut Measured,
) -> Status {
    let (s, sizes) = (at.s, at.s.s);
    let Sizes { m, nc, a, q } = sizes;
    let (n, count) = (s.fit.dims.n_ao, sizes.pairs());
    let (o, r) = (sizes.occ(), sizes.rot());
    held.gpu(GPU0).stream().sync()?;
    let start = Instant::now();
    let c_occ = part(&at.c, 0, n * o);
    let c_rot = part(&at.c, n * nc, n * r);
    for (left, right, into) in [
        ((c_occ, o), (at.c, m), all(&mut t.occ)),
        ((c_rot, r), (c_rot, r), all(&mut t.rot)),
    ] {
        at.eri.transform(
            &s.fit.dims,
            &s.fit.basis,
            held,
            left,
            right,
            (Some(into), &mut []),
        )?;
    }
    held.gpu(GPU0).stream().sync()?;
    made.build[0] = start.elapsed().as_secs_f64();

    let start = Instant::now();
    let gpu = held.gpu(GPU0);
    let blocks = Blocks {
        occ: part(&t.occ, 0, q * m * o),
        rot: part(&t.rot, 0, q * r * r),
    };
    let [s0, s1, s2, s3, s4] = &mut t.scratch;
    let (mut s0, mut s1, mut s2, mut s3, mut s4) = (all(s0), all(s1), all(s2), all(s3), all(s4));
    two_electron(
        gpu,
        &sizes,
        &blocks,
        &at.rdms.0,
        [&mut s0, &mut s1, &mut s2, &mut s3, &mut s4],
        &mut all(t.square),
    )?;
    gpu.stream().sync()?;
    made.build[1] = start.elapsed().as_secs_f64();

    let start = Instant::now();
    let [h_mo, half, big, h_act] = &mut t.own;
    congruence(
        gpu,
        (m, n, n, m),
        (OP_T, &at.c),
        &at.h,
        (OP_N, &at.c),
        (1.0, 0.0),
        half,
        h_mo,
    )?;
    active_hessian(
        gpu,
        &sizes,
        &at.rdms.1,
        (
            &part(&at.ints.ppaa, 0, m * m * a * a),
            &part(&at.ints.papa, 0, m * m * a * a),
        ),
        &mut all(big),
        &mut all(h_act),
    )?;
    let host = Point {
        h: &down(gpu, h_mo, io)?,
        inactive: &down(gpu, &at.fock.inactive, io)?,
        active: &down(gpu, &at.fock.active, io)?,
        generalized: &down(gpu, &at.fock.generalized, io)?,
        gamma: &down(gpu, &at.rdms.0, io)?,
        h_act: &down(gpu, h_act, io)?,
    };
    let pairs = Pairs::new(m, nc, a)?;
    let width = (CHUNK / count).clamp(1, count);
    for first in (0..count).step_by(width) {
        let len = count * width.min(count - first);
        let mut end = io.take().expect("the host end is home");
        end[..len].fill(0.0);
        add_one_index(&sizes, &pairs, &host, first, &mut end[..len]);
        *io = Some(turn_read!(
            gpu.stream().upload(&mut part_mut(t.ring, 0, len), end)?
        )?);
        fb_recipes::axpy(
            gpu,
            1.0,
            &part(t.ring, 0, len),
            &mut part_mut(t.square, count * first, len),
        )?;
    }
    gpu.stream().sync()?;
    made.build[2] = start.elapsed().as_secs_f64();

    if s.triangle {
        let gamma = host.gamma;
        let mut other = vec![0.0; count * count];
        add_one_index(&sizes, &pairs, &host, 0, &mut other);
        let store = public_triangle(at, held, &mut all(&mut t.scratch[0]), io)?;
        let two = from_triangle(&sizes, &pairs, gamma, &store);
        other.iter_mut().zip(&two).for_each(|(x, y)| *x += y);
        let mine = down(held.gpu(GPU0), t.square, io)?;
        made.triangle = Some(relative(&mine, &other));
    }
    Ok(())
}

/// The MO store and `EriManager::orbital_hessian`'s triangle over the core
/// and active orbitals against the active and virtual ones, C's active
/// columns given twice, through `c`.
fn public_triangle(
    at: &At<'_>,
    held: &mut Held<'_>,
    c: &mut PartMut<'_, f64>,
    io: &mut Io<'_>,
) -> Result<Vec<f64>> {
    let (s, sizes) = (at.s, at.s.s);
    let (n, o, v) = (s.fit.dims.n_ao, sizes.occ(), sizes.rot());
    let host = down(held.gpu(GPU0), &at.c, io)?;
    let twice = [&host[..n * o], &host[n * sizes.nc..]].concat();
    if c.len() < twice.len() {
        return Err(Error::numerical("no room for C's two runs"));
    }
    up(held.gpu(GPU0), &twice, c, io)?;
    let lens = EriManager::mo_store_lens(sizes.q, (o, v))
        .ok_or_else(|| Error::numerical("the MO store's lengths"))?;
    let [mut oo, mut vo, mut vv, mut chunk] = lens.map(|len| vec![0.0; len]);
    at.eri.mo_store(
        (&s.fit.dims, &s.fit.basis),
        held,
        (part(c, 0, twice.len()), o, v),
        &mut chunk,
        (&mut oo, &mut vo, &mut vv),
    )?;
    let mut store = vec![0.0; triangle_len(o * v)];
    (at.eri).orbital_hessian(&s.fit.dims, held, (o, v), (&oo, &vo, &vv), &mut store)?;
    Ok(store)
}

/// What every way's solve runs on.
struct Solving<'t, 'l> {
    response: &'t mut Sigma<'l>,
    responding: &'t mut Responding<'l>,
    solver: &'t mut crate::zvector::BlockTenants<'l>,
    diagonal: &'t [f64],
}

/// The CP columns over `hessian`, Λ and its residuals; then `checks`' Λs on
/// the same operator, each as a start, whose residual is the operator's.
fn solve(
    at: &At<'_>,
    held: &mut Held<'_>,
    on: &mut Solving<'_, '_>,
    mut hessian: Hessian<'_>,
    checks: &mut [&mut Solved],
) -> Result<Solved> {
    let (s, m, a) = (at.s, at.s.s.m, at.s.s.a);
    let meter = Rc::new(Meter::default());
    hessian.meter = Rc::clone(&meter);
    held.gpu(GPU0).stream().sync()?;
    let start = Instant::now();
    let mut relaxed = RelaxedHessian::new(
        hessian,
        held,
        (at.sigma, &mut *on.response),
        at.sets,
        (&s.energies, &s.weights, at.vectors),
        (
            part(&at.fock.inactive, 0, m * m),
            part(&at.ints.ppaa, 0, m * m * a * a),
            part(&at.ints.papa, 0, m * m * a * a),
        ),
        &mut *on.responding,
    )?
    .response_tolerance(response_tolerance_for(TOLERANCE));
    let columns = s.columns();
    let [orbital, ci, theta] = &s.rhs;
    let mut one = |held: &mut Held<'_>, from: Option<&[Vec<f64>; 3]>| -> Result<_> {
        let mut lambda = [orbital.len(), ci.len(), theta.len()].map(|len| vec![0.0; len]);
        let (mut products, mut residuals) = (vec![0; columns], vec![0.0; columns]);
        let [o, c, t] = &mut lambda;
        on.solver.solve(
            held,
            &mut relaxed,
            (orbital, ci, theta),
            on.diagonal,
            TOLERANCE,
            None,
            from.map(|[o, c, t]| (&o[..], &c[..], &t[..])),
            &mut Lambda {
                orbital: o,
                ci: c,
                theta: t,
                products: &mut products,
                residuals: &mut residuals,
            },
        )?;
        let worst = residuals.iter().fold(0.0, |w: f64, r| w.max(*r));
        Ok((lambda, products.iter().sum::<usize>(), worst))
    };
    let (lambda, counted, residual) = one(held, None)?;
    held.gpu(GPU0).stream().sync()?;
    let done = Solved {
        seconds: start.elapsed().as_secs_f64(),
        orbital: meter.seconds.get(),
        products: meter.products.get(),
        columns: meter.columns.get(),
        counted,
        residual,
        off: 0.0,
        cross: (residual, 0),
        lambda,
    };
    for check in checks {
        let (_, products, residual) = one(held, Some(&check.lambda))?;
        check.cross = (residual, products);
        check.off = (check.lambda.iter().zip(&done.lambda))
            .filter(|(_, y)| max_abs(y) > 0.0)
            .map(|(x, y)| relative(x, y))
            .fold(0.0, f64::max);
    }
    Ok(done)
}

/// The seconds of one product over the seeded block in `x`, into `y`, after
/// one untimed for the library's first use.
fn timed(
    held: &mut Held<'_>,
    h: &mut Hessian<'_>,
    k: usize,
    x: &DeviceScratch<'_, f64>,
    y: &mut DeviceScratch<'_, f64>,
) -> Result<f64> {
    let columns: Vec<usize> = (0..k).collect();
    h.apply(held, &columns, &whole(x), &mut all(y), false)?;
    let first = h.meter.seconds.get();
    h.apply(held, &columns, &whole(x), &mut all(y), false)?;
    Ok(h.meter.seconds.get() - first)
}

#[derive(Clone, Copy)]
struct ResponseStep;

impl Step<Alone> for ResponseStep {
    const NAME: &'static str = "response";
    type Output = Output;
    type Reads = (EriStep,);
    type Request = ();

    fn slot(bus: &Alone) -> &Slot<Output> {
        &bus.response
    }

    fn placement(_: &Arc<State>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Arc<State>, _: usize, on: &mut Demands<'_, Alone, Self>) {
        let (d, ring) = (&s.fit.dims, 2);
        let Sizes { m, a, .. } = s.s;
        let (o, r) = (s.s.occ(), s.s.rot());
        let mut calls = vec![
            EriManager::active_space_least(d, (m, a), ring),
            EriManager::jk_least(d, (Some(o), 1), PassSize::new(2 * s.k, ring)),
            EriManager::transform_least(d, (o, m)),
            EriManager::transform_least(d, (r, r)),
        ];
        if s.triangle {
            calls.push(EriManager::mo_store_least(d, (o, r)));
            calls.push(EriManager::orbital_hessian_least((o, r), ring));
        }
        let most = (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriStep, most.0, most.1);
    }

    fn mem_budget(s: &Arc<State>, budget: &Budget<'_>) -> Result<Output> {
        let (spans, device, pinned) = layout(s)?;
        budget.scratch(GPU0, Kind::Device, device.bytes());
        budget.scratch(GPU0, Kind::Pinned, pinned.bytes());
        budget.locks(
            std::iter::once(LockId::Manager(ManagerId::Eri))
                .chain((0..budget.gpus()).map(LockId::Gpu)),
        );
        Ok(Output {
            spans: Some(spans),
            made: None,
        })
    }

    fn compute(
        out: &mut Output,
        view: &View<'_, Alone, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s: &State = view.shared();
        let eri = &view.read(EriStep).manager;
        let t = out.spans.take().expect("laid out once");
        out.made = Some(run(s, eri, t, held, lease)?);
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

fn run(
    s: &State,
    eri: &EriManager,
    t: Spans,
    held: &mut Held<'_>,
    lease: &Lease<'_>,
) -> Result<Measured> {
    let sizes = s.s;
    let Sizes { m, nc, a, q } = sizes;
    let (n, count) = (s.fit.dims.n_ao, sizes.pairs());
    let on = (&s.fit.dims, &s.fit.basis);
    let dev = |span: Span<f64>| lease.device(GPU0, span);
    let pin = |span: Span<f64>| lease.pinned(GPU0, span);
    let mut made = Measured::default();

    // The point: `fb_mcscf::df_hessian::cp::pass`'s calls.
    let strings = (t.strings).carve(held.gpu(GPU0).stream(), &s.sets, lease)?;
    let sets = (&strings.0, strings.1.as_ref().unwrap_or(&strings.0));
    let mut io = Some(pin(t.io));
    let (mut c, mut h, mut vectors) = (dev(t.c), dev(t.h), dev(t.vectors));
    for (from, to) in [(&s.c, &mut c), (&s.h, &mut h), (&s.ci, &mut vectors)] {
        if from.len() != to.len() {
            return Err(Error::numerical(format!(
                "an operand of {} doubles, not {}",
                from.len(),
                to.len()
            )));
        }
        up(held.gpu(GPU0), from, &mut all(to), &mut io)?;
    }
    let [mut h_eff, mut eri4, mut ppaa, mut papa] = t.ints.map(dev);
    let mut ints = ActiveSpaceInto {
        h_eff: all(&mut h_eff),
        eri: all(&mut eri4),
        ppaa: all(&mut ppaa),
        papa: all(&mut papa),
    };
    let e_core = eri.active_space(
        on.0,
        on.1,
        held,
        (whole(&h), whole(&c), m),
        (nc, a),
        s.e_nuc,
        (&mut t.active_space.carve(lease), &mut pin(t.slab)),
        &mut ints,
    )?;
    let mut sigma = t.sigmas.0.carve(lease, GPU0);
    let mut response = t.sigmas.1.carve(lease, GPU0);
    let gpu = held.gpu(GPU0);
    let (h_h, h_e) = (
        down(gpu, &ints.h_eff, &mut io)?,
        down(gpu, &ints.eri, &mut io)?,
    );
    drop(sigma.set_integrals(gpu.stream(), e_core, &h_h, &h_e, pin(t.h_sigma))?);
    let (mut gamma, mut gamma2) = (dev(t.gamma), dev(t.gamma2));
    rdm::rdm12(
        gpu,
        sets,
        CiLayout::Full,
        &s.weights,
        &vectors,
        &mut gamma,
        &mut gamma2,
        &mut dev(t.rdm),
    )?;
    let [mut f_i, mut f_a, mut f, mut g] = t.matrices.map(dev);
    let mut matrices = Matrices {
        inactive: all(&mut f_i),
        active: all(&mut f_a),
        generalized: all(&mut f),
        gradient: all(&mut g),
    };
    fock::build(
        eri,
        on,
        held,
        (whole(&h), whole(&c), m),
        (nc, a),
        (e_core, &ints),
        (whole(&gamma), whole(&gamma2)),
        (&mut dev(t.fock), pin(t.h_energy)),
        &mut matrices,
    )?;
    let at = At {
        s,
        eri,
        c: whole(&c),
        h: whole(&h),
        vectors: whole(&vectors),
        sets,
        sigma: &sigma,
        ints: &ints,
        rdms: (whole(&gamma), whole(&gamma2)),
        fock: &matrices,
    };

    // Today's H, whose diagonal preconditions every way.
    held.gpu(GPU0).stream().sync()?;
    let start = Instant::now();
    let (mut store, mut blocking) = (dev(t.store), t.block.carve(lease));
    let (today, diagonal) = fitted::Hessian::new(
        eri,
        on,
        held,
        (at.h, at.c, m),
        (nc, a),
        at.ints,
        at.rdms,
        at.fock,
        (&mut store, pin(t.h_hessian)),
    )?;
    let today = RefCell::new(today.block(&mut blocking));
    held.gpu(GPU0).stream().sync()?;
    made.today_build = start.elapsed().as_secs_f64();
    let diagonal = &diagonal[..count];

    // H written out, then down.
    let (mut square, mut ring) = (dev(t.square), dev(t.ring));
    made.scratch = 8
        * (q * m * sizes.occ()
            + q * sizes.rot().pow(2)
            + scratch_lens(&sizes).iter().sum::<usize>()
            + m * m
            + n * m
            + a.pow(4)
            + (m * a).pow(2)) as u64;
    write_out(
        &at,
        held,
        &mut Written {
            square: &mut square,
            occ: dev(t.occ),
            rot: dev(t.rot),
            scratch: t.scratch.map(dev),
            own: t.own.map(dev),
            ring: &mut ring,
        },
        &mut io,
        &mut made,
    )?;
    let cut = Trapezoids::within(count, RING);
    let mut slabs: Vec<Io<'_>> = t.slabs.into_iter().map(|span| Some(pin(span))).collect();
    let start = Instant::now();
    keep(
        held.gpu(GPU0),
        &cut,
        &whole(&square),
        &mut slabs,
        &mut all(&mut ring),
    )?;
    made.build[3] = start.elapsed().as_secs_f64();
    made.square = 8 * (count * count) as u64;
    made.host = 8 * cut.len() as u64;
    made.today = (
        8 * (q * s.fit.dims.n_col + m * m * (1 + a * a)) as u64,
        8 * (s.k * fitted::block_least(n, m, nc, a)) as u64,
    );

    // H's own checks: its diagonal and its symmetry.
    {
        let gpu = held.gpu(GPU0);
        let stride = as_i32(count + 1)?;
        let mut to = part_mut(&mut ring, 0, count);
        gpu.stream()
            .copy_2d(&mut to, 1, &whole(&square), stride, 1, as_i32(count)?)?;
        made.diagonal = relative(&down(gpu, &to, &mut io)?, diagonal);
        let h = down(gpu, &whole(&square), &mut io)?;
        let mut worst = 0.0_f64;
        for j in 0..count {
            for i in 0..j {
                worst = worst.max((h[i + count * j] - h[j + count * i]).abs());
            }
        }
        made.asymmetry = worst / max_abs(&h);
    }

    // One product over a seeded block, each way.
    let [mut x, mut y] = t.x.map(dev);
    let block = seeded(7858, count * s.k);
    up(held.gpu(GPU0), &block, &mut all(&mut x), &mut io)?;
    let (written, mut ring) = (whole(&square), all(&mut ring));
    let mut today = Hessian::new(move |held, columns, x, y| {
        let mut h = today.borrow_mut();
        h.apply(held, columns, x, y, false)
    });
    let mut card = Hessian::new(|held, columns, x, y| {
        square_product(held.gpu(GPU0), &written, count, columns.len(), x, y)
    });
    let (cut, slabs, ring) = (&cut, &mut slabs, &mut ring);
    let mut host = Hessian::new(move |held, columns, x, y| {
        trapezoid_product(held.gpu(GPU0), cut, slabs, ring, columns.len(), x, y)
    });
    let mut reference = Vec::new();
    for (h, p) in [&mut today, &mut card, &mut host]
        .into_iter()
        .zip(&mut made.products)
    {
        p.seconds = timed(held, h, s.k, &x, &mut y)?;
        let got = down(held.gpu(GPU0), &y, &mut io)?;
        if reference.is_empty() {
            reference = got;
        } else {
            p.error = relative(&got, &reference);
        }
    }

    // The CP columns, each way, today's last: the explicit ways' Λ are
    // then checked on its operator.
    let mut responding = t.response.carve(lease);
    let mut solver = t.solver.carve(lease);
    let mut on = Solving {
        response: &mut response,
        responding: &mut responding,
        solver: &mut solver,
        diagonal,
    };
    let mut card = solve(&at, held, &mut on, card, &mut [])?;
    let mut host = solve(&at, held, &mut on, host, &mut [])?;
    let now = solve(&at, held, &mut on, today, &mut [&mut card, &mut host])?;
    made.solves = [now, card, host];
    Ok(made)
}

/// `state`'s CP columns each way, on the first card in a ledger of its own.
///
/// # Errors
/// The caps', the plan's budget and its execution.
pub fn measure(state: &Arc<State>) -> Result<Measured> {
    fb_core_gpu::check_library().map_err(Error::config)?;
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real)?;
    let bus = Arc::new(Alone {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        state: Arc::clone(state),
        eri: Slot::new(),
        response: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriStep);
    dag.add(ResponseStep);
    let plan: Plan<Alone> = dag.build(bus)?;
    let executor = Executor::new(2);
    plan.budget(&executor)?;
    plan.execute(&executor)?;
    let made = plan.output(ResponseStep).made.clone();
    made.ok_or_else(|| Error::numerical("nothing was measured"))
}

//! The step that makes the PC-QD product's and the rotation terms' parts at
//! one width, today's or a batch's, and its plan: `directions/step.rs` over
//! every root, with the blocks' refusals and the partnered rerun.

use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSpans};
use fb_core::error_handling::{Error, ErrorKind, Result, Status};
use fb_core::primitives::chunk_ranges;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceScratch, Kind, Layout, Lease, Ledger, LockId, ManagerId,
    PinnedScratch, Span,
};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, OP_T, Part, part, part_mut, split_at_mut,
    syevd_lwork,
};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_core_gpu::turn_read;
use fb_hessian_levers::{Eri, EriBus, EriStep, Fit};
use fb_integrals::df_eri::EriManager;
use fb_mcscf::derivative;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mrpt::class::Batch;
use fb_mrpt::intermediates::Lowerings;
use fb_mrpt::nevpt2::hessian::{accumulate, rotation_scratch, rotation_terms};
use fb_mrpt::nevpt2::hessian_product::{
    QdPcHessianProduct, pc_hessian_product_pool, product_len, qd_pc_hessian_product,
    qd_pc_hessian_product_scratch,
};
use fb_mrpt::nevpt2::hessian_tangents::{qd_tangents, qd_tangents_scratch};
use fb_mrpt::nevpt2::pc_adjoint::HeldPool;
use fb_recipes::congruence;

use crate::rotation::{self, Terms, read};
use crate::state::State;
use crate::transform::{Extents, one_index, one_index_adjoint, one_index_adjoint_symmetric};
use crate::walk::{self, Rows, Source};

const GPU0: usize = 0;

/// How the directions are taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Width {
    /// Every coordinate's Ḃ and product held, as `nevpt2_hessian_response`.
    Today,
    /// So many directions a batch.
    Batch(usize),
    /// Direction 0 alone with direction 1 as its partner: a rerun of two
    /// coordinates refused alone, `pc_qd.rs`'s one reader of a second Ḃ.
    Partnered,
}

/// The mark of a product's refusal of a direction's blocks
/// (`steps/src/steps/nevpt2/hessian/pc_qd.rs`).
const BLOCKS: &str = "Eq. qd-pcfail";
/// The least t*, bohr, a Schur lift may reach the cut within
/// (`steps/src/steps/nevpt2/hessian/mod.rs`).
const LIFT_BOUND: f64 = 1e-3;

/// The seconds of each stage, to the device's end.
#[derive(Clone, Copy, Debug, Default)]
pub struct Seconds {
    /// The first walk, with the tangents on it.
    pub tangents: f64,
    /// Ḃ_J from W_J, and X(t_J).
    pub form: f64,
    pub product: f64,
    /// The gemms over the small stacks, and O*_B.
    pub pairing: f64,
    /// The walks that pair.
    pub walks: f64,
    pub rotation: f64,
}

impl Seconds {
    #[must_use]
    pub fn total(&self) -> f64 {
        self.tangents + self.form + self.product + self.pairing + self.walks + self.rotation
    }
}

/// What a plan makes for itself that its product then reads: B over the
/// orbitals, and the tangents' stacks. Two plans' differ by round-off, which
/// today's product amplifies (`directions_qd.md`), so a width is held
/// against today's at one plan's.
#[derive(Clone)]
pub struct Inputs {
    b_mo: Vec<f64>,
    h_dot: Vec<f64>,
    kappa: Vec<f64>,
    c_dot: Vec<f64>,
}

/// Another plan's inputs a run takes in place of its own.
#[derive(Clone)]
pub enum Given {
    Own,
    /// B alone; the tangents are the run's own.
    Tensor(Arc<Inputs>),
    All(Arc<Inputs>),
}

/// What a run leaves on the host.
#[derive(Clone)]
pub struct Made {
    /// The product's part and the rotation terms', `k × k` column-major.
    pub hvp: Vec<f64>,
    pub rotation: Terms,
    pub seconds: Seconds,
    /// Device bytes held through the stages, and the region they take in
    /// turn; pinned bytes and the walks' heap slabs.
    pub held: u64,
    pub scratch: u64,
    pub host: u64,
    pub walks: usize,
    pub adjoints: usize,
    /// The largest difference of O*_B by its symmetric form, relative to
    /// its largest element; 0 for today's.
    pub asymmetry: f64,
    /// The smallest Schur-lift step t* over the directions, bohr.
    pub lift_step: f64,
    /// The step's scopes: each one's name, closes, seconds and host waits.
    pub scopes: Vec<(&'static str, u64, f64, u64)>,
    /// The run's inputs, kept at [`Width::Today`].
    pub inputs: Option<Arc<Inputs>>,
}

/// The operands on gpu0 through every stage.
struct Point<T> {
    c: T,
    h_mo: T,
    b_mo: T,
    vectors: T,
    zc: T,
    h_bar: T,
    lambda: T,
    m1: T,
    q_t: T,
    lambda_o: T,
    lambda_c: T,
}

/// The coordinates' stacks, k columns each.
struct Stacks<T> {
    h_dot: T,
    kappa: T,
    kappa_nr: T,
    c_dot: T,
    lambda_q: T,
    /// T = τ + κ and X(t), a batch's alone.
    t: T,
    x_t: T,
}

struct Spans {
    strings: StringSpans,
    sigma: SigmaSpans,
    point: Point<Span<f64>>,
    stacks: Stacks<Span<f64>>,
    walk: derivative::Spans,
    /// Ḃ (and the next W in its place) and the products, a width's.
    b_dot: Span<f64>,
    products: Span<f64>,
    pairing: Span<f64>,
    info: Span<i32>,
    work: Span<f64>,
    io: Span<f64>,
    end: Span<f64>,
    h_info: Span<i32>,
    h_work: Span<f64>,
    lwork: usize,
    /// Device bytes before `work`, and its own; pinned.
    bytes: [usize; 3],
}

/// The lengths the stages index by.
#[derive(Clone, Copy)]
struct Lens {
    n: usize,
    m2: usize,
    bq: usize,
    x: usize,
    k: usize,
    /// Every root's determinants, and one's.
    rd: usize,
    n_det: usize,
    count: usize,
    e: Extents,
    width: usize,
    today: bool,
    partnered: bool,
}

impl Lens {
    fn new(s: &State, width: Width) -> Result<Lens> {
        let (m, q, k) = (s.f.n_mo(), s.fit.dims.n_aux, s.q.k());
        let count = Pairs::new(m, s.f.counts.core, s.f.counts.act)?.count();
        Ok(Lens {
            n: s.fit.dims.n_ao,
            m2: m * m,
            bq: q * m * m,
            x: s.n_x(),
            k,
            rd: s.vectors.len(),
            n_det: s.vectors.len() / s.weights.len(),
            count,
            e: Extents::new(m, q),
            width: match width {
                Width::Today => k,
                Width::Batch(b) => b.min(k),
                Width::Partnered => 2,
            },
            today: width == Width::Today,
            partnered: width == Width::Partnered,
        })
    }
}

fn layout(s: &State, width: Width, lwork: usize) -> Result<(Spans, Layout, Layout)> {
    let l = Lens::new(s, width)?;
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let (f, q) = (&s.f, l.e.q);
    let strings = StringSpans::new(&mut device, &mut pinned, &s.sets, true);
    let sigma = SigmaSpans::new(&mut device, &s.sets.0, &s.sets.1)?;
    let orbitals = (l.e.m, f.counts.core, f.counts.act);
    let walk = derivative::Spans::new(
        (&mut device, &mut pinned),
        &s.fit.dims,
        &sigma,
        orbitals,
        (1, 1),
    );
    let mut dev = |len: usize| device.span::<f64>(len);
    let point = Point {
        c: dev(l.n * l.e.m),
        h_mo: dev(l.m2),
        b_mo: dev(l.bq),
        vectors: dev(l.rd),
        zc: dev(l.m2),
        h_bar: dev(l.m2),
        lambda: dev(l.bq),
        m1: dev(3 * q * q),
        q_t: dev(l.x * l.k),
        lambda_o: dev(l.x * l.count),
        lambda_c: dev(l.x * l.rd),
    };
    let own = if l.today { 0 } else { l.k * l.m2 };
    let stacks = Stacks {
        h_dot: dev(l.k * l.m2),
        kappa: dev(l.k * l.m2),
        kappa_nr: dev(l.k * l.m2),
        c_dot: dev(l.k * l.rd),
        lambda_q: dev(l.k * l.count),
        t: dev(own),
        x_t: dev(own),
    };
    let b_dot = dev(l.width * l.bq);
    let products = dev(l.width * product_len(f, l.rd));
    let pairing = dev(l.k * l.k);
    let info = device.span(1);
    let held = device.bytes();

    let run = walk::scratch_len(l.e.m, q);
    let n = s.weights.len();
    let (tangent, tangent_host) = qd_tangents_scratch(f, l.n_det, n, 3)?;
    let product = qd_pc_hessian_product_scratch(f, &sigma, n, l.width, (Batch::Budget, lwork))?;
    let (rotation, rotation_host) = match l.today {
        true => rotation_scratch(f, l.k),
        false => (rotation::scratch_len(l.e, l.k), l.k * l.k),
    };
    let most = [
        run + 3 * (2 * l.m2 + l.bq + l.rd) + tangent,
        product.0,
        run + 3 * l.width,
        (l.width + 1) * l.m2,
        rotation,
        l.n * l.n + l.n * l.e.m,
    ];
    let work = device.span(most.into_iter().max().unwrap_or(0));
    let io = [
        l.bq,
        l.x * l.count,
        l.x * l.rd,
        3 * q * q,
        l.x * l.k,
        l.k * l.m2,
    ];
    let io = pinned.span(io.into_iter().max().unwrap_or(0));
    let ends = [tangent_host, product.1, rotation_host, l.width * l.m2];
    let end = pinned.span(ends.into_iter().max().unwrap_or(0));
    let (h_info, h_work) = (pinned.span(1), pinned.span(product.2));
    let bytes = [held, device.bytes() - held, pinned.bytes()];
    let spans = Spans {
        strings,
        sigma,
        point,
        stacks,
        walk,
        b_dot,
        products,
        pairing,
        info,
        work,
        io,
        end,
        h_info,
        h_work,
        lwork,
        bytes,
    };
    Ok((spans, device, pinned))
}

/// The step's output: its plan's spans until it runs, then what it made.
pub struct Output {
    spans: Option<Spans>,
    pool: HeldPool,
    pool_bytes: u64,
    made: Option<Made>,
}

/// The plan's bus: the manager and the step.
struct Parts {
    ledger: Ledger,
    locks: Arc<Locks>,
    shared: Shared,
    eri: Slot<Eri>,
    product: Slot<Output>,
}

/// What the plan's setup filled.
struct Shared {
    state: Arc<State>,
    width: Width,
    given: Given,
    /// The bus's own, for the solver's size query.
    locks: Arc<Locks>,
}

impl Bus for Parts {
    type Shared = Shared;
    fn shared(&self) -> &Self::Shared {
        &self.shared
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
    /// A scope's seconds are to the device's end.
    fn sync_stages(&self) -> bool {
        true
    }
}

impl EriBus for Parts {
    fn fit(shared: &Self::Shared) -> &Fit {
        &shared.state.fit
    }
    fn eri(&self) -> &Slot<Eri> {
        &self.eri
    }
}

/// The QD directions' step.
#[derive(Clone, Copy)]
struct DirectionsQdStep;

/// The carved tenants, and what the stages count.
struct Body<'a, 'g, 'h> {
    s: &'a State,
    l: Lens,
    held: &'h mut Held<'g>,
    source: Source<'a>,
    strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    point: &'a Point<DeviceScratch<'a, f64>>,
    stacks: Stacks<DeviceScratch<'a, f64>>,
    walk: derivative::Tenants<'a>,
    sigma: Sigma<'a>,
    b_dot: DeviceScratch<'a, f64>,
    products: DeviceScratch<'a, f64>,
    pairing: DeviceScratch<'a, f64>,
    info: DeviceScratch<'a, i32>,
    work: DeviceScratch<'a, f64>,
    end: Option<PinnedScratch<'a, f64>>,
    io: Option<PinnedScratch<'a, f64>>,
    h_info: Option<PinnedScratch<'a, i32>>,
    h_work: PinnedScratch<'a, f64>,
    pool: &'a HeldPool,
    lwork: usize,
    seconds: Seconds,
    walks: usize,
    adjoints: usize,
    asymmetry: f64,
    lift_step: f64,
    /// The directions refused alone, each with its message.
    refused: Vec<(usize, String)>,
}

fn whole<D: DeviceSlice<f64>>(d: &D) -> Part<'_, f64> {
    part(d, 0, d.len())
}

fn up(
    gpu: &GpuResources,
    from: &[f64],
    to: &mut impl DeviceSliceMut<f64>,
    io: &mut Option<PinnedScratch<'_, f64>>,
) -> Status {
    let mut end = io.take().expect("the host end is home");
    end[..from.len()].copy_from_slice(from);
    *io = Some(turn_read!(
        gpu.stream().upload(&mut part_mut(to, 0, from.len()), end)?
    )?);
    Ok(())
}

impl Body<'_, '_, '_> {
    /// The seconds since `start`, to the device's end.
    fn lap(&mut self, start: Instant) -> Result<f64> {
        self.held.gpu(GPU0).stream().sync()?;
        Ok(start.elapsed().as_secs_f64())
    }

    /// The first walk: `qd_tangents` an atom at a time, ḣ, κ and T into their
    /// stacks, and into the slab today's every Ḃ or the first batch's W.
    fn tangents(&mut self) -> Status {
        let l = self.l;
        let gpu = self.held.gpu(GPU0);
        let st = &mut self.stacks;
        for stack in [
            &mut st.h_dot,
            &mut st.kappa,
            &mut st.c_dot,
            &mut st.lambda_q,
            &mut st.t,
            &mut self.b_dot,
        ] {
            if stack.len() > 0 {
                gpu.stream().zero(stack)?;
            }
        }
        let p = self.point;
        let q_t = whole(&p.q_t);
        let rows = Rows { q_t, n_x: l.x };
        let first = rows.of(0..l.width);
        let run_len = walk::scratch_len(l.e.m, l.e.q);
        for atom in 0..self.s.n_atom {
            let (mut run, mut rest) = split_at_mut(&mut self.work, run_len);
            self.source
                .atom(self.held, &mut self.walk, atom, &mut run)?;
            let (h_x, tau, w) = (
                part(&run, 0, 3 * l.m2),
                part(&run, 3 * l.m2, 3 * l.m2),
                part(&run, 6 * l.m2, 3 * l.bq),
            );
            let (mut h_c, mut rest) = split_at_mut(&mut rest, 3 * l.m2);
            let (mut b_c, mut rest) = split_at_mut(&mut rest, 3 * l.bq);
            let (mut k_c, mut rest) = split_at_mut(&mut rest, 3 * l.m2);
            let (mut c_c, mut scratch) = split_at_mut(&mut rest, 3 * l.rd);
            let gpu = self.held.gpu(GPU0);
            let at = 3 * atom;
            let found = qd_tangents(
                gpu,
                &self.s.f,
                (&self.s.weights, &self.s.energies),
                (whole(&p.h_mo), whole(&p.b_mo)),
                self.strings,
                &p.vectors,
                (h_x, tau, w),
                (
                    part(&p.lambda_o, at * l.count, 3 * l.count),
                    part(&p.lambda_c, at * l.rd, 3 * l.rd),
                    // Equal weights: no pair rotates in the CP solve.
                    &[],
                    None,
                ),
                (at, true),
                (&mut h_c, &mut b_c, &mut c_c, &mut k_c),
                &mut self.end,
                &mut scratch,
            )?;
            if !found.inactive.degenerate.is_empty() {
                return Err(Error::numerical("a degenerate inactive pair: #7909's"));
            }
            let st = &mut self.stacks;
            let add = |from: Part<'_, f64>, rows: usize, to: &mut DeviceScratch<'_, f64>| {
                accumulate(gpu, (q_t, l.x), (at, 3), (from, rows), to)
            };
            add(whole(&h_c), l.m2, &mut st.h_dot)?;
            add(whole(&k_c), l.m2, &mut st.kappa)?;
            add(whole(&c_c), l.rd, &mut st.c_dot)?;
            if l.today {
                add(whole(&b_c), l.bq, &mut self.b_dot)?;
            } else {
                add(tau, l.m2, &mut st.t)?;
                add(whole(&k_c), l.m2, &mut st.t)?;
                accumulate(gpu, (first, l.x), (at, 3), (w, l.bq), &mut self.b_dot)?;
            }
        }
        // κ_nr, the CP columns in the coordinates. ċ is the tangents', ξ with
        // the roots' rotations.
        let pairs = Pairs::new(l.e.m, self.s.f.counts.core, self.s.f.counts.act)?;
        let gpu = self.held.gpu(GPU0);
        let st = &mut self.stacks;
        let from = (whole(&p.lambda_o), l.count);
        accumulate(gpu, (q_t, l.x), (0, l.x), from, &mut st.lambda_q)?;
        for i in 0..l.k {
            pairs.unpack(
                gpu,
                &part(&st.lambda_q, i * l.count, l.count),
                &mut part_mut(&mut st.kappa_nr, i * l.m2, l.m2),
            )?;
        }
        self.walks += 1;
        Ok(())
    }

    /// Ḃ_J = W_J + O(B, T_J) in the slab, and X(t_J) from it. A cubic's
    /// kept copy of Ḃ_J goes down to its host stack here.
    fn form(&mut self, j: &Range<usize>) -> Status {
        let l = self.l;
        let gpu = self.held.gpu(GPU0);
        let (p, st) = (self.point, &mut self.stacks);
        let at = rotation_point(p);
        for (to, i) in j.clone().enumerate() {
            let t = part(&st.t, i * l.m2, l.m2);
            let mut b_i = part_mut(&mut self.b_dot, to * l.bq, l.bq);
            one_index(gpu, l.e, &at.b_mo, &t, &mut b_i)?;
            rotation::x_of(
                gpu,
                l.e,
                &at,
                (&part(&st.h_dot, i * l.m2, l.m2), &whole(&b_i)),
                &mut part_mut(&mut st.x_t, i * l.m2, l.m2),
            )?;
        }
        Ok(())
    }

    /// PC-QD's product along the coordinates `d`, whose Ḃ lie in the slab
    /// from `at`, with the partner `p` (its coordinate and its place in the
    /// slab) where there is one.
    fn call(
        &mut self,
        d: Range<usize>,
        at: usize,
        p: Option<(usize, usize)>,
    ) -> Result<QdPcHessianProduct> {
        let l = self.l;
        let (x, st, slab) = (self.point, &self.stacks, &self.b_dot);
        let set = |d: Range<usize>, at: usize| {
            (
                part(&st.h_dot, d.start * l.m2, d.len() * l.m2),
                part(slab, at * l.bq, d.len() * l.bq),
                part(&st.c_dot, d.start * l.rd, d.len() * l.rd),
            )
        };
        let (h, b, c) = set(d.clone(), at);
        let len = d.len() * product_len(&self.s.f, l.rd);
        let got = qd_pc_hessian_product(
            self.held.gpu(GPU0),
            &self.s.f,
            (whole(&x.h_mo), whole(&x.b_mo)),
            (&mut self.sigma, self.strings),
            (&self.s.weights, whole(&x.vectors)),
            (&self.s.w, whole(&x.zc)),
            (Batch::Budget, self.s.floor, self.lwork),
            (h, b, c, None),
            p.map_or(set(0..0, 0), |(i, at)| set(i..i + 1, at)),
            &mut part_mut(&mut self.products, 0, len),
            (
                &mut self.end,
                &mut self.h_info,
                &mut self.h_work[..],
                self.pool,
            ),
            &mut self.work,
            &mut self.info,
        )?;
        self.adjoints += 1;
        for lift in got.lifts.iter().flat_map(|l| l.lifts.iter().flatten()) {
            self.lift_step = self.lift_step.min(lift.step);
        }
        Ok(got)
    }

    /// The product along the batch J, whose Ḃ the slab holds. A batch
    /// refused for a block is taken again a direction at a time over the
    /// same slab, each refused direction kept for [`Self::refusals`].
    fn product(&mut self, j: &Range<usize>) -> Status {
        let blocks = |e: &Error| e.kind == ErrorKind::Numerical && e.message.contains(BLOCKS);
        match self.call(j.clone(), 0, None) {
            Ok(_) => return Ok(()),
            Err(e) if !blocks(&e) => return Err(e),
            Err(_) => {}
        }
        for (at, i) in j.clone().enumerate() {
            match self.call(i..i + 1, at, None) {
                Ok(_) => {}
                Err(e) if blocks(&e) => self.refused.push((i, e.message)),
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// Every batch's refusals in one error, and the lifts' bound.
    fn refusals(&self) -> Status {
        if !self.refused.is_empty() {
            return Err(Error::numerical(format!(
                "directions refused for a block: {:?}",
                self.refused
            )));
        }
        if self.lift_step < LIFT_BOUND {
            return Err(Error::numerical(format!(
                "a Schur lift reaches the cut within {:.3e} bohr",
                self.lift_step
            )));
        }
        Ok(())
    }

    /// Column J of ⟨ḣ, ḣ̄_J⟩ + ⟨ċ, ẏ_J⟩, with ⟨T, O*_B(Λ̇_J)⟩, or today's
    /// ⟨Ḃ, Λ̇_J⟩ over the whole stack.
    fn pair(&mut self, j: &Range<usize>) -> Status {
        let (l, b) = (self.l, j.len());
        let gpu = self.held.gpu(GPU0);
        let (p, st) = (self.point, &self.stacks);
        let narrow = |n: usize| i32::try_from(n).expect("a 32-bit extent");
        let column = &mut part_mut(&mut self.pairing, j.start * l.k, b * l.k);
        let mut gram = |stack: Part<'_, f64>, field: Part<'_, f64>, rows: usize, beta: f64| {
            let (ki, ri) = (narrow(l.k), narrow(rows));
            gpu.gemm(
                OP_T,
                OP_N,
                ki,
                narrow(b),
                ri,
                1.0,
                &stack,
                ri,
                &field,
                ri,
                beta,
                column,
                ki,
            )
        };
        let lambda = part(&self.products, b * l.m2, b * l.bq);
        let y = part(&self.products, b * (l.m2 + l.bq), b * l.rd);
        gram(
            whole(&st.h_dot),
            part(&self.products, 0, b * l.m2),
            l.m2,
            0.0,
        )?;
        gram(whole(&st.c_dot), y, l.rd, 1.0)?;
        if l.today {
            return gram(whole(&self.b_dot), lambda, l.bq, 1.0);
        }
        let b_mo = whole(&p.b_mo);
        let (mut adjoint, mut other) = split_at_mut(&mut self.work, b * l.m2);
        for i in 0..b {
            let lambda = part(&lambda, i * l.bq, l.bq);
            let out = &mut part_mut(&mut adjoint, i * l.m2, l.m2);
            one_index_adjoint(gpu, l.e, &b_mo, &lambda, out)?;
        }
        gram(whole(&st.t), whole(&adjoint), l.m2, 1.0)?;
        if j.start == 0 {
            // How far Λ̇'s first slab is from symmetric, once.
            let mut other = part_mut(&mut other, 0, l.m2);
            one_index_adjoint_symmetric(gpu, l.e, &b_mo, &part(&lambda, 0, l.bq), &mut other)?;
            let full = read(gpu, &part(&adjoint, 0, l.m2), &mut self.end)?;
            let half = read(gpu, &other, &mut self.end)?;
            self.asymmetry = crate::relative(&half, &full);
        }
        Ok(())
    }

    /// The walk that pairs batch J and leaves the next batch's W in the slab.
    fn pass(&mut self, j: &Range<usize>, next: Option<Range<usize>>) -> Status {
        let (l, b) = (self.l, j.len());
        let q = Rows {
            q_t: whole(&self.point.q_t),
            n_x: l.x,
        };
        let lambda = part(&self.products, b * l.m2, b * l.bq);
        let mut column = part_mut(&mut self.pairing, j.start * l.k, b * l.k);
        let mut slab = part_mut(
            &mut self.b_dot,
            0,
            next.as_ref().map_or(0, |n| n.len() * l.bq),
        );
        self.source.pass(
            self.held,
            &mut self.walk,
            q,
            (lambda, &mut column),
            next.map(|n| (n, &mut slab)),
            &mut self.work,
        )?;
        self.walks += 1;
        Ok(())
    }

    fn rotation(&mut self) -> Result<Terms> {
        let (l, p, st) = (self.l, self.point, &mut self.stacks);
        let gpu = self.held.gpu(GPU0);
        let at = rotation_point(p);
        if !l.today {
            return rotation::rows(
                gpu,
                l.e,
                &at,
                (&mut st.x_t, whole(&st.kappa), whole(&st.kappa_nr)),
                &mut self.end,
                &mut self.work,
            );
        }
        let got = rotation_terms(
            gpu,
            &self.s.f,
            (at.h_mo, at.b_mo),
            (at.h_bar, at.lambda),
            (
                whole(&st.h_dot),
                whole(&self.b_dot),
                whole(&st.kappa),
                whole(&st.kappa_nr),
            ),
            &mut self.end,
            &mut self.work,
        )?;
        Ok(Terms {
            tau: got.tau,
            kappa: got.kappa,
            kappa_oo: got.kappa_oo,
        })
    }

    /// Direction 0's column of the product with direction 1 as its partner,
    /// both Ḃ in the slab; no rotation terms.
    fn partnered(&mut self) -> Result<(Vec<f64>, Terms)> {
        let start = Instant::now();
        self.form(&(0..2))?;
        self.seconds.form = self.lap(start)?;
        let start = Instant::now();
        self.call(0..1, 0, Some((1, 1)))?;
        self.seconds.product = self.lap(start)?;
        let start = Instant::now();
        self.pair(&(0..1))?;
        self.seconds.pairing = self.lap(start)?;
        let start = Instant::now();
        self.pass(&(0..1), None)?;
        self.seconds.walks = self.lap(start)?;
        let column = part(&self.pairing, 0, self.l.k);
        let hvp = read(self.held.gpu(GPU0), &column, &mut self.end)?;
        let none = Terms {
            tau: Vec::new(),
            kappa: Vec::new(),
            kappa_oo: Vec::new(),
        };
        Ok((hvp, none))
    }

    /// `x`'s ḣ, κ and ċ in place of the run's, and T = τ + κ with them.
    fn take(&mut self, x: &Inputs) -> Status {
        let gpu = self.held.gpu(GPU0);
        let st = &mut self.stacks;
        if st.t.len() > 0 {
            let mut t = read(gpu, &st.t, &mut self.io)?;
            let own = read(gpu, &st.kappa, &mut self.io)?;
            for ((t, k), own) in t.iter_mut().zip(&x.kappa).zip(&own) {
                *t += k - own;
            }
            up(gpu, &t, &mut st.t, &mut self.io)?;
        }
        up(gpu, &x.h_dot, &mut st.h_dot, &mut self.io)?;
        up(gpu, &x.kappa, &mut st.kappa, &mut self.io)?;
        up(gpu, &x.c_dot, &mut st.c_dot, &mut self.io)
    }

    /// The run's own, before a stage has changed them.
    fn inputs(&mut self) -> Result<Inputs> {
        let gpu = self.held.gpu(GPU0);
        let (st, io) = (&self.stacks, &mut self.io);
        Ok(Inputs {
            b_mo: read(gpu, &self.point.b_mo, io)?,
            h_dot: read(gpu, &st.h_dot, io)?,
            kappa: read(gpu, &st.kappa, io)?,
            c_dot: read(gpu, &st.c_dot, io)?,
        })
    }

    /// Every stage, then the parts; `given` over the run's tangents.
    fn run(&mut self, given: &Given) -> Result<(Vec<f64>, Terms)> {
        let start = Instant::now();
        self.tangents()?;
        self.seconds.tangents = self.lap(start)?;
        if let Given::All(x) = given {
            self.take(x)?;
        }
        if self.l.partnered {
            return self.partnered();
        }
        let batches: Vec<Range<usize>> = chunk_ranges(0..self.l.k, self.l.width).collect();
        for (at, j) in batches.iter().enumerate() {
            if !self.l.today {
                let start = Instant::now();
                self.form(j)?;
                self.seconds.form += self.lap(start)?;
            }
            let start = Instant::now();
            self.product(j)?;
            self.seconds.product += self.lap(start)?;
            let start = Instant::now();
            self.pair(j)?;
            self.seconds.pairing += self.lap(start)?;
            if !self.l.today {
                let start = Instant::now();
                self.pass(j, batches.get(at + 1).cloned())?;
                self.seconds.walks += self.lap(start)?;
            }
        }
        self.refusals()?;
        let start = Instant::now();
        let terms = self.rotation()?;
        self.seconds.rotation = self.lap(start)?;
        let hvp = read(self.held.gpu(GPU0), &self.pairing, &mut self.end)?;
        Ok((hvp, terms))
    }
}

fn rotation_point<'s>(p: &'s Point<DeviceScratch<'_, f64>>) -> rotation::Point<'s> {
    rotation::Point {
        h_mo: whole(&p.h_mo),
        b_mo: whole(&p.b_mo),
        h_bar: whole(&p.h_bar),
        lambda: whole(&p.lambda),
    }
}

impl Step<Parts> for DirectionsQdStep {
    const NAME: &'static str = "directions_qd";
    type Output = Output;
    type Reads = (EriStep,);
    type Request = ();

    fn slot(bus: &Parts) -> &Slot<Output> {
        &bus.product
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, Parts, Self>) {
        let s = &shared.state;
        let (d, aux, m) = (&s.fit.dims, &s.fit.aux, s.f.n_mo());
        let calls = [
            derivative::least(d, aux, (m, s.f.counts.core, s.f.counts.act)),
            EriManager::transform_derivative_least(d, aux, (m, m)),
            EriManager::transform_least(d, (m, m)),
        ];
        let most = (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriStep, most.0, most.1);
    }

    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Output> {
        let _lowerings = Lowerings::scope();
        let s = &shared.state;
        let a = s.f.counts.act;
        let lwork = syevd_lwork(1..=a.pow(3).max(2 * a * a), |n| {
            shared.locks.query(budget, GPU0, |gpu| gpu.syevd_lwork(n))
        })?;
        let (spans, device, pinned) = layout(s, shared.width, lwork)?;
        budget.scratch(GPU0, Kind::Device, device.bytes());
        budget.scratch(GPU0, Kind::Pinned, pinned.bytes());
        budget.locks(
            std::iter::once(LockId::Manager(ManagerId::Eri))
                .chain((0..budget.gpus()).map(LockId::Gpu)),
        );
        let lens: Vec<usize> = pc_hessian_product_pool(&s.f.counts, s.weights.len()).collect();
        let slabs = lens.iter().map(|&len| budget.heap(len)).collect();
        Ok(Output {
            spans: Some(spans),
            pool: HeldPool::new(slabs),
            pool_bytes: 8 * lens.iter().sum::<usize>() as u64,
            made: None,
        })
    }

    fn compute(
        out: &mut Output,
        view: &View<'_, Parts, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let _lowerings = Lowerings::scope();
        let shared = view.shared();
        let s = &*shared.state;
        let l = Lens::new(s, shared.width)?;
        let eri = view.read(EriStep);
        let spans = out.spans.take().expect("laid out once");
        let dev = |span: Span<f64>| lease.device(GPU0, span);
        let (alpha, beta) = (spans.strings).carve(held.gpu(GPU0).stream(), &s.sets, lease)?;
        let strings = (&alpha, beta.as_ref().unwrap_or(&alpha));
        let p = spans.point;
        let mut point = Point {
            c: dev(p.c),
            h_mo: dev(p.h_mo),
            b_mo: dev(p.b_mo),
            vectors: dev(p.vectors),
            zc: dev(p.zc),
            h_bar: dev(p.h_bar),
            lambda: dev(p.lambda),
            m1: dev(p.m1),
            q_t: dev(p.q_t),
            lambda_o: dev(p.lambda_o),
            lambda_c: dev(p.lambda_c),
        };
        let mut work = dev(spans.work);
        let mut io = Some(lease.pinned(GPU0, spans.io));
        {
            let gpu = held.gpu(GPU0);
            for (from, to) in [
                (&s.c[..], &mut point.c),
                (&s.vectors, &mut point.vectors),
                (&s.zc, &mut point.zc),
                (&s.h_bar, &mut point.h_bar),
                (&s.lambda, &mut point.lambda),
                (&s.m1, &mut point.m1),
                (s.q.rows(), &mut point.q_t),
                (&s.lambda_o, &mut point.lambda_o),
                (&s.lambda_c, &mut point.lambda_c),
            ] {
                if from.len() != to.len() {
                    return Err(Error::numerical(format!(
                        "an operand of {} doubles, not {}",
                        from.len(),
                        to.len()
                    )));
                }
                up(gpu, from, to, &mut io)?;
            }
            let (mut h, mut half) = split_at_mut(&mut work, l.n * l.n);
            up(gpu, &s.h, &mut h, &mut io)?;
            let (n, m) = (l.n, l.e.m);
            congruence(
                gpu,
                (m, n, n, m),
                (OP_T, &point.c),
                &h,
                (OP_N, &point.c),
                (1.0, 0.0),
                &mut half,
                &mut point.h_mo,
            )?;
        }
        let mut slab = io.take().expect("the host end is home");
        let c = (whole(&point.c), l.e.m);
        eri.manager.transform(
            &s.fit.dims,
            &s.fit.basis,
            held,
            c,
            c,
            (None, &mut slab[..l.bq]),
        )?;
        if let Given::Tensor(x) | Given::All(x) = &shared.given {
            slab[..l.bq].copy_from_slice(&x.b_mo);
        }
        let b_mo = &mut part_mut(&mut point.b_mo, 0, l.bq);
        let io = Some(turn_read!(held.gpu(GPU0).stream().upload(b_mo, slab)?)?);
        let st = spans.stacks;
        let mut body = Body {
            s,
            l,
            held,
            source: Source {
                manager: &eri.manager,
                dims: &s.fit.dims,
                basis: &s.fit.basis,
                aux: &s.fit.aux,
                ao: (&s.s_x, &s.h_x),
                m1: whole(&point.m1),
                c: whole(&point.c),
                n_mo: l.e.m,
                n_atom: s.n_atom,
            },
            strings,
            point: &point,
            stacks: Stacks {
                h_dot: dev(st.h_dot),
                kappa: dev(st.kappa),
                kappa_nr: dev(st.kappa_nr),
                c_dot: dev(st.c_dot),
                lambda_q: dev(st.lambda_q),
                t: dev(st.t),
                x_t: dev(st.x_t),
            },
            walk: spans.walk.carve(lease),
            sigma: spans.sigma.carve(lease, GPU0),
            b_dot: dev(spans.b_dot),
            products: dev(spans.products),
            pairing: dev(spans.pairing),
            info: lease.device(GPU0, spans.info),
            work,
            end: Some(lease.pinned(GPU0, spans.end)),
            io,
            h_info: Some(lease.pinned(GPU0, spans.h_info)),
            h_work: lease.pinned(GPU0, spans.h_work),
            pool: &out.pool,
            lwork: spans.lwork,
            seconds: Seconds::default(),
            walks: 0,
            adjoints: 0,
            asymmetry: 0.0,
            lift_step: f64::INFINITY,
            refused: Vec::new(),
        };
        let (hvp, rotation) = body.run(&shared.given)?;
        let inputs = match l.today {
            true => Some(Arc::new(body.inputs()?)),
            false => None,
        };
        let [held, scratch, pinned] = spans.bytes.map(|b| b as u64);
        out.made = Some(Made {
            hvp,
            rotation,
            seconds: body.seconds,
            held,
            scratch,
            host: pinned + out.pool_bytes,
            walks: body.walks,
            adjoints: body.adjoints,
            asymmetry: body.asymmetry,
            lift_step: body.lift_step,
            scopes: Vec::new(),
            inputs,
        });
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

/// The parts of `state` at `width`, in a plan and a ledger of their own,
/// over `given`'s inputs.
///
/// # Errors
/// The caps', the plan's budget and its execution.
pub fn make(state: &Arc<State>, width: Width, given: Given) -> Result<Made> {
    fb_core_gpu::check_library().map_err(Error::config)?;
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real)?;
    let locks = Arc::new(Locks::new(&devices));
    let bus = Arc::new(Parts {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Arc::clone(&locks),
        shared: Shared {
            state: Arc::clone(state),
            width,
            given,
            locks,
        },
        eri: Slot::new(),
        product: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriStep);
    dag.add(DirectionsQdStep);
    let plan: Plan<Parts> = dag.build(bus)?;
    let executor = Executor::new(2);
    plan.budget(&executor)?;
    let times = plan.execute(&executor)?;
    let made = plan.output(DirectionsQdStep).made.clone();
    let mut made = made.ok_or_else(|| Error::numerical("the step made nothing"))?;
    made.scopes = (times.iter())
        .filter(|t| t.name == DirectionsQdStep::NAME)
        .flat_map(|t| &t.scopes)
        .map(|s| (s.name, s.count, s.total.as_secs_f64(), s.syncs))
        .collect();
    Ok(made)
}

//! `fb_mcscf::nevpt2::cubic::qd_body::functional` (tier 4;
//! `docs/nevpt2_cubic.md`, "A QD state", "One root, assembled", "The
//! bars"): the QD body's E^corr\[W^P\] + Φ^SA side at the harness's QD
//! points, unequal and equal weights, SC and PC (PC's walk at
//! `point::PC_FLOOR`), and at dynamic weights SC with the weight slot, in one plan a point and a contraction: the
//! skeleton's tenants at the region's start, the CASCI's, then
//! `functional::Spans`.
//!
//! - **The inputs**: every unit Cartesian's tangent (`Point::along`: ḣ,
//!   Ḃ, the raw ċ of every root, κ the total and κ_nr); N's adjoint by
//!   `qd_adjoint` at W^P plus `zc::adjoint` at the weights and the
//!   contraction's own z^c, as `nevpt2_cubic_qd_n_share_device`'s ȳ takes
//!   them; each 𝔞^C N″ t_C over the raw inputs (`docs/nevpt2_cubic.md`,
//!   eq. nabc), the QD Hessian product's ḣ̄, Λ̇ and raw ẏ along t_C at W^P;
//!   the QD product through `qd_sc_cubic_product`
//!   or `qd_pc_cubic_product`; and z^c,C, the committed
//!   `qd_<point>_zcx_<sc|pc>.npy`. The skew H₂CO is C₁, so no coordinate
//!   is projected.
//! - **The raw ẏ** ([`Task::Raw`], a case of its own at the unequal
//!   point), the products' fields contracted along the straight set's
//!   seeded direction a, by linearity the product along t_a: ẏ, ḣ̄ and Λ̇
//!   against the five-point stencil D(s) of N's adjoint along
//!   (h, B, C) + s t_a at s = [`STEPS`], within 2 |D(s) − D(2s)|, thirty
//!   times D(s)'s leading truncation, plus its rounding 1.5 σ / s, 1.5 the
//!   stencil's Σ|w| and σ the adjoint's noise, the largest element's by
//!   its eighth difference over i s, i = −4..4. The generators'
//!   image of the raw ẏ, K* formed densely on the host (`hessian_product`'s
//!   "The QD product"), is the product's own ẏ within [`ROUNDOFF`] of its
//!   largest, and the raw one is not: they part by more than ten bars.
//! - **Check (a)**, along each of the straight set's seeded triples
//!   (`SEEDS`, `TRIPLES`):
//!   - (i) `skeleton_second` + `rotation` + `product` contracted, plus
//!     `qd_<point>_skeleton_adjoint_<sc|pc>.npy`'s row (k = 3 at N's
//!     adjoint), against `qd_<point>_third`'s `e_corr` + `phi`, within
//!     twice their error bars and the k = 3 row's;
//!   - (ii) `multiplier_zc` contracted against `qd_<point>_multiplier`'s
//!     `f` column within twice its `f_error`;
//!   - under PC each adds ε / kept of the parts' largest element through
//!     ‖a‖₁ ‖b‖₁ ‖c‖₁, kept the reference's least kept eigenvalue.
//!   - every row is held to its bar; a row counts when its fixture
//!     records it past [`VISIBLE`] times its bar (the third's `e_corr` and
//!     `phi` rows both, the multiplier's `f` share), and each group needs
//!     one counted row at each point and contraction.
//!
//! - **At dynamic weights** (`docs/nevpt2_cubic.md`, "Dynamic weights"):
//!   ẇ^C = W′ D_C E beside every tangent, in the Hessian product along t_C,
//!   the lines and Φ^SA's parts, against the fixtures, which move ω along
//!   the path. k = 3 is the library's (`adjoint_xyz`, `k3_at`), the row's
//!   own error half of the other terms', so (i)'s bar is twice `e_corr`'s
//!   and `phi`'s alone.
//! - **The slot's control**, in the same plan: everything again with ẇ
//!   dropped, the first-order adjoints and `functional` with no slot, but
//!   N‴ over the straight set's directions alone, its nine lines for the
//!   coordinates' n². `multiplier_zc`'s rows then each miss by more than
//!   ten bars. (i)'s do not and are printed: the slot's shares of N‴ and of
//!   the adjoints' terms cancel to 0.8 to 2.7 of its bars. So N‴ is held
//!   apart, to `qd_dynamic_straight`'s rows within twice their error bars,
//!   where at least one row must miss by more than ten without the slot.
//!
//! Slow (`docs/testing.md`, "Slow cases"): the harness's fixtures' fast
//! cases are this set's.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::Mutex;

use fb_ci::rdm::Parity;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core::stencil::FIRST_5;
use fb_core::testing::max_abs_diff;
use fb_core_gpu::budget::{Budget, DeviceBuf, DeviceScratch, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::adjoint_xy::{self, Skeleton};
use fb_mcscf::nevpt2::adjoint::Functional;
use fb_mcscf::nevpt2::cubic::product::{line_len, product_terms};
use fb_mcscf::nevpt2::cubic::qd_body::functional::{Spans, functional};
use fb_mcscf::nevpt2::cubic_product::{
    qd_pc_cubic_product, qd_pc_cubic_product_pool, qd_pc_cubic_product_scratch,
    qd_sc_cubic_product, qd_sc_cubic_product_scratch,
};
use fb_mcscf::nevpt2::hessian_product::{
    pc_hessian_product_pool, product_len, qd_pc_hessian_product, qd_pc_hessian_product_scratch,
    qd_sc_hessian_product, qd_sc_hessian_product_pool, qd_sc_hessian_product_scratch,
};
use fb_mcscf::nevpt2::pc_adjoint::HeldPool;
use fb_mcscf::nevpt2::{pc_adjoint, qd_adjoint, sc_adjoint, zc};
use fb_mcscf::orbital_pairs::Pairs;

use serde_json::Value;

use crate::common;
use crate::common::nevpt2_water::Shape as _;

use crate::nevpt2_cubic_qd_body_device::k3_at;
use crate::nevpt2_cubic_qd_unequal_straight_device::directions;

use common::nevpt2_cubic::point::PC_FLOOR;
use common::nevpt2_cubic::qd::point::{Point, Qd};
use common::nevpt2_cubic::straight::TRIPLES;
use common::nevpt2_cubic::total::Reference;
use common::nevpt2_cubic::{self, read_in};
use common::nevpt2_water::{self as water, BATCH, Cas, Contraction, EriS, Run, Shared};
use common::pass::{download, upload};
use common::reference_point;

/// A row counts when the fixture records its |value| at this many times
/// its bar.
const VISIBLE: f64 = 10.0;
/// The directions the QD Hessian product takes at once.
const K: usize = 4;
/// The raw ẏ's stencil steps, SC and PC: PC's adjoint along the direction
/// is analytic over a shorter radius, its small kept eigenvalues'.
const STEPS: (f64, f64) = (1.0 / 16384.0, 1.0 / 131_072.0);
/// The image's round-off, relative to its largest element.
const ROUNDOFF: f64 = 1e-12;
/// The set whose generator writes the fixtures read here.
const SET: &str = "qd_unequal_third";

/// What the plan computes: the body's parts, or the first-order adjoints'
/// check along one direction at a step (the module's "The raw ẏ").
#[derive(Clone)]
enum Task {
    Parts,
    Raw(Vec<f64>, f64),
}

/// One tangent's fields ḣ̄, Λ̇ and ẏ.
type Fields = [Vec<f64>; 3];

/// [`Task::Raw`]'s: the product's fields along the direction, its ẏ raw,
/// the product's own ẏ, N's ȳ, and N's adjoint at i s along it, i = −4..4.
struct Raw {
    product: Fields,
    image: Vec<f64>,
    y: Vec<f64>,
    samples: Vec<Fields>,
}

/// The weight slot's control (the module's "The slot's control"): with no
/// slot, N‴ along the straight set's
/// directions, 27 at `9 x + 3 y + z`, and `skeleton_second`, `rotation` and
/// `multiplier_zc`.
struct Control {
    product: Vec<f64>,
    others: [Vec<f64>; 3],
}

/// What the plan returns, by its [`Task`]: the parts, and with a weight
/// slot its control.
enum Got {
    Parts([Vec<f64>; 4], Option<Control>),
    Raw(Raw),
}

/// The plan's extra: the task, the contraction, the state average and W^P, the
/// point's inputs and z^c, the stacks (ḣ, Ḃ, raw ċ, κ, κ_nr) and z^c,C a
/// coordinate each; and with a weight slot its ẇ, a number a root and
/// coordinate, and the straight set's directions.
struct Extra {
    task: Task,
    contraction: Contraction,
    weights: Vec<f64>,
    w: Vec<f64>,
    h_mo: Vec<f64>,
    b_mo: Vec<f64>,
    roots: Vec<f64>,
    zc: Vec<f64>,
    stacks: [Vec<f64>; 5],
    zcs: Vec<f64>,
    slot: Option<(Vec<f64>, [Vec<f64>; 3])>,
}

/// gpu0's buffers: C and h_AO, the point's h, B, roots and z^c, the
/// stacks, z^c,C, the first-order adjoints, N's adjoint and the walk's
/// arrays, the metric and M¹, PC's status; the host ends and work.
struct Bufs {
    c: DeviceBuf<f64>,
    h_ao: DeviceBuf<f64>,
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    stacks: [DeviceBuf<f64>; 5],
    zcs: DeviceBuf<f64>,
    first: DeviceBuf<f64>,
    fd_in: [DeviceBuf<f64>; 3],
    fd_out: [DeviceBuf<f64>; 3],
    /// The slot's control: (ḣ, Ḃ, ċ) along the three directions, the
    /// lines' chunk.
    slot: [DeviceBuf<f64>; 4],
    adjoint: [DeviceBuf<f64>; 3],
    w_act: DeviceBuf<f64>,
    arrays: [DeviceBuf<f64>; 2],
    metric: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    work: Vec<f64>,
    host: Option<PinnedBuf<f64>>,
    line_host: Option<PinnedBuf<f64>>,
    chunk_host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
    pools: [HeldPool; 2],
}

struct ProbeOutput {
    cas: Cas,
    spans: Option<(Spans, [Span<f64>; 2])>,
    bufs: Bufs,
    got: Mutex<Option<Got>>,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Extra>> for Probe {
    const NAME: &'static str = "qd_body_functional";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Extra>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Extra>) -> Placement {
        Placement::AllGpus
    }

    fn demands(
        s: &Shared<Extra>,
        gpus: usize,
        on: &mut Demands<'_, Run<ProbeOutput, Extra>, Self>,
    ) {
        let calls = [
            Cas::demands(s),
            adjoint_xy::least(&s.dims, &s.aux, s.water.n_mo, gpus.max(1)),
        ];
        let (device, pinned) =
            (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Extra>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let e = &s.extra;
        let f = s.functional();
        let (m, q, nr) = (f.n_mo(), f.counts.aux, e.weights.len());
        let (m2, qm2, ny) = (m * m, q * m * m, e.roots.len());
        let dim = ny / nr;
        let n_atom = s.water.molecule.natoms() as usize;
        let k = 3 * n_atom;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The skeleton's tenants at the region's start, laid first.
        let skeleton = adjoint_xy::Spans::new(&s.dims, n_atom, m, 1);
        let _: Span<u8> = device.span(skeleton.gpu0().0);
        let _: Span<u8> = pinned.span(skeleton.gpu0().1);
        let cas = Cas::new(s, budget, (&mut device, &mut pinned))?;
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let counts = f.counts;
        let (hessian, cubic) = match e.contraction {
            Contraction::Sc => (
                qd_sc_hessian_product_scratch(&f, &sizing, nr, K, BATCH)?,
                qd_sc_cubic_product_scratch(&f, &sizing, nr, BATCH)?,
            ),
            Contraction::Pc => (
                qd_pc_hessian_product_scratch(&f, &sizing, nr, K, (BATCH, s.lwork))?,
                qd_pc_cubic_product_scratch(&f, &sizing, nr, (BATCH, s.lwork))?,
            ),
        };
        let sc_walk = sc_adjoint::sc_effective_hamiltonian_adjoint_scratch(&counts, BATCH)?;
        let pc_walk =
            pc_adjoint::pc_effective_hamiltonian_adjoint_scratch(&counts, nr, BATCH, s.lwork)?;
        let walk = qd_adjoint::adjoint_scratch(
            &f,
            dim,
            (sc_walk.0.max(pc_walk.0), sc_walk.1.max(pc_walk.1)),
        )?;
        let phi = zc::adjoint_scratch(&f, nr, &sizing);
        let along = 3 * usize::from(e.slot.is_some());
        // Every line in one chunk.
        let spans = Spans::new(&mut device, (&s.dims, n_atom), (&f, &sizing, nr), k, k * k);
        let own = [
            device.span(hessian.0.max(walk.0).max(phi.0)),
            device.span(cubic.0),
        ];
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        crate::common::lock_eri_and_every_gpu(budget);
        let (host, chunk, work) = spans.host();
        let host = [
            host,
            hessian.1,
            walk.1,
            phi.1,
            k * (product_len(&f, ny) + ny),
            qm2,
            3 * q * q,
            ny,
            s.water.c.len(),
            s.water.h.len(),
        ]
        .into_iter()
        .fold(0, usize::max);
        let dev = |len: usize| budget.device(0, len.max(1));
        let pools = match e.contraction {
            Contraction::Sc => [
                (qd_sc_hessian_product_pool(&counts, nr))
                    .map(|len| budget.heap(len))
                    .collect(),
                Vec::new(),
            ],
            Contraction::Pc => [
                (pc_hessian_product_pool(&counts, nr))
                    .map(|len| budget.heap(len))
                    .collect(),
                (qd_pc_cubic_product_pool(&counts, nr))
                    .map(|len| budget.heap(len))
                    .collect(),
            ],
        };
        let (arrays_len, bars_len) = qd_adjoint::arrays_len(&f, nr);
        Ok(ProbeOutput {
            cas,
            spans: Some((spans, own)),
            bufs: Bufs {
                c: dev(s.water.c.len()),
                h_ao: dev(s.water.h.len()),
                h_mo: dev(m2),
                b_mo: dev(qm2),
                roots: dev(ny),
                z: dev(m2),
                stacks: [k * m2, k * qm2, k * ny, k * m2, k * m2].map(dev),
                zcs: dev(k * m2),
                first: dev(k * (product_len(&f, ny) + ny)),
                fd_in: [m2, qm2, ny].map(dev),
                fd_out: [m2, qm2, ny].map(dev),
                slot: [
                    along * m2,
                    along * qm2,
                    along * ny,
                    along * line_len(&f, ny, 3),
                ]
                .map(dev),
                adjoint: [m2, qm2, ny].map(dev),
                w_act: dev(f.counts.act.pow(2)),
                arrays: [arrays_len, bars_len].map(dev),
                metric: dev(q * q),
                m1: dev(3 * q * q),
                info: budget.device::<i32>(0, 1),
                work: vec![
                    0.0;
                    [hessian.2, cubic.2, phi.2, work]
                        .into_iter()
                        .fold(0, usize::max)
                ],
                host: Some(budget.pinned(0, host)),
                line_host: Some(budget.pinned(0, cubic.1.max(1))),
                chunk_host: Some(budget.pinned(0, chunk)),
                host_info: Some(budget.pinned::<i32>(0, 1)),
                pools: pools.map(HeldPool::new),
            },
            got: Mutex::new(None),
        })
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the adjoints, then the body, in order"
    )]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Extra>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let e = &s.extra;
        let manager = &view.read(EriS).manager;
        let f = s.functional();
        let (n, m, q) = (s.dims.n_ao, f.n_mo(), f.counts.aux);
        let (m2, qm2, ny) = (m * m, q * m * m, e.roots.len());
        let k = 3 * s.water.molecule.natoms() as usize;
        let ProbeOutput {
            cas,
            spans,
            bufs,
            got,
        } = out;
        let (spans, [own, line]) = spans.take().expect("laid out once");
        let (mut own, mut line) = (lease.device(0, own), lease.device(0, line));
        let mut tenants = spans.carve(lease);
        let (s_x, h_x) = reference_point::one_electron(s);
        let mut m1 = vec![0.0; 3 * q * q];
        metric_derivative_into(&s.aux, &mut m1);
        let charges = point_charges(&s.water.molecule);
        let bases = (&s.dims, (&s.basis, &s.aux));
        let seen = cas.run(s, manager, held, lease, |held, p| {
            let host = &mut bufs.host;
            upload(held, host, &s.water.c, &mut bufs.c)?;
            upload(held, host, &s.water.h, &mut bufs.h_ao)?;
            upload(held, host, &s.metric, &mut bufs.metric)?;
            upload(held, host, &m1, &mut bufs.m1)?;
            upload(held, host, &e.h_mo, &mut bufs.h_mo)?;
            upload(held, host, &e.b_mo, &mut bufs.b_mo)?;
            upload(held, host, &e.roots, &mut bufs.roots)?;
            upload(held, host, &e.zc, &mut bufs.z)?;
            upload(held, host, &e.zcs, &mut bufs.zcs)?;
            for (from, to) in e.stacks.iter().zip(&mut bufs.stacks) {
                upload(held, host, from, to)?;
            }
            let integrals = (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2));
            let (roots, z) = (part(&bufs.roots, 0, ny), part(&bufs.z, 0, m2));
            let [h_dot, b_dot, c_dot, kappa, kappa_nr] = &bufs.stacks;
            let stacks = (
                part(h_dot, 0, k * m2),
                part(b_dot, 0, k * qm2),
                part(c_dot, 0, k * ny),
                part(kappa, 0, k * m2),
                part(kappa_nr, 0, k * m2),
                e.slot.as_ref().map(|(w_dot, _)| &w_dot[..]),
            );

            let clock = std::time::Instant::now();
            // N's adjoint: E^corr[W^P]'s by the QD walk, then Φ^SA's at
            // z^c onto it.
            let gpu = held.gpu(0);
            let (host_info, info) = (&mut bufs.host_info, &mut bufs.info);
            n_adjoint(
                gpu,
                (&f, (e.contraction, &e.weights, &e.w)),
                (&mut *p.spare, p.sets),
                ((integrals.0, integrals.1, roots), z),
                &mut bufs.adjoint,
                (&mut bufs.arrays, &mut bufs.w_act),
                (&mut *host, &mut *host_info, &mut bufs.work),
                (&mut own, &mut *info),
            )?;
            let [h_bar, lambda, y] = &bufs.adjoint;
            println!("N's adjoint: {:.1} s", clock.elapsed().as_secs_f64());
            let clock = std::time::Instant::now();
            // 𝔞^C, the QD Hessian product along every t_C at W^P and z^c.
            let (raw_at, len) = (k * product_len(&f, ny), k * (product_len(&f, ny) + ny));
            let none = (
                part(&bufs.h_mo, 0, 0),
                part(&bufs.h_mo, 0, 0),
                part(&bufs.h_mo, 0, 0),
            );
            let [hessian_pool, cubic_pool] = &bufs.pools;
            macro_rules! first_order {
                ($slot:expr) => {
                    match e.contraction {
                        Contraction::Sc => {
                            qd_sc_hessian_product(
                                held.gpu(0),
                                &f,
                                integrals,
                                (&mut *p.spare, p.sets),
                                (&e.weights, roots),
                                (&e.w, z),
                                BATCH,
                                (stacks.0, stacks.1, stacks.2, $slot),
                                none,
                                &mut part_mut(&mut bufs.first, 0, len),
                                (&mut bufs.host, &mut bufs.work, hessian_pool),
                                &mut own,
                            )?;
                        }
                        Contraction::Pc => {
                            qd_pc_hessian_product(
                                held.gpu(0),
                                &f,
                                integrals,
                                (&mut *p.spare, p.sets),
                                (&e.weights, roots),
                                (&e.w, z),
                                (BATCH, PC_FLOOR, s.lwork),
                                (stacks.0, stacks.1, stacks.2, $slot),
                                none,
                                &mut part_mut(&mut bufs.first, 0, len),
                                (
                                    &mut bufs.host,
                                    &mut *host_info,
                                    &mut bufs.work,
                                    hessian_pool,
                                ),
                                &mut own,
                                &mut *info,
                            )?;
                        }
                    }
                };
            }
            first_order!(stacks.5);
            if let Task::Raw(d, step) = &e.task {
                let fields = download(held, &mut bufs.host, &bufs.first, len)?;
                let along = |at: usize, l: usize| -> Vec<f64> {
                    let mut out = vec![0.0; l];
                    for (x, w) in d.iter().enumerate() {
                        (out.iter_mut())
                            .zip(&fields[at + x * l..at + (x + 1) * l])
                            .for_each(|(o, v)| *o += w * v);
                    }
                    out
                };
                let product = [along(0, m2), along(k * m2, qm2), along(raw_at, ny)];
                let image = along(k * (m2 + qm2), ny);
                let y = download(held, &mut bufs.host, y, ny)?;
                // N's adjoint at (h, B, C) + s t_a.
                let t = [(0, m2), (1, qm2), (2, ny)].map(|(field, l)| {
                    let mut out = vec![0.0; l];
                    for (x, w) in d.iter().enumerate() {
                        (out.iter_mut())
                            .zip(&e.stacks[field][x * l..(x + 1) * l])
                            .for_each(|(o, v)| *o += w * v);
                    }
                    out
                });
                let mut at = |s: f64| -> Result<Fields> {
                    for ((from, d), to) in
                        ([&e.h_mo, &e.b_mo, &e.roots].into_iter().zip(&t)).zip(&mut bufs.fd_in)
                    {
                        let moved: Vec<f64> = from.iter().zip(d).map(|(x, d)| x + s * d).collect();
                        upload(held, &mut bufs.host, &moved, to)?;
                    }
                    let [h_s, b_s, c_s] = &bufs.fd_in;
                    n_adjoint(
                        held.gpu(0),
                        (&f, (e.contraction, &e.weights, &e.w)),
                        (&mut *p.spare, p.sets),
                        ((part(h_s, 0, m2), part(b_s, 0, qm2), part(c_s, 0, ny)), z),
                        &mut bufs.fd_out,
                        (&mut bufs.arrays, &mut bufs.w_act),
                        (&mut bufs.host, &mut *host_info, &mut bufs.work),
                        (&mut own, &mut *info),
                    )?;
                    let mut out: Fields = Default::default();
                    for ((o, buf), l) in out.iter_mut().zip(&bufs.fd_out).zip([m2, qm2, ny]) {
                        *o = download(held, &mut bufs.host, buf, l)?;
                    }
                    Ok(out)
                };
                let samples = (-4..=4)
                    .map(|i| at(f64::from(i) * step))
                    .collect::<Result<Vec<Fields>>>()?;
                println!(
                    "the raw ẏ's stencil: {:.1} s",
                    clock.elapsed().as_secs_f64()
                );
                return Ok(Got::Raw(Raw {
                    product,
                    image,
                    y,
                    samples,
                }));
            }
            let adjoint = (part(h_bar, 0, m2), part(lambda, 0, qm2), part(y, 0, ny));

            let (mut phi, mut density, mut weight, mut w_pq) = (
                vec![0.0; k * k],
                vec![0.0; n * n],
                vec![0.0; n * n],
                vec![0.0; q * q],
            );
            let mut parts: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; k * k * k]);
            let mut raw = vec![0.0; k * k * k];
            let [skeleton, rotation, product, zc_part] = &mut parts;
            let sets = p.sets;
            let line_host = &mut bufs.line_host;
            #[allow(clippy::type_complexity, reason = "the line, as functional hands it")]
            let mut cubic = |gpu: &GpuResources,
                             (spare, work): (&mut Sigma<'_>, &mut [f64]),
                             l: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
                             g: &mut PartMut<'_, f64>,
                             p_ddot: &mut [f64]|
             -> Status {
                let got = match e.contraction {
                    Contraction::Sc => {
                        qd_sc_cubic_product(
                            gpu,
                            &f,
                            integrals,
                            (spare, sets),
                            (&e.weights, roots),
                            (&e.w, z),
                            BATCH,
                            l,
                            g,
                            (&mut *line_host, work),
                            &mut line,
                        )?
                        .p_ddot
                    }
                    Contraction::Pc => {
                        qd_pc_cubic_product(
                            gpu,
                            &f,
                            integrals,
                            (spare, sets),
                            (&e.weights, roots),
                            (&e.w, z),
                            (BATCH, PC_FLOOR),
                            l,
                            g,
                            (&mut *line_host, &mut *host_info, work, cubic_pool),
                            &mut line,
                            &mut *info,
                        )?
                        .p_ddot
                    }
                };
                // None is asked for with no slot.
                let asked = p_ddot.len();
                p_ddot.copy_from_slice(&got[..asked]);
                Ok(())
            };
            println!(
                "the first-order adjoints: {:.1} s",
                clock.elapsed().as_secs_f64()
            );
            let clock = std::time::Instant::now();
            let zcs = part(&bufs.zcs, 0, k * m2);
            macro_rules! body {
                ($slot:expr, $product:expr, $into:expr) => {
                    functional(
                        &mut tenants,
                        &f,
                        manager,
                        bases,
                        held,
                        (
                            (
                                part(&bufs.c, 0, s.water.c.len()),
                                part(&bufs.h_ao, 0, s.water.h.len()),
                            ),
                            (part(&bufs.metric, 0, q * q), part(&bufs.m1, 0, 3 * q * q)),
                            ((&s_x, &h_x), &charges),
                        ),
                        (
                            (integrals.0, integrals.1, roots),
                            (&e.weights, (&mut *p.spare, sets)),
                        ),
                        adjoint,
                        (
                            part(&bufs.first, 0, k * m2),
                            part(&bufs.first, k * m2, k * qm2),
                            part(&bufs.first, raw_at, k * ny),
                        ),
                        (stacks.0, stacks.1, stacks.2, stacks.3, stacks.4, $slot),
                        zcs,
                        (&[], $product),
                        (&mut bufs.host, &mut bufs.chunk_host, &mut bufs.work),
                        Skeleton {
                            phi: &mut phi,
                            density: &mut density,
                            weight: &mut weight,
                            w: &mut w_pq,
                        },
                        &mut raw,
                        $into,
                    )?;
                };
            }
            body!(stacks.5, &mut cubic, (skeleton, rotation, product, zc_part));
            println!("the functional: {:.1} s", clock.elapsed().as_secs_f64());
            let Some((_, dirs)) = &e.slot else {
                return Ok(Got::Parts(parts, None));
            };

            // The slot's control, along the straight set's directions.
            let clock = std::time::Instant::now();
            let combine = |from: &[f64]| -> Vec<f64> {
                let l = from.len() / k;
                let mut out = vec![0.0; 3 * l];
                for (i, d) in dirs.iter().enumerate() {
                    for (x, w) in d.iter().enumerate() {
                        (out[i * l..(i + 1) * l].iter_mut())
                            .zip(&from[x * l..(x + 1) * l])
                            .for_each(|(o, v)| *o += w * v);
                    }
                }
                out
            };
            let [h3, b3, c3, chunk] = &mut bufs.slot;
            let lines = [0, 1, 2].map(|field| combine(&e.stacks[field]));
            for (from, to) in lines.iter().zip([&mut *h3, &mut *b3, &mut *c3]) {
                upload(held, &mut bufs.host, from, to)?;
            }
            let mut slot = Control {
                product: vec![0.0; 27],
                others: std::array::from_fn(|_| vec![0.0; k * k * k]),
            };
            let mut raw_3 = vec![0.0; 27];
            let gpu = held.gpu(0);
            product_terms(
                gpu,
                &f,
                (
                    part(h3, 0, 3 * m2),
                    part(b3, 0, 3 * qm2),
                    part(c3, 0, 3 * ny),
                    None,
                ),
                &[],
                |l, g, p_ddot| cubic(gpu, (&mut *p.spare, &mut bufs.work), l, g, p_ddot),
                (chunk, &mut bufs.chunk_host),
                (&mut raw_3, &mut slot.product),
            )?;
            first_order!(None);
            #[allow(clippy::type_complexity, reason = "the line, as functional hands it")]
            let no_lines = |gpu: &GpuResources,
                            _: (&mut Sigma<'_>, &mut [f64]),
                            _: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
                            g: &mut PartMut<'_, f64>,
                            _: &mut [f64]|
             -> Status { gpu.stream().zero(g) };
            let mut zero = vec![0.0; k * k * k];
            let [skeleton, rotation, zc_part] = &mut slot.others;
            body!(None, no_lines, (skeleton, rotation, &mut zero, zc_part));
            println!("the slot's control: {:.1} s", clock.elapsed().as_secs_f64());
            Ok(Got::Parts(parts, Some(slot)))
        })?;
        *got.get_mut().expect("unpoisoned") = Some(seen);
        Ok(())
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Extra>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Extra>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// N's adjoint `(h̄, Λ, y)` into `out` at `inputs` (h, B, the roots):
/// E^corr\[W^P\]'s by the QD walk at the contraction's floor, then Φ^SA's
/// at the point's z^c onto it.
#[allow(
    clippy::type_complexity,
    clippy::too_many_arguments,
    reason = "the point, the ends and the scratch, spelled out once"
)]
pub(crate) fn n_adjoint(
    gpu: &GpuResources,
    (f, (contraction, weights, w)): (&Functional, (Contraction, &[f64], &[f64])),
    (spare, sets): (&mut Sigma<'_>, (&DeviceStringSet<'_>, &DeviceStringSet<'_>)),
    (inputs, z): ((Part<'_, f64>, Part<'_, f64>, Part<'_, f64>), Part<'_, f64>),
    out: &mut [DeviceBuf<f64>; 3],
    ([arrays, bars], w_act): (&mut [DeviceBuf<f64>; 2], &mut DeviceBuf<f64>),
    (host, host_info, work): (
        &mut Option<PinnedBuf<f64>>,
        &mut Option<PinnedBuf<i32>>,
        &mut [f64],
    ),
    (scratch, info): (&mut DeviceScratch<'_, f64>, &mut DeviceBuf<i32>),
) -> Status {
    let counts = f.counts;
    let (m2, qm2, ny) = (inputs.0.len(), inputs.1.len(), inputs.2.len());
    let [h_bar, lambda, y] = out;
    for (buf, l) in [(&mut *h_bar, m2), (&mut *lambda, qm2), (&mut *y, ny)] {
        gpu.stream().zero(&mut part_mut(buf, 0, l))?;
    }
    qd_adjoint::qd_adjoint(
        gpu,
        f,
        weights,
        (inputs.0, inputs.1),
        sets,
        (&inputs.2, Parity::None),
        |built, energy_bars, onto, handoff, host, scratch| {
            let (blocks, pairs) = (built.blocks(), built.pairs());
            match contraction {
                Contraction::Sc => sc_adjoint::sc_effective_hamiltonian_adjoint(
                    gpu,
                    &counts,
                    &blocks,
                    &pairs,
                    w,
                    BATCH,
                    energy_bars,
                    onto,
                    handoff,
                    host,
                    scratch,
                )
                .map(|_| ()),
                Contraction::Pc => pc_adjoint::pc_effective_hamiltonian_adjoint(
                    gpu,
                    &counts,
                    &blocks,
                    &pairs,
                    w,
                    BATCH,
                    PC_FLOOR,
                    energy_bars,
                    onto,
                    handoff,
                    (host, &mut *host_info),
                    scratch,
                    &mut *info,
                )
                .map(|_| ()),
            }
        },
        (arrays, bars),
        (
            &mut part_mut(h_bar, 0, m2),
            &mut part_mut(lambda, 0, qm2),
            &mut part_mut(y, 0, ny),
        ),
        &mut *host,
        &mut *scratch,
    )?;
    zc::adjoint(
        gpu,
        f,
        (inputs.0, inputs.1),
        (spare, sets),
        (weights, inputs.2),
        z,
        (
            &mut part_mut(h_bar, 0, m2),
            &mut part_mut(lambda, 0, qm2),
            &mut part_mut(y, 0, ny),
            w_act,
        ),
        (host, work),
        scratch,
    )?;
    Ok(())
}

/// The third's recorded |R| over its bar for `term` at triple `t`.
fn over_error(record: &Value, term: &str, t: usize) -> f64 {
    let triple = TRIPLES[t];
    (record.as_array().expect("the third's visibility").iter())
        .find(|row| {
            row["term"] == term
                && (0..3).all(|i| row["triple"][i].as_u64() == Some(triple[i] as u64))
        })
        .and_then(|row| row["over_error"].as_f64())
        .unwrap_or_else(|| panic!("the third's visibility of {term} at {triple:?}"))
}

/// The committed `file`'s values in C order.
fn array(file: &str) -> Vec<f64> {
    read_in(SET, file).1
}

/// Every unit Cartesian's stacks at `p` (the module's "The inputs"): ḣ,
/// Ḃ, every root's raw ċ, κ the total and κ_nr.
pub(crate) fn stacks(p: &Point) -> [Vec<f64>; 5] {
    let w = &p.water;
    let m = w.n_mo;
    let pairs = Pairs::new(m, w.n_core, w.n_act).expect("the pairs");
    let k = p.coordinates();
    let mut out: [Vec<f64>; 5] = Default::default();
    for x in 0..k {
        let mut d = vec![0.0; k];
        d[x] = 1.0;
        let t = p.along(&d);
        let mut nr = t.kappa.clone();
        for qq in 0..m {
            for pp in 0..m {
                if pp == qq || pairs.position(pp.max(qq), pp.min(qq)).is_none() {
                    nr[pp + m * qq] = 0.0;
                }
            }
        }
        for (o, v) in out
            .iter_mut()
            .zip([&t.h_dot, &t.b_dot, &t.c_dot, &t.kappa, &nr])
        {
            o.extend_from_slice(v);
        }
    }
    out
}

/// T_abc of `t` (`n³` at `(A n + B) n + C`) along `(a, b, c)`.
pub(crate) fn contract(t: &[f64], [a, b, c]: [&[f64]; 3]) -> f64 {
    let n = a.len();
    let mut sum = 0.0;
    for i in 0..n {
        for j in 0..n {
            for l in 0..n {
                sum += t[(i * n + j) * n + l] * a[i] * b[j] * c[l];
            }
        }
    }
    sum
}

/// One group's rows: each triple's mine, want and bar.
struct Group {
    name: &'static str,
    rows: Vec<(f64, f64, f64, bool)>,
}

impl Group {
    /// The rows held (the module's "Check (a)"): every row within its bar,
    /// one the fixture records visible at least; the invisible reported.
    fn hold(&self, at: &str) {
        let mut counted = 0;
        for (t, &(mine, want, bar, visible)) in self.rows.iter().enumerate() {
            let off = (mine - want).abs();
            println!(
                "{at} {} triple {t}: mine {mine:.9e}, the fixture's {want:.9e}, off {off:.3e}, \
                 {:.3e} of the bar {bar:.3e}{}",
                self.name,
                off / bar,
                if visible {
                    ""
                } else {
                    " (not visible: not counted)"
                }
            );
            assert!(
                off <= bar,
                "{at} {} triple {t}: off {off:e}, past the bar {bar:e}",
                self.name
            );
            counted += usize::from(visible);
        }
        assert!(
            counted > 0,
            "{at} {}: no visible row was checked",
            self.name
        );
    }
}

/// The plan at `p`'s state `qd` over `stacks` ([`stacks`]'), z^c,C
/// `prefix`'s: `skeleton_second`, `rotation`, `product` and
/// `multiplier_zc`, each `n³` (the module's "The inputs").
///
/// # Panics
/// If the plan fails.
pub(crate) fn probe(p: &Point, qd: &Qd, prefix: &str, stacks: &[Vec<f64>; 5]) -> [Vec<f64>; 4] {
    parts(p, qd, prefix, stacks).0
}

/// [`probe`]'s parts, and the weight slot's control at dynamic weights.
fn parts(
    p: &Point,
    qd: &Qd,
    prefix: &str,
    stacks: &[Vec<f64>; 5],
) -> ([Vec<f64>; 4], Option<Control>) {
    match run(p, qd, prefix, stacks, Task::Parts) {
        Got::Parts(parts, slot) => (parts, slot),
        Got::Raw(_) => unreachable!("the task is the parts"),
    }
}

/// The plan of `task` at `p`'s state `qd` ([`probe`]'s arguments).
fn run(p: &Point, qd: &Qd, prefix: &str, stacks: &[Vec<f64>; 5], task: Task) -> Got {
    let n = p.coordinates();
    let tag = match qd.contraction {
        Contraction::Sc => "sc",
        Contraction::Pc => "pc",
    };
    let zcx = array(&format!("{prefix}zcx_{tag}.npy"));
    let extra = Extra {
        task,
        contraction: qd.contraction,
        weights: p.weights.clone(),
        w: qd.w.clone(),
        h_mo: p.h_mo.clone(),
        b_mo: p.b_mo.clone(),
        roots: p.roots.clone(),
        zc: qd.zc.clone(),
        stacks: stacks.clone(),
        zcs: zcx[..zcx.len() / 2].to_vec(),
        slot: p.dynamic.map(|_| {
            let w_dot = (0..n).flat_map(|x| {
                let mut d = vec![0.0; n];
                d[x] = 1.0;
                p.along(&d).w_dot
            });
            (w_dot.collect(), directions(p))
        }),
    };
    let water = p.water_at(&vec![0.0; n], p.water.c.clone());
    let plan = water::run_on(water, p.case.bases, Probe, extra);
    let got = plan.output(Probe).got.lock().expect("unpoisoned").take();
    got.expect("the probe ran")
}

/// ε / kept at the reference's least kept eigenvalue under PC, zero under
/// SC.
fn kept(prefix: &str, contraction: Contraction) -> f64 {
    match contraction {
        Contraction::Sc => 0.0,
        Contraction::Pc => {
            let least = Reference::read_case(prefix, Contraction::Pc)
                .least_kept
                .expect("PC's kept span");
            f64::EPSILON / least
        }
    }
}

/// Check (a) at `p` under `contraction` (the module's), its sets' files
/// under `prefix`.
fn check(p: &Point, prefix: &str, contraction: Contraction) {
    let dirs = directions(p);
    let one = |v: &[f64]| v.iter().map(|x| x.abs()).sum::<f64>();
    let stacks = stacks(p);
    for (qd, tag) in (p.qd.iter().zip(["sc", "pc"])).filter(|(qd, _)| qd.contraction == contraction)
    {
        let start = std::time::Instant::now();
        let ([skeleton, rotation, product, multiplier_zc], slot) = parts(p, qd, prefix, &stacks);
        let at = format!("{prefix}{tag}");
        println!("{at}: the plan in {:.1} s", start.elapsed().as_secs_f64());

        let kept = kept(prefix, qd.contraction);
        let largest = |t: &[f64]| t.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        let third = array(&format!("{prefix}third_{tag}.npy"));
        // The set's row and its bar, and k = 3 itself: the library's at
        // dynamic weights, whose own error is under the others'.
        let k3_row = array(&format!("{prefix}skeleton_adjoint_{tag}.npy"));
        let library = slot.is_some().then(|| k3_at(p, qd));
        let terms = 7 + usize::from(slot.is_some());
        let multiplier = array(&format!("{prefix}multiplier_{tag}.npy"));
        let k3_rows = k3_row.len() / 5;
        let json = |set: &str| -> Value {
            let at = nevpt2_cubic::path(&format!("{prefix}{set}.json"));
            serde_json::from_str(&std::fs::read_to_string(&at).expect("the set's json")).unwrap()
        };
        let third_record = json("third")["record"]["visibility"][tag].clone();
        let multiplier_seen: Vec<[f64; 2]> = (json("multiplier")["record"][tag]["visibility"]
            .as_array()
            .expect("the multiplier's visibility"))
        .iter()
        .map(|pair| [0, 1].map(|i| pair[i].as_f64().expect("a visibility")))
        .collect();
        let (mut n_side, mut zc_side, mut third_side) = (
            Group {
                name: "N's side",
                rows: Vec::new(),
            },
            Group {
                name: "multiplier_zc",
                rows: Vec::new(),
            },
            Group {
                name: "N‴",
                rows: Vec::new(),
            },
        );
        let mut dropped = Vec::new();
        for (t, triple) in TRIPLES.iter().enumerate() {
            let d = triple.map(|i| dirs[i].as_slice());
            let through = one(d[0]) * one(d[1]) * one(d[2]);
            let row = |term: usize, col: usize| third[(t * terms + term) * 6 + col];
            // e_corr (2) and phi (6), each value then error.
            let want = row(2, 0) + row(6, 0);
            let (k3, k3_bar) = match &library {
                Some(phi) => (contract(phi, d), 0.0),
                None => (k3_row[t], k3_row[k3_rows + t]),
            };
            let mine = contract(&skeleton, d) + contract(&rotation, d) + contract(&product, d) + k3;
            let kept_n = kept * (largest(&skeleton) + largest(&rotation) + largest(&product));
            let bar = 2.0 * (row(2, 1) + row(6, 1) + k3_bar) + kept_n * through;
            let straight = array(&format!("{prefix}straight_{tag}.npy"));
            println!(
                "{at} triple {t}: skeleton_second {:.6e}, rotation {:.6e}, product {:.6e} (the \
                 straight third {:.6e} ± {:.1e}), k3 {k3:.6e} (the row's {:.6e} ± {:.1e}); e_corr {:.6e}, phi {:.6e}",
                contract(&skeleton, d),
                contract(&rotation, d),
                contract(&product, d),
                straight[t * 6],
                straight[t * 6 + 1],
                k3_row[t],
                k3_row[k3_rows + t],
                row(2, 0),
                row(6, 0)
            );
            let seen = |term: &str| over_error(&third_record, term, t) >= VISIBLE;
            if let Some(slot) = &slot {
                let [x, y, z] = *triple;
                let [skeleton, rotation, _] = &slot.others;
                let without =
                    contract(skeleton, d) + contract(rotation, d) + slot.product[9 * x + 3 * y + z];
                dropped.push(("N's side", t, without + k3 - want, bar));
                // N‴ alone against the straight set's row.
                let (value, error) = (straight[t * 6], straight[t * 6 + 1]);
                let bar = 2.0 * error;
                let without = slot.product[9 * x + 3 * y + z];
                dropped.push(("N‴", t, without - value, bar));
                let visible = value.abs() >= VISIBLE * error;
                third_side
                    .rows
                    .push((contract(&product, d), value, bar, visible));
            }
            n_side
                .rows
                .push((mine, want, bar, seen("e_corr") && seen("phi")));
            let (f_value, f_error) = (multiplier[t * 11 + 5], multiplier[t * 11 + 6]);
            let bar = 2.0 * f_error + kept * largest(&multiplier_zc) * through;
            if let Some(slot) = &slot {
                let without = contract(&slot.others[2], d);
                dropped.push(("multiplier_zc", t, without - f_value, bar));
            }
            zc_side.rows.push((
                contract(&multiplier_zc, d),
                f_value,
                bar,
                multiplier_seen[t][1] >= VISIBLE,
            ));
        }
        n_side.hold(&at);
        zc_side.hold(&at);
        if slot.is_some() {
            third_side.hold(&at);
        }
        let mut third_seen = 0;
        for (name, t, miss, bar) in dropped {
            let over = miss.abs() / bar;
            println!("{at} {name} triple {t} without the slot: off {miss:.3e}, {over:.2} bars");
            assert!(
                name != "multiplier_zc" || over > VISIBLE,
                "{at} {name} triple {t}: without the weight slot it is off by {over:.2} bars alone"
            );
            third_seen += usize::from(name == "N‴" && over > VISIBLE);
        }
        assert!(
            slot.is_none() || third_seen > 0,
            "{at} N‴: no row tells the weight slot's absence"
        );
    }
}

/// The generators' image of the raw `y_dot` along `c_dot` at the roots `c`
/// with N's adjoint `y` (`hessian_product`'s "The QD product"), every root
/// `dim` long and side by side, formed densely:
/// K*(Σ_r ẏ_r c_rᵀ + ½ Σ_r [ȳ_r u_rᵀ − (K_u ȳ_r) c_rᵀ]).
fn image([c, c_dot, y, y_dot]: [&[f64]; 4], dim: usize) -> Vec<f64> {
    let n = c.len() / dim;
    let dot = |a: &[f64], i: usize, b: &[f64], j: usize| -> f64 {
        (0..dim).map(|e| a[i * dim + e] * b[j * dim + e]).sum()
    };
    let mut u = c_dot.to_vec();
    for r in 0..n {
        for s in 0..n {
            let half = 0.5 * (dot(c, s, c_dot, r) + dot(c, r, c_dot, s));
            (0..dim).for_each(|e| u[r * dim + e] -= half * c[s * dim + e]);
        }
    }
    let mut xi = u.clone();
    for r in 0..n {
        for s in 0..n {
            let along = dot(c, s, &u, r);
            (0..dim).for_each(|e| xi[r * dim + e] -= along * c[s * dim + e]);
        }
    }
    // M, dim × dim at `row dim + column`.
    let mut m = vec![0.0; dim * dim];
    for r in 0..n {
        let mut turned = vec![0.0; dim];
        for s in 0..n {
            let (cy, xy) = (dot(c, s, y, r), dot(&xi, s, y, r));
            (0..dim).for_each(|e| turned[e] += u[s * dim + e] * cy - c[s * dim + e] * xy);
        }
        for i in 0..dim {
            for j in 0..dim {
                let (ri, rj) = (r * dim + i, r * dim + j);
                m[i * dim + j] += (y_dot[ri] - 0.5 * turned[i]) * c[rj] + 0.5 * y[ri] * u[rj];
            }
        }
    }
    // (M − Mᵀ) C − ½ C (Q − Qᵀ), Q = Cᵀ M C.
    let mut out = vec![0.0; n * dim];
    for r in 0..n {
        for i in 0..dim {
            out[r * dim + i] = (0..dim)
                .map(|j| (m[i * dim + j] - m[j * dim + i]) * c[r * dim + j])
                .sum();
        }
    }
    // Cᵀ (M − Mᵀ) C is Q − Qᵀ.
    let first = out.clone();
    for r in 0..n {
        for s in 0..n {
            let q = dot(c, s, &first, r);
            (0..dim).for_each(|i| out[r * dim + i] -= 0.5 * c[s * dim + i] * q);
        }
    }
    out
}

/// The QD Hessian products' raw ẏ (the module's "The raw ẏ"), SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_hessian_products_raw_y_is_the_adjoints_difference_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let p = Point::unequal();
    let prefix = "qd_unequal_";
    let [d, ..] = directions(&p);
    let stacks = stacks(&p);
    let c_dot = p.along(&d).c_dot;
    let dim = p.roots.len() / p.weights.len();
    let largest = |v: &[f64]| v.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
    let off = |a: &[f64], b: &[f64]| max_abs_diff(a, b);
    for qd in &p.qd {
        let start = std::time::Instant::now();
        let at = format!("{:?}", qd.contraction);
        let step = match qd.contraction {
            Contraction::Sc => STEPS.0,
            Contraction::Pc => STEPS.1,
        };
        let Got::Raw(got) = run(&p, qd, prefix, &stacks, Task::Raw(d.clone(), step)) else {
            unreachable!("the task is the raw ẏ");
        };
        println!("{at}: the plan in {:.1} s", start.elapsed().as_secs_f64());
        let mut y_bar = 0.0;
        for (i, name) in ["ḣ̄", "Λ̇", "the raw ẏ"].into_iter().enumerate() {
            let along = |e: usize| got.samples.iter().map(move |f| f[i][e]);
            // D(s) and D(2s), and σ the largest element's by its eighth
            // difference over i = −4..4.
            let [fine, coarse] = [1_i32, 2].map(|rung| -> Vec<f64> {
                let over = f64::from(FIRST_5.denominator() * rung) * step;
                (0..got.product[i].len())
                    .map(|e| {
                        (FIRST_5.points().iter())
                            .map(|&(k, w)| {
                                f64::from(w) * got.samples[(4 + rung * k) as usize][i][e]
                            })
                            .sum::<f64>()
                            / over
                    })
                    .collect()
            });
            // √((8!)² / 16!), an eighth difference's scale at unit noise.
            let gamma: f64 = (1..=8).map(|i| f64::from(i) / f64::from(8 + i)).product();
            let sigma = (0..got.product[i].len()).fold(0.0_f64, |l, e| {
                let mut table: Vec<f64> = along(e).collect();
                while table.len() > 1 {
                    table = table.windows(2).map(|w| w[1] - w[0]).collect();
                }
                l.max(gamma.sqrt() * table[0].abs())
            });
            let spread = off(&fine, &coarse);
            let miss = off(&got.product[i], &fine);
            let bar = 2.0 * spread + 1.5 * sigma / step;
            println!(
                "{at} {name}: {:.6e} at its largest, off the stencil by {miss:.3e}, {:.3} of the \
                 bar {bar:.3e} (spread {spread:.3e}, σ {sigma:.1e})",
                largest(&got.product[i]),
                miss / bar
            );
            assert!(
                miss <= bar,
                "{at}: {name} is off the adjoint's difference by {miss:e}, past {bar:e}"
            );
            y_bar = bar;
        }
        let raw = &got.product[2];
        let mine = image([&p.roots, &c_dot, &got.y, raw], dim);
        let (miss, scale) = (
            off(&mine, &got.image),
            largest(&got.image).max(largest(raw)),
        );
        let parted = off(raw, &got.image);
        println!(
            "{at}: the image off the product's ẏ by {miss:.3e} of {scale:.3e}, the raw ẏ by {parted:.3e}"
        );
        assert!(
            miss <= ROUNDOFF * scale,
            "{at}: the raw ẏ's image is off the product's ẏ by {miss:e}"
        );
        assert!(
            parted > 10.0 * y_bar,
            "{at}: the raw ẏ and its image part by {parted:e}, under ten bars of {y_bar:e}"
        );
    }
}

/// Check (a) at the unequal-weight point (the module's doc), SC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_functional_side_at_unequal_weights_is_the_harnesss_sc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(&Point::unequal(), "qd_unequal_", Contraction::Sc);
}

/// Check (a) at the unequal-weight point (the module's doc), PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_functional_side_at_unequal_weights_is_the_harnesss_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(&Point::unequal(), "qd_unequal_", Contraction::Pc);
}

/// Check (a) at the equal-weight point (the module's doc), SC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_functional_side_at_equal_weights_is_the_harnesss_sc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(&Point::equal(), "qd_equal_", Contraction::Sc);
}

/// Check (a) at the equal-weight point (the module's doc), PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_functional_side_at_equal_weights_is_the_harnesss_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(&Point::equal(), "qd_equal_", Contraction::Pc);
}

/// Check (a) and the slot's control at the dynamic-weight point (the
/// module's doc), SC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_functional_side_at_dynamic_weights_is_the_harnesss_sc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(&Point::dynamic(), "qd_dynamic_", Contraction::Sc);
}

//! `fb_mcscf::nevpt2::cubic::qd_body::functional` (tier 4;
//! `docs/nevpt2_cubic.md`, "A QD state", "One root, assembled", "The
//! bars"): the QD body's E^corr\[W^P\] + Φ^SA side at the harness's QD
//! points, unequal and equal weights, SC and PC (PC's walk at
//! `point::PC_FLOOR`), in one plan a point and a contraction: the
//! skeleton's tenants at the region's start, the CASCI's, then
//! `functional::Spans`.
//!
//! - **The inputs**: every unit Cartesian's tangent (`Point::along`: ḣ,
//!   Ḃ, the raw ċ of every root, κ the total and κ_nr); N's adjoint by
//!   `qd_adjoint` at W^P plus `zc::adjoint` at the weights and the
//!   contraction's own z^c, as `nevpt2_cubic_qd_n_share_device`'s ȳ takes
//!   them; each 𝔞^C N″ t_C over the raw inputs (`docs/nevpt2_cubic.md`,
//!   eq. nabc), its ḣ̄ and Λ̇ the QD Hessian product's along t_C at W^P and
//!   its ẏ the raw y's tangent, the five-point stencil of N's y along
//!   (h, B, C) + s t_C at [`STEP`] (the product's ẏ is the generators'
//!   image, not N″ t_C's); the QD product through `qd_sc_cubic_product`
//!   or `qd_pc_cubic_product`; and z^c,C, the committed
//!   `qd_<point>_zcx_<sc|pc>.npy`. The skew H₂CO is C₁, so no coordinate
//!   is projected.
//! - **The stencil** is held to the product on the fields both give: its
//!   ḣ̄ and Λ̇ within [`RESOLVED`] of their largest, the miss its relative
//!   error, which the CI line carries through ẏ.
//! - **Check (a)**, along each of the straight set's seeded triples
//!   (`SEEDS`, `TRIPLES`):
//!   - (i) `skeleton_second` + `rotation` + `product` contracted, plus
//!     `qd_<point>_skeleton_adjoint_<sc|pc>.npy`'s row (k = 3 at N's
//!     adjoint), against `qd_<point>_third`'s `e_corr` + `phi`, within
//!     twice their error bars, the k = 3 row's and the stencil's relative
//!     error of the rotation part;
//!   - (ii) `multiplier_zc` contracted against `qd_<point>_multiplier`'s
//!     `f` column within twice its `f_error`;
//!   - under PC each adds ε / kept of the parts' largest element through
//!     ‖a‖₁ ‖b‖₁ ‖c‖₁, kept the reference's least kept eigenvalue.
//!   - every row is held to its bar; a row counts when its fixture
//!     records it past [`VISIBLE`] times its bar (the third's `e_corr` and
//!     `phi` rows both, the multiplier's `f` share), and each group needs
//!     one counted row at each point and contraction.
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
use fb_core_gpu::budget::{Budget, DeviceBuf, DeviceScratch, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::adjoint_xy::{self, Skeleton};
use fb_mcscf::nevpt2::adjoint::Functional;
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

use crate::nevpt2_cubic_qd_unequal_straight_device::directions;

use common::nevpt2_cubic::point::PC_FLOOR;
use common::nevpt2_cubic::qd::point::{Point, Qd};
use common::nevpt2_cubic::straight::TRIPLES;
use common::nevpt2_cubic::total::Reference;
use common::nevpt2_cubic::{self, read_in};
use common::pass::{download, upload};
use common::reference_point;
use common::water::{self, BATCH, Cas, Contraction, EriS, Run, Shared};

/// A row counts when the fixture records its |value| at this many times
/// its bar.
const VISIBLE: f64 = 10.0;
/// The directions the QD Hessian product takes at once.
const K: usize = 4;
/// The raw ẏ^C's stencil step.
const STEP: f64 = 1.0 / 16384.0;
/// The stencil's largest relative miss on ḣ̄ and Λ̇, which the product
/// gives exactly: a sanity bound that it resolves the line.
const RESOLVED: f64 = 1e-3;
/// The set whose generator writes the fixtures read here.
const SET: &str = "qd_unequal_third";

/// The plan's extra: the contraction, the state average and W^P, the
/// point's inputs and z^c, the stacks (ḣ, Ḃ, raw ċ, κ, κ_nr) and z^c,C a
/// coordinate each.
struct Extra {
    contraction: Contraction,
    weights: Vec<f64>,
    w: Vec<f64>,
    h_mo: Vec<f64>,
    b_mo: Vec<f64>,
    roots: Vec<f64>,
    zc: Vec<f64>,
    stacks: [Vec<f64>; 5],
    zcs: Vec<f64>,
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
    y_raw: DeviceBuf<f64>,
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
    got: Mutex<Option<([Vec<f64>; 4], f64)>>,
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
        // Every line in one chunk.
        let spans = Spans::new(&mut device, (&s.dims, n_atom), (&f, &sizing, nr), k, k * k);
        let own = [
            device.span(hessian.0.max(walk.0).max(phi.0)),
            device.span(cubic.0),
        ];
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let (host, chunk, work) = spans.host();
        let host = [
            host,
            hessian.1,
            walk.1,
            phi.1,
            k * product_len(&f, ny),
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
                first: dev(k * product_len(&f, ny)),
                fd_in: [m2, qm2, ny].map(dev),
                fd_out: [m2, qm2, ny].map(dev),
                y_raw: dev(k * ny),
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
            );

            let clock = std::time::Instant::now();
            // N's adjoint: E^corr[W^P]'s by the QD walk, then Φ^SA's at
            // z^c onto it.
            let gpu = held.gpu(0);
            let (host_info, info) = (&mut bufs.host_info, &mut bufs.info);
            n_adjoint(
                gpu,
                (&f, e),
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
            let len = k * product_len(&f, ny);
            let directions = (stacks.0, stacks.1, stacks.2, None);
            let none = (
                part(&bufs.h_mo, 0, 0),
                part(&bufs.h_mo, 0, 0),
                part(&bufs.h_mo, 0, 0),
            );
            let [hessian_pool, cubic_pool] = &bufs.pools;
            match e.contraction {
                Contraction::Sc => {
                    qd_sc_hessian_product(
                        gpu,
                        &f,
                        integrals,
                        (&mut *p.spare, p.sets),
                        (&e.weights, roots),
                        (&e.w, z),
                        BATCH,
                        directions,
                        none,
                        &mut part_mut(&mut bufs.first, 0, len),
                        (&mut *host, &mut bufs.work, hessian_pool),
                        &mut own,
                    )?;
                }
                Contraction::Pc => {
                    qd_pc_hessian_product(
                        gpu,
                        &f,
                        integrals,
                        (&mut *p.spare, p.sets),
                        (&e.weights, roots),
                        (&e.w, z),
                        (BATCH, PC_FLOOR, s.lwork),
                        directions,
                        none,
                        &mut part_mut(&mut bufs.first, 0, len),
                        (&mut *host, &mut *host_info, &mut bufs.work, hessian_pool),
                        &mut own,
                        &mut *info,
                    )?;
                }
            }
            // ẏ^C raw, N″ t_C's CI part: the five-point stencil of N's y
            // along the straight line (h, B, C) + s t_C, beside the
            // product's ḣ̄ and Λ̇ as a check of the stencil.
            let largest = |v: &[f64]| v.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
            let mut y_raw = vec![0.0; k * ny];
            let (mut off_h, mut off_l) = (0.0_f64, 0.0_f64);
            let product_host = download(held, &mut bufs.host, &bufs.first, len)?;
            for c in 0..k {
                let mut tangent = [vec![0.0; m2], vec![0.0; qm2], vec![0.0; ny]];
                // Stays: its terms run +h, −h, +2h, −2h, not `FIRST_5`'s ascending sum.
                for (s, wt) in [
                    (STEP, 8.0),
                    (-STEP, -8.0),
                    (2.0 * STEP, -1.0),
                    (-2.0 * STEP, 1.0),
                ] {
                    let moved = [
                        (&e.h_mo, &e.stacks[0][c * m2..(c + 1) * m2]),
                        (&e.b_mo, &e.stacks[1][c * qm2..(c + 1) * qm2]),
                        (&e.roots, &e.stacks[2][c * ny..(c + 1) * ny]),
                    ]
                    .map(|(x, d)| {
                        x.iter()
                            .zip(d)
                            .map(|(x, d)| x + s * d)
                            .collect::<Vec<f64>>()
                    });
                    for (from, to) in moved.iter().zip(&mut bufs.fd_in) {
                        upload(held, &mut bufs.host, from, to)?;
                    }
                    let [h_s, b_s, c_s] = &bufs.fd_in;
                    n_adjoint(
                        held.gpu(0),
                        (&f, e),
                        (&mut *p.spare, p.sets),
                        ((part(h_s, 0, m2), part(b_s, 0, qm2), part(c_s, 0, ny)), z),
                        &mut bufs.fd_out,
                        (&mut bufs.arrays, &mut bufs.w_act),
                        (&mut bufs.host, &mut *host_info, &mut bufs.work),
                        (&mut own, &mut *info),
                    )?;
                    for (t, (buf, l)) in tangent
                        .iter_mut()
                        .zip(bufs.fd_out.iter().zip([m2, qm2, ny]))
                    {
                        let got = download(held, &mut bufs.host, buf, l)?;
                        t.iter_mut()
                            .zip(&got)
                            .for_each(|(o, v)| *o += wt * v / (12.0 * STEP));
                    }
                }
                let at = |field: usize, l: usize| field + c * l;
                off_h = (tangent[0]
                    .iter()
                    .zip(&product_host[at(0, m2)..at(0, m2) + m2]))
                .fold(off_h, |o, (a, b)| o.max((a - b).abs()));
                off_l = (tangent[1]
                    .iter()
                    .zip(&product_host[at(k * m2, qm2)..at(k * m2, qm2) + qm2]))
                .fold(off_l, |o, (a, b)| o.max((a - b).abs()));
                y_raw[c * ny..(c + 1) * ny].copy_from_slice(&tangent[2]);
            }
            let stencil = (off_h / largest(&product_host[..k * m2]))
                .max(off_l / largest(&product_host[k * m2..k * (m2 + qm2)]));
            println!("the stencil's ḣ̄ and Λ̇ against the product's: {stencil:.2e} of their largest");
            assert!(
                stencil < RESOLVED,
                "the stencil's tangent misses the product's by {stencil:e}"
            );
            upload(held, &mut bufs.host, &y_raw, &mut bufs.y_raw)?;
            let first = (
                part(&bufs.first, 0, k * m2),
                part(&bufs.first, k * m2, k * qm2),
                part(&bufs.y_raw, 0, k * ny),
            );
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
            let cubic = |gpu: &GpuResources,
                         (spare, work): (&mut Sigma<'_>, &mut [f64]),
                         l: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
                         g: &mut PartMut<'_, f64>|
             -> Status {
                let l = (l.0, l.1, l.2, None);
                match e.contraction {
                    Contraction::Sc => qd_sc_cubic_product(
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
                    )
                    .map(|_| ()),
                    Contraction::Pc => qd_pc_cubic_product(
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
                    )
                    .map(|_| ()),
                }
            };
            println!(
                "the first-order adjoints: {:.1} s",
                clock.elapsed().as_secs_f64()
            );
            let clock = std::time::Instant::now();
            let zcs = part(&bufs.zcs, 0, k * m2);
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
                first,
                stacks,
                zcs,
                (&[], cubic),
                (&mut bufs.host, &mut bufs.chunk_host, &mut bufs.work),
                Skeleton {
                    phi: &mut phi,
                    density: &mut density,
                    weight: &mut weight,
                    w: &mut w_pq,
                },
                &mut raw,
                (skeleton, rotation, product, zc_part),
            )?;
            println!("the functional: {:.1} s", clock.elapsed().as_secs_f64());
            Ok((parts, stencil))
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
fn n_adjoint(
    gpu: &GpuResources,
    (f, e): (&Functional, &Extra),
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
        &e.weights,
        (inputs.0, inputs.1),
        sets,
        (&inputs.2, Parity::None),
        |built, energy_bars, onto, handoff, host, scratch| {
            let (blocks, pairs) = (built.blocks(), built.pairs());
            match e.contraction {
                Contraction::Sc => sc_adjoint::sc_effective_hamiltonian_adjoint(
                    gpu,
                    &counts,
                    &blocks,
                    &pairs,
                    &e.w,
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
                    &e.w,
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
        (&e.weights, inputs.2),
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
/// `multiplier_zc`, each `n³`, and the stencil's relative miss (the
/// module's "The inputs", "The stencil").
pub(crate) fn probe(
    p: &Point,
    qd: &Qd,
    prefix: &str,
    stacks: &[Vec<f64>; 5],
) -> ([Vec<f64>; 4], f64) {
    let n = p.coordinates();
    let tag = match qd.contraction {
        Contraction::Sc => "sc",
        Contraction::Pc => "pc",
    };
    let zcx = array(&format!("{prefix}zcx_{tag}.npy"));
    let extra = Extra {
        contraction: qd.contraction,
        weights: p.weights.clone(),
        w: qd.w.clone(),
        h_mo: p.h_mo.clone(),
        b_mo: p.b_mo.clone(),
        roots: p.roots.clone(),
        zc: qd.zc.clone(),
        stacks: stacks.clone(),
        zcs: zcx[..zcx.len() / 2].to_vec(),
    };
    let water = p.water_at(&vec![0.0; n], p.water.c.clone());
    let plan = water::run_on(water, p.case.bases, Probe, extra);
    let got = plan.output(Probe).got.lock().expect("unpoisoned").take();
    got.expect("the probe ran")
}

/// Check (a) at `p` (the module's), its sets' files under `prefix`.
fn check(p: &Point, prefix: &str) {
    let dirs = directions(p);
    let one = |v: &[f64]| v.iter().map(|x| x.abs()).sum::<f64>();
    let stacks = stacks(p);
    for (qd, tag) in p.qd.iter().zip(["sc", "pc"]) {
        let qd: &Qd = qd;
        let start = std::time::Instant::now();
        let ([skeleton, rotation, product, multiplier_zc], stencil) = probe(p, qd, prefix, &stacks);
        let at = format!("{prefix}{tag}");
        println!("{at}: the plan in {:.1} s", start.elapsed().as_secs_f64());

        let kept = match qd.contraction {
            Contraction::Sc => 0.0,
            Contraction::Pc => {
                let least = Reference::read_case(prefix, Contraction::Pc)
                    .least_kept
                    .expect("PC's kept span");
                f64::EPSILON / least
            }
        };
        let largest = |t: &[f64]| t.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        let third = array(&format!("{prefix}third_{tag}.npy"));
        let k3 = array(&format!("{prefix}skeleton_adjoint_{tag}.npy"));
        let multiplier = array(&format!("{prefix}multiplier_{tag}.npy"));
        let k3_rows = k3.len() / 5;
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
        let (mut n_side, mut zc_side) = (
            Group {
                name: "N's side",
                rows: Vec::new(),
            },
            Group {
                name: "multiplier_zc",
                rows: Vec::new(),
            },
        );
        for (t, triple) in TRIPLES.iter().enumerate() {
            let d = triple.map(|i| dirs[i].as_slice());
            let through = one(d[0]) * one(d[1]) * one(d[2]);
            let row = |term: usize, col: usize| third[(t * 7 + term) * 6 + col];
            // e_corr (2) and phi (6), each value then error.
            let want = row(2, 0) + row(6, 0);
            let mine =
                contract(&skeleton, d) + contract(&rotation, d) + contract(&product, d) + k3[t];
            let kept_n = kept * (largest(&skeleton) + largest(&rotation) + largest(&product));
            let rotation_d = contract(&rotation, d);
            let bar = 2.0 * (row(2, 1) + row(6, 1) + k3[k3_rows + t] + stencil * rotation_d.abs())
                + kept_n * through;
            let straight = array(&format!("{prefix}straight_{tag}.npy"));
            println!(
                "{at} triple {t}: skeleton_second {:.6e}, rotation {:.6e}, product {:.6e} (the \
                 straight third {:.6e} ± {:.1e}), k3 {:.6e}; e_corr {:.6e}, phi {:.6e}",
                contract(&skeleton, d),
                contract(&rotation, d),
                contract(&product, d),
                straight[t * 6],
                straight[t * 6 + 1],
                k3[t],
                row(2, 0),
                row(6, 0)
            );
            let seen = |term: &str| over_error(&third_record, term, t) >= VISIBLE;
            n_side
                .rows
                .push((mine, want, bar, seen("e_corr") && seen("phi")));
            let (f_value, f_error) = (multiplier[t * 11 + 5], multiplier[t * 11 + 6]);
            let bar = 2.0 * f_error + kept * largest(&multiplier_zc) * through;
            zc_side.rows.push((
                contract(&multiplier_zc, d),
                f_value,
                bar,
                multiplier_seen[t][1] >= VISIBLE,
            ));
        }
        n_side.hold(&at);
        zc_side.hold(&at);
    }
}

/// Check (a) at the unequal-weight point (the module's doc), SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_functional_side_at_unequal_weights_is_the_harnesss_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = std::time::Instant::now();
    let p = Point::unequal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    check(&p, "qd_unequal_");
}

/// Check (a) at the equal-weight point (the module's doc), SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_functional_side_at_equal_weights_is_the_harnesss_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = std::time::Instant::now();
    let p = Point::equal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    check(&p, "qd_equal_");
}

//! `fb_mcscf::nevpt2::cubic::n_parts::n_parts` (tier 4;
//! `docs/nevpt2_cubic.md`, "The correlation energy's third derivative",
//! eq. nabc, "One root, assembled", "The bars"): N's parts at one root,
//! `skeleton_second`, `rotation` and `product`, over every coordinate at
//! the harness's one-root point (`common::nevpt2_cubic::point`), SC and PC
//! (PC at `point::PC_FLOOR`), in one plan there: the skeleton's tenants at
//! the region's start, then the CASCI.
//!
//! - **The inputs**, as a step holds them: every coordinate's tangent
//!   (`Point::along` at its unit direction: ḣ, Ḃ, ċ off the root and κ the
//!   total), N's adjoint (h̄, Λ, y) by `sc_adjoint` over the contraction's
//!   walk plus `zc::adjoint` at the point's z^c, and each first-order
//!   adjoint 𝔞^C the Hessian's product along t_C at that z^c.
//! - **The coordinates under SC**: the point is Cs and SC's E_corr is not
//!   differentiable along an a′–a″ κ, so each coordinate is its unit
//!   direction less its share along the molecule's normal, not
//!   renormalized: a tensor over them contracted with in-plane directions
//!   is the Cartesian one's, since Σ_C d_C P e_C = P d = d.
//! - **Check (a)**: the `k3_adjoint` set's k = 3 (`k3_adjoint_<sc|pc>.npy`,
//!   R(h) and its bar) plus the three parts, symmetrized
//!   (`cubic::accumulate`), along the straight set's triples
//!   (`nevpt2_cubic_straight_device`'s directions, in the plane under SC)
//!   against `third_<sc|pc>.npy`'s E_corr and Φ rows summed, within twice
//!   both sides' error: the two rows' recorded bars, and k = 3's by the
//!   run's rule for a third difference, its ladder's spread
//!   |D(h) − D(2h)| contracted along the triple (D linear in the
//!   directions) plus each element's rounding (its bar less its spread)
//!   through Σ |a_A b_B c_C|. k = 3's rounding at 2⁻¹² bohr dominates.
//!   The sum's asymmetry, each part's share and whether each part is past
//!   the allowance are printed.
//! - **The guard**: the `third` and `skeleton` sets' inputs unchanged
//!   (`nevpt2_cubic::Manifest::stale`).
//!
//! Slow (`docs/testing.md`, "Slow cases"): n² product lines a contraction.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::Mutex;
use std::time::Instant;

use fb_ci::rdm::Parity;
use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::adjoint_xy::{self, Skeleton};
use fb_mcscf::nevpt2::adjoint::sc_adjoint;
use fb_mcscf::nevpt2::cubic::accumulate;
use fb_mcscf::nevpt2::cubic::n_parts::{n_parts, n_parts_scratch};
use fb_mcscf::nevpt2::cubic::product::line_len;
use fb_mcscf::nevpt2::cubic_product::{
    pc_cubic_product, pc_cubic_product_pool, pc_cubic_product_scratch, sc_cubic_product,
    sc_cubic_product_scratch,
};
use fb_mcscf::nevpt2::hessian_product::{
    pc_hessian_product, pc_hessian_product_pool, pc_hessian_product_scratch, product_len,
    sc_hessian_product, sc_hessian_product_scratch,
};
use fb_mcscf::nevpt2::pc_adjoint::HeldPool;
use fb_mcscf::nevpt2::zc;

use crate::common;

use common::nevpt2_cubic::Manifest;
use common::nevpt2_cubic::point::{self, Point};
use common::pass::{download, upload};
use common::reference_point;
use common::water::{self, BATCH, Cas, Contraction, EriS, Run, Shared};

use super::nevpt2_cubic_multiplier_device::read;
use super::nevpt2_cubic_straight_device::{TRIPLES, directions};

/// `third`'s columns: the value and its error bar; its terms' rows,
/// E_corr and Φ (`third::TERMS`).
const THIRD: (usize, usize, [usize; 2]) = (0, 1, [2, 5]);

/// The plan's extra: the point's inputs and z^c, and every coordinate's
/// tangents (ḣ, Ḃ, ċ off the root, κ the total).
pub(crate) struct Extra {
    pub(crate) contraction: Contraction,
    pub(crate) h_mo: Vec<f64>,
    pub(crate) b_mo: Vec<f64>,
    pub(crate) root: Vec<f64>,
    pub(crate) zc: Vec<f64>,
    pub(crate) stacks: [Vec<f64>; 4],
}

/// What the probe saw: the parts, N's adjoint (h̄, Λ) and the product's
/// asymmetry.
#[derive(Default)]
pub(crate) struct Got {
    pub(crate) parts: [Vec<f64>; 3],
    adjoint: [Vec<f64>; 2],
    asymmetry: f64,
    seconds: f64,
}

/// gpu0's buffers: C and h_AO, the point's h, B, root and z^c, the stacks,
/// the first-order adjoints, N's adjoint and the walk's arrays, the metric
/// and M¹, PC's status; the host ends and the products' host work.
struct Bufs {
    c: DeviceBuf<f64>,
    h_ao: DeviceBuf<f64>,
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    vector: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    stacks: [DeviceBuf<f64>; 4],
    first: DeviceBuf<f64>,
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

pub(crate) struct ProbeOutput {
    cas: Cas,
    skeleton: Option<adjoint_xy::Spans>,
    scratch: Option<[Span<f64>; 3]>,
    bufs: Bufs,
    pub(crate) got: Mutex<Option<Got>>,
}

#[derive(Clone, Copy)]
pub(crate) struct Probe;

impl Step<Run<ProbeOutput, Extra>> for Probe {
    const NAME: &'static str = "n_parts";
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
        let f = s.functional();
        let (m, q, dim) = (f.n_mo(), f.counts.aux, s.dim());
        let (m2, qm2) = (m * m, q * m * m);
        let n_atom = s.water.molecule.natoms() as usize;
        let k = 3 * n_atom;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The skeleton's tenants at the region's start, laid first.
        let spans = adjoint_xy::Spans::new(&s.dims, n_atom, m, 1);
        let _: Span<u8> = device.span(spans.gpu0().0);
        let _: Span<u8> = pinned.span(spans.gpu0().1);
        let cas = Cas::new(s, budget, (&mut device, &mut pinned))?;
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let (hessian, cubic) = match s.extra.contraction {
            Contraction::Sc => (
                sc_hessian_product_scratch(&f, &sizing, k, BATCH)?,
                sc_cubic_product_scratch(&f, &sizing, BATCH)?,
            ),
            Contraction::Pc => (
                pc_hessian_product_scratch(&f, &sizing, k, (BATCH, s.lwork))?,
                pc_cubic_product_scratch(&f, &sizing, (BATCH, s.lwork))?,
            ),
        };
        let phi = zc::adjoint_scratch(&f, 1, &sizing);
        let parts = n_parts_scratch(&f, k);
        // Every line in one chunk.
        let lines = k * k;
        let scratch = [
            device.span([hessian.0, phi.0, parts.0].into_iter().fold(0, usize::max)),
            device.span(lines * line_len(&f, dim, k)),
            device.span(cubic.0),
        ];
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let host = [
            hessian.1,
            phi.1,
            parts.1,
            k * product_len(&f, dim),
            k * qm2,
            3 * q * q,
            s.water.c.len(),
            s.water.h.len(),
        ]
        .into_iter()
        .fold(0, usize::max);
        let dev = |len: usize| budget.device(0, len.max(1));
        let pools = match s.extra.contraction {
            Contraction::Sc => [Vec::new(), Vec::new()],
            Contraction::Pc => [
                (pc_hessian_product_pool(&f.counts, 1))
                    .map(|len| budget.heap(len))
                    .collect(),
                (pc_cubic_product_pool(&f.counts))
                    .map(|len| budget.heap(len))
                    .collect(),
            ],
        };
        Ok(ProbeOutput {
            cas,
            skeleton: Some(spans),
            scratch: Some(scratch),
            bufs: Bufs {
                c: dev(s.water.c.len()),
                h_ao: dev(s.water.h.len()),
                h_mo: dev(m2),
                b_mo: dev(qm2),
                vector: dev(dim),
                z: dev(m2),
                stacks: [k * m2, k * qm2, k * dim, k * m2].map(dev),
                first: dev(k * product_len(&f, dim)),
                adjoint: [m2, qm2, dim].map(dev),
                w_act: dev(f.counts.act.pow(2)),
                arrays: [f.arrays_len(), f.arrays_len()].map(dev),
                metric: dev(q * q),
                m1: dev(3 * q * q),
                info: budget.device::<i32>(0, 1),
                work: vec![0.0; [hessian.2, cubic.2, phi.2].into_iter().fold(0, usize::max)],
                host: Some(budget.pinned(0, host)),
                line_host: Some(budget.pinned(0, cubic.1.max(1))),
                chunk_host: Some(budget.pinned(0, lines * k)),
                host_info: Some(budget.pinned::<i32>(0, 1)),
                pools: pools.map(HeldPool::new),
            },
            got: Mutex::new(None),
        })
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the adjoints, then the parts, in order"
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
        let (n, m, q, dim) = (s.dims.n_ao, f.n_mo(), f.counts.aux, s.dim());
        let (m2, qm2) = (m * m, q * m * m);
        let k = 3 * s.water.molecule.natoms() as usize;
        let floor = match e.contraction {
            Contraction::Sc => 0.0,
            Contraction::Pc => point::PC_FLOOR,
        };
        let ProbeOutput {
            cas,
            skeleton,
            scratch,
            bufs,
            got,
        } = out;
        let [scratch, chunk, line] = scratch.take().expect("laid out once");
        let (mut scratch, mut chunk, mut line) = (
            lease.device(0, scratch),
            lease.device(0, chunk),
            lease.device(0, line),
        );
        let mut tenants = skeleton.take().expect("laid out once").carve(lease);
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
            upload(held, host, &e.root, &mut bufs.vector)?;
            upload(held, host, &e.zc, &mut bufs.z)?;
            for (from, to) in e.stacks.iter().zip(&mut bufs.stacks) {
                upload(held, host, from, to)?;
            }
            let integrals = (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2));
            let (vector, z) = (part(&bufs.vector, 0, dim), part(&bufs.z, 0, m2));
            let [h_dot, b_dot, c_dot, kappa] = &bufs.stacks;
            let stacks = (
                part(h_dot, 0, k * m2),
                part(b_dot, 0, k * qm2),
                part(c_dot, 0, k * dim),
                part(kappa, 0, k * m2),
            );

            // N's adjoint: E_corr's by the walk, then Φ's at z^c onto it.
            let gpu = held.gpu(0);
            let [h_bar, lambda, y] = &mut bufs.adjoint;
            let [arrays, bars] = &mut bufs.arrays;
            sc_adjoint(
                gpu,
                &f,
                integrals,
                p.sets,
                (&vector, Parity::None),
                |x, energy_bars, l, host, scratch| {
                    water::walk_at(
                        (e.contraction, floor),
                        gpu,
                        &f,
                        (x, energy_bars, l, host, scratch),
                        (&mut bufs.host_info, &mut bufs.info),
                    )
                },
                (arrays, bars),
                (
                    &mut part_mut(h_bar, 0, m2),
                    &mut part_mut(lambda, 0, qm2),
                    &mut part_mut(y, 0, dim),
                ),
                &mut *host,
                &mut scratch,
            )?;
            zc::adjoint(
                gpu,
                &f,
                integrals,
                (&mut *p.spare, p.sets),
                (&[1.0], vector),
                z,
                (
                    &mut part_mut(h_bar, 0, m2),
                    &mut part_mut(lambda, 0, qm2),
                    &mut part_mut(y, 0, dim),
                    &mut bufs.w_act,
                ),
                (&mut *host, &mut bufs.work),
                &mut scratch,
            )?;

            // 𝔞^C, the Hessian's product along every t_C at z^c.
            let len = k * product_len(&f, dim);
            let directions = (stacks.0, stacks.1, stacks.2);
            let [hessian_pool, cubic_pool] = &bufs.pools;
            match e.contraction {
                Contraction::Sc => {
                    let none = part(&bufs.h_mo, 0, 0);
                    sc_hessian_product(
                        gpu,
                        &f,
                        integrals,
                        (&mut *p.spare, p.sets),
                        vector,
                        z,
                        BATCH,
                        directions,
                        (none, none, none),
                        (&mut part_mut(&mut bufs.first, 0, len), false),
                        (&mut *host, &mut bufs.work),
                        &mut scratch,
                    )?;
                }
                Contraction::Pc => {
                    pc_hessian_product(
                        gpu,
                        &f,
                        integrals,
                        (&mut *p.spare, p.sets),
                        vector,
                        z,
                        (BATCH, floor, s.lwork),
                        directions,
                        &mut part_mut(&mut bufs.first, 0, len),
                        (
                            &mut *host,
                            &mut bufs.host_info,
                            &mut bufs.work,
                            hessian_pool,
                        ),
                        &mut scratch,
                        &mut bufs.info,
                    )?;
                }
            }
            let first = (
                part(&bufs.first, 0, k * m2),
                part(&bufs.first, k * m2, k * qm2),
                part(&bufs.first, k * (m2 + qm2), k * dim),
            );
            let adjoint = (part(h_bar, 0, m2), part(lambda, 0, qm2), part(y, 0, dim));

            let (mut phi, mut density, mut weight, mut w_pq) = (
                vec![0.0; k * k],
                vec![0.0; n * n],
                vec![0.0; n * n],
                vec![0.0; q * q],
            );
            let mut parts: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; k * k * k]);
            let mut raw = vec![0.0; k * k * k];
            let [skeleton, rotation, product] = &mut parts;
            let (spare, sets) = (&mut *p.spare, p.sets);
            let (line_host, work, host_info, info) = (
                &mut bufs.line_host,
                &mut bufs.work,
                &mut bufs.host_info,
                &mut bufs.info,
            );
            let start = Instant::now();
            let asymmetry = n_parts(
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
                (integrals.0, integrals.1, vector),
                adjoint,
                first,
                stacks,
                (&[], |gpu, l, g| match e.contraction {
                    Contraction::Sc => sc_cubic_product(
                        gpu,
                        &f,
                        integrals,
                        (&mut *spare, sets),
                        vector,
                        z,
                        BATCH,
                        l,
                        g,
                        (&mut *line_host, &mut *work),
                        &mut line,
                    )
                    .map(|_| ()),
                    Contraction::Pc => pc_cubic_product(
                        gpu,
                        &f,
                        integrals,
                        (&mut *spare, sets),
                        vector,
                        z,
                        (BATCH, point::PC_FLOOR),
                        l,
                        g,
                        (&mut *line_host, &mut *host_info, &mut *work, cubic_pool),
                        &mut line,
                        &mut *info,
                    )
                    .map(|_| ()),
                }),
                (&mut bufs.host, &mut scratch),
                (&mut chunk, &mut bufs.chunk_host),
                Skeleton {
                    phi: &mut phi,
                    density: &mut density,
                    weight: &mut weight,
                    w: &mut w_pq,
                },
                &mut raw,
                (skeleton, rotation, product),
            )?;
            let seconds = start.elapsed().as_secs_f64();
            let host = &mut bufs.host;
            let adjoint = [
                download(held, host, &bufs.adjoint[0], m2)?,
                download(held, host, &bufs.adjoint[1], qm2)?,
            ];
            Ok(Got {
                parts,
                adjoint,
                asymmetry,
                seconds,
            })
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

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The molecule's unit normal.
fn normal(p: &Point) -> [f64; 3] {
    let at: Vec<[f64; 3]> = (p.water.molecule.atoms().iter())
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect();
    let [u, v] = [1, 2].map(|i| [0, 1, 2].map(|k| at[i][k] - at[0][k]));
    let n = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let norm = n.iter().map(|x| x * x).sum::<f64>().sqrt();
    n.map(|x| x / norm)
}

/// Every coordinate's stacks at `p` (the module's "The inputs", "The
/// coordinates under SC"): ḣ, Ḃ, ċ off the root and κ the total.
pub(crate) fn stacks(p: &Point) -> [Vec<f64>; 4] {
    let k = p.coordinates();
    let normal = normal(p);
    let mut out: [Vec<f64>; 4] = Default::default();
    for x in 0..k {
        let mut d = vec![0.0; k];
        d[x] = 1.0;
        if p.contraction == Contraction::Sc {
            let atom = &mut d[x / 3 * 3..][..3];
            let along: f64 = atom.iter().zip(&normal).map(|(u, w)| u * w).sum();
            atom.iter_mut()
                .zip(&normal)
                .for_each(|(u, w)| *u -= along * w);
        }
        let t = p.along(&d);
        let along = dot(&p.root, &t.c_dot);
        let c: Vec<f64> = (t.c_dot.iter().zip(&p.root))
            .map(|(u, r)| u - along * r)
            .collect();
        for (o, v) in out.iter_mut().zip([&t.h_dot, &t.b_dot, &c, &t.kappa]) {
            o.extend_from_slice(v);
        }
    }
    out
}

/// Σ_ABC |a_A b_B c_C| t_ABC, or with `abs` unset the contraction itself.
fn contract(t: &[f64], (a, b, c): (&[f64], &[f64], &[f64]), abs: bool) -> f64 {
    let n = a.len();
    let mut sum = 0.0;
    for (i, ai) in a.iter().enumerate() {
        for (j, bj) in b.iter().enumerate() {
            for (l, cl) in c.iter().enumerate() {
                let v = t[(i * n + j) * n + l];
                sum += match abs {
                    true => (ai * bj * cl * v).abs(),
                    false => ai * bj * cl * v,
                };
            }
        }
    }
    sum
}

/// Check (a) and the guard under `contraction` (the module's doc).
fn n_parts_are_the_third_less_k3(contraction: Contraction) {
    let tag = match contraction {
        Contraction::Sc => "sc",
        Contraction::Pc => "pc",
    };
    for set in ["third", "skeleton"] {
        Manifest::read(set)
            .stale()
            .unwrap_or_else(|e| panic!("{e}"));
    }
    let start = Instant::now();
    let p = Point::build(contraction);
    let k = p.coordinates();
    let extra = Extra {
        contraction,
        h_mo: p.h_mo.clone(),
        b_mo: p.b_mo.clone(),
        root: p.root.clone(),
        zc: p.multipliers.zc.clone(),
        stacks: stacks(&p),
    };
    let water = p.water_at(&vec![0.0; k], p.water.c.clone());
    let plan = water::run_on(water, point::BASES, Probe, extra);
    let got = plan.output(Probe).got.lock().expect("unpoisoned").take();
    let got = got.expect("the probe ran");
    println!(
        "{contraction:?}: the point and the probe in {:.1} s, the parts in {:.1} s, {} lines",
        start.elapsed().as_secs_f64(),
        got.seconds,
        k * k
    );
    for (what, (mine, want)) in [
        ("h̄", (&got.adjoint[0], &p.multipliers.h_bar)),
        ("Λ", (&got.adjoint[1], &p.multipliers.lambda)),
    ] {
        let off = (mine.iter().zip(want)).fold(0.0_f64, |l, (u, v)| l.max((u - v).abs()));
        let largest = want.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        println!(
            "{contraction:?}: N's {what} against the Lagrangian's: off {off:.2e} of {largest:.2e}"
        );
    }

    let (shape, k3) = read(&format!("k3_adjoint_{tag}.npy"));
    let k3_len = k * k * k;
    assert_eq!(shape, [5, k, k, k], "{tag}'s k3_adjoint");
    let (k3_value, k3_bar) = (&k3[..k3_len], &k3[k3_len..2 * k3_len]);
    let rung = |r: usize| &k3[(2 + r) * k3_len..(3 + r) * k3_len];
    // Each element's rounding, its bar less its ladder's spread.
    let k3_rounding: Vec<f64> = (0..k3_len)
        .map(|e| (k3_bar[e] - (rung(0)[e] - rung(1)[e]).abs()).max(0.0))
        .collect();
    let mut total = vec![0.0; k3_len];
    let [skeleton, rotation, product] = &got.parts;
    let (asymmetry, sum_rule) = accumulate(&[k3_value, skeleton, rotation, product], &mut total, k);
    let largest = total.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
    println!(
        "{contraction:?}: the sum's asymmetry {asymmetry:.3e} and sum rule {sum_rule:.3e} of its \
         largest {largest:.3e}; the product's raw asymmetry {:.3e}",
        got.asymmetry
    );

    let (shape, third) = read(&format!("third_{tag}.npy"));
    assert_eq!(shape, [TRIPLES.len(), 6, 6], "{tag}'s third");
    let dirs = directions(&p);
    for (row, triple) in TRIPLES.iter().enumerate() {
        let d = triple.map(|i| dirs[i].as_slice());
        let d = (d[0], d[1], d[2]);
        let at = |term: usize, col: usize| third[(row * 6 + term) * 6 + col];
        let want: f64 = THIRD.2.iter().map(|&t| at(t, THIRD.0)).sum();
        let third_bar: f64 = THIRD.2.iter().map(|&t| at(t, THIRD.1)).sum();
        let spread = (contract(rung(0), d, false) - contract(rung(1), d, false)).abs();
        let rounding = contract(&k3_rounding, d, true);
        let value = contract(&total, d, false);
        let shares = [k3_value, skeleton, rotation, product].map(|t| contract(t, d, false));
        let miss = (value - want).abs();
        let allowance = 2.0 * (third_bar + spread + rounding);
        let seen = shares[1..]
            .iter()
            .all(|v| (value - v - want).abs() > allowance);
        println!(
            "{contraction:?} (a) {triple:?}: {value:.10e} against {want:.10e}, miss {miss:.3e}, \
             {:.3} of the allowance {allowance:.3e} (third's bar {third_bar:.2e}, k = 3's \
             spread {spread:.2e} and rounding {rounding:.2e}); k = 3 {:.6e}, skeleton_second \
             {:.6e}, rotation {:.6e}, product {:.6e}; each part past the allowance: {seen}",
            miss / allowance,
            shares[0],
            shares[1],
            shares[2],
            shares[3]
        );
        assert!(
            miss <= allowance,
            "{contraction:?} (a) {triple:?}: {value:e} against {want:e}, past {allowance:e}"
        );
    }
    println!(
        "{contraction:?}: done in {:.1} s",
        start.elapsed().as_secs_f64()
    );
}

/// Slow ("Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn sc_n_parts_are_the_thirds_e_corr_and_phi_less_k3() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    n_parts_are_the_third_less_k3(Contraction::Sc);
}

/// Slow ("Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn pc_n_parts_are_the_thirds_e_corr_and_phi_less_k3() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    n_parts_are_the_third_less_k3(Contraction::Pc);
}

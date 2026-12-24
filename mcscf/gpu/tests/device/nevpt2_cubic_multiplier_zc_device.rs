//! `fb_mcscf::nevpt2::cubic::phi_parts`, through `multiplier_z` and with
//! `skeleton_second` at Φ's adjoint (tier 4; `docs/nevpt2_cubic.md`, "The
//! 2n+1 form"; `docs/nevpt2_hessian.md`, "The Hessian-vector product",
//! "The skeleton and its gauge", "The rotation cross terms and the κ_oo
//! rows"), SC and PC, at the harness's one-root point, in one plan there:
//! the skeleton's tenants at the region's start, then the CASCI.
//!
//! - **The tensor**: Σ_(AB|C) ⟨z^c,C, D_AB f⟩ over every coordinate, a run
//!   of one C at a time: `multiplier_z` over `phi_parts` at the committed
//!   z^c,C (`zcx_<scheme>.npy`), then `skeleton_second` at the Φ adjoint it
//!   leaves, with no κ. The tangents are each Cartesian's
//!   (`Point::along` at a unit direction: ḣ, Ḃ, ċ off the root, κ the total
//!   and κ_nr).
//! - **Check (a)**: the tensor along the straight set's triples against
//!   the multiplier set's f share (`multiplier_<scheme>.npy`'s `f`), within
//!   twice its recorded bar (`f_error`); the miss is printed against the
//!   sum's own difference bar too, since both sides take the same
//!   committed z^c,C.
//! - **Check (b)**: at a seeded z, each part against the Hessian's Φ parts
//!   at that z, as `nevpt2_cubic_multiplier_f_device` takes them: the
//!   product's share (the Hessian's product at z less at zero, paired) with
//!   τκ and κκ (`rotation_terms` at `zc::adjoint`'s adjoint) against
//!   `phi_parts`' block, and the skeleton (`adjoint_xy`'s build at X^Φ =
//!   2 h h̄^Φ + 2 Σ_Q B_Q Λ^Φ_Q and the host's Hessians, over the splits)
//!   against `skeleton_second`'s, within [`SAME`] of each one's largest.
//!
//! Slow: `nevpt2_cubic_multiplier_device`'s fast case is the harness's.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::Mutex;

use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{part, part_mut, split_at_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals_host::df_metric_hessian::{metric_derivative_into, metric_hessian};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;
use fb_mcscf::adjoint_xy::{self, Skeleton};
use fb_mcscf::gradient::MoAdjoint;
use fb_mcscf::nevpt2::cubic::skeleton_second::{skeleton_second, skeleton_second_scratch};
use fb_mcscf::nevpt2::cubic::{multiplier_z, phi_parts, phi_parts_scratch};
use fb_mcscf::nevpt2::hessian::{rotation_scratch, rotation_terms};
use fb_mcscf::nevpt2::hessian_product::{
    pc_hessian_product, pc_hessian_product_pool, pc_hessian_product_scratch, product_len,
    sc_hessian_product, sc_hessian_product_scratch,
};
use fb_mcscf::nevpt2::pc_adjoint::HeldPool;
use fb_mcscf::nevpt2::zc;
use fb_mcscf::orbital_pairs::Pairs;

use crate::common;

use common::fd;
use common::nevpt2_cubic::point::{self, Point};
use common::pass::{download, upload};
use common::reference_point;
use common::water::{self, BATCH, Cas, Contraction, EriS, Run, Shared};

use super::nevpt2_cubic_multiplier_device::read;
use super::nevpt2_cubic_multiplier_gcas_device::bilinear;
use super::nevpt2_cubic_straight_device::{TRIPLES, directions};

/// The host pool's threads.
const THREADS: usize = 8;
/// Check (b)'s seed.
const SEED: u64 = 52_370;
/// Check (b)'s bar, of each part's largest: the same terms in another
/// order.
const SAME: f64 = 1e-10;
/// The multiplier set's row: its f share, that share's bar, the sum's own
/// difference bar, and the row's length.
const F: (usize, usize, usize, usize) = (5, 6, 2, 11);

/// The plan's extra: the point's inputs, every coordinate's tangents
/// (ḣ, Ḃ, ċ off the root, κ the total and κ_nr), the committed z^c,C,
/// check (b)'s z and the host terms' pool.
struct Extra {
    contraction: Contraction,
    h_mo: Vec<f64>,
    b_mo: Vec<f64>,
    root: Vec<f64>,
    stacks: [Vec<f64>; 5],
    zcs: Vec<Vec<f64>>,
    seeded: Vec<f64>,
    pool: HostPool,
}

/// What the probe saw: check (a)'s tensor; check (b)'s block and
/// skeleton tensor, and the Hessian's parts at its z (the products'
/// pairings at z and at zero, τκ + κκ, `n × n`, and the skeleton's
/// tensor over the splits at coordinate 0).
#[derive(Default)]
pub(crate) struct Got {
    pub(crate) a: Vec<f64>,
    block: Vec<f64>,
    skeleton: Vec<f64>,
    products: [Vec<f64>; 2],
    rotation: Vec<f64>,
    skeleton_want: Vec<f64>,
}

/// gpu0's buffers: C and h_AO, the point's h, B and root, z and a zero,
/// the stacks, the product, Φ's h̄, Λ, y and 𝒲, a zero κ, PC's status;
/// the metric and M¹; the host ends and the products' host work.
struct Bufs {
    c: DeviceBuf<f64>,
    h_ao: DeviceBuf<f64>,
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    vector: DeviceBuf<f64>,
    z: [DeviceBuf<f64>; 2],
    stacks: [DeviceBuf<f64>; 5],
    product: DeviceBuf<f64>,
    h_bar: DeviceBuf<f64>,
    lambda: DeviceBuf<f64>,
    y: DeviceBuf<f64>,
    w_act: DeviceBuf<f64>,
    kappa: DeviceBuf<f64>,
    metric: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    work: Vec<f64>,
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
    pool: HeldPool,
}

struct ProbeOutput {
    cas: Cas,
    skeleton: Option<adjoint_xy::Spans>,
    scratch: Option<Span<f64>>,
    bufs: Bufs,
    got: Mutex<Option<Got>>,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Extra>> for Probe {
    const NAME: &'static str = "phi_parts";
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
        let product = match s.extra.contraction {
            Contraction::Sc => sc_hessian_product_scratch(&f, &sizing, k, BATCH)?,
            Contraction::Pc => pc_hessian_product_scratch(&f, &sizing, k, (BATCH, s.lwork))?,
        };
        let parts = phi_parts_scratch(&f, &sizing, k);
        let phi = zc::adjoint_scratch(&f, 1, &sizing);
        let rotation = rotation_scratch(&f, k);
        let second = skeleton_second_scratch(&f);
        let scratch = device.span(
            [product.0, parts.0, phi.0, rotation.0, second.0]
                .into_iter()
                .fold(0, usize::max),
        );
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let len = product_len(&f, dim);
        let host = [
            product.1,
            parts.1,
            phi.1,
            rotation.1,
            second.1,
            k * len,
            qm2,
            3 * q * q,
            s.water.c.len(),
            s.water.h.len(),
        ]
        .into_iter()
        .fold(0, usize::max);
        let dev = |len: usize| budget.device(0, len.max(1));
        let pool = match s.extra.contraction {
            Contraction::Sc => Vec::new(),
            Contraction::Pc => (pc_hessian_product_pool(&f.counts, 1))
                .map(|len| budget.heap(len))
                .collect(),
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
                z: [m2, m2].map(dev),
                stacks: [k * m2, k * qm2, k * dim, k * m2, k * m2].map(dev),
                product: dev(k * len),
                h_bar: dev(m2),
                lambda: dev(qm2),
                y: dev(dim),
                w_act: dev(f.counts.act.pow(2)),
                kappa: dev(m2),
                metric: dev(q * q),
                m1: dev(3 * q * q),
                info: budget.device::<i32>(0, 1),
                work: vec![0.0; product.2.max(parts.2)],
                host: Some(budget.pinned(0, host)),
                host_info: Some(budget.pinned::<i32>(0, 1)),
                pool: HeldPool::new(pool),
            },
            got: Mutex::new(None),
        })
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the tensor, then check (b)'s parts, in order"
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
        let mut scratch = lease.device(0, scratch.take().expect("laid out once"));
        let mut tenants = skeleton.take().expect("laid out once").carve(lease);
        let (s_x, h_x) = reference_point::one_electron(s);
        let mut m1 = vec![0.0; 3 * q * q];
        metric_derivative_into(&s.aux, &mut m1);
        let charges = point_charges(&s.water.molecule);
        let bases = (&s.dims, (&s.basis, &s.aux));
        let seen = cas.run(s, manager, held, lease, |held, p| {
            let mut seen = Got::default();
            let host = &mut bufs.host;
            upload(held, host, &s.water.c, &mut bufs.c)?;
            upload(held, host, &s.water.h, &mut bufs.h_ao)?;
            upload(held, host, &s.metric, &mut bufs.metric)?;
            upload(held, host, &m1, &mut bufs.m1)?;
            upload(held, host, &e.h_mo, &mut bufs.h_mo)?;
            upload(held, host, &e.b_mo, &mut bufs.b_mo)?;
            upload(held, host, &e.root, &mut bufs.vector)?;
            upload(held, host, &vec![0.0; m2], &mut bufs.z[1])?;
            upload(held, host, &vec![0.0; m2], &mut bufs.kappa)?;
            for (from, to) in e.stacks.iter().zip(&mut bufs.stacks) {
                upload(held, host, from, to)?;
            }
            let fit = (part(&bufs.metric, 0, q * q), part(&bufs.m1, 0, 3 * q * q));
            let (c, h_ao) = (
                part(&bufs.c, 0, s.water.c.len()),
                part(&bufs.h_ao, 0, s.water.h.len()),
            );
            let integrals = (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2));
            let [h_dot, b_dot, c_dot, kappa, kappa_nr] = &bufs.stacks;
            let tangents = (
                part(h_dot, 0, k * m2),
                part(b_dot, 0, k * qm2),
                part(c_dot, 0, k * dim),
                part(kappa, 0, k * m2),
                part(kappa_nr, 0, k * m2),
            );
            let (mut phi, mut density, mut weight, mut w_pq) = (
                vec![0.0; k * k],
                vec![0.0; n * n],
                vec![0.0; n * n],
                vec![0.0; q * q],
            );
            let mut block = vec![0.0; k * k];
            let (mut lambda_dot, mut rest) = split_at_mut(&mut bufs.product, k * qm2);
            let (mut y_dot, _) = split_at_mut(&mut rest, k * dim);

            // The tensor, and check (b)'s block and skeleton after it.
            let zcs = e.zcs.iter().chain(std::iter::once(&e.seeded));
            let mut tensor = vec![0.0; k * k * k];
            let mut skeleton_b = vec![0.0; k * k * k];
            for (cc, zcol) in zcs.enumerate() {
                upload(held, &mut bufs.host, zcol, &mut bufs.z[0])?;
                let (run, into) = match cc < k {
                    true => (cc..cc + 1, &mut tensor),
                    false => (0..1, &mut skeleton_b),
                };
                let mut parts = |_: usize, b: &mut [f64]| {
                    phi_parts(
                        held.gpu(0),
                        &f,
                        integrals,
                        (&mut *p.spare, p.sets),
                        part(&bufs.vector, 0, dim),
                        part(&bufs.z[0], 0, m2),
                        tangents,
                        (
                            &mut bufs.h_bar,
                            &mut bufs.lambda,
                            &mut bufs.y,
                            &mut bufs.w_act,
                        ),
                        (&mut lambda_dot, &mut y_dot),
                        (&mut bufs.host, &mut bufs.work),
                        &mut scratch,
                        b,
                    )
                };
                match cc < k {
                    true => multiplier_z(run.clone(), &mut block, &mut parts, into)?,
                    false => parts(0, &mut block)?,
                }
                skeleton_second(
                    &mut tenants,
                    &f,
                    manager,
                    bases,
                    held,
                    (c, h_ao),
                    fit,
                    ((&s_x, &h_x), &charges),
                    integrals,
                    (part(&bufs.h_bar, 0, m2), part(&bufs.lambda, 0, qm2)),
                    run,
                    (part(&bufs.h_bar, 0, m2), part(&bufs.lambda, 0, qm2)),
                    part(&bufs.kappa, 0, m2),
                    (&mut bufs.host, &mut scratch),
                    Skeleton {
                        phi: &mut phi,
                        density: &mut density,
                        weight: &mut weight,
                        w: &mut w_pq,
                    },
                    into,
                )?;
            }
            seen.a = tensor;
            seen.block = block;
            seen.skeleton = skeleton_b;

            // Check (b)'s Hessian parts at the seeded z (still in z[0]).
            let host = &mut bufs.host;
            let len = k * product_len(&f, dim);
            let directions = (tangents.0, tangents.1, tangents.2);
            for (at, z) in bufs.z.iter().enumerate() {
                let gpu = held.gpu(0);
                match e.contraction {
                    Contraction::Sc => {
                        let none = part(&bufs.h_mo, 0, 0);
                        sc_hessian_product(
                            gpu,
                            &f,
                            integrals,
                            (&mut *p.spare, p.sets),
                            part(&bufs.vector, 0, dim),
                            part(z, 0, m2),
                            BATCH,
                            directions,
                            (none, none, none),
                            (&mut part_mut(&mut bufs.product, 0, len), false),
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
                            part(&bufs.vector, 0, dim),
                            part(z, 0, m2),
                            (BATCH, floor, s.lwork),
                            directions,
                            &mut part_mut(&mut bufs.product, 0, len),
                            (&mut *host, &mut bufs.host_info, &mut bufs.work, &bufs.pool),
                            &mut scratch,
                            &mut bufs.info,
                        )?;
                    }
                }
                let bar = download(held, host, &bufs.product, len)?;
                let (h_bar_dot, rest) = bar.split_at(k * m2);
                let (lambda_dot, y_dot) = rest.split_at(k * qm2);
                let [h, b, c, ..] = &e.stacks;
                seen.products[at] = (0..k * k)
                    .map(|ij| {
                        let (i, j) = (ij / k, ij % k);
                        dot(&h[i * m2..][..m2], &h_bar_dot[j * m2..][..m2])
                            + dot(&b[i * qm2..][..qm2], &lambda_dot[j * qm2..][..qm2])
                            + dot(&c[i * dim..][..dim], &y_dot[j * dim..][..dim])
                    })
                    .collect();
            }
            upload(held, host, &vec![0.0; qm2], &mut bufs.lambda)?;
            upload(held, host, &vec![0.0; m2], &mut bufs.h_bar)?;
            upload(held, host, &vec![0.0; dim], &mut bufs.y)?;
            let gpu = held.gpu(0);
            zc::adjoint(
                gpu,
                &f,
                integrals,
                (&mut *p.spare, p.sets),
                (&[1.0], part(&bufs.vector, 0, dim)),
                part(&bufs.z[0], 0, m2),
                (
                    &mut part_mut(&mut bufs.h_bar, 0, m2),
                    &mut part_mut(&mut bufs.lambda, 0, qm2),
                    &mut part_mut(&mut bufs.y, 0, dim),
                    &mut bufs.w_act,
                ),
                (&mut *host, &mut bufs.work),
                &mut scratch,
            )?;
            let r = rotation_terms(
                gpu,
                &f,
                integrals,
                (part(&bufs.h_bar, 0, m2), part(&bufs.lambda, 0, qm2)),
                (tangents.0, tangents.1, tangents.3, tangents.4),
                &mut *host,
                &mut scratch,
            )?;
            seen.rotation = (0..k * k)
                .map(|ij| {
                    let (i, j) = (ij / k, ij % k);
                    r.tau[i + k * j] + r.kappa[i + k * j]
                })
                .collect();
            let h_bar = download(held, host, &bufs.h_bar, m2)?;
            let lambda = download(held, host, &bufs.lambda, qm2)?;
            // X^Φ = 2 h h̄ + 2 Σ_Q B_Q Λ_Q, B and Λ at Q + n_aux (p + n_mo r).
            let mut x_phi = vec![0.0; m2];
            for j in 0..m {
                for i in 0..m {
                    let mut v = 0.0;
                    for r in 0..m {
                        v += e.h_mo[i + m * r] * h_bar[r + m * j];
                        let (b, l) = (
                            &e.b_mo[q * (i + m * r)..][..q],
                            &lambda[q * (r + m * j)..][..q],
                        );
                        v += b.iter().zip(l).map(|(u, w)| u * w).sum::<f64>();
                    }
                    x_phi[i + m * j] = 2.0 * v;
                }
            }
            tenants.build(
                manager,
                bases,
                held,
                c,
                h_ao,
                fit,
                (&s_x, &h_x),
                &MoAdjoint {
                    h_bar: &h_bar,
                    lambda: ([None, None], &lambda),
                    x: &x_phi,
                },
                Skeleton {
                    phi: &mut phi,
                    density: &mut density,
                    weight: &mut weight,
                    w: &mut w_pq,
                },
            )?;
            let terms = e.pool.install(|| {
                [
                    kinetic_hessian(&s.basis, &density),
                    potential_en_hessian(&s.basis, &charges, &density),
                    overlap_hessian(&s.basis, &weight),
                    metric_hessian(&s.aux, &w_pq),
                ]
            });
            let one: Vec<f64> = (0..k * k)
                .map(|at| phi[at] + terms.iter().map(|t| t[at]).sum::<f64>())
                .collect();
            seen.skeleton_want = vec![0.0; k * k * k];
            multiplier_z(
                0..1,
                &mut vec![0.0; k * k],
                |_, b| {
                    b.copy_from_slice(&one);
                    Ok(())
                },
                &mut seen.skeleton_want,
            )?;
            Ok(seen)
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

/// Every Cartesian's stacks at `p` (the module's "The tensor"): ḣ, Ḃ, ċ
/// off the root, κ the total and κ_nr.
fn stacks(p: &Point) -> [Vec<f64>; 5] {
    let w = &p.water;
    let (m, nc, a) = (w.n_mo, w.n_core, w.n_act);
    let pairs = Pairs::new(m, nc, a).expect("the pairs");
    let n = p.coordinates();
    let mut out: [Vec<f64>; 5] = Default::default();
    for x in 0..n {
        let mut d = vec![0.0; n];
        d[x] = 1.0;
        let t = p.along(&d);
        let along = dot(&p.root, &t.c_dot);
        let c: Vec<f64> = (t.c_dot.iter().zip(&p.root))
            .map(|(u, r)| u - along * r)
            .collect();
        let mut nr = t.kappa.clone();
        for qq in 0..m {
            for pp in 0..m {
                if pp == qq || pairs.position(pp.max(qq), pp.min(qq)).is_none() {
                    nr[pp + m * qq] = 0.0;
                }
            }
        }
        for (o, v) in out.iter_mut().zip([&t.h_dot, &t.b_dot, &c, &t.kappa, &nr]) {
            o.extend_from_slice(v);
        }
    }
    out
}

/// The probe's plan at `p`, at the committed z^c,C `zcx` (`[2][3
/// n_atom][n_mo²]`, value then bar).
pub(crate) fn probe_at(p: &Point, zcx: &[f64]) -> Got {
    let (n, m2) = (p.coordinates(), p.h_mo.len());
    let mut seeded = fd::direction(SEED, m2);
    // z as the multipliers are: symmetric, off the diagonal, on the core's
    // and the virtuals' blocks alone.
    let w = &p.water;
    let (m, o) = (w.n_mo, w.n_core + w.n_act);
    let space = |i: usize| match i {
        _ if i < w.n_core => 0,
        _ if i < o => 1,
        _ => 2,
    };
    for j in 0..m {
        for i in 0..=j {
            let keep = i != j && space(i) == space(j) && space(i) != 1;
            let v = match keep {
                true => 0.5 * (seeded[i + m * j] + seeded[j + m * i]),
                false => 0.0,
            };
            seeded[i + m * j] = v;
            seeded[j + m * i] = v;
        }
    }
    let extra = Extra {
        contraction: p.contraction,
        h_mo: p.h_mo.clone(),
        b_mo: p.b_mo.clone(),
        root: p.root.clone(),
        stacks: stacks(p),
        zcs: zcx[..n * m2].chunks(m2).map(<[f64]>::to_vec).collect(),
        seeded,
        pool: HostPool::new(THREADS).expect("the host pool"),
    };
    let water = p.water_at(&vec![0.0; n], p.water.c.clone());
    let plan = water::run_on(water, point::BASES, Probe, extra);
    let got = plan.output(Probe).got.lock().expect("unpoisoned").take();
    got.expect("the probe ran")
}

/// The largest |a − b| over two arrays, and the largest |b|.
fn miss(a: &[f64], b: &[f64]) -> (f64, f64) {
    (a.iter().zip(b)).fold((0.0_f64, 0.0_f64), |(d, l), (u, v)| {
        (d.max((u - v).abs()), l.max(v.abs()))
    })
}

/// Checks (a) and (b) (the module's doc), SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_phi_parts_are_the_fixtures_f_share_and_the_hessians_phi_parts_sc_and_pc() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for (contraction, tag) in [(Contraction::Sc, "sc"), (Contraction::Pc, "pc")] {
        let start = std::time::Instant::now();
        let p = Point::build(contraction);
        let (_, zcx) = read(&format!("zcx_{tag}.npy"));
        let got = probe_at(&p, &zcx);
        let n = p.coordinates();
        println!(
            "{contraction:?}: the point and the probe, {:.1} s",
            start.elapsed().as_secs_f64()
        );

        // Check (b).
        let want: Vec<f64> = (0..n * n)
            .map(|i| got.products[0][i] - got.products[1][i] + got.rotation[i])
            .collect();
        let product: Vec<f64> = (0..n * n)
            .map(|i| got.products[0][i] - got.products[1][i])
            .collect();
        let block_less: Vec<f64> = (0..n * n).map(|i| got.block[i] - got.rotation[i]).collect();
        let (d, l) = miss(&block_less, &product);
        println!("{contraction:?} (b): the product's share alone: off by {d:.3e} of {l:.3e}");
        for (what, (d, l)) in [
            ("the product's share, τκ and κκ", miss(&got.block, &want)),
            ("the skeleton", miss(&got.skeleton, &got.skeleton_want)),
        ] {
            println!("{contraction:?} (b): {what}: off by {d:.3e} of the largest {l:.3e}");
            assert!(
                l > 0.0 && d <= SAME * l,
                "{contraction:?} (b): {what} off by {d:e}, past {SAME:e} of {l:e}"
            );
        }

        // Check (a).
        let (shape, rows) = read(&format!("multiplier_{tag}.npy"));
        assert_eq!(shape, [TRIPLES.len(), F.3], "{tag}'s multiplier rows");
        let dirs = directions(&p);
        for (row, [i, j, k]) in TRIPLES.iter().enumerate() {
            let at = |c: usize| rows[row * F.3 + c];
            let (share, bar, own) = (at(F.0), at(F.1), at(F.2));
            let (da, db, dc) = (&dirs[*i], &dirs[*j], &dirs[*k]);
            let mut tensor = 0.0;
            for (c, wc) in dc.iter().enumerate() {
                let slice: Vec<f64> = (0..n * n).map(|ab| got.a[ab * n + c]).collect();
                tensor += wc * bilinear(&slice, (da, db));
            }
            let allowance = 2.0 * bar;
            let miss = (tensor - share).abs();
            println!(
                "{contraction:?} (a) ({i}, {j}, {k}): share {share:.10e} ± {bar:.2e}; tensor \
                 {tensor:.10e}; miss {miss:.3e}, {:.3} of the allowance {allowance:.3e}, {:.3e} \
                 of the sum's own difference bar {own:.2e}",
                miss / allowance,
                miss / own
            );
            assert!(
                miss <= allowance,
                "{contraction:?} (a) ({i}, {j}, {k}): the tensor {tensor:e} against the share \
                 {share:e}, past {allowance:e}"
            );
        }
        println!(
            "{contraction:?}: done in {:.1} s",
            start.elapsed().as_secs_f64()
        );
    }
}

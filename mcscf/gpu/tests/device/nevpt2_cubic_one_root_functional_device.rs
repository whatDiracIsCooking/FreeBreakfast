//! `fb_mcscf::nevpt2::cubic::one_root::functional` (tier 4;
//! `docs/nevpt2_cubic.md`, "One root, assembled", "The bars"): the
//! one-root body's N and Φ side, SC and PC (PC at `point::PC_FLOOR`), in
//! one plan at the harness's one-root point: the skeleton's tenants at the
//! region's start, then the CASCI, then `functional::Spans`.
//!
//! - **The inputs**, as `nevpt2_cubic_n_parts_device`'s and
//!   `nevpt2_cubic_multiplier_zc_device`'s probes build them: every
//!   coordinate's tangent (ḣ, Ḃ, ċ off the root, κ the total and κ_nr),
//!   N's adjoint by `sc_adjoint` plus `zc::adjoint` at the point's z^c,
//!   each 𝔞^C the Hessian's product along t_C, and the committed z^c,C
//!   (`zcx_<scheme>.npy`).
//! - **The coordinates under SC**: every stack over the unit Cartesians
//!   projected into the plane, z^c,C's columns by passing each parameter's
//!   row through `total::in_plane` (P is symmetric), so every part is over
//!   n_parts' coordinates.
//! - **The check**: `functional`'s four tensors (under SC
//!   `multiplier_zc` projected on every index, as the assembly projects
//!   its own: its skeleton's A and B are the integrals' nuclear
//!   Cartesians) against
//!   `nevpt2_cubic_assembly_device::assembly`'s `skeleton_second`,
//!   `rotation`, `product` and `multiplier_zc`, the same terms in another
//!   order, within [`SAME`] of each part's largest, under PC plus ε / kept
//!   of it (the reference's least kept eigenvalue, the kept span's
//!   repeatability across plans).
//!
//! Slow (`docs/testing.md`, "Slow cases"): the assembly's plans and this.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::Mutex;

use fb_ci::rdm::Parity;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{GpuResources, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::adjoint_xy::{self, Skeleton};
use fb_mcscf::nevpt2::adjoint::sc_adjoint;
use fb_mcscf::nevpt2::cubic::one_root::functional::{Spans, functional};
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
use fb_mcscf::orbital_pairs::Pairs;

use crate::common;

use common::nevpt2_cubic::point::{self, Point};
use common::nevpt2_cubic::total::{self, Reference};
use common::pass::upload;
use common::reference_point;
use common::water::{self, BATCH, Cas, Contraction, EriS, Run, Shared};

use super::nevpt2_cubic_assembly_device::{PARTS, assembly, projected};
use super::nevpt2_cubic_multiplier_device::read;

/// The check's bar, of each part's largest: the same terms in another
/// order through the device's reductions.
const SAME: f64 = 1e-10;
/// `functional`'s tensors, in `into`'s order, by their names in the
/// assembly's [`PARTS`].
const NAMES: [&str; 4] = ["skeleton_second", "rotation", "product", "multiplier_zc"];

/// The plan's extra: the point's inputs and z^c, the stacks (ḣ, Ḃ, ċ off
/// the root, κ, κ_nr) and z^c,C a coordinate each.
struct Extra {
    contraction: Contraction,
    h_mo: Vec<f64>,
    b_mo: Vec<f64>,
    root: Vec<f64>,
    zc: Vec<f64>,
    stacks: [Vec<f64>; 5],
    zcs: Vec<f64>,
}

/// gpu0's buffers: C and h_AO, the point's h, B, root and z^c, the
/// stacks, z^c,C, the first-order adjoints, N's adjoint and the walk's
/// arrays, the metric and M¹, PC's status; the host ends and work.
struct Bufs {
    c: DeviceBuf<f64>,
    h_ao: DeviceBuf<f64>,
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    vector: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    stacks: [DeviceBuf<f64>; 5],
    zcs: DeviceBuf<f64>,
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

struct ProbeOutput {
    cas: Cas,
    spans: Option<(Spans, [Span<f64>; 2])>,
    bufs: Bufs,
    got: Mutex<Option<[Vec<f64>; 4]>>,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Extra>> for Probe {
    const NAME: &'static str = "one_root_functional";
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
        let skeleton = adjoint_xy::Spans::new(&s.dims, n_atom, m, 1);
        let _: Span<u8> = device.span(skeleton.gpu0().0);
        let _: Span<u8> = pinned.span(skeleton.gpu0().1);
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
        // Every line in one chunk.
        let spans = Spans::new(&mut device, (&s.dims, n_atom), (&f, &sizing), k, k * k);
        let own = [device.span(hessian.0.max(phi.0)), device.span(cubic.0)];
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let (host, chunk, work) = spans.host();
        let host = [
            host,
            hessian.1,
            phi.1,
            k * product_len(&f, dim),
            qm2,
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
            spans: Some((spans, own)),
            bufs: Bufs {
                c: dev(s.water.c.len()),
                h_ao: dev(s.water.h.len()),
                h_mo: dev(m2),
                b_mo: dev(qm2),
                vector: dev(dim),
                z: dev(m2),
                stacks: [k * m2, k * qm2, k * dim, k * m2, k * m2].map(dev),
                zcs: dev(k * m2),
                first: dev(k * product_len(&f, dim)),
                adjoint: [m2, qm2, dim].map(dev),
                w_act: dev(f.counts.act.pow(2)),
                arrays: [f.arrays_len(), f.arrays_len()].map(dev),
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
        let (n, m, q, dim) = (s.dims.n_ao, f.n_mo(), f.counts.aux, s.dim());
        let (m2, qm2) = (m * m, q * m * m);
        let k = 3 * s.water.molecule.natoms() as usize;
        let floor = match e.contraction {
            Contraction::Sc => 0.0,
            Contraction::Pc => point::PC_FLOOR,
        };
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
            upload(held, host, &e.root, &mut bufs.vector)?;
            upload(held, host, &e.zc, &mut bufs.z)?;
            upload(held, host, &e.zcs, &mut bufs.zcs)?;
            for (from, to) in e.stacks.iter().zip(&mut bufs.stacks) {
                upload(held, host, from, to)?;
            }
            let integrals = (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2));
            let (vector, z) = (part(&bufs.vector, 0, dim), part(&bufs.z, 0, m2));
            let [h_dot, b_dot, c_dot, kappa, kappa_nr] = &bufs.stacks;
            let stacks = (
                part(h_dot, 0, k * m2),
                part(b_dot, 0, k * qm2),
                part(c_dot, 0, k * dim),
                part(kappa, 0, k * m2),
                part(kappa_nr, 0, k * m2),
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
                &mut own,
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
                &mut own,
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
                        &mut own,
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
                        &mut own,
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
            let mut parts: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; k * k * k]);
            let mut raw = vec![0.0; k * k * k];
            let [skeleton, rotation, product, zc_part] = &mut parts;
            let sets = p.sets;
            let (line_host, host_info, info) =
                (&mut bufs.line_host, &mut bufs.host_info, &mut bufs.info);
            let cubic = |gpu: &GpuResources,
                         (spare, work): (&mut Sigma<'_>, &mut [f64]),
                         l: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
                         g: &mut PartMut<'_, f64>|
             -> Status {
                match e.contraction {
                    Contraction::Sc => sc_cubic_product(
                        gpu,
                        &f,
                        integrals,
                        (spare, sets),
                        vector,
                        z,
                        BATCH,
                        l,
                        g,
                        (&mut *line_host, work),
                        &mut line,
                    )
                    .map(|_| ()),
                    Contraction::Pc => pc_cubic_product(
                        gpu,
                        &f,
                        integrals,
                        (spare, sets),
                        vector,
                        z,
                        (BATCH, point::PC_FLOOR),
                        l,
                        g,
                        (&mut *line_host, &mut *host_info, work, cubic_pool),
                        &mut line,
                        &mut *info,
                    )
                    .map(|_| ()),
                }
            };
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
                ((integrals.0, integrals.1, vector), (&mut *p.spare, sets)),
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
            Ok(parts)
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

/// Every coordinate's stacks at `p` and z^c,C's columns over them (the
/// module's "The inputs", "The coordinates under SC"): ḣ, Ḃ, ċ off the
/// root, κ the total and κ_nr; then z^c,C, `n_mo²` a coordinate.
pub(crate) fn inputs(p: &Point, zcx: &[f64]) -> ([Vec<f64>; 5], Vec<f64>) {
    let w = &p.water;
    let (m, nc, a) = (w.n_mo, w.n_core, w.n_act);
    let pairs = Pairs::new(m, nc, a).expect("the pairs");
    let (k, m2) = (p.coordinates(), m * m);
    let sc = p.contraction == Contraction::Sc;
    let mut out: [Vec<f64>; 5] = Default::default();
    for x in 0..k {
        let mut d = vec![0.0; k];
        d[x] = 1.0;
        if sc {
            d = total::in_plane(p, &d);
        }
        let t = p.along(&d);
        let along: f64 = p.root.iter().zip(&t.c_dot).map(|(u, v)| u * v).sum();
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
    let mut zcs = zcx[..k * m2].to_vec();
    if sc {
        for e in 0..m2 {
            let row: Vec<f64> = (0..k).map(|y| zcx[y * m2 + e]).collect();
            for (y, v) in total::in_plane(p, &row).into_iter().enumerate() {
                zcs[y * m2 + e] = v;
            }
        }
    }
    (out, zcs)
}

/// The check (the module's doc), SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_functional_side_is_the_assemblys_parts_sc_and_pc() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for (contraction, tag) in [(Contraction::Sc, "sc"), (Contraction::Pc, "pc")] {
        let start = std::time::Instant::now();
        let p = Point::build(contraction);
        let want = assembly(&p);
        let (_, zcx) = read(&format!("zcx_{tag}.npy"));
        let (stacks, zcs) = inputs(&p, &zcx);
        let extra = Extra {
            contraction,
            h_mo: p.h_mo.clone(),
            b_mo: p.b_mo.clone(),
            root: p.root.clone(),
            zc: p.multipliers.zc.clone(),
            stacks,
            zcs,
        };
        let water = p.water_at(&vec![0.0; p.coordinates()], p.water.c.clone());
        let plan = water::run_on(water, point::BASES, Probe, extra);
        let got = plan.output(Probe).got.lock().expect("unpoisoned").take();
        let got = got.expect("the probe ran");
        println!(
            "{contraction:?}: the assembly and the body in {:.1} s",
            start.elapsed().as_secs_f64()
        );
        let least_kept = Reference::read(contraction).least_kept;
        let n = p.coordinates();
        let mut proj = vec![0.0; n * n];
        for x in 0..n {
            let mut e = vec![0.0; n];
            e[x] = 1.0;
            for (y, v) in total::in_plane(&p, &e).into_iter().enumerate() {
                proj[y * n + x] = v;
            }
        }
        for (mine, name) in got.iter().zip(NAMES) {
            // Under SC the skeletons' integral indices are the nuclear
            // Cartesians: projected on every index, as the assembly's.
            let mine = match (contraction, name) {
                (Contraction::Sc, "multiplier_zc") => projected(mine, &proj, n),
                _ => mine.clone(),
            };
            let at = PARTS.iter().position(|&x| x == name).expect("a part");
            let theirs = &want.parts[at];
            let largest = theirs.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
            let off = (mine.iter().zip(theirs)).fold(0.0_f64, |l, (u, v)| l.max((u - v).abs()));
            let kept = least_kept.map_or(0.0, |k| f64::EPSILON / k * largest);
            let bar = SAME * largest + kept;
            println!(
                "{contraction:?} {name}: off {off:.3e} of the largest {largest:.3e}, {:.3} of the \
                 bar {bar:.3e} (kept {kept:.2e})",
                off / bar
            );
            assert!(
                largest > 0.0 && off <= bar,
                "{contraction:?} {name}: off {off:e}, past {bar:e}"
            );
        }
    }
}

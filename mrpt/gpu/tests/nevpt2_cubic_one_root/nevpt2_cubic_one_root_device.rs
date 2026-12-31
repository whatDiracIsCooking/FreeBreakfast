//! `fb_mrpt::nevpt2::cubic::one_root` (tier 4; `docs/nevpt2_cubic.md`,
//! "One root, assembled", "The bars"), SC and PC (PC at
//! `point::PC_FLOOR`), at the harness's one-root point, in one plan
//! there: the skeleton's tenants at the region's start, the point's, then
//! `one_root::Spans`.
//!
//! - **The inputs** are the two sides' cases': N's adjoint, the
//!   first-order adjoints 𝔞^C, the tangents and z^c,C as
//!   `nevpt2_cubic_one_root_functional_device` builds them; the CP
//!   columns, the Lagrangian's (Z, z), (Z, z)^C, κ and b^A's E_cas and Z
//!   shares as `nevpt2_cubic_one_root_casscf_device` does; k = 3 the
//!   committed `k3_relaxed_<scheme>.npy` and `k3_adjoint_<scheme>.npy`.
//!   Under SC every stack is over the unit Cartesians projected into the
//!   plane.
//! - **The reordering identity**: the body's total against
//!   the assembly's, the same ten parts committed with the point this plan
//!   takes (`common::nevpt2_cubic::assembly::stored`), computed in the
//!   plans `nevpt2_cubic_assembly_device` runs, and summed here by the same
//!   `accumulate`. Under
//!   SC both are projected on every index (`total::in_plane`'s P), since
//!   the parts' integral indices are the nuclear Cartesians. The bar is
//!   the parts' bars added: k = 3's arrays are the same bytes; `z_terms`'
//!   is ε (N + κ(M)) Σ|summands| at the largest, two evaluations each
//!   within half of it: N = n_ao² n_aux the longest reduction's, κ(M) the
//!   aux metric's condition number, by which each stencil point's solve
//!   moves a fitted coefficient, ε κ(M) of itself, the summands its k = 2,
//!   1 and 0 groups' magnitudes and `k2_z`'s stencil's
//!   (`df_cubic::k2_z_magnitude`) from this plan
//!   (`nevpt2_cubic_one_root_casscf_device`, "`z_terms`' bar"); each other
//!   part's is 1e-10 of its largest element; under PC each part adds
//!   ε / kept of it; under SC all through |P| on every index. Agreement
//!   with the directional reference is the assembly's check (a).
//! - **Printed, not gated**: `z_terms` alone against its own bar, which
//!   `nevpt2_cubic_one_root_casscf_device` gates; the sum's asymmetry and
//!   its sum over the atoms on each index.
//!
//! Slow (`docs/testing.md`, "Slow cases"): this plan, SC and PC.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::Mutex;
use std::time::Instant;

use common::nevpt2_cubic::assembly::stored::stored;
use common::nevpt2_cubic::assembly::{
    PARTS, condition, in_plane_stack, inputs, plane_projector, projected, split,
};
use common::nevpt2_cubic::point::{self, Point};
use common::nevpt2_cubic::read;
use common::nevpt2_cubic::total::Reference;
use common::nevpt2_reference_point::{self as reference_point, GAUGE};
use common::nevpt2_water::{
    self as water, BATCH, Cas, Contraction, EriS, Run, SA_POINT_TOL_GRAD, Sa, Shared,
};
use common::pass::{download_part, upload};
use fb_ci::rdm::Parity;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_core::error_handling::{Result, Status};
use fb_core::testing::max_abs_diff;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{GpuResources, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::ActiveSpaceInto;
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::adjoint_xy::{self, Skeleton};
use fb_mcscf::derivative::Point as DerivativePoint;
use fb_mcscf::df_cubic::{
    self, K2Average, K2Inputs, K2Spans, K10Inputs, K10Spans, k0_z, k1_z, k2_z, k2_z_magnitude,
};
use fb_mcscf::hessian_response::Columns;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::{exy, hessian_explicit, sa_terms};
use fb_mrpt::nevpt2::adjoint::sc_adjoint;
use fb_mrpt::nevpt2::cubic::cas_parts;
use fb_mrpt::nevpt2::cubic::one_root::{Spans, one_root};
use fb_mrpt::nevpt2::cubic_product::{
    pc_cubic_product, pc_cubic_product_pool, pc_cubic_product_scratch, sc_cubic_product,
    sc_cubic_product_scratch,
};
use fb_mrpt::nevpt2::hessian_product::{
    pc_hessian_product, pc_hessian_product_pool, pc_hessian_product_scratch, product_len,
    sc_hessian_product, sc_hessian_product_scratch,
};
use fb_mrpt::nevpt2::pc_adjoint::HeldPool;
use fb_mrpt::nevpt2::zc;

use crate::common;
use crate::common::nevpt2_water::Shape as _;

/// The one root's weight.
const WEIGHTS: [f64; 1] = [1.0];
/// A part's bar, of its largest element: the same terms in another order
/// through the device's reductions.
const SAME: f64 = 1e-10;

/// The plan's extra. The functional side's: the point's h, B, root and
/// z^c, the stacks (ḣ, Ḃ, ċ off the root, κ, κ_nr) and z^c,C. The CASSCF
/// side's: C₀, the CP columns apart and packed, the Lagrangian's (Z, z),
/// (Z, z)^C, (κ_nr, κ_oo), b^A's E_cas and Z shares summed, X_N. k = 3's
/// `e3` and `skeleton`.
struct Extra {
    contraction: Contraction,
    h_mo: Vec<f64>,
    b_mo: Vec<f64>,
    root: Vec<f64>,
    zc: Vec<f64>,
    stacks: [Vec<f64>; 5],
    zcs: Vec<f64>,
    c: Vec<f64>,
    columns: (Vec<f64>, Vec<f64>),
    lambda: Vec<f64>,
    z: Vec<f64>,
    lambdas: Vec<f64>,
    kappa: (Vec<f64>, Vec<f64>),
    shares: Vec<f64>,
    x_n: Vec<f64>,
    k3: (Vec<f64>, Vec<f64>),
}

/// What the plan saw: the root, the eight parts, the total and the
/// returned asymmetries and sum rule, `z_terms`' summands elementwise,
/// and the aux metric's condition number κ(M).
struct Got {
    root: Vec<f64>,
    parts: [Vec<f64>; 8],
    total: Vec<f64>,
    sums: (f64, f64, f64),
    summands: Vec<f64>,
    condition: f64,
}

/// gpu0's buffers: the functional side's (C and h_AO, the point's h, B,
/// root and z^c, the stacks, z^c,C, the first-order adjoints, N's adjoint
/// and the walk's arrays, PC's status), the metric and M¹, the active
/// space's four; the host ends and work.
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
    active: [DeviceBuf<f64>; 4],
    info: DeviceBuf<i32>,
    work: Vec<f64>,
    host: Option<PinnedBuf<f64>>,
    line_host: Option<PinnedBuf<f64>>,
    chunk_host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
    pools: [HeldPool; 2],
}

struct ProbeOutput {
    sa: Sa,
    spans: Option<(Spans, [Span<f64>; 2])>,
    groups: Option<(K2Spans, K10Spans)>,
    bufs: Bufs,
    got: Mutex<Option<Got>>,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Extra>> for Probe {
    const NAME: &'static str = "one_root";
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
        let w = &s.water;
        let calls = [
            reference_point::least(s),
            Cas::demands(s),
            adjoint_xy::least(&s.dims, &s.aux, w.n_mo, gpus.max(1)),
            df_cubic::response_least(&s.dims, &s.aux, (w.n_mo, w.n_core, w.n_act), 1),
            sa_terms::least(&s.dims, &s.aux, w.n_mo),
            hessian_explicit::least(&s.dims, &s.aux, (w.n_core, w.n_act), 1),
            exy::least(&s.dims, w.n_mo),
        ];
        let (device, pinned) =
            (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, device, pinned);
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one layout: the body's spans follow the skeleton's, whose lengths they need"
    )]
    fn mem_budget(s: &Shared<Extra>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let f = s.functional();
        let w = &s.water;
        let (m, q, dim, a) = (f.n_mo(), f.counts.aux, s.dim(), w.n_act);
        let (m2, qm2) = (m * m, q * m * m);
        let n_atom = w.molecule.natoms() as usize;
        let k = 3 * n_atom;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The skeleton's tenants at the region's start, laid first.
        let skeleton = adjoint_xy::Spans::new(&s.dims, n_atom, m, 1);
        let _: Span<u8> = device.span(skeleton.gpu0().0);
        let _: Span<u8> = pinned.span(skeleton.gpu0().1);
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &WEIGHTS)?
            .started_at(s.extra.c.clone())
            .converged_to(SA_POINT_TOL_GRAD)
            .gauged(GAUGE);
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
        let own = [device.span(hessian.0.max(phi.0)), device.span(cubic.0)];
        // The body's, past the step's own; every line in one chunk.
        let sets = (s.alpha.clone(), s.beta.clone());
        let spans = Spans::new(
            (&mut device, &mut pinned),
            (&s.dims, n_atom),
            (&f, &sizing, &sets),
            (k * k, n_atom),
        )?;
        // The test's own z_terms groups, for its bar.
        let groups = cas_parts::spans(
            (&mut device, &mut pinned),
            (&s.dims, n_atom),
            (m, w.n_core, a),
            &sets,
            &[1.0],
            n_atom,
        )?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        common::lock_eri_and_every_gpu(budget);
        let (host, chunk, work) = spans.host();
        let host = [
            host,
            hessian.1,
            phi.1,
            k * product_len(&f, dim),
            qm2,
            3 * q * q,
            a.pow(4),
            w.c.len(),
            w.h.len(),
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
            sa,
            spans: Some((spans, own)),
            groups: Some(groups),
            bufs: Bufs {
                c: dev(w.c.len()),
                h_ao: dev(w.h.len()),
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
                active: [a * a, a.pow(4), m2 * a * a, m2 * a * a].map(dev),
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

    #[expect(
        clippy::too_many_lines,
        reason = "the two sides' inputs, the body, then the bar's groups, in order"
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
        let w = &s.water;
        let (n, m, q, dim) = (s.dims.n_ao, f.n_mo(), f.counts.aux, s.dim());
        let (nc, a, count) = (w.n_core, w.n_act, s.count());
        let (m2, qm2) = (m * m, q * m * m);
        let k = 3 * w.molecule.natoms() as usize;
        let floor = match e.contraction {
            Contraction::Sc => 0.0,
            Contraction::Pc => point::PC_FLOOR,
        };
        let ProbeOutput {
            sa,
            spans,
            groups,
            bufs,
            got,
        } = out;
        let (spans, [own, line]) = spans.take().expect("laid out once");
        let (mut own, mut line) = (lease.device(0, own), lease.device(0, line));
        let mut tenants = spans.carve(lease);
        let (s_x, h_x) = reference_point::one_electron(s);
        let mut m1 = vec![0.0; 3 * q * q];
        metric_derivative_into(&s.aux, &mut m1);
        let charges = point_charges(&w.molecule);
        let bases = (&s.dims, (&s.basis, &s.aux));
        let seen = sa.run(s, manager, held, lease, |held, p| {
            let root = download_part(held, &mut bufs.host, &p.roots, dim)?;
            let gamma = download_part(held, &mut bufs.host, &p.rdms.0, a * a)?;
            let gamma2 = download_part(held, &mut bufs.host, &p.rdms.1, a.pow(4))?;
            let host = &mut bufs.host;
            upload(held, host, &w.c, &mut bufs.c)?;
            upload(held, host, &w.h, &mut bufs.h_ao)?;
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

            // The CASSCF side's point at the plan's root.
            let fit = (part(&bufs.metric, 0, q * q), part(&bufs.m1, 0, 3 * q * q));
            let mut into = {
                let [h_eff, eri, ppaa, papa] = &mut bufs.active;
                ActiveSpaceInto {
                    h_eff: part_mut(h_eff, 0, a * a),
                    eri: part_mut(eri, 0, a.pow(4)),
                    ppaa: part_mut(ppaa, 0, m2 * a * a),
                    papa: part_mut(papa, 0, m2 * a * a),
                }
            };
            let e_core = manager.active_space(
                &s.dims,
                &s.basis,
                held,
                (p.h_ao, p.c, m),
                (nc, a),
                w.e_nuc,
                (&mut *p.work, &mut *p.slab),
                &mut into,
            )?;
            let point = DerivativePoint {
                c: p.c,
                h: p.h_ao,
                fock: p.fock,
                integrals: p.ppaa_papa,
                rdms: p.rdms,
                roots: part(&p.roots, 0, dim),
                weights: &WEIGHTS,
            };
            let input = K2Inputs {
                basis: (&s.basis, &s.aux),
                charges: &charges,
                point: &point,
                active: (e_core, &into),
                rdms: (&gamma, &gamma2),
                fit,
                first: (&s_x, &h_x),
                lambda: &e.lambda,
            };
            let columns = Columns::new((&e.columns.0, &e.columns.1, &[]), (count, dim), k);

            let (mut phi, mut density, mut weight, mut w_pq) = (
                vec![0.0; k * k],
                vec![0.0; n * n],
                vec![0.0; n * n],
                vec![0.0; q * q],
            );
            let mut parts: [Vec<f64>; 8] = std::array::from_fn(|_| vec![0.0; k.pow(3)]);
            let (mut raw, mut total) = (vec![0.0; k.pow(3)], vec![0.0; k.pow(3)]);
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
            let [p0, p1, p2, p3, p4, p5, p6, p7] = &mut parts;
            let sums = one_root(
                &mut tenants,
                &f,
                manager,
                bases,
                held,
                (
                    (part(&bufs.c, 0, w.c.len()), part(&bufs.h_ao, 0, w.h.len())),
                    fit,
                    ((&s_x, &h_x), &charges),
                ),
                ((integrals.0, integrals.1, vector), (&mut *p.spare, sets)),
                (adjoint, first, stacks, zcs),
                (&[], cubic),
                (&mut bufs.host, &mut bufs.chunk_host, &mut bufs.work),
                (
                    Skeleton {
                        phi: &mut phi,
                        density: &mut density,
                        weight: &mut weight,
                        w: &mut w_pq,
                    },
                    &mut raw,
                ),
                (&mut *p.relaxed, (&input, &columns), &e.z),
                (&e.lambdas, (&e.kappa.0, &e.kappa.1), &e.shares, &e.x_n),
                (&e.k3.0, &e.k3.1),
                [p0, p1, p2, p3, p4, p5, p6, p7],
                &mut total,
            )?;

            // z_terms' summands for its bar: its groups apart, as
            // `cas_parts::groups` calls them, and k = 2's stencil's.
            let zero = vec![0.0; e.lambda.len()];
            let (k2, k10) = groups.take().expect("laid out once");
            let (mut k2, mut k10) = (k2.carve(lease), k10.carve(lease));
            let average = K2Average {
                point: &point,
                rdms: (&gamma, &gamma2),
                z: &e.z,
                zx: &zero,
            };
            let operators = K10Inputs {
                basis: input.basis,
                h_c: (point.h, point.c),
                roots: point.roots,
                first: input.first,
                m1: fit.1,
                lambda: &e.lambda,
                z: Some((&e.z, &zero)),
            };
            let mut groups: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; k.pow(3)]);
            let [two, one, none] = &mut groups;
            k2_z(
                manager,
                &s.dims,
                held,
                (&mut k2, &mut *p.spare, p.sets),
                &input,
                &average,
                0..k,
                two,
            )?;
            k1_z(manager, &s.dims, held, (&mut k10, p.sets), &operators, one)?;
            k0_z(manager, &s.dims, held, (&mut k10, p.sets), &operators, none)?;
            let mut summands = vec![0.0; k.pow(3)];
            k2_z_magnitude(
                manager,
                &s.dims,
                held,
                (&mut k2, &mut *p.spare, p.sets),
                &input,
                &average,
                0..k,
                &mut summands,
            )?;
            for group in &groups {
                summands
                    .iter_mut()
                    .zip(group)
                    .for_each(|(t, g)| *t += g.abs());
            }
            Ok(Got {
                root,
                parts,
                total,
                sums,
                summands,
                condition: condition(&s.metric, q),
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

/// The plan's extra at `p` (the module's "The inputs").
fn extra(p: &Point) -> Extra {
    let tag = match p.contraction {
        Contraction::Sc => "sc",
        Contraction::Pc => "pc",
    };
    let w = &p.water;
    let (m, nc, a) = (w.n_mo, w.n_core, w.n_act);
    let pairs = Pairs::new(m, nc, a).expect("the pairs");
    let (n, count, dim) = (p.coordinates(), pairs.count(), p.root.len());
    let (n3, size) = (n.pow(3), count + dim);

    let (_, zcx) = read(&format!("zcx_{tag}.npy"));
    let (stacks, zcs) = inputs(p, &zcx);

    let r = &p.responses;
    let (z_o, z_c) = (
        in_plane_stack(p, &r.z_o, count),
        in_plane_stack(p, &r.z_c, dim),
    );
    let columns = Columns::new((&z_o, &z_c, &[]), (count, dim), n);
    let mut lambda = vec![0.0; n * size];
    for (i, column) in lambda.chunks_mut(size).enumerate() {
        columns.pack(i, column);
    }
    let (_, zx) = read(&format!("responses_zx_{tag}.npy"));
    let (nr, oo) = split(&p.tangents.kappa, &pairs, m);
    let (shape, b) = read(&format!("b_shares_{tag}.npy"));
    let n_param = shape[1];
    assert_eq!(shape, [3, n_param, n], "b_shares_{tag}.npy's shape");
    let mut shares = vec![0.0; n * count];
    for c in 0..n {
        for at in 0..count {
            shares[c * count + at] = b[(n_param + at) * n + c] + b[(2 * n_param + at) * n + c];
        }
    }
    let k3 = |set: &str| {
        let (shape, v) = read(&format!("{set}_{tag}.npy"));
        assert_eq!(shape, [5, n, n, n], "{set}_{tag}.npy's shape");
        v[..n3].to_vec()
    };
    Extra {
        contraction: p.contraction,
        h_mo: p.h_mo.clone(),
        b_mo: p.b_mo.clone(),
        root: p.root.clone(),
        zc: p.multipliers.zc.clone(),
        stacks,
        zcs,
        c: w.c.clone(),
        lambda,
        columns: (z_o, z_c),
        z: [&p.multipliers.z_o[..], &p.multipliers.z_c[..]].concat(),
        lambdas: in_plane_stack(p, &zx[..n * size], size),
        kappa: (in_plane_stack(p, &nr, m * m), in_plane_stack(p, &oo, m * m)),
        shares: in_plane_stack(p, &shares, count),
        x_n: p.multipliers.x.clone(),
        k3: (k3("k3_relaxed"), k3("k3_adjoint")),
    }
}

/// The reordering identity (the module's doc), SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_one_root_bodys_total_is_the_assemblys_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for contraction in [Contraction::Sc, Contraction::Pc] {
        let start = Instant::now();
        let committed = stored(contraction);
        let p = &committed.point;
        let n = p.coordinates();
        let water = p.water_at(&vec![0.0; n], p.water.c.clone());
        let plan = water::run_on(water, point::BASES, Probe, extra(p));
        let got = plan.output(Probe).got.lock().expect("unpoisoned").take();
        let mut got = got.expect("the probe ran");
        let overlap: f64 = got.root.iter().zip(&p.root).map(|(u, v)| u * v).sum();
        println!(
            "{contraction:?}: the body's plan, {:.1} s; the roots' overlap {overlap}",
            start.elapsed().as_secs_f64()
        );
        assert!(
            (overlap - 1.0).abs() < 1e-8,
            "{contraction:?}: the plan's root is not the point's, overlap {overlap}"
        );
        let want = committed.summed();

        // The bar (the module's doc), every term through |P| under SC.
        let w = &p.water;
        let (n_ao, n_aux) = (w.c.len() / w.n_mo, p.b_mo.len() / (w.n_mo * w.n_mo));
        let reduction = (n_ao * n_ao * n_aux) as f64;
        let kept = (Reference::read(contraction).least_kept).map_or(0.0, |k| f64::EPSILON / k);
        let largest = |t: &[f64]| t.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        let mut constant = 0.0;
        for (name, part) in PARTS[2..].iter().zip(&got.parts) {
            constant += match *name {
                "z_terms" => kept * largest(part),
                _ => (SAME + kept) * largest(part),
            };
        }
        let mut bar = vec![constant; n.pow(3)];
        let (mut mine, mut theirs) = (got.total.clone(), want.total.clone());
        let [_, z_terms, ..] = &mut got.parts;
        if contraction == Contraction::Sc {
            let proj = plane_projector(p);
            mine = projected(&mine, &proj, n);
            theirs = projected(&theirs, &proj, n);
            *z_terms = projected(z_terms, &proj, n);
            let abs: Vec<f64> = proj.iter().map(|x| x.abs()).collect();
            bar = projected(&bar, &abs, n);
            got.summands = projected(&got.summands, &abs, n);
        }
        let summand = largest(&got.summands);
        let z_bar = f64::EPSILON * (reduction + got.condition) * summand;
        bar.iter_mut().for_each(|b| *b += z_bar);
        let z_committed = committed.parts.part("z_terms");
        let z_miss = max_abs_diff(z_terms, z_committed);
        let z_own = z_bar + kept * largest(z_committed);
        println!(
            "{contraction:?} z_terms: |one_root − the assembly's| {z_miss:.3e}, {:.3} of its own \
             bar {z_own:.3e}: Σ|summands| at its largest {summand:.3e}, N = n_ao² n_aux = \
             {reduction:.0}, κ(M) = {:.3e}",
            z_miss / z_own,
            got.condition
        );
        let (asymmetry, sum_asymmetry, sum_rule) = got.sums;
        let total_largest = largest(&theirs);
        println!(
            "{contraction:?}: the product's raw asymmetry {asymmetry:.3e}; the sum's asymmetry \
             {sum_asymmetry:.3e} and sum rule {sum_rule:.3e} (the assembly's {:.3e} and {:.3e}) \
             of its largest {total_largest:.3e}",
            want.asymmetry, want.sum_rule
        );
        // The worst element by its own bar.
        let (mut worst, mut at) = (0.0_f64, 0);
        for (e, ((u, v), b)) in mine.iter().zip(&theirs).zip(&bar).enumerate() {
            if (u - v).abs() / b > worst {
                (worst, at) = ((u - v).abs() / b, e);
            }
        }
        let off = (mine.iter().zip(&theirs)).fold(0.0_f64, |l, (u, v)| l.max((u - v).abs()));
        println!(
            "{contraction:?}: |one_root − the assembly| {off:.3e} at most, {:.3e} of the total's \
             largest; the worst element {at}, {worst:.3} of its bar {:.3e}",
            off / total_largest,
            bar[at]
        );
        assert!(
            total_largest > 0.0 && worst <= 1.0,
            "{contraction:?}: element {at} off by {:e}, past its bar {:e}",
            (mine[at] - theirs[at]).abs(),
            bar[at]
        );
        println!(
            "{contraction:?}: done in {:.1} s",
            start.elapsed().as_secs_f64()
        );
    }
}

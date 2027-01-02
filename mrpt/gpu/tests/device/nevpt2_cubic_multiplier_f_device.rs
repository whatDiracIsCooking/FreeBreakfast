//! `common::nevpt2_cubic::multiplier`'s f share against the NEVPT2
//! Hessian's Φ parts (tier 4; `docs/nevpt2_cubic.md`, "The 2n+1 form",
//! "The bars"; `docs/nevpt2_hessian.md`, "The Hessian-vector product",
//! "The skeleton and its gauge", "The rotation cross terms and the κ_oo
//! rows"), SC and PC, at the harness's point and its own z^c.
//!
//! - **The term**: ⟨z^c, D_ab f⟩ along the pairs of
//!   `nevpt2_cubic_multiplier_gcas_device` (the straight set's directions,
//!   under SC in the molecule's plane), the Richardson value of
//!   `multiplier::multiplier_term`'s f share at the multiplier set's step,
//!   and its bar, both committed
//!   (`nevpt2_cubic_multiplier_f_device_fd.json`, the generator below, as
//!   that file's), with its guard: g at the point itself against the
//!   reference's copy (that file's `at_the_point`).
//! - **The Φ parts**, each the Hessian's at z^c less the same at z^c = 0,
//!   so Φ's alone, every part linear in z^c:
//!   - the product, `sc_hessian_product` or `pc_hessian_product` along the
//!     directions' tangents t_d (`Point::along`, the CI part off the root)
//!     at z^c and at zero, paired ⟨t_a, H t_b⟩;
//!   - the rotation cross terms τκ and κκ, `hessian::rotation_terms` at
//!     Φ's adjoint (`zc::adjoint`'s h̄^Φ and Λ^Φ), κ the total;
//!   - the skeleton, `adjoint_xy::Tenants::build` at Φ's adjoint with
//!     X^Φ = 2 h h̄^Φ + 2 Σ_Q B_Q Λ^Φ_Q, and the host's kinetic, potential,
//!     overlap and metric Hessians at its forms, in the products' plan
//!     beside the `water::Cas` (its tenants at the region's start), at the
//!     point's own C₀ and h_AO uploaded: the Cas's C is C₀ canonicalized
//!     again, its columns' signs the eigensolver's from run to run, and
//!     Φ's adjoint is in C₀'s orbitals.
//! - **The κ_oo rows are not Φ's**: they are Z·g's second derivative along
//!   κ_oo (the Hessian page's "The κ_oo rows", eq. koo3's BCH term), which
//!   the Z-vector equation writes through X_N, and Φ's share of X_N moves
//!   them with z^c. f's own κ_oo terms are in t's κ, so the product and the
//!   cross terms carry them. Their z^c difference is not summed, and the
//!   check holds it past ten allowances, so it is seen.
//! - **Check (a)**: the product, τκ, κκ and the skeleton against the term,
//!   within twice the term's bar plus [`RELATIVE`] of the largest of the
//!   term and the parts, each pair, SC and PC; and the skeleton beside the
//!   Cas against the same in a plan of its own (no Cas, no CASCI) within
//!   that allowance.
//!
//! Slow: `nevpt2_cubic_multiplier_device`'s fast case is the harness's.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::Mutex;

use common::nevpt2_cubic::point::{self, Point};
use common::nevpt2_cubic::straight::{PAIRS, directions};
use common::nevpt2_water::{self as water, BATCH, Cas, Contraction, EriS, Run, Shared};
use common::pass::{download, upload};
use common::{fd, reference_point};
use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{self, part, part_mut, split_at_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_integrals::df_eri::EriManager;
use fb_integrals_host::df_metric_hessian::{metric_derivative_into, metric_hessian};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;
use fb_mcscf::adjoint_xy::{self, Skeleton};
use fb_mcscf::gradient::MoAdjoint;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mrpt::nevpt2::hessian::{RotationTerms, rotation_scratch, rotation_terms, rotation_x};
use fb_mrpt::nevpt2::hessian_product::{
    pc_hessian_product, pc_hessian_product_pool, pc_hessian_product_scratch, product_len,
    sc_hessian_product, sc_hessian_product_scratch,
};
use fb_mrpt::nevpt2::pc_adjoint::HeldPool;
use fb_mrpt::zc;

use super::nevpt2_cubic_multiplier_device::SCHEMES;
use super::nevpt2_cubic_multiplier_gcas_device::{TAKEN, at_the_point, own_terms};
use crate::common;
use crate::common::nevpt2_water::Shape as _;

const TEST: &str = "nevpt2_cubic_multiplier_f_device";
/// The term's share this file holds: f's.
const SHARE: usize = 1;
/// The host pool's threads.
const THREADS: usize = 8;
/// The directions the parts are taken along, the straight set's.
const K: usize = 3;
/// The analytic side's share of the bar, of the largest term or part:
/// the CP columns' 1e-10 residuals through the parts.
const RELATIVE: f64 = 1e-7;

/// Which plan a probe is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    /// The products, Φ's adjoint, the rotation terms and the skeleton at
    /// that adjoint, its tenants laid before the Cas's.
    Rest,
    /// The skeleton at the rest's adjoint alone, its own plan.
    Skeleton,
}

/// The plan's extra: the point's inputs and z^c, the directions' stacks
/// (ḣ, Ḃ, ċ off the root, κ the total and κ_nr), Φ's adjoint for the
/// skeleton, the host terms' pool and the part.
struct Extra {
    contraction: Contraction,
    h_mo: Vec<f64>,
    b_mo: Vec<f64>,
    root: Vec<f64>,
    zc: Vec<f64>,
    stacks: [Vec<f64>; 5],
    adjoint: Option<(Vec<f64>, Vec<f64>)>,
    pool: HostPool,
    part: Part,
}

/// What a probe saw: the products' pairings ⟨t_i, H t_j⟩ at z^c and at
/// zero (`K × K` at `i K + j`), the rotation terms at Φ's adjoint, Φ's
/// adjoint (h̄^Φ, Λ^Φ), and the skeleton (`3 n_atom × 3 n_atom` at
/// `x 3 n_atom + y`).
#[derive(Default)]
struct Got {
    products: [Vec<f64>; 2],
    rotation: Option<RotationTerms>,
    adjoint: Option<(Vec<f64>, Vec<f64>)>,
    skeleton: Vec<f64>,
}

/// gpu0's buffers: the point's h, B and root, z^c and a zero, the stacks,
/// the product, Φ's h̄, Λ, y and 𝒲, PC's status; the metric and M¹; the
/// host ends and the product's host work.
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
    metric: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    work: Vec<f64>,
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
    pool: HeldPool,
}

struct ProbeOutput {
    cas: Option<Cas>,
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
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The skeleton's tenants first, at the region's start, where its
        // explicit pass and walk carve their resident scratch.
        let spans = adjoint_xy::Spans::new(&s.dims, n_atom, m, 1);
        let _: Span<u8> = device.span(spans.gpu0().0);
        let _: Span<u8> = pinned.span(spans.gpu0().1);
        let skeleton = Some(spans);
        let cas = (s.extra.part == Part::Rest)
            .then(|| Cas::new(s, budget, (&mut device, &mut pinned)))
            .transpose()?;
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let product = match s.extra.contraction {
            Contraction::Sc => sc_hessian_product_scratch(&f, &sizing, K, BATCH)?,
            Contraction::Pc => pc_hessian_product_scratch(&f, &sizing, K, (BATCH, s.lwork))?,
        };
        let phi = zc::adjoint_scratch(&f, 1, &sizing);
        let rotation = rotation_scratch(&f, K);
        let scratch = device.span(product.0.max(phi.0).max(K * m2 + rotation.0));
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        common::lock_eri_and_every_gpu(budget);
        let len = product_len(&f, dim);
        let host = [product.1, phi.1, rotation.1, K * len, qm2, 3 * q * q]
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
            skeleton,
            scratch: Some(scratch),
            bufs: Bufs {
                c: dev(s.water.c.len()),
                h_ao: dev(s.water.h.len()),
                h_mo: dev(m2),
                b_mo: dev(qm2),
                vector: dev(dim),
                z: [m2, m2].map(dev),
                stacks: [K * m2, K * qm2, K * dim, K * m2, K * m2].map(dev),
                product: dev(K * len),
                h_bar: dev(m2),
                lambda: dev(qm2),
                y: dev(dim),
                w_act: dev(f.counts.act.pow(2)),
                metric: dev(q * q),
                m1: dev(3 * q * q),
                info: budget.device::<i32>(0, 1),
                work: vec![0.0; product.2.max(phi.2)],
                host: Some(budget.pinned(0, host)),
                host_info: Some(budget.pinned::<i32>(0, 1)),
                pool: HeldPool::new(pool),
            },
            got: Mutex::new(None),
        })
    }

    #[expect(clippy::too_many_lines, reason = "the parts, in order")]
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
        let (m, q, dim) = (f.n_mo(), f.counts.aux, s.dim());
        let (m2, qm2) = (m * m, q * m * m);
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
        if e.part == Part::Skeleton {
            let (h_bar, lambda) = e.adjoint.as_ref().expect("Φ's adjoint");
            upload(held, &mut bufs.host, &s.water.c, &mut bufs.c)?;
            upload(held, &mut bufs.host, &s.water.h, &mut bufs.h_ao)?;
            let mut tenants = skeleton.take().expect("laid out once").carve(lease);
            let (c, h_ao) = (
                part(&bufs.c, 0, s.water.c.len()),
                part(&bufs.h_ao, 0, s.water.h.len()),
            );
            let seen = Got {
                skeleton: skeleton_at(
                    s,
                    manager,
                    held,
                    (&mut bufs.host, &mut bufs.metric, &mut bufs.m1),
                    &mut tenants,
                    (c, h_ao),
                    (h_bar, lambda),
                )?,
                ..Got::default()
            };
            *got.get_mut().expect("unpoisoned") = Some(seen);
            return Ok(());
        }
        let cas = cas.as_mut().expect("the rest's");
        let spans = skeleton.take().expect("laid out once");
        let seen = cas.run(s, manager, held, lease, |held, p| {
            let mut seen = Got::default();
            let host = &mut bufs.host;
            upload(held, host, &e.h_mo, &mut bufs.h_mo)?;
            upload(held, host, &e.b_mo, &mut bufs.b_mo)?;
            upload(held, host, &e.root, &mut bufs.vector)?;
            upload(held, host, &e.zc, &mut bufs.z[0])?;
            upload(held, host, &vec![0.0; m2], &mut bufs.z[1])?;
            for (from, to) in e.stacks.iter().zip(&mut bufs.stacks) {
                upload(held, host, from, to)?;
            }
            let integrals = (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2));
            let [h_dot, b_dot, c_dot, kappa, kappa_nr] = &bufs.stacks;
            let directions = (
                part(h_dot, 0, K * m2),
                part(b_dot, 0, K * qm2),
                part(c_dot, 0, K * dim),
            );
            let len = K * product_len(&f, dim);
            // The products at z^c and at zero, paired with the tangents.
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
                let (h_bar_dot, rest) = bar.split_at(K * m2);
                let (lambda_dot, y_dot) = rest.split_at(K * qm2);
                let [h, b, c, ..] = &e.stacks;
                seen.products[at] = (0..K * K)
                    .map(|ij| {
                        let (i, j) = (ij / K, ij % K);
                        dot(&h[i * m2..][..m2], &h_bar_dot[j * m2..][..m2])
                            + dot(&b[i * qm2..][..qm2], &lambda_dot[j * qm2..][..qm2])
                            + dot(&c[i * dim..][..dim], &y_dot[j * dim..][..dim])
                    })
                    .collect();
            }

            // Φ's adjoint, and the rotation terms at it.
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
            let at = (part(&bufs.h_bar, 0, m2), part(&bufs.lambda, 0, qm2));
            let (mut x_t, mut rest) = split_at_mut(&mut scratch, K * m2);
            let tangents = (part(h_dot, 0, K * m2), part(b_dot, 0, K * qm2));
            rotation_x(gpu, &f, at.0, at.1, tangents.0, tangents.1, &mut x_t)?;
            seen.rotation = Some(rotation_terms(
                gpu,
                &f,
                integrals,
                at,
                (
                    part(&x_t, 0, K * m2),
                    part(kappa, 0, K * m2),
                    part(kappa_nr, 0, K * m2),
                ),
                &mut *host,
                &mut rest,
            )?);
            let adjoint = (
                download(held, host, &bufs.h_bar, m2)?,
                download(held, host, &bufs.lambda, qm2)?,
            );
            // The adjoint is in the point's orbitals, C₀; the Cas's own C
            // (`p.c`) is C₀ re-canonicalized, its columns' signs the
            // eigensolver's, so the skeleton takes C₀ and h_AO up.
            upload(held, host, &s.water.c, &mut bufs.c)?;
            upload(held, host, &s.water.h, &mut bufs.h_ao)?;
            let mut tenants = spans.carve(lease);
            seen.skeleton = skeleton_at(
                s,
                manager,
                held,
                (&mut bufs.host, &mut bufs.metric, &mut bufs.m1),
                &mut tenants,
                (
                    part(&bufs.c, 0, s.water.c.len()),
                    part(&bufs.h_ao, 0, s.water.h.len()),
                ),
                (&adjoint.0, &adjoint.1),
            )?;
            seen.adjoint = Some(adjoint);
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
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The skeleton at Φ's adjoint over `c` and `h_ao` in `tenants`, the
/// device's part and the host's four Hessians summed.
fn skeleton_at(
    s: &Shared<Extra>,
    manager: &EriManager,
    held: &mut Held<'_>,
    (host, metric, m1_d): (
        &mut Option<PinnedBuf<f64>>,
        &mut DeviceBuf<f64>,
        &mut DeviceBuf<f64>,
    ),
    tenants: &mut adjoint_xy::Tenants<'_>,
    (c, h_ao): (device::Part<'_, f64>, device::Part<'_, f64>),
    (h_bar, lambda): (&[f64], &[f64]),
) -> Result<Vec<f64>> {
    let e = &s.extra;
    let f = s.functional();
    let (n, m, q) = (s.dims.n_ao, f.n_mo(), f.counts.aux);
    let m2 = m * m;
    let x = 3 * s.water.molecule.natoms() as usize;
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
    let (s_x, h_x) = reference_point::one_electron(s);
    let mut m1 = vec![0.0; 3 * q * q];
    metric_derivative_into(&s.aux, &mut m1);
    upload(held, host, &s.metric, metric)?;
    upload(held, host, &m1, m1_d)?;
    let fit = (part(metric, 0, q * q), part(m1_d, 0, 3 * q * q));
    let (mut phi, mut density, mut weight, mut w_pq) = (
        vec![0.0; x * x],
        vec![0.0; n * n],
        vec![0.0; n * n],
        vec![0.0; q * q],
    );
    tenants.build(
        manager,
        (&s.dims, (&s.basis, &s.aux)),
        held,
        c,
        h_ao,
        fit,
        (&s_x, &h_x),
        &MoAdjoint {
            h_bar,
            lambda: ([None, None], lambda),
            x: &x_phi,
        },
        Skeleton {
            phi: &mut phi,
            density: &mut density,
            weight: &mut weight,
            w: &mut w_pq,
        },
    )?;
    let charges = point_charges(&s.water.molecule);
    let terms = e.pool.install(|| {
        [
            kinetic_hessian(&s.basis, &density),
            potential_en_hessian(&s.basis, &charges, &density),
            overlap_hessian(&s.basis, &weight),
            metric_hessian(&s.aux, &w_pq),
        ]
    });
    Ok((0..x * x)
        .map(|at| phi[at] + terms.iter().map(|t| t[at]).sum::<f64>())
        .collect())
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The stacks along `dirs` at `p` (the module's "The Φ parts"): ḣ, Ḃ, ċ
/// off the root, κ the total and κ_nr.
fn stacks(p: &Point, dirs: &[Vec<f64>; K]) -> [Vec<f64>; 5] {
    let w = &p.water;
    let (m, nc, a) = (w.n_mo, w.n_core, w.n_act);
    let pairs = Pairs::new(m, nc, a).expect("the pairs");
    let mut out: [Vec<f64>; 5] = Default::default();
    for d in dirs {
        let t = p.along(d);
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

/// One plan at `p` for `part`, Φ's adjoint `adjoint` for the skeleton.
fn run(p: &Point, dirs: &[Vec<f64>; K], part: Part, adjoint: Option<(Vec<f64>, Vec<f64>)>) -> Got {
    let extra = Extra {
        contraction: p.contraction,
        h_mo: p.h_mo.clone(),
        b_mo: p.b_mo.clone(),
        root: p.root.clone(),
        zc: p.multipliers.zc.clone(),
        stacks: stacks(p, dirs),
        adjoint,
        pool: HostPool::new(THREADS).expect("the host pool"),
        part,
    };
    let water = p.water_at(&vec![0.0; p.coordinates()], p.water.c.clone());
    let plan = water::run_on(water, point::BASES, Probe, extra);
    let got = plan.output(Probe).got.lock().expect("unpoisoned").take();
    got.expect("the probe ran")
}

/// `u`ᵀ `matrix` `v` over the `n × n` row-major `matrix`.
fn bilinear(matrix: &[f64], (u, v): (&[f64], &[f64])) -> f64 {
    let n = u.len();
    (0..n)
        .map(|i| u[i] * (0..n).map(|j| matrix[i * n + j] * v[j]).sum::<f64>())
        .sum()
}

/// Check (a) (the module's doc), SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_f_share_is_the_hessians_phi_parts_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for (contraction, tag) in SCHEMES {
        let start = std::time::Instant::now();
        let p = Point::build(contraction);
        let reference = fd::read(TEST, &TAKEN, tag);
        let (at, bars) = at_the_point(p, SHARE);
        let moved = fd::guard_each(TEST, &reference, &at, &bars);
        println!("{contraction:?}: the guard moved {moved:.2e}");
        let dirs = directions(p);
        let rest = run(p, &dirs, Part::Rest, None);
        let apart = run(p, &dirs, Part::Skeleton, rest.adjoint.clone());
        println!(
            "{contraction:?}: the point and the Φ parts, {:.1} s",
            start.elapsed().as_secs_f64()
        );
        let r = rest.rotation.as_ref().expect("the rest ran");
        let mut rows = Vec::new();
        for ((i, j), term) in PAIRS.into_iter().zip(&reference.difference) {
            let (value, bar) = (term[0], term[1]);
            let product = rest.products[0][i * K + j] - rest.products[1][i * K + j];
            let skeleton = bilinear(&rest.skeleton, (&dirs[i], &dirs[j]));
            let alone = bilinear(&apart.skeleton, (&dirs[i], &dirs[j]));
            let (tau, kappa, koo) = (r.tau[i + K * j], r.kappa[i + K * j], r.kappa_oo[i + K * j]);
            let parts = [product, tau, kappa, skeleton];
            println!(
                "{contraction:?} ({i}, {j}): term {value:.10e} ± {bar:.2e}; product {product:.6e}, \
                 τκ {tau:.6e}, κκ {kappa:.6e}, skeleton {skeleton:.6e}; the κ_oo rows' z^c share \
                 {koo:.6e}; the skeleton in its own plan {alone:.6e}"
            );
            rows.push((i, j, value, bar, parts, koo, alone));
        }
        let largest = (rows.iter())
            .flat_map(|(_, _, value, _, parts, _, _)| std::iter::once(*value).chain(*parts))
            .fold(0.0_f64, |l, v| l.max(v.abs()));
        for (i, j, value, bar, parts, koo, alone) in rows {
            let sum: f64 = parts.iter().sum();
            let allowance = 2.0 * bar + RELATIVE * largest;
            let miss = (sum - value).abs();
            println!(
                "{contraction:?} ({i}, {j}): |Φ parts − term| {miss:.3e}, {:.3} of the allowance \
                 {allowance:.3e}; with the κ_oo rows' share {:.3e}",
                miss / allowance,
                (sum + koo - value).abs()
            );
            assert!(
                (parts[3] - alone).abs() <= allowance,
                "{contraction:?} ({i}, {j}): the skeleton beside the Cas {:e} against its own \
                 plan's {alone:e}, past {allowance:e}",
                parts[3]
            );
            assert!(
                miss <= allowance,
                "{contraction:?} ({i}, {j}): the Φ parts {sum:e} against the term {value:e}, past \
                 {allowance:e}"
            );
            assert!(
                (sum + koo - value).abs() > 10.0 * allowance,
                "{contraction:?} ({i}, {j}): the κ_oo rows' z^c share {koo:e} is not seen"
            );
        }
    }
}

/// The generator: each contraction's term along the pairs, its f share's
/// value and bar, and the guard's values.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    fd::write(TEST, &TAKEN, &own_terms(SHARE));
}

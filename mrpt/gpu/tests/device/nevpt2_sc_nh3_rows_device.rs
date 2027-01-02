//! The one-root SC-NEVPT2 Hessian's A′ rows of the carried golden
//! `nh3_cs_sto3g` at the layer (tier 4; `docs/nevpt2_hessian.md`,
//! "The single-state assembly", "The bars"), at its reference point
//! (`common::reference_point`): the one-root DF-CASSCF at the
//! golden's `active` [3, 5], all-electron, converged in the test from the
//! committed start and gauged.
//!
//! The chain refuses the A″ × A″ block: SC's empty perturbers make
//! it a kink at the symmetric geometry, no bilinear form. The A′ rows
//! (coordinates 0–6 of the golden's `coordinates.vectors`) over every
//! column are the whole chain's sum at one root, composed here as
//! `steps/src/steps/nevpt2/hessian/body.rs` composes it:
//!
//! - E_cas's share, E_xy and E_xλ λ^y (`common::point_casscf_hessian`);
//! - the Lagrangian, z^c, (Z, z) and the adjoint (h̄, Λ, X)
//!   (`common::point_lagrangian`);
//! - the skeleton, `adjoint_xy::Tenants::build` at the adjoint with the
//!   host's kinetic, potential, overlap and metric Hessians at its forms;
//! - the Z terms at (Z, z): I^x Z by `sa_terms::Tenants::lxl` over
//!   `ThirdDerivative::with_rotations`, λᵀ T(·, ·, Z) λ by the operator's
//!   action over the CP columns, L_AB by `sa_terms::Tenants::lxy`;
//! - the product, `hessian_product::sc_hessian_product` at z^c along the
//!   seven A′ tangents (A′ keeps Cs, so none breaks the symmetry and no
//!   pair is taken), each paired with all twelve tangents: (i, j) =
//!   ⟨t_j, product(t_i)⟩, the product's symmetry giving the element
//!   ⟨t_i, product(t_j)⟩ the chain writes;
//! - the rotation terms, `hessian::rotation_terms` over the twelve: τκ,
//!   κκ and the κ_oo rows.
//!
//! The Cartesian parts are taken to the coordinates as Q H Qᵀ.
//!
//! E_cas's body, the skeleton's pass and L_AB's explicit pass each lay
//! their tenants from the region's start, and a lease's carves last its
//! whole body, so each is a plan of its own ([`Part`]), as each is a step
//! of its own in the chain; each plan converges the point again from the
//! committed start, in the same gauge, to |g| ~1e-11.
//!
//! - **Check (d)**: the A′ × A′ block against the golden's `sc.hessian`,
//!   every element within its `sc.bar` element, and the block's asymmetry
//!   under the largest of those bars.
//! - **The A′ × A″ block** of the same rows zero at 1e-9 hartree/bohr²
//!   (`docs/nevpt2_hessian.md`, "The bars", the symmetry row).
//!
//! The point is the harness's converged one, no random input; its energy
//! against the golden's within `tolerances.analytic`, each CP column's
//! residual and the Z-vector's under the response tolerance 1e-10, and the
//! gate's six blocks under 1e-8 are its own preconditions, checked first.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use common::nevpt2_reference_point::{self as reference_point, GAUGE, Golden, Physical};
use common::nevpt2_water::{self as water, BATCH, Cas, EriS, Run, Sa, Shared};
use common::point_casscf_hessian::{self, Parts, PointCasscfHessian};
use common::point_lagrangian::PointLagrangian;
use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{DeviceSlice, part, part_mut, split_at_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_core_gpu::testing::{download_at, upload_at};
use fb_integrals::df_eri::ActiveSpaceInto;
use fb_integrals_host::df_metric_hessian::{metric_derivative_into, metric_hessian};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;
use fb_mcscf::adjoint_xy::{self, Skeleton};
use fb_mcscf::derivative::{self, Point};
use fb_mcscf::hessian_response::Columns;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::third_derivative::{self, Rotations, ThirdDerivative};
use fb_mcscf::{exy, hessian_explicit, sa_terms};
use fb_mrpt::nevpt2::hessian::{RotationTerms, rotation_scratch, rotation_terms, rotation_x};
use fb_mrpt::nevpt2::hessian_product::{
    product_len, sc_hessian_product, sc_hessian_product_scratch,
};

use crate::common;
use crate::common::nevpt2_water::Shape as _;

/// The golden.
const CASE: &str = "nh3_cs_sto3g";
/// The host pool's threads.
const THREADS: usize = 8;
/// The A′ coordinates, the golden's first.
const A1: usize = 7;
/// The one root's weight.
const WEIGHTS: [f64; 1] = [1.0];
/// Every CP column's and the Z-vector's unreduced residual.
const RESIDUAL: f64 = 1e-10;
/// The gate's blocks.
const GATE: f64 = 1e-8;
/// The A′ × A″ block, hartree/bohr².
const ZERO: f64 = 1e-9;

/// Which of the three plans a probe is: the one whose tenants sit at the
/// region's start.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    /// E_cas's share.
    Cas,
    /// The Lagrangian and the skeleton at its adjoint.
    Skeleton,
    /// The Lagrangian, the tangents, the product, the rotation terms and
    /// the Z terms, L_AB's explicit pass at the start.
    Rest,
}

/// The bus's extra: the golden, the host terms' pool and the plan's part.
struct Extra {
    golden: Golden,
    pool: HostPool,
    part: Part,
}

/// What a probe saw, its part's: the point's energy, the largest CP
/// column's residual, the Lagrangian's report, the Cartesian parts (`3
/// n_atom × 3 n_atom` at `x 3 n_atom + y`), the product's rows (`A1 × k`
/// at `i k + j`) and the rotation terms (`k × k` column-major).
#[derive(Clone, Default)]
struct Got {
    energy: f64,
    cp_residual: f64,
    /// The Z-vector's residual and the gate's six blocks.
    report: Option<(f64, [f64; 6])>,
    /// E_xy and E_xλ λ^y.
    cas: Option<[Vec<f64>; 2]>,
    skeleton: Vec<f64>,
    /// L_AB, I^x Z against λ^y in both orders, λ^xᵀ T(·, ·, Z) λ^y.
    z: [Vec<f64>; 3],
    product: Vec<f64>,
    rotation: Option<RotationTerms>,
    max_kappa_oo: f64,
}

/// The probe's own tenants of its scratch past the helpers'.
struct Spans {
    skeleton: Option<adjoint_xy::Spans>,
    explicit: Option<hessian_explicit::Spans>,
    walk: Option<derivative::Spans>,
    op: Option<third_derivative::Spans>,
    connection: Option<exy::Spans>,
    terms: Option<sa_terms::Spans>,
    /// The product's and the rotation terms' device scratch.
    work: Option<Span<f64>>,
}

/// The probe's own buffers on gpu0: the metric and M¹, ċ, λ_o and κ_nr
/// along the coordinates, z^c, h̄ and Λ, Z in the operator's layout, the
/// columns and their Y, the active space's four, the product; the host
/// end of every copy and the product's host work.
struct Bufs {
    metric: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    c_dot: DeviceBuf<f64>,
    lambda_q: DeviceBuf<f64>,
    kappa_nr: DeviceBuf<f64>,
    zc: DeviceBuf<f64>,
    h_bar: DeviceBuf<f64>,
    lambda: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    v: DeviceBuf<f64>,
    y: DeviceBuf<f64>,
    active: [DeviceBuf<f64>; 4],
    product: DeviceBuf<f64>,
    host: Option<PinnedBuf<f64>>,
    work: Vec<f64>,
}

struct ProbeOutput {
    cas: Option<PointCasscfHessian>,
    sa: Sa,
    physical: Option<Physical>,
    lagrangian: Option<PointLagrangian>,
    spans: Spans,
    bufs: Bufs,
    got: Got,
}

#[derive(Clone, Copy)]
struct Probe;

fn download(
    held: &mut Held<'_>,
    from: &impl DeviceSlice<f64>,
    len: usize,
    end: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<f64>> {
    let e = end.take().expect("the host end is home");
    let (got, e) = download_at(held.gpu(0).stream(), from, (0, len), e)?;
    *end = Some(e);
    Ok(got)
}

fn upload(
    held: &mut Held<'_>,
    from: &[f64],
    to: &mut DeviceBuf<f64>,
    end: &mut Option<PinnedBuf<f64>>,
) -> Status {
    let e = end.take().expect("the host end is home");
    *end = Some(upload_at(held.gpu(0).stream(), from, to, 0, e)?);
    Ok(())
}

/// `from`'s blocks of `per` combined along each of `rows`.
fn combine(rows: &[Vec<f64>], from: &[f64], per: usize) -> Vec<f64> {
    let mut out = vec![0.0; rows.len() * per];
    for (j, row) in rows.iter().enumerate() {
        for (x, weight) in row.iter().enumerate() {
            for (o, v) in out[j * per..(j + 1) * per].iter_mut().zip(&from[x * per..]) {
                *o += weight * v;
            }
        }
    }
    out
}

fn dot(u: &[f64], v: &[f64]) -> f64 {
    u.iter().zip(v).map(|(a, b)| a * b).sum()
}

impl Step<Run<ProbeOutput, Extra>> for Probe {
    const NAME: &'static str = "probe";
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
            point_casscf_hessian::least(s),
            Cas::demands(s),
            adjoint_xy::least(&s.dims, &s.aux, w.n_mo, gpus.max(1)),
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
        reason = "one layout: the part's tenants precede the buffers sized by them"
    )]
    fn mem_budget(s: &Shared<Extra>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let w = &s.water;
        let f = s.functional();
        let (m, nc, a, q) = (w.n_mo, w.n_core, w.n_act, s.dims.n_aux);
        let (dim, count) = (s.dim(), s.count());
        let n_atom = w.molecule.natoms() as usize;
        let (x, k) = (3 * n_atom, s.extra.golden.coordinates.len());
        let orbitals = (m, nc, a);
        let which = s.extra.part;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The part's tenants at the region's start, laid first.
        let (mut cas, mut skeleton, mut explicit) = (None, None, None);
        match which {
            Part::Cas => {
                cas = Some(PointCasscfHessian::new(
                    s,
                    budget,
                    (&mut device, &mut pinned),
                )?);
            }
            Part::Skeleton => {
                let spans = adjoint_xy::Spans::new(&s.dims, n_atom, m, 1);
                let _: Span<u8> = device.span(spans.gpu0().0);
                let _: Span<u8> = pinned.span(spans.gpu0().1);
                skeleton = Some(spans);
            }
            Part::Rest => {
                let spans =
                    hessian_explicit::Spans::new(&s.dims, n_atom, orbitals, 1).with_rotation();
                let _: Span<u8> = device.span(spans.gpu0().0);
                let _: Span<u8> = pinned.span(spans.gpu0().1);
                explicit = Some(spans);
            }
        }
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &WEIGHTS)?
            .started_at(w.c.clone())
            .gauged(GAUGE);
        let physical = (which != Part::Skeleton)
            .then(|| Physical::new(s, budget, (&mut device, &mut pinned)))
            .transpose()?;
        let lagrangian = (which != Part::Cas)
            .then(|| PointLagrangian::new(s, budget, (&mut device, &mut pinned)))
            .transpose()?;
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let walk = derivative::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            &sizing,
            orbitals,
            (1, 1),
        )
        .with_rotation((&mut device, &mut pinned));
        let op = third_derivative::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            (&s.alpha, &s.beta),
            orbitals,
            1,
        )?;
        let connection = exy::Spans::new((&mut device, &mut pinned), &s.dims, n_atom, orbitals, 1)
            .with_rotation(&mut device);
        let terms = sa_terms::Spans::with_rotations(
            (&mut device, &mut pinned),
            &s.dims,
            orbitals,
            (dim, &WEIGHTS),
            (1, 1),
            Rotations::Unequal,
        )?
        .with_lxy((&mut device, &mut pinned), n_atom);
        let product = sc_hessian_product_scratch(&f, &sizing, A1, BATCH)?;
        let rotation = rotation_scratch(&f, k);
        let work = device.span(product.0.max(k * m * m + rotation.0));
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        common::lock_eri_and_every_gpu(budget);
        let (m2, qm2, size) = (m * m, q * m * m, count + dim);
        let len = product_len(&f, dim);
        let host = [
            product.1,
            rotation.1,
            A1 * len,
            qm2,
            3 * q * q,
            k * count,
            k * dim,
            x * size,
        ]
        .into_iter()
        .fold(0, usize::max);
        let dev = |len: usize| budget.device(0, len.max(1));
        Ok(ProbeOutput {
            cas,
            sa,
            physical,
            lagrangian,
            spans: Spans {
                skeleton,
                explicit,
                walk: Some(walk),
                op: Some(op),
                connection: Some(connection),
                terms: Some(terms),
                work: Some(work),
            },
            bufs: Bufs {
                metric: dev(q * q),
                m1: dev(3 * q * q),
                c_dot: dev(k * dim),
                lambda_q: dev(k * count),
                kappa_nr: dev(k * m2),
                zc: dev(m2),
                h_bar: dev(m2),
                lambda: dev(qm2),
                z: dev(size),
                v: dev(x * size),
                y: dev(x * size),
                active: [a * a, a.pow(4), m2 * a * a, m2 * a * a].map(dev),
                product: dev(A1 * len),
                host: Some(budget.pinned(0, host)),
                work: vec![0.0; product.2],
            },
            got: Got::default(),
        })
    }

    #[expect(clippy::too_many_lines, reason = "the chain at one root, in order")]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Extra>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let w = &s.water;
        let f = s.functional();
        let (n, m, nc, a, q) = (s.dims.n_ao, w.n_mo, w.n_core, w.n_act, s.dims.n_aux);
        let (dim, count) = (s.dim(), s.count());
        let n_atom = w.molecule.natoms() as usize;
        let x = 3 * n_atom;
        let (m2, qm2, size) = (m * m, q * m * m, count + dim);
        let rows = &s.extra.golden.coordinates;
        let k = rows.len();
        let pool = &s.extra.pool;
        let ProbeOutput {
            cas,
            sa,
            physical,
            lagrangian,
            spans,
            bufs,
            got,
        } = out;
        let which = s.extra.part;
        let (s_x, h_x) = reference_point::one_electron(s);
        let mut m1 = vec![0.0; 3 * q * q];
        metric_derivative_into(&s.aux, &mut m1);
        let charges = point_charges(&w.molecule);
        let mut work = lease.device(0, spans.work.take().expect("laid out once"));
        sa.run(s, manager, held, lease, |held, mut p| {
            got.energy = p.energies[0];
            if which == Part::Cas {
                let physical = physical.as_mut().expect("the part's");
                let inputs = physical.run(s, manager, held, lease, &mut p)?;
                got.cp_residual = max_abs(&inputs.residuals);
                let cas = cas.as_mut().expect("the part's");
                let Parts { exy, cp } = cas.run(s, manager, held, lease, &p, &inputs, pool)?;
                got.cas = Some([exy, cp]);
                return Ok(());
            }
            let lagrangian = lagrangian.as_mut().expect("the part's");
            let mult = lagrangian.run(s, manager, held, lease, &mut p)?;
            upload(held, &s.metric, &mut bufs.metric, &mut bufs.host)?;
            upload(held, &m1, &mut bufs.m1, &mut bufs.host)?;
            let fit = (part(&bufs.metric, 0, q * q), part(&bufs.m1, 0, 3 * q * q));
            if which == Part::Skeleton {
                // The skeleton at the adjoint.
                let (mut phi, mut density, mut weight, mut w_pq) = (
                    vec![0.0; x * x],
                    vec![0.0; n * n],
                    vec![0.0; n * n],
                    vec![0.0; q * q],
                );
                {
                    let mut tenants = spans.skeleton.take().expect("laid out once").carve(lease);
                    tenants.build(
                        manager,
                        (&s.dims, (&s.basis, &s.aux)),
                        held,
                        p.c,
                        p.h_ao,
                        fit,
                        (&s_x, &h_x),
                        &mult.adjoint(),
                        Skeleton {
                            phi: &mut phi,
                            density: &mut density,
                            weight: &mut weight,
                            w: &mut w_pq,
                        },
                    )?;
                }
                let host_terms = pool.install(|| {
                    [
                        kinetic_hessian(&s.basis, &density),
                        potential_en_hessian(&s.basis, &charges, &density),
                        overlap_hessian(&s.basis, &weight),
                        metric_hessian(&s.aux, &w_pq),
                    ]
                });
                let skeleton: Vec<f64> = (0..x * x)
                    .map(|at| phi[at] + host_terms.iter().map(|t| t[at]).sum::<f64>())
                    .collect();
                got.skeleton = skeleton;
                got.report = Some((mult.report.residual, mult.report.asymmetry));
                return Ok(());
            }
            let physical = physical.as_mut().expect("the part's");
            let inputs = physical.run(s, manager, held, lease, &mut p)?;
            got.cp_residual = max_abs(&inputs.residuals);
            let mut tangents = lease.device(0, physical.scratch());
            // The tangents along the golden's coordinates, κ_nr from λ_o.
            let tangent = physical.along(s, held, &p, &inputs, rows, &mut tangents)?;
            upload(held, &tangent.c_dot, &mut bufs.c_dot, &mut bufs.host)?;
            let lambda_q = combine(rows, &inputs.z_o, count);
            upload(held, &lambda_q, &mut bufs.lambda_q, &mut bufs.host)?;
            let pairs = Pairs::new(m, nc, a)?;
            for i in 0..k {
                pairs.unpack(
                    held.gpu(0),
                    &part(&bufs.lambda_q, i * count, count),
                    &mut part_mut(&mut bufs.kappa_nr, i * m2, m2),
                )?;
            }

            // The product at z^c along the A′ tangents, each paired with
            // every tangent on the host.
            upload(held, &mult.zc, &mut bufs.zc, &mut bufs.host)?;
            let len = product_len(&f, dim);
            let none = part(&bufs.zc, 0, 0);
            let _ = sc_hessian_product(
                held.gpu(0),
                &f,
                (p.h_mo, p.b_mo),
                (&mut *p.spare, p.sets),
                part(&p.roots, 0, dim),
                part(&bufs.zc, 0, m2),
                BATCH,
                (
                    part(&physical.h_dot, 0, A1 * m2),
                    part(&physical.b_dot, 0, A1 * qm2),
                    part(&bufs.c_dot, 0, A1 * dim),
                ),
                (none, none, none),
                (&mut part_mut(&mut bufs.product, 0, A1 * len), false),
                (&mut bufs.host, &mut bufs.work),
                &mut work,
            )?;
            let bar = download(held, &bufs.product, A1 * len, &mut bufs.host)?;
            let (h_bar_dot, rest) = bar.split_at(A1 * m2);
            let (lambda_dot, y_dot) = rest.split_at(A1 * qm2);
            let mut product = vec![0.0; A1 * k];
            for i in 0..A1 {
                for j in 0..k {
                    product[i * k + j] =
                        dot(&tangent.h_dot[j * m2..][..m2], &h_bar_dot[i * m2..][..m2])
                            + dot(
                                &tangent.b_dot[j * qm2..][..qm2],
                                &lambda_dot[i * qm2..][..qm2],
                            )
                            + dot(&tangent.c_dot[j * dim..][..dim], &y_dot[i * dim..][..dim]);
                }
            }

            // The rotation terms over every coordinate.
            upload(held, &mult.h_bar, &mut bufs.h_bar, &mut bufs.host)?;
            upload(held, &mult.lambda, &mut bufs.lambda, &mut bufs.host)?;
            let at = (part(&bufs.h_bar, 0, m2), part(&bufs.lambda, 0, qm2));
            let (mut x_t, mut rest) = split_at_mut(&mut work, k * m2);
            let tangents = (
                part(&physical.h_dot, 0, k * m2),
                part(&physical.b_dot, 0, k * qm2),
            );
            rotation_x(
                held.gpu(0),
                &f,
                at.0,
                at.1,
                tangents.0,
                tangents.1,
                &mut x_t,
            )?;
            let rotation = rotation_terms(
                held.gpu(0),
                &f,
                (p.h_mo, p.b_mo),
                at,
                (
                    part(&x_t, 0, k * m2),
                    part(&physical.kappa, 0, k * m2),
                    part(&bufs.kappa_nr, 0, k * m2),
                ),
                &mut bufs.host,
                &mut rest,
            )?;

            // The Z terms at (Z, z).
            let z: Vec<f64> = mult.z_o.iter().chain(&mult.z_c).copied().collect();
            upload(held, &z, &mut bufs.z, &mut bufs.host)?;
            let mut walk = spans.walk.take().expect("laid out once").carve(lease);
            let mut op_tenants = spans.op.take().expect("laid out once").carve(lease);
            let mut op = ThirdDerivative::with_rotations(
                manager,
                (&s.dims, &s.basis),
                held,
                (p.c, p.h_ao),
                p.sets,
                (part(&p.roots, 0, dim), &WEIGHTS),
                part(&bufs.z, 0, size),
                &mut op_tenants,
                Rotations::Unequal,
            )?;
            let mut terms = spans.terms.take().expect("laid out once").carve(lease);
            let mut lxl = vec![0.0; x * size];
            terms.lxl(
                manager,
                (&s.dims, (&s.basis, &s.aux)),
                held,
                (&mut walk, &mut op),
                (&s_x, &h_x),
                fit.1,
                p.c,
                None,
                &mut lxl,
            )?;
            let columns = Columns::new((&inputs.z_o, &inputs.z_c, &[]), (count, dim), x);
            let mut packed = vec![0.0; x * size];
            for i in 0..x {
                columns.pack(i, &mut packed[i * size..(i + 1) * size]);
            }
            upload(held, &packed, &mut bufs.v, &mut bufs.host)?;
            op.apply(
                held,
                x,
                &part(&bufs.v, 0, x * size),
                &mut part_mut(&mut bufs.y, 0, x * size),
            )?;
            let y = download(held, &bufs.y, x * size, &mut bufs.host)?;
            let (mut z_lx, mut z_third) = (vec![0.0; x * x], vec![0.0; x * x]);
            for i in 0..x {
                for j in 0..x {
                    let (lxl_i, lxl_j) = (&lxl[i * size..][..size], &lxl[j * size..][..size]);
                    z_lx[i * x + j] = columns.dot(j, lxl_i) + columns.dot(i, lxl_j);
                    z_third[i * x + j] = columns.dot(i, &y[j * size..][..size]);
                }
            }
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
            let point = Point {
                c: p.c,
                h: p.h_ao,
                fock: p.fock,
                integrals: p.ppaa_papa,
                rdms: p.rdms,
                roots: part(&p.roots, 0, dim),
                weights: &WEIGHTS,
            };
            let mut connection = spans.connection.take().expect("laid out once").carve(lease);
            let mut explicit = spans.explicit.take().expect("laid out once").carve(lease);
            let mut l_ab = vec![0.0; x * x];
            terms.lxy(
                manager,
                (&s.dims, (&s.basis, &s.aux)),
                held,
                (&mut walk, &mut *p.spare, p.sets),
                (&mut connection, &mut explicit),
                (&s_x, &h_x, &charges),
                fit,
                &point,
                (e_core, &into),
                &z,
                &mut l_ab,
            )?;
            got.z = [l_ab, z_lx, z_third];
            got.product = product;
            got.rotation = Some(rotation);
            got.max_kappa_oo = tangent.max_kappa_oo;
            got.report = Some((mult.report.residual, mult.report.asymmetry));
            Ok(())
        })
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

/// One plan at `part`: the golden and what its probe saw.
fn run(part: Part) -> (Golden, Got) {
    let (golden, point) = Golden::load(CASE);
    let basis = golden.basis.clone();
    let pool = HostPool::new(THREADS).expect("the host pool");
    let plan = water::run_on(
        point,
        (&basis, "cc-pvdz-jkfit"),
        Probe,
        Extra { golden, pool, part },
    );
    let got = plan.output(Probe).got.clone();
    let (golden, _) = Golden::load(CASE);
    (golden, got)
}

/// Every check, over one run of the three plans (the module's doc).
///
/// Slow: `fb-steps`' `the_sc_hessian_of_skew_formaldehyde_in_turned_coordinates_matches_the_reference` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "every check over the one run of three plans, which is the case's whole cost"
)]
fn nh3_sc_hessians_a1_rows_match_the_golden_and_its_a1_a2_block_is_zero() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = std::time::Instant::now();
    let (golden, cas) = run(Part::Cas);
    let (_, skeleton) = run(Part::Skeleton);
    let (_, rest) = run(Part::Rest);
    println!(
        "one evaluation, three plans: {:.1} s",
        start.elapsed().as_secs_f64()
    );
    let x = 3 * golden.doc["atoms"].as_array().expect("atoms").len();
    let q = &golden.coordinates;
    let k = q.len();
    assert_eq!(k, x, "twelve coordinates");
    assert!(
        golden.irreps[..A1].iter().all(|i| i == "A'")
            && golden.irreps[A1..].iter().all(|i| i == "A''"),
        "the A′ coordinates come first"
    );

    // Each plan's point and its preconditions.
    for (name, got) in [("E_cas", &cas), ("skeleton", &skeleton), ("rest", &rest)] {
        let off = (got.energy - golden.energy).abs();
        println!(
            "{name}: E {:.12} against the golden's {:.12}, off {off:.1e} (bar {:e}); CP residuals \
             at most {:.1e}; the Z-vector and the gate's blocks {:?}",
            got.energy, golden.energy, golden.bar, got.cp_residual, got.report
        );
        assert!(
            off <= golden.bar,
            "{name}: the CASSCF energy is {off:e} off the golden's"
        );
        assert!(
            got.cp_residual <= RESIDUAL,
            "{name}: a CP column's residual is {:e}",
            got.cp_residual
        );
        if let Some((residual, gate)) = got.report {
            assert!(
                residual <= RESIDUAL,
                "{name}: the Z-vector's residual is {residual:e}"
            );
            for (block, value) in gate.iter().enumerate() {
                assert!(
                    *value < GATE,
                    "{name}: the gate's block {block} is {value:e}"
                );
            }
        }
    }
    let [exy, cp] = cas.cas.as_ref().expect("E_cas's plan ran");

    // The Cartesian parts, in the coordinates.
    let [l_ab, z_lx, z_third] = &rest.z;
    let cartesian: Vec<f64> = (0..x * x)
        .map(|at| exy[at] + cp[at] + skeleton.skeleton[at] + l_ab[at] + z_lx[at] + z_third[at])
        .collect();
    let in_q = |i: usize, j: usize| -> f64 {
        let mut v = 0.0;
        for a in 0..x {
            for b in 0..x {
                v += q[i][a] * cartesian[a * x + b] * q[j][b];
            }
        }
        v
    };
    let r = rest.rotation.as_ref().expect("the rest's plan ran");
    let h: Vec<f64> = (0..A1 * k)
        .map(|at| {
            let (i, j) = (at / k, at % k);
            in_q(i, j)
                + rest.product[at]
                + r.tau[i + k * j]
                + r.kappa[i + k * j]
                + r.kappa_oo[i + k * j]
        })
        .collect();
    println!(
        "max |part|: E_xy {:.3e}, E_xλ λ^y {:.3e}, skeleton {:.3e}, L_AB {:.3e}, I^x Z λ {:.3e}, \
         λ T λ {:.3e}, product {:.3e}, τκ {:.3e}, κκ {:.3e}, κ_oo {:.3e}; max |κ_oo| {:.1e}",
        max_abs(exy),
        max_abs(cp),
        max_abs(&skeleton.skeleton),
        max_abs(l_ab),
        max_abs(z_lx),
        max_abs(z_third),
        max_abs(&rest.product),
        max_abs(&r.tau),
        max_abs(&r.kappa),
        max_abs(&r.kappa_oo),
        rest.max_kappa_oo,
    );

    let rows = |key: &str| -> Vec<Vec<f64>> {
        (golden.doc["sc"][key].as_array().expect("the rows").iter())
            .map(|row| {
                (row.as_array().expect("a row").iter())
                    .map(|v| v.as_f64().expect("a number"))
                    .collect()
            })
            .collect()
    };
    let (want, bar) = (rows("hessian"), rows("bar"));

    // Check (d): the A′ × A′ block within sc.bar, its asymmetry under the
    // largest bar.
    let mut worst = (0.0_f64, 0, 0, 0.0);
    let (mut asymmetry, mut largest_bar) = (0.0_f64, 0.0_f64);
    for i in 0..A1 {
        for j in 0..A1 {
            let miss = (h[i * k + j] - want[i][j]).abs();
            let ratio = miss / bar[i][j];
            if ratio > worst.0 {
                worst = (ratio, i, j, miss);
            }
            asymmetry = asymmetry.max((h[i * k + j] - h[j * k + i]).abs());
            largest_bar = largest_bar.max(bar[i][j]);
        }
    }
    let (ratio, i, j, miss) = worst;
    println!(
        "A′ × A′ against sc.hessian: worst ({}, {}) off {miss:.2e}, {ratio:.3} of its bar {:.2e}; \
         asymmetry {asymmetry:.1e} (bar {largest_bar:.2e})",
        golden.labels[i], golden.labels[j], bar[i][j]
    );
    assert!(
        ratio <= 1.0,
        "({}, {}) is {miss:e} off sc.hessian, past its bar {:e}",
        golden.labels[i],
        golden.labels[j],
        bar[i][j]
    );
    assert!(
        asymmetry <= largest_bar,
        "the A′ × A′ block's asymmetry is {asymmetry:e}, past {largest_bar:e}"
    );

    // The A′ × A″ block zero.
    let mut zero = (0.0_f64, 0, 0);
    for i in 0..A1 {
        for j in A1..k {
            let v = h[i * k + j].abs();
            if v > zero.0 {
                zero = (v, i, j);
            }
        }
    }
    let (v, i, j) = zero;
    println!(
        "A′ × A″: largest |H| {v:.1e} at ({}, {}) (bar {ZERO:e})",
        golden.labels[i], golden.labels[j]
    );
    assert!(
        v <= ZERO,
        "({}, {}) of the A′ × A″ block is {v:e}, past {ZERO:e}",
        golden.labels[i],
        golden.labels[j]
    );
}

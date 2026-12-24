//! The NEVPT2 cubic harness's E_ρ share at the equal-weight QD point
//! moved along a parameter direction (`docs/nevpt2_hessian.md`, "The QD
//! Hessian"; `fb_mcscf::nevpt2::hessian_share`): S(t) = E_ρ^xy +
//! G_ρ^x · x^y + G_ρ^y · x^x + x^x · H̃_ρ x^y at the point moved by t v,
//! the CP columns x held, `3 n_atom × 3 n_atom` at `x 3 n_atom + y`.
//!
//! - **The move** ([`Evaluation`]): at R₀, the orbitals C₀ e^{tκ} and the
//!   roots turned by the root set's exponential ([`super::point::turned`],
//!   `Point::inputs_at`'s), v = (κ, ċ) scaled by t by the caller. Each
//!   root's energy there is H₀'s, E_r = ⟨c′_r|H|c′_r⟩
//!   (`water::QdMoved`'s E_cas at W = e_r e_rᵀ, no multipliers).
//! - **The share** ([`share_at`]): an evaluation a plan at R₀, since a
//!   lease carves each byte once; `df_hessian::body` over the three roots
//!   at the point's weights, its root's places at ρ (no z), E_ρ^xy the
//!   explicit pass and the
//!   connection with the host terms (`df_hessian::total`'s `exy`); then
//!   `cp_response_with` at ρ, whose hook hands `hessian_share::share` the
//!   operator at ρ's RDMs and Fock, with the right-hand side at ρ, onto
//!   E_ρ^xy.
//! - **x** ([`columns`]): the point's CP columns in `share`'s layout at
//!   `Rotations::Every`, held at t = 0's values (never re-solved): the
//!   packed pairs, every root's CI rows, then Θ_sr at every pair r < s in
//!   row order, the coefficient of c_s in ċ_r (c_r gains Θ_sr c_s, c_s
//!   loses Θ_sr c_r). At a pair the weights rotate Θ is the CP solve's;
//!   at an equal pair it is `QdResponse::theta`'s θ_sr = 𝓗_sr / (E_r −
//!   E_s), the same slot and sign, read off the column's ċ as θ_sr = ½
//!   (c_s · ċ_r − c_r · ċ_s), `turned`'s, never `every_pair`'s 0. A unit
//!   θ direction on the pair (r, s) is ċ_r = c_s, ċ_s = −c_r, κ = 0, so θ_sr
//!   = 1 ([`theta_direction`]). Or x is the plan's own CP solve's Λ, its
//!   equal pairs' Θ `every_pair`'s 0 (`Evaluation::columns` none), where
//!   at ρ = e_I the share is root I's response places at z = 0
//!   (`hessian_share`'s doc): the step path's identity.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::Mutex;

use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::ActiveSpaceInto;
use fb_integrals_host::df_hessian::whole_terms;
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative::Point as DerivativePoint;
use fb_mcscf::df_cubic::{K2Inputs, ResponseSpans, mixture, response_least};
use fb_mcscf::df_hessian::{
    BodyInputs, BodyOut, BodySpans, CpInputs, CpOutput, CpStacks, CpZ, FIELD_TERMS, HessianStacks,
    ResponseZ, body, cp_layout, cp_response_with, stack_columns, total,
};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian_response::RESPONSE_TERMS;
use fb_mcscf::nevpt2::hessian_share::{every_pair, share};
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::rotating_pairs;
use fb_mcscf::{exy, hessian_explicit, sa_terms};

use super::super::super::pass::{download, upload};
use super::super::super::point_casscf_hessian::{self, Built};
use super::super::super::rotated;
use super::super::super::water::{
    self, Cas, Contraction, EriS, QdMoved, QdMultipliers, Run, SA_POINT_TOL_GRAD, Sa, Shared,
};
use super::super::point::PC_FLOOR;
use super::point::{Point, turned};

/// The CP solve's tolerance, `[casscf] response_tolerance`'s default.
const RESPONSE_TOLERANCE: f64 = 1e-10;
/// The field's origin, which nothing read here depends on.
const ORIGIN: [f64; 3] = [0.0; 3];
/// The parts read off `total`'s table: E_ρ^xy, and at ρ = e_I the root's
/// response places.
const PARTS: [&str; 3] = ["exy", "lxlambda_lambda", "root_hessian"];

/// x in `share`'s layout (the module's "x"), a coordinate a column.
#[derive(Clone)]
pub struct Columns {
    /// The packed pairs.
    pub orbital: Vec<f64>,
    /// Every root's CI rows.
    pub ci: Vec<f64>,
    /// Θ_sr at every pair r < s.
    pub theta: Vec<f64>,
}

/// One evaluation (the module's "The move"): ρ, the move t v as κ (`n_mo²`
/// column-major) and ċ (every root's), and x, none for the plan's own Λ.
#[derive(Clone)]
pub struct Evaluation {
    pub rho: Vec<f64>,
    pub kappa: Vec<f64>,
    pub c_dot: Vec<f64>,
    pub columns: Option<Columns>,
}

/// What an evaluation gives, each `n3²` at `x n3 + y`: S(t), E_ρ^xy, and
/// the root's `lxlambda_lambda` and `root_hessian` (`total`'s table) at
/// its Λ; and the roots' energies there.
pub struct Got {
    pub share: Vec<f64>,
    pub exy: Vec<f64>,
    pub lxl: Vec<f64>,
    pub root_hessian: Vec<f64>,
    pub energies: Vec<f64>,
}

/// The point's CP columns (the module's "x"): λ_o, λ_c, and Θ at every
/// pair, an equal pair's from its tangent's ċ.
pub fn columns(p: &Point) -> Columns {
    let (n3, r) = (p.coordinates(), p.weights.len());
    let dim = p.roots.len() / r;
    let c_dot = &p.tangents.c_dot;
    let solved = every_pair(&p.weights, &p.responses.theta, n3);
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let pairs = r * (r - 1) / 2;
    let mut theta = vec![0.0; n3 * pairs];
    for x in 0..n3 {
        let ċ = &c_dot[x * r * dim..(x + 1) * r * dim];
        let root = |v: &[f64], k: usize| v[k * dim..(k + 1) * dim].to_vec();
        let every = (0..r).flat_map(|low| (low + 1..r).map(move |high| (low, high)));
        for (at, ((low, high), rotates)) in every.zip(rotating_pairs(&p.weights)).enumerate() {
            theta[x * pairs + at] = if rotates {
                solved[x * pairs + at]
            } else {
                0.5 * (dot(&root(&p.roots, high), &root(ċ, low))
                    - dot(&root(&p.roots, low), &root(ċ, high)))
            };
        }
    }
    Columns {
        orbital: p.responses.z_o.clone(),
        ci: p.responses.z_c.clone(),
        theta,
    }
}

/// The unit θ direction on the pair `(r, s)`, r < s, as ċ: ċ_r = c_s,
/// ċ_s = −c_r (the module's "x").
pub fn theta_direction(p: &Point, (r, s): (usize, usize)) -> Vec<f64> {
    let dim = p.roots.len() / p.weights.len();
    let mut c_dot = vec![0.0; p.roots.len()];
    for i in 0..dim {
        c_dot[r * dim + i] = p.roots[s * dim + i];
        c_dot[s * dim + i] = -p.roots[r * dim + i];
    }
    c_dot
}

/// S(t) at each of `evaluations` (the module's doc), a plan each.
///
/// # Panics
/// If the plan fails, the body, the CP solve or the share among it.
pub fn share_at(p: &Point, evaluations: &[Evaluation]) -> Vec<Got> {
    let zeros = vec![0.0; p.coordinates()];
    let (n, m) = (p.water.c.len() / p.water.n_mo, p.water.n_mo);
    let qd = &p.qd[0];
    let multipliers = [&qd.z_o, &qd.z_c, &qd.zc, &qd.theta, &qd.zeta].map(|v| vec![0.0; v.len()]);
    (evaluations.iter())
        .map(|e| {
            let job = Job {
                weights: p.weights.clone(),
                evaluation: e.clone(),
                moved: (
                    rotated(&p.water.c, n, m, &e.kappa, 1.0),
                    turned(&p.roots, p.weights.len(), &e.c_dot),
                ),
                multipliers: multipliers.clone(),
                pool: HostPool::new(2).expect("the host pool"),
            };
            let water = p.water_at(&zeros, p.water.c.clone());
            let plan = water::run_on(water, p.case.bases, Probe, job);
            let got = plan.output(Probe).got.lock().expect("unpoisoned").take();
            got.expect("the probe ran")
        })
        .collect()
}

/// [`share_at`]'s plan's extra: the weights, the evaluation and its moved
/// `(C′, roots)`, zero multipliers in `QdMoved`'s shapes, the pool.
struct Job {
    weights: Vec<f64>,
    evaluation: Evaluation,
    moved: (Vec<f64>, Vec<f64>),
    multipliers: [Vec<f64>; 5],
    pool: HostPool,
}

/// The body's host ends: F^\[x\], the average's orbital, CI and Θ
/// right-hand sides, the root's own three; H̃^x, the field's connection,
/// the seven pieces, W_PQ, D and W.
struct BodyHost {
    stacks: [Vec<f64>; 7],
    hamiltonian: Vec<f64>,
    field_connection: Vec<f64>,
    pieces: Vec<f64>,
    w_pq: Vec<f64>,
    densities: Vec<f64>,
}

/// The CP solve's host ends, `CpOutput`'s.
struct CpHost {
    lambda: [Vec<f64>; 3],
    response: Vec<f64>,
    field: Vec<f64>,
    field_terms: Vec<f64>,
    terms: Vec<f64>,
    products: Vec<usize>,
    residuals: Vec<f64>,
}

/// gpu0's buffers: C′, the roots, the metric, z's zero parts, the share's
/// v and y, and the host ends.
struct Bufs {
    c: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    metric: DeviceBuf<f64>,
    z: [DeviceBuf<f64>; 2],
    v: DeviceBuf<f64>,
    y: DeviceBuf<f64>,
    io: Option<PinnedBuf<f64>>,
    staging: Option<PinnedBuf<f64>>,
}

struct ProbeOutput {
    sa: Sa,
    moved: QdMoved,
    /// Where the CP solve's tenants start, past the body's and the
    /// point's: device, pinned.
    cp_at: (usize, usize),
    bufs: Bufs,
    body: BodyHost,
    cp: CpHost,
    got: Mutex<Option<Got>>,
}

#[derive(Clone, Copy)]
struct Probe;

/// The body's spans at the layouts' head.
fn body_spans(s: &Shared<Job>) -> Result<BodySpans> {
    let w = &s.water;
    let n_atom = w.molecule.natoms() as usize;
    BodySpans::new(
        (&mut Layout::new(), &mut Layout::new()),
        (&s.dims, n_atom),
        (w.n_core, w.n_act),
        &(s.alpha.clone(), s.beta.clone()),
        n_atom,
        (&s.extra.weights, false),
    )
}

/// The CP solve's tenants from `at`.
fn cp_spans(s: &Shared<Job>, at: (usize, usize)) -> Result<fb_mcscf::df_hessian::CpTenants> {
    let w = &s.water;
    let n_atom = w.molecule.natoms() as usize;
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _: Span<u8> = device.span(at.0);
    let _: Span<u8> = pinned.span(at.1);
    cp_layout(
        (&mut device, &mut pinned),
        &s.dims,
        (s.dims.n_ao, w.n_core, w.n_act),
        &(s.alpha.clone(), s.beta.clone()),
        (&s.extra.weights, false),
        (stack_columns(n_atom), (n_atom, n_atom), n_atom),
    )
}

impl Step<Run<ProbeOutput, Job>> for Probe {
    const NAME: &'static str = "qd_equal_share";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Job>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Job>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Job>, gpus: usize, on: &mut Demands<'_, Run<ProbeOutput, Job>, Self>) {
        let (w, d) = (&s.water, &s.dims);
        let nx = stack_columns(w.molecule.natoms() as usize);
        let calls = [
            Cas::demands(s),
            point_casscf_hessian::least(s),
            hessian_explicit::least(d, &s.aux, (w.n_core, w.n_act), gpus.max(1)),
            hessian_explicit::rotated_least(d, &s.aux, (w.n_mo, w.n_core, w.n_act), gpus.max(1)),
            exy::least(d, w.n_mo),
            fb_integrals::df_eri::EriManager::jk_least(
                d,
                (Some(w.n_core + w.n_act), 1),
                (2 * nx, 2),
            ),
            sa_terms::least(d, &s.aux, w.n_mo),
        ];
        let (device, pinned) =
            (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Job>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let w = &s.water;
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (dim, count, r) = (s.dim(), s.count(), s.extra.weights.len());
        let n_atom = w.molecule.natoms() as usize;
        let (nx, n3, pairs) = (stack_columns(n_atom), 3 * n_atom, r * (r - 1) / 2);
        // The body's tenants at the region's head, then the point's, then
        // the CP solve's: a lease carves each byte once.
        let (bd, bp) = body_spans(s)?.bytes();
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(bd);
        let _: Span<u8> = pinned.span(bp);
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &s.extra.weights)?
            .started_at(w.c.clone())
            .converged_to(SA_POINT_TOL_GRAD);
        let cp_at = (device.bytes(), pinned.bytes());
        let cp = cp_spans(s, cp_at)?;
        budget.scratch(0, Kind::Device, cp.device.bytes());
        budget.scratch(0, Kind::Pinned, cp.pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let theta = rotating_pairs(&s.extra.weights).filter(|&p| p).count();
        let share_len = n3 * (count + dim * r);
        let staging = [n * n, dim * r, q * q, count]
            .into_iter()
            .max()
            .unwrap_or(1);
        Ok(ProbeOutput {
            sa,
            moved: QdMoved::new(s, budget, r, PC_FLOOR)?,
            cp_at,
            bufs: Bufs {
                c: budget.device(0, n * n),
                roots: budget.device(0, dim * r),
                metric: budget.device(0, q * q),
                z: [budget.device(0, count), budget.device(0, dim * r)],
                v: budget.device(0, share_len),
                y: budget.device(0, share_len),
                io: Some(budget.pinned(0, share_len)),
                staging: Some(budget.pinned(0, staging)),
            },
            body: BodyHost {
                stacks: [
                    nx * n * n,
                    nx * count,
                    nx * dim * r,
                    nx * theta,
                    nx * count,
                    nx * dim * r,
                    nx * pairs,
                ]
                .map(|len| vec![0.0; len]),
                hamiltonian: vec![0.0; nx * r * r],
                field_connection: vec![0.0; 3 * n3],
                pieces: vec![0.0; 7 * n3 * n3],
                w_pq: vec![0.0; q * q],
                densities: vec![0.0; 2 * n * n],
            },
            cp: CpHost {
                lambda: [nx * count, nx * dim * r, nx * theta].map(|len| vec![0.0; len]),
                response: vec![0.0; n3 * n3],
                field: vec![0.0; 3 * n3],
                field_terms: vec![0.0; FIELD_TERMS.len() * 3 * n3],
                terms: vec![0.0; RESPONSE_TERMS.len() * n3 * n3],
                products: vec![0; nx],
                residuals: vec![0.0; nx],
            },
            got: Mutex::new(None),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Job>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let job = &s.extra;
        let [z_o, z_c, zc, theta, zeta] = &job.multipliers;
        let none = QdMultipliers {
            z_o,
            z_c,
            zc,
            theta,
            zeta,
        };
        let ProbeOutput {
            sa,
            moved,
            cp_at,
            bufs,
            body: host,
            cp,
            got,
        } = out;
        let got = got.get_mut().expect("unpoisoned");
        sa.run(s, manager, held, lease, |held, mut p| {
            let (b_rows, _) = manager.b_whole()?;
            let w = &s.water;
            let (n, q) = (s.dims.n_ao, s.dims.n_aux);
            let (dim, count, r) = (s.dim(), s.count(), job.weights.len());
            let n_atom = w.molecule.natoms() as usize;
            let (n3, pairs) = (3 * n_atom, r * (r - 1) / 2);
            let sets = (s.alpha.clone(), s.beta.clone());
            upload(held, &mut bufs.staging, &s.metric, &mut bufs.metric)?;
            upload(held, &mut bufs.staging, &vec![0.0; count], &mut bufs.z[0])?;
            upload(held, &mut bufs.staging, &vec![0.0; dim * r], &mut bufs.z[1])?;
            let (e, (c, roots)) = (&job.evaluation, &job.moved);
            // Each root's energy at the move: E_cas at W = e_r e_rᵀ.
            let mut energies = Vec::with_capacity(r);
            for root in 0..r {
                let mut one = vec![0.0; r * r];
                one[root + r * root] = 1.0;
                let (terms, _) = moved.lagrangian(
                    s,
                    manager,
                    held,
                    &mut p,
                    &b_rows,
                    Contraction::Sc,
                    (c, roots),
                    &one,
                    &none,
                )?;
                energies.push(terms.e_cas);
            }
            upload(held, &mut bufs.staging, c, &mut bufs.c)?;
            upload(held, &mut bufs.staging, roots, &mut bufs.roots)?;
            let rho = &e.rho;
            let rotating = rotating_pairs(rho).filter(|&x| x).count();

            // E_ρ^xy and the root's right-hand sides at ρ.
            let BodyHost {
                stacks,
                hamiltonian,
                field_connection,
                pieces,
                w_pq,
                densities,
            } = &mut *host;
            for v in stacks.iter_mut() {
                v.fill(0.0);
            }
            let [fock, rhs_o, rhs_c, rhs_t, root_o, root_c, root_t] = stacks;
            let nx = stack_columns(n_atom);
            let into = BodyOut {
                stacks: HessianStacks {
                    fock,
                    rhs_orbital: rhs_o,
                    rhs_ci: rhs_c,
                    rhs_theta: rhs_t,
                    hamiltonian,
                    root_rhs: [root_o, root_c, &mut root_t[..nx * rotating]],
                    roots: [&mut [], &mut [], &mut [], &mut []],
                    n_roots: r,
                    walked: false,
                    z_g_x: &mut [],
                    energy_x: &mut [],
                    field_connection,
                },
                terms: pieces,
                w_pq,
                densities,
                store: (&mut [], &mut []),
            };
            let input = BodyInputs {
                basis: (&s.basis, &s.aux),
                molecule: &w.molecule,
                space: (w.n_core, w.n_act),
                sets: &sets,
                most: n_atom,
                h_c: (part(&p.h_ao, 0, n * n), part(&bufs.c, 0, n * n)),
                roots: (part(&bufs.roots, 0, dim * r), &job.weights, &energies),
                e_nuc: w.e_nuc,
                origin: ORIGIN,
                metric: part(&bufs.metric, 0, q * q),
                one_hot: rho,
                dynamic: false,
                z: Some(ResponseZ {
                    device: (&bufs.z[0], &bufs.z[1]),
                    theta: &[],
                }),
                mix: None,
            };
            body(
                manager,
                (&s.dims, n_atom),
                held,
                (body_spans(s)?, lease),
                (&job.pool, &Built(s)),
                &input,
                into,
            )?;

            // The CP solve at ρ, the share in its hook.
            let [_, _, _, _, root_o, root_c, root_t] = &host.stacks;
            let x = CpInputs {
                basis: &s.basis,
                aux: &s.aux,
                dims: &s.dims,
                manager,
                e_nuc: w.e_nuc,
                pool: &job.pool,
                origin: ORIGIN,
                n_atom,
                orbitals: (n, w.n_core, w.n_act),
                sets: &sets,
                h: part(&p.h_ao, 0, n * n),
                c: part(&bufs.c, 0, n * n),
                vectors: part(&bufs.roots, 0, dim * r),
                energies: &energies,
                weights: &job.weights,
                one_hot: rho,
                tolerance: RESPONSE_TOLERANCE,
                dynamic: None,
                corrections: true,
                stacks: CpStacks {
                    rhs: [&host.stacks[1], &host.stacks[2], &host.stacks[3]],
                    root_rhs: [root_o, root_c, &root_t[..nx * rotating]],
                    hamiltonian: &host.hamiltonian,
                    energy_x: &[],
                    z_g_x: &[],
                },
                z: Some(CpZ {
                    z_o: part(&bufs.z[0], 0, count),
                    z_c: part(&bufs.z[1], 0, dim * r),
                    theta: &[],
                    mix: &[],
                    roots: [&[], &[], &[], &[]],
                }),
            };
            let CpHost {
                lambda: [lambda_o, lambda_c, lambda_t],
                response,
                field,
                field_terms,
                terms,
                products,
                residuals,
            } = &mut *cp;
            let mut into = CpOutput {
                lambda_orbital: lambda_o,
                lambda_ci: lambda_c,
                lambda_theta: lambda_t,
                response,
                field,
                field_terms,
                terms,
                products,
                residuals,
                g_lambda: &mut [],
                d_a: &mut [],
                rho: &mut 0.0,
                columns: nx,
            };
            let first = |(m1, s_x, hx, vx): (&mut [f64], &mut [f64], &mut [f64], &mut [f64])| {
                use fb_mcscf::df_hessian::FirstDerivatives;
                let built = Built(s);
                job.pool.install(|| {
                    built.metric_and_overlap(m1, s_x);
                    built.core(&(0..n_atom), hx, vx);
                });
            };
            let mut shared = vec![0.0; n3 * n3];
            let rhs = sa_terms::Rhs {
                orbital: &root_o[..n3 * count],
                ci: &root_c[..n3 * dim * r],
                theta: &root_t[..n3 * rotating],
                weights: rho,
            };
            let mut take = |held: &mut Held<'_>,
                            relaxed: &mut RelaxedHessian<'_, '_>,
                            (l_o, l_c, l_t): (&[f64], &[f64], &[f64])|
             -> Status {
                let own;
                let (x_o, x_c, x_t) = match &e.columns {
                    Some(x) => (&x.orbital[..], &x.ci[..], &x.theta[..]),
                    None => {
                        own = every_pair(&job.weights, l_t, n3);
                        (&l_o[..n3 * count], &l_c[..n3 * dim * r], &own[..])
                    }
                };
                share(
                    held,
                    relaxed,
                    rho,
                    (x_o, x_c, &x_t[..n3 * pairs]),
                    (count, dim * r),
                    &rhs,
                    n3,
                    (&mut bufs.v, &mut bufs.y),
                    &mut bufs.io,
                    &mut shared,
                )
            };
            let spans = cp_spans(s, *cp_at)?;
            cp_response_with(
                x,
                held,
                (spans, lease),
                first,
                &mut into,
                Some(&mut take as &mut _),
            )?;

            // E_ρ^xy and the root's places from the host terms and the
            // pieces, by `total`'s table.
            let x2 = n3 * n3;
            let mut terms_host = vec![0.0; 5 * x2];
            {
                let mut t = terms_host.chunks_exact_mut(x2);
                let t = std::array::from_fn(|_| t.next().expect("a term"));
                let (d, w_ao) = host.densities.split_at(n * n);
                whole_terms(
                    (&s.basis, &s.aux, &w.molecule),
                    &job.pool,
                    (d, w_ao),
                    &[&host.w_pq],
                    t,
                );
            }
            let mut t = terms_host.chunks_exact(x2);
            let t = std::array::from_fn(|_| t.next().expect("a term"));
            let mut pieces = host.pieces.chunks_exact(x2);
            let pieces = std::array::from_fn(|_| pieces.next().expect("a piece"));
            let named: Vec<(&str, &[f64])> = (RESPONSE_TERMS.into_iter())
                .zip(cp.terms.chunks_exact(x2))
                .collect();
            let (mut sum, mut table) = (vec![0.0; x2], vec![0.0; PARTS.len() * x2]);
            let _ = total(
                n3,
                t,
                pieces,
                (&cp.response, &named),
                &mut sum,
                Some((&PARTS, &mut table)),
            );
            let mut table = table.chunks_exact(x2).map(<[f64]>::to_vec);
            let exy = table.next().expect("exy");
            for (to, from) in shared.iter_mut().zip(&exy) {
                *to += from;
            }
            *got = Some(Got {
                share: shared,
                exy,
                lxl: table.next().expect("lxlambda_lambda"),
                root_hessian: table.next().expect("root_hessian"),
                energies,
            });
            Ok(())
        })
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Job>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Job>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// x held in the base point's chart at the move t v of a pure root
/// rotation, v's Θ `v_theta` (a value a pair r < s, row order, as x's):
/// the columns whose share at the turned roots is the derivative in
/// E(e^{sX + tV}), `df_cubic::mixture`'s, rather than at coefficients
/// held at the moved roots.
///
/// Over the roots and their complement X = [[A, −Zᵀ], [Z, 0]], A_sr = Θ_sr
/// and Z e_r = z_r (a column's CI rows), and V = [[B, 0], [0, 0]], B_sr =
/// v's Θ_sr. BCH gives ∂_s e^{sX + tV} at s = 0 as X′ e^{tV}, X′ = X + (t /
/// 2) [V, X] + O(t²). The share reads held coefficients at c(t) = e^{tV} c
/// ([`super::point::turned`]) as e^{tV} X e^{−tV} (V leaves the complement
/// alone), so it is handed e^{−tV} X′ e^{tV} = X − (t / 2) [V, X], with
/// [V, X] = [[BA − AB, −BZᵀ], [−ZB, 0]]: A − (t / 2)(BA − AB) and z_r +
/// (t / 2) Σ_s B_sr z_s. The orbital rows are kept: κ and the roots'
/// rotations commute. The O(t²) rest is even in t, which a central
/// stencil cancels.
pub fn in_base_chart(x: &Columns, v_theta: &[f64], t: f64, n3: usize) -> Columns {
    let pairs = v_theta.len();
    let r = (1..)
        .find(|r| r * (r - 1) / 2 == pairs)
        .expect("a pair count");
    let rows = x.ci.len() / n3;
    let dim = rows / r;
    let square = |theta: &[f64]| {
        let mut m = vec![vec![0.0; r]; r];
        let mut k = 0;
        for low in 0..r {
            for high in low + 1..r {
                m[high][low] = theta[k];
                m[low][high] = -theta[k];
                k += 1;
            }
        }
        m
    };
    let b = square(v_theta);
    let mut out = x.clone();
    for col in 0..n3 {
        let a = square(&x.theta[col * pairs..(col + 1) * pairs]);
        let mut k = 0;
        for low in 0..r {
            for high in low + 1..r {
                let (i, j) = (high, low);
                let ba: f64 = (0..r).map(|l| b[i][l] * a[l][j]).sum();
                let ab: f64 = (0..r).map(|l| a[i][l] * b[l][j]).sum();
                out.theta[col * pairs + k] = a[i][j] - 0.5 * t * (ba - ab);
                k += 1;
            }
        }
        let z = &x.ci[col * rows..(col + 1) * rows];
        let into = &mut out.ci[col * rows..(col + 1) * rows];
        for root in 0..r {
            for other in 0..r {
                let scale = 0.5 * t * b[other][root];
                for e in 0..dim {
                    into[root * dim + e] += scale * z[other * dim + e];
                }
            }
        }
    }
    out
}

/// E_ρ's groups k = 2, 1 and 0 summed, `(3 n_atom)³` at `(x n3 + y) n3 +
/// z`, by `df_cubic::mixture` at the point (t = 0) and `rho`, at each of
/// `lambdas` (every coordinate's column in x's layout, [`Columns`]'), over
/// `coordinates`: each root's point and RDMs at its one-hot weights, as
/// `casscf_dw_plan.rs`'s `ERhoS` takes them, in one plan at R₀.
///
/// # Panics
/// If the plan fails or a call among it.
pub fn mixture_at(
    p: &Point,
    rho: &[f64],
    lambdas: &[Vec<f64>],
    coordinates: &[usize],
) -> Vec<Vec<f64>> {
    let zeros = vec![0.0; p.coordinates()];
    let job = MixJob {
        weights: p.weights.clone(),
        rho: rho.to_vec(),
        c: p.water.c.clone(),
        roots: p.roots.clone(),
        lambdas: lambdas.to_vec(),
        coordinates: coordinates.to_vec(),
    };
    let water = p.water_at(&zeros, p.water.c.clone());
    let plan = water::run_on(water, p.case.bases, MixProbe, job);
    std::mem::take(&mut *plan.output(MixProbe).got.lock().expect("unpoisoned"))
}

/// x in `share`'s layout as `mixture`'s λ: each coordinate's column, the
/// packed pairs, every root's CI rows, then Θ at every pair.
pub fn lambda(x: &Columns, n3: usize) -> Vec<f64> {
    let (count, rows, pairs) = (x.orbital.len() / n3, x.ci.len() / n3, x.theta.len() / n3);
    (0..n3)
        .flat_map(|k| {
            let o = &x.orbital[k * count..][..count];
            let c = &x.ci[k * rows..][..rows];
            let t = &x.theta[k * pairs..][..pairs];
            o.iter().chain(c).chain(t).copied()
        })
        .collect()
}

/// [`mixture_at`]'s plan's extra.
struct MixJob {
    weights: Vec<f64>,
    rho: Vec<f64>,
    c: Vec<f64>,
    roots: Vec<f64>,
    lambdas: Vec<Vec<f64>>,
    coordinates: Vec<usize>,
}

struct MixOutput {
    sa: Sa,
    spans: Option<ResponseSpans>,
    /// C, the roots, the metric and M¹, the active space's four, each
    /// root's four Fock matrices and γ, Γ, the Fock's and the RDMs'
    /// scratch; the staging.
    c: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    fit: [DeviceBuf<f64>; 2],
    integrals: [DeviceBuf<f64>; 4],
    matrices: Vec<[DeviceBuf<f64>; 4]>,
    gamma: Vec<[DeviceBuf<f64>; 2]>,
    fock_scratch: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    got: Mutex<Vec<Vec<f64>>>,
}

#[derive(Clone, Copy)]
struct MixProbe;

impl Step<Run<MixOutput, MixJob>> for MixProbe {
    const NAME: &'static str = "qd_equal_mixture";
    type Output = MixOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<MixOutput, MixJob>) -> &Slot<MixOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<MixJob>) -> Placement {
        Placement::AllGpus
    }

    fn demands(
        s: &Shared<MixJob>,
        gpus: usize,
        on: &mut Demands<'_, Run<MixOutput, MixJob>, Self>,
    ) {
        let w = &s.water;
        let calls = [
            Cas::demands(s),
            response_least(&s.dims, &s.aux, (w.n_mo, w.n_core, w.n_act), gpus.max(1)),
        ];
        let (device, pinned) =
            (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<MixJob>, budget: &Budget<'_>) -> Result<MixOutput> {
        let w = &s.water;
        let (n, m, a, q) = (s.dims.n_ao, w.n_mo, w.n_act, s.dims.n_aux);
        let (dim, r) = (s.dim(), s.extra.weights.len());
        let atoms = w.molecule.natoms() as usize;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &s.extra.weights)?
            .started_at(w.c.clone())
            .converged_to(SA_POINT_TOL_GRAD);
        let spans = ResponseSpans::mixture(
            (&mut device, &mut pinned),
            (&s.dims, atoms),
            (m, w.n_core, a),
            &(s.alpha.clone(), s.beta.clone()),
            r,
            atoms,
        )?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        Ok(MixOutput {
            sa,
            spans: Some(spans),
            c: dev(n * m),
            roots: dev(dim * r),
            fit: [dev(q * q), dev(3 * q * q)],
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
            matrices: (0..r)
                .map(|_| [m * m, m * m, m * m, s.count()].map(dev))
                .collect(),
            gamma: (0..r).map(|_| [a * a, a.pow(4)].map(dev)).collect(),
            fock_scratch: dev(fock::scratch_len(n, m, a)),
            rdm_scratch: dev(rdm::scratch_len(a, dim)),
            staging: Some(
                budget.pinned(
                    0,
                    [n * m, dim * r, 3 * q * q, a.pow(4)]
                        .into_iter()
                        .max()
                        .unwrap_or(1),
                ),
            ),
            got: Mutex::new(Vec::new()),
        })
    }

    #[allow(clippy::too_many_lines, reason = "each root's point, then the calls")]
    fn compute(
        out: &mut MixOutput,
        view: &View<'_, Run<MixOutput, MixJob>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let job = &s.extra;
        let MixOutput {
            sa,
            spans,
            c: c_buf,
            roots: roots_buf,
            fit: [metric, m1_buf],
            integrals,
            matrices,
            gamma,
            fock_scratch,
            rdm_scratch,
            staging,
            got,
        } = out;
        let got = got.get_mut().expect("unpoisoned");
        let spans = spans.take().expect("laid out once");
        sa.run(s, manager, held, lease, |held, p| {
            let w = &s.water;
            let (n, m, nc, a, q) = (s.dims.n_ao, w.n_mo, w.n_core, w.n_act, s.dims.n_aux);
            let (dim, r) = (s.dim(), job.weights.len());
            let atoms = w.molecule.natoms() as usize;
            let mut tenants = spans.carve(lease);
            upload(held, staging, &job.c, c_buf)?;
            upload(held, staging, &job.roots, roots_buf)?;
            upload(held, staging, &s.metric, metric)?;
            let mut m1 = vec![0.0; 3 * q * q];
            metric_derivative_into(&s.aux, &mut m1);
            upload(held, staging, &m1, m1_buf)?;
            let fit = (part(&*metric, 0, q * q), part(&*m1_buf, 0, 3 * q * q));
            let len = 3 * atoms * n * n;
            let (mut sx, mut hx, mut vx) = (vec![0.0; len], vec![0.0; len], vec![0.0; len]);
            overlap_derivative_into(&s.basis, 0..atoms, &mut sx);
            kinetic_derivative_into(&s.basis, 0..atoms, &mut hx);
            let charges = point_charges(&w.molecule);
            potential_en_derivative_into(&s.basis, &charges, 0..atoms, &mut vx);
            hx.iter_mut().zip(&vx).for_each(|(t, v)| *t += v);
            let (h, c) = (part(&p.h_ao, 0, n * n), part(&*c_buf, 0, n * m));
            let [h_eff, eri_aa, ppaa, papa] = integrals;
            let mut into = ActiveSpaceInto {
                h_eff: part_mut(h_eff, 0, a * a),
                eri: part_mut(eri_aa, 0, a.pow(4)),
                ppaa: part_mut(ppaa, 0, m * m * a * a),
                papa: part_mut(papa, 0, m * m * a * a),
            };
            let e_core = manager.active_space(
                &s.dims,
                &s.basis,
                held,
                (h, c, m),
                (nc, a),
                w.e_nuc,
                (p.work, p.slab),
                &mut into,
            )?;
            // Each root's RDMs and F at its one-hot weights.
            let one_hot: Vec<Vec<f64>> = (0..r)
                .map(|root| (0..r).map(|k| f64::from(u8::from(k == root))).collect())
                .collect();
            let (mut built, mut rdms) = (Vec::new(), Vec::new());
            for ((weights, mats), [g1, g2]) in one_hot.iter().zip(matrices.iter_mut()).zip(gamma) {
                rdm::rdm12(
                    held.gpu(0),
                    p.sets,
                    CiLayout::Full,
                    weights,
                    &part(&*roots_buf, 0, dim * r),
                    &mut part_mut(g1, 0, a * a),
                    &mut part_mut(g2, 0, a.pow(4)),
                    rdm_scratch,
                )?;
                let [inactive, active, generalized, gradient] = mats;
                let mut fock_at = Matrices {
                    inactive: part_mut(inactive, 0, m * m),
                    active: part_mut(active, 0, m * m),
                    generalized: part_mut(generalized, 0, m * m),
                    gradient: part_mut(gradient, 0, s.count()),
                };
                let end = staging.take().expect("the staging is home");
                let (_, end) = fock::build(
                    manager,
                    (&s.dims, &s.basis),
                    held,
                    (h, c, m),
                    (nc, a),
                    (e_core, &into),
                    (part(&*g1, 0, a * a), part(&*g2, 0, a.pow(4))),
                    (&mut *fock_scratch, end),
                    &mut fock_at,
                )?;
                *staging = Some(end);
                let host1 = download(held, staging, g1, a * a)?;
                let host2 = download(held, staging, g2, a.pow(4))?;
                rdms.push((host1, host2));
                built.push((fock_at, (part(&*g1, 0, a * a), part(&*g2, 0, a.pow(4)))));
            }
            let points: Vec<DerivativePoint<'_>> = (built.iter().zip(&one_hot))
                .map(|(built, weights)| DerivativePoint {
                    c,
                    h,
                    fock: &built.0,
                    integrals: (
                        part(&into.ppaa, 0, m * m * a * a),
                        part(&into.papa, 0, m * m * a * a),
                    ),
                    rdms: built.1,
                    roots: part(&*roots_buf, 0, dim * r),
                    weights,
                })
                .collect();
            let n3 = 3 * atoms;
            for lambda in &job.lambdas {
                let inputs: Vec<K2Inputs<'_>> = (points.iter().zip(&rdms))
                    .map(|(point, (g1, g2))| K2Inputs {
                        basis: (&s.basis, &s.aux),
                        charges: &charges,
                        point,
                        active: (e_core, &into),
                        rdms: (g1, g2),
                        fit,
                        first: (&sx, &hx),
                        lambda,
                    })
                    .collect();
                let mut groups = [0; 3].map(|_| vec![0.0; n3.pow(3)]);
                let [e2, e1, e0] = &mut groups;
                mixture(
                    manager,
                    &s.dims,
                    held,
                    (&mut tenants, p.spare, p.sets),
                    (&inputs, &job.rho),
                    job.coordinates.iter().copied(),
                    [e2, e1, e0],
                )?;
                let [e2, e1, e0] = groups;
                if std::env::var_os("FB_DIAG_GROUPS").is_some() {
                    got.extend([e2.clone(), e1.clone(), e0.clone()]);
                }
                got.push(
                    (e2.iter().zip(&e1).zip(&e0))
                        .map(|((a, b), c)| a + b + c)
                        .collect(),
                );
            }
            Ok(())
        })
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<MixOutput, MixJob>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Self::Output,
        _: &View<'_, Run<MixOutput, MixJob>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

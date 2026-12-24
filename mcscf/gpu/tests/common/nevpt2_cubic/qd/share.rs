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

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals_host::df_hessian::whole_terms;
use fb_integrals_host::pool::HostPool;
use fb_mcscf::df_hessian::{
    BodyInputs, BodyOut, BodySpans, CpInputs, CpOutput, CpStacks, CpZ, FIELD_TERMS, HessianStacks,
    ResponseZ, body, cp_layout, cp_response_with, stack_columns, total,
};
use fb_mcscf::hessian_response::RESPONSE_TERMS;
use fb_mcscf::nevpt2::hessian_share::{every_pair, share};
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::rotating_pairs;
use fb_mcscf::{exy, hessian_explicit, sa_terms};

use super::super::super::pass::upload;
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
            // z's Θ, zero as its parts are: every pair's, which the body
            // reads at weights that rotate a pair.
            let theta_zero = vec![0.0; pairs];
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
                    theta: &theta_zero,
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
                    theta: &theta_zero,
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

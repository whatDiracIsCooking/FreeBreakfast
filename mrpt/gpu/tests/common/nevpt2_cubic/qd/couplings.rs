//! The NEVPT2 cubic harness's couplings at the QD points, unequal, equal
//! and dynamic by one code path (`docs/nevpt2_cubic.md`, "A QD state",
//! eqs. qd3 and hab, "Dynamic weights"), SC and PC: every pair's
//! first-derivative coupling h^A_QQ′ = R_Qᵀ H_eff^A R_Q′ and state P's second-derivative
//! couplings h^AB_PQ = D_AB 𝓔[W^PQ], by differences of H_eff re-solved at
//! displaced geometries.
//!
//! - **The forward function** ([`at`]): at R = R₀ + r, the SA-CASSCF
//!   re-solved from the point's orbitals carried to R, C₀ (C₀ᵀ S(R)
//!   C₀)^−½ (`Point::inputs_at` at zero parameters), at its weights to
//!   [`TOL_GRAD`] in the point's gauge (at a dynamic point at its own
//!   dynamic weights w(E) there, the weights following R; [`held`] at
//!   R₀'s converged weights, the control), then H_eff = E δ + ½ (C + Cᵀ)
//!   by `Tenants::qd_forward` over each contraction's QD walk forward,
//!   PC's at [`PC_FLOOR`]; each root matched to R₀'s own by its CI
//!   overlap ([`Geometry::matched`], over [`OVERLAP`] in magnitude, a
//!   swap refused), and H_eff taken in R₀'s roots' signs. [`Geometry::projected`] is M = Rᵀ H_eff R
//!   at R₀'s R, so M_QQ′ is 𝓔[W^QQ′] = tr(W^QQ′ H_eff), W fixed;
//!   [`Geometry::holds`] whether PC's dropped counts are the point's.
//! - **The corners** ([`corners`]): along each pair (u, v) of [`PAIRS`]
//!   over the directions a, b and c, the four corners s (±u ± v) at s =
//!   h, 2h and 4h ([`RUNGS`]), R₀ once, coincident corners taken once.
//! - **The ladders** ([`Couplings::from`]): at each rung the mixed second
//!   central difference D_uv M_P· = [M(u+v) − M(u−v) − M(−u+v) +
//!   M(−u−v)] / 4s², and along v, the pair's second, the first difference
//!   [M(u+v) − M(u−v) + M(−u+v) − M(−u−v)] / 4s, every element of M (the
//!   first's error even in s, as the second's). [`richardson`] takes R(h) =
//!   (4 D(h) − D(2h)) / 3, its bar |R(h) − R(2h)| plus R(h)'s rounding,
//!   and the ratio (D(2h) − D(4h)) / (D(h) − D(2h)).
//! - **The analytic numerators** ([`numerators`]): at R₀ the QD Lagrangian
//!   at each W^QQ′, Q ≤ Q′ (`Tenants::qd_lagrangian` at
//!   `nac::Pair::tolerance`; at a dynamic point
//!   `Tenants::qd_lagrangian_dynamic` over the roots' orbital gradients G
//!   at their one-hot weights and their Z-vectors, as the point's own),
//!   its derivative pass (`point_lagrangian::pass`)
//!   and, off the diagonal, the coupling's numerator h_QQ′ by
//!   `fb_mcscf::nac::numerators` over the one pass, on the diagonal state
//!   Q's gradient by `point_lagrangian::sum` (V_nn's term at tr W = 1).
//!
//! Each geometry is one plan.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use crate::common::nevpt2_water::Shape as _;
use crate::common::nevpt2_water::Shape as _;
use crate::common::nevpt2_water::Shape as _;
use crate::common::nevpt2_water::Shape as _;
use crate::common::nevpt2_water::Shape as _;
use crate::common::nevpt2_water::Shape as _;
use fb_ci::rdm::Parity;
use fb_core::error_handling::{Result, Status};
use fb_core::testing::fd::{RESOLVED, extrapolated};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::testing::download_at;
use fb_mcscf::dynamic_response;
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::gradient::{self, MoAdjoint};
use fb_mcscf::zvector::{Dynamic, rotating_pairs};
use fb_mrpt::nevpt2::lagrangian::Spans;
use fb_mrpt::nevpt2::nac::pair;
use fb_mrpt::nevpt2::qd;

use super::super::super::nevpt2_water::{
    self as water, BATCH, Cas, Contraction, EriS, QdMoved, Run, Sa, Shared, TOLERANCE,
};
use super::super::super::point_lagrangian;
use super::super::super::reference_point::GAUGE;
use super::super::point::PC_FLOOR;
use super::super::skeleton::RUNGS;
use super::super::zc::RATIO;
use super::point::{CONTRACTIONS, Point, Qd};

/// The direction pairs over (a, b, c): (a, a), (a, b) and (b, c), the
/// straight set's triples' (`nevpt2_cubic_straight_device`'s `TRIPLES`)
/// and the multiplier sets' `PAIRS` (a, b) and (b, c). Pair k's second
/// direction is the one its first difference runs along: a, b and c.
pub(crate) const PAIRS: [(usize, usize); 3] = [(0, 0), (0, 1), (1, 2)];
/// The dynamic sets' row's coordinate, `3 A + k`: the W‴ term's largest
/// over the pairs of unit Cartesians is at (2, 2), 2.2e-3 hartree/bohr³.
pub(crate) const COORDINATE: usize = 2;
/// The re-solves' gradient tolerance: E[W]'s error at an unconverged
/// orbital set is −Z · g_SA at first order, so a tenth of
/// [`water::SA_POINT_TOL_GRAD`]; at 1e-13 the equal-weight solve stalls
/// near 1.2e-12.
pub(crate) const TOL_GRAD: f64 = 1e-12;
/// A root's least CI overlap with R₀'s own, in magnitude.
pub(crate) const OVERLAP: f64 = 0.99;

/// What one geometry gave, in R₀'s roots' signs.
#[derive(Clone)]
pub(crate) struct Geometry {
    /// Each contraction's H_eff (`n²`, V_nn included), [`CONTRACTIONS`]'
    /// order.
    pub h_eff: [Vec<f64>; 2],
    /// The roots' energies, V_nn included, the solve's ‖g_SA‖ and each
    /// root's overlap with R₀'s own, signed.
    pub energies: Vec<f64>,
    pub gradient_norm: f64,
    pub overlaps: Vec<f64>,
    /// PC's dropped modes, each root's eight classes.
    pub dropped: Vec<usize>,
}

impl Geometry {
    /// Whether every root is R₀'s own, its overlap over [`OVERLAP`] in
    /// magnitude: no swap and no turn past it.
    pub(crate) fn matched(&self) -> bool {
        self.overlaps.iter().all(|o| o.abs() >= OVERLAP)
    }

    /// Whether PC's dropped counts are `p`'s.
    pub(crate) fn holds(&self, p: &Point) -> bool {
        (p.qd.iter()).all(|qd| qd.contraction != Contraction::Pc || qd.dropped == self.dropped)
    }

    /// M = Rᵀ H_eff R under `qd`'s contraction at its R (`n²`, column
    /// major: M_QQ′ at `Q + n Q′`).
    pub(crate) fn projected(&self, qd: &Qd) -> Vec<f64> {
        let h = &self.h_eff[CONTRACTIONS
            .iter()
            .position(|&c| c == qd.contraction)
            .expect("a contraction")];
        let n = qd.eigenvalues.len();
        let r = |k: usize| &qd.eigenvectors[k * n..(k + 1) * n];
        (0..n * n)
            .map(|at| {
                let (q, qq) = (r(at % n), r(at / n));
                (0..n)
                    .map(|j| (0..n).map(|i| q[i] * h[i + n * j] * qq[j]).sum::<f64>())
                    .sum()
            })
            .collect()
    }
}

/// The directions' pair `k` at `s`: the four corners s (±u ± v), in
/// [`Couplings::from`]'s order, (+, +), (+, −), (−, +), (−, −).
fn pair_corners(dirs: &[Vec<f64>; 3], k: usize, s: f64) -> [Vec<f64>; 4] {
    let (u, v) = (&dirs[PAIRS[k].0], &dirs[PAIRS[k].1]);
    [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)].map(|(x, y)| {
        (u.iter().zip(v))
            .map(|(u, v)| s * (x * u + y * v))
            .collect()
    })
}

/// Every displacement the ladders read at step `h`, R₀ first, each once.
pub(crate) fn corners(dirs: &[Vec<f64>; 3], h: f64) -> Vec<Vec<f64>> {
    let mut all = vec![vec![0.0; dirs[0].len()]];
    for rung in RUNGS {
        for k in 0..PAIRS.len() {
            for r in pair_corners(dirs, k, rung * h) {
                if !all.contains(&r) {
                    all.push(r);
                }
            }
        }
    }
    all
}

/// The ladders of one contraction: at each of [`RUNGS`] the second
/// differences of M's row P along each pair (`PAIRS.len() × n`), and the
/// first differences of M along each pair's second direction
/// (`PAIRS.len() × n²`).
pub(crate) struct Couplings {
    pub second: [Vec<f64>; 3],
    pub first: [Vec<f64>; 3],
}

impl Couplings {
    /// The ladders from M at each of [`corners`]`(dirs, h)` (`ms`, in its
    /// order), state P `state`.
    pub(crate) fn from(dirs: &[Vec<f64>; 3], h: f64, ms: &[Vec<f64>], state: usize) -> Self {
        let all = corners(dirs, h);
        let m_at = |r: &Vec<f64>| &ms[all.iter().position(|x| x == r).expect("a corner")];
        let nn = ms[0].len();
        let n = nn.isqrt();
        let (mut second, mut first) = (
            std::array::from_fn(|_| Vec::new()),
            std::array::from_fn(|_| Vec::new()),
        );
        for (k, rung) in RUNGS.into_iter().enumerate() {
            let s = rung * h;
            for pk in 0..PAIRS.len() {
                let [pp, pm, mp, mm] = pair_corners(dirs, pk, s).map(|r| m_at(&r));
                let (second, first): (&mut Vec<f64>, &mut Vec<f64>) =
                    (&mut second[k], &mut first[k]);
                second.extend((0..n).map(|q| {
                    let at = state + n * q;
                    (pp[at] - pm[at] - mp[at] + mm[at]) / (4.0 * s * s)
                }));
                first.extend((0..nn).map(|at| (pp[at] - pm[at] + mp[at] - mm[at]) / (4.0 * s)));
            }
        }
        Self { second, first }
    }
}

/// What [`richardson`] gives: R(h), its bar, and the ratio check's
/// resolved count and its worst ratio.
pub(crate) struct Richardson {
    pub value: Vec<f64>,
    pub bar: Vec<f64>,
    pub resolved: usize,
    pub worst: f64,
}

/// R(h) = (4 D(h) − D(2h)) / 3 over the ladder `d` of a difference of
/// order `p` (D's rounding σ / s^p), σ one evaluation's rounding bound on
/// each element, `sigma[e % sigma.len()]`; its bar |R(h) − R(2h)| plus
/// (4/3 + 1/(3·2^p)) σ / h^p, and the ratio (D(2h) − D(4h)) / (D(h) − D(2h)) of
/// each element whose spread is past [`RESOLVED`] times its rounding (1 +
/// 2^−p) σ / h^p.
///
/// # Errors
/// The first such ratio off 4 by more than [`RATIO`]'s tolerance.
// Kept: its bar is c·(σ/hᵖ), not fd::Ladder's (c·σ)/hᵖ, and it is Ok with
// no element resolved.
pub(crate) fn richardson(
    d: &[Vec<f64>; 3],
    (h, p): (f64, i32),
    sigma: &[f64],
) -> std::result::Result<Richardson, String> {
    let half = 0.5_f64.powi(p);
    let [d1, d2, d4] = d;
    let mut out = Richardson {
        value: Vec::new(),
        bar: Vec::new(),
        resolved: 0,
        worst: RATIO.0,
    };
    for e in 0..d1.len() {
        let scale = sigma[e % sigma.len()] / h.powi(p);
        let (r1, r2) = (extrapolated(d1[e], d2[e]), extrapolated(d2[e], d4[e]));
        out.value.push(r1);
        out.bar.push((r1 - r2).abs() + (4.0 + half) / 3.0 * scale);
        let (s1, s2) = (d1[e] - d2[e], d2[e] - d4[e]);
        let noise = (1.0 + half) * scale;
        if s1.abs() <= RESOLVED * noise {
            continue;
        }
        out.resolved += 1;
        let ratio = s2 / s1;
        if (ratio - RATIO.0).abs() > (out.worst - RATIO.0).abs() {
            out.worst = ratio;
        }
        if (ratio - RATIO.0).abs() > RATIO.1 {
            return Err(format!(
                "element {e}: the ladder's ratio is {ratio} (spreads {s1:e}, {s2:e}, rounding \
                 {noise:e})"
            ));
        }
    }
    Ok(out)
}

/// One pair's analytic numerator at R₀.
pub(crate) struct Numerator {
    pub contraction: Contraction,
    /// (Q, Q′), Q ≤ Q′.
    pub states: (usize, usize),
    /// h_QQ′ (`n_atom × 3`), or state Q's gradient on the diagonal.
    pub value: Vec<f64>,
    /// ‖(Z, z)‖ and the Z-vector's unreduced residual.
    pub z_norm: f64,
    pub residual: f64,
}

/// H_eff at R₀ + `r` (bohr, `3 A + k`) (the module's "The forward
/// function").
///
/// # Panics
/// If the plan fails.
pub(crate) fn at(p: &Point, r: &[f64]) -> Geometry {
    run(p, r, (false, p.dynamic)).0
}

/// [`at`] with the weights held at the point's converged ones: at a
/// dynamic point the control, at a fixed one [`at`] itself.
///
/// # Panics
/// [`at`]'s.
pub(crate) fn held(p: &Point, r: &[f64]) -> Geometry {
    run(p, r, (false, None)).0
}

/// [`at`] at R₀ and every pair's [`Numerator`] there, each contraction's
/// pairs Q ≤ Q′ in turn (the module's "The analytic numerators").
///
/// # Panics
/// [`at`]'s, or if a Lagrangian or a pass fails.
pub(crate) fn numerators(p: &Point) -> (Geometry, Vec<Numerator>) {
    numerators_at(p, &vec![0.0; p.coordinates()])
}

/// [`numerators`] at R₀ + `r`, each pair's W^QQ′ held at R₀'s: the
/// gradient of 𝓔[W^QQ′] there, whose first difference is h^AB_QQ′.
///
/// # Panics
/// [`numerators`]'.
pub(crate) fn numerators_at(p: &Point, r: &[f64]) -> (Geometry, Vec<Numerator>) {
    run(p, r, (true, p.dynamic))
}

fn run(
    p: &Point,
    r: &[f64],
    (lagrangians, dynamic): (bool, Option<DynamicWeights>),
) -> (Geometry, Vec<Numerator>) {
    let m = p.water.n_mo;
    let connected = p.inputs_at(r, (&vec![0.0; m * m], &vec![0.0; p.roots.len()]));
    let water = p.water_at(r, connected.c);
    let job = Job {
        weights: p.weights.clone(),
        roots: p.roots.clone(),
        states: (p.qd.iter())
            .map(|qd| (qd.eigenvalues.clone(), qd.eigenvectors.clone()))
            .collect(),
        lagrangians,
        dynamic,
    };
    let plan = water::run_on(water, p.case.bases, Probe, job);
    let (geometry, numerators) =
        (plan.output(Probe).got.lock().expect("unpoisoned").take()).expect("the probe ran");
    (geometry, numerators)
}

/// The plan's extra: the weights (at dynamic weights the solve's start's),
/// R₀'s roots, each contraction's H_eff eigenvalues and R at R₀, whether
/// to take the numerators, and the dynamic weights' function the solve
/// follows.
struct Job {
    weights: Vec<f64>,
    roots: Vec<f64>,
    states: Vec<(Vec<f64>, Vec<f64>)>,
    lagrangians: bool,
    dynamic: Option<DynamicWeights>,
}

/// At dynamic weights, for the numerators: the roots' Z-vector solves'
/// tenants, L's terms' plan for G, and on gpu0 the roots' orbital
/// gradients G and Z-vectors' z_o and z_c.
struct Roots {
    spans: Option<dynamic_response::Spans>,
    moved: QdMoved,
    gradients: DeviceBuf<f64>,
    z_o: DeviceBuf<f64>,
    z_c: DeviceBuf<f64>,
}

struct Bufs {
    h_bar: DeviceBuf<f64>,
    lambda: DeviceBuf<f64>,
    x: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    on_gpu: [DeviceBuf<f64>; 4],
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
}

struct ProbeOutput {
    pass: Option<gradient::Spans>,
    sa: Sa,
    spans: Option<Spans>,
    bufs: Bufs,
    roots: Option<Roots>,
    got: std::sync::Mutex<Option<(Geometry, Vec<Numerator>)>>,
}

#[derive(Clone, Copy)]
struct Probe;

/// The head `len` of `device` down through `staging`.
fn down(
    held: &mut Held<'_>,
    device: &impl DeviceSlice<f64>,
    len: usize,
    staging: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<f64>> {
    let end = staging.take().expect("the staging is home");
    let (got, end) = download_at(held.gpu(0).stream(), device, (0, len), end)?;
    *staging = Some(end);
    Ok(got)
}

impl Step<Run<ProbeOutput, Job>> for Probe {
    const NAME: &'static str = "qd_couplings";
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
        let w = &s.water;
        let calls = [
            Cas::demands(s),
            gradient::adjoint_least(&s.dims, &s.aux, (w.n_core + w.n_act, w.n_mo), gpus),
        ];
        let (device, pinned) =
            (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Job>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let w = &s.water;
        let f = s.functional();
        let (n, m, nc, a, q) = (s.dims.n_ao, w.n_mo, w.n_core, w.n_act, s.dims.n_aux);
        let (dim, count, nr) = (s.dim(), s.count(), s.extra.weights.len());
        gradient::adjoint_fits(
            &s.dims,
            &s.aux,
            (nc + a, m),
            budget.gpus(),
            (None, u64::MAX),
            1,
        )?;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let pass = gradient::Spans::lagrangian(
            &s.dims,
            s.basis.natoms() as usize,
            (m, nc, a),
            (nr, dim),
            1,
        );
        let (d, p) = pass.gpu0();
        let _: Span<u8> = device.span(d);
        let _: Span<u8> = pinned.span(p);
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &s.extra.weights)?
            .started_at(s.water.c.clone())
            .converged_to(TOL_GRAD)
            .gauged(GAUGE);
        let sa = match s.extra.dynamic {
            Some(dynamic) => sa.dynamic(dynamic),
            None => sa,
        };
        let (one, walks) = (water::walks_scratch(s)?, water::qd_walks_scratch(s, nr)?);
        let spans = Spans::qd(
            &mut device,
            &mut pinned,
            &f,
            (&s.alpha, &s.beta),
            (&s.dims, nr),
            (one.0.max(walks.0), one.1.max(walks.1)),
            false,
        )?;
        let roots = (s.extra.lagrangians && s.extra.dynamic.is_some())
            .then(|| -> Result<Roots> {
                Ok(Roots {
                    spans: Some(dynamic_response::Spans::new(
                        &mut device,
                        &mut pinned,
                        count,
                        nr,
                    )),
                    moved: QdMoved::new(s, budget, nr, PC_FLOOR)?,
                    gradients: budget.device(0, count * nr),
                    z_o: budget.device(0, count * nr),
                    z_c: budget.device(0, nr * nr * dim),
                })
            })
            .transpose()?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        crate::common::lock_eri_and_every_gpu(budget);
        let host = [q * m * m, nr * dim, n * n, count * nr]
            .into_iter()
            .max()
            .unwrap_or(1);
        Ok(ProbeOutput {
            pass: Some(pass),
            sa,
            spans: Some(spans),
            bufs: Bufs {
                h_bar: budget.device(0, m * m),
                lambda: budget.device(0, q * m * m),
                x: budget.device(0, m * m),
                info: budget.device::<i32>(0, 1),
                on_gpu: [count, nr * dim, n * n, n * n].map(|len| budget.device(0, len)),
                host: Some(budget.pinned(0, host)),
                host_info: Some(budget.pinned::<i32>(0, 1)),
            },
            roots,
            got: std::sync::Mutex::new(None),
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "H_eff, then each pair's Lagrangian and pass, step by step"
    )]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Job>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let job = &s.extra;
        let manager = &view.read(EriS).manager;
        let f = s.functional();
        let w = &s.water;
        let (m, nc, a, q) = (w.n_mo, w.n_core, w.n_act, s.dims.n_aux);
        let (mm, dim, count) = (w.n_mo * w.n_mo, s.dim(), s.count());
        let nr = job.weights.len();
        let ProbeOutput {
            pass,
            sa,
            spans,
            bufs,
            roots: dynamic_roots,
            got,
        } = out;
        let mut passing = pass.take().expect("laid out once").carve(lease)?;
        let mut tenants = spans.take().expect("laid out once").carve(lease);
        let mut solves =
            (dynamic_roots.as_mut()).map(|r| r.spans.take().expect("laid out once").carve(lease));
        let found = sa.run(s, manager, held, lease, |held, mut p| {
            let roots = down(held, &p.roots, nr * dim, &mut bufs.host)?;
            let root = |v: &[f64], r: usize| v[r * dim..(r + 1) * dim].to_vec();
            let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
            let overlaps: Vec<f64> = (0..nr)
                .map(|r| dot(&root(&roots, r), &root(&job.roots, r)))
                .collect();
            let signs: Vec<f64> = overlaps.iter().map(|o| o.signum()).collect();

            // Each contraction's H_eff in R₀'s roots' signs.
            let mut h_eff = Vec::new();
            let mut dropped = Vec::new();
            for contraction in CONTRACTIONS {
                let (totals, counts) = {
                    let (host_info, info) = (&mut bufs.host_info, &mut bufs.info);
                    tenants.qd_forward(
                        held.gpu(0),
                        (p.h_mo, p.b_mo),
                        (p.sets, (p.roots, Parity::None)),
                        p.weights,
                        |gpu, built, host, scratch| {
                            let blocks = built.blocks();
                            let pairs: Vec<_> = built.pairs().into_iter().map(Some).collect();
                            Ok(match contraction {
                                Contraction::Sc => {
                                    let got = qd::sc_effective_hamiltonian(
                                        gpu,
                                        &f.counts,
                                        &blocks,
                                        &pairs,
                                        &[],
                                        BATCH,
                                        host,
                                        scratch,
                                    )?;
                                    let totals =
                                        got.iter().map(|e| e.as_ref().map_or(0.0, |e| e.total));
                                    (totals.collect::<Vec<f64>>(), Vec::new())
                                }
                                Contraction::Pc => {
                                    let got = qd::pc_effective_hamiltonian(
                                        gpu,
                                        &f.counts,
                                        &blocks,
                                        &pairs,
                                        &[],
                                        BATCH,
                                        PC_FLOOR,
                                        host,
                                        host_info,
                                        scratch,
                                        info,
                                    )?;
                                    let counts = (0..nr)
                                        .flat_map(|r| {
                                            (got[r * nr + r].as_ref())
                                                .map(|e| {
                                                    e.classes
                                                        .iter()
                                                        .map(|c| c.dropped)
                                                        .collect::<Vec<_>>()
                                                })
                                                .unwrap_or_default()
                                        })
                                        .collect();
                                    let totals =
                                        got.iter().map(|e| e.as_ref().map_or(0.0, |e| e.total));
                                    (totals.collect(), counts)
                                }
                            })
                        },
                    )?
                };
                h_eff.push(
                    (0..nr * nr)
                        .map(|at| {
                            let (i, j) = (at % nr, at / nr);
                            let diagonal = if i == j { p.energies[i] } else { 0.0 };
                            signs[i]
                                * signs[j]
                                * (diagonal + 0.5 * (totals[i * nr + j] + totals[j * nr + i]))
                        })
                        .collect::<Vec<f64>>(),
                );
                if contraction == Contraction::Pc {
                    dropped = counts;
                }
            }

            // At dynamic weights: G, each root's orbital gradient at its
            // one-hot weights, and the roots' Z-vectors.
            let energies = p.energies.clone();
            let mut root_theta = vec![0.0; nr * nr * (nr - 1) / 2];
            if let (Some(r), Some(solves)) = (dynamic_roots.as_mut(), solves.as_mut()) {
                let c0 = p.host_c.to_vec();
                let (b_rows, _) = manager.b_whole()?;
                let mut gradients = Vec::with_capacity(count * nr);
                for k in 0..nr {
                    let mut e_k = vec![0.0; nr];
                    e_k[k] = 1.0;
                    gradients.extend(r.moved.cas_gradient(
                        s,
                        manager,
                        held,
                        &mut p,
                        &b_rows,
                        (&c0, &roots),
                        (&e_k, &[]),
                    )?);
                }
                let mut end = bufs.host.take().expect("the staging is home");
                end[..count * nr].copy_from_slice(&gradients);
                end = (held.gpu(0).stream())
                    .upload(&mut part_mut(&mut r.gradients, 0, count * nr), end)?
                    .sync()?;
                bufs.host = Some(end);
                solves.solve(
                    held,
                    &mut *p.relaxed,
                    (&part(&r.gradients, 0, count * nr), &p.diagonal),
                    TOLERANCE,
                    (
                        &mut part_mut(&mut r.z_o, 0, count * nr),
                        &mut part_mut(&mut r.z_c, 0, nr * nr * dim),
                    ),
                    &mut root_theta,
                )?;
            }
            let roots_dynamic = (job.dynamic)
                .zip(dynamic_roots.as_ref())
                .map(|(dw, r)| Dynamic {
                    weights: (dw, &energies),
                    gradients: part(&r.gradients, 0, count * nr),
                    z: (
                        part(&r.z_o, 0, count * nr),
                        part(&r.z_c, 0, nr * nr * dim),
                        &root_theta,
                    ),
                });

            // Each pair's Lagrangian at R₀, its pass and its numerator.
            let mut numerators = Vec::new();
            let weights = p.weights.to_vec();
            let rotating: Vec<bool> = rotating_pairs(&weights).collect();
            let rotated = rotating.iter().filter(|&&r| r).count();
            for (k, contraction) in CONTRACTIONS.into_iter().enumerate() {
                if !job.lagrangians {
                    break;
                }
                let (eigenvalues, eigenvectors) = &job.states[k];
                let r: Vec<f64> = (eigenvectors.iter().enumerate())
                    .map(|(at, x)| signs[at % nr] * x)
                    .collect();
                for qq in 0..nr {
                    for qr in qq..nr {
                        let states = pair(eigenvalues, &r, (qq, qr), false)?;
                        let (mut zc, mut z_o, mut z_c, mut theta, mut zeta) = (
                            vec![0.0; mm],
                            vec![0.0; count],
                            vec![0.0; nr * dim],
                            vec![0.0; rotated],
                            vec![0.0; nr * (nr - 1) / 2],
                        );
                        let lagrangian = {
                            let b = &mut *bufs;
                            let (host_info, info) = (&mut b.host_info, &mut b.info);
                            // The walk, spelled at each call so that its
                            // closure takes each call's signature.
                            macro_rules! walk {
                                () => {
                                    |gpu, built, bars, lambda, handoff, host, scratch| {
                                        water::qd_walk_at(
                                            PC_FLOOR,
                                            contraction,
                                            gpu,
                                            &f,
                                            &states.w,
                                            built,
                                            bars,
                                            lambda,
                                            handoff,
                                            host,
                                            scratch,
                                            (host_info, info),
                                        )
                                    }
                                };
                            }
                            let point = (p.c, p.h_ao, p.h_mo, p.b_mo);
                            let solve = (
                                &mut *p.relaxed,
                                &p.diagonal[..],
                                states.tolerance(TOLERANCE),
                            );
                            let sums = (
                                &mut part_mut(&mut b.h_bar, 0, mm),
                                &mut part_mut(&mut b.lambda, 0, q * mm),
                                &mut part_mut(&mut b.x, 0, mm),
                            );
                            let outputs = (
                                &mut zc[..],
                                &mut z_o[..],
                                &mut z_c[..],
                                &mut theta[..],
                                &mut zeta[..],
                            );
                            let at = (&weights[..], &p.energies[..], &states.w[..]);
                            match &roots_dynamic {
                                Some(dynamic) => tenants.qd_lagrangian_dynamic(
                                    manager,
                                    (&s.dims, &s.basis),
                                    held,
                                    point,
                                    (p.sets, (p.roots, Parity::None)),
                                    at,
                                    walk!(),
                                    solve,
                                    sums,
                                    outputs,
                                    dynamic,
                                    None,
                                    None,
                                )?,
                                None => tenants.qd_lagrangian(
                                    manager,
                                    (&s.dims, &s.basis),
                                    held,
                                    point,
                                    (p.sets, (p.roots, Parity::None)),
                                    at,
                                    walk!(),
                                    solve,
                                    sums,
                                    outputs,
                                    None,
                                    None,
                                )?,
                            }
                        };
                        let h_bar = down(held, &bufs.h_bar, mm, &mut bufs.host)?;
                        let lambda = down(held, &bufs.lambda, q * mm, &mut bufs.host)?;
                        let x = down(held, &bufs.x, mm, &mut bufs.host)?;
                        let (mut pair_matrix, mut every) =
                            (vec![0.0; nr * nr], vec![0.0; zeta.len()]);
                        let (mut at, mut taken) = (0, 0);
                        for r in 0..nr {
                            for t in r + 1..nr {
                                pair_matrix[r + nr * t] = zeta[at];
                                if rotating[at] {
                                    every[at] = theta[taken];
                                    taken += 1;
                                }
                                at += 1;
                            }
                        }
                        let passed = {
                            let [z_on, z_cn, d, w_ao] = &mut bufs.on_gpu;
                            point_lagrangian::pass(
                                (manager, held),
                                &mut passing,
                                (&s.dims, &s.basis, &s.aux),
                                ((p.c, m), (nc, a)),
                                (p.sets, part(&p.roots, 0, nr * dim), p.weights),
                                (part(&p.fock.inactive, 0, mm), p.ppaa_papa.0, p.ppaa_papa.1),
                                (
                                    (&lagrangian.mix, Some(&pair_matrix)),
                                    (&z_o, &z_c, &every),
                                    &MoAdjoint {
                                        h_bar: &h_bar,
                                        lambda: ([None, None], &lambda),
                                        x: &x,
                                    },
                                ),
                                [z_on, z_cn, d, w_ao],
                                &mut bufs.host,
                            )?
                        };
                        let sets = (&s.basis, &s.aux, &w.molecule);
                        let value = if qq == qr {
                            point_lagrangian::sum(sets, &passed)
                        } else {
                            let mut into = vec![0.0; 3 * w.molecule.natoms() as usize];
                            fb_mcscf::nac::numerators(
                                sets,
                                &[(&passed.d, &passed.w, &passed.w_pq, &passed.three_center)],
                                None,
                                &mut into,
                            );
                            into
                        };
                        numerators.push(Numerator {
                            contraction,
                            states: (qq, qr),
                            value,
                            z_norm: (dot(&z_o, &z_o) + dot(&z_c, &z_c)).sqrt(),
                            residual: lagrangian.residual,
                        });
                    }
                }
            }
            let [sc, pc] = <[Vec<f64>; 2]>::try_from(h_eff)
                .unwrap_or_else(|_| unreachable!("an H_eff a contraction"));
            Ok((
                Geometry {
                    h_eff: [sc, pc],
                    energies: p.energies.clone(),
                    gradient_norm: p.gradient.iter().map(|g| g * g).sum::<f64>().sqrt(),
                    overlaps,
                    dropped,
                },
                numerators,
            ))
        })?;
        *got.get_mut().expect("unpoisoned") = Some(found);
        Ok(())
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

/// e, the unit Cartesian of [`COORDINATE`], in `n` coordinates.
pub(crate) fn unit(n: usize) -> Vec<f64> {
    let mut e = vec![0.0; n];
    e[COORDINATE] = 1.0;
    e
}

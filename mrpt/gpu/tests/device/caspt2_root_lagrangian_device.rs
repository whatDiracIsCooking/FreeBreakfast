//! `fb_mrpt::caspt2::lagrangian`'s Lagrangian of one root of a state
//! average on GPU 0 (tier 4; `docs/caspt2_gradient.md`, "One root of a
//! state average", "The bars"), E_r + E2_r over the root's own Fock,
//! unshifted, at `common::caspt2_point`'s skew H₂CO SA-3, CAS(4,3),
//! cc-pVDZ, every root at equal, unequal and dynamic weights.
//!
//! - **The gate and the Z-vector**: the six blocks of A^L at most 1e-8 and
//!   the solve's unreduced residual at most `water::TOLERANCE`.
//! - **E2 is `caspt2::state`'s**, which takes each root in its own frame,
//!   within 1e-10 hartree.
//! - **At one root it is the one-root Lagrangian**, whose frame is the
//!   point's up to signs: every bar and multiplier within 1e-10, both runs
//!   taking the same solves to the same tolerances.
//! - **The nuclear gradient is the energy's**, at equal weights, where the
//!   references are (`caspt2_gradient/h2co_skew_ccpvdz_sa3.json`, `ss`):
//!   within the larger of 1e-6 hartree/bohr and twice their error estimate,
//!   the sum over the atoms under 1e-8.
//! - **L is stationary**, the multipliers and R_r held:
//!
//! ```text
//! L = E_r + E2_r + Z · g_SA(w) + Σ_s 2 w_s z_s · (H − E_s) c_s
//!     + Σ_{t<s} (2 (w_t − w_s) Θ_st + ζ_st) ⟨c_s|H|c_t⟩
//!     + ⟨z^c, R_rᵀ f(γ_r) R_r⟩,        w = w(E) at dynamic weights
//! ```
//!
//!   rebuilt at a moved point by [`QdMoved::root_lagrangian`], which has
//!   nothing of the multipliers' code: its committed eleven-point difference
//!   (`tests/data/caspt2_root_lagrangian_device_fd.json`, the generator
//!   below) at or under 1e-7 of the source's norm ‖(b_o, b_c, b_Θ)‖ along a
//!   random rotation of every orbital pair, each root's singlet CI
//!   direction and each pair of roots' rotation, but along those that move
//!   c_r at a thin kept mode ("The thin root", below). At dynamic weights
//!   **the control**, the orbitals' difference at the fixed-weight
//!   multipliers, without u, is over 100 bars.
//!
//! **The guard** ties the stored differences to this tree's multipliers: L,
//! E_r + E2_r within 1e-7 hartree of the stored ones, and ‖Z‖, ‖z‖, ‖z^c‖
//! and ‖(Θ, ζ)‖ within 1e-6 of theirs, relatively: the point stops at a
//! gradient of at most 1e-8, so its orbitals are known to about 1e-7 and
//! the multipliers to about that times an inverse gap; or, if larger,
//! within the thin root's d ε / σ_k (below) of all of them together, which
//! the solve carries from ȳ_r to each.
//!
//! **The step** is h = 2⁻⁸ over eleven points: the truncation goes as h¹⁰,
//! and L's rounding at a moved point, 1e-12 hartree and up to 1e-10 where a
//! metric's mode thins to nothing on the way, over h is under 1e-7 of the
//! source.
//!
//! **The thin root.** Root 1's Srs, Sir and Sijr metrics keep a mode whose
//! eigenvalue σ_k, relative to the largest, is 4e-9 to 1e-8 at unequal and
//! dynamic weights, where every other root's is over 3e-7. S's d × d
//! eigensolve is backward stable to d ε of its largest eigenvalue, so 1 / σ_k,
//! and with it the root's bar ȳ_r, is known to d ε / σ_k relatively
//! ([`conditioning`], from the solve's own U). A direction that moves c_r
//! meets that error at first order, so there the bar is the larger of 1e-7
//! and d ε / σ_k of the source's norm. No other direction reads ȳ_r's
//! thin part, and the gate's bar stays 1e-8
//! (`docs/measured/caspt2_gradient.md`).

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use common::caspt2_point::{
    Adjoint, Ask, DYNAMIC, EQUAL, Method, ONE_ROOT, On, Point, Reference, UNEQUAL, run,
};
use common::caspt2_stationarity::{Along, ci_direction, kappa};
use common::fd;
use common::nevpt2_water::{
    Bus, MovedTo, OwnRoot, QdMoved, QdMultipliers, QdTerms, SA_PC_FLOOR, SaPoint, Shape as _,
    Shared, TOLERANCE,
};
use common::pass::download_part;
use fb_ci::rdm::Parity;
use fb_ci::strings::DeviceStringSet;
use fb_core::dense::{jacobi, matmul};
use fb_core::error_handling::Result;
use fb_core::primitives::permuted;
use fb_core::stencil::FIRST_11;
use fb_core::testing::{fast_tests, max_abs_diff};
use fb_core_gpu::budget::{Budget, DeviceBuf, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, part};
use fb_core_gpu::flow::Held;
use fb_core_gpu::testing::upload_at;
use fb_mcscf::dynamic_response;
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::{Dynamic, rotating_pairs};
use fb_mrpt::caspt2::adjoint::{self, Ends, Functional, energy};
use fb_mrpt::caspt2::lagrangian::{Given, Lagrangian, RESPONSE, Root, Shape, Spans, Tenants};
use fb_mrpt::caspt2::{Shift, Solution, Solved as ClassSolved, Space};
use fb_mrpt::class::Class;
use fb_mrpt::nevpt2::lagrangian::{Adjoints, Point as At, Response, Solved};

use crate::caspt2_fixture::{numbers, state};
use crate::caspt2_point_device::raw;
use crate::common;
use crate::nevpt2_nac_antisymmetry_device::matrices;
use crate::nevpt2_reference::json;

const TEST: &str = "caspt2_root_lagrangian_device";
/// The step, and the seeds of κ and of root 0's CI direction, root s's `s`
/// past it.
const TAKEN: fd::Taken = fd::Taken {
    h: 0.003_906_25,
    seed: 0,
    directions: [72_620, 72_621],
};
/// L's derivative along a unit direction, of the source's norm.
const STATIONARY: f64 = 1e-7;
/// The control's derivative is at least this many bars.
const CONTROL: f64 = 100.0;
/// The guard on an energy, hartree, and on a multiplier's norm, relative.
const GUARD: [f64; 2] = [1e-7, 1e-6];
/// The point's active orbitals.
const ACTIVE: usize = 3;
/// A block of the gate.
const GATE: f64 = 1e-8;
/// E2 against `caspt2::state`'s, hartree, and at one root every bar and
/// multiplier against `Tenants::lagrangian`'s.
const SAME: f64 = 1e-10;
/// A gradient component against its reference, hartree/bohr.
const GRADIENT: f64 = 1e-6;
/// A gap of two roots of equal weights under the refusal's 1e-8 hartree.
const REFUSED: f64 = 5e-9;
/// A gradient's sum over the atoms.
const TRANSLATION: f64 = 1e-8;

/// The roots' own Lagrangians, all-electron and unshifted.
#[derive(Clone, Copy)]
struct Roots {
    /// The roots taken, in this order.
    roots: &'static [usize],
    /// Whether each leaves its adjoint for a gradient, and whether two
    /// roots brought within the refused gap are then asked for one.
    gradients: bool,
    /// The differences' step, under the generator.
    step: Option<f64>,
}

/// One root's results.
struct Got {
    root: usize,
    lagrangian: Lagrangian,
    zeta: Vec<f64>,
    /// ‖(b_o, b_c, b_Θ)‖.
    norm: f64,
    /// L, E_r + E2_r and the multipliers' norms, the guard's.
    value: [f64; 6],
    along: Differences,
}

/// What a run reports.
#[derive(Default)]
struct Report {
    got: Vec<Got>,
    /// The refusal of two roots [`REFUSED`] apart, where it is asked.
    refused: Option<String>,
    /// [`one_root`]'s, at one root alone.
    apart: Option<f64>,
}

/// The library's spans, the dynamic weights' and the test's buffers.
struct Laid {
    spans: Option<(Spans, dynamic_response::Spans)>,
    moved: QdMoved,
    walk: Walk,
    /// h̄, Λ and X.
    sums: [DeviceBuf<f64>; 3],
    frame: DeviceBuf<f64>,
    /// G, and the roots' z_o and z_c.
    dynamic: [DeviceBuf<f64>; 3],
}

/// What one forward E2 at a moved point takes.
struct Walk {
    f: Functional,
    arrays: DeviceBuf<f64>,
    scratch: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
}

impl Walk {
    /// E2 of `vector` at (h, B), `[h, b, vector]`.
    fn e2(
        &mut self,
        gpu: &GpuResources,
        [h, b, vectors]: [Part<'_, f64>; 3],
        [alpha, beta]: [&DeviceStringSet<'_>; 2],
    ) -> Result<f64> {
        let at = adjoint::Point {
            h,
            b,
            vectors,
            parity: Parity::None,
            alpha,
            beta,
        };
        let ends = Ends {
            host: &mut self.host,
            host_info: &mut self.host_info,
            scratch: &mut self.scratch,
            info: &mut self.info,
        };
        let (solution, _) = energy(gpu, &self.f, &at, &RESPONSE, &mut self.arrays, ends)?;
        Ok(solution.e2)
    }
}

/// A root's multipliers and frame, on the host.
struct Left {
    root: usize,
    frame: Vec<f64>,
    zc: Vec<f64>,
    z_o: Vec<f64>,
    z_c: Vec<f64>,
    theta: Vec<f64>,
    zeta: Vec<f64>,
}

impl Left {
    fn multipliers(&self) -> QdMultipliers<'_> {
        QdMultipliers {
            z_o: &self.z_o,
            z_c: &self.z_c,
            zc: &self.zc,
            theta: &self.theta,
            zeta: &self.zeta,
        }
    }

    /// The guard's: L, E_r + E2_r, and the multipliers' norms.
    fn guarded(&self, l: &QdTerms) -> [f64; 6] {
        [
            l.all()[0],
            l.energy(),
            norm(&self.z_o),
            norm(&self.z_c),
            norm(&self.zc),
            norm(&self.theta).hypot(norm(&self.zeta)),
        ]
    }

    /// What the derivative pass takes of `lagrangian`, the root's, whose
    /// sums `working` holds.
    fn adjoint(
        &self,
        held: &mut Held<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        working: &Working<'_, '_>,
        lagrangian: &Lagrangian,
    ) -> Result<Adjoint> {
        let (pairs, theta) = matrices(p.weights, &self.zeta, &self.theta);
        let mut down =
            |of: &DeviceBuf<f64>| download_part(held, p.staging, &part(of, 0, of.len()), of.len());
        Ok(Adjoint {
            mix: lagrangian.responded.mix.clone(),
            pairs: Some(pairs),
            z_o: self.z_o.clone(),
            z_c: self.z_c.clone(),
            theta,
            h_bar: down(&working.sums[0])?,
            lambda: down(&working.sums[1])?,
            x: down(&working.sums[2])?,
        })
    }
}

/// The point on the host: C, the roots side by side and B's rows.
pub(crate) struct Host {
    pub c: Vec<f64>,
    pub roots: Vec<f64>,
    pub b_rows: Vec<f64>,
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}

fn norm(x: &[f64]) -> f64 {
    dot(x, x).sqrt()
}

/// The roots' orbital gradients and Z-vectors into `onto` on gpu0, and Θ:
/// the dynamic weights' term.
pub(crate) fn roots_response<M: Method>(
    on: &On<'_, M>,
    held: &mut Held<'_>,
    p: &mut SaPoint<'_, '_, '_>,
    host: &Host,
    moved: &mut QdMoved,
    solves: &mut dynamic_response::Tenants<'_>,
    onto: &mut [DeviceBuf<f64>; 3],
) -> Result<Vec<f64>> {
    let n = p.weights.len();
    let mut gradients = Vec::new();
    for r in 0..n {
        let mut mix = vec![0.0; n];
        mix[r] = 1.0;
        let at = (&host.c[..], &host.roots[..]);
        let mix = (&mix[..], &[][..]);
        gradients.extend(moved.cas_gradient(
            on.shared,
            on.manager,
            held,
            p,
            &host.b_rows,
            at,
            mix,
        )?);
    }
    let [g, z_o, z_c] = onto;
    let end = p.staging.take().expect("the staging is home");
    *p.staging = Some(upload_at(held.gpu(0).stream(), &gradients, g, 0, end)?);
    let mut theta = vec![0.0; n * n * (n - 1) / 2];
    let given = (&*g, &p.diagonal[..]);
    solves.solve(held, p.relaxed, given, TOLERANCE, (z_o, z_c), &mut theta)?;
    Ok(theta)
}

/// The carved tenants, and the buffers a root's Lagrangian leaves h̄, Λ and
/// X, and R_r, in.
struct Working<'t, 'a> {
    tenants: Tenants<'a>,
    sums: &'t mut [DeviceBuf<f64>; 3],
    frame: &'t mut DeviceBuf<f64>,
}

/// Root `root`'s Lagrangian at `p` with the roots' `energies`, its sums in
/// `working`; `None` is [`Tenants::lagrangian`]'s, at one root.
fn solved(
    on: &On<'_, Roots>,
    held: &mut Held<'_>,
    p: &mut SaPoint<'_, '_, '_>,
    working: &mut Working<'_, '_>,
    root: Option<usize>,
    energies: &[f64],
    dynamic: Option<&Dynamic<'_>>,
) -> Result<(Left, Lagrangian)> {
    let s = on.shared;
    let (n, mm) = (p.weights.len(), s.water.n_mo.pow(2));
    let Working {
        tenants,
        sums,
        frame,
    } = working;
    let at = At {
        manager: on.manager,
        dims: &s.dims,
        basis: &s.basis,
        c: p.c,
        h_ao: p.h_ao,
        h_mo: p.h_mo,
        strings: p.sets,
        roots: p.roots,
        weights: p.weights,
        energies,
    };
    let given = Given {
        b: p.b_mo,
        parity: Parity::None,
        options: &RESPONSE,
    };
    let of = match root {
        Some(root) => {
            tenants.root_frame(held, &at, &given, root, *frame)?;
            Some(Root {
                given,
                root,
                frame: part(*frame, 0, mm),
            })
        }
        None => None,
    };
    let rotating = rotating_pairs(p.weights).filter(|&r| r).count();
    let mut left = Left {
        root: root.unwrap_or(0),
        frame: match &of {
            Some(of) => download_part(held, p.staging, &of.frame, mm)?,
            None => Vec::new(),
        },
        zc: vec![f64::NAN; mm],
        z_o: vec![f64::NAN; s.count()],
        z_c: vec![f64::NAN; n * s.dim()],
        theta: vec![f64::NAN; rotating],
        zeta: vec![f64::NAN; n * (n - 1) / 2],
    };
    let response = Response {
        relaxed: &mut *p.relaxed,
        diagonal: &p.diagonal,
        tolerance: TOLERANCE,
        dynamic,
        start: None,
        extra: None,
    };
    let [h_bar, lambda, x] = &mut **sums;
    let mut sums = Adjoints { h_bar, lambda, x };
    let mut solved = Solved {
        inactive: &mut left.zc,
        z_o: &mut left.z_o,
        z_c: &mut left.z_c,
        theta: &mut left.theta,
        zeta: &mut left.zeta,
    };
    let got = match &of {
        Some(of) => tenants.root_lagrangian(held, &at, of, response, &mut sums, &mut solved)?,
        None => tenants.lagrangian(held, &at, &given, response, &mut sums, &mut solved)?,
    };
    Ok((left, got))
}

/// How far the one root's own Lagrangian at `p` is from
/// [`Tenants::lagrangian`]'s: the largest difference of h̄, Λ and X, of Z
/// and z, and of z^c, turned back from the root's frame.
fn one_root(
    on: &On<'_, Roots>,
    held: &mut Held<'_>,
    p: &mut SaPoint<'_, '_, '_>,
    working: &mut Working<'_, '_>,
) -> Result<f64> {
    let m = on.shared.water.n_mo;
    let energies = p.energies.clone();
    let mut each = Vec::new();
    for root in [None, Some(0)] {
        let (mut left, got) = solved(on, held, p, working, root, &energies, None)?;
        if root.is_some() {
            let turned = matmul(&left.frame, &left.zc, m, m, m);
            left.zc = matmul(&turned, &permuted(&left.frame, &[m, m], &[1, 0]), m, m, m);
        }
        let sums = left.adjoint(held, p, working, &got)?;
        each.push([sums.h_bar, sums.lambda, sums.x, left.z_o, left.z_c, left.zc]);
    }
    Ok((each[0].iter().zip(&each[1]))
        .map(|(a, b)| max_abs_diff(a, b))
        .fold(0.0, f64::max))
}

/// What root 0's Lagrangian says with root 1 [`REFUSED`] above it, empty if
/// it is taken.
fn refusal(
    on: &On<'_, Roots>,
    held: &mut Held<'_>,
    p: &mut SaPoint<'_, '_, '_>,
    working: &mut Working<'_, '_>,
) -> String {
    let mut close = p.energies.clone();
    close[1] = close[0] + REFUSED;
    let asked = solved(on, held, p, working, Some(0), &close, None);
    asked.err().map_or_else(String::new, |e| e.to_string())
}

/// ‖(b_o, b_c, b_Θ)‖: `b_o`, the CAS gradient at the run's mix and ζ,
/// plus pack(A), b_c,s = Q ȳ_s, and b_Θ a rotating pair's τ_sr.
pub(crate) fn source_norm(
    weights: &[f64],
    roots: &[f64],
    pairs: &Pairs,
    mut b_o: Vec<f64>,
    a: &[f64],
    y: &[f64],
) -> f64 {
    let (n, m) = (weights.len(), pairs.nmo());
    let dim = roots.len() / n;
    let (root, bar) = (
        |r: usize| &roots[r * dim..(r + 1) * dim],
        |r: usize| &y[r * dim..(r + 1) * dim],
    );
    for q in 0..m {
        for p in q + 1..m {
            if let Some(at) = pairs.position(p, q) {
                b_o[at] += a[p + m * q];
            }
        }
    }
    let mut squares = dot(&b_o, &b_o);
    for r in 0..n {
        let mut b_c = bar(r).to_vec();
        for s in 0..n {
            let along = dot(root(s), bar(r));
            for (b, c) in b_c.iter_mut().zip(root(s)) {
                *b -= along * c;
            }
        }
        squares += dot(&b_c, &b_c);
    }
    let every = (0..n).flat_map(|r| (r + 1..n).map(move |s| (r, s)));
    for ((r, s), rotates) in every.zip(rotating_pairs(weights)) {
        if rotates {
            squares += (dot(root(s), bar(r)) - dot(root(r), bar(s))).powi(2);
        }
    }
    squares.sqrt()
}

/// L's evaluation at a moved point.
struct Moving<'m> {
    moved: &'m mut QdMoved,
    walk: &'m mut Walk,
}

/// L's terms at the point, the directions' names, the control's last at
/// dynamic weights, and, under the generator, L's terms at −5h to 5h along
/// each.
struct Differences {
    base: QdTerms,
    names: Vec<String>,
    stencil: Vec<Vec<[f64; 7]>>,
}

/// [`Differences`] at `left`'s multipliers, then the control's along the
/// orbitals at `control`'s.
fn differences(
    on: &On<'_, Roots>,
    held: &mut Held<'_>,
    p: &mut SaPoint<'_, '_, '_>,
    host: &Host,
    moving: Moving<'_>,
    left: &Left,
    control: Option<&Left>,
) -> Result<Differences> {
    let s = on.shared;
    let (n, m, dim) = (p.weights.len(), s.water.n_mo, s.dim());
    let sets = [p.sets.0, p.sets.1];
    let bus = Bus {
        shared: s,
        manager: on.manager,
    };
    let beta = s.extra.reference.beta;
    let dynamic = beta.map(DynamicWeights::new).transpose()?;
    let Moving { moved, walk } = moving;
    let mut terms = |held: &mut Held<'_>, c: &[f64], roots: &[f64], left: &Left| {
        let of = OwnRoot {
            root: left.root,
            frame: &left.frame,
            multipliers: left.multipliers(),
            dynamic,
        };
        let at = MovedTo {
            c,
            roots,
            b_rows: &host.b_rows,
        };
        moved.root_lagrangian(&bus, held, p, &at, &of, |gpu, at| walk.e2(gpu, at, sets))
    };
    let base = terms(held, &host.c, &host.roots, left)?;
    let orbitals = || Along::Orbitals(kappa(TAKEN.directions[0], m));
    let mut directions = vec![(orbitals(), left)];
    for r in 0..n {
        let seed = TAKEN.directions[1] + r as u64;
        directions.push((Along::Ci(r, ci_direction(s, seed, &host.roots, dim)), left));
    }
    let every = (0..n).flat_map(|r| (r + 1..n).map(move |s| (r, s)));
    directions.extend(every.map(|(r, s)| (Along::Pair(r, s), left)));
    let mut names: Vec<String> = directions.iter().map(|(along, _)| along.name()).collect();
    names.extend(dynamic.map(|_| orbitals().name()));
    directions.extend(control.map(|control| (orbitals(), control)));
    let mut stencil = Vec::new();
    if let Some(h) = s.extra.method.step {
        for (along, left) in &directions {
            let mut at = Vec::new();
            for &(o, _) in FIRST_11.points() {
                let (c, roots) = along.at(s, (&host.c, &host.roots), f64::from(o) * h);
                at.push(terms(held, &c, &roots, left)?.all());
            }
            stencil.push(at);
        }
    }
    Ok(Differences {
        base,
        names,
        stencil,
    })
}

impl Method for Roots {
    type Tenants = Laid;
    type Report = Report;

    fn lay_out(
        s: &Shared<Ask<Self>>,
        budget: &Budget<'_>,
        device: &mut Layout,
        pinned: &mut Layout,
    ) -> Result<Laid> {
        let f = Functional {
            space: Space {
                counts: s.functional().counts,
                frozen: 0,
            },
            shift: Shift::None,
        };
        let n = s.extra.reference.weights.len();
        let shape = Shape {
            alpha: &s.alpha,
            beta: &s.beta,
            dims: &s.dims,
            roots: n,
            width: s.dim(),
            turned: true,
            gate: true,
        };
        let (mm, dim, count) = (f.space.n_mo().pow(2), s.dim(), s.count());
        let spans = Spans::new(device, pinned, &f, &shape, |k| s.lwork(k))?;
        let roots = dynamic_response::Spans::new(device, pinned, count, n);
        let (scratch, host) = f.energy_scratch(dim, dim, |k| s.lwork(k))?;
        Ok(Laid {
            spans: Some((spans, roots)),
            moved: QdMoved::new(s, budget, n, SA_PC_FLOOR)?,
            walk: Walk {
                f,
                arrays: budget.device(0, f.arrays_len()),
                scratch: budget.device(0, scratch),
                info: budget.device::<i32>(0, 1),
                host: Some(budget.pinned(0, host)),
                host_info: Some(budget.pinned::<i32>(0, 1)),
            },
            sums: [mm, mm * s.dims.n_aux, mm].map(|len| budget.device(0, len)),
            frame: budget.device(0, mm),
            dynamic: [count * n, count * n, n * n * dim].map(|len| budget.device(0, len)),
        })
    }

    fn body(
        laid: &mut Laid,
        on: &On<'_, Self>,
        held: &mut Held<'_>,
        lease: &Lease<'_>,
        p: &mut SaPoint<'_, '_, '_>,
    ) -> Result<(Vec<Adjoint>, Self::Report)> {
        let s = on.shared;
        let (n, m, dim) = (p.weights.len(), s.water.n_mo, s.dim());
        let Laid {
            spans,
            moved,
            walk,
            sums,
            frame,
            dynamic: buffers,
        } = laid;
        let (spans, roots_spans) = spans.take().expect("laid out once");
        let mut working = Working {
            tenants: spans.carve(lease),
            sums,
            frame,
        };
        if n == 1 {
            let apart = Some(one_root(on, held, p, &mut working)?);
            return Ok((
                Vec::new(),
                Report {
                    apart,
                    ..Report::default()
                },
            ));
        }
        let mut solves = roots_spans.carve(lease);
        let host = Host {
            c: p.host_c.to_vec(),
            roots: download_part(held, p.staging, &p.roots, n * dim)?,
            b_rows: on.manager.b_whole()?.0,
        };
        let energies = p.energies.clone();
        let theta = match s.extra.reference.beta {
            Some(_) => roots_response(on, held, p, &host, moved, &mut solves, buffers)?,
            None => Vec::new(),
        };
        let [g, z_o, z_c] = &*buffers;
        let dynamic = match s.extra.reference.beta {
            Some(beta) => Some(Dynamic {
                weights: (DynamicWeights::new(beta)?, &energies),
                gradients: part(g, 0, g.len()),
                z: (part(z_o, 0, z_o.len()), part(z_c, 0, z_c.len()), &theta),
            }),
            None => None,
        };
        let pairs = Pairs::new(m, s.water.n_core, s.water.n_act)?;
        let (mut adjoints, mut got) = (Vec::new(), Vec::new());
        for &root in s.extra.method.roots {
            // The control's first, so the tenants end at the root's own.
            let control = match dynamic {
                Some(_) if s.extra.method.step.is_some() => {
                    Some(solved(on, held, p, &mut working, Some(root), &energies, None)?.0)
                }
                _ => None,
            };
            let (left, lagrangian) = solved(
                on,
                held,
                p,
                &mut working,
                Some(root),
                &energies,
                dynamic.as_ref(),
            )?;
            let a = download_part(held, p.staging, &working.tenants.a(), m * m)?;
            let y = download_part(held, p.staging, &working.tenants.y(), n * dim)?;
            if s.extra.method.gradients {
                adjoints.push(left.adjoint(held, p, &working, &lagrangian)?);
            }
            let mix = (&lagrangian.responded.mix[..], &left.zeta[..]);
            let at = (&host.c[..], &host.roots[..]);
            let b_o = moved.cas_gradient(s, on.manager, held, p, &host.b_rows, at, mix)?;
            let norm_b = source_norm(p.weights, &host.roots, &pairs, b_o, &a, &y);
            let moving = Moving {
                moved: &mut *moved,
                walk: &mut *walk,
            };
            let l = differences(on, held, p, &host, moving, &left, control.as_ref())?;
            println!("root {root}: L's terms {:?}", l.base.all());
            got.push(Got {
                root,
                norm: norm_b,
                value: left.guarded(&l.base),
                lagrangian,
                zeta: left.zeta,
                along: l,
            });
        }
        let refused = match s.extra.method.gradients {
            true => Some(refusal(on, held, p, &mut working)),
            false => None,
        };
        Ok((
            adjoints,
            Report {
                got,
                refused,
                apart: None,
            },
        ))
    }
}

/// The bars of each root's own at `reference`, the stored differences
/// under `key` and its root; its gradients.
fn holds(key: &str, reference: &'static Reference, method: Roots) -> Vec<Vec<f64>> {
    let started = std::time::Instant::now();
    let (gradients, report) = run(reference, method);
    let Report { got, refused, .. } = report;
    let took = started.elapsed().as_secs_f64();
    println!("{key}: {} roots in {took:.2} s", got.len());
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let shift = (Shift::None, 0.0);
    let mut point = raw(Point::of(reference), 0);
    let dim = point.ci.len() / point.energies.len();
    point.ci = (got.iter())
        .flat_map(|g| &point.ci[g.root * dim..][..dim])
        .copied()
        .collect();
    point.energies = got.iter().map(|g| point.energies[g.root]).collect();
    let energies = state(&gpu, &point, shift, RESPONSE.tolerance).unwrap();
    for (g, own) in got.iter().zip(&energies) {
        let key = format!("{key}_root{}", g.root);
        let (solution, answer) = (&g.lagrangian.solution, &g.lagrangian.responded);
        println!(
            "{key}: residuals {:.1e}, {:.1e} and {:.1e} in {} products; the gate {:?}; dropped {:?}",
            solution.residual,
            g.lagrangian.reversed.multipliers.residual,
            answer.residual,
            answer.products,
            answer.asymmetry,
            g.lagrangian.reversed.dropped,
        );
        println!(
            "{key}: mix {:?}, u {:?}, ζ {:?}, ‖b‖ {:.3e}",
            answer.mix, answer.u, g.zeta, g.norm
        );
        assert!(
            answer.residual <= TOLERANCE,
            "{key}: the Z-vector is at {:e}",
            answer.residual
        );
        assert!(
            answer.asymmetry.iter().all(|a| *a <= GATE),
            "{key}: the gate {:?}",
            answer.asymmetry
        );
        assert!(
            answer.q.iter().all(|q| *q == 0.0),
            "{key}: the functional reads no weight, so q is zero: {:?}",
            answer.q
        );
        let miss = (solution.e2 - own.e2).abs();
        println!("{key}: E2 {:.10}, {miss:.1e} off the state's", solution.e2);
        assert!(miss <= SAME, "{key}: E2 is {miss:e} off the state's");
        stationary(&key, reference, g);
    }
    if let Some(message) = refused {
        assert!(
            message.contains("roots 0 and 1"),
            "two roots {REFUSED:e} apart are refused by name: {message:?}"
        );
    }
    gradients
}

/// The most d ε / σ_k of `solution`'s classes (the module's "The thin
/// root"): σ_k a class's least kept eigenvalue over its largest, the
/// eigenvalues of `UᵀU = Wᵀ σ⁻¹ W` inverted.
fn conditioning(solution: &Solution, n: usize) -> f64 {
    let of = |c: &ClassSolved| {
        let d = match c.class {
            Class::Sijrs => return 0.0,
            Class::Sijr | Class::Srsi => n,
            Class::Srs | Class::Sij => n * n,
            Class::Sir => 2 * n * n,
            Class::Sr | Class::Si => n * n * n,
        };
        let m = c.u.len() / d;
        let mut gram = matmul(&permuted(&c.u, &[d, m], &[1, 0]), &c.u, m, d, m);
        jacobi(&mut gram, &mut vec![0.0; m * m], m);
        let inverse = gram.iter().step_by(m + 1);
        let (least, most) =
            inverse.fold((f64::INFINITY, 0.0_f64), |(l, u), &x| (l.min(x), u.max(x)));
        d as f64 * f64::EPSILON * most / least
    };
    solution.classes.iter().map(of).fold(0.0, f64::max)
}

/// The stored differences of `g`'s L under its guard (the module's doc).
fn stationary(key: &str, reference: &Reference, g: &Got) {
    let stored = fd::read(TEST, &TAKEN, key);
    let relative = conditioning(&g.lagrangian.solution, ACTIVE);
    let solved = relative * norm(&g.value[2..]);
    let bars: Vec<f64> = (g.value.iter().enumerate())
        .map(|(k, v)| {
            if k < 2 {
                GUARD[0]
            } else {
                solved.max(GUARD[1] * v)
            }
        })
        .collect();
    let moved = fd::guard_each(TEST, &stored, &g.value, &bars);
    println!("{key}: the guard {:?} moved by {moved:.1e}", g.value);
    assert_eq!(
        stored.difference.len(),
        g.along.names.len(),
        "{key}: directions"
    );
    let n = g.lagrangian.responded.mix.len();
    let bar = STATIONARY * g.norm;
    let thin = relative.max(STATIONARY) * g.norm;
    println!("{key}: d ε / σ_k {relative:.1e}");
    let every = (0..n).flat_map(|r| (r + 1..n).map(move |s| [r, s]));
    let turned = (0..n).map(|r| [r, r]).chain(every);
    // The orbitals, then each root's CI and each pair: whether c_r moves.
    let own: Vec<bool> = std::iter::once(false)
        .chain(turned.map(|of| of.contains(&g.root)))
        .collect();
    let tested = g.along.names.len() - usize::from(reference.beta.is_some());
    for (k, (name, diff)) in g.along.names.iter().zip(&stored.difference).enumerate() {
        let off = diff[0].abs();
        let bar = if k < tested && own[k] { thin } else { bar };
        println!(
            "{key}: dL along {name} {off:.3e} (bar {bar:.3e}); terms {:?}",
            &diff[1..]
        );
        if k < tested {
            assert!(
                off <= bar,
                "{key}: L moves along {name} by {off:.3e}, past {bar:.3e}"
            );
        } else {
            assert!(
                off >= CONTROL * bar,
                "{key}: without u, L moves along {name} by {off:.3e} alone"
            );
        }
    }
}

/// The equal-weight roots' gradients against the energies' differences.
fn equal(roots: &'static [usize]) {
    let method = Roots {
        roots,
        gradients: true,
        step: None,
    };
    let gradients = holds("equal", &EQUAL, method);
    let doc = &json("caspt2_gradient/h2co_skew_ccpvdz_sa3.json")["methods"]["ss"];
    for (&root, gradient) in roots.iter().zip(&gradients) {
        let want = numbers(&doc["gradient"][root]);
        let bars = numbers(&doc["error_estimate"][root]);
        assert_eq!(gradient.len(), want.len(), "root {root}: a component each");
        let miss = max_abs_diff(gradient, &want);
        println!("root {root}: the gradient is at most {miss:.1e} off the differences");
        for (k, ((got, want), bar)) in gradient.iter().zip(&want).zip(&bars).enumerate() {
            let off = (got - want).abs();
            assert!(
                off <= GRADIENT.max(2.0 * bar),
                "root {root}: component {k} is {got}, {off:e} off the difference {want}"
            );
        }
        for axis in 0..3 {
            let sum: f64 = gradient.iter().skip(axis).step_by(3).sum();
            assert!(
                sum.abs() <= TRANSLATION,
                "root {root}: axis {axis} sums to {sum:e}"
            );
        }
    }
}

/// The Lagrangians of `roots`, no gradient.
const fn only(roots: &'static [usize], step: Option<f64>) -> Roots {
    Roots {
        roots,
        gradients: false,
        step,
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_root_of_equal_weights_passes_the_gate_and_gives_its_gradient() {
    equal(&[0]);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_other_roots_of_equal_weights_pass_the_gate_and_give_their_gradients() {
    if fast_tests() {
        println!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    equal(&[1, 2]);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_root_of_unequal_weights_passes_the_gate_and_is_stationary() {
    holds("unequal", &UNEQUAL, only(&[0], None));
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_root_of_dynamic_weights_passes_the_gate_and_is_stationary() {
    holds("dynamic", &DYNAMIC, only(&[0], None));
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn root_1_of_unequal_and_dynamic_weights_passes_the_gate_and_is_stationary() {
    if fast_tests() {
        println!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    holds("unequal", &UNEQUAL, only(&[1], None));
    holds("dynamic", &DYNAMIC, only(&[1], None));
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn root_2_of_unequal_and_dynamic_weights_passes_the_gate_and_is_stationary() {
    if fast_tests() {
        println!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    holds("unequal", &UNEQUAL, only(&[2], None));
    holds("dynamic", &DYNAMIC, only(&[2], None));
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_one_root_it_is_the_one_root_lagrangian() {
    let apart = run(&ONE_ROOT, only(&[0], None)).1.apart.expect("one root");
    println!("one root: at most {apart:.1e} apart");
    assert!(apart <= SAME, "the two Lagrangians are {apart:e} apart");
}

/// The generator: L's terms at ±h to ±5h along each direction, their
/// eleven-point differences, and the guard's values.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let h = TAKEN.h;
    let mut cases = BTreeMap::new();
    let every: [(_, _, &[usize]); 3] = [
        ("equal", &EQUAL, &[0, 1, 2]),
        ("unequal", &UNEQUAL, &[0, 1, 2]),
        ("dynamic", &DYNAMIC, &[0, 1, 2]),
    ];
    for (key, reference, roots) in every {
        let started = std::time::Instant::now();
        let (_, report) = run(reference, only(roots, Some(h)));
        println!("{key}: {:.1} s", started.elapsed().as_secs_f64());
        for g in report.got {
            let difference: Vec<Vec<f64>> = (g.along.stencil.iter())
                .map(|e| {
                    let mut at = e.iter();
                    FIRST_11.accumulate(h, |_| at.next().expect("a point each"))
                })
                .collect();
            for (name, diff) in g.along.names.iter().zip(&difference) {
                println!(
                    "{key} root {}: {name} {:.3e} of {:.3e}",
                    g.root, diff[0], g.norm
                );
            }
            cases.insert(
                format!("{key}_root{}", g.root),
                fd::Case {
                    value: g.value.to_vec(),
                    difference,
                },
            );
        }
    }
    fd::write(TEST, &TAKEN, &cases);
}

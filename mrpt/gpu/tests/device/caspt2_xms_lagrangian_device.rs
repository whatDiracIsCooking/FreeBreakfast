//! `fb_mrpt::caspt2::lagrangian`'s Lagrangian of XMS-CASPT2's E\[W\] on
//! GPU 0 (tier 4; `docs/caspt2_gradient.md`, "XMS", "The bars"), at
//! `common::caspt2_point`'s state averages of fixed weights, the real shift
//! of 0.2, every W over one forward's arrays: the skew water cation's
//! doublets, CAS(5,4), STO-3G, at equal weights, and the skew H₂CO's SA-3,
//! CAS(4,3), cc-pVDZ, at equal and at unequal ones.
//!
//! - **H_eff's eigenvalues are `caspt2::multistate`'s** at the same (h, B,
//!   c), within 1e-10 hartree.
//! - **The gate and the Z-vector**, at a state's W and a coupling's: the six
//!   blocks of A^L at most 1e-8 and the solve's unreduced residual at most
//!   `water::TOLERANCE`, a coupling's times its gap (`nac::Pair`); the
//!   amplitudes' multipliers at `RESPONSE`'s 1e-10.
//! - **At equal weights τ is zero** at either W: max |τ_sr|, of the
//!   largest |ȳ| element, at most `water::SA_POINT_TOL_GRAD`, 1e-11, the
//!   CASSCF's own stop.
//! - **A state's nuclear gradient is the energy's**, on the H₂CO
//!   (`caspt2_gradient/h2co_skew_ccpvdz_sa3*.json`, `xms_shift`): within the
//!   larger of 1e-6 hartree/bohr and twice the reference's error estimate,
//!   the sum over the atoms under 1e-8.
//! - **The multipliers are linear in W**: the ones at a state's W plus a
//!   coupling's, of trace 1 and no state's, are the two's sum within 1e-10
//!   of their norm. Three solves at 1e-10 each may be that far apart, so
//!   these stop at 1e-12 and 1e-11.
//!
//! **The thin root.** Root 1 of the H₂CO keeps a metric mode near 1e-8 of
//! its class's largest (`caspt2_root_lagrangian_device.rs`), whose rounding
//! moves the gate's active block across its 1e-8 at state 1's W at the
//! unequal weights and at the coupling of states 1 and 2 at the equal ones
//! (`docs/measured/caspt2_gradient.md`). The first is held by its gradient,
//! the gate off, and the second in `caspt2_coupling_device.rs`.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use common::caspt2_point::{
    Adjoint, Ask, DOUBLET, EQUAL, Method, On, Reference, SHIFT, UNEQUAL, run,
};
use common::nevpt2_water::{
    QdMoved, SA_PC_FLOOR, SA_POINT_TOL_GRAD, SaPoint, Shape as _, Shared, TOLERANCE,
};
use common::pass::download_part;
use fb_ci::rdm::Parity;
use fb_core::error_handling::{ErrorKind, Result};
use fb_core::testing::{fast_tests, max_abs_diff};
use fb_core_gpu::budget::{Budget, DeviceBuf, Layout, Lease};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part};
use fb_core_gpu::flow::Held;
use fb_mcscf::dynamic_response;
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::{Dynamic, rotating_pairs};
use fb_mrpt::caspt2::adjoint::{Functional, XmsEnergy};
use fb_mrpt::caspt2::lagrangian::{
    self, Given, Multistate, MultistateLagrangian, RESPONSE, Shape, Spans, Tenants,
};
use fb_mrpt::caspt2::nac::pair;
use fb_mrpt::caspt2::{Options, Shift, Space};
use fb_mrpt::nevpt2::lagrangian::{Adjoints, Point as At, Response, Solved};

use crate::caspt2_fixture::{Raw, numbers};
use crate::caspt2_multistate_device::run_at;
use crate::caspt2_root_lagrangian_device::{Host, roots_response, source_norm};
use crate::caspt2_sigma_ta_device::norm;
use crate::common;
use crate::nevpt2_nac_antisymmetry_device::matrices;
use crate::nevpt2_reference::json;

/// The references at equal weights, and at (0.5, 0.3, 0.2).
const THIRDS: &str = "h2co_skew_ccpvdz_sa3";
const W532: &str = "h2co_skew_ccpvdz_sa3_w532";
/// A block of the gate.
const GATE: f64 = 1e-8;
/// max |τ| at equal weights, of the largest |ȳ| element.
const TAU: f64 = SA_POINT_TOL_GRAD;
/// An eigenvalue against `caspt2::multistate`'s, hartree.
const SAME: f64 = 1e-10;
/// The multipliers at a sum of W's against their sum, of their norm.
const LINEAR: f64 = 1e-10;
/// A gradient component against its reference, hartree/bohr.
const GRADIENT: f64 = 1e-6;
/// A gradient's sum over the atoms.
const TRANSLATION: f64 = 1e-8;

/// [`gated`]'s for [`is_the_sum`], each solve's residual too small
/// for [`LINEAR`] to see (the module's doc).
pub(crate) const fn tight(at: &'static [Of]) -> Xms {
    Xms {
        stops: [0.01 * RESPONSE.tolerance, 0.1 * TOLERANCE],
        ..gated(at)
    }
}

/// A W over the rotated states.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Of {
    State(usize),
    Coupling(usize, usize),
    /// State p's and the coupling's of p and q, in one.
    Both(usize, usize),
}

impl Of {
    /// It, over `energy`'s rotated states.
    pub(crate) fn w(self, energy: &XmsEnergy) -> Vec<f64> {
        let heff = &energy.heff;
        match self {
            Self::State(k) => lagrangian::state(heff, k).unwrap().0,
            Self::Coupling(p, q) => pair(heff, p, q).unwrap().w,
            Self::Both(p, q) => (Self::State(p).w(energy).iter())
                .zip(Self::Coupling(p, q).w(energy))
                .map(|(a, b)| a + b)
                .collect(),
        }
    }

    /// The Z-vector's tolerance at a state's `tolerance`.
    fn tolerance(self, energy: &XmsEnergy, tolerance: f64) -> f64 {
        match self {
            Self::Coupling(p, q) => pair(&energy.heff, p, q).unwrap().tolerance(tolerance),
            _ => tolerance,
        }
    }
}

/// E\[W\]'s Lagrangian at each W, all-electron at the real shift.
#[derive(Clone, Copy)]
pub(crate) struct Xms {
    pub at: &'static [Of],
    /// The β of the W′ each W is taken at in turn; `None`, fixed weights.
    pub betas: &'static [Option<f64>],
    /// Whether the gate runs.
    pub gate: bool,
    /// Whether [`Got::norm`] is taken.
    pub source: bool,
    /// Where the amplitudes' solves and the Z-vector's stop.
    pub stops: [f64; 2],
}

/// Every W of a list through the gate, at the solves' own stops.
pub(crate) const fn gated(at: &'static [Of]) -> Xms {
    Xms {
        at,
        betas: &[None],
        gate: true,
        source: false,
        stops: [RESPONSE.tolerance, TOLERANCE],
    }
}

/// The library's spans, the dynamic weights' and the test's buffers.
pub(crate) struct Laid {
    spans: Option<(Spans, dynamic_response::Spans)>,
    moved: QdMoved,
    /// h̄, Λ and X.
    sums: [DeviceBuf<f64>; 3],
    /// G, and the roots' z_o and z_c.
    dynamic: [DeviceBuf<f64>; 3],
}

/// The results at one W and one β, in the order of the W's.
pub(crate) struct Got {
    pub lagrangian: MultistateLagrangian,
    /// z^c, Z, z, Θ and ζ.
    pub multipliers: [Vec<f64>; 5],
    /// The Z-vector's.
    pub tolerance: f64,
    /// ‖(b_o, b_c, b_Θ)‖, where it is asked for.
    pub norm: Option<f64>,
}

/// What a run reports.
pub(crate) struct Report {
    pub energies: Vec<f64>,
    /// H_eff's eigenvectors, a row a rotated state.
    pub vectors: Vec<f64>,
    /// The point as the bodies' reference, and V_nn.
    pub raw: Raw,
    pub weights: Vec<f64>,
    e_nuc: f64,
    pub got: Vec<Got>,
    /// The kind of error a W of trace 2 is refused with.
    refused: Option<ErrorKind>,
}

impl Method for Xms {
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
            shift: Shift::Real(SHIFT),
        };
        let n = s.extra.reference.weights.len();
        let shape = Shape {
            alpha: &s.alpha,
            beta: &s.beta,
            dims: &s.dims,
            roots: n,
            width: s.dim(),
            turned: false,
            gate: s.extra.method.gate,
        };
        let (mm, count) = (f.space.n_mo().pow(2), s.count());
        let spans = Spans::xms(device, pinned, &f, &shape, |k| s.lwork(k))?;
        let roots = dynamic_response::Spans::new(device, pinned, count, n);
        Ok(Laid {
            spans: Some((spans, roots)),
            moved: QdMoved::new(s, budget, n, SA_PC_FLOOR)?,
            sums: [mm, mm * s.dims.n_aux, mm].map(|len| budget.device(0, len)),
            dynamic: [count * n, count * n, n * n * s.dim()].map(|len| budget.device(0, len)),
        })
    }

    fn body(
        laid: &mut Laid,
        on: &On<'_, Self>,
        held: &mut Held<'_>,
        lease: &Lease<'_>,
        p: &mut SaPoint<'_, '_, '_>,
    ) -> Result<(Vec<Adjoint>, Report)> {
        let s = on.shared;
        let Laid {
            spans,
            moved,
            sums,
            dynamic: buffers,
        } = laid;
        let (spans, roots) = spans.take().expect("laid out once");
        let mut tenants = spans.carve(lease);
        let options = Options {
            tolerance: s.extra.method.stops[0],
            ..RESPONSE
        };
        let given = Given {
            b: p.b_mo,
            parity: Parity::None,
            options: &options,
        };
        let energies = p.energies.clone();
        let energy = tenants.xms_forward(held, &at(on, p, &energies), &given)?;
        let host = Host {
            c: p.host_c.to_vec(),
            roots: download_part(held, p.staging, &p.roots, p.weights.len() * s.dim())?,
            b_rows: on.manager.b_whole()?.0,
        };
        let theta = match s.extra.method.betas.iter().flatten().next() {
            Some(_) => {
                let mut solves = roots.carve(lease);
                roots_response(on, held, p, &host, moved, &mut solves, buffers)?
            }
            None => Vec::new(),
        };
        let [g, z_o, z_c] = &*buffers;
        let at_beta = |beta: f64| -> Result<Dynamic<'_>> {
            Ok(Dynamic {
                weights: (DynamicWeights::new(beta)?, &energies),
                gradients: part(g, 0, g.len()),
                z: (part(z_o, 0, z_o.len()), part(z_c, 0, z_c.len()), &theta),
            })
        };
        let mut working = Working {
            tenants,
            sums,
            moved,
        };
        let mut adjoints = Vec::new();
        let mut got = Vec::new();
        for of in s.extra.method.at {
            let w = of.w(&energy);
            let tolerance = of.tolerance(&energy, s.extra.method.stops[1]);
            let of = Multistate {
                given,
                energy: &energy,
                w: &w,
            };
            for &beta in s.extra.method.betas {
                let dynamic = beta.map(at_beta).transpose()?;
                let dynamic = dynamic.as_ref();
                let (adjoint, mut one) =
                    solved(on, held, p, &mut working, &of, dynamic, tolerance)?;
                if s.extra.method.source {
                    one.norm = Some(source(on, held, p, &host, &mut working, &one)?);
                }
                adjoints.push(adjoint);
                got.push(one);
            }
        }
        let twice: Vec<f64> = Of::State(0).w(&energy).iter().map(|w| 2.0 * w).collect();
        let of = Multistate {
            given,
            energy: &energy,
            w: &twice,
        };
        let refused = solved(on, held, p, &mut working, &of, None, TOLERANCE).err();
        let raw = Raw {
            space: Space {
                counts: s.functional().counts,
                frozen: 0,
            },
            h: p.host_h.to_vec(),
            b: p.host_b.to_vec(),
            ci: host.roots,
            energies: p.energies.clone(),
            electrons: s.water.electrons,
            ras: None,
        };
        let report = Report {
            energies: energy.heff.energies,
            vectors: energy.heff.vectors,
            raw,
            weights: p.weights.to_vec(),
            e_nuc: s.water.e_nuc,
            got,
            refused: refused.map(|e| e.kind),
        };
        Ok((adjoints, report))
    }
}

/// `p`, its roots at `energies`, as the Lagrangian takes it.
fn at<'p>(on: &On<'p, Xms>, p: &SaPoint<'p, '_, '_>, energies: &'p [f64]) -> At<'p> {
    At {
        manager: on.manager,
        dims: &on.shared.dims,
        basis: &on.shared.basis,
        c: p.c,
        h_ao: p.h_ao,
        h_mo: p.h_mo,
        strings: p.sets,
        roots: p.roots,
        weights: p.weights,
        energies,
    }
}

/// The carved tenants, and the buffers and the CASSCF's terms beside them.
struct Working<'t, 'a> {
    tenants: Tenants<'a>,
    sums: &'t mut [DeviceBuf<f64>; 3],
    moved: &'t mut QdMoved,
}

/// ‖(b_o, b_c, b_Θ)‖ of the Lagrangian `got` the tenants stand at.
fn source(
    on: &On<'_, Xms>,
    held: &mut Held<'_>,
    p: &mut SaPoint<'_, '_, '_>,
    host: &Host,
    working: &mut Working<'_, '_>,
    got: &Got,
) -> Result<f64> {
    let Working { tenants, moved, .. } = working;
    let (s, n) = (on.shared, p.weights.len());
    let (w, zeta) = (&s.water, &got.multipliers[4]);
    let a = download_part(held, p.staging, &tenants.a(), w.n_mo.pow(2))?;
    let y = download_part(held, p.staging, &tenants.y(), n * s.dim())?;
    let mut of = |mix: &[f64], zeta: &[f64]| {
        let at = (&host.c[..], &host.roots[..]);
        moved.cas_gradient(s, on.manager, held, p, &host.b_rows, at, (mix, zeta))
    };
    let mut b_o = of(&got.lagrangian.responded.mix, zeta)?;
    // The core's own gradient, which that takes once, is at ω here.
    if got.lagrangian.omega == 0.0 {
        let core = of(&vec![0.0; n], &[])?;
        b_o.iter_mut().zip(core).for_each(|(b, core)| *b -= core);
    }
    let pairs = Pairs::new(w.n_mo, w.n_core, w.n_act)?;
    Ok(source_norm(p.weights, &host.roots, &pairs, b_o, &a, &y))
}

/// `of`'s Lagrangian at `p`, its Z-vector to `tolerance`, and what the
/// derivative pass takes of it.
fn solved(
    on: &On<'_, Xms>,
    held: &mut Held<'_>,
    p: &mut SaPoint<'_, '_, '_>,
    working: &mut Working<'_, '_>,
    of: &Multistate<'_>,
    dynamic: Option<&Dynamic<'_>>,
    tolerance: f64,
) -> Result<(Adjoint, Got)> {
    let s = on.shared;
    let n = p.weights.len();
    let rotating = rotating_pairs(p.weights).filter(|&r| r).count();
    let mut multipliers = [
        s.water.n_mo.pow(2),
        s.count(),
        n * s.dim(),
        rotating,
        n * (n - 1) / 2,
    ]
    .map(|len| vec![f64::NAN; len]);
    let Working { tenants, sums, .. } = working;
    let [h_bar, lambda, x] = &mut **sums;
    let energies = p.energies.clone();
    let point = at(on, p, &energies);
    let response = Response {
        relaxed: &mut *p.relaxed,
        diagonal: &p.diagonal,
        tolerance,
        dynamic,
        start: None,
        extra: None,
    };
    let [inactive, z_o, z_c, theta, zeta] = &mut multipliers;
    let lagrangian = tenants.xms_lagrangian(
        held,
        &point,
        of,
        response,
        &mut Adjoints {
            h_bar: &mut *h_bar,
            lambda: &mut *lambda,
            x: &mut *x,
        },
        &mut Solved {
            inactive,
            z_o,
            z_c,
            theta,
            zeta,
        },
    )?;
    let (pairs, full) = matrices(p.weights, zeta, theta);
    let mut down =
        |of: &DeviceBuf<f64>| download_part(held, p.staging, &part(of, 0, of.len()), of.len());
    let adjoint = Adjoint {
        mix: lagrangian.responded.mix.clone(),
        pairs: Some(pairs),
        z_o: z_o.clone(),
        z_c: z_c.clone(),
        theta: full,
        h_bar: down(h_bar)?,
        lambda: down(lambda)?,
        x: down(x)?,
    };
    let got = Got {
        lagrangian,
        multipliers,
        tolerance,
        norm: None,
    };
    Ok((adjoint, got))
}

/// The solves' residuals, the gate and, at equal weights, τ of `got`.
pub(crate) fn holds(what: &str, got: &Got, equal: bool) {
    let (l, answer) = (&got.lagrangian, &got.lagrangian.responded);
    println!(
        "{what}: max |z^c| {:.3e} over a gap of {:.3}, Φ {:.3e}, V {:.6?}, ζ {:.6?}, Θ {:.6?}",
        l.inactive.multipliers.max_z,
        l.inactive.multipliers.min_gap,
        l.inactive.phi,
        l.v,
        got.multipliers[4],
        got.multipliers[3],
    );
    println!(
        "{what}: residual {:.1e} of {:.1e} in {} products; the gate {:?}; τ {:.1e}; ‖b‖ {:?}",
        answer.residual, got.tolerance, answer.products, answer.asymmetry, answer.tau, got.norm
    );
    for state in &l.reversed {
        let residual = state.multipliers.residual;
        assert!(
            residual <= RESPONSE.tolerance,
            "{what}: λ is at {residual:e}"
        );
    }
    assert!(
        answer.residual <= got.tolerance,
        "{what}: the Z-vector is at {:e}",
        answer.residual
    );
    assert!(
        answer.asymmetry.iter().all(|a| *a <= GATE),
        "{what}: the gate {:?}",
        answer.asymmetry
    );
    assert!(
        !equal || answer.tau <= TAU,
        "{what}: τ is {:e} of the largest |ȳ|",
        answer.tau
    );
}

/// State `k`'s `gradient` against `document`'s.
fn is_the_energys(document: &str, k: usize, gradient: &[f64]) {
    let doc = &json(&format!("caspt2_gradient/{document}.json"))["methods"]["xms_shift"];
    let want = numbers(&doc["gradient"][k]);
    let bars = numbers(&doc["error_estimate"][k]);
    assert_eq!(gradient.len(), want.len(), "state {k}: a component each");
    let miss = max_abs_diff(gradient, &want);
    println!("state {k}: the gradient is at most {miss:.1e} off the differences");
    for (at, ((got, want), bar)) in gradient.iter().zip(&want).zip(&bars).enumerate() {
        let off = (got - want).abs();
        assert!(
            off <= GRADIENT.max(2.0 * bar),
            "state {k}: component {at} is {got}, {off:e} off the difference {want}"
        );
    }
    for axis in 0..3 {
        let sum: f64 = gradient.iter().skip(axis).step_by(3).sum();
        assert!(
            sum.abs() <= TRANSLATION,
            "state {k}: axis {axis} sums to {sum:e}"
        );
    }
}

/// `method`'s Lagrangians at `reference` against the module's bars on each,
/// the gradients of the states against `document`'s where there is one.
fn at_each(reference: &'static Reference, document: Option<&str>, method: Xms) -> Report {
    let started = std::time::Instant::now();
    let (gradients, report) = run(reference, method);
    let name = reference.name;
    println!(
        "{name}: {} Lagrangians and gradients in {:.2} s",
        method.at.len(),
        started.elapsed().as_secs_f64()
    );
    assert_eq!(report.refused, Some(ErrorKind::InvalidConfig), "tr W = 2");
    let equal = rotating_pairs(&report.weights).all(|rotates| !rotates);
    for ((of, got), gradient) in method.at.iter().zip(&report.got).zip(&gradients) {
        holds(&format!("{name} {of:?}"), got, equal);
        if let (Of::State(k), Some(document)) = (of, document) {
            is_the_energys(document, *k, gradient);
        }
    }
    report
}

/// `report`'s eigenvalues against `caspt2::multistate`'s at its point.
fn eigenvalues_are_the_steps(report: &Report) {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let form = (&report.weights[..], None);
    let want = run_at(&gpu, &report.raw, form, (Shift::Real(SHIFT), 0.0));
    let total: Vec<f64> = report.energies.iter().map(|e| e + report.e_nuc).collect();
    let miss = max_abs_diff(&total, &want.heff.energies);
    println!("H_eff is {miss:.1e} off the step's");
    assert!(miss <= SAME, "H_eff's eigenvalues are {miss:e} off");
}

/// The multipliers at the third of `got` against the sum of the first two.
fn is_the_sum(got: &[Got]) {
    let [one, two, both, ..] = got else {
        panic!("a state's W, a coupling's and both");
    };
    let all = |of: &Got| of.multipliers.concat();
    let (one, two, both) = (all(one), all(two), all(both));
    let off: Vec<f64> = (both.iter().zip(&one).zip(&two))
        .map(|((s, a), b)| s - a - b)
        .collect();
    let miss = norm(&off) / norm(&both);
    println!("the multipliers at the sum are {miss:.1e} off the sum");
    assert!(miss <= LINEAR, "the multipliers are {miss:e} off linear");
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_doublets_state_and_coupling_pass_the_gate_and_are_linear_in_w() {
    let report = at_each(
        &DOUBLET,
        None,
        tight(&[Of::State(1), Of::Coupling(1, 2), Of::Both(1, 2)]),
    );
    is_the_sum(&report.got);
    eigenvalues_are_the_steps(&report);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_state_of_equal_weights_passes_the_gate_and_gives_its_gradient() {
    if fast_tests() {
        return;
    }
    let every = &[
        Of::State(0),
        Of::State(1),
        Of::State(2),
        Of::Coupling(0, 1),
        Of::Coupling(0, 2),
    ];
    let report = at_each(&EQUAL, Some(THIRDS), gated(every));
    eigenvalues_are_the_steps(&report);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn states_0_and_2_of_unequal_weights_pass_the_gate_and_give_their_gradients() {
    if fast_tests() {
        return;
    }
    let report = at_each(
        &UNEQUAL,
        Some(W532),
        tight(&[
            Of::State(0),
            Of::Coupling(0, 2),
            Of::Both(0, 2),
            Of::State(2),
        ]),
    );
    is_the_sum(&report.got);
    eigenvalues_are_the_steps(&report);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_thin_state_of_unequal_weights_gives_its_gradient() {
    if fast_tests() {
        return;
    }
    let ungated = Xms {
        gate: false,
        ..gated(&[Of::State(1)])
    };
    at_each(&UNEQUAL, Some(W532), ungated);
}

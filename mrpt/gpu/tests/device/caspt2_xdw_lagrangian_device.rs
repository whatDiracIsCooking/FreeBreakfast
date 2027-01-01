//! `fb_mrpt::caspt2::lagrangian`'s Lagrangian of XDW- and RMS-CASPT2's
//! E\[W\] on GPU 0 (tier 4; `docs/caspt2_gradient.md`, "XDW and RMS", "The
//! bars"), at fixed weights, the real shift of 0.2, ζ = 50 and ∞, every W of
//! a form over one forward's arrays: the skew water cation's doublets,
//! CAS(5,4), STO-3G, at equal weights (RMS's are
//! `caspt2_xdw_lagrangian_stationarity_device`'s), and the skew H₂CO's SA-3,
//! CAS(4,3), cc-pVDZ, at equal and at unequal ones. The dynamic weights' are
//! `caspt2_xdw_lagrangian_dynamic_device`'s.
//!
//! - **H_eff's eigenvalues are `caspt2::multistate`'s** at the same (h, B,
//!   c), within 1e-10 hartree.
//! - **The gate and the Z-vector**, at a state's W and a coupling's: the six
//!   blocks of A^L at most 1e-8 and the solve's unreduced residual at most
//!   `water::TOLERANCE`; every λ at `RESPONSE`'s 1e-10; tr V = tr W.
//! - **At equal weights τ is zero** at either W, as XMS's: at most
//!   `water::SA_POINT_TOL_GRAD` of the largest |ȳ| element.
//! - **At ζ = 0 and equal weights it is XMS's**, every D_I being γ_SA: h̄, Λ,
//!   X, Z, z, ζ and the states' z^c, each turned out of its frame and
//!   summed, within 1e-8 of `xms_lagrangian`'s, one solve against another.
//! - **A state's nuclear gradient is the energy's**, on the H₂CO
//!   (`caspt2_gradient_dw/h2co_skew_ccpvdz_sa3.json`): within the larger of
//!   1e-6 hartree/bohr and twice the reference's error estimate, the sum
//!   over the atoms under 1e-8.
//!
//! State 1 of the H₂CO at unequal weights keeps a metric mode whose
//! rounding moves the gate past its bar (`caspt2_xms_lagrangian_device.rs`,
//! "The thin root"): there is no case of it.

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
use fb_core::dense::matmul;
use fb_core::error_handling::Result;
use fb_core::primitives::permuted;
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
    FramedLagrangian, FramedMultistate, Given, Multistate, RESPONSE, Shape, Spans, Tenants,
};
use fb_mrpt::caspt2::{Options, Shift, Space};
use fb_mrpt::nevpt2::lagrangian::{Adjoints, Point as At, Responded, Response, Solved};

use crate::caspt2_fixture::{Raw, numbers};
use crate::caspt2_multistate_device::run_at;
use crate::caspt2_root_lagrangian_device::{Host, roots_response, source_norm};
use crate::caspt2_xms_lagrangian_device::Of;
use crate::common;
use crate::nevpt2_nac_antisymmetry_device::matrices;
use crate::nevpt2_reference::json;

/// XDW's ζ in every reference, and RMS's.
pub(crate) const ZETA: f64 = 50.0;
pub(crate) const RMS: f64 = f64::INFINITY;
/// A block of the gate.
const GATE: f64 = 1e-8;
/// max |τ| at equal weights, of the largest |ȳ| element.
const TAU: f64 = SA_POINT_TOL_GRAD;
/// An eigenvalue against `caspt2::multistate`'s, hartree.
const SAME: f64 = 1e-10;
/// ζ = 0's bars and multipliers against XMS's.
const XMS: f64 = 1e-8;
/// tr V against tr W: H̄ sums to zero.
const TRACE: f64 = 1e-12;
/// A gradient component against its reference, hartree/bohr.
const GRADIENT: f64 = 1e-6;
/// A gradient's sum over the atoms.
const TRANSLATION: f64 = 1e-8;

/// The real shift's functional, all-electron.
pub(crate) fn functional<E>(s: &Shared<E>) -> Functional {
    Functional {
        space: Space {
            counts: s.functional().counts,
            frozen: 0,
        },
        shift: Shift::Real(SHIFT),
    }
}

/// E\[W\]'s Lagrangian at each W for each ζ, all-electron at the real
/// shift.
#[derive(Clone, Copy)]
pub(crate) struct Xdw {
    pub zetas: &'static [f64],
    pub at: &'static [Of],
    /// The β of the W′ each W is taken at in turn; `None`, fixed weights.
    pub betas: &'static [Option<f64>],
    /// Whether XMS's follow, at the W's of the last ζ.
    pub xms: bool,
    /// Whether each leaves its adjoint for a gradient.
    pub gradients: bool,
    /// Whether each reports its source's norm.
    pub source: bool,
    /// Where the amplitudes' solves and the Z-vector's stop.
    pub stops: [f64; 2],
}

/// Every W of a list at each ζ, at the solves' own stops.
pub(crate) const fn gated(zetas: &'static [f64], at: &'static [Of]) -> Xdw {
    Xdw {
        zetas,
        at,
        betas: &[None],
        xms: false,
        gradients: true,
        source: false,
        stops: [RESPONSE.tolerance, TOLERANCE],
    }
}

/// The library's spans, the sums' h̄, Λ and X on gpu0, the source's CAS part
/// and, with a β, the roots' solves and their G, z_o and z_c.
pub(crate) struct Laid {
    spans: Option<[Spans; 2]>,
    sums: [DeviceBuf<f64>; 3],
    moved: Option<QdMoved>,
    roots: Option<(dynamic_response::Spans, [DeviceBuf<f64>; 3])>,
}

/// One form's forward.
pub(crate) struct Form {
    pub zeta: f64,
    pub energy: XmsEnergy,
    /// Every R_I, `n_mo²` each column-major.
    pub frames: Vec<f64>,
}

/// One W's results.
pub(crate) struct Got {
    pub of: Of,
    /// Its form's place among the report's.
    pub form: usize,
    pub w: Vec<f64>,
    /// None of XMS's.
    pub framed: Option<FramedLagrangian>,
    pub responded: Responded,
    /// z^c, a state's each but XMS's, Z, z, Θ and ζ.
    pub multipliers: [Vec<f64>; 5],
    pub adjoint: Adjoint,
    /// ‖(b_o, b_c, b_Θ)‖, asked for.
    pub source: Option<f64>,
}

/// What a run reports.
pub(crate) struct Report {
    /// The point as the bodies' reference, its roots among it, and V_nn.
    pub raw: Raw,
    pub weights: Vec<f64>,
    pub e_nuc: f64,
    pub forms: Vec<Form>,
    pub got: Vec<Got>,
}

/// The roots' Z-vectors at a point, the dynamic weights' term.
struct RootsResponse {
    /// G, z_o and z_c.
    buffers: [DeviceBuf<f64>; 3],
    theta: Vec<f64>,
}

impl RootsResponse {
    /// The term at β, W′ at the roots' `energies`.
    fn at<'r>(&'r self, beta: f64, energies: &'r [f64]) -> Result<Dynamic<'r>> {
        let [g, z_o, z_c] = &self.buffers;
        Ok(Dynamic {
            weights: (DynamicWeights::new(beta)?, energies),
            gradients: part(g, 0, g.len()),
            z: (
                part(z_o, 0, z_o.len()),
                part(z_c, 0, z_c.len()),
                &self.theta,
            ),
        })
    }
}

impl Laid {
    /// The roots' at `p`, where a β was laid out.
    fn roots_response(
        &mut self,
        on: &On<'_, Xdw>,
        held: &mut Held<'_>,
        lease: &Lease<'_>,
        p: &mut SaPoint<'_, '_, '_>,
    ) -> Result<Option<RootsResponse>> {
        let Some((roots, mut buffers)) = self.roots.take() else {
            return Ok(None);
        };
        let host = Host {
            c: p.host_c.to_vec(),
            roots: download_part(held, p.staging, &p.roots, p.weights.len() * on.shared.dim())?,
            b_rows: on.manager.b_whole()?.0,
        };
        let moved = self.moved.as_mut().expect("laid out with a β");
        let mut solves = roots.carve(lease);
        let theta = roots_response(on, held, p, &host, moved, &mut solves, &mut buffers)?;
        Ok(Some(RootsResponse { buffers, theta }))
    }
}

impl Method for Xdw {
    type Tenants = Laid;
    type Report = Report;

    fn lay_out(
        s: &Shared<Ask<Self>>,
        budget: &Budget<'_>,
        device: &mut Layout,
        pinned: &mut Layout,
    ) -> Result<Laid> {
        let f = functional(s);
        let n = s.extra.reference.weights.len();
        let shape = Shape {
            alpha: &s.alpha,
            beta: &s.beta,
            dims: &s.dims,
            roots: n,
            width: s.dim(),
            turned: false,
            gate: true,
        };
        let mm = f.space.n_mo().pow(2);
        let spans = [
            Spans::xdw(device, pinned, &f, &shape, |k| s.lwork(k))?,
            Spans::xms(device, pinned, &f, &shape, |k| s.lwork(k))?,
        ];
        let dynamic = s.extra.method.betas.iter().any(Option::is_some);
        let roots = dynamic.then(|| {
            let spans = dynamic_response::Spans::new(device, pinned, s.count(), n);
            let lens = [s.count() * n, s.count() * n, n * n * s.dim()];
            (spans, lens.map(|len| budget.device(0, len)))
        });
        let moved = (s.extra.method.source || dynamic)
            .then(|| QdMoved::new(s, budget, n, SA_PC_FLOOR))
            .transpose()?;
        Ok(Laid {
            spans: Some(spans),
            sums: [mm, mm * s.dims.n_aux, mm].map(|len| budget.device(0, len)),
            moved,
            roots,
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
        let (n, mm) = (p.weights.len(), s.water.n_mo.pow(2));
        let [xdw, xms] = laid.spans.take().expect("laid out once");
        let (mut tenants, mut average) = (xdw.carve(lease), xms.carve(lease));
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
        let raw = Raw {
            space: functional(s).space,
            h: p.host_h.to_vec(),
            b: p.host_b.to_vec(),
            ci: download_part(held, p.staging, &p.roots, n * s.dim())?,
            energies: p.energies.clone(),
            electrons: s.water.electrons,
            ras: None,
        };
        let response = laid.roots_response(on, held, lease, p)?;
        let dynamic = |beta| response.as_ref().expect("a β's").at(beta, &energies);
        let dynamics = (s.extra.method.betas.iter())
            .map(|beta| beta.map(dynamic).transpose())
            .collect::<Result<Vec<_>>>()?;
        let (mut forms, mut got) = (Vec::new(), Vec::new());
        for (form, &zeta) in s.extra.method.zetas.iter().enumerate() {
            let point = at(on, p, &energies);
            let (omega, energy) = tenants.xdw_forward(held, &point, &given, zeta)?;
            println!("ζ {zeta}: ω {omega:.4?}");
            for &of in s.extra.method.at {
                let w = of.w(&energy);
                let of_w = FramedMultistate {
                    rotation: None,
                    given,
                    zeta,
                    omega: &omega,
                    energy: &energy,
                    w: &w,
                };
                for dynamic in &dynamics {
                    let at = Taken {
                        tenants: &mut tenants,
                        states: n,
                        dynamic: dynamic.as_ref(),
                    };
                    let one = solved(on, held, p, laid, at, |t, h, p, r, a, l| {
                        let got = t.xdw_lagrangian(h, p, &of_w, r, a, l)?;
                        Ok((got.responded.clone(), Some(got)))
                    })?;
                    let w = w.clone();
                    got.push(Got { of, form, w, ..one });
                }
            }
            forms.push(Form {
                zeta,
                energy,
                frames: download_part(held, p.staging, &tenants.frames(n), n * mm)?,
            });
        }
        if s.extra.method.xms {
            let energy = average.xms_forward(held, &at(on, p, &energies), &given)?;
            for &of in s.extra.method.at {
                let w = of.w(&energy);
                let of_w = Multistate {
                    given,
                    energy: &energy,
                    w: &w,
                    rotation: None,
                };
                let at = Taken {
                    tenants: &mut average,
                    states: 1,
                    dynamic: None,
                };
                let one = solved(on, held, p, laid, at, |t, h, p, r, a, l| {
                    let got = t.xms_lagrangian(h, p, &of_w, r, a, l)?;
                    Ok((got.responded, None))
                })?;
                let form = forms.len();
                got.push(Got { of, form, w, ..one });
            }
        }
        let adjoints = (got.iter().filter(|_| s.extra.method.gradients))
            .map(|g| g.adjoint.clone())
            .collect();
        let report = Report {
            raw,
            weights: p.weights.to_vec(),
            e_nuc: s.water.e_nuc,
            forms,
            got,
        };
        Ok((adjoints, report))
    }
}

/// `p`, its roots at `energies`, as the Lagrangian takes it.
fn at<'p>(on: &On<'p, Xdw>, p: &SaPoint<'p, '_, '_>, energies: &'p [f64]) -> At<'p> {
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

type Sums<'s> = Adjoints<'s, DeviceBuf<f64>, &'s mut DeviceBuf<f64>, DeviceBuf<f64>>;

/// What a Lagrangian is taken on: its form's tenants, the sets of z^c it
/// leaves, and the dynamic weights, `None` at fixed ones.
struct Taken<'t, 'a> {
    tenants: &'t mut Tenants<'a>,
    states: usize,
    dynamic: Option<&'t Dynamic<'t>>,
}

/// The Lagrangian `of` runs at `p` on `at_w`'s tenants, and what the
/// derivative pass takes of it; its W and form are the caller's.
fn solved<'a>(
    on: &On<'_, Xdw>,
    held: &mut Held<'_>,
    p: &mut SaPoint<'_, '_, '_>,
    laid: &mut Laid,
    at_w: Taken<'_, 'a>,
    of: impl FnOnce(
        &mut Tenants<'a>,
        &mut Held<'_>,
        &At<'_>,
        Response<'_, '_, '_, '_>,
        &mut Sums<'_>,
        &mut Solved<'_>,
    ) -> Result<(Responded, Option<FramedLagrangian>)>,
) -> Result<Got> {
    let Taken {
        tenants,
        states,
        dynamic,
    } = at_w;
    let s = on.shared;
    let (n, m, dim) = (p.weights.len(), s.water.n_mo, s.dim());
    let rotating = rotating_pairs(p.weights).filter(|&r| r).count();
    let pairs = n * (n - 1) / 2;
    let mut multipliers =
        [states * m * m, s.count(), n * dim, rotating, pairs].map(|len| vec![f64::NAN; len]);
    let energies = p.energies.clone();
    let point = at(on, p, &energies);
    let response = Response {
        relaxed: &mut *p.relaxed,
        diagonal: &p.diagonal,
        tolerance: s.extra.method.stops[1],
        dynamic,
        start: None,
        extra: None,
    };
    let [h_bar, lambda, x] = &mut laid.sums;
    let mut sums = Adjoints { h_bar, lambda, x };
    let [inactive, z_o, z_c, theta, zeta] = &mut multipliers;
    let mut answer = Solved {
        inactive,
        z_o,
        z_c,
        theta,
        zeta,
    };
    let (responded, framed) = of(tenants, held, &point, response, &mut sums, &mut answer)?;
    let [_, z_o, z_c, theta, zeta] = &multipliers;
    let source = match &mut laid.moved {
        Some(moved) if s.extra.method.source => {
            let a = download_part(held, p.staging, &tenants.a(), m * m)?;
            let y = download_part(held, p.staging, &tenants.y(), n * dim)?;
            let roots = download_part(held, p.staging, &p.roots, n * dim)?;
            let (c, rows) = (p.host_c.to_vec(), on.manager.b_whole()?.0);
            let mut of = |mix: &[f64], zeta: &[f64]| {
                moved.cas_gradient(s, on.manager, held, p, &rows, (&c, &roots), (mix, zeta))
            };
            let mut b_o = of(&responded.mix, zeta)?;
            // The core's own gradient, which that takes once, is at ω here.
            if framed.as_ref().is_some_and(|l| l.omega == 0.0) {
                let core = of(&vec![0.0; n], &[])?;
                b_o.iter_mut().zip(core).for_each(|(b, core)| *b -= core);
            }
            let pairs = Pairs::new(m, s.water.n_core, s.water.n_act)?;
            Some(source_norm(p.weights, &roots, &pairs, b_o, &a, &y))
        }
        _ => None,
    };
    let (pairs, full) = matrices(p.weights, zeta, theta);
    let mut down =
        |of: &DeviceBuf<f64>| download_part(held, p.staging, &part(of, 0, of.len()), of.len());
    let [h_bar, lambda, x] = &laid.sums;
    let adjoint = Adjoint {
        mix: responded.mix.clone(),
        pairs: Some(pairs),
        z_o: z_o.clone(),
        z_c: z_c.clone(),
        theta: full,
        h_bar: down(h_bar)?,
        lambda: down(lambda)?,
        x: down(x)?,
    };
    Ok(Got {
        of: Of::State(0),
        form: 0,
        w: Vec::new(),
        framed,
        responded,
        multipliers,
        adjoint,
        source,
    })
}

/// `frames`' `z_c`, one a state, each turned out of its frame: R_I z^c_I
/// R_Iᵀ.
pub(crate) fn turned_out(frames: &[f64], z_c: &[f64], m: usize) -> Vec<Vec<f64>> {
    (frames.chunks(m * m).zip(z_c.chunks(m * m)))
        .map(|(r, z)| {
            matmul(
                &matmul(r, z, m, m, m),
                &permuted(r, &[m, m], &[1, 0]),
                m,
                m,
                m,
            )
        })
        .collect()
}

/// The solves' residuals, the traces, the gate and, at equal weights, τ.
pub(crate) fn holds(what: &str, got: &Got, equal: bool) {
    let answer = &got.responded;
    println!(
        "{what}: residual {:.1e} in {} products; the gate {:?}; τ {:.1e}; Θ {:.6?}",
        answer.residual, answer.products, answer.asymmetry, answer.tau, got.multipliers[3],
    );
    if let Some(l) = &got.framed {
        let n = l.v.len().isqrt();
        let trace: f64 = l.v.iter().step_by(n + 1).sum();
        println!("{what}: V {:.6?}, Φ^SA {:.3e}", l.v, l.phi);
        for (state, one) in l.reversed.iter().zip(&l.inactive) {
            let residual = state.multipliers.residual;
            println!(
                "{what}: λ at {residual:.1e}, max |z^c| {:.3e} over a gap of {:.3}, Φ {:.3e}",
                one.multipliers.max_z, one.multipliers.min_gap, one.phi
            );
            assert!(
                residual <= RESPONSE.tolerance,
                "{what}: λ is at {residual:e}"
            );
        }
        assert!(
            (trace - l.omega).abs() <= TRACE,
            "{what}: tr V is {trace}, tr W {}",
            l.omega
        );
    }
    assert!(
        answer.residual <= TOLERANCE,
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

/// `method`'s Lagrangians at `reference` against the module's bars on each,
/// and each form's eigenvalues; the gradients, in the report's order.
fn at_each(reference: &'static Reference, method: Xdw) -> (Vec<Vec<f64>>, Report) {
    let started = std::time::Instant::now();
    let (gradients, report) = run(reference, method);
    let name = reference.name;
    println!(
        "{name}: {} Lagrangians and gradients in {:.2} s",
        report.got.len(),
        started.elapsed().as_secs_f64()
    );
    let equal = rotating_pairs(&report.weights).all(|rotates| !rotates);
    for got in &report.got {
        let zeta = report.forms.get(got.form).map(|f| f.zeta);
        holds(&format!("{name} ζ {zeta:?} {:?}", got.of), got, equal);
    }
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for form in &report.forms {
        let at = (&report.weights[..], Some(form.zeta));
        let want = run_at(&gpu, &report.raw, at, (Shift::Real(SHIFT), 0.0));
        let total: Vec<f64> = (form.energy.heff.energies.iter())
            .map(|e| e + report.e_nuc)
            .collect();
        let miss = max_abs_diff(&total, &want.heff.energies);
        println!("ζ {}: H_eff is {miss:.1e} off the step's", form.zeta);
        assert!(miss <= SAME, "H_eff's eigenvalues are {miss:e} off");
    }
    (gradients, report)
}

/// `gradient` of state `k` against `method`'s of the H₂CO's reference.
fn is_the_energys(method: &str, k: usize, gradient: &[f64]) {
    let doc = &json("caspt2_gradient_dw/h2co_skew_ccpvdz_sa3.json")["methods"][method];
    let want = numbers(&doc["gradient"][k]);
    let bars = numbers(&doc["error_estimate"][k]);
    assert_eq!(gradient.len(), want.len(), "state {k}: a component each");
    let miss = max_abs_diff(gradient, &want);
    println!("{method} state {k}: the gradient is at most {miss:.1e} off the differences");
    for (at, ((got, want), bar)) in gradient.iter().zip(&want).zip(&bars).enumerate() {
        let off = (got - want).abs();
        assert!(
            off <= GRADIENT.max(2.0 * bar),
            "{method} state {k}: component {at} is {got}, {off:e} off the difference {want}"
        );
    }
    for axis in 0..3 {
        let sum: f64 = gradient.iter().skip(axis).step_by(3).sum();
        assert!(
            sum.abs() <= TRANSLATION,
            "{method} state {k}: axis {axis} sums to {sum:e}"
        );
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_doublets_xdw_state_and_coupling_pass_the_gate() {
    let w = &[Of::State(1), Of::Coupling(1, 2)];
    at_each(&DOUBLET, gated(&[ZETA], w));
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_zeta_zero_and_equal_weights_it_is_xmss() {
    let method = Xdw {
        xms: true,
        stops: [0.01 * RESPONSE.tolerance, 0.1 * TOLERANCE],
        ..gated(&[0.0], &[Of::State(1), Of::Coupling(1, 2)])
    };
    let (_, report) = at_each(&DOUBLET, method);
    let m = report.raw.space.n_mo();
    let (framed, xms) = report.got.split_at(method.at.len());
    for (one, want) in framed.iter().zip(xms) {
        let states = turned_out(&report.forms[0].frames, &one.multipliers[0], m);
        let z_c: Vec<f64> = (0..m * m)
            .map(|at| states.iter().map(|z| z[at]).sum())
            .collect();
        let all = |g: &Got, z_c: &[f64]| {
            let ([_, z_o, z, theta, zeta], a) = (&g.multipliers, &g.adjoint);
            [z_c, z_o, z, theta, zeta, &a.h_bar, &a.lambda, &a.x].map(<[f64]>::to_vec)
        };
        let miss: Vec<f64> = (all(one, &z_c).iter())
            .zip(&all(want, &want.multipliers[0]))
            .map(|(a, b)| max_abs_diff(a, b))
            .collect();
        println!(
            "{:?}: z^c, Z, z, Θ, ζ, h̄, Λ and X are {miss:?} off XMS's",
            one.of
        );
        assert!(
            miss.iter().all(|x| *x <= XMS),
            "{:?}: ζ = 0 is {miss:?} off XMS's",
            one.of
        );
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_xdw_and_rms_state_of_equal_weights_gives_its_gradient() {
    if fast_tests() {
        return;
    }
    let every = &[Of::State(0), Of::State(1), Of::State(2), Of::Coupling(0, 1)];
    let (gradients, report) = at_each(&EQUAL, gated(&[ZETA, RMS], every));
    for (got, gradient) in report.got.iter().zip(&gradients) {
        if let Of::State(k) = got.of {
            is_the_energys(["xdw", "rms"][got.form], k, gradient);
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn states_0_and_2_of_unequal_weights_pass_xdws_and_rmss_gate() {
    if fast_tests() {
        return;
    }
    let method = gated(&[ZETA, RMS], &[Of::State(0), Of::State(2)]);
    at_each(&UNEQUAL, method);
}

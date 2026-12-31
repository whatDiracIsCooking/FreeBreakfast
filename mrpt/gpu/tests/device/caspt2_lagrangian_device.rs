//! `fb_mrpt::caspt2::lagrangian` on GPU 0 (tier 4;
//! `docs/caspt2_gradient.md`, "One root", "Frozen core", "The bars"), at
//! `common::caspt2_point`'s one-root CASSCF, the skew water, CAS(4,4),
//! cc-pVDZ, all-electron, with the O 1s frozen, and at each shift of 0.2.
//!
//! - **The gate and the Z-vector**: the six blocks of A^L at most 1e-8, the
//!   active–active one among them, and the solve's unreduced residual at
//!   most `water::TOLERANCE`; both amplitude solves at `RESPONSE`'s 1e-10.
//! - **E2 is `caspt2::state`'s** at the point's (h, B, c), within 1e-10
//!   hartree: the energy is quadratic in either solve's residual.
//! - **Its nuclear gradient is the energy's**: through the CASSCF's
//!   derivative pass and the host's sum, against the five-point differences
//!   of `[caspt2]`'s total (`caspt2_gradient/h2o_skew_ccpvdz.json`), every
//!   component within the larger of 1e-6 hartree/bohr and twice the
//!   reference's error estimate, their sum over the atoms under 1e-8.
//!
//! The classes' adjoint and the gate have no part in common: a bar missing
//! from either h̄, Λ, f̄ or ȳ is one block of A^L or a component off.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use common::caspt2_point::{Adjoint, Ask, Method, ONE_ROOT, On, Point, SHIFT, run};
use common::nevpt2_water::{SaPoint, Shape as _, Shared, TOLERANCE};
use common::pass::download_part;
use fb_ci::rdm::Parity;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Budget, DeviceBuf, Layout, Lease};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part};
use fb_core_gpu::flow::Held;
use fb_mrpt::caspt2::adjoint::Functional;
use fb_mrpt::caspt2::lagrangian::{Given, Lagrangian, RESPONSE, Shape, Spans};
use fb_mrpt::caspt2::{Shift, Space};
use fb_mrpt::nevpt2::lagrangian::{Adjoints, Point as At, Response, Solved};

use crate::caspt2_fixture::{numbers, state};
use crate::caspt2_point_device::raw;
use crate::common;
use crate::nevpt2_reference::json;

/// A block of the gate.
const GATE: f64 = 1e-8;
/// E2 against `caspt2::state`'s, hartree.
const SAME: f64 = 1e-10;
/// A gradient component against its reference, hartree/bohr.
const GRADIENT: f64 = 1e-6;
/// A gradient's sum over the atoms.
const TRANSLATION: f64 = 1e-8;

/// The Lagrangian of E2 with the lowest `frozen` core orbitals frozen, at a
/// shift.
#[derive(Clone, Copy)]
pub(crate) struct OneRoot {
    pub frozen: usize,
    pub shift: Shift,
}

/// What [`OneRoot`] leaves on the host: the adjoint the derivative pass
/// takes, z^c (`n_mo²`), and the root z is orthogonal to.
pub(crate) struct Left {
    pub lagrangian: Lagrangian,
    pub adjoint: Adjoint,
    pub inactive: Vec<f64>,
    pub root: Vec<f64>,
}

impl OneRoot {
    pub(crate) fn functional<E>(&self, s: &Shared<E>) -> Functional {
        let mut counts = s.functional().counts;
        counts.core -= self.frozen;
        Functional {
            space: Space {
                counts,
                frozen: self.frozen,
            },
            shift: self.shift,
        }
    }
}

/// The library's spans and the sums' h̄, Λ and X on gpu0.
pub(crate) struct Tenants {
    spans: Option<Spans>,
    sums: [DeviceBuf<f64>; 3],
}

impl Method for OneRoot {
    type Tenants = Tenants;
    type Report = Left;

    fn lay_out(
        s: &Shared<Ask<Self>>,
        budget: &Budget<'_>,
        device: &mut Layout,
        pinned: &mut Layout,
    ) -> Result<Tenants> {
        let f = s.extra.method.functional(s);
        let shape = Shape {
            alpha: &s.alpha,
            beta: &s.beta,
            dims: &s.dims,
            roots: 1,
            width: s.dim(),
            turned: false,
            gate: true,
        };
        let mm = f.space.n_mo().pow(2);
        let spans = Spans::new(device, pinned, &f, &shape, |k| s.lwork(k))?;
        Ok(Tenants {
            spans: Some(spans),
            sums: [mm, mm * s.dims.n_aux, mm].map(|len| budget.device(0, len)),
        })
    }

    fn body(
        tenants: &mut Tenants,
        on: &On<'_, Self>,
        held: &mut Held<'_>,
        lease: &Lease<'_>,
        p: &mut SaPoint<'_, '_, '_>,
    ) -> Result<(Vec<Adjoint>, Left)> {
        let s = on.shared;
        let mm = s.water.n_mo.pow(2);
        let spans = tenants.spans.take().expect("laid out once");
        let [h_bar, lambda, x] = &mut tenants.sums;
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
            energies: &p.energies,
        };
        let given = Given {
            b: p.b_mo,
            parity: Parity::None,
            options: &RESPONSE,
        };
        let response = Response {
            relaxed: &mut *p.relaxed,
            diagonal: &p.diagonal,
            tolerance: TOLERANCE,
            dynamic: None,
            start: None,
            extra: None,
        };
        let mut inactive = vec![f64::NAN; mm];
        let (mut z_o, mut z_c) = (vec![f64::NAN; s.count()], vec![f64::NAN; s.dim()]);
        let got = spans.carve(lease).lagrangian(
            held,
            &at,
            &given,
            response,
            &mut Adjoints {
                h_bar: &mut *h_bar,
                lambda: &mut *lambda,
                x: &mut *x,
            },
            &mut Solved {
                inactive: &mut inactive,
                z_o: &mut z_o,
                z_c: &mut z_c,
                theta: &mut [],
                zeta: &mut [],
            },
        )?;
        let mut down =
            |of: &DeviceBuf<f64>| download_part(held, p.staging, &part(of, 0, of.len()), of.len());
        let adjoint = Adjoint {
            mix: got.responded.mix.clone(),
            pairs: None,
            z_o,
            z_c,
            theta: Vec::new(),
            h_bar: down(h_bar)?,
            lambda: down(lambda)?,
            x: down(x)?,
        };
        let left = Left {
            lagrangian: got,
            adjoint: adjoint.clone(),
            inactive,
            root: download_part(held, p.staging, &p.roots, s.dim())?,
        };
        Ok((vec![adjoint], left))
    }
}

/// `method`'s Lagrangian against every bar of the module's, its gradient
/// against the reference's `key`.
fn holds(key: &str, method: OneRoot) {
    let started = std::time::Instant::now();
    let (gradients, left) = run(&ONE_ROOT, method);
    let got = left.lagrangian;
    println!(
        "{key}: one evaluation {:.2} s",
        started.elapsed().as_secs_f64()
    );
    let (solution, answer) = (&got.solution, &got.responded);
    println!(
        "{key}: E2 {:.10}, max |z^c| {:.3e} over a gap of {:.3}, Φ {:.3e}, dropped {:?}",
        solution.e2,
        got.inactive.multipliers.max_z,
        got.inactive.multipliers.min_gap,
        got.inactive.phi,
        got.reversed.dropped
    );
    println!(
        "{key}: residuals {:.1e}, {:.1e} and {:.1e} in {} products; the gate {:?}",
        solution.residual,
        got.reversed.multipliers.residual,
        answer.residual,
        answer.products,
        answer.asymmetry
    );
    for residual in [solution.residual, got.reversed.multipliers.residual] {
        assert!(
            residual <= RESPONSE.tolerance,
            "{key}: a solve at {residual:e}"
        );
    }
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

    let doc = &json("caspt2_gradient/h2o_skew_ccpvdz.json")["methods"][key];
    let want = numbers(&doc["gradient"][0]);
    let bars = numbers(&doc["error_estimate"][0]);
    let [gradient] = &gradients[..] else {
        panic!("one adjoint, one gradient");
    };
    assert_eq!(gradient.len(), want.len(), "{key}: a component each");
    let miss = fb_core::testing::max_abs_diff(gradient, &want);
    println!("{key}: the gradient is at most {miss:.1e} off the differences");
    for (k, ((got, want), bar)) in gradient.iter().zip(&want).zip(&bars).enumerate() {
        let off = (got - want).abs();
        assert!(
            off <= GRADIENT.max(2.0 * bar),
            "{key}: component {k} is {got}, {off:e} off the difference {want}"
        );
    }
    for axis in 0..3 {
        let sum: f64 = gradient.iter().skip(axis).step_by(3).sum();
        assert!(
            sum.abs() <= TRANSLATION,
            "{key}: axis {axis} sums to {sum:e}"
        );
    }

    let point = Point::of(&ONE_ROOT);
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let energies = state(
        &gpu,
        &raw(point, method.frozen),
        (method.shift, 0.0),
        RESPONSE.tolerance,
    )
    .unwrap();
    let miss = (solution.e2 - energies[0].e2).abs();
    println!("{key}: E2 is {miss:.1e} off the state's");
    assert!(miss <= SAME, "{key}: E2 is {miss:e} off the state's");
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_all_electron_lagrangian_passes_the_gate_and_gives_the_gradient() {
    holds(
        "ss",
        OneRoot {
            frozen: 0,
            shift: Shift::None,
        },
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_frozen_core_lagrangian_passes_the_gate_and_gives_the_gradient() {
    holds(
        "frozen_core",
        OneRoot {
            frozen: 1,
            shift: Shift::None,
        },
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_real_shifts_lagrangian_passes_the_gate_and_gives_the_gradient() {
    holds(
        "shift",
        OneRoot {
            frozen: 0,
            shift: Shift::Real(SHIFT),
        },
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_imaginary_shifts_lagrangian_passes_the_gate_and_gives_the_gradient() {
    holds(
        "imaginary_shift",
        OneRoot {
            frozen: 0,
            shift: Shift::Imaginary(SHIFT),
        },
    );
}

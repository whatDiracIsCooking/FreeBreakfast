//! `common::caspt2_point` (tier 4; `docs/caspt2_gradient.md`, "The
//! Lagrangians", "The bars"): the CASPT2 gradient's converged CASSCF
//! points and the entry from a Lagrangian to a nuclear gradient.
//!
//! - **Each point is the step's reference**: ‖g_SA‖ under 1e-8 hartree;
//!   f^SA diagonal over the core and over the virtuals within 1e-8, the bar
//!   the Lagrangian's z^c division is refused past; and `caspt2::state`'s
//!   total of every root, unshifted, and, over an average,
//!   `caspt2::multistate`'s XMS eigenvalues at the real shift [`SHIFT`]
//!   from the point's (h, B, c) alone within **1e-10 hartree** of the
//!   `[caspt2]` step's on the same input
//!   (`tests/data/caspt2_point/<reference>/caspt2.json`, and `_xms`), as
//!   `docs/caspt2.md`'s "The bars" has a wrapper. Both CASSCFs stop at ‖g‖
//!   1e-11, and a total is first order in the orbitals and the CI vectors:
//!   1e-11 over the Hessian's least eigenvalue, by an O(1) derivative.
//! - **The entry gives a gradient at one root**: the SC-NEVPT2 Lagrangian
//!   (`common::point_lagrangian`) through [`run`] against
//!   `nevpt2_gradient.json`'s Richardson values of the skew water, every
//!   component within 1e-6 hartree/bohr, their sum over the atoms under
//!   1e-8 (`docs/nevpt2_gradient.md`, "The bars").
//! - **And over an average**: with no multiplier the pass gives Σ_r w_r
//!   E_r's derivative at fixed w, whose orbital and CI responses vanish at
//!   the point, so along `dw_casscf_root_gradients.json`'s displacement it
//!   is Σ_r w_r of that file's five-point derivatives of the dynamically
//!   weighted roots, within their stated error bar, 1e-6 hartree/bohr.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use common::caspt2_point::{
    Adjoint, Ask, DOUBLET, DYNAMIC, EQUAL, Method, ONE_ROOT, On, Point, Reference, SHIFT, UNEQUAL,
    run,
};
use common::nevpt2_water::{SaPoint, Shared};
use common::point_lagrangian::PointLagrangian;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Budget, Layout, Lease};
use fb_core_gpu::device::GpuResources;
use fb_core_gpu::flow::Held;
use fb_mrpt::caspt2::{Shift, Space};
use fb_mrpt::integrals::Counts;

use crate::caspt2_fixture::{Raw, numbers, state};
use crate::caspt2_multistate_device::run_at;
use crate::common;
use crate::nevpt2_reference::json;

/// ‖g_SA‖, hartree, and f^SA's inactive off-diagonal elements.
const STATIONARY: f64 = 1e-8;
/// A total against the step's, hartree.
const SAME: f64 = 1e-10;
/// The residual each solve stops at.
const RESIDUAL: f64 = 1e-10;
/// A gradient component against its reference, hartree/bohr.
const GRADIENT: f64 = 1e-6;
/// A gradient's sum over the atoms.
const TRANSLATION: f64 = 1e-8;

/// `point` as the CASPT2 bodies' host reference, its lowest `frozen` core
/// orbitals frozen.
pub(crate) fn raw(point: &Point, frozen: usize) -> Raw {
    let counts = point.space.counts;
    Raw {
        space: Space {
            counts: Counts {
                core: counts.core - frozen,
                ..counts
            },
            frozen,
        },
        h: point.h.clone(),
        b: point.b.clone(),
        ci: point.roots.clone(),
        energies: point.energies.clone(),
        electrons: point.water.electrons,
        ras: None,
    }
}

/// `reference`'s point and each root's own CASPT2 (the module's doc).
fn is_the_steps(reference: &'static Reference) {
    let started = std::time::Instant::now();
    let point = Point::of(reference);
    let name = reference.name;
    let norm = point.gradient_norm();
    println!(
        "{name}: the point {:.2} s, |g_SA| {norm:.1e}, weights {:?}",
        started.elapsed().as_secs_f64(),
        point.weights
    );
    assert!(norm <= STATIONARY, "{name}: |g_SA| is {norm:e}");
    let (m, core) = (point.water.n_mo, point.water.n_core);
    let virt = core + point.water.n_act;
    let off = [0..core, virt..m]
        .into_iter()
        .flat_map(|space| {
            let across = space.clone();
            space.flat_map(move |p| across.clone().map(move |q| (p, q)))
        })
        .filter(|(p, q)| p != q)
        .fold(0.0_f64, |l, (p, q)| l.max(point.f_sa[p + m * q].abs()));
    println!("{name}: f^SA's inactive off-diagonal at most {off:.1e}");
    assert!(off <= STATIONARY, "{name}: f^SA is {off:e} off canonical");

    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let started = std::time::Instant::now();
    let got = state(&gpu, &raw(point, 0), (Shift::None, 0.0), RESIDUAL).unwrap();
    println!(
        "{name}: the states {:.2} s",
        started.elapsed().as_secs_f64()
    );
    let doc = json(&format!("caspt2_point/{name}/caspt2.json"));
    let step = |key: &str| -> Vec<f64> {
        (doc["roots"].as_array().expect("roots").iter())
            .map(|r| r[key].as_f64().expect("a number"))
            .collect()
    };
    let totals: Vec<f64> = got.iter().map(|r| r.total).collect();
    holds(
        &format!("{name}: E_r"),
        &point.energies,
        &step("reference_energy"),
    );
    holds(&format!("{name}: the total"), &totals, &step("energy"));
}

/// The XMS eigenvalues at `reference`'s point and its weights (the
/// module's doc).
fn xms_is_the_steps(reference: &'static Reference) {
    let point = Point::of(reference);
    let name = reference.name;
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let started = std::time::Instant::now();
    let at = (Shift::Real(SHIFT), 0.0);
    let got = run_at(&gpu, &raw(point, 0), (&point.weights, None), at);
    println!("{name}: XMS {:.2} s", started.elapsed().as_secs_f64());
    for (k, state) in got.states.iter().enumerate() {
        println!(
            "{name}: state {k}'s least denominator {:.3}",
            state.least_denominator
        );
    }
    let doc = json(&format!("caspt2_point/{name}_xms/caspt2.json"));
    assert_eq!(doc["shift"].as_f64(), Some(SHIFT), "{name}: the shift");
    let doc = &doc["multistate"];
    holds(
        &format!("{name}: w"),
        &point.weights,
        &numbers(&doc["weights"]),
    );
    holds(
        &format!("{name}: the eigenvalue"),
        &got.heff.energies,
        &numbers(&doc["energies"]),
    );
}

/// `got` within [`SAME`] of the step's `want`, element by element.
fn holds(what: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{what}: one a root");
    for (k, (got, want)) in got.iter().zip(want).enumerate() {
        let miss = (got - want).abs();
        println!("{what} {k} {got:.12} against the step's {want:.12}, |d| {miss:.1e}");
        assert!(miss <= SAME, "{what} {k} is {miss:e} off the step's");
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_one_root_point_is_the_steps() {
    is_the_steps(&ONE_ROOT);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_equal_weight_point_is_the_steps() {
    is_the_steps(&EQUAL);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_equal_weight_points_xms_is_the_steps() {
    xms_is_the_steps(&EQUAL);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_unequal_weight_point_is_the_steps() {
    is_the_steps(&UNEQUAL);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_unequal_weight_points_xms_is_the_steps() {
    xms_is_the_steps(&UNEQUAL);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_dynamic_weight_point_is_the_steps() {
    is_the_steps(&DYNAMIC);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_dynamic_weight_points_xms_is_the_steps() {
    xms_is_the_steps(&DYNAMIC);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_doublets_point_is_the_steps() {
    is_the_steps(&DOUBLET);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_doublets_points_xms_is_the_steps() {
    xms_is_the_steps(&DOUBLET);
}

/// The single-state SC-NEVPT2 Lagrangian, `common::point_lagrangian`'s.
struct ScNevpt2;

impl Method for ScNevpt2 {
    type Tenants = PointLagrangian;
    type Report = ();

    fn lay_out(
        s: &Shared<Ask<Self>>,
        budget: &Budget<'_>,
        device: &mut Layout,
        pinned: &mut Layout,
    ) -> Result<PointLagrangian> {
        PointLagrangian::new(s, budget, (device, pinned))
    }

    fn body(
        tenants: &mut PointLagrangian,
        on: &On<'_, Self>,
        held: &mut Held<'_>,
        lease: &Lease<'_>,
        p: &mut SaPoint<'_, '_, '_>,
    ) -> Result<(Vec<Adjoint>, ())> {
        let l = tenants.run(on.shared, on.manager, held, lease, p)?;
        let adjoint = Adjoint {
            mix: vec![1.0],
            pairs: None,
            z_o: l.z_o,
            z_c: l.z_c,
            theta: Vec::new(),
            h_bar: l.h_bar,
            lambda: l.lambda,
            x: l.x,
        };
        Ok((vec![adjoint], ()))
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_one_root_lagrangian_gives_its_nuclear_gradient() {
    let started = std::time::Instant::now();
    let (gradients, ()) = run(&ONE_ROOT, ScNevpt2);
    println!("one evaluation: {:.2} s", started.elapsed().as_secs_f64());
    let doc = json("nevpt2_gradient/nevpt2_gradient.json");
    let case = (doc["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == ONE_ROOT.case.name)
        .expect("the case");
    let want = numbers(&case["gradients"]["sc"]["richardson"]);
    let [got] = &gradients[..] else {
        panic!("one adjoint, one gradient");
    };
    let miss = fb_core::testing::max_abs_diff(got, &want);
    println!("the SC gradient is at most {miss:.1e} off the Richardson values");
    assert!(miss <= GRADIENT, "the gradient is {miss:e} off");
    for axis in 0..3 {
        let sum: f64 = got.iter().skip(axis).step_by(3).sum();
        println!("axis {axis}: the atoms sum to {sum:.1e}");
        assert!(sum.abs() <= TRANSLATION, "axis {axis}: they sum to {sum:e}");
    }
}

/// The state average's energy at its own weights: no multiplier, no extra
/// adjoint. It reports the weights.
struct Average;

impl Method for Average {
    type Tenants = ();
    type Report = Vec<f64>;

    fn lay_out(
        _: &Shared<Ask<Self>>,
        _: &Budget<'_>,
        _: &mut Layout,
        _: &mut Layout,
    ) -> Result<()> {
        Ok(())
    }

    fn body(
        (): &mut (),
        on: &On<'_, Self>,
        _: &mut Held<'_>,
        _: &Lease<'_>,
        p: &mut SaPoint<'_, '_, '_>,
    ) -> Result<(Vec<Adjoint>, Vec<f64>)> {
        let s = on.shared;
        let (n, mm) = (p.weights.len(), s.water.n_mo.pow(2));
        let adjoint = Adjoint {
            mix: p.weights.to_vec(),
            pairs: None,
            z_o: vec![0.0; s.count()],
            z_c: vec![0.0; n * s.dim()],
            theta: vec![0.0; n * (n - 1) / 2],
            h_bar: vec![0.0; mm],
            lambda: vec![0.0; s.dims.n_aux * mm],
            x: vec![0.0; mm],
        };
        Ok((vec![adjoint], p.weights.to_vec()))
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_state_averages_adjoint_gives_its_nuclear_gradient() {
    let started = std::time::Instant::now();
    let (gradients, weights) = run(&DYNAMIC, Average);
    println!("one evaluation: {:.2} s", started.elapsed().as_secs_f64());
    let doc = json("dw_qd_nevpt2/dw_casscf_root_gradients.json");
    let case = (doc["cases"].as_array().expect("cases").iter())
        .find(|c| c["beta"].as_f64() == DYNAMIC.beta)
        .expect("the case at β");
    let along = numbers(&doc["direction"]);
    let got: f64 = gradients[0].iter().zip(&along).map(|(g, d)| g * d).sum();
    let want: f64 = (case["gradient"].as_array().expect("the roots").iter())
        .zip(&weights)
        .map(|(r, w)| w * r["directional"].as_f64().expect("a derivative"))
        .sum();
    let miss = (got - want).abs();
    println!("d . grad E_SA {got:.10} against the differences' {want:.10}, |d| {miss:.1e}");
    assert!(miss <= GRADIENT, "the derivative is {miss:e} off");
}

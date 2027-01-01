//! `fb_mrpt::caspt2::nac::rotation_lagrangian`'s d^XMS = Σ_IJ T̃_IJ (Uᵀ∇U)_IJ
//! on GPU 0 (tier 4; `docs/caspt2_gradient.md`, "The coupling", "The bars"),
//! after XMS's forward at `common::caspt2_point`'s SA-3 CASSCFs of equal
//! weights and the real shift of 0.2, through its derivative pass, and at
//! the skew H₂CO's of (0.5, 0.3, 0.2), where every pair of roots is a
//! rotation row, to the bars that need no reference.
//!
//! - **Each pair of the skew H₂CO's**, CAS(4,3), cc-pVDZ, against the
//!   five-point differences of U (`caspt2_nac/h2co_skew_ccpvdz_sa3.json`'s
//!   `rotation_coupling`) contracted with the reference's own T̃, up to the
//!   sign s_P s_Q: within the larger of 1e-6 bohr⁻¹ and twice the
//!   contraction's error estimate.
//! - **d_QP is −d_PQ** within 1e-10 of its norm, each solve at a tenth of
//!   [`TOLERANCE`], where the two may not be that far apart, and its sum
//!   over the atoms is under 1e-8.
//! - **The gate**, the six blocks at most 1e-8, and the Z-vector at
//!   `fb_mcscf::nac::tolerance` of the root gap.
//! - **τ_sr = −2 T_sr**: what the bars leave of their sum is at most
//!   `water::SA_POINT_TOL_GRAD`, 1e-11, of the largest |ȳ| element, as the
//!   multistate Lagrangian's τ is, so ζ is minus `fb_mcscf::nac`'s pair term
//!   at T.
//! - **Two CASSCF roots within 1e-8 that T couples are refused.**

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use common::caspt2_point::{
    Adjoint, Ask, DOUBLET, EQUAL, Method, On, Reference, SHIFT, UNEQUAL, run,
};
use common::nevpt2_water::{SA_POINT_TOL_GRAD, SaPoint, Shape as _, Shared, TOLERANCE};
use common::pass::download_part;
use fb_basis::molecule::nuclear_repulsion_gradient;
use fb_ci::rdm::Parity;
use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::{ErrorKind, Result};
use fb_core::testing::{fast_tests, max_abs_diff};
use fb_core_gpu::budget::{Budget, DeviceBuf, Layout, Lease};
use fb_core_gpu::device::{DeviceSlice, part};
use fb_core_gpu::flow::Held;
use fb_mcscf::zvector::rotating_pairs;
use fb_mrpt::caspt2::adjoint::Functional;
use fb_mrpt::caspt2::lagrangian::{self, Given, RESPONSE};
use fb_mrpt::caspt2::nac::{
    Rotation, RotationLagrangian, RotationWork, over_roots, pair, root_gap, rotation_lagrangian,
};
use fb_mrpt::caspt2::xms_adjoint::model_fock_adjoint_scratch;
use fb_mrpt::caspt2::{Shift, Space};
use fb_mrpt::nevpt2::lagrangian::downstream::Spans;
use fb_mrpt::nevpt2::lagrangian::{Adjoints, Point as At, Response, Shape, Solved};

use crate::caspt2_fixture::numbers;
use crate::caspt2_sigma_ta_device::norm;
use crate::common;
use crate::nevpt2_nac_antisymmetry_device::matrices;
use crate::nevpt2_reference::json;

/// A component against its reference, bohr⁻¹.
const COMPONENT: f64 = 1e-6;
/// d^XMS's sum over the atoms.
const TRANSLATION: f64 = 1e-8;
/// d_QP against −d_PQ, of its norm.
const ANTISYMMETRIC: f64 = 1e-10;
/// A block of the gate.
const GATE: f64 = 1e-8;
/// max |τ_sr + 2 T_sr|, of the largest |ȳ| element.
const TAU: f64 = SA_POINT_TOL_GRAD;

/// d^XMS at each ordered pair of the states.
struct Rotations(&'static [(usize, usize)]);

/// The forward's and the downstream's spans, h̄, Λ, X and f̄.
struct Laid {
    spans: Option<(lagrangian::Spans, Spans)>,
    sums: [DeviceBuf<f64>; 4],
}

/// d^XMS's results at one pair.
struct Got {
    lagrangian: RotationLagrangian,
    /// Its Z-vector's.
    tolerance: f64,
}

struct Report {
    /// H_eff's eigenvectors, a row a rotated state.
    vectors: Vec<f64>,
    got: Vec<Got>,
    /// The refusal of the first pair with every root at one energy.
    refused: Option<(ErrorKind, String)>,
}

/// The point's orbitals, no core frozen.
fn space(s: &Shared<Ask<Rotations>>) -> Space {
    Space {
        counts: s.functional().counts,
        frozen: 0,
    }
}

impl Method for Rotations {
    type Tenants = Laid;
    type Report = Report;

    fn lay_out(
        s: &Shared<Ask<Self>>,
        budget: &Budget<'_>,
        device: &mut Layout,
        pinned: &mut Layout,
    ) -> Result<Laid> {
        let orbitals = s.functional();
        let f = Functional {
            space: space(s),
            shift: Shift::Real(SHIFT),
        };
        let n = s.extra.reference.weights.len();
        let forward = lagrangian::Shape {
            alpha: &s.alpha,
            beta: &s.beta,
            dims: &s.dims,
            roots: n,
            width: s.dim(),
            turned: false,
            gate: true,
        };
        let forward = lagrangian::Spans::xms(device, pinned, &f, &forward, |k| s.lwork(k))?;
        let sigma = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let shape = Shape {
            method: "caspt2",
            alpha: &s.alpha,
            beta: &s.beta,
            dims: &s.dims,
            roots: n,
            adjoint: model_fock_adjoint_scratch(n, orbitals.counts.act, &sigma),
            gate: true,
        };
        let downstream = Spans::downstream(device, pinned, &orbitals, &shape)?;
        let mm = f.space.n_mo().pow(2);
        Ok(Laid {
            spans: Some((forward, downstream)),
            sums: [mm, mm * s.dims.n_aux, mm, mm].map(|len| budget.device(0, len)),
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
        let (forward, downstream) = laid.spans.take().expect("laid out once");
        let (mut forward, mut downstream) = (forward.carve(lease), downstream.carve(lease));
        let energies = p.energies.clone();
        let point = At {
            manager: on.manager,
            dims: &s.dims,
            basis: &s.basis,
            c: p.c,
            h_ao: p.h_ao,
            h_mo: p.h_mo,
            strings: p.sets,
            roots: p.roots,
            weights: p.weights,
            energies: &energies,
        };
        let given = Given {
            b: p.b_mo,
            parity: Parity::None,
            options: &RESPONSE,
        };
        let energy = forward.xms_forward(held, &point, &given)?;
        let space = space(s);
        let n = p.weights.len();
        let (mut adjoints, mut got, mut refused) = (Vec::new(), Vec::new(), None);
        let [h_bar, lambda, x, fock] = &mut laid.sums;
        let one = vec![energies[0]; n];
        let first = s.extra.method.0.iter().take(1).map(|&of| (of, true));
        for ((bra, ket), close) in first.chain(s.extra.method.0.iter().map(|&of| (of, false))) {
            let pair = pair(&energy.heff, bra, ket)?;
            let gap = root_gap(&pair, &over_roots(&pair, &energy.rotation), &energies)?;
            let tolerance = fb_mcscf::nac::tolerance(0.1 * TOLERANCE, gap);
            let mut z_o = vec![f64::NAN; s.count()];
            let mut z_c = vec![f64::NAN; n * s.dim()];
            let mut zeta = vec![f64::NAN; n * (n - 1) / 2];
            let rotating = rotating_pairs(p.weights).filter(|&r| r).count();
            let mut theta = vec![f64::NAN; rotating];
            let passed = rotation_lagrangian(
                held,
                &At {
                    energies: if close { &one } else { &energies },
                    ..point
                },
                &Rotation {
                    space: &space,
                    energy: &energy,
                    pair: &pair,
                    b: p.b_mo,
                },
                RotationWork {
                    downstream: &mut downstream,
                    fock: &mut *fock,
                },
                Response {
                    relaxed: &mut *p.relaxed,
                    diagonal: &p.diagonal,
                    tolerance,
                    dynamic: None,
                    start: None,
                    extra: None,
                },
                &mut Adjoints {
                    h_bar: &mut *h_bar,
                    lambda: &mut *lambda,
                    x: &mut *x,
                },
                &mut Solved {
                    inactive: &mut [],
                    z_o: &mut z_o,
                    z_c: &mut z_c,
                    theta: &mut theta,
                    zeta: &mut zeta,
                },
            );
            if close {
                refused = passed.err().map(|e| (e.kind, e.to_string()));
                continue;
            }
            let lagrangian = passed?;
            let extra = [
                down(held, p, h_bar)?,
                down(held, p, lambda)?,
                down(held, p, x)?,
            ];
            let mix = lagrangian.responded.mix.clone();
            adjoints.push(adjoint(p.weights, mix, [z_o, z_c, theta, zeta], extra));
            got.push(Got {
                lagrangian,
                tolerance,
            });
        }
        let report = Report {
            vectors: energy.heff.vectors,
            got,
            refused,
        };
        Ok((adjoints, report))
    }
}

/// `of` on the host.
fn down(held: &mut Held<'_>, p: &mut SaPoint<'_, '_, '_>, of: &DeviceBuf<f64>) -> Result<Vec<f64>> {
    download_part(held, p.staging, &part(of, 0, of.len()), of.len())
}

/// What the derivative pass takes at `weights`: the mix, Z, z, Θ and ζ,
/// and h̄, Λ and X.
fn adjoint(
    weights: &[f64],
    mix: Vec<f64>,
    [z_o, z_c, theta, zeta]: [Vec<f64>; 4],
    [h_bar, lambda, x]: [Vec<f64>; 3],
) -> Adjoint {
    let (pairs, theta) = matrices(weights, &zeta, &theta);
    Adjoint {
        mix,
        pairs: Some(pairs),
        z_o,
        z_c,
        theta,
        h_bar,
        lambda,
        x,
    }
}

/// d^XMS at each of `at`'s pairs at `reference`, and H_eff's eigenvectors;
/// the bars no reference enters are held on each.
fn rotations(
    reference: &'static Reference,
    at: &'static [(usize, usize)],
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let started = std::time::Instant::now();
    let (mut couplings, report) = run(reference, Rotations(at));
    println!(
        "{}: {} pairs in {:.2} s",
        reference.name,
        at.len(),
        started.elapsed().as_secs_f64()
    );
    assert_eq!(couplings.len(), at.len(), "a coupling a pair");
    let (kind, said) = report.refused.expect("close roots are refused");
    assert_eq!(kind, ErrorKind::Numerical, "{said}");
    assert!(said.contains("caspt2 coupling: CASSCF roots"), "{said}");
    // The harness's sum has V_nn's gradient, which no coupling has.
    let repulsion = nuclear_repulsion_gradient(&reference.case.water().molecule);
    for ((d, got), pair) in couplings.iter_mut().zip(&report.got).zip(at) {
        d.iter_mut().zip(&repulsion).for_each(|(d, v)| *d -= v);
        let what = format!("{} {pair:?}", reference.name);
        let answer = &got.lagrangian.responded;
        println!(
            "{what}: |d^XMS| {:.3e}, Φ {:.3e}, T {:.4?}; residual {:.1e} of {:.1e} in {} \
             products; the gate {:?}; τ + 2 T {:.1e}",
            norm(d),
            got.lagrangian.phi,
            got.lagrangian.t,
            answer.residual,
            got.tolerance,
            answer.products,
            answer.asymmetry,
            answer.tau
        );
        assert!(answer.residual <= got.tolerance, "{what}: the Z-vector");
        assert!(
            answer.asymmetry.iter().all(|a| *a <= GATE),
            "{what}: the gate {:?}",
            answer.asymmetry
        );
        assert!(answer.tau <= TAU, "{what}: τ + 2 T is {:e}", answer.tau);
        assert!(answer.mix.iter().all(|x| *x == 0.0), "{what}: a mix");
        for axis in 0..3 {
            let sum: f64 = d.iter().skip(axis).step_by(3).sum();
            assert!(
                sum.abs() <= TRANSLATION,
                "{what}: axis {axis} sums to {sum:e}"
            );
        }
    }
    (couplings, report.vectors)
}

/// `back`, d_QP, against `d`, d_PQ.
fn is_antisymmetric(d: &[f64], back: &[f64]) {
    let off: Vec<f64> = d.iter().zip(back).map(|(a, b)| a + b).collect();
    let miss = norm(&off) / norm(d);
    println!(
        "d_QP is {miss:.1e} of d_PQ's norm {:.3e} off −d_PQ",
        norm(d)
    );
    assert!(miss <= ANTISYMMETRIC, "d_QP is {miss:e} off −d_PQ");
}

/// `d` = d^XMS_PQ against the committed differences of U contracted with
/// the reference's own T̃, whose signs of the rotated states leave it alone,
/// at the sign of the two states' `vectors` against the reference's.
fn is_the_difference(d: &[f64], p: usize, q: usize, vectors: &[f64]) {
    let doc = json("caspt2_nac/h2co_skew_ccpvdz_sa3.json");
    let theirs = numbers(&doc["vectors"]);
    let n = 3;
    assert_eq!(theirs.len(), n * n, "three states");
    let r = |i: usize, k: usize| theirs[i * n + k];
    let (mut want, mut bar) = (vec![0.0; d.len()], vec![0.0; d.len()]);
    let entries = doc["rotation_coupling"].as_array().expect("a pair each");
    assert_eq!(entries.len(), 3, "every I < J");
    for entry in entries {
        let index =
            |key: &str| usize::try_from(entry[key].as_u64().expect("an index")).expect("a state's");
        let (i, j) = (index("bra"), index("ket"));
        // T̃ and Uᵀ∇U are both antisymmetric: twice the pair I < J.
        let twice = r(i, p) * r(j, q) - r(i, q) * r(j, p);
        let value = numbers(&entry["value"]);
        let error = numbers(&entry["error_estimate"]);
        assert_eq!((value.len(), error.len()), (d.len(), d.len()));
        for at in 0..d.len() {
            want[at] += twice * value[at];
            bar[at] += twice.abs() * error[at];
        }
    }
    let phase: f64 = (0..n)
        .map(|i| vectors[i * n + p] * vectors[i * n + q] * r(i, p) * r(i, q))
        .sum();
    want.iter_mut().for_each(|w| *w *= phase.signum());
    println!(
        "d^XMS_{p}{q} is at most {:.1e} off the differences, whose estimate is at most {:.1e}; \
         the phases' product {phase:.1e}",
        max_abs_diff(d, &want),
        bar.iter().fold(0.0_f64, |l, b| l.max(*b)),
    );
    for (at, ((got, want), bar)) in d.iter().zip(&want).zip(&bar).enumerate() {
        let off = (got - want).abs();
        assert!(
            off <= COMPONENT.max(2.0 * bar),
            "d^XMS_{p}{q}: component {at} is {got}, {off:e} off the difference {want}"
        );
    }
}

/// States 1 and 2, which the water's plane lets mix.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_doublets_rotation_passes_the_gate_and_is_antisymmetric() {
    let (d, _) = rotations(&DOUBLET, &[(1, 2), (2, 1)]);
    is_antisymmetric(&d[0], &d[1]);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_pairs_rotation_is_the_difference_of_u() {
    if fast_tests() {
        return;
    }
    let (d, vectors) = rotations(&EQUAL, &[(0, 1), (0, 2), (1, 2), (1, 0), (2, 0), (2, 1)]);
    is_the_difference(&d[0], 0, 1, &vectors);
    is_the_difference(&d[1], 0, 2, &vectors);
    is_the_difference(&d[2], 1, 2, &vectors);
    for k in 0..3 {
        is_antisymmetric(&d[k], &d[k + 3]);
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_rotation_at_unequal_weights_passes_the_gate_and_is_antisymmetric() {
    if fast_tests() {
        return;
    }
    let (d, _) = rotations(&UNEQUAL, &[(0, 2), (2, 0)]);
    is_antisymmetric(&d[0], &d[1]);
}

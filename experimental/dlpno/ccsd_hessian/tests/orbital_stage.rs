//! The orbital stage to first order (#6591), at the harness's point on
//! h2o_dimer at the default thresholds, along two seeded nuclear directions.
//!
//! - **The difference**: every field of the stage along v, the orbitals'
//!   tangent `orbital_response`'s, against the four-point difference of the
//!   stage over displaced SCFs, [`DIFFERENCE_BAR`] of the largest element.
//!   The harness's orbitals are in `orbital_response`'s frame, so those are
//!   compared as they are too.
//! - **The pairing**: the energy's own adjoints of the stage's result with
//!   its tangent, against `orbitals_adjoint`'s of them with the inputs'
//!   tangent, and against `frozen_gradient` along v, [`PAIRING_BAR`]. No pair
//!   is dropped here, so that is the kept pairs' whole derivative.

use fb_core::error_handling::Result;
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ccsd::transform_vv::{LikePairs, PairIntegrals};
use fb_dlpno_ccsd_gradient::frozen::OrbitalStage;
use fb_dlpno_ccsd_gradient::gradient::frozen_gradient;
use fb_dlpno_ccsd_gradient::pairs::Response;
use fb_dlpno_ccsd_hessian::harness::{Point, STEP, capture, direction, load, stencil};
use fb_dlpno_ccsd_hessian::orbital_stage::{OrbitalStageTangent, orbital_stage_tangent};
use fb_dlpno_mp2_hessian::geometry::IntegralsTangent;
use fb_dlpno_mp2_hessian::orbital_response::{ScfReference, orbital_response};
use fb_dlpno_mp2_hessian::orbital_stage::OrbitalInputsTangent;

const DIFFERENCE_BAR: f64 = 1e-7;
const PAIRING_BAR: f64 = 1e-8;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn values(set: &LikePairs) -> Vec<f64> {
    let shells = set.shells.iter().flat_map(|s| &s.values);
    shells.copied().collect()
}

const FIELDS: [&str; 12] = [
    "C_core",
    "C_val",
    "F_ao",
    "C_loc",
    "(i μ̃|K)",
    "(μ̃ ν̃|K)",
    "(i j|K)",
    "P̃",
    "S̃",
    "F̃",
    "F_ij",
    "V",
];

/// The point's orbitals and the stage's result, in [`FIELDS`]' order.
fn outputs(at: &Point<'_>, stage: &OrbitalStage) -> [Vec<f64>; 12] {
    let inputs = &stage.mp2.inputs;
    let slabs: Vec<&[f64]> = inputs.slabs.iter().map(|s| &s.values[..]).collect();
    [
        at.c_core.clone(),
        at.c_val.clone(),
        at.f_ao.clone(),
        stage.mp2.localized.coefficients.clone(),
        slabs.concat(),
        values(&stage.like.pao),
        values(&stage.like.lmo),
        inputs.paos.coefficients.clone(),
        inputs.paos.overlap.clone(),
        inputs.paos.fock.clone(),
        inputs.fock.clone(),
        inputs.metric.clone(),
    ]
}

/// The same along v.
fn tangents(
    orbitals_v: &OrbitalInputsTangent<'_>,
    stage_v: &OrbitalStageTangent,
) -> [Vec<f64>; 12] {
    let mp2 = &stage_v.mp2;
    [
        orbitals_v.c_core.to_vec(),
        orbitals_v.c_val.to_vec(),
        orbitals_v.f_ao.to_vec(),
        mp2.localized.coefficients.clone(),
        mp2.slabs.concat(),
        values(&stage_v.like.pao),
        values(&stage_v.like.lmo),
        mp2.paos.coefficients.clone(),
        mp2.paos.overlap.clone(),
        mp2.paos.fock.clone(),
        mp2.localized.fock.clone(),
        mp2.metric.clone(),
    ]
}

fn like(bar: &PairIntegrals, x: &PairIntegrals) -> f64 {
    dot(&values(&bar.pao), &values(&x.pao)) + dot(&values(&bar.lmo), &values(&x.lmo))
}

#[test]
fn the_stage_along_two_directions() {
    let molecule = load("h2o_dimer").unwrap();
    let choices = capture(&molecule, &CcsdThresholds::default()).unwrap();
    assert!(choices.dropped.pairs.is_empty());
    let point = Point::reference(&molecule, &choices).unwrap();
    let (frozen, integrals) = (&choices.kept, &point.integrals);
    let stage = point.orbital_stage().unwrap();
    let scf = ScfReference::new(&molecule, &point.scf).unwrap();

    // The energy's adjoints of the stage's result, and of its arguments.
    let (inputs, sets) = (&stage.mp2.inputs, &stage.like);
    let pairs = point.pair_stage(inputs, sets).unwrap();
    let t = &pairs.solution.amplitudes;
    let multipliers = point.multipliers(&pairs.equations, t).unwrap();
    let bar = point
        .pairs_adjoint(inputs, sets, &pairs, &multipliers)
        .unwrap();
    let back = point.orbitals_adjoint(&stage, bar.clone()).unwrap();
    let gradient = frozen_gradient(&molecule, &choices, &point.scf, Response::default());
    let gradient = gradient.unwrap().total;

    for seed in [1, 2] {
        let v = direction(&molecule, seed);
        let integrals_v = IntegralsTangent::new(integrals, frozen.mp2.origin, &v);
        let response = orbital_response(&scf, &integrals_v.overlap, &v).unwrap();
        let orbitals_v = OrbitalInputsTangent {
            c_core: &response.c_core,
            c_val: &response.c_val,
            f_ao: &response.f_ao,
        };
        let orbitals = point.orbitals();
        let stage_v = orbital_stage_tangent(
            frozen,
            integrals,
            &orbitals,
            &stage,
            &integrals_v,
            &orbitals_v,
        )
        .unwrap();

        let difference = stencil(&molecule, &v, STEP, |m| -> Result<Vec<f64>> {
            let at = Point::new(m, &choices)?;
            Ok(outputs(&at, &at.orbital_stage()?).concat())
        })
        .unwrap();
        let mut rest = &difference[..];
        for (what, got) in FIELDS.iter().zip(tangents(&orbitals_v, &stage_v)) {
            let (want, tail) = rest.split_at(got.len());
            rest = tail;
            let apart = got.iter().zip(want).map(|(x, y)| (x - y).abs());
            let error = apart.fold(0.0, f64::max) / max_abs(&got);
            println!("{seed} {what:9} {error:.1e}");
            assert!(error <= DIFFERENCE_BAR, "{seed}, {what}: {error:e}");
        }
        assert!(rest.is_empty());

        let mp2 = &stage_v.mp2;
        let forwards = [
            dot(&bar.source.fit.slabs.concat(), &mp2.slabs.concat()),
            like(&bar.source.like, &stage_v.like),
            dot(&bar.paos.overlap, &mp2.paos.overlap),
            dot(&bar.paos.fock, &mp2.paos.fock),
            dot(&bar.fock, &mp2.localized.fock),
            dot(&bar.source.fit.metric, &mp2.metric),
        ];
        assert!(max_abs(&bar.paos.coefficients) == 0.0);
        let backwards = [
            dot(&back.c_core, orbitals_v.c_core),
            dot(&back.c_val, orbitals_v.c_val),
            dot(&back.f_ao, orbitals_v.f_ao),
            dot(&back.overlap, &integrals_v.overlap),
            dot(&back.dipoles, &integrals_v.dipoles),
            dot(&back.gamma, &integrals_v.eri),
            dot(&back.metric, &integrals_v.metric),
        ];
        let largest = max_abs(&forwards).max(max_abs(&backwards));
        let along: f64 = forwards.iter().sum();
        for (what, want) in [
            ("the adjoint", backwards.iter().sum::<f64>()),
            ("the gradient", dot(&gradient, &v)),
        ] {
            let error = (along - want).abs() / want.abs();
            println!("{seed} {along:+.9} against {what} {error:.1e}, largest term {largest:.1e}");
            assert!(error <= PAIRING_BAR, "{seed}, {what}: {error:e}");
        }
    }
}

//! The orbital stage to first order (#6113), at the harness's points on h2o,
//! h2o_dimer and butane at the default thresholds, along two seeded nuclear
//! directions.
//!
//! - **(a)** `PairInputs`' fields along v, the PAOs' three matrices apart,
//!   against the four-point difference of the stage over displaced SCFs,
//!   [`DIFFERENCE_BAR`] of the largest element. `C_core^v`, `C_val^v` and
//!   `F_ao^v` are the same four points' own difference, so an SCF's residual
//!   enters both sides alike, to first order; what is left is the stencil's
//!   h⁴ = 1e-12 of a fifth derivative, and the localizations' 1e-12 rad
//!   over h, 1e-9.
//! - **(b)** seeded adjoints of those fields paired with them, against
//!   `orbitals_adjoint`'s results paired with the inputs' tangents,
//!   [`PAIRING_BAR`] of the largest term: the two Boys solves' 1e-11.

use fb_core::error_handling::Result;
use fb_dlpno_mp2::thresholds::Thresholds;
use fb_dlpno_mp2_gradient::frozen::{Frozen, OrbitalStage};
use fb_dlpno_mp2_gradient::local_fit::FitAdjoint;
use fb_dlpno_mp2_gradient::orbitals::orbitals_adjoint;
use fb_dlpno_mp2_gradient::pao::PaosAdjoint;
use fb_dlpno_mp2_hessian::geometry::IntegralsTangent;
use fb_dlpno_mp2_hessian::harness::{Point, STEP, direction, load, stencil};
use fb_dlpno_mp2_hessian::orbital_stage::{
    OrbitalInputsTangent, OrbitalStageTangent, orbital_stage_tangent,
};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const DIFFERENCE_BAR: f64 = 1e-6;
const PAIRING_BAR: f64 = 1e-8;
const SEEDS: [u64; 2] = [1, 2];

fn uniform(rng: &mut XorShiftRng, len: usize) -> Vec<f64> {
    (0..len).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// The orbitals and the AO Fock matrix at a point, one after another.
fn inputs(at: &Point<'_>) -> Vec<f64> {
    [&at.c_core[..], &at.c_val, &at.f_ao].concat()
}

const FIELDS: [&str; 6] = ["slabs", "P̃", "S̃", "F̃", "F_ij", "V"];

/// `PairInputs`' fields, one after another.
fn outputs(stage: OrbitalStage) -> Vec<f64> {
    let inputs = stage.inputs;
    let mut out = Vec::new();
    for slab in &inputs.slabs {
        out.extend(&slab.values);
    }
    let paos = &inputs.paos;
    for field in [
        &paos.coefficients,
        &paos.overlap,
        &paos.fock,
        &inputs.fock,
        &inputs.metric,
    ] {
        out.extend(field);
    }
    out
}

/// The same fields along v.
fn tangents(stage_v: &OrbitalStageTangent) -> [Vec<f64>; 6] {
    let paos = &stage_v.paos;
    [
        stage_v.slabs.concat(),
        paos.coefficients.clone(),
        paos.overlap.clone(),
        paos.fock.clone(),
        stage_v.localized.fock.clone(),
        stage_v.metric.clone(),
    ]
}

/// `data` in pieces of the given lengths, and nothing over.
fn pieces<const N: usize>(mut data: &[f64], lengths: [usize; N]) -> [&[f64]; N] {
    let out = lengths.map(|n| {
        let (piece, rest) = data.split_at(n);
        data = rest;
        piece
    });
    assert!(data.is_empty());
    out
}

fn check(name: &str) {
    let molecule = load(name).unwrap();
    let frozen = Frozen::capture(&molecule, &Thresholds::default()).unwrap();
    let point = Point::reference(&molecule, &frozen).unwrap();
    let (orbitals, integrals) = (point.orbitals(), &point.integrals);
    let stage = point.orbital_stage().unwrap();
    let mut rng = XorShiftRng::seed_from_u64(6113);
    for seed in SEEDS {
        let v = direction(&molecule, seed);
        let differences = stencil(&molecule, &v, STEP, |m| -> Result<Vec<f64>> {
            let at = Point::new(m, &frozen)?;
            Ok([inputs(&at), outputs(at.orbital_stage()?)].concat())
        })
        .unwrap();
        let split = point.c_core.len() + point.c_val.len() + point.f_ao.len();
        let (of_inputs, of_outputs) = differences.split_at(split);
        let lengths = [point.c_core.len(), point.c_val.len(), point.f_ao.len()];
        let [c_core, c_val, f_ao] = pieces(of_inputs, lengths);
        let orbitals_v = OrbitalInputsTangent {
            c_core,
            c_val,
            f_ao,
        };
        let integrals_v = IntegralsTangent::new(integrals, frozen.origin, &v);
        let stage_v = orbital_stage_tangent(
            &frozen,
            integrals,
            &orbitals,
            &stage,
            &integrals_v,
            &orbitals_v,
        )
        .unwrap();

        let got = tangents(&stage_v);
        let want = pieces(of_outputs, got.each_ref().map(Vec::len));
        for ((what, got), want) in FIELDS.iter().zip(&got).zip(want) {
            let apart = got.iter().zip(want).map(|(x, y)| (x - y).abs());
            let error = apart.fold(0.0, f64::max) / max_abs(got);
            println!("{name:9} {seed} {what:5} {error:.1e}");
            assert!(error <= DIFFERENCE_BAR, "{name} {seed}, {what}: {error:e}");
        }

        // The adjoints of the fields, a triangle's the sum of both orders.
        let fit = FitAdjoint {
            slabs: stage_v
                .slabs
                .iter()
                .map(|s| uniform(&mut rng, s.len()))
                .collect(),
            metric: uniform(&mut rng, integrals.metric.len()),
        };
        let [coefficients, overlap, fock] =
            [(); 3].map(|()| uniform(&mut rng, integrals.overlap.len()));
        let paos = PaosAdjoint {
            coefficients,
            overlap,
            fock,
        };
        let fock_bar = uniform(&mut rng, stage_v.localized.fock.len());
        let forwards = [
            dot(&fit.slabs.concat(), &got[0]),
            dot(&paos.coefficients, &got[1]),
            dot(&paos.overlap, &got[2]),
            dot(&paos.fock, &got[3]),
            dot(&fock_bar, &got[4]),
            dot(&fit.metric, &got[5]),
        ];
        let bar = orbitals_adjoint(&frozen, integrals, &orbitals, &stage, fit, paos, &fock_bar);
        let bar = bar.unwrap();
        let backwards = [
            dot(&bar.c_core, c_core),
            dot(&bar.c_val, c_val),
            dot(&bar.f_ao, f_ao),
            dot(&bar.overlap, &integrals_v.overlap),
            dot(&bar.dipoles, &integrals_v.dipoles),
            dot(&bar.gamma, &integrals_v.eri),
            dot(&bar.metric, &integrals_v.metric),
        ];
        let apart = forwards.iter().sum::<f64>() - backwards.iter().sum::<f64>();
        let error = apart.abs() / max_abs(&forwards).max(max_abs(&backwards));
        println!("{name:9} {seed} pairing {error:.1e}");
        assert!(error <= PAIRING_BAR, "{name} {seed}, pairing: {error:e}");
    }
}

#[test]
fn h2o() {
    check("h2o");
}

#[test]
fn h2o_dimer() {
    check("h2o_dimer");
}

#[test]
fn butane() {
    check("butane");
}

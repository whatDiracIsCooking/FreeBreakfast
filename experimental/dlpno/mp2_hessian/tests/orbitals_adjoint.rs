//! The orbital stage's adjoint to first order (#6116), at the harness's
//! points on h2o, h2o_dimer and butane at the default thresholds, seeded
//! adjoints of `PairInputs`' fields put in.
//!
//! - **(a)** those held, a fixed linear functional: `FrozenAdjoint`'s fields
//!   along seeded nuclear directions, two on the waters and one on butane,
//!   against the four-point difference of `orbitals_adjoint` over displaced
//!   SCFs, elementwise, [`DIFFERENCE_BAR`] of the largest element. The
//!   harness carries each point's core and valence onto the reference's, so
//!   `C̄_core` and `C̄_val` have no free mix left. The orbitals' and `F_ao`'s
//!   tangents are the same four points' difference, so an SCF's residual
//!   enters both sides alike, to first order; the stencil's own h⁴ is 1e-12,
//!   the localizations' 1e-12 rad over h 1e-9 and the multipliers' 1e-11
//!   over h 1e-8.
//! - The adjoints moving: the result is linear in them, so what their
//!   tangents add is `orbitals_adjoint` of those, [`LINEAR_BAR`].
//! - **(c)** the Hessian-vector product of that functional is symmetric,
//!   [`SYMMETRY_BAR`] of its largest term, between every two of the nuclear
//!   directions and a seeded one of the seven arguments themselves, C not
//!   kept orthonormal.

use fb_core::error_handling::Result;
use fb_dlpno_mp2::thresholds::Thresholds;
use fb_dlpno_mp2_gradient::frozen::{Frozen, PairInputs};
use fb_dlpno_mp2_gradient::local_fit::FitAdjoint;
use fb_dlpno_mp2_gradient::orbitals::FrozenAdjoint;
use fb_dlpno_mp2_gradient::pairs::PairsAdjoint;
use fb_dlpno_mp2_gradient::pao::PaosAdjoint;
use fb_dlpno_mp2_hessian::geometry::IntegralsTangent;
use fb_dlpno_mp2_hessian::harness::{Point, STEP, direction, load, stencil};
use fb_dlpno_mp2_hessian::orbital_stage::{OrbitalInputsTangent, orbital_stage_tangent};
use fb_dlpno_mp2_hessian::orbitals_adjoint::{StageAdjoint, StagePoint};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const DIFFERENCE_BAR: f64 = 1e-6;
/// The multipliers' solve, 1e-11, in each of the two results.
const LINEAR_BAR: f64 = 1e-9;
const SYMMETRY_BAR: f64 = 1e-7;
const FIELDS: [&str; 7] = ["C̄_core", "C̄_val", "F̄_ao", "S̄", "M̄", "Γ", "V̄"];

fn uniform(rng: &mut XorShiftRng, len: usize) -> Vec<f64> {
    (0..len).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn symmetric(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    let a = uniform(rng, n * n);
    (0..n * n)
        .map(|k| 0.5 * (a[k] + a[k / n + (k % n) * n]))
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn unit(mut v: Vec<f64>) -> Vec<f64> {
    let norm = dot(&v, &v).sqrt();
    v.iter_mut().for_each(|x| *x /= norm);
    v
}

/// The largest difference over `got`'s largest element.
fn error(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let apart = got.iter().zip(want).map(|(x, y)| (x - y).abs());
    apart.fold(0.0, f64::max) / max_abs(got)
}

/// The stage's seven arguments, or anything in their layouts, in
/// [`FIELDS`]' order.
type Seven = [Vec<f64>; 7];

fn seven(x: FrozenAdjoint) -> Seven {
    [
        x.c_core, x.c_val, x.f_ao, x.overlap, x.dipoles, x.gamma, x.metric,
    ]
}

/// Seeded adjoints of every field of `inputs`.
fn weights(rng: &mut XorShiftRng, inputs: &PairInputs) -> PairsAdjoint {
    let nn = inputs.paos.nao * inputs.paos.nao;
    PairsAdjoint {
        fit: FitAdjoint {
            slabs: (inputs.slabs.iter())
                .map(|s| uniform(rng, s.values.len()))
                .collect(),
            metric: uniform(rng, inputs.metric.len()),
        },
        paos: PaosAdjoint {
            coefficients: uniform(rng, nn),
            overlap: uniform(rng, nn),
            fock: uniform(rng, nn),
        },
        fock: uniform(rng, inputs.fock.len()),
        diagnostics: Vec::new(),
    }
}

/// The adjoints' tangent when they are held.
fn held(like: &PairsAdjoint) -> PairsAdjoint {
    let mut out = like.clone();
    out.fit.slabs.iter_mut().for_each(|s| s.fill(0.0));
    out.fit.metric.fill(0.0);
    out.fock.fill(0.0);
    for x in [
        &mut out.paos.coefficients,
        &mut out.paos.overlap,
        &mut out.paos.fock,
    ] {
        x.fill(0.0);
    }
    out
}

/// The tangent along the direction `along` of the seven arguments, the
/// adjoints put in moving by `pairs_v`.
fn tangent(
    at: &StagePoint<'_>,
    adjoint: &StageAdjoint,
    along: &Seven,
    pairs_v: PairsAdjoint,
) -> Seven {
    let [c_core, c_val, f_ao, overlap, dipoles, eri, metric] = along;
    let orbitals_v = OrbitalInputsTangent {
        c_core,
        c_val,
        f_ao,
    };
    let integrals_v = IntegralsTangent {
        overlap: overlap.clone(),
        dipoles: dipoles.clone(),
        metric: metric.clone(),
        eri: eri.clone(),
    };
    let stage_v = orbital_stage_tangent(
        at.frozen,
        at.integrals,
        &at.orbitals,
        at.stage,
        &integrals_v,
        &orbitals_v,
    )
    .unwrap();
    let PairsAdjoint {
        fit, paos, fock, ..
    } = pairs_v;
    seven(
        adjoint
            .tangent(at, &integrals_v, &orbitals_v, &stage_v, fit, paos, &fock)
            .unwrap(),
    )
}

/// `⟨u, H v⟩` against `⟨v, H u⟩`, relative to the largest term of either.
fn asymmetry([u, v]: [&Seven; 2], [h_u, h_v]: [&Seven; 2]) -> f64 {
    let terms = |a: &Seven, b: &Seven| -> Vec<f64> { (0..7).map(|k| dot(&a[k], &b[k])).collect() };
    let (one, other) = (terms(u, h_v), terms(v, h_u));
    let apart = one.iter().sum::<f64>() - other.iter().sum::<f64>();
    apart.abs() / max_abs(&one).max(max_abs(&other))
}

/// The checks along the nuclear directions of `seeds` and one of the
/// arguments.
fn check(name: &str, seeds: &[u64]) {
    let molecule = load(name).unwrap();
    let frozen = Frozen::capture(&molecule, &Thresholds::default()).unwrap();
    let point = Point::reference(&molecule, &frozen).unwrap();
    let stage = point.orbital_stage().unwrap();
    let mut rng = XorShiftRng::seed_from_u64(6116);
    let w = weights(&mut rng, &stage.inputs);
    let still = held(&w);
    let at = StagePoint {
        frozen: &frozen,
        integrals: &point.integrals,
        orbitals: point.orbitals(),
        stage: &stage,
    };
    let adjoint = StageAdjoint::new(&at, w.fit.clone(), w.paos.clone(), w.fock.clone());

    // Along the nuclei.
    let along_nuclei = |&seed: &u64| {
        let v = direction(&molecule, seed);
        let differences = stencil(&molecule, &v, STEP, |m| -> Result<Vec<f64>> {
            let at = Point::new(m, &frozen)?;
            let bar = at.orbitals_adjoint(&at.orbital_stage()?, w.clone())?;
            let inputs = [&at.c_core[..], &at.c_val, &at.f_ao].concat();
            Ok([inputs, seven(bar).concat()].concat())
        })
        .unwrap();
        let mut rest = &differences[..];
        let mut take = |n: usize| {
            let (piece, tail) = rest.split_at(n);
            rest = tail;
            piece.to_vec()
        };
        let integrals_v = IntegralsTangent::new(&point.integrals, frozen.origin, &v);
        let along = [
            take(point.c_core.len()),
            take(point.c_val.len()),
            take(point.f_ao.len()),
            integrals_v.overlap,
            integrals_v.dipoles,
            integrals_v.eri,
            integrals_v.metric,
        ];
        let got = tangent(&at, &adjoint, &along, still.clone());
        let mut worst = Vec::new();
        for (what, got) in FIELDS.iter().zip(&got) {
            let want = take(got.len());
            if *what == "V̄" {
                // Passed through, and held.
                assert!(max_abs(got) == 0.0 && max_abs(&want) == 0.0, "{name}, V̄");
            } else {
                worst.push((what, error(got, &want)));
            }
        }
        for (what, error) in worst {
            println!("{name:9} {seed} {what:7} {error:.1e}");
            assert!(error <= DIFFERENCE_BAR, "{name} {seed}, {what}: {error:e}");
        }
        (along, got)
    };
    let mut runs: Vec<(Seven, Seven)> = seeds.iter().map(along_nuclei).collect();

    // The adjoints moving too.
    let (u, h_u) = &runs[0];
    let w_v = weights(&mut rng, &stage.inputs);
    let both = tangent(&at, &adjoint, u, w_v.clone());
    let added = seven(point.orbitals_adjoint(&stage, w_v).unwrap());
    for (k, what) in FIELDS.iter().enumerate() {
        let sum: Vec<f64> = h_u[k].iter().zip(&added[k]).map(|(a, b)| a + b).collect();
        let error = error(&both[k], &sum);
        println!("{name:9} moving {what:7} {error:.1e}");
        assert!(error <= LINEAR_BAR, "{name}, moving, {what}: {error:e}");
    }

    // Along the arguments themselves, and the products of every two.
    let nao = frozen.nao();
    let free = [
        uniform(&mut rng, u[0].len()),
        uniform(&mut rng, u[1].len()),
        symmetric(&mut rng, nao),
        symmetric(&mut rng, nao),
        (0..3).flat_map(|_| symmetric(&mut rng, nao)).collect(),
        uniform(&mut rng, u[5].len()),
        uniform(&mut rng, u[6].len()),
    ]
    .map(unit);
    let product = tangent(&at, &adjoint, &free, still);
    runs.push((free, product));
    for (b, (v, h_v)) in runs.iter().enumerate() {
        for (a, (u, h_u)) in runs[..b].iter().enumerate() {
            let error = asymmetry([u, v], [h_u, h_v]);
            println!("{name:9} asymmetry of directions {a} and {b}: {error:.1e}");
            assert!(error <= SYMMETRY_BAR, "{name}, {a} and {b}: {error:e}");
        }
    }
}

#[test]
fn h2o() {
    check("h2o", &[1, 2]);
}

#[test]
fn h2o_dimer() {
    check("h2o_dimer", &[1, 2]);
}

#[test]
fn butane() {
    check("butane", &[1]);
}

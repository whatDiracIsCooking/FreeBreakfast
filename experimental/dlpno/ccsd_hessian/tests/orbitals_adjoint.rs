//! The orbital stage's adjoint to first order (#6592), at the harness's point
//! on h2o_dimer at the default thresholds, seeded adjoints of everything the
//! pair stage reads put in, along two seeded nuclear directions.
//!
//! - **The difference**: with the adjoints held, [`FrozenAdjoint`]'s fields
//!   along v, the orbitals' tangent `orbital_response`'s, against the
//!   four-point difference of `orbitals_adjoint` over displaced SCFs,
//!   [`DIFFERENCE_BAR`] of the largest element.
//! - **The adjoints moving**: the result is linear in them, so what their
//!   tangents add is `orbitals_adjoint` of those, [`LINEAR_BAR`].
//! - **MP2's**: with the like-index sets' adjoints and their tangents zero it
//!   is `mp2_hessian::orbitals_adjoint`'s, [`MP2_BAR`].
//! - **The split**: what [`StageAdjoint::right_hand_side`] leaves out of
//!   `⟨u, H v⟩` is `−⟨r^v, κ^u⟩`, and that product is symmetric in u and v,
//!   [`SPLIT_BAR`] of the largest term.

use fb_core::error_handling::Result;
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ccsd::transform_vv::PairIntegrals;
use fb_dlpno_ccsd_gradient::blocks::SourceAdjoint;
use fb_dlpno_ccsd_gradient::frozen::OrbitalStage;
use fb_dlpno_ccsd_gradient::pairs::PairsAdjoint;
use fb_dlpno_ccsd_hessian::harness::{Point, STEP, capture, direction, load, stencil};
use fb_dlpno_ccsd_hessian::orbital_stage::{OrbitalStageTangent, orbital_stage_tangent};
use fb_dlpno_ccsd_hessian::orbitals_adjoint::{StageAdjoint, StagePoint};
use fb_dlpno_mp2_gradient::local_fit::FitAdjoint;
use fb_dlpno_mp2_gradient::orbitals::FrozenAdjoint;
use fb_dlpno_mp2_gradient::pao::PaosAdjoint;
use fb_dlpno_mp2_hessian::geometry::IntegralsTangent;
use fb_dlpno_mp2_hessian::orbital_response::{OrbitalResponse, ScfReference, orbital_response};
use fb_dlpno_mp2_hessian::orbital_stage::OrbitalInputsTangent;
use fb_dlpno_mp2_hessian::orbitals_adjoint as mp2;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const DIFFERENCE_BAR: f64 = 1e-7;
/// The localization's multipliers, 1e-11, in each of the two results.
const LINEAR_BAR: f64 = 1e-9;
const MP2_BAR: f64 = 1e-12;
/// The same multipliers, and the coupled-perturbed orbitals.
const SPLIT_BAR: f64 = 1e-8;
const FIELDS: [&str; 7] = ["C̄_core", "C̄_val", "F̄_ao", "S̄", "M̄", "Γ", "V̄"];

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// The largest difference over `got`'s largest element.
fn relative(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let apart = got.iter().zip(want).map(|(x, y)| (x - y).abs());
    let apart = apart.fold(0.0, f64::max);
    if apart == 0.0 {
        0.0
    } else {
        apart / max_abs(got)
    }
}

fn seven(x: FrozenAdjoint) -> [Vec<f64>; 7] {
    [
        x.c_core, x.c_val, x.f_ao, x.overlap, x.dipoles, x.gamma, x.metric,
    ]
}

/// `sets` with every value seeded, or zero.
fn filled(sets: &PairIntegrals, mut value: impl FnMut() -> f64) -> PairIntegrals {
    let mut out = sets.clone();
    for shell in out.pao.shells.iter_mut().chain(&mut out.lmo.shells) {
        shell.values.fill_with(&mut value);
    }
    out
}

/// Adjoints of every field the pair stage reads, `value` an element.
fn weights(stage: &OrbitalStage, mut value: impl FnMut() -> f64) -> PairsAdjoint {
    let inputs = &stage.mp2.inputs;
    let nn = inputs.paos.nao * inputs.paos.nao;
    let mut of = |n: usize| -> Vec<f64> { (0..n).map(|_| value()).collect() };
    let fit = FitAdjoint {
        slabs: inputs.slabs.iter().map(|s| of(s.values.len())).collect(),
        metric: of(inputs.metric.len()),
    };
    let paos = PaosAdjoint {
        coefficients: of(nn),
        overlap: of(nn),
        fock: of(nn),
    };
    let fock = of(inputs.fock.len());
    PairsAdjoint {
        source: SourceAdjoint {
            fit,
            like: filled(&stage.like, value),
        },
        paos,
        fock,
        diagnostics: Vec::new(),
    }
}

/// One direction's tangents of the arguments and of the stage.
struct Along {
    integrals: IntegralsTangent,
    response: OrbitalResponse,
    stage: OrbitalStageTangent,
}

impl Along {
    fn orbitals(&self) -> OrbitalInputsTangent<'_> {
        OrbitalInputsTangent {
            c_core: &self.response.c_core,
            c_val: &self.response.c_val,
            f_ao: &self.response.f_ao,
        }
    }

    /// `⟨x̄, x^v⟩`, term by term.
    fn terms(&self, bar: &[Vec<f64>; 7]) -> Vec<f64> {
        let (r, i) = (&self.response, &self.integrals);
        let moved = [
            &r.c_core, &r.c_val, &r.f_ao, &i.overlap, &i.dipoles, &i.eri, &i.metric,
        ];
        bar.iter().zip(moved).map(|(x, v)| dot(x, v)).collect()
    }
}

#[test]
fn the_tangent_along_two_directions() {
    let molecule = load("h2o_dimer").unwrap();
    let choices = capture(&molecule, &CcsdThresholds::default()).unwrap();
    let point = Point::reference(&molecule, &choices).unwrap();
    let (frozen, integrals) = (&choices.kept, &point.integrals);
    let stage = point.orbital_stage().unwrap();
    let scf = ScfReference::new(&molecule, &point.scf).unwrap();
    let mut rng = XorShiftRng::seed_from_u64(6592);
    let w = weights(&stage, || rng.random_range(-1.0..1.0));
    let still = weights(&stage, || 0.0);
    let at = StagePoint {
        frozen,
        integrals,
        orbitals: point.orbitals(),
        stage: &stage,
    };
    let new =
        |w: &PairsAdjoint| StageAdjoint::new(&at, w.source.clone(), w.paos.clone(), w.fock.clone());
    let adjoint = new(&w);
    let tangent = |adjoint: &StageAdjoint, along: &Along, w_v: PairsAdjoint| {
        let (i, o) = (&along.integrals, along.orbitals());
        let out = adjoint.tangent(&at, i, &o, &along.stage, w_v.source, w_v.paos, &w_v.fock);
        seven(out.unwrap())
    };

    let mut runs = Vec::new();
    for seed in [1, 2] {
        let v = direction(&molecule, seed);
        let integrals_v = IntegralsTangent::new(integrals, frozen.mp2.origin, &v);
        let response = orbital_response(&scf, &integrals_v.overlap, &v).unwrap();
        let orbitals_v = OrbitalInputsTangent {
            c_core: &response.c_core,
            c_val: &response.c_val,
            f_ao: &response.f_ao,
        };
        let stage_v = orbital_stage_tangent(
            frozen,
            integrals,
            &at.orbitals,
            &stage,
            &integrals_v,
            &orbitals_v,
        )
        .unwrap();
        let along = Along {
            integrals: integrals_v,
            stage: stage_v,
            response,
        };

        let difference = stencil(&molecule, &v, STEP, |m| -> Result<Vec<f64>> {
            let at = Point::new(m, &choices)?;
            let bar = at.orbitals_adjoint(&at.orbital_stage()?, w.clone())?;
            Ok(seven(bar).concat())
        })
        .unwrap();
        let got = tangent(&adjoint, &along, still.clone());
        let mut rest = &difference[..];
        for (what, got) in FIELDS.iter().zip(&got) {
            let (want, tail) = rest.split_at(got.len());
            rest = tail;
            // The metric's is passed through, and held.
            let error = relative(got, want);
            println!("{seed} {what:7} {error:.1e}");
            assert!(error <= DIFFERENCE_BAR, "{seed}, {what}: {error:e}");
        }
        assert!(rest.is_empty());
        runs.push((along, got));
    }
    let along = &runs[0].0;

    // The adjoints moving too.
    let w_v = weights(&stage, || rng.random_range(-1.0..1.0));
    let both = tangent(&adjoint, along, w_v.clone());
    let added = seven(point.orbitals_adjoint(&stage, w_v.clone()).unwrap());
    for (k, what) in FIELDS.iter().enumerate() {
        let held = runs[0].1[k].iter().zip(&added[k]);
        let sum: Vec<f64> = held.map(|(a, b)| a + b).collect();
        let error = relative(&both[k], &sum);
        println!("moving {what:7} {error:.1e}");
        assert!(error <= LINEAR_BAR, "moving, {what}: {error:e}");
    }

    // Without the like-index sets.
    let without = |w: &PairsAdjoint| {
        let mut out = w.clone();
        out.source.like = filled(&stage.like, || 0.0);
        out
    };
    let (w_half, w_half_v) = (without(&w), without(&w_v));
    let got = tangent(&new(&w_half), along, w_half_v.clone());
    let of_mp2 = mp2::StagePoint {
        frozen: &frozen.mp2,
        integrals,
        orbitals: point.orbitals(),
        stage: &stage.mp2,
    };
    let bar = mp2::StageAdjoint::new(&of_mp2, w_half.source.fit, w_half.paos, w_half.fock);
    let want = bar
        .tangent(
            &of_mp2,
            &along.integrals,
            &along.orbitals(),
            &along.stage.mp2,
            w_half_v.source.fit,
            w_half_v.paos,
            &w_half_v.fock,
        )
        .unwrap();
    for ((what, got), want) in FIELDS.iter().zip(&got).zip(seven(want)) {
        let error = relative(got, &want);
        println!("MP2's {what:7} {error:.1e}");
        assert!(error <= MP2_BAR, "MP2's, {what}: {error:e}");
    }

    // The product with every solve made, and split.
    let [(u, h_u), (v, h_v)] = &runs[..] else {
        unreachable!("two directions");
    };
    let (one, other) = (u.terms(h_v), v.terms(h_u));
    let largest = max_abs(&one).max(max_abs(&other));
    let whole: f64 = one.iter().sum();
    let symmetry = (whole - other.iter().sum::<f64>()).abs() / largest;
    let (i, o) = (&v.integrals, v.orbitals());
    let (partial, right) = adjoint
        .right_hand_side(&at, i, &o, &v.stage, still.source, still.paos, &still.fock)
        .unwrap();
    let left_out = -dot(&right, &u.stage.mp2.localized.turn);
    let partial: f64 = u.terms(&seven(partial)).iter().sum();
    let split = (partial + left_out - whole).abs() / largest;
    println!(
        "⟨u, H v⟩ {whole:.6}, left out {left_out:.6}: symmetric to {symmetry:.1e}, split to {split:.1e}"
    );
    assert!(left_out.abs() > 1e-4 * largest, "the multipliers matter");
    assert!(symmetry <= SPLIT_BAR && split <= SPLIT_BAR);
}

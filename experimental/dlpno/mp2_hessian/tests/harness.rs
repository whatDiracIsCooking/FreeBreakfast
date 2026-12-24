//! The harness (#6093): the golden, the stencil, and the converged points.
//!
//! - **The golden**: its asymmetry and its translation sum rule on either
//!   index, computed here from the matrix, [`GOLDEN_BAR`].
//! - **(a)**, zero thresholds: [`gradient_difference`] over every coordinate
//!   of h2o against the golden, [`BAR`].
//! - **The step**, the defaults: h2o_dimer's difference at h and at 2h along
//!   two seeded directions, [`BAR`].
//! - **A point**: its stages chained are the frozen energy and its adjoint
//!   at the SCF's own canonical orbitals, and its orbitals and LMOs are
//!   smooth in h, the former in the frame `U^v = −½ Cᵀ S^v C`.

use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::thresholds::Thresholds;
use fb_dlpno_mp2_gradient::frozen::{Frozen, OrbitalInputs};
use fb_dlpno_mp2_gradient::gradient::RESIDUAL_TOLERANCE;
use fb_dlpno_mp2_gradient::orbitals::frozen_adjoint;
use fb_dlpno_mp2_gradient::pairs::PnoResponse;
use fb_dlpno_mp2_hessian::harness::{
    Point, STEP, canonical_hessian, difference, direction, gradient_difference, load, moved,
    stencil,
};

/// Hartree/bohr²: the golden's Richardson error, `docs/mp2_hessian.md`'s bar
/// for the same generator, and above the stencil's 1e-10 and the SCFs'
/// 1e-9 residuals, a hundredth of which reaches a gradient, over the step.
const BAR: f64 = 1e-7;
/// Hartree/bohr²: the golden's own asymmetry and sum rule.
const GOLDEN_BAR: f64 = 1e-7;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn max_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0, |m, (x, y)| m.max((x - y).abs()))
}

fn transposed(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n).map(|at| a[at / n + n * (at % n)]).collect()
}

#[test]
fn the_goldens_are_symmetric_and_translation_invariant() {
    for name in ["h2o", "h2o_dimer"] {
        let golden = canonical_hessian(name).unwrap();
        let n = golden.hessian.len().isqrt();
        let transpose = transposed(&golden.hessian, n);
        let asymmetry = max_difference(&golden.hessian, &transpose);
        // Every column's sum over the atoms, an axis at a time.
        let sum_rule = [&golden.hessian, &transpose]
            .iter()
            .flat_map(|h| h.chunks_exact(n))
            .flat_map(|column| (0..3).map(|k| column.iter().skip(k).step_by(3).sum::<f64>()))
            .fold(0.0_f64, |m, x| m.max(x.abs()));
        println!("{name:10} asymmetry {asymmetry:.1e}, sum rule {sum_rule:.1e}");
        assert!(asymmetry <= GOLDEN_BAR && sum_rule <= GOLDEN_BAR, "{name}");
        // The file's own numbers are this matrix's, to the sums' rounding.
        assert!((asymmetry - golden.asymmetry).abs() <= 1e-13, "{name}");
        assert!((sum_rule - golden.sum_rule).abs() <= 1e-13, "{name}");
    }
}

/// `(1 + h)^p` at h = 0 has the derivative p: exact to p = 4, to the
/// rounding of 1e-16 over the step, and off by `4 h⁴` at p = 5
/// (`h⁴ f⁽⁵⁾ / 30`, `f⁽⁵⁾ = 120`). Read through the moved molecule, so the
/// step is in bohr along v.
#[test]
fn the_stencil_is_exact_on_a_quartic() {
    let h2o = load("h2o").unwrap();
    let v = direction(&h2o, 1);
    assert!((dot(&v, &v) - 1.0).abs() < 1e-14);
    let origin = positions(&h2o);
    let h = 0.1;
    let slopes = stencil(&h2o, &v, h, |m| {
        let shift: Vec<f64> = positions(m)
            .iter()
            .zip(&origin)
            .map(|(a, b)| a - b)
            .collect();
        Ok((0..=5).map(|p| (1.0 + dot(&shift, &v)).powi(p)).collect())
    })
    .unwrap();
    for (p, slope) in slopes.iter().enumerate() {
        let want = p as f64 - if p == 5 { 4.0 * h.powi(4) } else { 0.0 };
        assert!((slope - want).abs() < 1e-13, "{p}: {slope}");
    }
}

fn positions(test: &fb_dlpno_mp2_hessian::harness::TestMolecule) -> Vec<f64> {
    test.molecule
        .atoms()
        .iter()
        .flat_map(|a| [a.position.x, a.position.y, a.position.z])
        .collect()
}

#[test]
fn the_difference_is_the_golden_at_zero_thresholds() {
    let h2o = load("h2o").unwrap();
    let frozen = Frozen::capture(&h2o, &Thresholds::zero()).unwrap();
    let point = Point::reference(&h2o, &frozen).unwrap();
    let golden = canonical_hessian("h2o").unwrap().hessian;
    let n = golden.len().isqrt();
    let mut hessian = Vec::with_capacity(n * n);
    for y in 0..n {
        let mut v = vec![0.0; n];
        v[y] = 1.0;
        hessian.extend(gradient_difference(&point, &v, STEP).unwrap());
    }
    let error = max_difference(&hessian, &golden);
    let asymmetry = max_difference(&hessian, &transposed(&hessian, n));
    println!(
        "h2o (a) {error:.1e} of {:.2e}, asymmetry {asymmetry:.1e}",
        max_abs(&golden)
    );
    assert!(error <= BAR, "{error:e}");
}

#[test]
fn the_step_is_converged_at_the_defaults() {
    let dimer = load("h2o_dimer").unwrap();
    let frozen = Frozen::capture(&dimer, &Thresholds::default()).unwrap();
    let point = Point::reference(&dimer, &frozen).unwrap();
    for seed in [1, 2] {
        let v = direction(&dimer, seed);
        let [one, two] = [STEP, 2.0 * STEP].map(|h| gradient_difference(&point, &v, h).unwrap());
        let error = max_difference(&one, &two);
        println!(
            "h2o_dimer direction {seed}: h against 2h {error:.1e} of {:.2e}",
            max_abs(&one)
        );
        assert!(error <= BAR, "{seed}: {error:e}");
    }
}

/// At a displaced point the four stages, chained, against
/// `frozen_adjoint` at the SCF's canonical orbitals: what does not depend
/// on the mix within either block of orbitals is the same.
///
/// The bar, 1e-8 of the largest element: an adjoint is first order in the
/// residual, 1e-13, and in the orbitals' rounding, 1e-15, and the steepest
/// thing either meets is a pair's occupation gap, down to 1.9e-9 on the
/// dimer at the defaults (#6117), which can cost them seven digits.
#[test]
fn a_points_stages_are_the_frozen_adjoint() {
    let dimer = load("h2o_dimer").unwrap();
    let frozen = Frozen::capture(&dimer, &Thresholds::default()).unwrap();
    let away = moved(&dimer, &direction(&dimer, 1), 2.0 * STEP);
    let point = Point::new(&away, &frozen).unwrap();
    let stage = point.orbital_stage().unwrap();
    let pairs = point.pair_stage(&stage.inputs).unwrap();
    let energy = pairs.energy();
    let back = point.pairs_adjoint(&stage.inputs, &pairs).unwrap();
    let got = point.orbitals_adjoint(&stage, back).unwrap();

    let canonical = OrbitalInputs {
        c_core: &point.scf.c[..point.c_core.len()],
        c_val: point.scf.valence(),
        f_ao: &point.f_ao,
    };
    let want = frozen_adjoint(
        &frozen,
        &point.integrals,
        &canonical,
        RESIDUAL_TOLERANCE,
        PnoResponse::Relaxed,
    )
    .unwrap();
    println!("energy {:.1e}", (energy - want.energy).abs());
    assert!((energy - want.energy).abs() <= 1e-12);
    let want = want.adjoint;
    for (name, got, want) in [
        ("F_ao", &got.f_ao, &want.f_ao),
        ("S", &got.overlap, &want.overlap),
        ("dipoles", &got.dipoles, &want.dipoles),
        ("(mn|K)", &got.gamma, &want.gamma),
        ("(K|L)", &got.metric, &want.metric),
    ] {
        let error = max_difference(got, want) / max_abs(want);
        println!("{name:8} {error:.1e}");
        assert!(error <= 1e-8, "{name}: {error:e}");
    }
}

/// Along a direction, `Cᵀ S C^v` within the core and within the valence is
/// `−½ Cᵀ S^v C`, and the LMOs move smoothly, their order and signs the
/// reference's: element by element the same derivative at h and 2h.
///
/// The frame holds at every h by construction, whatever the SCF's
/// residual, so its bar is the stencil's rounding: 1e-14 over the step,
/// 1e-11, over 48 AOs, 1e-9. The LMOs' is the SCF's residual, 1e-9, over
/// the step, 1e-6.
#[test]
fn a_points_orbitals_follow_the_direction() {
    let dimer = load("h2o_dimer").unwrap();
    let frozen = Frozen::capture(&dimer, &Thresholds::default()).unwrap();
    let here = Point::reference(&dimer, &frozen).unwrap();
    let nao = frozen.nao();
    let n = here.c_val.len() / nao;
    assert!(max_difference(&here.c_val, here.scf.valence()) <= 1e-12);
    let v = direction(&dimer, 2);
    let sizes = [here.c_core.len(), here.c_val.len(), nao * nao];
    let at = |h: f64| {
        let values = stencil(&dimer, &v, h, |m| {
            let p = Point::new(m, &frozen)?;
            let lmos = p.orbital_stage()?.localized.coefficients;
            Ok([p.c_core, p.c_val, p.integrals.overlap, lmos].concat())
        })
        .unwrap();
        let (core, rest) = values.split_at(sizes[0]);
        let (val, rest) = rest.split_at(sizes[1]);
        let (s, lmos) = rest.split_at(sizes[2]);
        [core, val, s, lmos].map(<[f64]>::to_vec)
    };
    let [core_v, val_v, s_v, lmos_v] = at(STEP);
    for (block, c, c_v) in [
        ("core", &here.c_core, core_v),
        ("valence", &here.c_val, val_v),
    ] {
        let shape = (nao, c.len() / nao);
        let within = |s: &[f64], c_right: &[f64]| {
            let half = matmul(s, (nao, nao), false, c_right, shape, false);
            matmul(c, shape, true, &half, shape, false)
        };
        let u = within(&here.integrals.overlap, &c_v);
        let half: Vec<f64> = within(&s_v, c).iter().map(|x| -0.5 * x).collect();
        let error = max_difference(&u, &half);
        println!("{block:7} frame {error:.1e} of {:.1e}", max_abs(&u));
        assert!(error <= 1e-9, "{block}: {error:e}");
    }
    let [.., wide] = at(2.0 * STEP);
    let error = max_difference(&lmos_v, &wide) / max_abs(&lmos_v);
    println!("{n} LMOs, h against 2h {error:.1e}");
    assert!(error <= 1e-6, "{error:e}");
}

#[test]
fn a_difference_is_element_by_element() {
    // f(h) = (h, 7, h²) at −2h, −h, h, 2h of h = ½.
    let f = |x: f64| vec![x, 7.0, x * x];
    assert_eq!(
        difference(&[f(-1.0), f(-0.5), f(0.5), f(1.0)], 0.5),
        [1.0, 0.0, 0.0]
    );
}

//! The converged CCSD points (#6575), on h2o_dimer.
//!
//! - **A point's stages**, chained by its methods, against
//!   [`frozen_gradient`] of the point's SCF: each part of the energy,
//!   [`ENERGY_BAR`], and each term of the gradient, [`ADJOINT_BAR`]. A term is
//!   one adjoint contracted with one integral's derivative, so an error in one
//!   shows by name. At the reference, and at a displaced point, where the
//!   carried orbitals are not the SCF's.
//! - **A point's orbitals and LMOs** are smooth along a direction, h against
//!   2h, [`ORBITAL_BAR`], and in the frame `U^v = −½ Cᵀ S^v C`,
//!   [`FRAME_BAR`].
//! - **The step**: the difference at h against 2h along two seeded directions
//!   at the defaults, [`STEP_BAR`].

use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ccsd_gradient::gradient::{frozen_gradient, geometry_gradient};
use fb_dlpno_ccsd_gradient::pairs::Response;
use fb_dlpno_ccsd_hessian::harness::{
    Point, SCF_TOLERANCE, STEP, capture, direction, gradient_difference, load, moved, stencil,
};
use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2_gradient::orbitals::FrozenAdjoint;

/// Hartree.
const ENERGY_BAR: f64 = 1e-12;
/// Relative to a term's largest element: the solves' 1e-12 over the smallest
/// gap.
const ADJOINT_BAR: f64 = 1e-8;
/// Hartree/bohr²: the SCF's and the solves' 1e-12, and the truncation where a
/// gap is 5.9e-9, over the step.
const STEP_BAR: f64 = 1e-7;
/// The frame holds at every h by construction, so what is left is rounding:
/// 1e-14 over the step, over 48 AOs.
const FRAME_BAR: f64 = 1e-9;
/// Relative: the SCF's residual, [`SCF_TOLERANCE`], over the step and the
/// orbitals' gap, with the stencil's truncation, h⁴.
const ORBITAL_BAR: f64 = 1e-7;

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn max_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0, |m, (x, y)| m.max((x - y).abs()))
}

/// The adjoint of the canonical orbitals `c` from `bar`, that of `C R`: with
/// `R = Cᵀ S (C R)`, `C̄ = bar Rᵀ`.
fn turned_back(point: &Point<'_>, c: &[f64], carried: &[f64], bar: &[f64]) -> Vec<f64> {
    let nao = point.scf.nao;
    let n = c.len() / nao;
    let half = matmul(
        &point.integrals.overlap,
        (nao, nao),
        false,
        carried,
        (nao, n),
        false,
    );
    let r = matmul(c, (nao, n), true, &half, (nao, n), false);
    matmul(bar, (nao, n), false, &r, (n, n), true)
}

/// The energies' and the terms' errors at `point`, held to their bars.
fn check_stages(label: &str, point: &Point<'_>) {
    let response = Response::default();
    let want = frozen_gradient(&point.molecule, point.choices, &point.scf, response).unwrap();

    let stage = point.orbital_stage().unwrap();
    let (inputs, like) = (&stage.mp2.inputs, &stage.like);
    let pairs = point.pair_stage(inputs, like).unwrap();
    let t = &pairs.solution.amplitudes;
    let multipliers = point.multipliers(&pairs.equations, t).unwrap();
    let back = point
        .pairs_adjoint(inputs, like, &pairs, &multipliers)
        .unwrap();
    let kept = point.orbitals_adjoint(&stage, back).unwrap();
    let dropped = point.dropped().unwrap();

    let e = &want.energy;
    let energies = [
        ("strong", pairs.e_strong, e.strong),
        ("weak", pairs.e_weak, e.weak),
        ("ΔE_PNO", pairs.delta_e_pno, e.pno),
        ("ΔE_crude", dropped.energy, e.crude),
        ("total", pairs.energy() + dropped.energy, e.total()),
    ];
    for (name, got, want) in energies {
        let error = (got - want).abs();
        println!("{label}, {name}: {error:.1e} Eh");
        assert!(error <= ENERGY_BAR, "{label}, {name}: {error:e}");
    }

    // The same amplitudes from the stage left unsolved.
    let unsolved = point.unsolved(inputs, like).unwrap();
    assert_eq!(unsolved.solution.iterations, 0);
    let start = unsolved.solution.amplitudes;
    let again = point.amplitudes(&unsolved.equations, start).unwrap();
    let error = (unsolved.equations.energy(&again.amplitudes) - e.strong).abs();
    println!("{label}, strong, solved apart: {error:.1e} Eh");
    assert!(error <= ENERGY_BAR, "{label}: {error:e}");

    let sum = |x: &[f64], y: &[f64]| -> Vec<f64> { x.iter().zip(y).map(|(x, y)| x + y).collect() };
    let of = &dropped.adjoint;
    let c_core = sum(&kept.c_core, &of.c_core);
    let c_val = sum(&kept.c_val, &of.c_val);
    let scf = &point.scf;
    let adjoint = FrozenAdjoint {
        c_core: turned_back(point, &scf.c[..c_core.len()], &point.c_core, &c_core),
        c_val: turned_back(point, scf.valence(), &point.c_val, &c_val),
        f_ao: sum(&kept.f_ao, &of.f_ao),
        overlap: sum(&kept.overlap, &of.overlap),
        dipoles: sum(&kept.dipoles, &of.dipoles),
        gamma: sum(&kept.gamma, &of.gamma),
        metric: sum(&kept.metric, &of.metric),
    };
    let origin = point.choices.kept.mp2.origin;
    let got = geometry_gradient(&point.molecule, scf, &point.integrals, origin, &adjoint).unwrap();
    for ((name, got), (_, want)) in got.terms().iter().zip(want.geometry.terms()) {
        let error = max_difference(got, want) / max_abs(want);
        println!("{label}, {name}: {error:.1e} of {:.1e}", max_abs(want));
        assert!(error <= ADJOINT_BAR, "{label}, {name}: {error:e}");
    }
}

/// At the defaults, and with every class of pair: `t_cut_pairs` = 1e-3 drops
/// nine.
#[test]
fn a_points_stages_are_the_frozen_gradients() {
    let dimer = load("h2o_dimer").unwrap();
    let choices = capture(&dimer, &CcsdThresholds::default()).unwrap();
    check_stages("reference", &Point::reference(&dimer, &choices).unwrap());

    let choices = capture(&dimer, &CcsdThresholds::with_pairs(1e-3)).unwrap();
    assert!(!choices.dropped.pairs.is_empty());
    let away = moved(&dimer, &direction(&dimer, 1), 2.0 * STEP);
    let point = Point::new(&away, &choices).unwrap();
    assert!(max_difference(&point.c_val, point.scf.valence()) > 1e-3);
    check_stages("displaced", &point);
}

#[test]
fn a_points_orbitals_follow_the_direction() {
    let dimer = load("h2o_dimer").unwrap();
    let choices = capture(&dimer, &CcsdThresholds::default()).unwrap();
    let here = Point::reference(&dimer, &choices).unwrap();
    // The captured SCF and a point's own are one to its tolerance.
    let again = Point::new(&dimer, &choices).unwrap();
    let apart = max_difference(&here.c_val, &again.c_val);
    println!("the reference's own SCF again: {apart:.1e}");
    assert!(apart <= 100.0 * SCF_TOLERANCE, "{apart:e}");

    let nao = here.scf.nao;
    let v = direction(&dimer, 2);
    let sizes = [here.c_core.len(), here.c_val.len(), nao * nao];
    let at = |h: f64| {
        let values = stencil(&dimer, &v, h, |m| {
            let p = Point::new(m, &choices)?;
            let lmos = p.orbital_stage()?.mp2.localized.coefficients;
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
        ("core", &here.c_core, &core_v),
        ("valence", &here.c_val, &val_v),
    ] {
        let shape = (nao, c.len() / nao);
        let within = |s: &[f64], c_right: &[f64]| {
            let half = matmul(s, (nao, nao), false, c_right, shape, false);
            matmul(c, shape, true, &half, shape, false)
        };
        let u = within(&here.integrals.overlap, c_v);
        let half: Vec<f64> = within(&s_v, c).iter().map(|x| -0.5 * x).collect();
        let error = max_difference(&u, &half);
        println!("{block:7} frame {error:.1e} of {:.1e}", max_abs(&u));
        assert!(error <= FRAME_BAR, "{block}: {error:e}");
    }
    let [core_2, val_2, _, lmos_2] = at(2.0 * STEP);
    for (what, one, two) in [
        ("core", core_v, core_2),
        ("valence", val_v, val_2),
        ("LMOs", lmos_v, lmos_2),
    ] {
        let error = max_difference(&one, &two) / max_abs(&one);
        println!("{what:7} h against 2h {error:.1e}");
        assert!(error <= ORBITAL_BAR, "{what}: {error:e}");
    }
}

#[test]
fn the_step_is_converged_at_the_defaults() {
    let dimer = load("h2o_dimer").unwrap();
    let choices = capture(&dimer, &CcsdThresholds::default()).unwrap();
    let point = Point::reference(&dimer, &choices).unwrap();
    for seed in [1, 2] {
        let v = direction(&dimer, seed);
        let [one, two] = [STEP, 2.0 * STEP].map(|h| gradient_difference(&point, &v, h).unwrap());
        let error = max_difference(&one, &two);
        let sum = (0..3)
            .map(|k| one.iter().skip(k).step_by(3).sum::<f64>().abs())
            .fold(0.0, f64::max);
        println!(
            "direction {seed}: h against 2h {error:.1e} of {:.2e}, sum rule {sum:.1e}",
            max_abs(&one)
        );
        assert!(error <= STEP_BAR, "{seed}: {error:e}");
        assert!(sum <= STEP_BAR, "{seed}: {sum:e}");
    }
}

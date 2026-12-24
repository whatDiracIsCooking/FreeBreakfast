//! The DLPNO-CCSD correlation gradient (#6227) against both gates.
//!
//! - **Gate 1**, zero thresholds, h2o and h2o_dimer: every component against
//!   the canonical frozen-core DF-CCSD gradient's golden, [`BAR`], the
//!   golden's truncation. The orbitals are [`gradient`]'s own.
//! - **Gate 2**, truncated, h2o_dimer at the defaults and at `t_cut_pairs` =
//!   1e-3, butane at the defaults: along two seeded directions, against the
//!   four-point difference at [`STEP`] of the frozen energy, `ΔE_crude` in
//!   it, the SCF solved again at each point, [`BAR`]. A residual of 1e-12
//!   over the step leaves 1e-9.
//! - **Gate 2's power**: what each response is worth on h2o_dimer with every
//!   class of pair is above [`BAR`], so the gradient without it fails.
//! - **The dropped pairs alone**, h2o_dimer at `t_cut_pairs` = 1e-3: along
//!   two seeded directions, [`geometry_gradient`] of `crude_adjoint` against
//!   the four-point difference of `crude_energy`, the SCF solved again at
//!   each point, [`BAR`]. No amplitude enters, so it tells an error of the
//!   geometry's step from one of the pair stage.
//! - The translation sum rule over the atoms, on every run,
//!   [`SUM_RULE_BAR`].

mod points;

use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ccsd_gradient::crude::{crude_adjoint, crude_energy};
use fb_dlpno_ccsd_gradient::goldens::canonical_gradient;
use fb_dlpno_ccsd_gradient::gradient::{
    Choices, Gradient, frozen_gradient, geometry_gradient, gradient,
};
use fb_dlpno_ccsd_gradient::pairs::{Response, WeakResponse};
use fb_dlpno_ccsd_gradient::pno;
use fb_dlpno_mp2::molecules;
use fb_dlpno_mp2_gradient::harness::{OFFSETS, central_difference};
use fb_dlpno_mp2_gradient::pairs::PnoResponse;
use points::{Evaluation, Point};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

/// Hartree per bohr.
const BAR: f64 = 1e-7;
const SUM_RULE_BAR: f64 = 1e-8;
/// Gate 2's step, bohr.
const STEP: f64 = 1e-3;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Two seeded unit directions in the `3 N` coordinates.
fn directions(n: usize) -> [Vec<f64>; 2] {
    let mut rng = XorShiftRng::seed_from_u64(6227);
    [(); 2].map(|()| {
        let mut v: Vec<f64> = (0..n).map(|_| rng.random_range(-1.0..1.0)).collect();
        let norm = dot(&v, &v).sqrt();
        v.iter_mut().for_each(|x| *x /= norm);
        v
    })
}

fn sum_rule(name: &str, total: &[f64]) {
    let sum = (0..3)
        .map(|k| total.iter().skip(k).step_by(3).sum::<f64>().abs())
        .fold(0.0, f64::max);
    println!("{name:10} sum rule {sum:.1e}");
    assert!(sum <= SUM_RULE_BAR, "{name}: {sum:e}");
}

/// `total` along both directions against the difference of `energy`, the
/// SCF solved again at each point.
fn is_the_difference(
    name: &str,
    point: &Point,
    total: &[f64],
    energy: impl Fn(&Evaluation) -> f64,
) {
    for (k, v) in directions(total.len()).iter().enumerate() {
        let values = OFFSETS.map(|o| {
            let molecule = point.moved(v, f64::from(o) * STEP);
            energy(&Evaluation::new(&point.frozen, &molecule))
        });
        let difference = central_difference(values, STEP);
        let error = (dot(total, v) - difference).abs();
        println!("{name:10} direction {k}: {difference:+.10} error {error:.1e}");
        assert!(error <= BAR, "{name} {k}: {error:e}");
    }
}

fn print(name: &str, g: &Gradient) {
    let e = &g.energy;
    println!(
        "{name:10} E {:.10} ({:.8}, {:.8}, {:.8}, {:.8}); {} t, {} λ, {} z; gaps {:.1e}, {:.1e}",
        e.total(),
        e.strong,
        e.weak,
        e.pno,
        e.crude,
        g.amplitude_iterations,
        g.lambda_iterations,
        g.geometry.iterations,
        g.gaps().pair,
        g.gaps().single,
    );
    for (term, values) in g.geometry.terms() {
        println!("  {term:16} {:.3e}", dot(values, values).sqrt());
    }
    let seconds = g.seconds.iter().map(|(s, t)| format!("{s} {t:.2}"));
    println!("  {}", seconds.collect::<Vec<_>>().join(", "));
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let differences = a.iter().zip(b).map(|(a, b)| (a - b).abs());
    differences.fold(0.0, f64::max)
}

fn gate_1(name: &str) {
    let molecule = molecules::load(name).unwrap();
    let g = gradient(&molecule, &CcsdThresholds::zero()).unwrap();
    print(name, &g);
    sum_rule(name, &g.total);
    let want = canonical_gradient(name).unwrap().gradient;
    let error = largest_difference(&g.total, &want);
    println!("{name:10} gate 1 error {error:.1e}");
    assert!(error <= BAR, "{name}: {error:e}");
}

#[test]
fn h2o_gate_1() {
    gate_1("h2o");
}

#[test]
fn h2o_dimer_gate_1() {
    gate_1("h2o_dimer");
}

/// Returns what gate 2 checked, with its point.
fn gate_2(name: &str, point: &Point) -> (Choices, Gradient) {
    let choices = Choices::capture(&point.molecule, &point.thresholds).unwrap();
    let response = Response::default();
    let g = frozen_gradient(&point.molecule, &choices, &point.at.scf, response).unwrap();
    print(name, &g);
    sum_rule(name, &g.total);
    is_the_difference(name, point, &g.total, |at| {
        choices.energy(&at.integrals, &at.orbitals()).unwrap()
    });
    (choices, g)
}

#[test]
fn h2o_dimer_gate_2() {
    gate_2("h2o_dimer", &Point::dimer());
}

#[test]
fn butane_gate_2() {
    gate_2("butane", &Point::butane());
}

/// Gate 2 with every class of pair, and what it would catch: along one of
/// its directions at least, leaving any one part out moves the gradient by
/// more than the bar.
#[test]
fn h2o_dimer_gate_2_with_every_class() {
    let point = Point::dimer_classes();
    let (choices, g) = gate_2("h2o_dimer", &point);
    assert!(g.energy.weak != 0.0 && g.energy.crude != 0.0);
    let off = PnoResponse::Unrelaxed;
    let mut undropped = choices.clone();
    undropped.dropped.pairs.clear();
    let on = Response::default();
    let without = |pair, single| Response {
        pno: pno::Response { pair, single },
        ..on
    };
    let parts = [
        ("the PNO response", &choices, without(off, off)),
        ("the singles spaces'", &choices, without(on.pno.pair, off)),
        (
            "the weak pairs' multipliers",
            &choices,
            Response {
                weak: WeakResponse::Unrelaxed,
                ..on
            },
        ),
        ("ΔE_crude", &undropped, on),
    ];
    for (what, choices, response) in parts {
        let less = frozen_gradient(&point.molecule, choices, &point.at.scf, response).unwrap();
        let along = directions(g.total.len())
            .iter()
            .map(|v| (dot(&g.total, v) - dot(&less.total, v)).abs())
            .fold(0.0, f64::max);
        let largest = largest_difference(&g.total, &less.total);
        println!("without {what}: {along:.1e} along a direction, {largest:.1e} at most");
        assert!(along > BAR, "{what}: {along:e}");
    }
}

#[test]
fn the_dropped_pairs_alone() {
    let point = Point::dimer_classes();
    let choices = Choices::capture(&point.molecule, &CcsdThresholds::with_pairs(1e-3)).unwrap();
    let (dropped, at) = (&choices.dropped, &point.at);
    let pass = crude_adjoint(dropped, &at.integrals, &at.orbitals()).unwrap();
    let g = geometry_gradient(
        &point.molecule,
        &at.scf,
        &at.integrals,
        dropped.origin,
        &pass.adjoint,
    )
    .unwrap();
    let total = g.total();
    sum_rule("h2o_dimer", &total);
    is_the_difference("h2o_dimer", &point, &total, |at| {
        crude_energy(dropped, &at.integrals, &at.orbitals()).unwrap()
    });
}

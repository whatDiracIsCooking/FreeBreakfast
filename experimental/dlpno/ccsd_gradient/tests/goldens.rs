//! The canonical DF-CCSD gradient goldens (#6198): their dimensions and
//! reference energies against `../ccsd`'s goldens, their stencil and
//! translation sum rule, and h2o's against an analytic gradient.
//!
//! The bars, of `notes/goldens.md`. The reference energies, 1e-8 Eh: two
//! runs of one program, whose SCFs and amplitudes stop at different
//! thresholds. The sum rule, 1e-8 Eh/bohr: the energies' 1e-11 over the
//! step. The analytic gradient, 1e-7 Eh/bohr: the stencil's truncation, the
//! MP2 golden's own bar.

use fb_dlpno_ccsd::goldens as ccsd;
use fb_dlpno_ccsd_gradient::goldens::{NAMES, OFFSETS, canonical_gradient, central_difference};

const REFERENCE_BAR: f64 = 1e-8;
const SUM_RULE_BAR: f64 = 1e-8;
const ANALYTIC_BAR: f64 = 1e-7;

fn max_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0, |m, (x, y)| m.max((x - y).abs()))
}

#[test]
fn the_dimensions_and_reference_energies_are_the_energy_goldens() {
    for name in NAMES {
        let (ours, theirs) = (canonical_gradient(name).unwrap(), ccsd::load(name).unwrap());
        assert_eq!(
            [ours.n_valence, ours.n_virtual, ours.naux],
            [theirs.n_valence, theirs.n_virtual, theirs.naux],
            "{name}"
        );
        let error = (ours.e_corr - theirs.e_corr).abs();
        println!("{name:10} ΔE_corr {error:.1e}");
        assert!(error <= REFERENCE_BAR, "{name}: {error:e}");
    }
}

#[test]
fn every_coordinates_energies_pass_through_the_reference() {
    // The even part of the four points, extrapolated to the centre:
    // (4 (f(−h) + f(h)) − (f(−2h) + f(2h))) / 6 = f(0) − h⁴ f⁽⁴⁾ / 6, 1e-10 of
    // f⁽⁴⁾, which the bar allows to be a hundred.
    assert_eq!(OFFSETS, [-2, -1, 1, 2]);
    for name in NAMES {
        let golden = canonical_gradient(name).unwrap();
        let worst = golden
            .energies
            .iter()
            .map(|[m2, m1, p1, p2]| (4.0 * (m1 + p1) - (m2 + p2)) / 6.0 - golden.e_corr)
            .fold(0.0, |m: f64, e| m.max(e.abs()));
        println!("{name:10} centre {worst:.1e}");
        assert!(worst <= REFERENCE_BAR, "{name}: {worst:e}");
    }
}

#[test]
fn the_gradient_is_its_energies_stencil_and_sums_to_zero() {
    for name in NAMES {
        let golden = canonical_gradient(name).unwrap();
        let again: Vec<f64> = golden
            .energies
            .iter()
            .map(|&e| central_difference(e, golden.step))
            .collect();
        let stencil = max_difference(&again, &golden.gradient);
        let sum = (0..3)
            .map(|k| golden.gradient.iter().skip(k).step_by(3).sum::<f64>().abs())
            .fold(0.0, f64::max);
        println!("{name:10} stencil {stencil:.1e}  sum rule {sum:.1e}");
        // Two orders of the same four terms: rounding of E over h.
        assert!(stencil <= 1e-12, "{name}: {stencil:e}");
        assert!(sum <= SUM_RULE_BAR, "{name}: {sum:e}");
    }
}

#[test]
fn waters_gradient_is_the_dense_analytic_one() {
    for name in NAMES {
        let golden = canonical_gradient(name).unwrap();
        assert_eq!(golden.analytic.is_some(), name == "h2o", "{name}");
        if let Some(analytic) = &golden.analytic {
            let error = max_difference(analytic, &golden.gradient);
            println!("{name:10} analytic {error:.1e}");
            assert!(error <= ANALYTIC_BAR, "{name}: {error:e}");
        }
    }
}

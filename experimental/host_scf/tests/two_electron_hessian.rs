//! `fb_host_scf::two_electron_hessian` (#6051): at a seeded random
//! symmetric density and exchange fractions of 1 and 0.2, the Coulomb and
//! the exchange energies' second derivatives against the five-point central
//! difference of `rhf_gradient`'s two terms at the same density, the fit
//! rebuilt at each displaced geometry, on the three molecules; the
//! matrices' symmetry and their rows' sums over the atoms; and no exchange
//! at a fraction of 0. No reference file is read but the molecules.

#[allow(dead_code, reason = "the energy difference is the gradients' tests'")]
mod common;
mod three_center_common;
mod two_electron_common;

use std::time::Instant;

use common::{STEP, displaced, distance, largest};
use fb_host_scf::two_electron_hessian::two_electron_hessian;
use three_center_common::{element_rounding, five_point, rounding, steepest, truncation};
use two_electron_common::{Sizes, case, gradient_terms};

/// One molecule at both fractions: the difference, then the symmetry and
/// the rows' sums.
///
/// The difference's bar, by analysis, is truncation plus rounding,
/// `h⁴ / (30 ℓ⁴) max |H| + 1.5 δ / h`, `ℓ` by [`truncation`], which holds
/// for the fit's product of three factors as `tests/jk_derivative.rs`
/// argues. `δ` is a gradient component's rounding: the integrals'
/// [`element_rounding`], times the steepest orbital shell's `‖∇φ‖`, which
/// a derivative on an orbital centre brings, times the size of the
/// contraction's terms ([`Sizes`]). The fitting coefficients' own rounding
/// enters through their response to the displacement, which changes over a
/// bond and not over a shell, and is within it.
///
/// The symmetry and the sums are to rounding: `4 ε` of the same sizes under
/// two derivatives, `‖∇φ‖²`, no position entering, since every block reads
/// the same ones. The products `⟨W_x, W_y⟩` are of first derivatives whose
/// sum over the atoms is 0 but for their own rounding, one `‖∇φ‖` each, and
/// are within it.
fn check(name: &str) {
    let case = case(name, 6051);
    let n3 = 3 * case.test.molecule.atoms().len();
    let slope = steepest(&case.basis, 0);
    let eta = element_rounding(&case.test, &case.basis, &case.aux);
    let sizes = Sizes::new(&case);
    // Row `x`: the Coulomb term's 3N, then the exchange's, at a fraction
    // of 1. The gradient's exchange term is proportional to the fraction,
    // checked here, so its difference at another is this one scaled.
    let unit: Vec<Vec<f64>> = (0..n3)
        .map(|x| {
            five_point(STEP, |by| {
                gradient_terms(&displaced(&case.test, x, by), &case.density, 1.0)
            })
        })
        .collect();
    let scaled = |terms: &[f64], fraction: f64| -> Vec<f64> {
        let (coulomb, exchange) = terms.split_at(n3);
        let exchange = exchange.iter().map(|x| fraction * x);
        coulomb.iter().copied().chain(exchange).collect()
    };
    for fraction in [1.0, 0.2] {
        let here = scaled(&gradient_terms(&case.test, &case.density, 1.0), fraction);
        let direct = gradient_terms(&case.test, &case.density, fraction);
        assert!(distance(&here, &direct) <= 1e-13 * largest(here.iter().copied()));
        let want: Vec<Vec<f64>> = unit.iter().map(|row| scaled(row, fraction)).collect();
        let start = Instant::now();
        let got = two_electron_hessian(&case.basis, &case.aux, &case.fit, &case.density, fraction)
            .unwrap();
        let seconds = start.elapsed().as_secs_f64();
        let parts = [
            ("coulomb", &got.coulomb, 0, sizes.coulomb_energy()),
            (
                "exchange",
                &got.exchange,
                n3,
                sizes.exchange_energy(fraction),
            ),
        ];
        for (part, h, from, size) in parts {
            let want: Vec<f64> = want
                .iter()
                .flat_map(|row| row[from..][..n3].to_vec())
                .collect();
            let top = largest(want.iter().copied());
            let truncated = truncation(STEP, top);
            let rounded = rounding(STEP, eta * slope * size);
            let (error, bar) = (distance(h, &want), truncated + rounded);
            let asymmetry = largest((0..n3 * n3).map(|at| h[at] - h[at % n3 * n3 + at / n3]));
            let sums = largest((0..3 * n3).map(|at| {
                let row = &h[at / 3 * n3..][..n3];
                row.iter().skip(at % 3).step_by(3).sum()
            }));
            let exact = 4.0 * f64::EPSILON * slope.powi(2) * size;
            println!(
                "{name:13} x {fraction} {part:9} max |H| {top:.2e}  worst {error:.2e}, bar \
                 {bar:.2e} (truncation {truncated:.1e}, rounding {rounded:.1e})  asymmetry \
                 {asymmetry:.1e}, row sums {sums:.1e}, bar {exact:.1e}  {seconds:.2} s"
            );
            assert!(
                error <= bar,
                "{name}, {fraction}, {part}: {error:e} over {bar:e}"
            );
            assert!(
                asymmetry <= exact,
                "{name}, {fraction}, {part}: {asymmetry:e}"
            );
            assert!(sums <= exact, "{name}, {fraction}, {part}: {sums:e}");
        }
    }
}

#[test]
fn water_matches_the_difference_of_the_gradients_terms() {
    check("water");
}

#[test]
fn formaldehyde_matches_the_difference_of_the_gradients_terms() {
    check("formaldehyde");
}

#[test]
fn h2s_matches_the_difference_of_the_gradients_terms() {
    check("h2s");
}

/// At a fraction of 0 the exchange matrix is zero and the Coulomb one is
/// the same.
#[test]
fn no_exchange_is_a_zero_term() {
    let case = case("water", 60510);
    let at = |fraction: f64| {
        two_electron_hessian(&case.basis, &case.aux, &case.fit, &case.density, fraction).unwrap()
    };
    let pure = at(0.0);
    assert!(pure.exchange.iter().all(|&x| x == 0.0));
    assert_eq!(pure.exchange.len(), pure.coulomb.len());
    assert_eq!(pure.coulomb, at(1.0).coulomb);
}

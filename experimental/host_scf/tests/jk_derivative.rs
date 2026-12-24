//! `fb_host_scf::jk_derivative` (#6052): at a seeded random symmetric
//! density, every coordinate's `∂J` and `∂K` against the five-point central
//! difference of `jk::jk` with the fit rebuilt at each displaced geometry,
//! and `½ tr(D ∂J)` and `−¼ tr(D ∂K)` against `rhf_gradient`'s Coulomb and
//! exchange terms, on the three molecules. No reference file is read but
//! the molecules.

#[allow(dead_code, reason = "the energy difference is the gradients' tests'")]
mod common;
mod three_center_common;
mod two_electron_common;

use std::time::Instant;

use common::{STEP, displaced, distance, largest};
use fb_host_scf::jk::{Fit, jk};
use fb_host_scf::jk_derivative::{Derivative, JkDerivative};
use three_center_common::{dot, element_rounding, five_point, rounding, truncation};
use two_electron_common::{Case, Sizes, case, gradient_terms};

/// Every coordinate's derivative, with K.
fn derivatives(case: &Case) -> Vec<Derivative> {
    let Case {
        test,
        basis,
        aux,
        fit,
        density,
    } = case;
    let mut derivative = JkDerivative::new(basis, aux, fit, density, 1.0);
    (0..3 * test.molecule.atoms().len())
        .map(|x| derivative.at(x))
        .collect()
}

/// Every element of every coordinate's matrices against the difference, and
/// each matrix symmetric.
///
/// The bar, by analysis, is truncation plus rounding,
/// `h⁴ / (30 ℓ⁴) max |∂J| + 1.5 δ / h`, as `three_center_derivative`'s.
///
/// - The length `ℓ = 0.1` bohr is `three_center_common`'s [`truncation`]'s.
///   A fitted matrix is a product of three factors, `Aᵀ`, `M⁻¹` and `A`;
///   where each changes over `ℓ₁` the product changes over `ℓ₁ / 3`, and an
///   element that is not the least of its set has `ℓ₁ >= 80^(-1/4) = 0.33`
///   bohr there.
/// - `δ` is one element's rounding, [`element_rounding`] of the integrals
///   carried through the fit ([`Sizes`]).
fn check_difference(name: &str) {
    let case = case(name, 6052);
    let (fit, n) = (&case.fit, case.fit.nao());
    let start = Instant::now();
    let got = derivatives(&case);
    let seconds = start.elapsed().as_secs_f64();

    let eta = element_rounding(&case.test, &case.basis, &case.aux);
    let sizes = Sizes::new(&case);
    let k_of = |d: &Derivative| d.k.clone().unwrap();
    let bar = |top: f64, size: f64| truncation(STEP, top) + rounding(STEP, eta * size);
    let top_j = largest(got.iter().flat_map(|d| d.j.clone()));
    let top_k = largest(got.iter().flat_map(k_of));
    let (bar_j, bar_k) = (bar(top_j, sizes.coulomb()), bar(top_k, sizes.exchange()));

    let mut worst = [0.0_f64; 2];
    for (x, d) in got.iter().enumerate() {
        let want = five_point(STEP, |by| {
            let moved = displaced(&case.test, x, by);
            let fit = Fit::new(&moved.basis().unwrap(), &moved.aux().unwrap()).unwrap();
            let (j, k) = jk(&fit, &case.density);
            [j, k].concat()
        });
        let k = k_of(d);
        for m in [&d.j, &k] {
            assert!((0..n * n).all(|at| m[at].to_bits() == m[at % n * n + at / n].to_bits()));
        }
        let errors = [distance(&d.j, &want[..n * n]), distance(&k, &want[n * n..])];
        for (w, e) in worst.iter_mut().zip(errors) {
            *w = w.max(e);
        }
        assert!(
            errors[0] <= bar_j,
            "{name} J, {x}: {:e} over {bar_j:e}",
            errors[0]
        );
        assert!(
            errors[1] <= bar_k,
            "{name} K, {x}: {:e} over {bar_k:e}",
            errors[1]
        );
    }
    println!(
        "{name:13} naux {}  dJ max {top_j:.2e} worst {:.2e} bar {bar_j:.2e}  \
         dK max {top_k:.2e} worst {:.2e} bar {bar_k:.2e} (truncation {:.1e} {:.1e})  \
         {:.3} s a coordinate",
        fit.naux(),
        worst[0],
        worst[1],
        truncation(STEP, top_j),
        truncation(STEP, top_k),
        seconds / got.len() as f64
    );
}

#[test]
fn water_matches_the_difference_of_jk() {
    check_difference("water");
}

#[test]
fn formaldehyde_matches_the_difference_of_jk() {
    check_difference("formaldehyde");
}

#[test]
fn h2s_matches_the_difference_of_jk() {
    check_difference("h2s");
}

/// `½ tr(D ∂J)` and `−¼ tr(D ∂K)` are `rhf_gradient`'s Coulomb and exchange
/// terms at the same density, to 1e-11 of each term's largest element (the
/// issue's bar); and with no exchange J is the same and K is not built.
#[test]
fn the_traces_with_the_density_are_the_gradients_terms() {
    const BAR: f64 = 1e-11;
    for name in ["water", "formaldehyde", "h2s"] {
        let case = case(name, 60520);
        let got = derivatives(&case);
        let want = gradient_terms(&case.test, &case.density, 1.0);
        let (coulomb, exchange) = want.split_at(got.len());
        let trace = |factor: f64, m: &[f64]| factor * dot(&case.density, m);
        let j: Vec<f64> = got.iter().map(|d| trace(0.5, &d.j)).collect();
        let k: Vec<f64> = got
            .iter()
            .map(|d| trace(-0.25, d.k.as_ref().unwrap()))
            .collect();
        let error = |got: &[f64], want: &[f64]| distance(got, want) / largest(want.iter().copied());
        let errors = [error(&j, coulomb), error(&k, exchange)];
        println!("{name:13} J {:.2e}  K {:.2e}", errors[0], errors[1]);
        assert!(errors[0] <= BAR, "{name}: J {:e}", errors[0]);
        assert!(errors[1] <= BAR, "{name}: K {:e}", errors[1]);

        let pure = JkDerivative::new(&case.basis, &case.aux, &case.fit, &case.density, 0.0).at(0);
        assert_eq!((&pure.j, pure.k), (&got[0].j, None), "{name}");
    }
}

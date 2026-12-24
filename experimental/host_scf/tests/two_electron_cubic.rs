//! `fb_host_scf::two_electron_cubic` (#6531): at a seeded random symmetric
//! density and exchange fractions of 0, 0.2 and 1, the fitted two-electron
//! energy's third derivative along two seeded random directions, against the
//! five-point central difference of `two_electron_hessian`'s product with
//! `b` along `a` at the same density, the fit rebuilt at each displaced
//! geometry, and its sum over the atoms, on the three molecules. No
//! reference file is read but the molecules.

#[allow(dead_code, reason = "the energy difference is the gradients' tests'")]
mod common;
mod three_center_common;
mod two_electron_common;

use std::time::Instant;

use common::{STEP, distance, largest};
use fb_host_scf::jk::Fit;
use fb_host_scf::two_electron_cubic::two_electron_cubic;
use fb_host_scf::two_electron_hessian::two_electron_hessian;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use three_center_common::{
    direction, displaced_along, element_rounding, five_point, rounding, steepest, times, truncation,
};
use two_electron_common::{Sizes, case};

/// One molecule at the three fractions.
///
/// The bar, by analysis, is truncation plus rounding,
/// `h⁴ / (30 ℓ⁴) max |C| + 1.5 δ / h`: `ℓ` by [`truncation`], no separation changing by more than
/// `h` along [`direction`], and for the fit's product of three factors as
/// `tests/jk_derivative.rs` argues; `δ` as `tests/two_electron_hessian.rs`
/// has it, one derivative on, so with two factors of the steepest orbital
/// shell's `‖∇φ‖`. The cubic's own rounding, one more, is 1e2 at most
/// against the difference's `1.5 / h`, and its sum over the atoms is 0 but
/// for that.
fn check(name: &str) {
    let case = case(name, 6531);
    let natoms = case.test.molecule.atoms().len();
    let mut rng = ChaCha8Rng::seed_from_u64(65310);
    let (a, b) = (direction(&mut rng, natoms), direction(&mut rng, natoms));
    let sizes = Sizes::new(&case);
    let eta = element_rounding(&case.test, &case.basis, &case.aux);
    let slope2 = steepest(&case.basis, 0).powi(2);
    // The Coulomb energy's `3N`, then the exchange's at a fraction of 1, to
    // which it is proportional (`tests/two_electron_hessian.rs`).
    let unit = five_point(STEP, |by| {
        let test = displaced_along(&case.test, &a, by);
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let fit = Fit::new(&basis, &aux).unwrap();
        let h = two_electron_hessian(&basis, &aux, &fit, &case.density, 1.0);
        [times(&h.coulomb, &b), times(&h.exchange, &b)].concat()
    });
    let (coulomb, exchange) = unit.split_at(3 * natoms);
    for fraction in [0.0, 0.2, 1.0] {
        let terms = coulomb.iter().zip(exchange);
        let want: Vec<f64> = terms.map(|(j, k)| j + fraction * k).collect();
        let start = Instant::now();
        let (basis, aux, fit) = (&case.basis, &case.aux, &case.fit);
        let got = two_electron_cubic(basis, aux, fit, &case.density, fraction, &a, &b);
        let seconds = start.elapsed().as_secs_f64();

        let size = sizes.coulomb_energy() + sizes.exchange_energy(fraction);
        let top = largest(want.iter().copied());
        let (truncated, rounded) = (truncation(STEP, top), rounding(STEP, eta * slope2 * size));
        let (error, bar) = (distance(&got, &want), truncated + rounded);
        let sums = largest((0..3).map(|k| got.iter().skip(k).step_by(3).sum()));
        println!(
            "{name:13} x {fraction} max |C| {top:.2e}  worst {error:.2e}, sum over the atoms \
             {sums:.1e}, bar {bar:.2e} (truncation {truncated:.1e}, rounding {rounded:.1e})  \
             {seconds:.2} s"
        );
        assert!(error <= bar, "{name}, {fraction}: {error:e} over {bar:e}");
        assert!(sums <= bar, "{name}, {fraction}: {sums:e} over {bar:e}");
    }
}

#[test]
fn water_matches_the_difference_of_the_hessians() {
    check("water");
}

#[test]
fn formaldehyde_matches_the_difference_of_the_hessians() {
    check("formaldehyde");
}

#[test]
fn h2s_matches_the_difference_of_the_hessians() {
    check("h2s");
}

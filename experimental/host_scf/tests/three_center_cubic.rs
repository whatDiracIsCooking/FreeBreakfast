//! `fb_host_scf::three_center_cubic` (#6518): the third derivative of
//! `(μν|P)` contracted with a seeded random packed `Γ` and two seeded
//! random directions, against the five-point central difference of
//! `three_center_hessian`'s matrix times `b` along `a`, and its sum over the
//! atoms, on every molecule of `molecules.json` (cc-pVDZ against
//! cc-pVDZ-JKFIT) and on water in `reference/three_center.py`'s sets
//! through g and l = 8, each at a seeded displacement of its geometry. No
//! reference file is read but the molecules and the high-l sets.

#[allow(dead_code, reason = "the energy difference is the gradients' tests'")]
mod common;
mod three_center_common;

use std::time::Instant;

use common::{STEP, distance, largest};
use fb_host_scf::three_center_gradient::atoms_of;
use fb_host_scf::{three_center_cubic as cubic, three_center_hessian as hessian};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use three_center_common::{
    direction, displaced_along, element_rounding, five_point, inputs, random_sum, rounding,
    steepest, systems, tensor, times, truncation,
};

/// The bar, by analysis, is truncation plus rounding,
/// `h⁴ / (30 ℓ⁴) max |C| + 1.5 δ / h`. No separation changes by more than `h` along [`direction`],
/// as along one coordinate, so `ℓ` is `three_center_common`'s
/// ([`truncation`]). `δ` is a component of the matrix times `b`: its terms,
/// each off by [`element_rounding`] of itself, are two derivatives on an
/// orbital centre, `slope²` times their integrals, `slope` the steepest
/// orbital shell's `‖∇φ‖`, `b` moving that centre by no more than one of its
/// coordinates would. Their errors add at random ([`random_sum`]). The
/// cubic's own rounding is one `slope` more, 1e2 at most against the
/// `1.5 / h = 1.5e3` of the difference, and is within it; so is its sum over
/// the atoms, which each triple leaves at 0 but for that.
#[test]
fn the_contraction_matches_the_difference_of_the_hessians() {
    let mut rng = ChaCha8Rng::seed_from_u64(6518);
    for (label, test, sets) in systems() {
        let natoms = test.molecule.atoms().len();
        let test = displaced_along(&test, &direction(&mut rng, natoms), 0.1);
        let (basis, aux) = sets(&test);
        let (n, naux) = (basis.nao_sphe() as usize, aux.nao_sphe() as usize);
        let (_, _, gamma) = inputs(&mut rng, n, naux);
        let (a, b) = (direction(&mut rng, natoms), direction(&mut rng, natoms));

        let start = Instant::now();
        let got = cubic::contract_gamma(&basis, &aux, &gamma, &a, &b);
        let seconds = start.elapsed().as_secs_f64();
        let want = five_point(STEP, |by| {
            let (basis, aux) = sets(&displaced_along(&test, &a, by));
            let h = hessian::contract_gamma(&basis, &aux, &atoms_of(&aux), &gamma);
            times(&h, &b)
        });

        let delta = element_rounding(&test, &basis, &aux)
            * steepest(&basis, 0).powi(2)
            * random_sum(&gamma, &tensor(&basis, &aux));
        let top = largest(want.iter().copied());
        let (truncated, rounded) = (truncation(STEP, top), rounding(STEP, delta));
        let (error, bar) = (distance(&got, &want), truncated + rounded);
        let sums = largest((0..3).map(|k| got.iter().skip(k).step_by(3).sum()));
        println!(
            "{label:13} max |C| {top:.2e}  worst {error:.2e}, sum over the atoms {sums:.1e}, bar \
             {bar:.2e} (truncation {truncated:.1e}, rounding {rounded:.1e})  {seconds:.3} s"
        );
        assert!(error <= bar, "{label}: {error:e} over {bar:e}");
        assert!(sums <= bar, "{label}: {sums:e} over {bar:e}");
    }
}

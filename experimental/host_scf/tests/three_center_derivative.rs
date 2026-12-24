//! `fb_host_scf::three_center_derivative` (#6048): each nuclear
//! coordinate's `∂(μν|P)/∂R_x` against the five-point central difference of
//! `three_center::tensor_into`, element by element, on every molecule of
//! `molecules.json` (cc-pVDZ against cc-pVDZ-JKFIT) and on water in
//! `reference/three_center.py`'s sets through g and l = 8; and, contracted
//! with a seeded random `Γ`, against
//! `three_center_gradient::contract_gamma`, with every aux shell on its
//! atom and with some on none. No reference file is read but the molecules
//! and the high-l sets.

#[allow(dead_code, reason = "the energy difference is the gradients' tests'")]
mod common;
mod three_center_common;

use std::time::Instant;

use common::{STEP, displaced, distance, largest};
use fb_basis::BasisSet;
use fb_host_scf::three_center::pair_count;
use fb_host_scf::three_center_derivative::derivative_into;
use fb_host_scf::three_center_gradient::{atoms_of, contract_gamma};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use three_center_common::{
    dot, element_rounding, five_point, inputs, rounding, systems, tensor, truncation,
};

/// The derivative on `coordinate`, into a buffer of NaNs.
fn derivative(
    basis: &BasisSet,
    aux: &BasisSet,
    aux_atoms: &[Option<usize>],
    coordinate: usize,
) -> Vec<f64> {
    let (n, naux) = (basis.nao_sphe() as usize, aux.nao_sphe() as usize);
    let mut out = vec![f64::NAN; pair_count(n) * naux];
    derivative_into(basis, aux, aux_atoms, coordinate, &mut out);
    out
}

/// Every element of every coordinate's tensor against the difference.
///
/// The bar, by analysis, is truncation plus rounding, `h⁴ / (30 ℓ⁴) max
/// |∂(μν|P)| + 1.5 δ / h`, each over the system's largest element:
/// `three_center_common`'s [`truncation`] derives `ℓ`, its
/// [`element_rounding`] the `δ` of a tensor element. At h = 1e-3 bohr the
/// first is 3.3e-10 of the largest derivative.
#[test]
fn every_coordinate_matches_the_difference_of_the_tensor() {
    for (label, test, sets) in systems() {
        let (basis, aux) = sets(&test);
        let aux_atoms = atoms_of(&aux);
        let coordinates = 3 * test.molecule.atoms().len();

        let start = Instant::now();
        let mut top = 0.0_f64;
        for x in 0..coordinates {
            top = top.max(largest(derivative(&basis, &aux, &aux_atoms, x)));
        }
        let seconds = start.elapsed().as_secs_f64() / coordinates as f64;

        let delta = element_rounding(&test, &basis, &aux) * largest(tensor(&basis, &aux));
        let (truncated, rounded) = (truncation(STEP, top), rounding(STEP, delta));
        let bar = truncated + rounded;
        let mut worst = 0.0_f64;
        for x in 0..coordinates {
            let got = derivative(&basis, &aux, &aux_atoms, x);
            let want = five_point(STEP, |by| {
                let (basis, aux) = sets(&displaced(&test, x, by));
                tensor(&basis, &aux)
            });
            let error = distance(&got, &want);
            assert!(
                error <= bar,
                "{label}, coordinate {x}: {error:e} over {bar:e}"
            );
            worst = worst.max(error);
        }
        println!(
            "{label:13} max |d| {top:.2e}  worst {worst:.2e}, bar {bar:.2e} \
             (truncation {truncated:.1e}, rounding {rounded:.1e})  {seconds:.4} s a coordinate"
        );
    }
}

/// `Σ_kP Γ_kP ∂(k|P)/∂R_x` over every coordinate is `contract_gamma`'s
/// `atoms`, to 1e-12 of its largest element (the issue's bar): both read
/// the same expansions and sum them in a different order. With every aux
/// shell on its atom, and with every third one on none, which stays.
#[test]
fn the_contraction_with_gamma_is_the_gradient() {
    const BAR: f64 = 1e-12;
    let mut rng = ChaCha8Rng::seed_from_u64(6048);
    for (label, test, sets) in systems() {
        let (basis, aux) = sets(&test);
        let (_, _, gamma) = inputs(&mut rng, basis.nao_sphe() as usize, aux.nao_sphe() as usize);
        let moving = atoms_of(&aux);
        let mut some_stay = moving.clone();
        for atom in some_stay.iter_mut().step_by(3) {
            *atom = None;
        }
        for (which, aux_atoms) in [("all move", moving), ("some stay", some_stay)] {
            let want = contract_gamma(&basis, &aux, &aux_atoms, &gamma).atoms;
            let got: Vec<f64> = (0..want.len())
                .map(|x| dot(&derivative(&basis, &aux, &aux_atoms, x), &gamma))
                .collect();
            let error = distance(&got, &want) / largest(want);
            println!("{label:13} {which:9} {error:.2e}");
            assert!(error <= BAR, "{label}, {which}: {error:e}");
        }
    }
}

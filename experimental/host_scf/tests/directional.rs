//! `fb_host_scf::directional` (#6531): along one seeded random displacement,
//! the tensor against `three_center_derivative`'s coordinates summed and the
//! metric against `fb_integrals_host`'s first derivative; along two, the
//! tensor against the five-point central difference of its own first
//! derivative, and the metric against `fb_integrals_host`'s contracted
//! Hessian, on water in cc-pVDZ and cc-pVDZ-JKFIT and in
//! `reference/three_center.py`'s sets through g and l = 8. No reference file
//! is read but the molecules and the high-l sets.

#[allow(dead_code, reason = "the energy difference is the gradients' tests'")]
mod common;
mod three_center_common;

use common::{STEP, distance, largest};
use fb_basis::BasisSet;
use fb_host_scf::directional::{metric_along, three_center_along_into};
use fb_host_scf::molecules::TestMolecule;
use fb_host_scf::three_center_derivative::derivative_into;
use fb_host_scf::three_center_gradient::atoms_of;
use fb_integrals_host::df_metric_hessian::{metric_derivative_into, metric_hessian};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use three_center_common::{
    SetsOf, direction, displaced_along, dot, element_rounding, five_point, rounding, steepest,
    systems, tensor, times, truncation,
};

/// A sum of the same integrals in another order, relative to its largest
/// element.
const SAME: f64 = 1e-12;

fn both_waters() -> Vec<(String, TestMolecule, SetsOf)> {
    let mut systems = systems();
    systems.retain(|(label, ..)| ["water", "high_l"].contains(&label.as_str()));
    assert_eq!(systems.len(), 2);
    systems
}

fn along(basis: &BasisSet, aux: &BasisSet, directions: &[&[f64]], len: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; len];
    three_center_along_into(basis, aux, directions, &mut out);
    out
}

/// The second derivative's bar is `tests/three_center_derivative.rs`'s, one
/// order on: truncation, and the rounding of one element of the first
/// derivative, [`element_rounding`] times the steepest orbital shell's
/// `‖∇φ‖` times the largest integral.
#[test]
fn the_tensor_matches_the_coordinates_and_its_own_difference() {
    let mut rng = ChaCha8Rng::seed_from_u64(65311);
    for (label, test, sets) in both_waters() {
        let (basis, aux) = sets(&test);
        let natoms = test.molecule.atoms().len();
        let (a, b) = (direction(&mut rng, natoms), direction(&mut rng, natoms));
        let eri3 = tensor(&basis, &aux);
        let len = eri3.len();

        let first = along(&basis, &aux, &[&b], len);
        let (mut want, mut one) = (vec![0.0; len], vec![0.0; len]);
        for (x, b) in b.iter().enumerate() {
            derivative_into(&basis, &aux, &atoms_of(&aux), x, &mut one);
            for (w, o) in want.iter_mut().zip(&one) {
                *w += b * o;
            }
        }
        let error = distance(&first, &want) / largest(want);
        println!("{label:7} one direction {error:.1e}");
        assert!(error <= SAME, "{label}: {error:e}");

        let second = along(&basis, &aux, &[&a, &b], len);
        let want = five_point(STEP, |by| {
            let (basis, aux) = sets(&displaced_along(&test, &a, by));
            along(&basis, &aux, &[&b], len)
        });
        let delta = element_rounding(&test, &basis, &aux) * steepest(&basis, 0) * largest(eri3);
        let bar = truncation(STEP, largest(want.iter().copied())) + rounding(STEP, delta);
        let error = distance(&second, &want);
        println!("{label:7} two {error:.1e}, bar {bar:.1e}");
        assert!(error <= bar, "{label}: {error:e} over {bar:e}");
    }
}

#[test]
fn the_metric_matches_the_hosts_derivatives() {
    let mut rng = ChaCha8Rng::seed_from_u64(65312);
    for (label, test, sets) in both_waters() {
        let (_, aux) = sets(&test);
        let natoms = test.molecule.atoms().len();
        let (a, b) = (direction(&mut rng, natoms), direction(&mut rng, natoms));
        let n = aux.nao_sphe() as usize;
        let atoms: Vec<usize> = aux
            .shells()
            .iter()
            .zip(atoms_of(&aux))
            .flat_map(|(s, atom)| vec![atom.unwrap(); s.function_count_sphe() as usize])
            .collect();

        let mut m1 = vec![0.0; 3 * n * n];
        metric_derivative_into(&aux, &mut m1);
        let want: Vec<f64> = (0..n * n)
            .map(|at| {
                let (p, q) = (atoms[at % n], atoms[at / n]);
                let moved = |k: usize| a[3 * p + k] - a[3 * q + k];
                (0..3).map(|k| moved(k) * m1[k * n * n + at]).sum()
            })
            .collect();
        let error = distance(&metric_along(&aux, &[&a]), &want) / largest(want);
        println!("{label:7} one direction {error:.1e}");
        assert!(error <= SAME, "{label}: {error:e}");

        let w: Vec<f64> = (0..n * n).map(|_| rng.random_range(-1.0..1.0)).collect();
        let second = metric_along(&aux, &[&a, &b]);
        let want = dot(&a, &times(&metric_hessian(&aux, &w), &b));
        // A sum of random signs: relative to its terms' size.
        let size = w.iter().zip(&second).map(|(w, m)| (w * m).powi(2));
        let error = (dot(&w, &second) - want).abs() / size.sum::<f64>().sqrt();
        println!("{label:7} two {error:.1e}");
        assert!(error <= SAME, "{label}: {error:e}");
    }
}

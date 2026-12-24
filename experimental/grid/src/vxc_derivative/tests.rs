//! `second`'s σ terms at vanishing partials by σ, which no functional reaches
//! from outside.

use super::*;
use crate::becke::Scheme;

use crate::fixed_density::{basis, density_matrix, molecule};

/// The σ terms at `lda,vwn`, whose partials by σ are all zero, add
/// nothing: the matrix with them is the LDA's to 1e-13 of its largest
/// element.
#[test]
fn the_sigma_terms_of_second_vanish_with_the_partials_by_sigma() {
    let (z, nuclei) = molecule("water");
    let set = basis(&z, &nuclei);
    let dm = density_matrix(65580, Ao::new(&set).nao());
    let grid = MolecularGrid::new(&z, &nuclei, 0, Scheme::Ssf).expect("the grid");
    let a = [0.3, -0.2, 0.5, 0.1, 0.4, -0.6, -0.1, 0.2, 0.2];
    let b = [-0.4, 0.1, 0.3, 0.6, -0.2, 0.2, 0.1, -0.5, 0.3];
    let [lda, with_sigma] = [false, true].map(|gga| {
        let functional = Functional::SlaterVwn5;
        let walk = ks_cubic::Walk::new(&grid, &set, &dm, functional, gga, 0, First::Nuclei(&a), &b);
        second_of(&walk, dm.len()).expect("V[a,b]")
    });
    let largest = lda.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    for (x, y) in lda.iter().zip(&with_sigma) {
        assert!((x - y).abs() <= 1e-13 * largest, "{x:e} and {y:e}");
    }
}

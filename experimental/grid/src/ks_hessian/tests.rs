//! `hessian_times_density`'s σ terms at vanishing partials by σ, which no
//! functional reaches from outside.

use super::*;
use crate::becke::Scheme;
use crate::fixed_density::{basis, density_matrix, molecule, symmetric};

/// The σ terms at `lda,vwn`, whose partials by σ are all zero, add nothing:
/// the product with them is the LDA's to 1e-13 of its largest component.
#[test]
fn the_sigma_terms_by_the_density_vanish_with_the_partials_by_sigma() {
    let (z, nuclei) = molecule("water");
    let set = basis(&z, &nuclei);
    let nao = Ao::new(&set).nao();
    let (dm, x) = (density_matrix(65590, nao), symmetric(65591, nao));
    let grid = MolecularGrid::new(&z, &nuclei, 0, Scheme::Ssf).expect("the grid");
    let b = [-0.4, 0.1, 0.3, 0.6, -0.2, 0.2, 0.1, -0.5, 0.3];
    let [lda, with_sigma] = [false, true].map(|gga| {
        let (functional, x) = (Functional::SlaterVwn5, First::Density(&x));
        let walk = ks_cubic::Walk::new(&grid, &set, &dm, functional, gga, 1, x, &b);
        ks_cubic::contraction(&walk).expect("the product's derivative")
    });
    let largest = lda.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    for (x, y) in lda.iter().zip(&with_sigma) {
        assert!((x - y).abs() <= 1e-13 * largest, "{x:e} and {y:e}");
    }
}

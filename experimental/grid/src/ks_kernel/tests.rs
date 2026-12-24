//! The GGA arms at vanishing σ partials, against the LDA's: what no
//! functional reaches from outside, an LDA taken through the arms a GGA takes,
//! its ∇ρ nonzero.

use super::derivative::matrix_derivative;
use super::nuclear::form_gradient;
use super::*;
use crate::becke::Scheme;

#[path = "../../tests/common/fixed_density.rs"]
mod fixed_density;

use fixed_density::{basis, density_matrix, molecule, symmetric};

const LDA: Functional = Functional::SlaterVwn5;

/// Ours against the LDA's, on elements of 1e-2: some thousand roundings.
const BAR: f64 = 1e-13;

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

/// `kernel` with its ∇ρ, and with zero σ partials: a GGA's kernel of an LDA.
fn as_gga<'a>(kernel: &KsKernel<'a>, dm: &[f64]) -> KsKernel<'a> {
    let density = ks_density::density(kernel.ao, dm, &kernel.grid.points, 1);
    let zero = |&grad: &[f64; 3]| Gga {
        vsigma: 0.0,
        v2rhosigma: 0.0,
        v2sigma2: 0.0,
        grad,
    };
    KsKernel {
        gga: density.grad.iter().map(zero).collect(),
        rho: kernel.rho.clone(),
        rho2: kernel.rho2.clone(),
        ..*kernel
    }
}

#[test]
fn apply2_at_zero_sigma_partials_is_the_lda_s() {
    let (z, nuclei) = molecule("water");
    let set = basis(&z, &nuclei);
    let ao = Ao::new(&set);
    let nao = ao.nao();
    let grid = MolecularGrid::new(&z, &nuclei, 1, Scheme::Ssf).expect("the grid");
    let dm = density_matrix(65560, nao);
    let (x, y) = (symmetric(65561, nao), symmetric(65562, nao));
    let lda = KsKernel::new(&grid, &ao, &dm, LDA);
    let off = largest_difference(&as_gga(&lda, &dm).apply2(&x, &y), &lda.apply2(&x, &y));
    println!("off {off:.1e}");
    assert!(off <= BAR, "{off:e}");
}

#[test]
fn gradient_at_zero_sigma_partials_is_the_lda_s() {
    let (z, nuclei) = molecule("water");
    let set = basis(&z, &nuclei);
    let nao = Ao::new(&set).nao();
    let grid = MolecularGrid::new(&z, &nuclei, 1, Scheme::Ssf).expect("the grid");
    let dm = density_matrix(65610, nao);
    let (x, y) = (symmetric(65611, nao), symmetric(65612, nao));
    let [lda, gga] = [0, 1]
        .map(|order| form_gradient(&grid, &set, [&dm, &x, &y], LDA, order).expect("a gradient"));
    let off = largest_difference(&gga, &lda);
    println!("off {off:.1e}");
    assert!(off <= BAR, "{off:e}");
}

#[test]
fn derivative_at_zero_sigma_partials_is_the_lda_s() {
    let (z, nuclei) = molecule("water");
    let set = basis(&z, &nuclei);
    let nao = Ao::new(&set).nao();
    let grid = MolecularGrid::new(&z, &nuclei, 1, Scheme::Ssf).expect("the grid");
    let dm = density_matrix(65600, nao);
    let x = symmetric(65601, nao);
    let a = [0.3, -0.2, 0.5, -0.1, 0.4, 0.2, -0.4, 0.1, 0.3];
    let [lda, gga] = [0, 1].map(|order| {
        matrix_derivative(&grid, &set, [&dm, &x], LDA, &a, order).expect("a derivative")
    });
    let off = largest_difference(&gga, &lda);
    println!("off {off:.1e}");
    assert!(off <= BAR, "{off:e}");
}

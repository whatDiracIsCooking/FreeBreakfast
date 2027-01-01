//! Diagonalizes the effective Hamiltonian over the roots, on the host.

use contracts::debug_requires;
use fb_core::dense::{ascending, jacobi};
use fb_core::eq;

/// Builds the effective Hamiltonian H_eff = E δ + ½ (C + Cᵀ) over the
/// roots' CASSCF `energies` and the couplings' `totals`, and returns its
/// eigenpairs, on the host by [`jacobi`].
///
/// `totals` is `C_IJ` at `I n + J`, each coupling's sum over the
/// classes. The eigenpairs are the eigenvalues ascending, and the eigenvectors column k
/// at `k n`, each signed so its largest-magnitude component is positive.
///
/// ```
/// use fb_mrpt::class_solve::heff;
///
/// // H_eff = [[-1, 0.1], [0.1, -1]]: -1.1 along (1, -1), -0.9 along (1, 1).
/// let (values, vectors) = heff(&[-1.0, -1.0], &[0.0, 0.1, 0.1, 0.0]);
/// assert!((values[0] + 1.1).abs() < 1e-14 && (values[1] + 0.9).abs() < 1e-14);
/// let h = std::f64::consts::FRAC_1_SQRT_2;
/// assert!((vectors[0].abs() - h).abs() < 1e-14 && vectors[0] * vectors[1] < 0.0);
/// assert!((vectors[2] - h).abs() < 1e-14 && (vectors[3] - h).abs() < 1e-14);
/// ```
#[debug_requires(
    eq!(totals.len(), energies.len() * energies.len()),
    "a coupling an ordered pair of roots"
)]
#[must_use]
pub fn heff(energies: &[f64], totals: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = energies.len();
    let mut a: Vec<f64> = (0..n * n)
        .map(|at| {
            let (i, j) = (at % n, at / n);
            let diagonal = if i == j { energies[i] } else { 0.0 };
            diagonal + 0.5 * (totals[i * n + j] + totals[j * n + i])
        })
        .collect();
    let mut vectors: Vec<f64> = (0..n * n).map(|_| 0.0).collect();
    jacobi(&mut a, &mut vectors, n);
    let order = ascending(&a, n);
    let values = order.iter().map(|&k| a[k + n * k]).collect();
    let sorted = (order.iter())
        .flat_map(|&k| {
            let u = &vectors[k * n..(k + 1) * n];
            let big = u
                .iter()
                .fold(0.0_f64, |b, x| if x.abs() > b.abs() { *x } else { b });
            u.iter().map(move |x| x * big.signum())
        })
        .collect();
    (values, sorted)
}

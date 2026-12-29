//! The closed shell's energy-weighted density on the host, which the
//! one-electron gradient, Hessian and cubic contract the overlap's
//! derivatives with.

use contracts::debug_requires;
use fb_core::le;

/// W = 2 C_occ diag(ε_occ) C_occᵀ into `w`, `n × n` column-major.
///
/// From
/// `c`, `n × n` column-major, its first `n_occ` columns the occupied
/// orbitals, and their energies `epsilon`: the lower triangle summed, the
/// upper its mirror.
///
/// ```
/// // One orbital, (1, 1)/√2, at ε = −0.5: W = 2 ε c cᵀ, every element −0.5.
/// let h = 0.5_f64.sqrt();
/// let mut w = [0.0; 4];
/// fb_scf::energy_weighted_density(2, 1, &[h, h, h, -h], &[-0.5, 0.3], &mut w);
/// assert!(w.iter().all(|v| (v + 0.5).abs() < 1e-15));
/// ```
#[debug_requires(
    le!(n * n, c.len()) && le!(n_occ, epsilon.len()) && le!(n * n, w.len()),
    "C and W hold n × n and ε the occupied orbitals"
)]
pub fn energy_weighted_density(n: usize, n_occ: usize, c: &[f64], epsilon: &[f64], w: &mut [f64]) {
    for q in 0..n {
        for p in q..n {
            let v = (0..n_occ)
                .map(|i| epsilon[i] * c[p + n * i] * c[q + n * i])
                .sum::<f64>();
            w[p + n * q] = 2.0 * v;
            w[q + n * p] = 2.0 * v;
        }
    }
}

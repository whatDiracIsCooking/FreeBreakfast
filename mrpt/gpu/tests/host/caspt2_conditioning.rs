//! The bar of a thin root's own direction, d ε / σ_k
//! (`docs/caspt2_gradient.md`, "The bars"), as the tests take it from a
//! class's U: at a rectangular U = V σ^−½ W of chosen σ, a mode dropped for
//! each row past its columns, it is d ε over the least σ of the largest.

use fb_core::dense::matmul;

use crate::common::caspt2_stationarity::basis_conditioning;

/// Givens' rotation of `n` by 0.6 and 0.8 in the plane (p, q), column-major.
fn turned(n: usize, p: usize, q: usize) -> Vec<f64> {
    let mut g: Vec<f64> = (0..n * n)
        .map(|at| f64::from(u8::from(at / n == at % n)))
        .collect();
    (g[p + n * p], g[q + n * q]) = (0.6, 0.6);
    (g[p + n * q], g[q + n * p]) = (-0.8, 0.8);
    g
}

#[test]
fn a_rectangular_bases_conditioning_is_its_least_kept_eigenvalues() {
    let (d, kept) = (5, 3);
    let sigma: [f64; 3] = [2.0, 2e-2, 2e-5];
    let mut rows = turned(d, 0, 3);
    for (p, q) in [(1, 4), (2, 3), (0, 1)] {
        rows = matmul(&rows, &turned(d, p, q), d, d, d);
    }
    // V's first columns over σ^½, then W.
    let scaled: Vec<f64> = (rows[..d * kept].iter().enumerate())
        .map(|(at, v)| v / sigma[at / d].sqrt())
        .collect();
    let w = matmul(&turned(kept, 0, 1), &turned(kept, 1, 2), kept, kept, kept);
    let u = matmul(&scaled, &w, d, kept, kept);
    let got = basis_conditioning(&u, d);
    let want = 5.0 * f64::EPSILON * 1e5;
    // UᵀU's least eigenvalue is known to ε of its largest, 1e5 over it.
    assert!(
        (got / want - 1.0).abs() < 1e-9,
        "{got:e} of a U whose d ε / σ_k is {want:e}"
    );
}

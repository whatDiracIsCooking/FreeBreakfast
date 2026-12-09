//! What `fb-mcscf`'s tests share: the finite-difference references
//! ([`fd`]), and the host's κ, rotation and corrected gradient a
//! difference of the orbital gradient is taken over.

#![allow(
    dead_code,
    reason = "each test binary uses its own part of the shared helpers"
)]

use fb_mcscf::orbital_pairs::Pairs;

pub mod fd;

/// `G + t [κ, G] / 2` over the pairs, `G = 2 (F − Fᵀ)` from the full F.
pub fn corrected(pairs: &Pairs, m: usize, f: &[f64], kappa: &[f64], t: f64) -> Vec<f64> {
    let g: Vec<f64> = (0..m * m)
        .map(|at| {
            let (p, q) = (at % m, at / m);
            2.0 * (f[p + m * q] - f[q + m * p])
        })
        .collect();
    let mut out = vec![0.0; pairs.count()];
    for q in 0..m {
        for p in q + 1..m {
            if let Some(at) = pairs.position(p, q) {
                let commutator: f64 = (0..m)
                    .map(|r| kappa[p + m * r] * g[r + m * q] - g[p + m * r] * kappa[r + m * q])
                    .sum();
                out[at] = g[p + m * q] + 0.5 * t * commutator;
            }
        }
    }
    out
}

/// The antisymmetric κ of the packed `x`, full and column-major.
pub fn kappa_of(pairs: &Pairs, m: usize, x: &[f64]) -> Vec<f64> {
    let mut kappa = vec![0.0; m * m];
    for q in 0..m {
        for p in q + 1..m {
            if let Some(at) = pairs.position(p, q) {
                kappa[p + m * q] = x[at];
                kappa[q + m * p] = -x[at];
            }
        }
    }
    kappa
}

/// `C exp(t κ)` on the host, `c` `n × m`, by the series, which at
/// `‖t κ‖ ≤ 1e-3` is converged in a handful of terms.
pub fn rotated(c: &[f64], n: usize, m: usize, kappa: &[f64], t: f64) -> Vec<f64> {
    let multiply = |a: &[f64], rows: usize, b: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; rows * m];
        for j in 0..m {
            for k in 0..m {
                let bkj = b[k + m * j];
                for i in 0..rows {
                    out[i + rows * j] += a[i + rows * k] * bkj;
                }
            }
        }
        out
    };
    let mut exp: Vec<f64> = (0..m * m)
        .map(|at| if at % m == at / m { 1.0 } else { 0.0 })
        .collect();
    let mut term = exp.clone();
    for k in 1..30 {
        term = multiply(&term, m, kappa)
            .into_iter()
            .map(|v| v * t / f64::from(k))
            .collect();
        let size = term.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        for (e, v) in exp.iter_mut().zip(&term) {
            *e += v;
        }
        if size < 1e-20 {
            break;
        }
    }
    multiply(c, n, &exp)
}

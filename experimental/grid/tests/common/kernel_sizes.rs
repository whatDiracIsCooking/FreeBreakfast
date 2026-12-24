//! The magnitudes the rounding bounds of the kernel's checks take. A test
//! takes this file by path:
//!
//! ```ignore
//! #[path = "common/kernel_sizes.rs"]
//! mod kernel_sizes;
//! ```

// Each test binary that takes this file reads the part it needs.
#![allow(dead_code)]

use fb_grid::xc::Functional;

pub fn norm(x: [f64; 3]) -> f64 {
    x.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// `|∇φ_μ|` at point p of the block `phi`, 0 where it holds the values alone.
pub fn slope(phi: &[f64], n: usize, nao: usize, p: usize, mu: usize) -> f64 {
    if phi.len() == n * nao {
        return 0.0;
    }
    norm([1, 2, 3].map(|k| phi[p + n * (mu + nao * k)]))
}

/// At each point `M_X = Σ_μν |X_μν φ_μ φ_ν|` and
/// `G_X = 2 Σ_μν |X_μν| |∇φ_μ| |φ_ν|`: the terms of X's |ρ| and of its |∇ρ|.
pub fn terms(phi: &[f64], n: usize, nao: usize, x: &[f64]) -> Vec<[f64; 2]> {
    (0..n)
        .map(|p| {
            let mut out = [0.0; 2];
            for nu in 0..nao {
                let half: f64 = (0..nao)
                    .map(|mu| (x[mu + nao * nu] * phi[p + n * mu]).abs())
                    .sum();
                out[0] += half * phi[p + n * nu].abs();
                out[1] += 2.0 * half * slope(phi, n, nao, p, nu);
            }
            out
        })
        .collect()
}

/// The functional's partials at a point, in size, and `|∇ρ|`: the changes of
/// `vrho` and of `u = 2 vsigma ∇ρ` they make, every term's magnitude taken.
pub struct Sizes {
    pub grad: f64,
    pub vsigma: f64,
    pub second: [f64; 3],
    pub third: [f64; 4],
}

impl Sizes {
    pub fn new(functional: Functional, rho: f64, sigma: f64) -> Self {
        let (xc, second, third) = functional.eval3(rho, sigma);
        Self {
            grad: sigma.sqrt(),
            vsigma: xc.vsigma.abs(),
            second: [second.v2rho2, second.v2rhosigma, second.v2sigma2].map(f64::abs),
            third: [
                third.v3rho3,
                third.v3rho2sigma,
                third.v3rhosigma2,
                third.v3sigma3,
            ]
            .map(f64::abs),
        }
    }

    /// The first changes, along a change of ρ of size `a[0]` and of ∇ρ of
    /// size `a[1]`.
    pub fn change(&self, [a, ga]: [f64; 2]) -> [f64; 2] {
        let [rr, rs, ss] = self.second;
        let s = 2.0 * self.grad * ga;
        [
            rr * a + rs * s,
            2.0 * ((rs * a + ss * s) * self.grad + self.vsigma * ga),
        ]
    }

    /// The second changes, along two.
    pub fn change2(&self, [a, ga]: [f64; 2], [b, gb]: [f64; 2]) -> [f64; 2] {
        let ([_, rs, ss], [rrr, rrs, rss, sss]) = (self.second, self.third);
        let (sa, sb, sab) = (2.0 * self.grad * ga, 2.0 * self.grad * gb, 2.0 * ga * gb);
        let mixed = a * sb + sa * b;
        let vsigma = rrs * a * b + rss * mixed + sss * sa * sb + ss * sab;
        [
            rrr * a * b + rrs * mixed + rss * sa * sb + rs * sab,
            2.0 * (vsigma * self.grad + (rs * a + ss * sa) * gb + (rs * b + ss * sb) * ga),
        ]
    }
}

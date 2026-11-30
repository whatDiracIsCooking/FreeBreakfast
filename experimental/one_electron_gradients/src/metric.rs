//! The density-fitting Coulomb metric's derivative, `Σ M d(P|Q)/dR`, with
//! `(P|Q)` the two-centre two-electron integral over an aux basis.
//!
//! McMurchie-Davidson with one function per electron, directly in the
//! solid harmonics, as `fb-integrals-host`'s `df_metric`. A column of a
//! shell's harmonics' block is a harmonic polynomial `H` of degree `l`,
//! and Hobson's theorem gives `H(r_A) exp(-a r_A²) = H(∇_A) exp(-a r_A²)
//! / (2a)^l`: the Hermite Gaussians of the top order alone, with no
//! expansion. So a primitive pair is
//!
//! ```text
//! (a|b) = 2 pi^(5/2) / (a b sqrt(a + b)) / ((2a)^la (2b)^lb)
//!         * (-1)^lb * Σ H_a[tuv] H_b[t'u'v'] R_{t+t',u+u',v+v'}
//! ```
//!
//! with `R_tuv` at `a b / (a + b)` over `A - B`. A Hermite Gaussian's
//! derivative by its centre is the next one up, so the bra's derivative
//! along `k` reads `R` one order higher in `k`, and the exponents stay in
//! a scalar: a contracted shell pair sums its primitives' `R` of order
//! `la + lb + 1` once, and the pair's block of the matrix meets that sum.
//! The metric is translationally invariant, so the ket's derivative is
//! the bra's negated and pairs on one atom are skipped.

use std::f64::consts::PI;

use fb_basis::BasisSet;

use crate::hermite::hermite_coulomb;
use crate::shell::{cartesian_block, fold_pairs, pairs, shells};

/// `Σ_PQ M_PQ d(P|Q)/dR` over the aux basis `aux`, `n_atom × 3` at
/// `[3 A + k]`, for the spherical `m`, `naux_sphe²` column-major. Each
/// shell pair reads its two blocks of `m`, so no symmetrized copy of a
/// matrix this size is made.
#[must_use]
pub fn metric_gradient(aux: &BasisSet, m: &[f64]) -> Vec<f64> {
    let sh = shells(aux);
    let ns = aux.nao_sphe() as usize;
    assert_eq!(m.len(), ns * ns, "m is naux_sphe²");
    let work = pairs(sh.len(), |a, b| sh[a].atom != sh[b].atom);
    fold_pairs(&work, 3 * aux.natoms() as usize, |g, a, b| {
        let (sa, sb) = (&sh[a], &sh[b]);
        let (la, lb) = (sa.l, sb.l);
        let (nca, ncb) = (sa.ncart(), sb.ncart());
        let block = cartesian_block(m, ns, sa, sb);
        let mirror = cartesian_block(m, ns, sb, sa);
        let lr = la + lb + 1;
        let d = lr + 1;
        let cube = d * d * d;
        let mut r = vec![0.0; cube];
        let mut rw = vec![0.0; cube * d];
        let mut sum = vec![0.0; cube];
        let ab = [0, 1, 2].map(|k| sa.center[k] - sb.center[k]);
        for &(xa, ca) in &sa.prims {
            for &(xb, cb) in &sb.prims {
                hermite_coulomb(lr, xa * xb / (xa + xb), ab, &mut r, &mut rw);
                let w = 2.0 * PI.powf(2.5) / (xa * xb * (xa + xb).sqrt()) * ca * cb
                    / ((2.0 * xa).powi(la as i32) * (2.0 * xb).powi(lb as i32));
                sum.iter_mut().zip(&r).for_each(|(s, x)| *s += w * x);
            }
        }
        // The ket's Hermite sign.
        let sign = if lb % 2 == 0 { 1.0 } else { -1.0 };
        let mut f = [0.0; 3];
        for (ma, pa) in sa.powers.iter().enumerate() {
            for (mb, pb) in sb.powers.iter().enumerate() {
                // Both orders of the pair.
                let mv = block[ma * ncb + mb] + mirror[mb * nca + ma];
                let at = ((pa[0] + pb[0]) * d + pa[1] + pb[1]) * d + pa[2] + pb[2];
                f[0] += mv * sum[at + d * d];
                f[1] += mv * sum[at + d];
                f[2] += mv * sum[at + 1];
            }
        }
        for k in 0..3 {
            g[3 * sa.atom + k] += sign * f[k];
            g[3 * sb.atom + k] -= sign * f[k];
        }
    })
}

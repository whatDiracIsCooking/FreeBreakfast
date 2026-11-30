//! The density-fitting Coulomb metric's second derivative,
//! `Σ M d²(P|Q)/dR dR'`, with `(P|Q)` the two-centre two-electron
//! integral over an aux basis.
//!
//! `one_electron_gradients`' `metric_gradient`, one order up:
//! McMurchie-Davidson with one function per electron, directly in the
//! solid harmonics. By Hobson's theorem a spherical Gaussian is the
//! Hermite Gaussians of its top order alone, over `(2a)^l`, and a Hermite
//! Gaussian's derivative by its centre is the next one up. So the bra's
//! second derivative along `k` and `l` reads `R_tuv` two orders higher,
//! one in `k` and one in `l`, and the exponents stay in a scalar: a
//! contracted shell pair sums its primitives' `R` of order `la + lb + 2`
//! once, and the pair's block of the matrix meets that sum six times.
//! The metric is translationally invariant, so the bra-bra block is also
//! the ket-ket one and minus the two mixed ones, and a shell pair on one
//! atom adds nothing.

use std::f64::consts::PI;

use fb_basis::BasisSet;

use crate::hermite::hermite_coulomb;
use crate::second::scatter_invariant;
use crate::shell::{cartesian_block, fold_pairs, pairs, shells};

/// `Σ_PQ M_PQ d²(P|Q)/dR_Ak dR_Bl` over the aux basis `aux`,
/// `3 n_atom × 3 n_atom` at `[(3 A + k) 3 n_atom + (3 B + l)]`, for the
/// spherical `m`, `naux_sphe²` column-major. Each shell pair reads its
/// two blocks of `m`, so no symmetrized copy of a matrix this size is
/// made.
#[must_use]
pub fn metric_hessian(aux: &BasisSet, m: &[f64]) -> Vec<f64> {
    let sh = shells(aux);
    let ns = aux.nao_sphe() as usize;
    assert_eq!(m.len(), ns * ns, "m is naux_sphe²");
    let n3 = 3 * aux.natoms() as usize;
    let work = pairs(sh.len(), |a, b| sh[a].atom != sh[b].atom);
    fold_pairs(&work, n3 * n3, |g, a, b| {
        let (sa, sb) = (&sh[a], &sh[b]);
        let (la, lb) = (sa.l, sb.l);
        let (nca, ncb) = (sa.ncart(), sb.ncart());
        let block = cartesian_block(m, ns, sa, sb);
        let mirror = cartesian_block(m, ns, sb, sa);
        let lr = la + lb + 2;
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
        // Two orders up: xx, xy, xz, yy, yz, zz.
        let up = [2 * d * d, d * d + d, d * d + 1, 2 * d, d + 1, 2];
        // The ket's Hermite sign.
        let sign = if lb % 2 == 0 { 1.0 } else { -1.0 };
        let mut x = [0.0; 6];
        for (ma, pa) in sa.powers.iter().enumerate() {
            for (mb, pb) in sb.powers.iter().enumerate() {
                // Both orders of the pair.
                let mv = sign * (block[ma * ncb + mb] + mirror[mb * nca + ma]);
                let at = ((pa[0] + pb[0]) * d + pa[1] + pb[1]) * d + pa[2] + pb[2];
                for (o, step) in x.iter_mut().zip(up) {
                    *o += mv * sum[at + step];
                }
            }
        }
        scatter_invariant(g, n3, sa.atom, sb.atom, &x);
    })
}

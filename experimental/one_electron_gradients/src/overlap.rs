//! The overlap's derivative, `Σ M dS/dR`.
//!
//! Obara-Saika per axis, differentiated on the bra's centre. S is
//! translationally invariant, so the ket's derivative is the bra's negated
//! and a shell pair on one atom adds nothing: it is skipped.

use fb_basis::BasisSet;

use crate::shell::{
    by_centre, cartesian_block, fold_pairs, overlap_1d, pairs, shells, symmetrized,
};

/// `Σ_mn M_mn dS_mn/dR` over `basis`, `n_atom × 3` at `[3 A + k]`, for the
/// spherical `m`, `nao_sphe²` column-major (symmetrized first).
#[must_use]
pub fn overlap_gradient(basis: &BasisSet, m: &[f64]) -> Vec<f64> {
    let sh = shells(basis);
    let ns = basis.nao_sphe() as usize;
    let m = symmetrized(m, ns, "m");
    let work = pairs(sh.len(), |a, b| sh[a].atom != sh[b].atom);
    fold_pairs(&work, 3 * basis.natoms() as usize, |g, a, b| {
        let (sa, sb) = (&sh[a], &sh[b]);
        let ncb = sb.ncart();
        let block = cartesian_block(&m, ns, sa, sb);
        // The derivative reads i + 1.
        let (im, jm) = (sa.l + 1, sb.l);
        let w = jm + 1;
        let stride = (im + 1) * w;
        let mut s = vec![0.0; 3 * stride];
        let mut ds = [0.0; 3];
        for &(ea, ca) in &sa.prims {
            for &(eb, cb) in &sb.prims {
                for k in 0..3 {
                    let line = &mut s[k * stride..(k + 1) * stride];
                    overlap_1d(im, jm, ea, eb, sa.center[k], sb.center[k], line);
                }
                let at = |k: usize, i: usize, j: usize| s[k * stride + i * w + j];
                // Both orders of the pair (a and b are on different atoms).
                let c = 2.0 * ca * cb;
                for (ma, pa) in sa.powers.iter().enumerate() {
                    for (mb, pb) in sb.powers.iter().enumerate() {
                        let mv = block[ma * ncb + mb];
                        if mv == 0.0 {
                            continue;
                        }
                        let sv = [0, 1, 2].map(|k| at(k, pa[k], pb[k]));
                        for k in 0..3 {
                            let (k1, k2) = ((k + 1) % 3, (k + 2) % 3);
                            let dk = by_centre(ea, pa[k], |i| at(k, i, pb[k]));
                            ds[k] += c * mv * dk * sv[k1] * sv[k2];
                        }
                    }
                }
            }
        }
        for k in 0..3 {
            g[3 * sa.atom + k] += ds[k];
            g[3 * sb.atom + k] -= ds[k];
        }
    })
}

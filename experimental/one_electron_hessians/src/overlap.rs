//! The overlap's second derivative, `Σ M d²S/dR dR'`.
//!
//! Obara-Saika per axis, differentiated twice on the bra's centre. S is
//! translationally invariant, so the ket's derivative is the bra's
//! negated: the bra-bra block is also the ket-ket one and minus the two
//! mixed ones, and a shell pair on one atom adds nothing.

use fb_basis::BasisSet;

use crate::second::{bra_bra, scatter_invariant};
use crate::shell::{
    by_centre, cartesian_block, fold_pairs, overlap_1d, pairs, shells, symmetrized,
};

/// `Σ_mn M_mn d²S_mn/dR_Ak dR_Bl` over `basis`, `3 n_atom × 3 n_atom` at
/// `[(3 A + k) 3 n_atom + (3 B + l)]`, for the spherical `m`, `nao_sphe²`
/// column-major (symmetrized first).
#[must_use]
pub fn overlap_hessian(basis: &BasisSet, m: &[f64]) -> Vec<f64> {
    let sh = shells(basis);
    let ns = basis.nao_sphe() as usize;
    let m = symmetrized(m, ns, "m");
    let n3 = 3 * basis.natoms() as usize;
    let work = pairs(sh.len(), |a, b| sh[a].atom != sh[b].atom);
    fold_pairs(&work, n3 * n3, |g, a, b| {
        let (sa, sb) = (&sh[a], &sh[b]);
        let ncb = sb.ncart();
        let block = cartesian_block(&m, ns, sa, sb);
        // The second derivative reads i + 2.
        let (im, jm) = (sa.l + 2, sb.l);
        let w = jm + 1;
        let stride = (im + 1) * w;
        let mut s = vec![0.0; 3 * stride];
        let mut x = [0.0; 6];
        for &(ea, ca) in &sa.prims {
            for &(eb, cb) in &sb.prims {
                for k in 0..3 {
                    let line = &mut s[k * stride..(k + 1) * stride];
                    overlap_1d(im, jm, ea, eb, sa.center[k], sb.center[k], line);
                }
                let at = |k: usize, i: usize, j: usize| s[k * stride + i * w + j];
                let d1 = |k: usize, i: usize, j: usize| by_centre(ea, i, |i| at(k, i, j));
                // Both orders of the pair (a and b are on different atoms).
                let c = 2.0 * ca * cb;
                for (ma, pa) in sa.powers.iter().enumerate() {
                    for (mb, pb) in sb.powers.iter().enumerate() {
                        let mv = block[ma * ncb + mb];
                        if mv == 0.0 {
                            continue;
                        }
                        let v = [0, 1, 2].map(|k| at(k, pa[k], pb[k]));
                        let d = [0, 1, 2].map(|k| d1(k, pa[k], pb[k]));
                        let dd = [0, 1, 2].map(|k| by_centre(ea, pa[k], |i| d1(k, i, pb[k])));
                        for (o, t) in x.iter_mut().zip(bra_bra(v, d, dd)) {
                            *o += c * mv * t;
                        }
                    }
                }
            }
        }
        scatter_invariant(g, n3, sa.atom, sb.atom, &x);
    })
}

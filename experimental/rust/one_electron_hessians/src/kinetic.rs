//! The kinetic energy's second derivative, `Σ M d²T/dR dR'`.
//!
//! The one-dimensional kinetic integral is read off the overlaps,
//! `t_ij = b (2j + 1) s_ij - 2 b² s_i,j+2 - j (j - 1) / 2 s_i,j-2`, and
//! `T = t_x s_y s_z + s_x t_y s_z + s_x s_y t_z`: three products of axis
//! factors, each differentiated twice on the bra's centre. T is
//! translationally invariant, so that block gives the other three and
//! one-atom pairs are skipped.

use fb_basis::BasisSet;

use crate::second::{bra_bra, scatter_invariant};
use crate::shell::{
    by_centre, cartesian_block, fold_pairs, overlap_1d, pairs, shells, symmetrized,
};

/// `Σ_mn M_mn d²T_mn/dR_Ak dR_Bl` over `basis`, `3 n_atom × 3 n_atom` at
/// `[(3 A + k) 3 n_atom + (3 B + l)]`, for the spherical `m`, `nao_sphe²`
/// column-major (symmetrized first).
#[must_use]
pub fn kinetic_hessian(basis: &BasisSet, m: &[f64]) -> Vec<f64> {
    let sh = shells(basis);
    let ns = basis.nao_sphe() as usize;
    let m = symmetrized(m, ns, "m");
    let n3 = 3 * basis.natoms() as usize;
    let work = pairs(sh.len(), |a, b| sh[a].atom != sh[b].atom);
    fold_pairs(&work, n3 * n3, |g, a, b| {
        let (sa, sb) = (&sh[a], &sh[b]);
        let ncb = sb.ncart();
        let block = cartesian_block(&m, ns, sa, sb);
        // T reads j + 2, the second derivative i + 2.
        let (im, jm) = (sa.l + 2, sb.l + 2);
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
                let t1 = |k: usize, i: usize, j: usize| {
                    let mut v =
                        eb * (2 * j + 1) as f64 * at(k, i, j) - 2.0 * eb * eb * at(k, i, j + 2);
                    if j >= 2 {
                        v -= 0.5 * (j * (j - 1)) as f64 * at(k, i, j - 2);
                    }
                    v
                };
                // An axis factor, its bra derivative and its second.
                let three =
                    |f: &dyn Fn(usize, usize, usize) -> f64, k: usize, i: usize, j: usize| {
                        let d1 = |i: usize| by_centre(ea, i, |i| f(k, i, j));
                        [f(k, i, j), d1(i), by_centre(ea, i, d1)]
                    };
                let c = 2.0 * ca * cb;
                for (ma, pa) in sa.powers.iter().enumerate() {
                    for (mb, pb) in sb.powers.iter().enumerate() {
                        let mv = block[ma * ncb + mb];
                        if mv == 0.0 {
                            continue;
                        }
                        let sv = [0, 1, 2].map(|k| three(&at, k, pa[k], pb[k]));
                        let tv = [0, 1, 2].map(|k| three(&t1, k, pa[k], pb[k]));
                        // r is the axis that carries t.
                        for r in 0..3 {
                            let pick = |n: usize| {
                                [0, 1, 2].map(|k| if k == r { tv[k][n] } else { sv[k][n] })
                            };
                            for (o, t) in x.iter_mut().zip(bra_bra(pick(0), pick(1), pick(2))) {
                                *o += c * mv * t;
                            }
                        }
                    }
                }
            }
        }
        scatter_invariant(g, n3, sa.atom, sb.atom, &x);
    })
}

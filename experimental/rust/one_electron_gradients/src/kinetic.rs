//! The kinetic energy's derivative, `Σ M dT/dR`.
//!
//! The one-dimensional kinetic integral is read off the overlaps,
//! `t_ij = b (2j + 1) s_ij - 2 b² s_i,j+2 - j (j - 1) / 2 s_i,j-2`, and
//! `T = t_x s_y s_z + s_x t_y s_z + s_x s_y t_z`. It is differentiated on the
//! bra's centre; T is translationally invariant, so the ket's derivative is
//! the bra's negated and one-atom pairs are skipped.

use fb_basis::BasisSet;

use crate::shell::{
    by_centre, cartesian_block, fold_pairs, overlap_1d, pairs, shells, symmetrized,
};

/// `Σ_mn M_mn dT_mn/dR` over `basis`, `n_atom × 3` at `[3 A + k]`, for the
/// spherical `m`, `nao_sphe²` column-major (symmetrized first).
#[must_use]
pub fn kinetic_gradient(basis: &BasisSet, m: &[f64]) -> Vec<f64> {
    let sh = shells(basis);
    let ns = basis.nao_sphe() as usize;
    let m = symmetrized(m, ns, "m");
    let work = pairs(sh.len(), |a, b| sh[a].atom != sh[b].atom);
    fold_pairs(&work, 3 * basis.natoms() as usize, |g, a, b| {
        let (sa, sb) = (&sh[a], &sh[b]);
        let ncb = sb.ncart();
        let block = cartesian_block(&m, ns, sa, sb);
        // T reads j + 2, the derivative i + 1.
        let (im, jm) = (sa.l + 1, sb.l + 2);
        let w = jm + 1;
        let stride = (im + 1) * w;
        let mut s = vec![0.0; 3 * stride];
        let mut dt = [0.0; 3];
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
                let c = 2.0 * ca * cb;
                for (ma, pa) in sa.powers.iter().enumerate() {
                    for (mb, pb) in sb.powers.iter().enumerate() {
                        let mv = block[ma * ncb + mb];
                        if mv == 0.0 {
                            continue;
                        }
                        let sv = [0, 1, 2].map(|k| at(k, pa[k], pb[k]));
                        let tv = [0, 1, 2].map(|k| t1(k, pa[k], pb[k]));
                        for k in 0..3 {
                            let (k1, k2) = ((k + 1) % 3, (k + 2) % 3);
                            let dsk = by_centre(ea, pa[k], |i| at(k, i, pb[k]));
                            let dtk = by_centre(ea, pa[k], |i| t1(k, i, pb[k]));
                            dt[k] += c
                                * mv
                                * (dtk * sv[k1] * sv[k2]
                                    + dsk * (tv[k1] * sv[k2] + sv[k1] * tv[k2]));
                        }
                    }
                }
            }
        }
        for k in 0..3 {
            g[3 * sa.atom + k] += dt[k];
            g[3 * sb.atom + k] -= dt[k];
        }
    })
}

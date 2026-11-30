//! The overlap's fourth derivative, `Σ M d⁴S/dR dR' dR'' dR'''`.
//!
//! Obara-Saika per axis, differentiated four times on the bra's centre.
//! S is translationally invariant, so the ket's derivative is the bra's
//! negated: the bra's fifteen fourth derivatives give all sixteen blocks of a
//! shell pair, each with the sign of how many derivatives moved to the
//! ket, and a shell pair on one atom adds nothing.

use fb_basis::BasisSet;

use crate::fourth::{BRA, bra_fourth, derived, per_pair, scatter_invariant};
use crate::shell::{cartesian_block, overlap_1d, pairs, shells, symmetrized};

/// `Σ_mn M_mn d⁴S_mn/dR_Ak dR_Bl dR_Cm dR_Dn` over `basis`, `(3 n_atom)⁴` at
/// `[(((3 A + k) 3 n_atom + (3 B + l)) 3 n_atom + (3 C + m)) 3 n_atom + (3 D + n)]`,
/// for the spherical `m`, `nao_sphe²` column-major (symmetrized first).
#[must_use]
pub fn overlap_fourth(basis: &BasisSet, m: &[f64]) -> Vec<f64> {
    let sh = shells(basis);
    let ns = basis.nao_sphe() as usize;
    let m = symmetrized(m, ns, "m");
    let n3 = 3 * basis.natoms() as usize;
    let work = pairs(sh.len(), |a, b| sh[a].atom != sh[b].atom);
    let found = per_pair(&work, BRA, |x, a, b| {
        let (sa, sb) = (&sh[a], &sh[b]);
        let ncb = sb.ncart();
        let block = cartesian_block(&m, ns, sa, sb);
        // The fourth derivative reads i + 4.
        let (im, jm) = (sa.l + 4, sb.l);
        let w = jm + 1;
        let stride = (im + 1) * w;
        let mut s = vec![0.0; 3 * stride];
        for &(ea, ca) in &sa.prims {
            for &(eb, cb) in &sb.prims {
                for k in 0..3 {
                    let line = &mut s[k * stride..(k + 1) * stride];
                    overlap_1d(im, jm, ea, eb, sa.center[k], sb.center[k], line);
                }
                // Both orders of the pair (a and b are on different atoms).
                let c = 2.0 * ca * cb;
                for (ma, pa) in sa.powers.iter().enumerate() {
                    for (mb, pb) in sb.powers.iter().enumerate() {
                        let mv = block[ma * ncb + mb];
                        if mv == 0.0 {
                            continue;
                        }
                        let f = [0, 1, 2].map(|k| {
                            let at = |i: usize, j: usize| s[k * stride + i * w + j];
                            [0, 1, 2, 3, 4].map(|n| derived(ea, eb, [n, 0], pa[k], pb[k], &at))
                        });
                        for (o, t) in x.iter_mut().zip(bra_fourth(f)) {
                            *o += c * mv * t;
                        }
                    }
                }
            }
        }
    });
    let mut g = vec![0.0; n3 * n3 * n3 * n3];
    for (&(a, b), x) in work.iter().zip(found.as_chunks::<BRA>().0) {
        scatter_invariant(&mut g, n3, sh[a].atom, sh[b].atom, x);
    }
    g
}

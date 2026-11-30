//! The second nuclear derivatives of the Cartesian multipole moments
//! about a fixed origin O, `<m| (x - O_x)^ex (y - O_y)^ey (z - O_z)^ez |n>`:
//! the dipole (`e` summing to 1) and the quadrupole (to 2).
//!
//! **Per axis, from the overlaps**, as `one_electron_gradients`'s: with
//! `x - O_x = x_B + (B_x - O_x)`, the one-dimensional moment is
//! `M^e_ij = Σ_m C(e, m) (B_x - O_x)^(e-m) s_i,j+m`, and the moment is the
//! product of its three axes'.
//!
//! **All three blocks.** The operator stays at O while the atoms move, so
//! the moments are not translationally invariant and the ket's derivative
//! is not the bra's negated. Each axis factor is taken under all six of
//! `second`'s kinds, and the bra-bra, bra-ket and ket-ket blocks are each
//! summed: 21 products of three factors per component. One-atom pairs
//! count.

use fb_basis::BasisSet;

use crate::second::{KINDS, TERMS, scatter, six, terms};
use crate::shell::{cartesian_block, fold_pairs, overlap_1d, pairs, shells, symmetrized};

/// The dipole's components, x, y, z, as powers of `(r - O)`.
const DIPOLE: [[usize; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

/// The quadrupole's components, xx, xy, xz, yy, yz, zz, as powers of
/// `(r - O)`.
const QUADRUPOLE: [[usize; 3]; 6] = [
    [2, 0, 0],
    [1, 1, 0],
    [1, 0, 1],
    [0, 2, 0],
    [0, 1, 1],
    [0, 0, 2],
];

/// `C(n, k)`.
fn binomial(n: usize, k: usize) -> f64 {
    (0..k).fold(1.0, |c, i| c * (n - i) as f64 / (i + 1) as f64)
}

/// `M^e_ij = Σ_m C(e, m) bo^(e-m) s_i,j+m` from the line's overlaps `s`
/// (row width `ws`), `bo = B - O` on that axis.
fn line_moment(s: &[f64], ws: usize, bo: f64, e: usize, i: usize, j: usize) -> f64 {
    (0..=e)
        .map(|m| binomial(e, m) * bo.powi((e - m) as i32) * s[i * ws + j + m])
        .sum()
}

/// `Σ_mn M_mn d²<m|(r - O)^e|n>/dR_Ak dR_Bl` over `basis` for each entry
/// `e` of `powers`, `3 n_atom × 3 n_atom × n_e` at
/// `[((3 A + k) 3 n_atom + (3 B + l)) n_e + c]`, for the spherical `m`,
/// `nao_sphe²` column-major (symmetrized first). O stays put.
#[must_use]
pub fn moments_hessian(
    basis: &BasisSet,
    origin: [f64; 3],
    powers: &[[usize; 3]],
    m: &[f64],
) -> Vec<f64> {
    let sh = shells(basis);
    let ns = basis.nao_sphe() as usize;
    let m = symmetrized(m, ns, "m");
    let emax = powers.iter().flatten().copied().max().unwrap_or(0);
    let nc = powers.len();
    let n3 = 3 * basis.natoms() as usize;
    let all = terms();
    let work = pairs(sh.len(), |_, _| true);
    fold_pairs(&work, n3 * n3 * nc, |g, a, b| {
        let (sa, sb) = (&sh[a], &sh[b]);
        let (la, lb) = (sa.l, sb.l);
        let ncb = sb.ncart();
        let block = cartesian_block(&m, ns, sa, sb);
        let weight = if a == b { 1.0 } else { 2.0 };
        // A second derivative reads two powers up on either side, and the
        // moment e more on the ket.
        let sj = lb + 2 + emax;
        let ws = sj + 1;
        let mut s = vec![0.0; (la + 3) * ws];
        // Each axis's moments under each kind:
        // tab[((q (emax + 1) + e) plane + i w + j) KINDS + kind].
        let w = lb + 1;
        let plane = (la + 1) * w;
        let mut tab = vec![0.0; 3 * (emax + 1) * plane * KINDS];
        let mut acc = vec![0.0; TERMS * nc];
        for &(ea, ca) in &sa.prims {
            for &(eb, cb) in &sb.prims {
                for (q, &o) in origin.iter().enumerate() {
                    overlap_1d(la + 2, sj, ea, eb, sa.center[q], sb.center[q], &mut s);
                    let bo = sb.center[q] - o;
                    for e in 0..=emax {
                        let moment = |i: usize, j: usize| line_moment(&s, ws, bo, e, i, j);
                        for i in 0..=la {
                            for j in 0..=lb {
                                let at = ((q * (emax + 1) + e) * plane + i * w + j) * KINDS;
                                tab[at..at + KINDS].copy_from_slice(&six(ea, eb, i, j, &moment));
                            }
                        }
                    }
                }
                let c = weight * ca * cb;
                for (ma, pa) in sa.powers.iter().enumerate() {
                    for (mb, pb) in sb.powers.iter().enumerate() {
                        let mv = block[ma * ncb + mb];
                        if mv == 0.0 {
                            continue;
                        }
                        let wv = c * mv;
                        for (ic, e) in powers.iter().enumerate() {
                            let f = [0, 1, 2].map(|q| {
                                let at =
                                    ((q * (emax + 1) + e[q]) * plane + pa[q] * w + pb[q]) * KINDS;
                                &tab[at..at + KINDS]
                            });
                            for (it, term) in all.iter().enumerate() {
                                let [kx, ky, kz] = term.kinds;
                                acc[it * nc + ic] += wv * f[0][kx] * f[1][ky] * f[2][kz];
                            }
                        }
                    }
                }
            }
        }
        scatter(g, n3, nc, &all, [sa.atom, sb.atom], &acc);
    })
}

/// `Σ_mn M_mn d²μ_c,mn/dR_Ak dR_Bl`, `μ_c = <m|(r - O)_c|n>`,
/// `3 n_atom × 3 n_atom × 3` at `[((3 A + k) 3 n_atom + (3 B + l)) 3 + c]`.
#[must_use]
pub fn dipole_hessian(basis: &BasisSet, origin: [f64; 3], m: &[f64]) -> Vec<f64> {
    moments_hessian(basis, origin, &DIPOLE, m)
}

/// `Σ_mn M_mn d²Q_cd,mn/dR_Ak dR_Bl`, `Q_cd = <m|(r - O)_c (r - O)_d|n>`,
/// `3 n_atom × 3 n_atom × 6` at `[((3 A + k) 3 n_atom + (3 B + l)) 6 + q]`,
/// `q` over xx, xy, xz, yy, yz, zz.
#[must_use]
pub fn quadrupole_hessian(basis: &BasisSet, origin: [f64; 3], m: &[f64]) -> Vec<f64> {
    moments_hessian(basis, origin, &QUADRUPOLE, m)
}

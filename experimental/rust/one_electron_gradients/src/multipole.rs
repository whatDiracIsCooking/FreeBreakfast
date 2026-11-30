//! The Cartesian multipole moments about a fixed origin O,
//! `<m| (x - O_x)^ex (y - O_y)^ey (z - O_z)^ez |n>`, and their nuclear
//! derivatives: the dipole (`e` summing to 1) and the quadrupole (to 2).
//!
//! **Per axis, from the overlaps.** Writing `x - O_x = x_B + (B_x - O_x)`,
//! the one-dimensional moment is a binomial sum of overlaps further up the
//! ket, `M^e_ij = Σ_m C(e, m) (B_x - O_x)^(e-m) s_i,j+m`, and the
//! three-dimensional moment is `M^ex_x M^ey_y M^ez_z`.
//!
//! **Both centres.** The operator stays at O while the atoms move, so the
//! moments are not translationally invariant: moving the whole molecule by
//! δ adds `δ_c` to `(r - O)_c`. The bra's derivative and the ket's are each
//! taken by the Gaussian rule, `∂/∂A_x [x_A^i e^(-a x_A²)] = 2a x_A^(i+1)
//! e^(..) - i x_A^(i-1) e^(..)`, on the moment table one power up and down,
//! and a shell pair on one atom counts (its two derivatives sum to the
//! translation's, not to zero).
//!
//! **What is returned.** These are the moments of the position operator,
//! with no charge: an electronic dipole moment is `-Σ D μ`. The quadrupole
//! is the plain second moment, not traceless, in the six components
//! [`QUADRUPOLE`].

use fb_basis::BasisSet;
use rayon::prelude::*;

use crate::shell::{
    CShell, by_centre, cartesian_block, fold_pairs, overlap_1d, pairs, shells, spherical_block,
    symmetrized,
};

/// The dipole's components, x, y, z, as powers of `(r - O)`.
pub const DIPOLE: [[usize; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

/// The quadrupole's components, xx, xy, xz, yy, yz, zz, as powers of
/// `(r - O)`.
pub const QUADRUPOLE: [[usize; 3]; 6] = [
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

/// One primitive pair's one-dimensional moments of every axis, `M^e_ij`,
/// `e <= emax`, `i <= imax`, `j <= jmax`.
struct Moments {
    table: Vec<f64>,
    emax: usize,
    imax: usize,
    jmax: usize,
}

impl Moments {
    fn new(emax: usize, imax: usize, jmax: usize) -> Self {
        Self {
            table: vec![0.0; 3 * (emax + 1) * (imax + 1) * (jmax + 1)],
            emax,
            imax,
            jmax,
        }
    }

    /// Fills the table for exponents `a` on `sa` and `b` on `sb` about
    /// `origin`; `s` is scratch.
    fn fill(
        &mut self,
        a: f64,
        b: f64,
        sa: &CShell,
        sb: &CShell,
        origin: [f64; 3],
        s: &mut Vec<f64>,
    ) {
        let (emax, imax, jmax) = (self.emax, self.imax, self.jmax);
        let sj = jmax + emax;
        let ws = sj + 1;
        s.resize((imax + 1) * ws, 0.0);
        let plane = (imax + 1) * (jmax + 1);
        let axes = sa.center.iter().zip(&sb.center).zip(&origin);
        for (k, ((&xa, &xb), &o)) in axes.enumerate() {
            overlap_1d(imax, sj, a, b, xa, xb, s);
            let bo = xb - o;
            for e in 0..=emax {
                let out = &mut self.table[(k * (emax + 1) + e) * plane..][..plane];
                for i in 0..=imax {
                    for j in 0..=jmax {
                        out[i * (jmax + 1) + j] = line_moment(s, ws, bo, e, i, j);
                    }
                }
            }
        }
    }

    fn at(&self, k: usize, e: usize, i: usize, j: usize) -> f64 {
        let plane = (self.imax + 1) * (self.jmax + 1);
        self.table[(k * (self.emax + 1) + e) * plane + i * (self.jmax + 1) + j]
    }
}

fn emax_of(powers: &[[usize; 3]]) -> usize {
    powers.iter().flatten().copied().max().unwrap_or(0)
}

/// The moment matrices `<m| (r - O)^e |n>` over `basis` about `origin`,
/// one spherical `nao_sphe²` column-major matrix per entry of `powers`.
/// `[[0, 0, 0]]` is the overlap.
#[must_use]
pub fn moments(basis: &BasisSet, origin: [f64; 3], powers: &[[usize; 3]]) -> Vec<Vec<f64>> {
    let sh = shells(basis);
    let ns = basis.nao_sphe() as usize;
    let emax = emax_of(powers);
    let work = pairs(sh.len(), |_, _| true);
    let blocks: Vec<Vec<Vec<f64>>> = work
        .par_iter()
        .map(|&(a, b)| {
            let (sa, sb) = (&sh[a], &sh[b]);
            let ncb = sb.ncart();
            let mut x = vec![vec![0.0; sa.ncart() * ncb]; powers.len()];
            let mut table = Moments::new(emax, sa.l, sb.l);
            let mut s = Vec::new();
            for &(ea, ca) in &sa.prims {
                for &(eb, cb) in &sb.prims {
                    table.fill(ea, eb, sa, sb, origin, &mut s);
                    let c = ca * cb;
                    for (ma, pa) in sa.powers.iter().enumerate() {
                        for (mb, pb) in sb.powers.iter().enumerate() {
                            for (xc, e) in x.iter_mut().zip(powers) {
                                xc[ma * ncb + mb] += c
                                    * (0..3)
                                        .map(|k| table.at(k, e[k], pa[k], pb[k]))
                                        .product::<f64>();
                            }
                        }
                    }
                }
            }
            x.iter().map(|xc| spherical_block(xc, sa, sb)).collect()
        })
        .collect();
    let mut out = vec![vec![0.0; ns * ns]; powers.len()];
    for (&(a, b), comps) in work.iter().zip(&blocks) {
        let (sa, sb) = (&sh[a], &sh[b]);
        let nsb = sb.nsph();
        for (m, block) in out.iter_mut().zip(comps) {
            for mu in 0..sa.nsph() {
                for nu in 0..nsb {
                    let v = block[mu * nsb + nu];
                    let (i, j) = (sa.off_sph + mu, sb.off_sph + nu);
                    m[i + ns * j] = v;
                    m[j + ns * i] = v;
                }
            }
        }
    }
    out
}

/// The dipole matrices `<m| (r - O)_c |n>`, x, y and z.
#[must_use]
pub fn dipole(basis: &BasisSet, origin: [f64; 3]) -> Vec<Vec<f64>> {
    moments(basis, origin, &DIPOLE)
}

/// The quadrupole matrices `<m| (r - O)_c (r - O)_d |n>`, in
/// [`QUADRUPOLE`]'s order.
#[must_use]
pub fn quadrupole(basis: &BasisSet, origin: [f64; 3]) -> Vec<Vec<f64>> {
    moments(basis, origin, &QUADRUPOLE)
}

/// `Σ_mn M_mn d<m|(r - O)^e|n>/dR` over `basis` for each entry `e` of
/// `powers`, `n_atom × 3 × n_e` at `[(3 A + k) n_e + c]`, for the spherical
/// `m`, `nao_sphe²` column-major (symmetrized first). O stays put.
#[must_use]
pub fn moments_gradient(
    basis: &BasisSet,
    origin: [f64; 3],
    powers: &[[usize; 3]],
    m: &[f64],
) -> Vec<f64> {
    let sh = shells(basis);
    let ns = basis.nao_sphe() as usize;
    let m = symmetrized(m, ns, "m");
    let emax = emax_of(powers);
    let nc = powers.len();
    let work = pairs(sh.len(), |_, _| true);
    fold_pairs(&work, 3 * basis.natoms() as usize * nc, |g, a, b| {
        let (sa, sb) = (&sh[a], &sh[b]);
        let ncb = sb.ncart();
        let block = cartesian_block(&m, ns, sa, sb);
        let weight = if a == b { 1.0 } else { 2.0 };
        // Each derivative reads one power up on its own side.
        let mut table = Moments::new(emax, sa.l + 1, sb.l + 1);
        let mut s = Vec::new();
        let (mut ga, mut gb) = (vec![0.0; 3 * nc], vec![0.0; 3 * nc]);
        for &(ea, ca) in &sa.prims {
            for &(eb, cb) in &sb.prims {
                table.fill(ea, eb, sa, sb, origin, &mut s);
                let c = weight * ca * cb;
                for (ma, pa) in sa.powers.iter().enumerate() {
                    for (mb, pb) in sb.powers.iter().enumerate() {
                        let mv = block[ma * ncb + mb];
                        if mv == 0.0 {
                            continue;
                        }
                        let w = c * mv;
                        for (ic, e) in powers.iter().enumerate() {
                            let plain = [0, 1, 2].map(|k| table.at(k, e[k], pa[k], pb[k]));
                            for k in 0..3 {
                                let (k1, k2) = ((k + 1) % 3, (k + 2) % 3);
                                let rest = w * plain[k1] * plain[k2];
                                let da = by_centre(ea, pa[k], |i| table.at(k, e[k], i, pb[k]));
                                let db = by_centre(eb, pb[k], |j| table.at(k, e[k], pa[k], j));
                                ga[k * nc + ic] += da * rest;
                                gb[k * nc + ic] += db * rest;
                            }
                        }
                    }
                }
            }
        }
        for i in 0..3 * nc {
            g[3 * nc * sa.atom + i] += ga[i];
            g[3 * nc * sb.atom + i] += gb[i];
        }
    })
}

/// `Σ_mn M_mn dμ_c,mn/dR`, `μ_c = <m|(r - O)_c|n>`, `n_atom × 3 × 3` at
/// `[(3 A + k) 3 + c]`: derivative axis k, dipole component c.
#[must_use]
pub fn dipole_gradient(basis: &BasisSet, origin: [f64; 3], m: &[f64]) -> Vec<f64> {
    moments_gradient(basis, origin, &DIPOLE, m)
}

/// `Σ_mn M_mn dQ_cd,mn/dR`, `Q_cd = <m|(r - O)_c (r - O)_d|n>`,
/// `n_atom × 3 × 6` at `[(3 A + k) 6 + q]`, `q` in [`QUADRUPOLE`]'s order.
#[must_use]
pub fn quadrupole_gradient(basis: &BasisSet, origin: [f64; 3], m: &[f64]) -> Vec<f64> {
    moments_gradient(basis, origin, &QUADRUPOLE, m)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `∫ (x - xa)^i (x - xb)^j (x - o)^e exp(-a (x - xa)² - b (x - xb)²)`
    /// by the trapezoid rule, which is spectrally accurate for a Gaussian.
    /// `[a, b, xa, xb, o]` are the exponents, the centres and the origin.
    fn quadrature(i: usize, j: usize, e: usize, [a, b, xa, xb, o]: [f64; 5]) -> f64 {
        let (lo, h, n) = (-20.0, 1e-3, 40_000);
        (0..=n)
            .map(|q| {
                let x = lo + h * q as f64;
                let f = (x - xa).powi(i as i32)
                    * (x - xb).powi(j as i32)
                    * (x - o).powi(e as i32)
                    * (-a * (x - xa).powi(2) - b * (x - xb).powi(2)).exp();
                if q == 0 || q == n { 0.5 * f } else { f }
            })
            .sum::<f64>()
            * h
    }

    #[test]
    fn the_line_moments_are_their_quadrature() {
        let (a, b, xa, xb, o) = (1.3, 0.7, 0.4, -0.9, 0.25);
        let (imax, jmax, emax) = (3, 3, 2);
        let mut s = vec![0.0; (imax + 1) * (jmax + emax + 1)];
        overlap_1d(imax, jmax + emax, a, b, xa, xb, &mut s);
        let mut worst: f64 = 0.0;
        for e in 0..=emax {
            for i in 0..=imax {
                for j in 0..=jmax {
                    let got = line_moment(&s, jmax + emax + 1, xb - o, e, i, j);
                    worst = worst.max((got - quadrature(i, j, e, [a, b, xa, xb, o])).abs());
                }
            }
        }
        assert!(worst < 1e-12, "max |M - quadrature| = {worst:e}");
    }
}

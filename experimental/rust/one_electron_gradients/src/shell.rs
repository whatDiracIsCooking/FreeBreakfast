//! What every tensor's loop shares: the shells as the loops read them, a
//! shell pair's block of a spherical matrix carried to its Cartesian
//! functions and back, the one-dimensional overlaps, and the rayon fold
//! over shell pairs.

use std::f64::consts::PI;

use fb_basis::{BasisSet, SolidHarmonics};
use rayon::prelude::*;

/// One shell as the loops read it.
pub(crate) struct CShell {
    pub(crate) l: usize,
    pub(crate) center: [f64; 3],
    pub(crate) atom: usize,
    /// The shell's first spherical AO.
    pub(crate) off_sph: usize,
    /// `(exponent, coefficient)`.
    pub(crate) prims: Vec<(f64, f64)>,
    /// Each Cartesian function's powers.
    pub(crate) powers: Vec<[usize; 3]>,
    /// Its solid harmonics' scaled block, `ncart × nsph` column-major:
    /// `u[i + ncart m]`, the coefficient of Cartesian `i` in harmonic `m`.
    pub(crate) u: Vec<f64>,
}

impl CShell {
    pub(crate) fn nsph(&self) -> usize {
        2 * self.l + 1
    }

    pub(crate) fn ncart(&self) -> usize {
        self.powers.len()
    }
}

/// The shells of `basis`, each with its atom (from the basis's atom
/// ranges), its first spherical AO and its harmonics' block.
pub(crate) fn shells(basis: &BasisSet) -> Vec<CShell> {
    let mut atom_of = vec![0usize; basis.nshells() as usize];
    for a in 0..basis.natoms() {
        let first = basis.atom_shell_offset(a) as usize;
        let count = basis.atom_shell_count(a) as usize;
        atom_of[first..first + count].fill(a as usize);
    }
    basis
        .shells()
        .iter()
        .enumerate()
        .map(|(s, sh)| {
            let c = sh.center();
            let l = sh.angular_momentum();
            let harmonics = SolidHarmonics::new(l);
            let nc = harmonics.ncart();
            let mut u = vec![0.0; nc * harmonics.nsph()];
            for m in 0..harmonics.nsph() {
                for term in harmonics.column(m) {
                    u[term.index + nc * m] = term.c;
                }
            }
            CShell {
                l: l as usize,
                center: [c.x, c.y, c.z],
                atom: atom_of[s],
                off_sph: basis.ao_offset_sphe(s as u32) as usize,
                prims: sh
                    .primitives()
                    .iter()
                    .map(|p| (p.exponent, p.coefficient))
                    .collect(),
                powers: harmonics.powers().to_vec(),
                u,
            }
        })
        .collect()
}

/// `(m + mᵀ) / 2` of the `n²` matrix `m`, which must be `n²`.
pub(crate) fn symmetrized(m: &[f64], n: usize, what: &str) -> Vec<f64> {
    assert_eq!(m.len(), n * n, "{what} is nao_sphe²");
    let mut s = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            s[i + n * j] = 0.5 * (m[i + n * j] + m[j + n * i]);
        }
    }
    s
}

/// Shell pair `(sa, sb)`'s block of the spherical `ns²` matrix `m`
/// (column-major), carried to the pair's Cartesian functions,
/// `U_a m_ab U_bᵀ`: `ncart_a × ncart_b` at `ia * ncart_b + ib`.
pub(crate) fn cartesian_block(m: &[f64], ns: usize, sa: &CShell, sb: &CShell) -> Vec<f64> {
    let (nca, ncb) = (sa.ncart(), sb.ncart());
    let (nsa, nsb) = (sa.nsph(), sb.nsph());
    // half[mu][jb] = Σ_nu m[a + mu, b + nu] U_b[jb, nu]
    let mut half = vec![0.0; nsa * ncb];
    for mu in 0..nsa {
        for jb in 0..ncb {
            half[mu * ncb + jb] = (0..nsb)
                .map(|nu| m[(sa.off_sph + mu) + ns * (sb.off_sph + nu)] * sb.u[jb + ncb * nu])
                .sum();
        }
    }
    let mut out = vec![0.0; nca * ncb];
    for ia in 0..nca {
        for jb in 0..ncb {
            out[ia * ncb + jb] = (0..nsa)
                .map(|mu| sa.u[ia + nca * mu] * half[mu * ncb + jb])
                .sum();
        }
    }
    out
}

/// The Cartesian block `x` (`ia * ncart_b + ib`) carried to the solid
/// harmonics, `U_aᵀ x U_b`: `nsph_a × nsph_b` at `mu * nsph_b + nu`.
pub(crate) fn spherical_block(x: &[f64], sa: &CShell, sb: &CShell) -> Vec<f64> {
    let (nca, ncb) = (sa.ncart(), sb.ncart());
    let (nsa, nsb) = (sa.nsph(), sb.nsph());
    let mut half = vec![0.0; nca * nsb];
    for ia in 0..nca {
        for nu in 0..nsb {
            half[ia * nsb + nu] = (0..ncb)
                .map(|jb| x[ia * ncb + jb] * sb.u[jb + ncb * nu])
                .sum();
        }
    }
    let mut out = vec![0.0; nsa * nsb];
    for mu in 0..nsa {
        for nu in 0..nsb {
            out[mu * nsb + nu] = (0..nca)
                .map(|ia| sa.u[ia + nca * mu] * half[ia * nsb + nu])
                .sum();
        }
    }
    out
}

/// The one-dimensional overlaps `s[i][j]` of `x_A^i x_B^j exp(-a x_A² - b
/// x_B²)` over the line, `i <= imax`, `j <= jmax`, at `i * (jmax + 1) + j`
/// (Obara-Saika).
pub(crate) fn overlap_1d(
    imax: usize,
    jmax: usize,
    a: f64,
    b: f64,
    xa: f64,
    xb: f64,
    s: &mut [f64],
) {
    let p = a + b;
    let xp = (a * xa + b * xb) / p;
    let (pa, pb) = (xp - xa, xp - xb);
    let half = 0.5 / p;
    let w = jmax + 1;
    s[0] = (PI / p).sqrt() * (-a * b / p * (xa - xb) * (xa - xb)).exp();
    for i in 0..imax {
        let lower = if i > 0 { s[(i - 1) * w] } else { 0.0 };
        s[(i + 1) * w] = pa * s[i * w] + half * i as f64 * lower;
    }
    for j in 0..jmax {
        for i in 0..=imax {
            let li = if i > 0 { s[(i - 1) * w + j] } else { 0.0 };
            let lj = if j > 0 { s[i * w + j - 1] } else { 0.0 };
            s[i * w + j + 1] = pb * s[i * w + j] + half * (i as f64 * li + j as f64 * lj);
        }
    }
}

/// `2 a f(i + 1) - i f(i - 1)`: the derivative of a primitive's axis
/// factor `x^i exp(-a x²)` by its own centre, read off the integrals one
/// power up and one down.
pub(crate) fn by_centre(a: f64, i: usize, f: impl Fn(usize) -> f64) -> f64 {
    let up = 2.0 * a * f(i + 1);
    if i == 0 { up } else { up - i as f64 * f(i - 1) }
}

/// The unordered shell pairs `(a, b)`, `a <= b`, with `keep`.
pub(crate) fn pairs(n: usize, keep: impl Fn(usize, usize) -> bool) -> Vec<(usize, usize)> {
    (0..n)
        .flat_map(|a| (a..n).map(move |b| (a, b)))
        .filter(|&(a, b)| keep(a, b))
        .collect()
}

/// `Σ` over `work` of what `pair` adds into a `len`-long accumulator, on
/// rayon: one accumulator per task chain, summed at the end.
pub(crate) fn fold_pairs(
    work: &[(usize, usize)],
    len: usize,
    pair: impl Fn(&mut [f64], usize, usize) + Sync,
) -> Vec<f64> {
    work.par_iter()
        .fold(
            || vec![0.0; len],
            |mut g, &(a, b)| {
                pair(&mut g, a, b);
                g
            },
        )
        .reduce(
            || vec![0.0; len],
            |mut a, b| {
                a.iter_mut().zip(&b).for_each(|(x, y)| *x += y);
                a
            },
        )
}

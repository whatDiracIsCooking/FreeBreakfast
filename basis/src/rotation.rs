//! Turns every shell's axes by one rotation: the orthogonal matrix D(w) over
//! the spherical AOs, and its derivative at no rotation.
//!
//! A rotation is its vector w, the axis times the angle in radians, right
//! handed. A shell's harmonics turned by it, each about the shell's own
//! centre, are combinations of themselves,
//!
//! ```text
//! φ_m(R(w)⁻¹ r) = Σ_m′ φ_m′(r) D_m′m,        D(w) = exp(Σ_k w_k G_k),
//! G_k,m′m = the coefficient of φ_m′ in −(r × ∇)_k φ_m
//! ```
//!
//! whatever the radial part, so a molecule and its turned self have
//! `S(R(w) x) = D(w) S(x) D(w)ᵀ`. The m are the basis's own, −l to l from d
//! up and x, y, z in a p shell ([`solid_harmonic_block`]).

use contracts::debug_requires;
use fb_core::dense::matmul;
use fb_core::eq;

use crate::harmonics::monomial_gram;
use crate::{BasisSet, Shell, cartesian_powers, solid_harmonic_block};

/// The terms of the exponential's Taylor series at a norm of a half: the
/// first left out is 0.5¹⁵ / 15!, 2e-17.
const TERMS: u32 = 14;

/// Writes `D(w) C` into `out`: the coefficients, over the axes where they
/// are, of the functions `c` turned by the rotation vector `w`.
///
/// `c` and `out` are `nao_sphe × n` column-major over `basis`'s spherical
/// AOs, any n. `D(−w)` is `D(w)ᵀ`, so the transpose is a call at −w.
///
/// ```
/// use fb_basis::{BasisSet, Shell, rotate_aos};
/// use fb_core::types::Double3;
///
/// // A quarter turn about z takes p_x to p_y.
/// let p = BasisSet::new(vec![Shell::zipped(1, &[1.0], &[1.0], Double3::default())]);
/// let mut turned = [0.0; 3];
/// rotate_aos(&p, [0.0, 0.0, std::f64::consts::FRAC_PI_2], &[1.0, 0.0, 0.0], &mut turned);
/// assert!((turned[1] - 1.0).abs() < 1e-15 && turned[0].abs() < 1e-15);
/// ```
#[debug_requires(
    eq!(c.len(), out.len()) && c.len().is_multiple_of(basis.nao_sphe().max(1) as usize),
    "c and out are nao_sphe rows by the same columns"
)]
pub fn rotate_aos(basis: &BasisSet, w: [f64; 3], c: &[f64], out: &mut [f64]) {
    let of_l: Vec<Vec<f64>> = (0..=highest(basis)).map(|l| rotation(l, w)).collect();
    let n = basis.nao_sphe() as usize;
    for (c, out) in c.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
        let mut at = 0;
        for d in basis
            .shells()
            .iter()
            .map(|s| &of_l[s.function_count_sphe() as usize / 2])
        {
            let rows = d.len().isqrt();
            for m in 0..rows {
                let row = d[m..].iter().step_by(rows);
                out[at + m] = row.zip(&c[at..]).map(|(d, c)| d * c).sum();
            }
            at += rows;
        }
    }
}

/// Returns `∂/∂w_k Σ_μν M_μν D(w)_μν` at w = 0, `Σ_μν M_μν G_k,μν`, for the
/// three k.
///
/// `m` is `nao_sphe × nao_sphe` column-major over `basis`'s spherical AOs,
/// and only its shells' diagonal blocks' antisymmetric part is met.
///
/// ```
/// use fb_basis::{BasisSet, Shell, rotation_derivative};
/// use fb_core::types::Double3;
///
/// // M = |y⟩⟨x|: ⟨y|D(w)|x⟩ grows as w_z.
/// let p = BasisSet::new(vec![Shell::zipped(1, &[1.0], &[1.0], Double3::default())]);
/// let mut m = [0.0; 9];
/// m[1] = 1.0;
/// assert_eq!(rotation_derivative(&p, &m), [0.0, 0.0, 1.0]);
/// ```
#[debug_requires(
    eq!(m.len(), (basis.nao_sphe() as usize).pow(2)),
    "m is nao_sphe × nao_sphe"
)]
#[must_use]
pub fn rotation_derivative(basis: &BasisSet, m: &[f64]) -> [f64; 3] {
    let of_l: Vec<[Vec<f64>; 3]> = (0..=highest(basis)).map(generators).collect();
    let n = basis.nao_sphe() as usize;
    let mut out = [0.0; 3];
    let mut at = 0;
    for shell in basis.shells() {
        let rows = shell.function_count_sphe() as usize;
        let g = &of_l[rows / 2];
        for (out, g) in out.iter_mut().zip(g) {
            for (column, g) in g.chunks_exact(rows).enumerate() {
                let m = &m[at + n * (at + column)..][..rows];
                *out += g.iter().zip(m).map(|(g, m)| g * m).sum::<f64>();
            }
        }
        at += rows;
    }
    out
}

/// The highest momentum of `basis`, 0 with no shells.
fn highest(basis: &BasisSet) -> i32 {
    let momenta = basis.shells().iter().map(Shell::angular_momentum);
    momenta.max().unwrap_or(0)
}

/// `G_x, G_y, G_z` of momentum `l`, each `2l+1` square and column-major.
fn generators(l: i32) -> [Vec<f64>; 3] {
    let powers = cartesian_powers(l);
    let block = solid_harmonic_block(l);
    let ncart = powers.len();
    let nsph = block.len() / ncart;
    // ⟨φ_m′|x^p⟩ over the angular moments, under which the φ are
    // orthonormal: what projects −(r × ∇)_k φ_m on them.
    let on = |bra: usize, p: [i32; 3]| -> f64 {
        let column = block[bra * ncart..][..ncart].iter();
        column
            .zip(&powers)
            .map(|(c, &q)| c * monomial_gram(q, p))
            .sum()
    };
    [0, 1, 2].map(|k| {
        let (a, b) = ((k + 1) % 3, (k + 2) % 3);
        // r_to ∂/∂r_from of the monomial p, projected.
        let moved = |bra: usize, p: [i32; 3], to: usize, from: usize| -> f64 {
            if p[from] == 0 {
                return 0.0;
            }
            let mut q = p;
            q[from] -= 1;
            q[to] += 1;
            f64::from(p[from]) * on(bra, q)
        };
        let element = |bra: usize, ket: usize| -> f64 {
            let column = block[ket * ncart..][..ncart].iter();
            let terms = column.zip(&powers).filter(|(c, _)| **c != 0.0);
            terms
                .map(|(c, &p)| c * (moved(bra, p, b, a) - moved(bra, p, a, b)))
                .sum()
        };
        // Antisymmetric to the bit, so that D is orthogonal.
        (0..nsph * nsph)
            .map(|at| (at % nsph, at / nsph))
            .map(|(bra, ket)| 0.5 * (element(bra, ket) - element(ket, bra)))
            .collect()
    })
}

/// D(w) of momentum `l`, `2l+1` square and column-major: the exponential by
/// its Taylor series at w / 2ˢ, squared s times.
fn rotation(l: i32, w: [f64; 3]) -> Vec<f64> {
    let g = generators(l);
    let n = g[0].len().isqrt();
    let mut a: Vec<f64> = (0..n * n)
        .map(|at| (0..3).map(|k| w[k] * g[k][at]).sum())
        .collect();
    let columns = a.chunks_exact(n);
    let norm = columns
        .map(|c| c.iter().map(|x| x.abs()).sum::<f64>())
        .fold(0.0, f64::max);
    let mut halvings = 0;
    while norm * 0.5_f64.powi(halvings) > 0.5 {
        halvings += 1;
    }
    a.iter_mut().for_each(|x| *x *= 0.5_f64.powi(halvings));
    let one = |at: usize| f64::from(u8::from(at % n == at / n));
    let mut term: Vec<f64> = (0..n * n).map(one).collect();
    let mut d = term.clone();
    for order in 1..=TERMS {
        term = matmul(&term, &a, n, n, n);
        for (d, t) in d.iter_mut().zip(&mut term) {
            *t /= f64::from(order);
            *d += *t;
        }
    }
    for _ in 0..halvings {
        d = matmul(&d, &d, n, n, n);
    }
    d
}

#[cfg(test)]
mod tests;

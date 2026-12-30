//! One momentum's solid harmonics as a host integral loop reads them, and
//! the sandwich that carries a Cartesian shell block to them: the workspace's own,
//! shared by the host integrals of `fb-integrals-host`.

use contracts::{debug_requires, requires};
use fb_core::le;
use fb_core::primitives::double_factorial_odd;

use crate::{BasisSet, Shell, cartesian_powers, solid_harmonic_block};

/// One nonzero of a [`SolidHarmonics`] column: the coefficient `c` of the
/// Cartesian function `x^t y^u z^v`, `v = l - t - u`, which is function
/// `index` of [`cartesian_powers`]`(l)`.
///
/// A loop over a dense Cartesian block reads `index`; one over a table of
/// derivatives by their orders reads `t` and `u`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HarmonicTerm {
    /// The Cartesian function's place in [`cartesian_powers`]`(l)`.
    pub index: usize,
    /// The power of `x`.
    pub t: usize,
    /// The power of `y`.
    pub u: usize,
    /// The coefficient, the shell's scale `sqrt((2l-1)!!)` folded in.
    pub c: f64,
}

/// The real solid harmonics of one angular momentum as an integral loop
/// reads them.
///
/// They are the Cartesian powers, and the Cartesian-to-spherical block
/// with the shell's scale folded in, [`solid_harmonic_block`] times
/// `sqrt((2l-1)!!)` as [`crate::spherical_transform_matrix`] scales it, by
/// its nonzeros.
///
/// ```
/// use fb_basis::SolidHarmonics;
///
/// // d: six Cartesian functions, five harmonics. The first, m = -2, is
/// // sqrt(3) xy, and xy is the second Cartesian function.
/// let d = SolidHarmonics::new(2);
/// assert_eq!((d.l(), d.ncart(), d.nsph()), (2, 6, 5));
/// let [xy] = d.column(0) else { panic!("one term") };
/// assert_eq!((xy.index, xy.t, xy.u), (1, 1, 1));
/// assert_eq!(d.powers()[xy.index], [1, 1, 0]);
/// assert!((xy.c - 3.0_f64.sqrt()).abs() <= 1e-15);
/// ```
#[derive(Clone, Debug)]
pub struct SolidHarmonics {
    /// The angular momentum.
    l: usize,
    /// The Cartesian powers, in the basis's order.
    powers: Vec<[usize; 3]>,
    /// `ncart × nsph`, column-major: [`solid_harmonic_block`] times
    /// `sqrt((2l-1)!!)`.
    block: Vec<f64>,
    /// The same block by its nonzeros, the columns one after another.
    terms: Vec<HarmonicTerm>,
    /// Where each column's terms start in `terms`, and one past the last.
    term_offsets: Vec<usize>,
}

// The accessors are `#[inline]`: `fb-integrals-host` calls them from
// its innermost loops across the crate boundary, and without it S and the
// DF metric of gly10 in a triple-zeta set run a tenth slower.
impl SolidHarmonics {
    /// The harmonics of momentum `l`.
    #[requires(le!(0, l), "l is an angular momentum")]
    #[must_use]
    pub fn new(l: i32) -> SolidHarmonics {
        let scale = double_factorial_odd(2 * l - 1).sqrt();
        #[expect(clippy::cast_sign_loss, reason = "new's contract")]
        let order = l as usize;
        #[expect(
            clippy::cast_sign_loss,
            reason = "cartesian_powers' entries run from 0 to l"
        )]
        let powers: Vec<[usize; 3]> = cartesian_powers(l)
            .iter()
            .map(|p| p.map(|c| c as usize))
            .collect();
        let block: Vec<f64> = solid_harmonic_block(l).iter().map(|c| c * scale).collect();
        let mut terms = Vec::new();
        let mut term_offsets = vec![0];
        for column in block.chunks_exact(powers.len()) {
            for (index, (&[t, u, _], &c)) in powers.iter().zip(column).enumerate() {
                if c != 0.0 {
                    terms.push(HarmonicTerm { index, t, u, c });
                }
            }
            term_offsets.push(terms.len());
        }
        SolidHarmonics {
            l: order,
            powers,
            block,
            terms,
            term_offsets,
        }
    }

    /// The harmonics of every momentum from s to the highest `basis` holds,
    /// at index `l`; of a basis with no shells, s alone.
    #[must_use]
    pub fn through(basis: &BasisSet) -> Vec<SolidHarmonics> {
        let l_max = basis
            .shells()
            .iter()
            .map(Shell::angular_momentum)
            .max()
            .unwrap_or(0);
        (0..=l_max).map(SolidHarmonics::new).collect()
    }

    /// The angular momentum.
    #[must_use]
    #[inline]
    pub fn l(&self) -> usize {
        self.l
    }

    /// The Cartesian powers `[t, u, v]` of each Cartesian function,
    /// [`cartesian_powers`]`(l)` as `usize`.
    #[must_use]
    #[inline]
    pub fn powers(&self) -> &[[usize; 3]] {
        &self.powers
    }

    /// The nonzero terms of spherical function `m`'s column, in the
    /// Cartesian functions' order.
    #[debug_requires(m < self.nsph(), "m is one of the 2l+1 harmonics")]
    #[must_use]
    #[inline]
    pub fn column(&self, m: usize) -> &[HarmonicTerm] {
        &self.terms[self.term_offsets[m]..self.term_offsets[m + 1]]
    }

    /// The Cartesian function count, `(l+1)(l+2)/2`.
    #[must_use]
    #[inline]
    pub fn ncart(&self) -> usize {
        self.powers.len()
    }

    /// The spherical function count, `2l+1`.
    #[must_use]
    #[inline]
    pub fn nsph(&self) -> usize {
        2 * self.l + 1
    }
}

/// `Uaᵀ block Ub`: a Cartesian shell block carried to the spherical
/// functions.
///
/// `block` is `ncart_a` rows by `ncart_b`
/// columns at `ia * ncart_b + ib`, and the result
/// `nsph_a` rows by `nsph_b` columns at `ia * nsph_b + ib`. `Ua` and `Ub`
/// are the two shells' scaled blocks, dense: the textbook route the host
/// integral crates keep to check their direct ones against.
///
/// ```
/// use fb_basis::{SolidHarmonics, to_spherical};
///
/// // p is the bare Cartesian set: the sandwich changes nothing.
/// let p = SolidHarmonics::new(1);
/// let block: Vec<f64> = (0..9).map(f64::from).collect();
/// assert_eq!(to_spherical(&block, &p, &p), block);
/// ```
#[debug_requires(
    block.len() == a.ncart() * b.ncart(),
    "block is ncart_a by ncart_b"
)]
#[must_use]
pub fn to_spherical(block: &[f64], a: &SolidHarmonics, b: &SolidHarmonics) -> Vec<f64> {
    let (nca, ncb, nsa, nsb) = (a.ncart(), b.ncart(), a.nsph(), b.nsph());
    // half[p][jb] = sum_q block[p][q] Ub[q][jb]
    let mut half = vec![0.0; nca * nsb];
    for p in 0..nca {
        for jb in 0..nsb {
            half[p * nsb + jb] = (0..ncb)
                .map(|q| block[p * ncb + q] * b.block[q + jb * ncb])
                .sum();
        }
    }
    let mut out = vec![0.0; nsa * nsb];
    for ia in 0..nsa {
        for jb in 0..nsb {
            out[ia * nsb + jb] = (0..nca)
                .map(|p| a.block[p + ia * nca] * half[p * nsb + jb])
                .sum();
        }
    }
    out
}

#[cfg(test)]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "test sizes are literals"
)]
mod tests;

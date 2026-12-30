#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "test sizes are literals"
)]

use super::*;
use crate::moments_tests::monomial_gram;

/// Through i, a column's terms are exactly the nonzeros of the scaled
/// block, in the Cartesian order, each naming its function and its
/// `x` and `y` powers.
#[test]
fn the_terms_are_the_scaled_blocks_nonzeros() {
    for l in 0..=6 {
        let harmonics = SolidHarmonics::new(l);
        let scale = double_factorial_odd(2 * l - 1).sqrt();
        let dense = solid_harmonic_block(l);
        let powers = cartesian_powers(l);
        assert_eq!(harmonics.ncart(), powers.len());
        for m in 0..harmonics.nsph() {
            let want: Vec<HarmonicTerm> = powers
                .iter()
                .enumerate()
                .filter(|&(index, _)| dense[index + m * powers.len()] != 0.0)
                .map(|(index, p)| HarmonicTerm {
                    index,
                    t: p[0] as usize,
                    u: p[1] as usize,
                    c: dense[index + m * powers.len()] * scale,
                })
                .collect();
            assert_eq!(harmonics.column(m), want, "l {l}, m {m}");
        }
    }
}

/// The block is G-orthonormal and the scale is `sqrt((2l-1)!!)`, so the
/// sandwich of the Gaussian-moment Gram matrix is `(2l-1)!!` times the
/// identity; and across two momenta it is zero.
#[test]
fn the_sandwich_of_the_gram_matrix_is_diagonal() {
    let views: Vec<SolidHarmonics> = (0..=6).map(SolidHarmonics::new).collect();
    for a in &views {
        for b in &views {
            let (pa, pb) = (
                cartesian_powers(a.l() as i32),
                cartesian_powers(b.l() as i32),
            );
            let gram: Vec<f64> = pa
                .iter()
                .flat_map(|&p| pb.iter().map(move |&q| monomial_gram(p, q)))
                .collect();
            let got = to_spherical(&gram, a, b);
            let diagonal = double_factorial_odd(2 * a.l() as i32 - 1);
            for ia in 0..a.nsph() {
                for jb in 0..b.nsph() {
                    let want = if a.l() == b.l() && ia == jb {
                        diagonal
                    } else {
                        0.0
                    };
                    let value = got[ia * b.nsph() + jb];
                    assert!(
                        (value - want).abs() <= 1e-12 * diagonal,
                        "l {} {}, [{ia}][{jb}]: {value:e}",
                        a.l(),
                        b.l()
                    );
                }
            }
        }
    }
}

/// A basis's harmonics run from s through its highest momentum, and an
/// empty basis has s.
#[test]
fn through_reaches_the_highest_momentum() {
    let shell = |l| Shell::zipped(l, &[1.0], &[1.0], Default::default());
    let views = SolidHarmonics::through(&BasisSet::new(vec![shell(3), shell(1)]));
    assert_eq!(
        views.iter().map(SolidHarmonics::l).collect::<Vec<_>>(),
        [0, 1, 2, 3]
    );
    assert_eq!(SolidHarmonics::through(&BasisSet::default()).len(), 1);
}

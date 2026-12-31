//! The fit of a start extrapolated over a trajectory's last steps
//! (`docs/step_files.md`, "The CASSCF's start"): the [`weights`], the CI
//! vectors' sum ([`add_roots`]), any other's ([`add`]), the active orbitals' order
//! ([`signed_permutation`]), their turn ([`polar`], [`asymmetry`]) and the
//! points a fit can use ([`over_usable`]), on the host: a few vectors just read from files and
//! matrices of the active space's order.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, ErrorKind, Result};

/// The most points a start is fitted over: `input` and three before it.
pub(crate) const POINTS_MOST: usize = 4;

/// The points from which the CI too is fitted and the active orbitals are
/// turned back to the last step's.
pub(crate) const TURNED_FROM: usize = 3;

/// The turn left once the active orbitals are turned back, radians, past
/// which the fit is not used.
pub(crate) const TURN_MOST: f64 = 1e-5;

/// [`polar`]'s most iterations: each multiplies a small cosine by 1.5, so
/// 60 reach 1 from 1e-8.
const ITERATIONS_MOST: usize = 60;

/// The weights of `points` values one time step apart, the last step's
/// first, in the value one step on of the polynomial through them:
/// (−1)^(j+1) C(points, j), exact.
pub(crate) fn weights(points: usize) -> impl Iterator<Item = f64> {
    let most = points as f64;
    (1..=points).scan(-1.0, move |w, j| {
        let j = j as f64;
        *w = *w * (j - 1.0 - most) / j;
        Some(*w)
    })
}

/// `fit` over the most of `points` points, the last step's first, that it
/// can use. A `Numerical` error it returns with a point past the first is
/// that point's, which is then left out with every older one, each time by
/// one call of `dropped` with the point and the error, and the newer ones
/// are fitted at their own count's weights. `None` where only the first is
/// left: there is nothing to fit.
///
/// # Errors
/// `fit`'s of the first point, and any other than `Numerical`.
pub(crate) fn over_usable<T>(
    mut points: usize,
    mut fit: impl FnMut(usize) -> std::result::Result<T, (usize, Error)>,
    mut dropped: impl FnMut(usize, &Error),
) -> Result<Option<T>> {
    while points > 1 {
        match fit(points) {
            Ok(fitted) => return Ok(Some(fitted)),
            Err((at, e)) if (1..points).contains(&at) && e.kind == ErrorKind::Numerical => {
                dropped(at, &e);
                points = at;
            }
            Err((_, e)) => return Err(e),
        }
    }
    Ok(None)
}

/// `sum` += `w` `x`, `x` one point's `roots` CI vectors side by side, each
/// at the sign of its overlap with `last`'s: a root's sign is its
/// solver's.
#[debug_requires(eq!(sum.len(), x.len()) && eq!(last.len(), x.len()), "one shape")]
#[debug_requires(roots > 0 && eq!(x.len() % roots, 0), "the roots side by side")]
pub(crate) fn add_roots(sum: &mut [f64], w: f64, x: &[f64], last: &[f64], roots: usize) {
    let dim = x.len() / roots;
    let each = x.chunks(dim).zip(last.chunks(dim));
    for (sum, (x, last)) in sum.chunks_mut(dim).zip(each) {
        add(sum, w * dot(x, last).signum(), x);
    }
}

/// `sum` += `w` `x`.
#[debug_requires(eq!(sum.len(), x.len()), "one shape")]
pub(crate) fn add(sum: &mut [f64], w: f64, x: &[f64]) {
    for (s, x) in sum.iter_mut().zip(x) {
        *s += w * x;
    }
}

/// The orthogonal factor Q of the `n × n` overlap `u` = Xᵀ S F of two
/// orthonormal sets: X Q is X turned nearest F, `(X Q)ᵀ S F` symmetric.
/// Newton and Schulz's Q ← Q (3 − Qᵀ Q) / 2 from U, whose singular values,
/// the cosines between the two spaces, are at most 1: each one above 0
/// goes to 1.
///
/// # Errors
/// `Numerical` for a U of a cosine under about 1e-8, whose nearest
/// rotation is not determined.
#[debug_requires(eq!(u.len(), n * n), "U is n × n")]
pub(crate) fn polar(u: &[f64], n: usize) -> Result<Vec<f64>> {
    let mut q: Vec<f64> = u.to_vec();
    let one = |at: usize| f64::from(u8::from(at.is_multiple_of(n + 1)));
    for _ in 0..ITERATIONS_MOST {
        let gram: Vec<f64> = (0..n * n)
            .map(|at| dot(&q[at % n * n..][..n], &q[at / n * n..][..n]))
            .collect();
        let off = (gram.iter().enumerate()).fold(0.0_f64, |m, (at, g)| m.max((g - one(at)).abs()));
        if off <= 8.0 * n as f64 * f64::EPSILON {
            return Ok(q);
        }
        q = (0..n * n)
            .map(|at| {
                let column = at / n * n;
                (0..n)
                    .map(|k| q[at % n + n * k] * (3.0 * one(k + column) - gram[k + column]))
                    .sum::<f64>()
                    / 2.0
            })
            .collect();
    }
    Err(Error::numerical(
        "the extrapolated start: its active space holds a direction orthogonal to the last step's",
    ))
}

/// How far two orthonormal sets of the `n × n` overlap `u` are turned
/// among themselves, radians to first order: ‖(U − Uᵀ) / 2‖_F.
#[debug_requires(eq!(u.len(), n * n), "U is n × n")]
pub(crate) fn asymmetry(u: &[f64], n: usize) -> f64 {
    (0..n * n)
        .map(|at| ((u[at] - u[at / n + n * (at % n)]) / 2.0).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// The active overlap `u`, `na × na`, in place the permutation and the
/// signs of each column's largest |U|: column i becomes σ_i at row π(i).
/// Returns whether it is the identity.
///
/// # Errors
/// `Numerical` for two columns of one row.
pub(crate) fn signed_permutation(u: &mut [f64], na: usize) -> Result<bool> {
    let mut own = true;
    for (i, column) in u[..na * na].chunks_mut(na).enumerate() {
        let Some((j, x)) =
            (column.iter().copied().enumerate()).max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        else {
            continue;
        };
        column.fill(0.0);
        column[j] = x.signum();
        own &= j == i && x > 0.0;
    }
    if let Some(j) = (0..na).find(|&j| (0..na).filter(|&i| u[j + na * i] != 0.0).count() > 1) {
        return Err(Error::numerical(format!(
            "the extrapolated start: two of the carried active orbitals match the file's active \
             orbital {j}"
        )));
    }
    Ok(own)
}

/// xᵀ y.
fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    //! The fit on seeded inputs (tier 1).

    use fb_core::testing::{Seeded, assert_within, max_abs_diff};

    use super::*;

    /// Two points give today's 2 and −1; `p` points give the next value of
    /// a polynomial of degree p − 1 to rounding, and of no higher one.
    #[test]
    fn the_weights_reproduce_a_polynomial_of_the_fits_degree() {
        assert_eq!(weights(1).collect::<Vec<_>>(), [1.0]);
        assert_eq!(weights(2).collect::<Vec<_>>(), [2.0, -1.0]);
        assert_eq!(weights(3).collect::<Vec<_>>(), [3.0, -3.0, 1.0]);
        assert_eq!(weights(4).collect::<Vec<_>>(), [4.0, -6.0, 4.0, -1.0]);
        let c = Seeded::splitmix64(7427).uniform(POINTS_MOST + 1);
        for points in 1..=POINTS_MOST {
            let value = |degree: usize, t: f64| {
                (c[..=degree].iter().rev()).fold(0.0, |sum: f64, c| sum * t + c)
            };
            let miss = |degree: usize| {
                let fit: f64 = (weights(points).zip(1..))
                    .map(|(w, j)| w * value(degree, -f64::from(j)))
                    .sum();
                (fit - value(degree, 0.0)).abs()
            };
            // Σ|w| is at most 15 and a value at most Σ_k 4ᵏ = 85.
            assert!(miss(points - 1) <= 15.0 * 85.0 * f64::EPSILON, "{points}");
            assert!(miss(points) > 1e-3, "{points} points fit degree {points}");
        }
    }

    /// Two roots along a cubic path, each point's signs its solver's own:
    /// the sum is the path's next point at the last point's signs, to
    /// rounding.
    #[test]
    fn the_roots_are_aligned_in_sign_and_fitted() {
        const DIM: usize = 40;
        let mut seeded = Seeded::splitmix64(7427);
        // The path's constant dominates, so an overlap's sign is a root's.
        let terms: Vec<Vec<f64>> = (0..4).map(|_| seeded.uniform(2 * DIM)).collect();
        let at = |t: f64, signs: [f64; 2]| -> Vec<f64> {
            (0..2 * DIM)
                .map(|i| {
                    let path =
                        (terms.iter().rev()).fold(0.0, |sum, term| sum * (t / 50.0) + term[i]);
                    signs[i / DIM] * path
                })
                .collect()
        };
        let signs = [[-1.0, 1.0], [1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]];
        let last = at(-1.0, signs[0]);
        let mut sum: Vec<f64> = last.iter().map(|_| 0.0).collect();
        for (w, (signs, t)) in weights(4).zip(signs.into_iter().zip([-1.0, -2.0, -3.0, -4.0])) {
            add_roots(&mut sum, w, &at(t, signs), &last, 2);
        }
        assert_within("the fit", &sum, &at(0.0, signs[0]), 1e-14);
    }

    /// A file whose active orbitals reorder or flip is told from one in
    /// F's order, and two of F's orbitals over one of a file's refused.
    #[test]
    fn a_reordered_or_flipped_file_is_told_from_its_own() {
        let mut same = [0.9, 0.1, -0.2, 0.8];
        assert!(signed_permutation(&mut same, 2).unwrap());
        assert_eq!(same, [1.0, 0.0, 0.0, 1.0]);
        let mut flipped = [0.9, 0.1, -0.2, -0.8];
        assert!(!signed_permutation(&mut flipped, 2).unwrap());
        assert_eq!(flipped, [1.0, 0.0, 0.0, -1.0]);
        let mut swapped = [0.1, 0.9, 0.8, -0.2];
        assert!(!signed_permutation(&mut swapped, 2).unwrap());
        signed_permutation(&mut [0.9, 0.1, 0.8, 0.2], 2).unwrap_err();
    }

    /// A point the fit cannot use goes with every older one and the newer
    /// ones are fitted at their own count: two of F's active orbitals over
    /// one of a file's, and a sum with a direction orthogonal to F's, which
    /// is no one point's, so the oldest goes. An error of the first point,
    /// or of another kind, is returned.
    #[test]
    fn a_poor_point_is_left_out_with_every_older_one() {
        const NEAR: [f64; 4] = [0.99, 0.01, -0.02, 0.98];
        const TWICE: [f64; 4] = [0.9, 0.1, 0.8, 0.2];
        // 3 NEAR - 3 NEAR + this: its second cosine is 0.
        const FLAT: [f64; 4] = [1.0, 0.0, 0.0, 1e-12];
        // `files`' fit is over `count` points, each of `gone` left out.
        let fits = |files: &[[f64; 4]], count: usize, gone: &[usize]| {
            let mut left_out = Vec::new();
            let fitted = over_usable(
                files.len(),
                |points| {
                    let mut sum = [0.0; 4];
                    for (j, w) in weights(points).enumerate() {
                        signed_permutation(&mut files[j].clone(), 2).map_err(|e| (j, e))?;
                        add(&mut sum, w, &files[j]);
                    }
                    if points >= TURNED_FROM {
                        polar(&sum.map(|x| x / 15.0), 2).map_err(|e| (points - 1, e))?;
                    }
                    Ok(points)
                },
                |at, _| left_out.push(at),
            );
            assert_eq!(fitted.unwrap().unwrap_or(1), count, "{files:?}");
            assert_eq!(left_out, gone, "{files:?}");
        };
        fits(&[NEAR; 4], 4, &[]);
        fits(&[NEAR, NEAR, NEAR, TWICE], 3, &[3]);
        fits(&[NEAR, NEAR, TWICE, NEAR], 2, &[2]);
        fits(&[NEAR, TWICE, NEAR, NEAR], 1, &[1]);
        fits(&[NEAR, NEAR, FLAT], 2, &[2]);
        fits(&[NEAR, TWICE], 1, &[1]);
        fits(&[NEAR], 1, &[]);

        let failing = |at: usize, error: fn(&'static str) -> Error| {
            over_usable(3, |_| Err::<(), _>((at, error("planted"))), |_, _| ())
        };
        assert_eq!(
            failing(0, Error::numerical).unwrap_err().kind,
            ErrorKind::Numerical
        );
        assert_eq!(
            failing(1, Error::config).unwrap_err().kind,
            ErrorKind::InvalidConfig
        );
    }

    /// A seeded rotation among the active orbitals is undone: from
    /// U = Rᵀ H, H symmetric with cosines down to 0.3, Q is R's, Qᵀ U is
    /// symmetric to rounding, and a U with a zero cosine is `Numerical`.
    #[test]
    fn a_rotation_of_the_active_orbitals_is_undone() {
        for n in [1, 2, 10] {
            let mut seeded = Seeded::splitmix64(n as u64);
            let (r, v) = (seeded.orthogonal(n), seeded.orthogonal(n));
            let sandwich = |a: &[f64], d: &dyn Fn(usize) -> f64, b: &[f64]| -> Vec<f64> {
                (0..n * n)
                    .map(|at| {
                        (0..n)
                            .map(|k| a[at % n + n * k] * d(k) * b[at / n + n * k])
                            .sum()
                    })
                    .collect()
            };
            let transposed =
                |a: &[f64]| -> Vec<f64> { (0..n * n).map(|at| a[at / n + n * (at % n)]).collect() };
            let cosine = |k: usize| 1.0 - 0.7 * k as f64 / n as f64;
            let h = sandwich(&v, &cosine, &v);
            // U = Rᵀ H, so its orthogonal factor is Rᵀ.
            let u = sandwich(&transposed(&r), &|_| 1.0, &transposed(&h));
            let q = polar(&u, n).unwrap();
            let bar = 1e-13;
            assert!(max_abs_diff(&q, &transposed(&r)) <= bar, "n = {n}");
            let left = sandwich(&transposed(&q), &|_| 1.0, &transposed(&u));
            assert!(max_abs_diff(&left, &h) <= bar, "n = {n}");
            assert!(asymmetry(&left, n) <= bar && asymmetry(&left, n) < TURN_MOST);
            if n > 1 {
                assert!(asymmetry(&u, n) > 1e-2, "n = {n}: nothing to undo");
            }
            let flat = sandwich(&v, &|k| f64::from(u8::from(k > 0)), &v);
            let error = polar(&flat, n).unwrap_err();
            assert_eq!(error.kind, ErrorKind::Numerical);
        }
    }
}

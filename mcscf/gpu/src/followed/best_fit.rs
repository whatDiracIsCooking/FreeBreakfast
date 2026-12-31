//! The rotation that best fits one geometry's nuclei onto another's, and
//! its derivative as the two part, on the host.

use contracts::debug_requires;
use fb_basis::molecule::Molecule;
use fb_core::dense::{ascending, jacobi};
use fb_core::eq;

/// The share of the largest eigenvalue within which another is the same as
/// it, and of the largest moment of inertia under which one is none.
const SAME: f64 = 1e-10;

/// The rotation vector, axis times angle in radians, that turns `from`'s
/// nuclei onto `to`'s with the least mass-weighted squared distance.
///
/// Both are centred on their mass. It is a proper rotation whatever the
/// shape, by Horn's quaternion, the top eigenvector of a 4 × 4 matrix, and
/// of the smallest angle where several fit as well, as about a linear
/// molecule's axis. `best_fit(b, a)` is its negative.
///
/// ```
/// use fb_mcscf::followed::best_fit;
///
/// let at = |xyz: &str| fb_io::xyz::parse_xyz(&format!("3\n\n{xyz}"), 0, 1).unwrap();
/// let still = at("O 0 0 0\nH 0.8 0.6 0\nH -0.8 0.6 0\n");
/// // Moved, and turned a quarter about z: x to y, y to −x.
/// let moved = at("O 1 2 3\nH 0.4 2.8 3\nH 0.4 1.2 3\n");
/// let [x, y, z] = best_fit(&still, &moved);
/// assert!(x.abs() < 1e-14 && y.abs() < 1e-14);
/// assert!((z - std::f64::consts::FRAC_PI_2).abs() < 1e-14);
/// ```
#[debug_requires(
    from.atoms().iter().map(|a| a.element).eq(to.atoms().iter().map(|a| a.element)),
    "the two are one molecule's geometries, its atoms in one order"
)]
#[debug_requires(from.masses().iter().any(|&m| m > 0.0), "an atom has a mass, not every one a ghost")]
#[must_use]
pub fn best_fit(from: &Molecule, to: &Molecule) -> [f64; 3] {
    let masses = from.masses();
    let (a, b) = (centred(from, &masses), centred(to, &masses));
    // h_ij = Σ_A m_A a_i b_j.
    let mut h = [[0.0; 3]; 3];
    for ((m, a), b) in masses.iter().zip(&a).zip(&b) {
        for (h, a) in h.iter_mut().zip(a) {
            for (h, b) in h.iter_mut().zip(b) {
                *h += m * a * b;
            }
        }
    }
    let trace = h[0][0] + h[1][1] + h[2][2];
    let mut n = [0.0; 16];
    n[0] = trace;
    for i in 0..3 {
        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
        let skew = h[j][k] - h[k][j];
        (n[i + 1], n[4 * (i + 1)]) = (skew, skew);
        for j in 0..3 {
            let one = f64::from(u8::from(i == j));
            n[i + 1 + 4 * (j + 1)] = h[i][j] + h[j][i] - trace * one;
        }
    }
    let mut v = [0.0; 16];
    jacobi(&mut n, &mut v, 4);
    let order = ascending(&n, 4);
    let value = |p: usize| n[5 * p];
    let largest = value(order[3]).abs().max(value(order[0]).abs());
    // The unit quaternion's projection on the top eigenvalue's space, or
    // where it has none, a half turn, any of that space.
    let mut q = [0.0; 4];
    for &p in &order {
        if value(p) >= value(order[3]) - SAME * largest {
            (0..4).for_each(|i| q[i] += v[4 * p] * v[i + 4 * p]);
        }
    }
    let hypot = |x: &[f64]| x.iter().fold(0.0_f64, |m, x| m.hypot(*x));
    if hypot(&q) <= SAME {
        q.copy_from_slice(&v[4 * order[3]..][..4]);
    }
    let sign = if q[0] < 0.0 { -1.0 } else { 1.0 };
    let axis = [q[1], q[2], q[3]];
    let sin = hypot(&axis);
    if sin == 0.0 {
        return [0.0; 3];
    }
    let angle = 2.0 * sin.atan2(sign * q[0]);
    axis.map(|x| sign * angle / sin * x)
}

/// Adds `−Σ_k ∂w_k/∂R τ_k` to `out`, `n_atom × 3` at `3 A + k`, w the best
/// fit of `molecule` onto itself displaced, at no displacement.
///
/// To first order the best fit is the turn that leaves no angular momentum
/// behind, `∂w = I⁻¹ Σ_A m_A r_A × ∂R_A` for the inertia tensor I, so the
/// sum's row of A is `m_A (I⁻¹ τ) × r_A`. A turn about a linear molecule's
/// axis moves nothing and is left out, as [`best_fit`] leaves it.
#[debug_requires(eq!(out.len(), 3 * molecule.atoms().len()), "out is n_atom × 3")]
pub(super) fn subtract_turn(molecule: &Molecule, tau: [f64; 3], out: &mut [f64]) {
    let masses = molecule.masses();
    let r = centred(molecule, &masses);
    let mut inertia = [0.0; 9];
    for (m, r) in masses.iter().zip(&r) {
        let square: f64 = r.iter().map(|x| x * x).sum();
        for (at, i) in inertia.iter_mut().enumerate() {
            let one = f64::from(u8::from(at % 3 == at / 3));
            *i += m * (square * one - r[at % 3] * r[at / 3]);
        }
    }
    let mut v = [0.0; 9];
    jacobi(&mut inertia, &mut v, 3);
    let moments = [0, 1, 2].map(|p| inertia[4 * p]);
    let largest = moments.iter().fold(0.0_f64, |m, x| m.max(*x));
    let mut turn = [0.0; 3];
    for (axis, moment) in v.as_chunks::<3>().0.iter().zip(moments) {
        if moment > SAME * largest {
            let along: f64 = axis.iter().zip(&tau).map(|(v, t)| v * t).sum();
            (0..3).for_each(|k| turn[k] += axis[k] * along / moment);
        }
    }
    for ((out, r), m) in out.as_chunks_mut::<3>().0.iter_mut().zip(&r).zip(&masses) {
        for (k, out) in out.iter_mut().enumerate() {
            let (i, j) = ((k + 1) % 3, (k + 2) % 3);
            *out -= m * (turn[i] * r[j] - turn[j] * r[i]);
        }
    }
}

/// `molecule`'s nuclei from their centre of mass, bohr.
fn centred(molecule: &Molecule, masses: &[f64]) -> Vec<[f64; 3]> {
    let mut r: Vec<[f64; 3]> = (molecule.positions().iter())
        .map(|p| [p.x, p.y, p.z])
        .collect();
    let total: f64 = masses.iter().sum();
    let centre =
        [0, 1, 2].map(|k| r.iter().zip(masses).map(|(r, m)| m * r[k]).sum::<f64>() / total);
    for r in &mut r {
        (0..3).for_each(|k| r[k] -= centre[k]);
    }
    r
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use fb_basis::molecule::Molecule;

    use super::best_fit;

    /// A vector's length.
    fn hypot(x: [f64; 3]) -> f64 {
        x[0].hypot(x[1]).hypot(x[2])
    }

    /// A geometry in bohr and its elements' symbols.
    fn molecule(symbols: &[&str], x: &[[f64; 3]]) -> Molecule {
        let xyz: String = (symbols.iter().zip(x))
            .map(|(s, [x, y, z])| format!("{s} {x:.17} {y:.17} {z:.17}\n"))
            .collect();
        fb_io::xyz::parse_xyz(&format!("{}\n\n{xyz}", x.len()), 0, 1).unwrap()
    }

    /// `x` turned by `w`, then moved.
    fn turned(x: &[[f64; 3]], w: [f64; 3]) -> Vec<[f64; 3]> {
        let angle = hypot(w);
        let u = w.map(|w| if angle > 0.0 { w / angle } else { 0.0 });
        let (sin, cos) = angle.sin_cos();
        let moved = [0.3, -0.7, 1.1];
        x.iter()
            .map(|x| {
                let along: f64 = (0..3).map(|k| u[k] * x[k]).sum();
                [0, 1, 2].map(|k| {
                    let (i, j) = ((k + 1) % 3, (k + 2) % 3);
                    let across = u[i] * x[j] - u[j] * x[i];
                    x[k] * cos + across * sin + (1.0 - cos) * along * u[k] + moved[k]
                })
            })
            .collect()
    }

    /// The fit is the turn taken, from none to near a half, of a planar
    /// molecule, whose mirror image fits as well, and of one with no
    /// symmetry; the reverse fit is its negative.
    #[test]
    fn the_fit_is_the_turn_a_molecule_took() {
        let planar = [[0.0, 0.0, 0.0], [0.0, 0.8, 0.6], [0.0, -0.8, 0.6]];
        let skew = [
            [0.0, 0.1, 0.0],
            [0.0, 0.0, 1.4],
            [0.9, 0.0, -0.2],
            [0.3, 0.8, 1.7],
        ];
        let cases: [(&[&str], &[[f64; 3]]); 2] =
            [(&["O", "H", "H"], &planar), (&["O", "O", "H", "H"], &skew)];
        for (symbols, x) in cases {
            for angle in [0.0, 1e-6, 0.1, 2.0, 3.1] {
                let w = [0.48, -0.6, 0.64].map(|u| angle * u);
                let (from, to) = (molecule(symbols, x), molecule(symbols, &turned(x, w)));
                let (forth, back) = (best_fit(&from, &to), best_fit(&to, &from));
                for k in 0..3 {
                    assert!(
                        (forth[k] - w[k]).abs() <= 1e-12,
                        "{symbols:?} {w:?}: {forth:?}"
                    );
                    assert!((forth[k] + back[k]).abs() <= 1e-12, "{forth:?} {back:?}");
                }
            }
        }
    }

    /// Where several turns fit as well, the least is taken: a linear
    /// molecule's has no part along its axis, one turned about it and an atom
    /// take none, and a linear molecule reversed takes a half turn across it.
    #[test]
    fn the_least_of_equal_fits_is_taken() {
        let (symbols, line) = (["O", "C"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.1]]);
        let from = molecule(&symbols, &line);
        let fit = |x: &[[f64; 3]]| best_fit(&from, &molecule(&symbols, x));
        let tilted = fit(&turned(&line, [0.4, 0.0, 0.0]));
        assert!(
            hypot([tilted[0] - 0.4, tilted[1], tilted[2]]) <= 1e-12,
            "{tilted:?}"
        );
        assert!(hypot(fit(&turned(&line, [0.0, 0.0, 0.9]))) <= 1e-12);
        let reversed = fit(&line.map(|x| x.map(|x| -x)));
        assert!((hypot(reversed) - PI).abs() <= 1e-12, "{reversed:?}");
        assert!(reversed[2].abs() <= 1e-12, "{reversed:?}");
        let atom = |x| molecule(&["O"], &[x]);
        assert_eq!(best_fit(&atom([0.0; 3]), &atom([1.0, 2.0, 3.0])), [0.0; 3]);
    }
}

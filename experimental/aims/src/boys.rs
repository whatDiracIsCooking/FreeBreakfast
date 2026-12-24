//! Boys diabats: the rotation of the adiabats that a property tells apart
//! best, and how fast it turns (README, "Boys diabats").
//!
//! For a stack of real symmetric N × N matrices `O_k`, a property's
//! components among the states, [`maximize`] finds the orthogonal `U` that
//! maximises `Σ_k Σ_A (UᵀO_kU)_AA²` by Jacobi sweeps. Column A of `U` is
//! diabat A on the adiabats, `ψ_A = Σ_I φ_I U_IA`.
//!
//! Between two points with the state overlap `S_IJ = ⟨φ_I(t)|φ_J(t + dt)⟩`,
//! [`turn`] is `U(t) U(t + dt)ᵀ`, what `S` would be if the diabats did not
//! change, and [`between`] is `U(t)ᵀ S U(t + dt)`, how much they did. Both
//! are read as rates by [`crate::basis::npi`]: from `φ = ψUᵀ`,
//! `⟨φ_I|φ̇_J⟩ = (U U̇ᵀ)_IJ + (U ⟨ψ|ψ̇⟩ Uᵀ)_IJ`, so the first is the coupling
//! `d_IJ · v` less the diabats' own.
//!
//! Every matrix is `m[row][column]`.

use std::fmt;

/// The sweeps stop after one whose largest `|θ|` is under this.
const TOLERANCE: f64 = 1e-12;
/// The most sweeps [`maximize`] takes. Of 400 seeded stacks half take ten or
/// fewer and one 132, where the functional is almost flat along a rotation.
const SWEEPS: usize = 1000;

/// The sweeps did not converge: the last one's largest `|θ|`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NotConverged {
    pub angle: f64,
}

impl fmt::Display for NotConverged {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let angle = self.angle;
        write!(
            f,
            "after {SWEEPS} Jacobi sweeps a pair still turns {angle:e}"
        )
    }
}

impl std::error::Error for NotConverged {}

/// The diabats at one point.
#[derive(Clone, Debug, PartialEq)]
pub struct Diabats {
    /// `U`, adiabats by diabats.
    pub u: Vec<Vec<f64>>,
    /// The functional at the start, `U = 1`, and after each sweep.
    pub functional: Vec<f64>,
}

/// The maximum of `Σ_k Σ_A (UᵀO_kU)_AA²` over the orthogonal `U`, by Jacobi
/// sweeps from `U = 1`: each pair in turn is rotated by the angle that
/// maximises over that pair, in closed form, so two states take one rotation.
/// A pair the stack does not tell apart is left as it is. The diabats' signs
/// and order are where the sweeps left them ([`Diabats::following`]).
///
/// # Panics
///
/// If `stack` is empty, or its matrices are not square and of one size.
pub fn maximize(stack: &[Vec<Vec<f64>>]) -> Result<Diabats, NotConverged> {
    let n = stack.first().expect("a matrix").len();
    let square = |m: &Vec<Vec<f64>>| m.len() == n && m.iter().all(|row| row.len() == n);
    assert!(stack.iter().all(square), "matrices not {n} by {n}");
    let mut stack = stack.to_vec();
    let mut u: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| f64::from(i == j)).collect())
        .collect();
    let floor = 64.0 * f64::EPSILON * stack.iter().map(|o| spread(o)).sum::<f64>();
    let mut functional = vec![diagonal_squares(&stack)];
    let mut largest = 0.0_f64;
    for _ in 0..SWEEPS {
        largest = 0.0;
        for a in 0..n {
            for b in a + 1..n {
                let theta = angle(&stack, a, b, floor);
                largest = largest.max(theta.abs());
                let (s, c) = theta.sin_cos();
                rotate_columns(&mut u, a, b, c, s);
                for o in &mut stack {
                    rotate_columns(o, a, b, c, s);
                    rotate_rows(o, a, b, c, s);
                }
            }
        }
        functional.push(diagonal_squares(&stack));
        if largest < TOLERANCE {
            return Ok(Diabats { u, functional });
        }
    }
    Err(NotConverged { angle: largest })
}

impl Diabats {
    /// These diabats in the order and with the signs of the `previous`
    /// point's, `overlap` the state overlap from that point to this one: the
    /// permutation with the largest `Σ_A |⟨ψ_A(previous)|ψ_π(A)⟩|`, and each
    /// matched overlap positive. Returned with the smallest matched overlap:
    /// near 1 the diabats are followed, and near 0 they are not the last
    /// point's at all.
    ///
    /// The states of `overlap` have the signs `previous` and `self` were made
    /// in: for a TBF's [`crate::trajectory::Tbf::point`], a stack multiplied
    /// by [`crate::trajectory::Tbf::signs`] on both sides.
    pub fn following(mut self, previous: &Diabats, overlap: &[Vec<f64>]) -> (Diabats, f64) {
        let m = between(previous, overlap, &self);
        let order = assignment(&m);
        for row in &mut self.u {
            *row = order
                .iter()
                .enumerate()
                .map(|(a, &b)| row[b] * 1.0_f64.copysign(m[a][b]))
                .collect();
        }
        let matched = order.iter().enumerate().map(|(a, &b)| m[a][b].abs());
        (self, matched.fold(f64::INFINITY, f64::min))
    }
}

/// `U(t) U(t + dt)ᵀ` of two points' diabats, the later
/// [`Diabats::following`] the earlier: the state overlap diabats that did not
/// change would give. [`crate::basis::npi`] of it is the rate at which the
/// rotation turns, in the sign of `d_IJ · v`.
pub fn turn(earlier: &Diabats, later: &Diabats) -> Vec<Vec<f64>> {
    product(&earlier.u, &transpose(&later.u))
}

/// `U(t)ᵀ S U(t + dt)`, the overlap of two points' diabats through the state
/// overlap `S`. [`crate::basis::npi`] of it is the derivative coupling the
/// diabats keep between them, zero where they are exact.
pub fn between(earlier: &Diabats, overlap: &[Vec<f64>], later: &Diabats) -> Vec<Vec<f64>> {
    product(&transpose(&earlier.u), &product(overlap, &later.u))
}

/// `θ = ¼ atan2(2Σ αβ, Σ (α² − β²))`, `α = (O_aa − O_bb)/2` and `β = O_ab`
/// over the stack: the maximum over the pair, the nearest of its four. Zero
/// where both sums are under `floor`.
fn angle(stack: &[Vec<Vec<f64>>], a: usize, b: usize, floor: f64) -> f64 {
    let (mut p, mut q) = (0.0, 0.0);
    for o in stack {
        let (alpha, beta) = (0.5 * (o[a][a] - o[b][b]), o[a][b]);
        p += alpha * alpha - beta * beta;
        q += 2.0 * alpha * beta;
    }
    if p.hypot(q) <= floor {
        return 0.0;
    }
    0.25 * f64::atan2(q, p)
}

/// `‖O − (tr O / N)·1‖²`, the scale of what a rotation can change.
fn spread(o: &[Vec<f64>]) -> f64 {
    let n = o.len();
    let mean = (0..n).map(|i| o[i][i]).sum::<f64>() / n as f64;
    let term = |i: usize, j: usize| (o[i][j] - if i == j { mean } else { 0.0 }).powi(2);
    (0..n)
        .map(|i| (0..n).map(|j| term(i, j)).sum::<f64>())
        .sum()
}

fn diagonal_squares(stack: &[Vec<Vec<f64>>]) -> f64 {
    let of = |o: &Vec<Vec<f64>>| (0..o.len()).map(|a| o[a][a] * o[a][a]).sum::<f64>();
    stack.iter().map(of).sum()
}

/// Column a to `c·a + s·b`, column b to `−s·a + c·b`.
fn rotate_columns(m: &mut [Vec<f64>], a: usize, b: usize, c: f64, s: f64) {
    for row in m {
        (row[a], row[b]) = (c * row[a] + s * row[b], c * row[b] - s * row[a]);
    }
}

/// [`rotate_columns`] on the rows, `a < b`.
fn rotate_rows(m: &mut [Vec<f64>], a: usize, b: usize, c: f64, s: f64) {
    let (head, tail) = m.split_at_mut(b);
    for (x, y) in head[a].iter_mut().zip(&mut tail[0]) {
        (*x, *y) = (c * *x + s * *y, c * *y - s * *x);
    }
}

fn transpose(m: &[Vec<f64>]) -> Vec<Vec<f64>> {
    (0..m.len())
        .map(|j| m.iter().map(|row| row[j]).collect())
        .collect()
}

fn product(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = b.len();
    let element = |row: &[f64], j: usize| (0..n).map(|k| row[k] * b[k][j]).sum();
    a.iter()
        .map(|row| (0..n).map(|j| element(row, j)).collect())
        .collect()
}

/// The column of each row in the permutation with the largest `Σ |m|`: the
/// best way to give the first rows each set of columns, row by row, so
/// `2^N N` steps for the few states there are.
fn assignment(m: &[Vec<f64>]) -> Vec<usize> {
    let n = m.len();
    let full = 1_usize << n;
    let mut best = vec![(f64::NEG_INFINITY, 0); full];
    best[0].0 = 0.0;
    for set in 1..full {
        let row = &m[set.count_ones() as usize - 1];
        for (b, x) in row.iter().enumerate().filter(|(b, _)| set >> b & 1 == 1) {
            let score = best[set & !(1 << b)].0 + x.abs();
            if score > best[set].0 {
                best[set] = (score, b);
            }
        }
    }
    let mut out = vec![0; n];
    let mut set = full - 1;
    for a in (0..n).rev() {
        out[a] = best[set].1;
        set &= !(1 << out[a]);
    }
    out
}

#[cfg(test)]
mod tests {
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    use super::*;
    use crate::basis::npi;
    use crate::electronic::{Eigenvectors, Electronic, Signs, Surrogate, Want};
    use crate::model::Cone;

    fn symmetric(rng: &mut ChaCha8Rng, n: usize) -> Vec<Vec<f64>> {
        let raw: Vec<Vec<f64>> = (0..n)
            .map(|_| (0..n).map(|_| rng.random_range(-1.0..1.0)).collect())
            .collect();
        let mean = |i: usize, j: usize| 0.5 * (raw[i][j] + raw[j][i]);
        (0..n)
            .map(|i| (0..n).map(|j| mean(i, j)).collect())
            .collect()
    }

    /// Three passes of seeded pair rotations: orthogonal to rounding.
    fn orthogonal(rng: &mut ChaCha8Rng, n: usize) -> Vec<Vec<f64>> {
        let mut u = symmetric(rng, n);
        for (i, row) in u.iter_mut().enumerate() {
            row.fill(0.0);
            row[i] = 1.0;
        }
        for _ in 0..3 {
            for a in 0..n {
                for b in a + 1..n {
                    let (s, c) = rng.random_range(-3.1..3.1_f64).sin_cos();
                    rotate_columns(&mut u, a, b, c, s);
                }
            }
        }
        u
    }

    fn congruence(u: &[Vec<f64>], o: &[Vec<f64>]) -> Vec<Vec<f64>> {
        product(&transpose(u), &product(o, u))
    }

    fn apart(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
        let pairs = a.iter().flatten().zip(b.iter().flatten());
        pairs.map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
    }

    /// Seeded stacks of 2 to 5 states and 1 to 4 matrices: from the stack
    /// turned by the returned `U` itself, every pair's angle is under 1e-10,
    /// the functional is the last one listed, and no sweep lowered it by more
    /// than the rounding of a sum of its size (1e-14 of it).
    #[test]
    fn a_maximum_of_every_pair() {
        let mut rng = ChaCha8Rng::seed_from_u64(6844);
        let (mut worst, mut fall, mut sweeps) = (0.0_f64, 0.0_f64, Vec::new());
        for case in 0..400 {
            let n = 2 + case % 4;
            let stack: Vec<_> = (0..1 + case / 4 % 4)
                .map(|_| symmetric(&mut rng, n))
                .collect();
            let made = maximize(&stack).unwrap();
            let turned: Vec<_> = stack.iter().map(|o| congruence(&made.u, o)).collect();
            for a in 0..n {
                for b in a + 1..n {
                    worst = worst.max(angle(&turned, a, b, 0.0).abs());
                }
            }
            let last = *made.functional.last().unwrap();
            assert!((diagonal_squares(&turned) - last).abs() <= 1e-13 * last);
            assert!(last > made.functional[0], "case {case}: nothing to do");
            for f in made.functional.windows(2) {
                fall = fall.max((f[0] - f[1]) / f[0]);
            }
            sweeps.push(made.functional.len() - 1);
        }
        sweeps.sort_unstable();
        println!(
            "largest angle {worst:.1e}, largest fall {fall:.1e}, sweeps: median {}, most {}",
            sweeps[200], sweeps[399]
        );
        assert!(worst < 1e-10, "{worst:e}");
        assert!(fall <= 1e-14, "{fall:e}");
    }

    /// Two states against the closed form taken another way, by halving the
    /// angle `4θ` twice with square roots: `U` within 1e-12.
    #[test]
    fn two_states_are_the_closed_form() {
        // (cos x/2, sin x/2) of (cos x, sin x), x in (−π, π].
        fn half((c, s): (f64, f64)) -> (f64, f64) {
            if c >= 0.0 {
                let ch = (0.5 * (1.0 + c)).sqrt();
                (ch, 0.5 * s / ch)
            } else {
                let sh = (0.5 * (1.0 - c)).sqrt().copysign(s);
                (0.5 * s / sh, sh)
            }
        }
        let mut rng = ChaCha8Rng::seed_from_u64(6845);
        let mut worst = 0.0_f64;
        for case in 0..200 {
            let stack: Vec<_> = (0..1 + case % 4).map(|_| symmetric(&mut rng, 2)).collect();
            let sum = |f: fn(f64, f64) -> f64| -> f64 {
                let of = |o: &Vec<Vec<f64>>| f(0.5 * (o[0][0] - o[1][1]), o[0][1]);
                stack.iter().map(of).sum()
            };
            let (p, q) = (sum(|a, b| a * a - b * b), sum(|a, b| 2.0 * a * b));
            let r = p.hypot(q);
            let (c, s) = half(half((p / r, q / r)));
            let made = maximize(&stack).unwrap();
            worst = worst.max(apart(&made.u, &[vec![c, -s], vec![s, c]]));
        }
        println!("U against the closed form {worst:.1e}");
        assert!(worst <= 1e-12, "{worst:e}");
    }

    /// `O_k = U0ᵀ D_k U0` gives back `U0`'s rows as the diabats: following
    /// them, in their order and signs, within 1e-10.
    #[test]
    fn a_planted_rotation_comes_back() {
        let mut rng = ChaCha8Rng::seed_from_u64(6846);
        let (mut worst, mut reordered) = (0.0_f64, 0);
        for case in 0..200 {
            let n = 2 + case % 4;
            let u0 = orthogonal(&mut rng, n);
            let stack: Vec<_> = (0..3)
                .map(|_| {
                    let mut d = vec![vec![0.0; n]; n];
                    (0..n).for_each(|a| d[a][a] = rng.random_range(-1.0..1.0));
                    congruence(&u0, &d)
                })
                .collect();
            let planted = Diabats {
                u: transpose(&u0),
                functional: Vec::new(),
            };
            let raw = maximize(&stack).unwrap();
            reordered += usize::from(apart(&raw.u, &planted.u) > 0.1);
            let same = product(&u0, &planted.u);
            let (made, matched) = raw.following(&planted, &same);
            assert!(matched > 1.0 - 1e-10, "case {case}: {matched}");
            worst = worst.max(apart(&made.u, &planted.u));
        }
        println!("U against U0 {worst:.1e}; {reordered} of 200 came in another order or sign");
        assert!(worst <= 1e-10, "{worst:e}");
        assert!(reordered > 0, "nothing was put in order");
    }

    /// The assignment is the best permutation where taking the largest
    /// element first is not: 0.9 + 0.1 against 0.8 + 0.8.
    #[test]
    fn the_order_is_the_best_sum() {
        assert_eq!(assignment(&[vec![0.9, -0.8], vec![0.8, 0.1]]), [1, 0]);
        assert_eq!(assignment(&[vec![0.9, 0.1], vec![-0.1, 0.9]]), [0, 1]);
    }

    /// The rates of a straight passage beside the cone, `(x, y) = (vt, b)`,
    /// for a property `diag(q)` in the model's diabats turned by `β(x)`: per
    /// step the Boys rate and `d_01 · v` at the step's middle.
    fn passage(dt: f64, beta: fn(f64) -> f64) -> Vec<(f64, f64)> {
        let mut s = Surrogate::new(Cone::STANDARD, Signs::Seeded(6844));
        let steps = (2.0 * X / (V * dt)).round() as usize;
        let at = |t: f64| [-X + V * t, B];
        let want = Want {
            couplings: vec![(0, 1)],
            overlap: true,
            ..Want::default()
        };
        // Two components, their parts common to both diabats different.
        let stack = |r: &[f64], v: &Eigenvectors, signs: &[f64]| -> Vec<Vec<Vec<f64>>> {
            let (sin, cos) = beta(r[0]).sin_cos();
            // The adiabats' columns, in the signs followed.
            let vs = v.0.map(|row| vec![row[0] * signs[0], row[1] * signs[1]]);
            let turned = product(&[vec![cos, sin], vec![-sin, cos]], &vs);
            [[1.0, -0.6], [0.3, 0.8]]
                .iter()
                .map(|q| congruence(&turned, &[vec![q[0], 0.0], vec![0.0, q[1]]]))
                .collect()
        };
        let first = Want {
            overlap: false,
            ..want.clone()
        };
        let mut signs = vec![1.0; 2];
        let (_, mut v) = s.evaluate(&at(0.0), &first, None).unwrap();
        let mut now = maximize(&stack(&at(0.0), &v, &signs)).unwrap();
        let mut out = Vec::new();
        for n in 0..steps {
            let middle = at((n as f64 + 0.5) * dt);
            let (point, _) = s.evaluate(&middle, &want, Some(&v)).unwrap();
            let raw = point.overlap.unwrap();
            let product: f64 = (0..2).map(|j| signs[j] * raw[j][j].signum()).product();
            let dv = product * point.couplings[0].2[0] * V;

            let r = at((n + 1) as f64 * dt);
            let (point, next) = s.evaluate(&r, &want, Some(&v)).unwrap();
            let raw = point.overlap.unwrap();
            let after: Vec<f64> = (0..2).map(|j| signs[j] * raw[j][j].signum()).collect();
            let fixed: Vec<Vec<f64>> = (0..2)
                .map(|i| (0..2).map(|j| signs[i] * raw[i][j] * after[j]).collect())
                .collect();
            let fresh = maximize(&stack(&r, &next, &after)).unwrap();
            let (later, matched) = fresh.following(&now, &fixed);
            assert!(matched > 0.99, "step {n}: {matched}");
            let rate = npi(&turn(&now, &later), 0, 1, dt);
            // The diabats' own coupling is what is left of the step overlap's.
            let kept = npi(&between(&now, &fixed, &later), 0, 1, dt);
            let det = now.u[0][0] * now.u[1][1] - now.u[0][1] * now.u[1][0];
            assert!((npi(&fixed, 0, 1, dt) - rate - det * kept).abs() < 1e-13);
            out.push((rate, dv));
            (now, v, signs) = (later, next, after);
        }
        out
    }

    /// The passage's half length and closest approach (bohr) and speed.
    const X: f64 = 4.0;
    const B: f64 = 0.5;
    const V: f64 = 0.01;

    /// On the cone with a property diagonal in its diabats the rotation's rate
    /// is `d_01 · v` within the central difference's bound: a step's mean of
    /// `ω(t) = ½ (v/b) / (1 + (vt/b)²)`, up to sign, less its value at the
    /// middle is at most `dt² max|ω̈| / 24 = dt² (v/b)³ / 24`. The bound is
    /// met to a tenth at the closest approach, and falls fourfold with `dt`
    /// halved, so it is the difference's own.
    #[test]
    fn the_rate_is_the_coupling_on_the_cone() {
        let mut worst = Vec::new();
        for dt in [4.0, 2.0, 1.0] {
            let bound = dt * dt * (V / B).powi(3) / 24.0;
            let steps = passage(dt, |_| 0.0);
            let error = |(rate, dv): &(f64, f64)| (rate - dv).abs();
            let largest = steps.iter().map(error).fold(0.0, f64::max);
            let peak = steps.iter().map(|s| s.1.abs()).fold(0.0, f64::max);
            println!("dt {dt}: |rate − d·v| ≤ {largest:.4e}, bound {bound:.4e}, peak {peak:.3e}");
            // The middle nearest the closest approach is half a step off it.
            let nearest = 0.5 * V / B / (1.0 + (0.5 * V * dt / B).powi(2));
            assert!((peak - nearest).abs() < 1e-10);
            assert!(largest <= bound + 1e-14, "{largest:e} over {bound:e}");
            assert!(largest >= 0.9 * bound, "{largest:e} under {bound:e}");
            worst.push(largest);
        }
        for pair in worst.windows(2) {
            assert!((pair[0] / pair[1] - 4.0).abs() < 0.05, "{worst:?}");
        }
    }

    /// A property whose eigenvectors turn against the model's diabats by
    /// `β = 0.05 tanh x` gives a rate off `d_01 · v`, by `β̇`: the integrals
    /// differ by `β`'s change over the passage, and the bound above fails.
    #[test]
    fn a_turning_property_turns_the_rate() {
        let beta = |x: f64| 0.05 * x.tanh();
        let dt = 2.0;
        let steps = passage(dt, beta);
        let excess: f64 = steps.iter().map(|(rate, dv)| dt * (rate - dv)).sum();
        let turned = beta(X) - beta(-X);
        println!("∫(rate − d·v) {excess:.6}, β turned {turned:.6}");
        assert!((excess.abs() - turned).abs() < 1e-5);
        let off = steps.iter().map(|(rate, dv)| (rate - dv).abs());
        assert!(off.fold(0.0, f64::max) > 100.0 * dt * dt * (V / B).powi(3) / 24.0);
    }

    /// A stack that tells nothing apart leaves the states as they are.
    #[test]
    fn indistinguishable_states_stay() {
        let one = vec![vec![1.7, 0.0], vec![0.0, 1.7]];
        let made = maximize(&[one]).unwrap();
        assert_eq!(made.u, [[1.0, 0.0], [0.0, 1.0]]);
    }
}

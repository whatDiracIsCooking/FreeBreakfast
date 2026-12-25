//! The frozen Gaussian of `note.md` §1 and its closed-form matrix elements (§2).
//!
//! In D coordinates, with one fixed width `α_k` per coordinate,
//!
//! ```text
//! χ(r) = exp(iγ) Π_k (2α_k/π)^¼ exp(−α_k (r_k − R_k)² + i P_k (r_k − R_k))
//! ```
//!
//! [`Pair`] holds what every element of a bra–ket pair is built from: the
//! overlap `S^χ_ij` and, per coordinate, the complex centre `z_k` of
//! `χ_i* χ_j` and `w_k`, the ket's gradient factor at it. The elements are then
//! `⟨r_k⟩ = S z_k`, `⟨∂_k⟩ = S w_k`, `⟨∂_k²⟩ = S (w_k² − 2 a_k b_k / c_k)`.

use num_complex::Complex64;

/// One frozen Gaussian trajectory basis function's nuclear part.
#[derive(Clone, Debug, PartialEq)]
pub struct Gaussian {
    /// The centre `R`.
    pub centre: Vec<f64>,
    /// The momentum `P`.
    pub momentum: Vec<f64>,
    /// The phase `γ`.
    pub phase: f64,
    /// The frozen width `α_k` of each coordinate, all positive.
    pub width: Vec<f64>,
}

/// The ket's rates of change, for [`Pair::time_derivative`].
#[derive(Clone, Debug, PartialEq)]
pub struct Motion {
    /// `Ṙ`.
    pub velocity: Vec<f64>,
    /// `Ṗ`.
    pub force: Vec<f64>,
    /// `γ̇`.
    pub phase_rate: f64,
}

impl Gaussian {
    /// A Gaussian with the given centre, momentum, phase and widths.
    ///
    /// # Panics
    ///
    /// If the three vectors differ in length, or a width is not positive and finite.
    pub fn new(centre: Vec<f64>, momentum: Vec<f64>, phase: f64, width: Vec<f64>) -> Self {
        assert_eq!(centre.len(), momentum.len(), "centre and momentum lengths");
        assert_eq!(centre.len(), width.len(), "centre and width lengths");
        assert!(
            width.iter().all(|a| a.is_finite() && *a > 0.0),
            "widths must be positive: {width:?}"
        );
        Self {
            centre,
            momentum,
            phase,
            width,
        }
    }

    /// The number of coordinates D.
    pub fn dim(&self) -> usize {
        self.centre.len()
    }

    /// `χ(r)`.
    ///
    /// # Panics
    ///
    /// If `r` does not have D coordinates.
    pub fn value(&self, r: &[f64]) -> Complex64 {
        assert_eq!(
            r.len(),
            self.dim(),
            "point has the wrong number of coordinates"
        );
        let mut exponent = Complex64::new(0.0, self.phase);
        let mut norm = 1.0;
        for (k, rk) in r.iter().enumerate() {
            let (a, x) = (self.width[k], rk - self.centre[k]);
            norm *= (2.0 * a / std::f64::consts::PI).sqrt().sqrt();
            exponent += Complex64::new(-a * x * x, self.momentum[k] * x);
        }
        norm * exponent.exp()
    }
}

/// A bra `χ_i` and a ket `χ_j`, with what their matrix elements share (`note.md` §2).
#[derive(Clone, Debug)]
pub struct Pair<'a> {
    bra: &'a Gaussian,
    ket: &'a Gaussian,
    overlap: Complex64,
    phase: f64,
    /// Per coordinate, `z_k = R̄_k + i ΔP_k / (2c_k)`.
    z: Vec<Complex64>,
    /// Per coordinate, `w_k = −2 b_k (z_k − R_jk) + i P_jk`.
    w: Vec<Complex64>,
}

impl<'a> Pair<'a> {
    /// The pair `⟨bra|…|ket⟩`.
    ///
    /// # Panics
    ///
    /// If the two have different numbers of coordinates.
    pub fn new(bra: &'a Gaussian, ket: &'a Gaussian) -> Self {
        assert_eq!(bra.dim(), ket.dim(), "bra and ket dimensions");
        let d = bra.dim();
        let (mut z, mut w) = (Vec::with_capacity(d), Vec::with_capacity(d));
        // The overlap's prefactor Π_k (2√(ab)/c)^½ and its exponent, summed
        // before the one exp so that the diagonal is exactly 1.
        let mut prefactor = 1.0;
        let mut exponent = Complex64::new(0.0, ket.phase - bra.phase);
        for k in 0..d {
            let (a, b) = (bra.width[k], ket.width[k]);
            let (ri, rj) = (bra.centre[k], ket.centre[k]);
            let (pi, pj) = (bra.momentum[k], ket.momentum[k]);
            let c = a + b;
            let dp = pj - pi;
            let rbar = (a * ri + b * rj) / c;
            let dr = ri - rj;
            prefactor *= 2.0 * (a * b).sqrt() / c;
            exponent += Complex64::new(
                -(a * b / c) * dr * dr - dp * dp / (4.0 * c),
                rbar * dp - (pj * rj - pi * ri),
            );
            let zk = Complex64::new(rbar, dp / (2.0 * c));
            z.push(zk);
            w.push(-2.0 * b * (zk - rj) + Complex64::new(0.0, pj));
        }
        Self {
            bra,
            ket,
            overlap: prefactor.sqrt() * exponent.exp(),
            phase: exponent.im,
            z,
            w,
        }
    }

    /// `S^χ_ij = ⟨χ_i|χ_j⟩`.
    pub fn overlap(&self) -> Complex64 {
        self.overlap
    }

    /// The phase of `S^χ_ij` as the sum it is of the two `γ` and what their
    /// centres and momenta add: not brought into one turn, so that it is
    /// continuous as the pair moves.
    pub(crate) fn phase(&self) -> f64 {
        self.phase
    }

    /// `⟨χ_i|r_k|χ_j⟩` for each k.
    pub fn position(&self) -> Vec<Complex64> {
        self.z.iter().map(|z| self.overlap * z).collect()
    }

    /// `⟨χ_i|(r − a)ᵀ K (r − a)|χ_j⟩`, `a` being `about` and `K` row-major
    /// D × D: `S^χ_ij [(z − a)ᵀ K (z − a) + Σ_k K_kk/2c_k]`, `χ_i* χ_j` being
    /// a Gaussian about its complex centre `z`, of variance `1/2c_k`.
    ///
    /// # Panics
    ///
    /// If `about` or `K` does not have D or D × D entries.
    pub fn quadratic(&self, about: &[f64], k: &[f64]) -> Complex64 {
        let d = self.z.len();
        assert_eq!(about.len(), d, "the point's dimension");
        assert_eq!(k.len(), d * d, "K's dimension");
        let from: Vec<_> = self.z.iter().zip(about).map(|(z, a)| z - a).collect();
        let mut sum = Complex64::new(0.0, 0.0);
        for (i, row) in k.chunks(d).enumerate() {
            let c = self.bra.width[i] + self.ket.width[i];
            sum += row[i] / (2.0 * c);
            sum += from[i] * row.iter().zip(&from).map(|(k, x)| k * x).sum::<Complex64>();
        }
        self.overlap * sum
    }

    /// `⟨χ_i|∂_k|χ_j⟩` for each k.
    pub fn gradient(&self) -> Vec<Complex64> {
        self.w.iter().map(|w| self.overlap * w).collect()
    }

    /// `⟨χ_i|−Σ_k ∂_k²/2m_k|χ_j⟩`, `masses[k]` the mass `m_k` of coordinate k.
    ///
    /// # Panics
    ///
    /// If `masses` does not have D entries.
    pub fn kinetic(&self, masses: &[f64]) -> Complex64 {
        assert_eq!(masses.len(), self.w.len(), "one mass per coordinate");
        (0..self.w.len())
            .map(|k| {
                let (a, b) = (self.bra.width[k], self.ket.width[k]);
                let laplacian = self.w[k] * self.w[k] - 2.0 * a * b / (a + b);
                -self.overlap * laplacian / (2.0 * masses[k])
            })
            .sum()
    }

    /// `⟨χ_i|∂_t χ_j⟩`, the ket moving by `motion` (the bra held still).
    ///
    /// # Panics
    ///
    /// If `motion`'s vectors do not have D coordinates.
    pub fn time_derivative(&self, motion: &Motion) -> Complex64 {
        let d = self.w.len();
        assert_eq!(motion.velocity.len(), d, "velocity dimension");
        assert_eq!(motion.force.len(), d, "force dimension");
        let mut sum = Complex64::new(0.0, motion.phase_rate);
        for k in 0..d {
            sum += -motion.velocity[k] * self.w[k]
                + Complex64::new(0.0, motion.force[k]) * (self.z[k] - self.ket.centre[k]);
        }
        self.overlap * sum
    }

    /// The centroid `R_c`, per coordinate `(a R_i + b R_j)/(a + b)`: the real
    /// part of `z`, symmetric in the pair.
    pub fn centroid(&self) -> Vec<f64> {
        self.z.iter().map(|z| z.re).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    /// Ranges of the seeded draws: centres in ±1 bohr, momenta in ±4, phases
    /// in ±π, widths in [0.5, 4] bohr⁻².
    fn draw(rng: &mut ChaCha8Rng, d: usize) -> Gaussian {
        Gaussian::new(
            (0..d).map(|_| rng.random_range(-1.0..1.0)).collect(),
            (0..d).map(|_| rng.random_range(-4.0..4.0)).collect(),
            rng.random_range(-std::f64::consts::PI..std::f64::consts::PI),
            (0..d).map(|_| rng.random_range(0.5..4.0)).collect(),
        )
    }

    fn draw_motion(rng: &mut ChaCha8Rng, d: usize) -> Motion {
        Motion {
            velocity: (0..d).map(|_| rng.random_range(-2.0..2.0)).collect(),
            force: (0..d).map(|_| rng.random_range(-2.0..2.0)).collect(),
            phase_rate: rng.random_range(-2.0..2.0),
        }
    }

    /// The trapezoid rule on a tensor grid, per coordinate covering both
    /// centres ± `L` with `exp(−c L²) < 1e−20` (`c ≥ 2 α_min`, so
    /// `L = √(46 / (2 α_min))`), at a spacing `h` with `2π/h ≥ |k|_max + √(4·46 c)`:
    /// the trapezoid's aliasing error on `exp(−c x² + i k x)` is
    /// `exp(−(2π/h − |k|)² / (4c))`, below 1e−20 too. Both are far under the
    /// 1e−10 bar, which then measures the closed form, not the grid.
    fn quadrature(i: &Gaussian, j: &Gaussian, f: impl Fn(&[f64]) -> Complex64) -> Complex64 {
        let d = i.dim();
        let mut axes = Vec::new();
        for k in 0..d {
            let a_min = i.width[k].min(j.width[k]);
            let c = i.width[k] + j.width[k];
            let half = (46.0 / (2.0 * a_min)).sqrt();
            let lo = i.centre[k].min(j.centre[k]) - half;
            let hi = i.centre[k].max(j.centre[k]) + half;
            // |k|: the integrand's carrier P_j − P_i, plus the ket gradient's
            // linear factor, which adds no frequency; 2 more for safety in h.
            let kmax = (j.momentum[k] - i.momentum[k]).abs() + 2.0;
            let h = 2.0 * std::f64::consts::PI / (kmax + (4.0 * 46.0 * c).sqrt());
            let n = ((hi - lo) / h).ceil() as usize + 1;
            let h = (hi - lo) / (n - 1) as f64;
            axes.push((lo, h, n));
        }
        let mut total = Complex64::new(0.0, 0.0);
        let mut idx = vec![0usize; d];
        let mut r = vec![0.0; d];
        'outer: loop {
            for k in 0..d {
                r[k] = axes[k].0 + idx[k] as f64 * axes[k].1;
            }
            total += f(&r);
            for k in 0..d {
                idx[k] += 1;
                if idx[k] < axes[k].2 {
                    continue 'outer;
                }
                idx[k] = 0;
            }
            break;
        }
        total * axes.iter().map(|(_, h, _)| h).product::<f64>()
    }

    /// The bar of the quadrature checks (#4958).
    const QUADRATURE_BAR: f64 = 1e-10;

    fn check_against_quadrature(d: usize, seed: u64) {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        for _ in 0..8 {
            let (gi, gj) = (draw(&mut rng, d), draw(&mut rng, d));
            let pair = Pair::new(&gi, &gj);
            let s = quadrature(&gi, &gj, |r| gi.value(r).conj() * gj.value(r));
            assert!(
                (s - pair.overlap()).norm() < QUADRATURE_BAR,
                "overlap {s} vs {}",
                pair.overlap()
            );
            let position = pair.position();
            let gradient = pair.gradient();
            for k in 0..d {
                let x = quadrature(&gi, &gj, |r| gi.value(r).conj() * r[k] * gj.value(r));
                assert!(
                    (x - position[k]).norm() < QUADRATURE_BAR,
                    "⟨r_{k}⟩ {x} vs {}",
                    position[k]
                );
                // ∂_k χ_j = (−2 b_k (r_k − R_jk) + i P_jk) χ_j, pointwise.
                let g = quadrature(&gi, &gj, |r| {
                    let f =
                        Complex64::new(-2.0 * gj.width[k] * (r[k] - gj.centre[k]), gj.momentum[k]);
                    gi.value(r).conj() * f * gj.value(r)
                });
                assert!(
                    (g - gradient[k]).norm() < QUADRATURE_BAR,
                    "⟨∂_{k}⟩ {g} vs {}",
                    gradient[k]
                );
            }
        }
    }

    /// The quadratic form about seeded points, at a `K` neither diagonal nor
    /// symmetric, against the quadrature the moments above take; `K`'s
    /// entries and the distances are of order 1 and 3.
    #[test]
    fn a_quadratic_form_matches_quadrature() {
        let mut rng = ChaCha8Rng::seed_from_u64(6235);
        for _ in 0..20 {
            let (gi, gj) = (draw(&mut rng, 2), draw(&mut rng, 2));
            let mut some =
                |n: usize| -> Vec<f64> { (0..n).map(|_| rng.random_range(-1.0..1.0)).collect() };
            let (a, k) = (some(2), some(4));
            let closed = Pair::new(&gi, &gj).quadratic(&a, &k);
            let numeric = quadrature(&gi, &gj, |r| {
                let x = [r[0] - a[0], r[1] - a[1]];
                let form = x[0] * (k[0] * x[0] + k[1] * x[1]) + x[1] * (k[2] * x[0] + k[3] * x[1]);
                gi.value(r).conj() * form * gj.value(r)
            });
            let off = (closed - numeric).norm();
            assert!(off < QUADRATURE_BAR, "{closed} against {numeric}");
        }
    }

    #[test]
    fn overlap_position_gradient_match_quadrature_1d() {
        check_against_quadrature(1, 4958);
    }

    #[test]
    fn overlap_position_gradient_match_quadrature_2d() {
        check_against_quadrature(2, 4959);
    }

    /// The absolute rounding error of one closed-form overlap: its exponent is
    /// a sum of a few terms of magnitude up to ~50 (here `(P_i+P_j)R̄`,
    /// `ΔP²/4c`), each rounded at `2.2e−16` relative, and the exp carries that
    /// absolute error into `|S| ≤ 1`: `~ 50 · 4 · 2.2e−16 ≈ 4.4e−14`.
    const OVERLAP_ROUNDING: f64 = 5e-14;

    /// `E[k^8]` for `k ~ N(μ, σ²)`: the eighth moment of the ket's momentum
    /// distribution, `|χ̃(k)|²` normal with mean `P` and variance `α`.
    fn eighth_moment(mu: f64, var: f64) -> f64 {
        // Σ_{n even} C(8, n) μ^{8−n} σ^n (n−1)!!
        let (m2, s2) = (mu * mu, var);
        m2.powi(4)
            + 28.0 * m2.powi(3) * s2
            + 210.0 * m2 * m2 * s2 * s2
            + 420.0 * m2 * s2.powi(3)
            + 105.0 * s2.powi(4)
    }

    /// (a) `T_ij = −Σ_k (1/2m_k) ∂²S/∂R_jk²` (since `∂χ_j/∂R_jk = −∂_k χ_j`),
    /// by a central second difference, at the masses `masses`. Its error per
    /// coordinate is truncation `h²/12 · max|∂⁴S/∂R_k⁴|` plus rounding
    /// `4 ε_S / h²`. `|∂⁴S/∂R_k⁴| = |⟨χ_i|∂_k⁴χ_j⟩| ≤ ‖∂_k⁴χ_j‖ = √E[k_k^8]`
    /// by Cauchy–Schwarz, at every displaced centre (the norm does not depend
    /// on R). `h` balances the two terms; the bar is their sum over k, each
    /// times its `1/2m_k`.
    fn check_kinetic(masses: &[f64], seed: u64) {
        let d = masses.len();
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        for _ in 0..16 {
            let (gi, gj) = (draw(&mut rng, d), draw(&mut rng, d));
            let closed = Pair::new(&gi, &gj).kinetic(masses);
            let mut difference = Complex64::new(0.0, 0.0);
            let mut bar = 0.0;
            for (k, m) in masses.iter().enumerate() {
                let m4 = eighth_moment(gj.momentum[k], gj.width[k]).sqrt();
                let h = (48.0 * OVERLAP_ROUNDING / m4).powf(0.25);
                let at = |shift: f64| {
                    let mut g = gj.clone();
                    g.centre[k] += shift;
                    Pair::new(&gi, &g).overlap()
                };
                difference += (at(h) - 2.0 * at(0.0) + at(-h)) / (h * h) / (2.0 * m);
                bar += (h * h / 12.0 * m4 + 4.0 * OVERLAP_ROUNDING / (h * h)) / (2.0 * m);
            }
            let numeric = -difference;
            assert!(
                (numeric - closed).norm() < bar,
                "kinetic {closed} vs difference {numeric}, bar {bar:e}"
            );
        }
    }

    #[test]
    fn kinetic_matches_second_difference_1d() {
        check_kinetic(&[1.7], 1);
    }

    #[test]
    fn kinetic_matches_second_difference_2d() {
        check_kinetic(&[1.7, 1.7], 2);
    }

    /// The same check with a different mass on each coordinate, a ratio of up
    /// to 2000 between them (a proton beside a heavy atom, in electron masses).
    #[test]
    fn kinetic_matches_second_difference_at_unequal_masses() {
        check_kinetic(&[1.7, 0.4], 7);
        check_kinetic(&[2000.0, 1.0, 37.5], 8);
    }

    /// (a) `⟨χ_i|∂_t χ_j⟩ = dS/dτ` with the ket's `R`, `P`, `γ` advanced along
    /// `motion` by τ, by a central first difference at step `h`. Its error is
    /// truncation `h²/6 · |S'''|` plus rounding `ε_S / h`. `S'''` is estimated
    /// by the third difference of the same closed form at the coarse step
    /// `H = 1e−2`, which is within `O(H²)` relative of `S'''` at any τ in
    /// ±h; the factor 2 on the truncation term covers that. `h` balances
    /// the two terms.
    fn check_time_derivative(d: usize, seed: u64) {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        for _ in 0..16 {
            let (gi, gj) = (draw(&mut rng, d), draw(&mut rng, d));
            let motion = draw_motion(&mut rng, d);
            let closed = Pair::new(&gi, &gj).time_derivative(&motion);
            let at = |tau: f64| {
                let mut g = gj.clone();
                for k in 0..d {
                    g.centre[k] += tau * motion.velocity[k];
                    g.momentum[k] += tau * motion.force[k];
                }
                g.phase += tau * motion.phase_rate;
                Pair::new(&gi, &g).overlap()
            };
            let big = 1e-2;
            let third = ((at(2.0 * big) - 2.0 * at(big) + 2.0 * at(-big) - at(-2.0 * big))
                / (2.0 * big.powi(3)))
            .norm()
            .max(1e-3);
            let h = (3.0 * OVERLAP_ROUNDING / third).cbrt();
            let numeric = (at(h) - at(-h)) / (2.0 * h);
            let bar = 2.0 * h * h / 6.0 * third + OVERLAP_ROUNDING / h;
            assert!(
                (numeric - closed).norm() < bar,
                "∂_t {closed} vs difference {numeric}, bar {bar:e}"
            );
        }
    }

    #[test]
    fn time_derivative_matches_difference_1d() {
        check_time_derivative(1, 3);
    }

    #[test]
    fn time_derivative_matches_difference_2d() {
        check_time_derivative(2, 4);
    }

    /// The overlap matrix of a set is Hermitian with unit diagonal within 1e−14
    /// (#4958): the diagonal is exactly 1 by construction, the phase is
    /// antisymmetric term by term, and `R̄` is the same sum either way.
    #[test]
    fn overlap_matrix_is_hermitian_with_unit_diagonal() {
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        for d in [1, 2] {
            let set: Vec<_> = (0..12).map(|_| draw(&mut rng, d)).collect();
            for (i, gi) in set.iter().enumerate() {
                assert!((Pair::new(gi, gi).overlap() - 1.0).norm() < 1e-14);
                for gj in &set[i + 1..] {
                    let (sij, sji) = (Pair::new(gi, gj).overlap(), Pair::new(gj, gi).overlap());
                    assert!((sij - sji.conj()).norm() < 1e-14, "{sij} vs {sji}");
                }
            }
        }
    }

    /// The checks of `note.md` §2 at `i = j`, and the centroid's symmetry.
    #[test]
    fn diagonal_elements_and_centroid() {
        let mut rng = ChaCha8Rng::seed_from_u64(6);
        let mass = 2000.0;
        for d in [1, 2] {
            let g = draw(&mut rng, d);
            let pair = Pair::new(&g, &g);
            let pp: f64 = g.momentum.iter().map(|p| p * p).sum();
            let alpha: f64 = g.width.iter().sum();
            let t = pair.kinetic(&vec![mass; d]);
            assert!((t - (pp + alpha) / (2.0 * mass)).norm() < 1e-15 * (pp + alpha));
            // With Ṙ = P/m, Ṗ = −∇E, γ̇ = P²/2m − E: −i (P²/2m + E).
            let energy = -0.3;
            let motion = Motion {
                velocity: g.momentum.iter().map(|p| p / mass).collect(),
                force: (0..d).map(|_| rng.random_range(-1.0..1.0)).collect(),
                phase_rate: pp / (2.0 * mass) - energy,
            };
            let want = Complex64::new(0.0, -(pp / (2.0 * mass) + energy));
            assert!((pair.time_derivative(&motion) - want).norm() < 1e-15);
            let other = draw(&mut rng, d);
            assert_eq!(
                Pair::new(&g, &other).centroid(),
                Pair::new(&other, &g).centroid()
            );
        }
    }
}

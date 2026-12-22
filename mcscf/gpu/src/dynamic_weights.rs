//! The dynamic weights of a state average (`docs/casscf.md`, "Dynamic
//! weights"; Deskevich, Nesbitt and Werner, J. Chem. Phys. 120, 7281
//! (2004)): each root's weight a function of the roots' energies,
//!
//! ```text
//! s_r = sech²(β (E_r − E_0))        w_r = s_r / Σ_s s_s
//! ```
//!
//! E_0 the lowest root's energy, β in Eh⁻¹. This is the one place the
//! function is written: [`crate::solve`]'s loop sets its weights by it,
//! and the derivatives of a dynamically weighted energy differentiate it
//! (`docs/casscf_gradient.md`, `docs/casscf_hessian.md`, "Dynamic
//! weights"), which sech², smooth to every order and with no cutoff, lets
//! them do: with x_r = β (E_r − E_0), ∂s_r/∂x_r = −2 s_r tanh(x_r).
//!
//! The weights depend on the energies' differences alone and sum to 1. As
//! β → 0 they are equal ones; past a gap of a few 1/β a root's weight
//! vanishes, and at a large gap the ground state alone is left.
//!
//! W′, W″ and W‴ are the weights' first three derivatives in the energies
//! ([`DynamicWeights::jacobian`], [`DynamicWeights::hessian`],
//! [`DynamicWeights::third`]), and [`DynamicWeights::jet`] chains them
//! along a path, the weights' derivatives from the energies'.

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le};

/// β of the dynamic weights (`[casscf] dynamic_weights_beta`), Eh⁻¹:
/// positive and finite by construction.
///
/// ```
/// use fb_mcscf::dynamic_weights::DynamicWeights;
/// let dw = DynamicWeights::new(3.0).unwrap();
/// let w = dw.weights(&[-113.9056, -113.7543]);
/// assert!((w[0] + w[1] - 1.0).abs() < 1e-15 && w[0] > w[1]);
/// assert!(DynamicWeights::new(0.0).is_err());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicWeights {
    beta: f64,
}

impl DynamicWeights {
    /// The weights at `beta`, Eh⁻¹.
    ///
    /// # Errors
    /// `InvalidConfig` naming `dynamic_weights_beta` for a β not positive
    /// and finite.
    pub fn new(beta: f64) -> Result<DynamicWeights> {
        if !(beta.is_finite() && beta > 0.0) {
            return Err(Error::config(format!(
                "mcscf: dynamic_weights_beta = {beta:e} is not a positive, finite number of \
                 inverse hartree"
            )));
        }
        Ok(DynamicWeights { beta })
    }

    /// β, Eh⁻¹.
    #[must_use]
    pub fn beta(self) -> f64 {
        self.beta
    }

    /// The weights of roots at `energies`, hartree, in their order: the
    /// module's w_r, E_0 the least of them.
    #[debug_requires(le!(1, energies.len()), "a root")]
    #[must_use]
    pub fn weights(self, energies: &[f64]) -> Vec<f64> {
        let (s, _, _, _, sum) = self.sech2(energies);
        s.into_iter().map(|x| x / sum).collect()
    }

    /// W′, the weights' Jacobian at `energies`, hartree: W′_rs = ∂w_r/∂E_s
    /// at `r + R s`, R roots, column-major, in Eh⁻¹. With d_r = ∂s_r/∂x_r
    /// and 0 standing for the least root (the first of a tie),
    /// ∂s_r/∂E_s = β d_r (δ_rs − δ_s0) and
    ///
    /// ```text
    /// W′_rs = (∂s_r/∂E_s − w_r Σ_t ∂s_t/∂E_s) / Σ_t s_t
    /// ```
    ///
    /// Each row sums to 0 (the weights depend on the differences), and each
    /// column (they sum to 1), to rounding. d_0 = 0, so a tie for the least
    /// energy has one derivative from either side.
    ///
    /// ```
    /// use fb_mcscf::dynamic_weights::DynamicWeights;
    /// let w = DynamicWeights::new(3.0).unwrap().jacobian(&[-1.2, -1.0]);
    /// // Raising the upper root lowers its weight and raises the lower's.
    /// // W′_11 at 3, W′_01 at 2.
    /// assert!(w[3] < 0.0 && w[2] > 0.0);
    /// assert!((w[0] + w[2]).abs() < 1e-15 && (w[0] + w[1]).abs() < 1e-15);
    /// ```
    #[debug_requires(le!(1, energies.len()), "a root")]
    #[must_use]
    pub fn jacobian(self, energies: &[f64]) -> Vec<f64> {
        let n = energies.len();
        let (s, d, _, _, sum) = self.sech2(energies);
        let lowest = lowest(energies);
        (0..n * n)
            .map(|at| {
                let (r, column) = (at % n, at / n);
                let ds = |k: usize| {
                    let at =
                        f64::from(u8::from(k == column)) - f64::from(u8::from(column == lowest));
                    self.beta * d[k] * at
                };
                let total: f64 = (0..n).map(ds).sum();
                (ds(r) - s[r] / sum * total) / sum
            })
            .collect()
    }

    /// W″, the weights' Hessian at `energies`, hartree:
    /// W″_rst = ∂²w_r/∂E_s∂E_t at `r + R s + R² t`, R roots, in Eh⁻².
    /// With s′_ks = ∂s_k/∂E_s, s″_kst = β² d′_k P_ks P_kt (d′_k =
    /// ∂²s_k/∂x_k² = 4 s_k tanh²(x_k) − 2 s_k², P_ks = δ_ks − δ_s0), their
    /// sums S′_s and S″_st over k, and W′ of [`DynamicWeights::jacobian`],
    ///
    /// ```text
    /// W″_rst = (s″_rst − w_r S″_st − W′_rs S′_t − W′_rt S′_s) / Σ_k s_k
    /// ```
    ///
    /// symmetric in s and t. Its sums over r (the weights sum to 1) and over
    /// s (they depend on the differences) are 0, to rounding; a tie for the
    /// least energy is one-sided, as W′'s.
    ///
    /// ```
    /// use fb_mcscf::dynamic_weights::DynamicWeights;
    /// let w = DynamicWeights::new(3.0).unwrap().hessian(&[-1.2, -1.0]);
    /// // W″_r11 at r + 2 + 4 and W″_r01 at r + 4: each sums to 0 over r.
    /// assert!((w[6] + w[7]).abs() < 1e-15 && (w[4] + w[5]).abs() < 1e-15);
    /// assert!((w[4 + 1] - w[2 + 1]).abs() < 1e-15);
    /// ```
    #[debug_requires(le!(1, energies.len()), "a root")]
    #[must_use]
    pub fn hessian(self, energies: &[f64]) -> Vec<f64> {
        let n = energies.len();
        let (s, d, dd, _, sum) = self.sech2(energies);
        let lowest = lowest(energies);
        let w1 = self.jacobian(energies);
        let p =
            |k: usize, at: usize| f64::from(u8::from(k == at)) - f64::from(u8::from(at == lowest));
        let b2 = self.beta * self.beta;
        let first: Vec<f64> = (0..n)
            .map(|at| (0..n).map(|k| self.beta * d[k] * p(k, at)).sum())
            .collect();
        let second = |at: usize, bt: usize| -> f64 {
            (0..n).map(|k| b2 * dd[k] * p(k, at) * p(k, bt)).sum()
        };
        (0..n * n * n)
            .map(|index| {
                let (r, at, t) = (index % n, index / n % n, index / (n * n));
                let own = b2 * dd[r] * p(r, at) * p(r, t);
                (own - s[r] / sum * second(at, t)
                    - w1[r + n * at] * first[t]
                    - w1[r + n * t] * first[at])
                    / sum
            })
            .collect()
    }

    /// W‴, the weights' third derivatives at `energies`, hartree:
    /// W‴_rstu = ∂³w_r/∂E_s∂E_t∂E_u at `r + R s + R² t + R³ u`, R roots,
    /// in Eh⁻³. With s‴_kstu = β³ d″_k P_ks P_kt P_ku (d″_k = ∂³s_k/∂x_k³ =
    /// 16 s_k² tanh(x_k) − 8 s_k tanh³(x_k)), S‴_stu its sum over k, and
    /// S′, S″, W′ and W″ of [`DynamicWeights::hessian`], the third
    /// derivative of w_r Σ_k s_k = s_r gives
    ///
    /// ```text
    /// W‴_rstu = (s‴_rstu − w_r S‴_stu
    ///            − W″_rst S′_u − W″_rsu S′_t − W″_rtu S′_s
    ///            − W′_rs S″_tu − W′_rt S″_su − W′_ru S″_st) / Σ_k s_k
    /// ```
    ///
    /// symmetric in s, t and u, its sums over r and over s 0 to rounding; a
    /// tie for the least energy is one-sided, as W′'s.
    ///
    /// ```
    /// use fb_mcscf::dynamic_weights::DynamicWeights;
    /// let w = DynamicWeights::new(3.0).unwrap().third(&[-1.2, -1.0]);
    /// // W‴_r111 at r + 2 + 4 + 8 sums to 0 over r, and W‴_0011 = W‴_0101.
    /// assert!((w[14] + w[15]).abs() < 1e-13);
    /// assert!((w[12] - w[10]).abs() < 1e-13);
    /// ```
    #[debug_requires(le!(1, energies.len()), "a root")]
    #[must_use]
    pub fn third(self, energies: &[f64]) -> Vec<f64> {
        let n = energies.len();
        let (s, d, dd, ddd, sum) = self.sech2(energies);
        let lowest = lowest(energies);
        let w1 = self.jacobian(energies);
        let w2 = self.hessian(energies);
        let p =
            |k: usize, at: usize| f64::from(u8::from(k == at)) - f64::from(u8::from(at == lowest));
        let (b, b2, b3) = (self.beta, self.beta * self.beta, self.beta.powi(3));
        let first: Vec<f64> = (0..n)
            .map(|at| (0..n).map(|k| b * d[k] * p(k, at)).sum())
            .collect();
        let second = |at: usize, bt: usize| -> f64 {
            (0..n).map(|k| b2 * dd[k] * p(k, at) * p(k, bt)).sum()
        };
        let third = |at: usize, bt: usize, ct: usize| -> f64 {
            (0..n)
                .map(|k| b3 * ddd[k] * p(k, at) * p(k, bt) * p(k, ct))
                .sum()
        };
        (0..n * n * n * n)
            .map(|index| {
                let (r, at, t, u) = (
                    index % n,
                    index / n % n,
                    index / (n * n) % n,
                    index / (n * n * n),
                );
                let own = b3 * ddd[r] * p(r, at) * p(r, t) * p(r, u);
                let w2 = |x: usize, y: usize| w2[r + n * x + n * n * y];
                let w1 = |x: usize| w1[r + n * x];
                (own - s[r] / sum * third(at, t, u)
                    - w2(at, t) * first[u]
                    - w2(at, u) * first[t]
                    - w2(t, u) * first[at]
                    - w1(at) * second(t, u)
                    - w1(t) * second(at, u)
                    - w1(u) * second(at, t))
                    / sum
            })
            .collect()
    }

    /// The weights' derivatives along a path at `energies`, hartree, from
    /// the energies' `e`, each R long, R roots:
    ///
    /// ```text
    /// w^x   = W′ E^x
    /// w^xy  = W′ E^xy + W″ E^x E^y
    /// w^xyz = W′ E^xyz + W″ (E^xy E^z + E^xz E^y + E^yz E^x) + W‴ E^x E^y E^z
    /// ```
    ///
    /// each contracting W′, W″ and W‴ ([`DynamicWeights::jacobian`],
    /// [`DynamicWeights::hessian`], [`DynamicWeights::third`]) over their
    /// energy indices. Each order sums to 0 over the roots, to rounding.
    ///
    /// ```
    /// use fb_mcscf::dynamic_weights::{DynamicWeights, Jet};
    /// let (one, zero) = ([0.3, 0.3], [0.0, 0.0]);
    /// // Roots moving together along every direction change no weight.
    /// let e = Jet { x: &one[..], y: &one, z: &one, xy: &one, xz: &zero, yz: &one, xyz: &one };
    /// let w = DynamicWeights::new(3.0).unwrap().jet(&[-1.2, -1.0], &e);
    /// assert!(w.xyz.iter().chain(&w.xy).all(|x| x.abs() < 1e-13));
    /// ```
    #[debug_requires(
        le!(1, energies.len())
            && eq!(e.x.len(), energies.len())
            && eq!(e.y.len(), energies.len())
            && eq!(e.z.len(), energies.len())
            && eq!(e.xy.len(), energies.len())
            && eq!(e.xz.len(), energies.len())
            && eq!(e.yz.len(), energies.len())
            && eq!(e.xyz.len(), energies.len()),
        "a root, and each derivative a root"
    )]
    #[must_use]
    pub fn jet(self, energies: &[f64], e: &Jet<&[f64]>) -> Jet<Vec<f64>> {
        let n = energies.len();
        let (w1, w2, w3) = (
            self.jacobian(energies),
            self.hessian(energies),
            self.third(energies),
        );
        let one = |a: &[f64]| -> Vec<f64> {
            (0..n)
                .map(|r| (0..n).map(|s| w1[r + n * s] * a[s]).sum())
                .collect()
        };
        let two = |a: &[f64], b: &[f64]| -> Vec<f64> {
            (0..n)
                .map(|r| {
                    (0..n * n)
                        .map(|st| w2[r + n * st] * a[st % n] * b[st / n])
                        .sum()
                })
                .collect()
        };
        let add = |a: Vec<f64>, b: Vec<f64>| -> Vec<f64> {
            a.into_iter().zip(b).map(|(x, y)| x + y).collect()
        };
        let three: Vec<f64> = (0..n)
            .map(|r| {
                (0..n * n * n)
                    .map(|stu| {
                        w3[r + n * stu] * e.x[stu % n] * e.y[stu / n % n] * e.z[stu / (n * n)]
                    })
                    .sum()
            })
            .collect();
        let xyz = add(
            add(one(e.xyz), three),
            add(add(two(e.xy, e.z), two(e.xz, e.y)), two(e.yz, e.x)),
        );
        Jet {
            x: one(e.x),
            y: one(e.y),
            z: one(e.z),
            xy: add(one(e.xy), two(e.x, e.y)),
            xz: add(one(e.xz), two(e.x, e.z)),
            yz: add(one(e.yz), two(e.y, e.z)),
            xyz,
        }
    }

    /// s_r, d_r = ∂s_r/∂x_r = −2 s_r tanh(x_r), d′_r = ∂²s_r/∂x_r² =
    /// 4 s_r tanh²(x_r) − 2 s_r², d″_r = ∂³s_r/∂x_r³ =
    /// 16 s_r² tanh(x_r) − 8 s_r tanh³(x_r) and Σ s at `energies`.
    fn sech2(self, energies: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64) {
        let e0 = energies.iter().copied().fold(f64::INFINITY, f64::min);
        // sech²(x) = 4 t / (1 + t)² and tanh(x) = (1 − t) / (1 + t),
        // t = e^{−2x}, x ≥ 0: no overflow, and E_0's own term is 1, so the
        // sum is at least 1.
        let (s, tanh): (Vec<f64>, Vec<f64>) = energies
            .iter()
            .map(|e| {
                let t = (-2.0 * self.beta * (e - e0)).exp();
                (4.0 * t / ((1.0 + t) * (1.0 + t)), (1.0 - t) / (1.0 + t))
            })
            .unzip();
        let d = s.iter().zip(&tanh).map(|(s, t)| -2.0 * s * t).collect();
        let dd = s
            .iter()
            .zip(&tanh)
            .map(|(s, t)| 4.0 * s * t * t - 2.0 * s * s)
            .collect();
        let ddd = s
            .iter()
            .zip(&tanh)
            .map(|(s, t)| 16.0 * s * s * t - 8.0 * s * t * t * t)
            .collect();
        let sum = s.iter().sum();
        (s, d, dd, ddd, sum)
    }
}

/// A quantity's derivatives along three directions x, y and z of a path,
/// each a root's: the energies' in [`DynamicWeights::jet`], and the
/// weights' out of it.
#[derive(Clone, Debug, PartialEq)]
pub struct Jet<T> {
    /// ∂_x.
    pub x: T,
    /// ∂_y.
    pub y: T,
    /// ∂_z.
    pub z: T,
    /// ∂_x ∂_y.
    pub xy: T,
    /// ∂_x ∂_z.
    pub xz: T,
    /// ∂_y ∂_z.
    pub yz: T,
    /// ∂_x ∂_y ∂_z.
    pub xyz: T,
}

/// The least of `energies`, the first of a tie.
fn lowest(energies: &[f64]) -> usize {
    (0..energies.len()).fold(0, |l, r| if energies[r] < energies[l] { r } else { l })
}

#[cfg(test)]
mod tests {
    use super::*;
    use fb_core::error_handling::ErrorKind;

    /// β not positive and finite is refused, naming the key.
    #[test]
    fn beta_not_positive_is_refused() {
        for beta in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let e = DynamicWeights::new(beta).expect_err("refused");
            assert_eq!(e.kind, ErrorKind::InvalidConfig, "{e}");
            assert!(e.message.contains("dynamic_weights_beta"), "{e}");
        }
        assert_eq!(DynamicWeights::new(2.5).unwrap().beta(), 2.5);
    }

    /// The function against its closed form, summing to 1, and the two
    /// limits: β → 0 equal weights, a large gap the ground state alone.
    #[test]
    fn the_weights_and_their_limits() {
        let energies = [-1.2, -1.0, -0.9];
        let beta = 3.0;
        let s: Vec<f64> = energies
            .iter()
            .map(|e: &f64| 1.0 / (beta * (e + 1.2)).cosh().powi(2))
            .collect();
        let sum: f64 = s.iter().sum();
        let w = DynamicWeights::new(beta).unwrap().weights(&energies);
        for (got, want) in w.iter().zip(&s) {
            assert!((got - want / sum).abs() <= 1e-15, "{w:?}");
        }
        assert!((w.iter().sum::<f64>() - 1.0).abs() <= 1e-15);
        // Only the differences count.
        let shifted = energies.map(|e| e + 7.0);
        let moved = DynamicWeights::new(beta).unwrap().weights(&shifted);
        assert!(w.iter().zip(&moved).all(|(a, b)| (a - b).abs() <= 1e-14));
        // β → 0: equal weights, to second order in β ΔE.
        let w = DynamicWeights::new(1e-6).unwrap().weights(&energies);
        assert!(w.iter().all(|x| (x - 1.0 / 3.0).abs() <= 1e-12), "{w:?}");
        // A gap of 1e3 / β: the ground state alone, no overflow.
        let w = DynamicWeights::new(1e4).unwrap().weights(&energies);
        assert_eq!(w, [1.0, 0.0, 0.0]);
        // The lowest root need not come first.
        let w = DynamicWeights::new(beta).unwrap().weights(&[-1.0, -1.2]);
        assert!(w[1] > w[0]);
    }

    /// The weights at `energies` and β with E_s moved by `h`.
    fn moved(dw: DynamicWeights, energies: &[f64], s: usize, h: f64) -> Vec<f64> {
        let mut e = energies.to_vec();
        e[s] += h;
        dw.weights(&e)
    }

    /// W′ against the central difference of the weights at a step of
    /// 1e-5 Eh, to 1e-8: the difference's h² W‴ / 6 truncation at β = 10
    /// (W‴ ~ β³) is about 4e-9 at these gaps, its rounding 1e-16 / 1e-5
    /// under it. At two and three roots, the least not always first; and
    /// every row and column summing to 0 at 1e-14.
    #[test]
    fn jacobian_matches_the_central_difference() {
        let h = 1e-5;
        for beta in [3.0, 10.0] {
            let dw = DynamicWeights::new(beta).unwrap();
            for energies in [
                &[-1.2, -1.0][..],
                &[-1.0, -1.2],
                &[-1.2, -1.0, -0.9],
                &[-1.0, -0.95, -1.2],
            ] {
                let n = energies.len();
                let w = dw.jacobian(energies);
                for s in 0..n {
                    let (plus, minus) = (moved(dw, energies, s, h), moved(dw, energies, s, -h));
                    for r in 0..n {
                        let fd = (plus[r] - minus[r]) / (2.0 * h);
                        let missed = (w[r + n * s] - fd).abs();
                        assert!(
                            missed <= 1e-8,
                            "β {beta} {energies:?} ({r}, {s}): {missed:e}"
                        );
                    }
                }
                for k in 0..n {
                    let row: f64 = (0..n).map(|s| w[k + n * s]).sum();
                    let column: f64 = (0..n).map(|r| w[r + n * k]).sum();
                    assert!(row.abs() <= 1e-14 && column.abs() <= 1e-14, "{w:?}");
                }
            }
        }
    }

    /// W′ at `energies` and β with E_t moved by `h`.
    fn moved_jacobian(dw: DynamicWeights, energies: &[f64], t: usize, h: f64) -> Vec<f64> {
        let mut e = energies.to_vec();
        e[t] += h;
        dw.jacobian(&e)
    }

    /// W″ against the central difference of W′ at a step of 5e-6 Eh, to
    /// 1e-8: the difference's h² W⁗ / 6 truncation, which grows as β⁴, is
    /// at most 5.6e-9 here (β = 10, three roots; it is 2.3e-8 at 1e-5 Eh,
    /// and quarters as h halves), and its rounding, W′ ~ β times 1e-16 over
    /// h, 2e-10. At β = 3 and 10, two and three roots, the least not always
    /// first; symmetric in s and t to 1e-12 (W″ ~ β², tens, summed in two
    /// orders); and its sums over r and over s 0 at 1e-13.
    #[test]
    fn hessian_matches_the_central_difference_of_the_jacobian() {
        let h = 5e-6;
        for beta in [3.0, 10.0] {
            let dw = DynamicWeights::new(beta).unwrap();
            for energies in [
                &[-1.2, -1.0][..],
                &[-1.0, -1.2],
                &[-1.2, -1.0, -0.9],
                &[-1.0, -0.95, -1.2],
            ] {
                let n = energies.len();
                let w = dw.hessian(energies);
                for t in 0..n {
                    let plus = moved_jacobian(dw, energies, t, h);
                    let minus = moved_jacobian(dw, energies, t, -h);
                    for at in 0..n {
                        for r in 0..n {
                            let fd = (plus[r + n * at] - minus[r + n * at]) / (2.0 * h);
                            let got = w[r + n * at + n * n * t];
                            let missed = (got - fd).abs();
                            assert!(
                                missed <= 1e-8,
                                "β {beta} {energies:?} ({r}, {at}, {t}): {missed:e}"
                            );
                            let mirror = (got - w[r + n * t + n * n * at]).abs();
                            assert!(mirror <= 1e-12, "not symmetric in s, t: {mirror:e}");
                        }
                    }
                }
                for k in 0..n {
                    for t in 0..n {
                        let over_r: f64 = (0..n).map(|r| w[r + n * k + n * n * t]).sum();
                        let over_s: f64 = (0..n).map(|at| w[k + n * at + n * n * t]).sum();
                        assert!(
                            over_r.abs() <= 1e-13 && over_s.abs() <= 1e-13,
                            "β {beta} {energies:?}: {over_r:e} {over_s:e}"
                        );
                    }
                }
            }
        }
    }
}

//! The spatial configurations of a singlet sector's packed determinants:
//! the mean of a diagonal over each, true singlets over them, and ⟨S²⟩,
//! all on the host (#7429, `../sigma_split/averaged.md`).
//!
//! A packed vector is `fb_ci::sigma`'s symmetric layout over one string
//! set for both spins: element `I_α (I_α + 1) / 2 + I_β`, `I_α ≥ I_β`,
//! √2 times the full layout's off the diagonal.

use std::collections::HashMap;
use std::f64::consts::SQRT_2;

use fb_ci::strings::StringSet;
use fb_core::primitives::triangle_len;

/// The configuration of every packed determinant: the determinants with
/// the same doubly occupied and the same singly occupied orbitals.
pub struct Configurations {
    /// Each packed determinant's α and β strings.
    determinants: Vec<(u64, u64)>,
    /// Each packed determinant's configuration.
    of: Vec<u32>,
    count: usize,
}

/// How a configuration's open orbitals, ascending, are paired into
/// two-electron singlets.
#[derive(Clone, Copy)]
pub enum Pairing {
    /// (0, 1) (2, 3) …
    Neighbours,
    /// (0, k − 1) (1, k − 2) …
    Nested,
}

impl Configurations {
    /// The configurations over `set` for both spins.
    pub fn new(set: &StringSet) -> Self {
        let strings = set.strings();
        let mut ids: HashMap<(u64, u64), u32> = HashMap::new();
        let length = triangle_len(strings.len());
        let (mut determinants, mut of) = (Vec::with_capacity(length), Vec::with_capacity(length));
        for (at, &a) in strings.iter().enumerate() {
            for &b in &strings[..=at] {
                let next = ids.len() as u32;
                of.push(*ids.entry((a & b, a ^ b)).or_insert(next));
                determinants.push((a, b));
            }
        }
        Self {
            determinants,
            of,
            count: ids.len(),
        }
    }

    /// How many there are.
    pub fn count(&self) -> usize {
        self.count
    }

    /// `diagonal` with each element the mean over its configuration's
    /// determinants. The packed triangle holds one of each swapped pair,
    /// whose diagonals are equal, so an element off the diagonal counts
    /// twice.
    pub fn averaged(&self, diagonal: &[f64]) -> Vec<f64> {
        let mut sums = vec![(0.0, 0.0); self.count];
        for ((&(a, b), &id), d) in self.determinants.iter().zip(&self.of).zip(diagonal) {
            let weight = if a == b { 1.0 } else { 2.0 };
            let (sum, n) = &mut sums[id as usize];
            *sum += weight * d;
            *n += weight;
        }
        self.of
            .iter()
            .map(|&id| sums[id as usize].0 / sums[id as usize].1)
            .collect()
    }

    /// A singlet, not normalized: in every configuration `id`,
    /// `amplitude(id)` times the product of its `pairing`'s
    /// `(αβ − βα)`.
    pub fn singlet(&self, pairing: Pairing, amplitude: impl Fn(usize) -> f64) -> Vec<f64> {
        self.determinants
            .iter()
            .zip(&self.of)
            .map(|(&(a, b), &id)| {
                let open: Vec<u64> = (0..64).filter(|p| (a ^ b) >> p & 1 == 1).collect();
                let k = open.len();
                let mut value = if a == b { 1.0 } else { SQRT_2 };
                for i in 0..k / 2 {
                    let (p, q) = match pairing {
                        Pairing::Neighbours => (open[2 * i], open[2 * i + 1]),
                        Pairing::Nested => (open[i], open[k - 1 - i]),
                    };
                    value *= (a >> p & 1) as f64 - (a >> q & 1) as f64;
                }
                // The parity of moving the α and β strings into orbital
                // order: the α orbitals above each β one.
                let above: u32 = (0..64)
                    .filter(|p| b >> p & 1 == 1)
                    .map(|p: u32| (a >> p >> 1).count_ones())
                    .sum();
                let sign = if above % 2 == 1 { -1.0 } else { 1.0 };
                sign * value * amplitude(id as usize)
            })
            .collect()
    }

    /// The `n` configurations of lowest `averaged` diagonal.
    pub fn lowest(&self, averaged: &[f64], n: usize) -> Vec<usize> {
        let values = self.values(averaged);
        let mut order: Vec<usize> = (0..self.count).collect();
        order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
        order.truncate(n);
        order
    }

    /// Each configuration's value of `averaged`, which is equal over it.
    pub fn values(&self, averaged: &[f64]) -> Vec<f64> {
        let mut values = vec![0.0; self.count];
        for (&id, d) in self.of.iter().zip(averaged) {
            values[id as usize] = *d;
        }
        values
    }

    /// ⟨S²⟩ of the packed vector `x` at `N_α = N_β`, `‖S₊ x‖² / ‖x‖²`:
    /// `S₊ = Σ_p a†_pα a_pβ` leaves nothing of a singlet.
    pub fn spin_square(&self, x: &[f64]) -> f64 {
        let mut raised: HashMap<(u64, u64), f64> = HashMap::new();
        let mut add = |a: u64, b: u64, v: f64| {
            let mut left = b & !a;
            while left != 0 {
                let bit = left.isolate_lowest_one();
                left ^= bit;
                let before = (a & (bit - 1)).count_ones() + (b & (bit - 1)).count_ones();
                let sign = if before % 2 == 1 { -1.0 } else { 1.0 };
                *raised.entry((a | bit, b ^ bit)).or_insert(0.0) += sign * v;
            }
        };
        let mut norm = 0.0;
        for (&(a, b), &v) in self.determinants.iter().zip(x) {
            norm += v * v;
            if a == b {
                add(a, b, v);
            } else {
                add(a, b, v / SQRT_2);
                add(b, a, v / SQRT_2);
            }
        }
        raised.values().map(|v| v * v).sum::<f64>() / norm
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random;

    /// On seeded singlets of CAS(6,6), a divisor equal over each
    /// configuration keeps ⟨S²⟩ at 0 to rounding, and the determinants'
    /// own, seeded too, does not.
    #[test]
    fn the_averaged_diagonal_keeps_a_singlet() {
        let set = StringSet::new(6, 3).unwrap();
        let configurations = Configurations::new(&set);
        let mut amplitudes = vec![0.0; 2 * configurations.count()];
        random(7429, &mut amplitudes);
        let (first, second) = amplitudes.split_at(configurations.count());
        let x: Vec<f64> = configurations
            .singlet(Pairing::Neighbours, |id| first[id])
            .iter()
            .zip(configurations.singlet(Pairing::Nested, |id| second[id]))
            .map(|(p, q)| p + q)
            .collect();
        assert!(configurations.spin_square(&x) <= 1e-28);
        // Divisors in [2, 4).
        let mut own = vec![0.0; x.len()];
        random(7430, &mut own);
        own.iter_mut().for_each(|d| *d += 3.0);
        let divided = |by: &[f64]| -> Vec<f64> { x.iter().zip(by).map(|(x, d)| x / d).collect() };
        let averaged = configurations.averaged(&own);
        assert!(configurations.spin_square(&divided(&averaged)) <= 1e-28);
        assert!(configurations.spin_square(&divided(&own)) >= 1e-3);
    }

    /// ⟨S²⟩ of a lone open-shell pair: 0 for its singlet. The packed
    /// layout holds no triplet, so the other end is a quintet: over four
    /// open orbitals the singlets' complement has S(S + 1) = 6.
    #[test]
    fn spin_square_of_a_quintet_is_six() {
        let set = StringSet::new(4, 2).unwrap();
        let configurations = Configurations::new(&set);
        // Every determinant with four open orbitals at the quintet's equal
        // weights: the sign of orbital order alone.
        let x: Vec<f64> = (configurations.determinants.iter())
            .map(|&(a, b)| {
                if a & b != 0 {
                    return 0.0;
                }
                let above: u32 = (0..4)
                    .filter(|p| b >> p & 1 == 1)
                    .map(|p: u32| (a >> p >> 1).count_ones())
                    .sum();
                if above % 2 == 1 { -1.0 } else { 1.0 }
            })
            .collect();
        assert!((configurations.spin_square(&x) - 6.0).abs() <= 1e-13);
    }
}

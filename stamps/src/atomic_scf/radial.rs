//! `:radial`: the two-electron part of the atomic SCF's Fock matrix, built
//! on its per-l radial blocks from one-centre radial integrals, never the
//! n⁴ tensor.
//!
//! **The density is spherical, so only radial integrals are left.** The
//! SCF's density is `P^l` on every m of momentum l. On one centre,
//! `(a b|c d)` is `Σ_K Σ_M A^K_M(ab) A^K_M(cd) R^K`, the real Gaunt
//! coefficients of each product times the radial integral `R^K` of its
//! `r^{la+lb−K} S_KM` part with the other's ([`radial`]); see `one_center`.
//! Summed over the density's m and averaged over the block's, the angular
//! factors become numbers that depend on the momenta alone:
//!
//! - **Coulomb.** `Σ_m A^K_M(m m)` is `δ_K0` (`Σ_m S_lm² = r^{2l}`, Racah's
//!   harmonics), so only `K = 0` couples, and `A^0(m m) = 1/(2l+1)`:
//!   `J^l_ab = Σ_l' Σ_cd P^l'_cd R^0[(ab), (cd)] / (2l+1)`, `R^0` over the
//!   `r^{2l} e^{−p r²}` and `r^{2l'} e^{−q r²}` products.
//! - **Exchange.** `Σ_{m m' M} A^K_M(m m')²` is `(2K+1)² (l l' K; 0 0 0)²`,
//!   the sum rule of the 3j symbols (it is unitarily invariant, so the real
//!   harmonics' sum is the complex ones'), so
//!   `K^l_ab = Σ_l' Σ_K (2K+1)² (l l' K; 0 0 0)² Σ_cd P^l'_cd
//!   R^K[(ac), (bd)] / (2l+1)` over `K ≡ l + l'` (mod 2) from `|l − l'|` to
//!   `l + l'`.
//!
//! Both are the m-average the dense build took of `J − K/2` over the full
//! spherical tensor, so the SCF is the same one; what it holds is per pair
//! of momenta `n_l² n_l'²` numbers, a few hundred kilobytes for a 3d atom
//! in aug-cc-pVTZ, against the 1.6 GB of its n⁴ tensor.
//!
//! **Each primitive integral once**, as in `one_center`: a pair of momenta's
//! contracted products run over the distinct exponent sums of their
//! primitive products, every pair of those is evaluated once, and only then
//! contracted, ket first.

use fb_basis::Shell;
use fb_core::primitives::factorial;

use crate::one_center::radial;

/// One pair of momenta's contracted products: the distinct exponent sums
/// of their primitive products, ascending, and each product's terms over
/// them as (index of the sum, summed coefficient products). Product
/// `(a, b)` is at `a + na b`, every ordered pair.
struct Products {
    exponents: Vec<f64>,
    terms: Vec<Vec<(usize, f64)>>,
}

/// The products of every shell of `a` with every shell of `b`, `a` fastest.
fn products(a: &[&Shell], b: &[&Shell]) -> Products {
    let mut raw: Vec<Vec<(f64, f64)>> = Vec::with_capacity(a.len() * b.len());
    for sb in b {
        for sa in a {
            let mut terms: Vec<(f64, f64)> = Vec::new();
            for pa in sa.primitives() {
                for pb in sb.primitives() {
                    terms.push((pa.exponent + pb.exponent, pa.coefficient * pb.coefficient));
                }
            }
            terms.sort_by(|x, y| x.0.total_cmp(&y.0));
            raw.push(terms);
        }
    }
    let mut exponents: Vec<f64> = raw.iter().flatten().map(|t| t.0).collect();
    exponents.sort_by(f64::total_cmp);
    exponents.dedup();
    let terms = raw
        .into_iter()
        .map(|raw| {
            // Equal sums are one product: their coefficients add, in the
            // sorted order.
            let mut terms: Vec<(usize, f64)> = Vec::new();
            for (p, c) in raw {
                let index = exponents
                    .binary_search_by(|e| e.total_cmp(&p))
                    .unwrap_or_else(|_| unreachable!("every sum is in the list"));
                match terms.last_mut() {
                    Some(last) if last.0 == index => last.1 += c,
                    _ => terms.push((index, c)),
                }
            }
            terms
        })
        .collect();
    Products { exponents, terms }
}

/// `R^K` between every product of `bra` and every product of `ket`,
/// `bra.terms.len() × ket.terms.len()` column-major: the radial integral of
/// `r^{2i} e^{−p r²}` with `r^{2j} e^{−q r²}` at momentum `k`, each pair of
/// exponent sums once, then contracted, the ket's terms first.
fn contracted(k: usize, i: usize, j: usize, bra: &Products, ket: &Products) -> Vec<f64> {
    let np = bra.exponents.len();
    let mut primitive = vec![0.0; np * ket.exponents.len()];
    for (iq, &q) in ket.exponents.iter().enumerate() {
        for (ip, &p) in bra.exponents.iter().enumerate() {
            primitive[ip + (np * iq)] = radial(k, i, j, p, q);
        }
    }
    let nbra = bra.terms.len();
    let mut out = vec![0.0; nbra * ket.terms.len()];
    for (y, ket_terms) in ket.terms.iter().enumerate() {
        let mut half = vec![0.0; np];
        for &(iq, c) in ket_terms {
            for (h, v) in half.iter_mut().zip(&primitive[np * iq..np * (iq + 1)]) {
                *h += c * v;
            }
        }
        for (x, bra_terms) in bra.terms.iter().enumerate() {
            out[x + (nbra * y)] = bra_terms.iter().map(|&(ip, c)| c * half[ip]).sum();
        }
    }
    out
}

/// `(2K+1)² (l l' K; 0 0 0)²`, the exchange weight of `K` between momenta
/// `l` and `l2`: zero unless `l + l2 + K` is even and the three make a
/// triangle. The 3j symbol squared is
/// `(J−2l)! (J−2l')! (J−2K)! / (J+1)! (g! / ((g−l)! (g−l')! (g−K)!))²`,
/// `J = l + l' + K = 2g`.
fn exchange_weight(l: usize, l2: usize, k: usize) -> f64 {
    let big_j = l + l2 + k;
    if !big_j.is_multiple_of(2) || k < l.abs_diff(l2) || k > l + l2 {
        return 0.0;
    }
    let g = big_j / 2;
    let f = |n: usize| factorial(n as i32);
    let ratio = f(g) / (f(g - l) * f(g - l2) * f(g - k));
    let three_j = f(big_j - (2 * l)) * f(big_j - (2 * l2)) * f(big_j - (2 * k)) / f(big_j + 1)
        * ratio
        * ratio;
    ((2 * k + 1) * (2 * k + 1)) as f64 * three_j
}

/// The two-electron operator over the radial blocks: per pair of momenta
/// `(l, l')`, `G^{l l'}`, `n_l² × n_l'²` column-major, row `a + n_l b`,
/// column `c + n_l' d`, so that `J^l − K^l/2 = Σ_l' G^{l l'} vec(P^l')`.
pub(super) struct TwoElectron {
    /// Shells per momentum, `n_l`.
    n: Vec<usize>,
    /// `G^{l l'}` at `l + (lmax+1) l'`.
    g: Vec<Vec<f64>>,
}

impl TwoElectron {
    /// The operator of `shells`, grouped by momentum in their order: shell
    /// `a` of the l block is the a-th shell of momentum l.
    pub(super) fn new(shells: &[Shell]) -> Self {
        let lmax = shells.iter().map(Shell::angular_momentum).fold(0, i32::max) as usize;
        let by_l: Vec<Vec<&Shell>> = (0..=lmax)
            .map(|l| {
                shells
                    .iter()
                    .filter(|s| s.angular_momentum() as usize == l)
                    .collect()
            })
            .collect();
        let n: Vec<usize> = by_l.iter().map(Vec::len).collect();
        let same: Vec<Products> = by_l.iter().map(|b| products(b, b)).collect();
        let mut g = Vec::with_capacity(n.len() * n.len());
        for l2 in 0..=lmax {
            for l in 0..=lmax {
                let (na, nc) = (n[l], n[l2]);
                let rows = na * na;
                // Coulomb: R^0[(ab), (cd)] as it stands.
                let mut block = contracted(0, l, l2, &same[l], &same[l2]);
                // Exchange: R^K[(ac), (bd)], weighted, its −½ into (ab), (cd).
                let mixed = products(&by_l[l], &by_l[l2]);
                for k in (l.abs_diff(l2)..=l + l2).step_by(2) {
                    let w = -0.5 * exchange_weight(l, l2, k);
                    let i = (l + l2 - k) / 2;
                    let r = contracted(k, i, i, &mixed, &mixed);
                    let side = na * nc;
                    for d in 0..nc {
                        for c in 0..nc {
                            for b in 0..na {
                                for a in 0..na {
                                    block[(a + (na * b)) + (rows * (c + (nc * d)))] +=
                                        w * r[(a + (na * c)) + (side * (b + (na * d)))];
                                }
                            }
                        }
                    }
                }
                let scale = 1.0 / (2 * l + 1) as f64;
                for v in &mut block {
                    *v *= scale;
                }
                g.push(block);
            }
        }
        Self { n, g }
    }

    /// `J^l − K^l/2` of the blocks' densities `densities[l]`, `P^l`
    /// (`n_l × n_l`, the per-m density), for every l: symmetrized, since the
    /// contraction orders of `(a, b)` and `(b, a)` differ in the last bit.
    pub(super) fn apply(&self, densities: &[&[f64]]) -> Vec<Vec<f64>> {
        let blocks = self.n.len();
        (0..blocks)
            .map(|l| {
                let na = self.n[l];
                let mut out = vec![0.0; na * na];
                for (l2, density) in densities.iter().enumerate() {
                    let column_g = &self.g[l + (blocks * l2)];
                    for (column, &p) in column_g.chunks_exact(na * na).zip(*density) {
                        for (o, &x) in out.iter_mut().zip(column) {
                            *o += x * p;
                        }
                    }
                }
                for b in 0..na {
                    for a in 0..b {
                        let mean = 0.5 * (out[a + (na * b)] + out[b + (na * a)]);
                        out[a + (na * b)] = mean;
                        out[b + (na * a)] = mean;
                    }
                }
                out
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use fb_basis::{Primitive, Shell};
    use fb_core::types::Double3;

    use super::*;
    use crate::one_center::four_center;

    fn shell(l: i32, exponents: &[f64], coefficients: &[f64]) -> Shell {
        Shell::new(
            l,
            exponents
                .iter()
                .zip(coefficients)
                .map(|(&exponent, &coefficient)| Primitive {
                    exponent,
                    coefficient,
                })
                .collect(),
            Double3::default(),
        )
    }

    /// The 3j sum rule's known values: `(0 0 0)` is 1, `(1 0 1)` is 1/3 so
    /// the weight is 3, `(1 1 2)` is 2/15 so the weight is 10/3.
    #[test]
    fn exchange_weights_by_hand() {
        assert_eq!(exchange_weight(0, 0, 0), 1.0);
        assert!((exchange_weight(1, 0, 1) - 3.0).abs() < 1e-15);
        assert!((exchange_weight(1, 1, 2) - 10.0 / 3.0).abs() < 1e-15);
        assert_eq!(exchange_weight(1, 1, 1), 0.0);
        assert_eq!(exchange_weight(2, 0, 0), 0.0);
    }

    /// The radial build is the m-average of `J − K/2` over the full
    /// spherical tensor of `four_center`, on shells through f, two of an l
    /// sharing primitives and one not, and arbitrary symmetric block
    /// densities: a wrong Gaunt weight or a swapped index shows.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "miri: over 60 s interpreted (2026-12-03): an atomic SCF or an acCD contraction"
    )]
    fn is_the_m_average_of_the_dense_build() {
        let shells = vec![
            shell(0, &[9.0, 1.3, 0.2], &[0.3, 0.6, 0.2]),
            shell(1, &[4.0, 0.7], &[0.5, 0.4]),
            shell(0, &[9.0, 1.3, 0.2], &[-0.1, 0.2, 0.9]),
            shell(2, &[2.5, 0.5], &[0.7, 0.3]),
            shell(1, &[0.3], &[1.0]),
            shell(3, &[1.1], &[1.0]),
            shell(2, &[0.4], &[1.0]),
        ];
        let lmax = 3;
        let first: Vec<usize> = shells
            .iter()
            .scan(0, |at, s| {
                let here = *at;
                *at += s.function_count_sphe() as usize;
                Some(here)
            })
            .collect();
        let nao: usize = shells
            .iter()
            .map(|s| s.function_count_sphe() as usize)
            .sum();
        let ao_first: Vec<Vec<usize>> = (0..=lmax)
            .map(|l| {
                shells
                    .iter()
                    .zip(&first)
                    .filter(|(s, _)| s.angular_momentum() as usize == l)
                    .map(|(_, &f)| f)
                    .collect()
            })
            .collect();
        let value = |x: usize| ((x * 37 + 11) % 101) as f64 / 101.0 - 0.5;
        let densities: Vec<Vec<f64>> = ao_first
            .iter()
            .enumerate()
            .map(|(l, firsts)| {
                let n = firsts.len();
                let mut p = vec![0.0; n * n];
                for b in 0..n {
                    for a in 0..=b {
                        let v = value(a + 5 * b + 17 * l);
                        p[a + (n * b)] = v;
                        p[b + (n * a)] = v;
                    }
                }
                p
            })
            .collect();
        let mut full = vec![0.0; nao * nao];
        for (l, firsts) in ao_first.iter().enumerate() {
            let n = firsts.len();
            for b in 0..n {
                for a in 0..n {
                    for m in 0..(2 * l) + 1 {
                        full[(firsts[a] + m) + (nao * (firsts[b] + m))] = densities[l][a + (n * b)];
                    }
                }
            }
        }
        let eri = four_center(&shells);
        let at = |i: usize, j: usize, k: usize, l: usize| i + (nao * (j + (nao * (k + (nao * l)))));
        let views: Vec<&[f64]> = densities.iter().map(Vec::as_slice).collect();
        let radial = TwoElectron::new(&shells).apply(&views);
        for (l, firsts) in ao_first.iter().enumerate() {
            let n = firsts.len();
            for b in 0..n {
                for a in 0..n {
                    let mut expected = 0.0;
                    for m in 0..(2 * l) + 1 {
                        let (i, j) = (firsts[a] + m, firsts[b] + m);
                        for (kl, &d) in full.iter().enumerate() {
                            let (k, ll) = (kl % nao, kl / nao);
                            expected += (eri[at(i, j, k, ll)] - 0.5 * eri[at(i, k, j, ll)]) * d;
                        }
                    }
                    expected /= (2 * l + 1) as f64;
                    let got = radial[l][a + (n * b)];
                    assert!(
                        (got - expected).abs() < 1e-12 * expected.abs().max(1.0),
                        "l={l} ({a}, {b}): {got} against {expected}"
                    );
                }
            }
        }
    }
}

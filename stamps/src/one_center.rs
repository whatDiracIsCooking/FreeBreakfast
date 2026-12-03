//! `:one_center`: the Coulomb integrals of Gaussians that all sit on one
//! center, over pure spherical functions: [`four_center`] `(ab|cd)`,
//! [`three_center`] `(ab|P)` and [`two_center`] `(P|Q)`. The atomic SCF's
//! tests take the first; an acCD contraction takes the other two.
//!
//! **The functions are the tree's.** A shell's spherical function `m` is
//! `Σ_k c_k S_lm(r) e^{−α_k r²}`, `S_lm = Σ_i U_{im} x^{a_i}` the real solid
//! harmonic with the `sqrt((2l−1)!!)` scale of [`SolidHarmonics`], the
//! coefficients multiplying unnormalized monomials: what
//! [`fb_basis::spherical_transform_matrix`] makes of the Cartesian layout.
//! That scale makes `S_lm` Racah's, `∫ S_lm² dΩ = 4π/(2l+1)` over the unit
//! sphere. Each shell's functions run `m = −l..=l`, the shells in order.
//! The shells' centers are not read: every shell is taken at the one
//! center. Any momentum works; the acCD sets reach l = 10 over orbital sets
//! through h.
//!
//! **A product is one distribution.** On one center the product of two
//! primitives is `S_a S_b e^{−p r²}`, `p = α + β`: it depends on the
//! primitives only through `p`. A single function `P` is its product with
//! the constant s function `1` (exponent 0), so all three integrals are one
//! computation between two sides of such products.
//!
//! **Angular times radial, every term positive.** `S_a S_b`, of degree
//! `n = la + lb`, is `Σ_K r^{n−K} Σ_M A^K_M S_KM` over `K ≡ n` (mod 2) from
//! `|la − lb|` to `n`, `A^K_M = (2K+1)/(4π) ∮ S_a S_b S_KM dΩ`: the real
//! Gaunt coefficients, computed once per momentum pair from the monomials'
//! sphere moments. Two distributions couple only through equal `(K, M)`,
//! and the Coulomb integral of `r^{2i} S_KM e^{−p r²}` with
//! `r^{2j} S_KM e^{−q r²}` is `(−∂_p)^i (−∂_q)^j` of the pure harmonics'
//! `2π² Γ(K+½) / ((2K+1) p q (p+q)^{K+½})` (its Fourier transform), a
//! double sum of positive terms ([`radial`]). Neither the Hermite
//! alternation of a Cartesian McMurchie–Davidson sum nor its
//! Cartesian-to-spherical cancellation is left, which at l = 10 cost
//! digits past 1e-9.
//!
//! **Each primitive integral once.** Every distinct exponent sum of a
//! momentum pair is one primitive distribution, and each pair of them, bra
//! and ket, is evaluated once and only then contracted into every
//! contracted pair that holds it: the cc sets' general contractions share
//! one primitive set across all their shells of an l, and a pair of
//! primitives seen from both shells of a pair (`(i, j)` and `(j, i)`) is
//! one distribution.

use std::f64::consts::PI;

use fb_basis::{Primitive, Shell, SolidHarmonics};
use fb_core::primitives::{double_factorial_odd, factorial};

/// The constant s function `1`, the second factor of a single function's
/// distribution.
const UNIT: [Primitive; 1] = [Primitive {
    exponent: 0.0,
    coefficient: 1.0,
}];

/// The Coulomb integral of `r^{2i} S_KM e^{−p r²}` with
/// `r^{2j} S_KM e^{−q r²}`, Racah's `S_KM` (zero between different
/// `(K, M)`).
///
/// `(−∂_p)^i (−∂_q)^j F`, `F = 2π² Γ(K+½) / ((2K+1) p q (p+q)^s)`,
/// `s = K + ½`: by Leibniz, `Σ_{a ≤ i} Σ_{b ≤ j} i!/(i−a)! j!/(j−b)!
/// (s)_{i−a+j−b} p^{−1−a} q^{−1−b} (p+q)^{−s−(i−a)−(j−b)}` times the
/// constant, `(s)_k` the rising factorial. At `K = i = j = 0` it is the
/// s-type `2π^{5/2} / (p q √(p+q))`.
pub(crate) fn radial(k: usize, i: usize, j: usize, p: f64, q: f64) -> f64 {
    let s = k as f64 + 0.5;
    let rising = |n: usize| (0..n).map(|t| s + t as f64).product::<f64>();
    let sum_pq = p + q;
    let mut sum = 0.0;
    for a in 0..=i {
        for b in 0..=j {
            let (da, db) = (i - a, j - b);
            sum += (factorial(i as i32) / factorial(da as i32))
                * (factorial(j as i32) / factorial(db as i32))
                * rising(da + db)
                * p.powi(-1 - a as i32)
                * q.powi(-1 - b as i32)
                * sum_pq.powf(-s - (da + db) as f64);
        }
    }
    // 2π² Γ(K+½), Γ(K+½) = (2K−1)!! √π / 2^K.
    let constant = 2.0 * PI.powf(2.5) * double_factorial_odd(2 * k as i32 - 1)
        / (2.0_f64.powi(k as i32) * (2 * k + 1) as f64);
    constant * sum
}

/// One side's contracted product: the factors' momenta and first spherical
/// functions, and its primitive products as (index of the exponent sum in
/// its class's `exponents`, the summed coefficient products).
struct Distribution {
    l: [usize; 2],
    first: [usize; 2],
    terms: Vec<(usize, f64)>,
}

/// The distributions of one momentum pair, the distinct exponent sums their
/// primitive products run over, ascending, and per K the Gaunt matrix
/// `A^K`: `(2la+1)(2lb+1) × (2K+1)`, column-major, row `ma + (2la+1) mb`
/// (empty at a K the pair does not reach).
struct Class {
    l: [usize; 2],
    exponents: Vec<f64>,
    gaunt: Vec<Vec<f64>>,
    members: Vec<Distribution>,
}

/// `A^K` of every K of the momentum pair `l` ([`Class`]'s `gaunt`).
///
/// `(2K+1)/(4π) ∮ S_a S_b S_KM dΩ` over the three harmonics' monomials,
/// `∮ x^a y^b z^c dΩ = 4π (a−1)!! (b−1)!! (c−1)!! / (a+b+c+1)!!` with every
/// power even. A product with s is the harmonic itself, `A^{la} = 1`,
/// exactly.
fn gaunt(l: [usize; 2]) -> Vec<Vec<f64>> {
    let (ha, hb) = (
        SolidHarmonics::new(l[0] as i32),
        SolidHarmonics::new(l[1] as i32),
    );
    let nab = ha.nsph() * hb.nsph();
    let mut out = vec![Vec::new(); l[0] + l[1] + 1];
    for k in (l[0].abs_diff(l[1])..=l[0] + l[1]).step_by(2) {
        let hk = SolidHarmonics::new(k as i32);
        let mut a = vec![0.0; nab * hk.nsph()];
        if l[1] == 0 {
            for m in 0..hk.nsph() {
                a[m + (nab * m)] = 1.0;
            }
        } else {
            let degree = l[0] + l[1] + k;
            for mk in 0..hk.nsph() {
                for mb in 0..hb.nsph() {
                    for ma in 0..ha.nsph() {
                        let mut sum = 0.0;
                        for ta in ha.column(ma) {
                            for tb in hb.column(mb) {
                                for tk in hk.column(mk) {
                                    let x = ta.t + tb.t + tk.t;
                                    let y = ta.u + tb.u + tk.u;
                                    let z = degree - x - y;
                                    if !x.is_multiple_of(2)
                                        || !y.is_multiple_of(2)
                                        || !z.is_multiple_of(2)
                                    {
                                        continue;
                                    }
                                    sum += ta.c
                                        * tb.c
                                        * tk.c
                                        * (double_factorial_odd(x as i32 - 1)
                                            * double_factorial_odd(y as i32 - 1)
                                            * double_factorial_odd(z as i32 - 1)
                                            / double_factorial_odd(degree as i32 + 1));
                                }
                            }
                        }
                        a[(ma + (ha.nsph() * mb)) + (nab * mk)] = (2 * k + 1) as f64 * sum;
                    }
                }
            }
        }
        out[k] = a;
    }
    out
}

/// The classes of `products`, each a pair of factors `(l, primitives,
/// first spherical function)`, in order of each class's first member.
fn classes(products: &[[(usize, &[Primitive], usize); 2]]) -> Vec<Class> {
    let mut out: Vec<Class> = Vec::new();
    let mut raw: Vec<Vec<Vec<(f64, f64)>>> = Vec::new();
    for [a, b] in products {
        let l = [a.0, b.0];
        let at = if let Some(at) = out.iter().position(|c| c.l == l) {
            at
        } else {
            out.push(Class {
                l,
                exponents: Vec::new(),
                gaunt: gaunt(l),
                members: Vec::new(),
            });
            raw.push(Vec::new());
            out.len() - 1
        };
        let mut terms: Vec<(f64, f64)> = Vec::new();
        for pa in a.1 {
            for pb in b.1 {
                terms.push((pa.exponent + pb.exponent, pa.coefficient * pb.coefficient));
            }
        }
        terms.sort_by(|x, y| x.0.total_cmp(&y.0));
        out[at].exponents.extend(terms.iter().map(|t| t.0));
        out[at].members.push(Distribution {
            l,
            first: [a.2, b.2],
            terms: Vec::new(),
        });
        raw[at].push(terms);
    }
    for (class, raw) in out.iter_mut().zip(raw) {
        class.exponents.sort_by(f64::total_cmp);
        class.exponents.dedup();
        for (member, terms) in class.members.iter_mut().zip(raw) {
            // Equal sums are one distribution: their coefficients add, in
            // the sorted order.
            for (p, c) in terms {
                let index = class
                    .exponents
                    .binary_search_by(|e| e.total_cmp(&p))
                    .unwrap_or_else(|_| unreachable!("every sum is in its class"));
                match member.terms.last_mut() {
                    Some(last) if last.0 == index => last.1 += c,
                    _ => member.terms.push((index, c)),
                }
            }
        }
    }
    out
}

/// Every contracted `(X|Y)`, X of `bra`'s distributions and Y of `ket`'s,
/// handed to `emit` as an `nab × ncd` column-major block. With `symmetric`
/// (`bra` and `ket` the same classes) each unordered pair once: a later
/// class's members against an earlier's, and within a class `X ≥ Y`.
///
/// Per class pair, the angular factor `C^K = A^K_bra (A^K_ket)ᵀ` of each
/// shared K once; per pair of exponent sums the primitive block
/// `Σ_K radial_K(p, q) C^K` once; then contracted, the ket's terms into each
/// bra exponent sum, then the bra's.
fn coulomb(
    bra: &[Class],
    ket: &[Class],
    symmetric: bool,
    mut emit: impl FnMut(&Distribution, &Distribution, &[f64]),
) {
    for (ia, a) in bra.iter().enumerate() {
        let np = a.exponents.len();
        let (na, nbra) = (a.l[0] + a.l[1], (2 * a.l[0] + 1) * (2 * a.l[1] + 1));
        for (ib, b) in ket.iter().enumerate() {
            if symmetric && ib > ia {
                break;
            }
            let (nb, nket) = (b.l[0] + b.l[1], (2 * b.l[0] + 1) * (2 * b.l[1] + 1));
            let size = nbra * nket;
            let mut angular: Vec<(usize, Vec<f64>)> = Vec::new();
            for k in 0..=na.min(nb) {
                let (ga, gb) = (&a.gaunt[k], &b.gaunt[k]);
                if ga.is_empty() || gb.is_empty() {
                    continue;
                }
                let mut c = vec![0.0; size];
                for m in 0..(2 * k) + 1 {
                    for cd in 0..nket {
                        let w = gb[cd + (nket * m)];
                        if w == 0.0 {
                            continue;
                        }
                        for ab in 0..nbra {
                            c[ab + (nbra * cd)] += ga[ab + (nbra * m)] * w;
                        }
                    }
                }
                angular.push((k, c));
            }
            // primitive[(ip + np iq) size ..]: bra exponent sum ip, ket iq.
            let mut primitive = vec![0.0; np * b.exponents.len() * size];
            for (iq, &q) in b.exponents.iter().enumerate() {
                for (ip, &p) in a.exponents.iter().enumerate() {
                    let at = (ip + (np * iq)) * size;
                    for (k, c) in &angular {
                        let r = radial(*k, (na - k) / 2, (nb - k) / 2, p, q);
                        for (o, v) in primitive[at..at + size].iter_mut().zip(c) {
                            *o += r * v;
                        }
                    }
                }
            }
            for (y_at, y) in b.members.iter().enumerate() {
                let mut half = vec![0.0; np * size];
                for &(iq, c) in &y.terms {
                    let column = &primitive[iq * np * size..(iq + 1) * np * size];
                    for (h, v) in half.iter_mut().zip(column) {
                        *h += c * v;
                    }
                }
                let skip = if symmetric && ia == ib { y_at } else { 0 };
                for x in &a.members[skip..] {
                    let mut block = vec![0.0; size];
                    for &(ip, c) in &x.terms {
                        for (o, v) in block.iter_mut().zip(&half[ip * size..(ip + 1) * size]) {
                            *o += c * v;
                        }
                    }
                    emit(x, y, &block);
                }
            }
        }
    }
}

/// Each shell's first spherical function, and the count after the last.
fn firsts(shells: &[Shell]) -> (Vec<usize>, usize) {
    let mut at = 0;
    let first = shells
        .iter()
        .map(|s| {
            let here = at;
            at += s.function_count_sphe() as usize;
            here
        })
        .collect();
    (first, at)
}

/// Every pair of `shells` with `a ≥ b`, as products.
fn shell_pairs<'a>(
    shells: &'a [Shell],
    first: &[usize],
) -> Vec<[(usize, &'a [Primitive], usize); 2]> {
    let mut out = Vec::new();
    for (a, sa) in shells.iter().enumerate() {
        for (b, sb) in shells[..=a].iter().enumerate() {
            out.push([
                (sa.angular_momentum() as usize, sa.primitives(), first[a]),
                (sb.angular_momentum() as usize, sb.primitives(), first[b]),
            ]);
        }
    }
    out
}

/// Each of `shells` as the product with `1`.
fn singles<'a>(shells: &'a [Shell], first: &[usize]) -> Vec<[(usize, &'a [Primitive], usize); 2]> {
    shells
        .iter()
        .zip(first)
        .map(|(s, &f)| {
            [
                (s.angular_momentum() as usize, s.primitives(), f),
                (0, &UNIT[..], 0),
            ]
        })
        .collect()
}

/// `(ab|cd)` over `shells`' spherical functions, every shell on one
/// center: `n⁴` values, `(ab|cd)` at `a + n(b + n(c + n d))`.
///
/// Each canonical block, pair `(sa ≥ sb)` against pair `(sc ≥ sd)` once, is
/// written to all eight of `(ab|cd) = (ba|cd) = (ab|dc) = (ba|dc) = (cd|ab)
/// = (dc|ab) = (cd|ba) = (dc|ba)`, so the tensor is exactly symmetric.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the atomic SCF builds its Fock matrix from radial integrals (#2139); the tests hold that build to this tensor"
    )
)]
pub(crate) fn four_center(shells: &[Shell]) -> Vec<f64> {
    let (first, n) = firsts(shells);
    let pairs = classes(&shell_pairs(shells, &first));
    let mut eri = vec![0.0; n * n * n * n];
    let at = |a: usize, b: usize, c: usize, d: usize| a + (n * (b + (n * (c + (n * d)))));
    coulomb(&pairs, &pairs, true, |x, y, block| {
        let len = [x.l, y.l].map(|l| l.map(|l| (2 * l) + 1));
        let mut v = block.iter();
        for l in 0..len[1][1] {
            for k in 0..len[1][0] {
                for j in 0..len[0][1] {
                    for i in 0..len[0][0] {
                        let value = *v.next().unwrap_or_else(|| unreachable!("a full block"));
                        let (a, b, c, d) = (
                            x.first[0] + i,
                            x.first[1] + j,
                            y.first[0] + k,
                            y.first[1] + l,
                        );
                        eri[at(a, b, c, d)] = value;
                        eri[at(b, a, c, d)] = value;
                        eri[at(a, b, d, c)] = value;
                        eri[at(b, a, d, c)] = value;
                        eri[at(c, d, a, b)] = value;
                        eri[at(d, c, a, b)] = value;
                        eri[at(c, d, b, a)] = value;
                        eri[at(d, c, b, a)] = value;
                    }
                }
            }
        }
    });
    eri
}

/// `(ab|P)` over `orbital`'s spherical functions and `aux`'s, every shell
/// on one center: `n² naux` values, `(ab|P)` at `a + n(b + n P)`, exactly
/// symmetric in `a` and `b`.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "the acCD contraction (#2140) takes it")
)]
pub(crate) fn three_center(orbital: &[Shell], aux: &[Shell]) -> Vec<f64> {
    let (first, n) = firsts(orbital);
    let (aux_first, naux) = firsts(aux);
    let pairs = classes(&shell_pairs(orbital, &first));
    let fitting = classes(&singles(aux, &aux_first));
    let mut out = vec![0.0; n * n * naux];
    coulomb(&pairs, &fitting, false, |x, y, block| {
        let (na, nb) = ((2 * x.l[0]) + 1, (2 * x.l[1]) + 1);
        for k in 0..(2 * y.l[0]) + 1 {
            for j in 0..nb {
                for i in 0..na {
                    let value = block[i + (na * (j + (nb * k)))];
                    let (a, b, p) = (x.first[0] + i, x.first[1] + j, y.first[0] + k);
                    out[a + (n * (b + (n * p)))] = value;
                    out[b + (n * (a + (n * p)))] = value;
                }
            }
        }
    });
    out
}

/// `(P|Q)` over `aux`'s spherical functions, every shell on one center:
/// `naux²` values, `(P|Q)` at `P + naux Q`, exactly symmetric.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "the acCD contraction (#2140) takes it")
)]
pub(crate) fn two_center(aux: &[Shell]) -> Vec<f64> {
    let (first, n) = firsts(aux);
    let fitting = classes(&singles(aux, &first));
    let mut out = vec![0.0; n * n];
    coulomb(&fitting, &fitting, true, |x, y, block| {
        let na = (2 * x.l[0]) + 1;
        for j in 0..(2 * y.l[0]) + 1 {
            for i in 0..na {
                let (p, q) = (x.first[0] + i, y.first[0] + j);
                out[p + (n * q)] = block[i + (na * j)];
                out[q + (n * p)] = block[i + (na * j)];
            }
        }
    });
    out
}

#[cfg(test)]
mod tests;

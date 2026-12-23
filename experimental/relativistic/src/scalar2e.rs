//! The one-centre spin-free small-component two-electron integrals of an
//! atom, and their J and K contractions with a density: the three classes
//! a spin-free Dirac–Coulomb Fock over the modified small component
//! `σ·p χ` takes. `notes/scalar2e.md` is the account.
//!
//! **The classes**, chemists' notation, over the atom's functions:
//!
//! ```text
//! (SS|LL)_μνλσ = (∇μ·∇ν | λσ)
//! (SS|SS)_μνλσ = (∇μ·∇ν | ∇λ·∇σ)
//! (SL|SL)_μνλσ = Σ_a (∂ₐμ ν | ∂ₐλ σ)
//! ```
//!
//! the traces of libcint's `int2e_ipvip1`, `int2e_ipvip1ipvip2` and
//! `int2e_ip1ip2`. `(SS|LL)` is symmetric in `μν` and in `λσ`, `(SS|SS)`
//! in those and under pair exchange, `(SL|SL)` under pair exchange only:
//! the dot product of `(SL|SL)` joins the two electrons, which is the
//! exchange of the Coulomb Fock's `(SS|LL)`.
//!
//! **One centre, so angular times radial**, as in [`crate::so2e`]. The
//! gradient of a primitive `S_a e^{−α r²}` (Racah's solid harmonic of
//! [`SolidHarmonics`]) is `(∇S_a − 2α r S_a) e^{−α r²}`, and since
//! `r·∇S_a = l_a S_a`,
//!
//! ```text
//! ∇a·∇b = [∇S_a·∇S_b − 2(l_a β + l_b α) S_a S_b + 4αβ r² S_a S_b] e^{−(α+β) r²}
//! ∂ₐa b = [∂ₐS_a S_b − 2α x_a S_a S_b] e^{−(α+β) r²}
//! ```
//!
//! homogeneous polynomials (of degree `l_a + l_b − 2`, `l_a + l_b`,
//! `l_a + l_b + 2`; and `l_a + l_b ∓ 1`) with exponent weights. Each is
//! projected onto `r^{d−K} S_KM` by its sphere moments, and bra and ket
//! meet only at equal `(K, M)` through the closed-form radial Coulomb
//! integral (`radial`, `fb_stamps::one_center`'s).
//!
//! **The cost.** Per momentum quartet and class, each primitive radial
//! factor over each l's distinct exponents is evaluated once per (bra term,
//! ket term, K), contracted index by index into the shells, and multiplied
//! into the angular factor `Σ_channel Σ_M B C` formed once per quartet.
//! Quartets of odd total parity are zero and skipped; quartets are rayon
//! tasks. [`contract`] folds each quartet's block into J and K as it is
//! made, so no `n⁴` array is held; [`one_center`] keeps the arrays.

use std::f64::consts::PI;

use contracts::debug_requires;
use fb_basis::{Shell, SolidHarmonics};
use fb_core::eq;
use fb_core::primitives::{double_factorial_odd, factorial};
use rayon::prelude::*;

/// One of the three integral classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// `(∇μ·∇ν | λσ)`.
    SsLl,
    /// `(∇μ·∇ν | ∇λ·∇σ)`.
    SsSs,
    /// `Σ_a (∂ₐμ ν | ∂ₐλ σ)`.
    SlSl,
}

impl Class {
    /// Every class, in the order [`Scalar2e::g`] and [`contract`] keep.
    pub const ALL: [Class; 3] = [Class::SsLl, Class::SsSs, Class::SlSl];

    /// `ss_ll`, `ss_ss` or `sl_sl`.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Class::SsLl => "ss_ll",
            Class::SsSs => "ss_ss",
            Class::SlSl => "sl_sl",
        }
    }

    /// Its bra's and its ket's form.
    fn sides(self) -> [Side; 2] {
        match self {
            Class::SsLl => [Side::Dot, Side::Plain],
            Class::SsSs => [Side::Dot, Side::Dot],
            Class::SlSl => [Side::First, Side::First],
        }
    }
}

/// The three classes over `n` functions, each `n⁴`, `(μν|λσ)` at
/// `μ + n(ν + n(λ + nσ))`, in [`Class::ALL`]'s order.
#[derive(Clone, Debug)]
pub struct Scalar2e {
    /// The function count.
    pub n: usize,
    /// `(SS|LL)`, `(SS|SS)`, `(SL|SL)`.
    pub g: [Vec<f64>; 3],
}

impl Scalar2e {
    /// `(μν|λσ)` of `class`.
    #[must_use]
    pub fn get(&self, class: Class, mu: usize, nu: usize, lambda: usize, sigma: usize) -> f64 {
        let n = self.n;
        self.g[class as usize][mu + (n * (nu + (n * (lambda + (n * sigma)))))]
    }
}

/// One class's contractions with a density `D`, each `n × n` column-major:
///
/// ```text
/// J_μν     = Σ_λσ G_μνλσ D_λσ
/// J^bra_λσ = Σ_μν D_μν G_μνλσ
/// K_μσ     = Σ_νλ G_μνλσ D_νλ
/// ```
///
/// `J^bra` is `J` for the two classes symmetric under pair exchange; the
/// other exchange, `Σ_μσ D_μσ G_μνλσ`, is `K` at `Dᵀ`, transposed.
#[derive(Clone, Debug)]
pub struct Coulomb {
    /// `J`.
    pub j: Vec<f64>,
    /// `J^bra`.
    pub j_bra: Vec<f64>,
    /// `K`.
    pub k: Vec<f64>,
}

impl Coulomb {
    fn zero(n: usize) -> Coulomb {
        Coulomb {
            j: vec![0.0; n * n],
            j_bra: vec![0.0; n * n],
            k: vec![0.0; n * n],
        }
    }

    fn add(mut self, other: &Coulomb) -> Coulomb {
        for (a, b) in [
            (&mut self.j, &other.j),
            (&mut self.j_bra, &other.j_bra),
            (&mut self.k, &other.k),
        ] {
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
        }
        self
    }
}

fn function_count(shells: &[Shell]) -> usize {
    shells
        .iter()
        .map(|s| s.function_count_sphe() as usize)
        .sum()
}

/// Every nonzero momentum quartet of every class.
fn quartets(groups: &[Momentum]) -> Vec<(Class, [&Momentum; 4])> {
    let mut out = Vec::new();
    for class in Class::ALL {
        for a in groups {
            for b in groups {
                for c in groups {
                    for e in groups {
                        // At odd total parity every sphere moment vanishes.
                        if (a.l + b.l + c.l + e.l).is_multiple_of(2) {
                            out.push((class, [a, b, c, e]));
                        }
                    }
                }
            }
        }
    }
    out
}

/// Every element of a quartet's block with its four function indices.
fn for_each(block: &[f64], [a, b, c, e]: [&Momentum; 4], mut f: impl FnMut([usize; 4], f64)) {
    let w = [a, b, c, e].map(|m| 2 * m.l + 1);
    let mut values = block.iter();
    for &fe in &e.firsts {
        for &fc in &c.firsts {
            for &fb in &b.firsts {
                for &fa in &a.firsts {
                    for me in 0..w[3] {
                        for mc in 0..w[2] {
                            for mb in 0..w[1] {
                                for ma in 0..w[0] {
                                    let v = *values
                                        .next()
                                        .unwrap_or_else(|| unreachable!("a full block"));
                                    f([fa + ma, fb + mb, fc + mc, fe + me], v);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The three classes over `shells`' spherical functions (the tree's order:
/// the shells in order, each `m = −l..=l`), every shell taken at one
/// centre. Three `n⁴` arrays: [`contract`] is the form that holds none.
#[must_use]
#[debug_requires(
    shells.windows(2).all(|w| w[0].center() == w[1].center()),
    "every shell sits on one centre"
)]
pub fn one_center(shells: &[Shell]) -> Scalar2e {
    let n = function_count(shells);
    let groups = Momentum::groups(shells);
    let quartets = quartets(&groups);
    let blocks: Vec<_> = quartets
        .par_iter()
        .map(|(class, q)| quartet(*class, *q))
        .collect();
    let mut g = [
        vec![0.0; n.pow(4)],
        vec![0.0; n.pow(4)],
        vec![0.0; n.pow(4)],
    ];
    for ((class, q), block) in quartets.iter().zip(blocks) {
        let out = &mut g[*class as usize];
        for_each(&block, *q, |[m, v, l, s], x| {
            out[m + (n * (v + (n * (l + (n * s)))))] = x;
        });
    }
    Scalar2e { n, g }
}

/// Each class's [`Coulomb`] at the column-major `n × n` density `d` (any
/// `d`), in [`Class::ALL`]'s order, over `shells` as [`one_center`] takes
/// them; each momentum quartet's block is folded in as it is made, so the
/// memory is a block and `9 n²` per task.
#[must_use]
#[debug_requires(
    shells.windows(2).all(|w| w[0].center() == w[1].center()),
    "every shell sits on one centre"
)]
#[debug_requires(eq!(d.len(), function_count(shells).pow(2)), "d is n × n")]
pub fn contract(shells: &[Shell], d: &[f64]) -> [Coulomb; 3] {
    let n = function_count(shells);
    let groups = Momentum::groups(shells);
    let zero = || [Coulomb::zero(n), Coulomb::zero(n), Coulomb::zero(n)];
    quartets(&groups)
        .par_iter()
        .fold(zero, |mut acc, (class, q)| {
            let block = quartet(*class, *q);
            let out = &mut acc[*class as usize];
            for_each(&block, *q, |[m, v, l, s], x| {
                out.j[m + (n * v)] += x * d[l + (n * s)];
                out.j_bra[l + (n * s)] += d[m + (n * v)] * x;
                out.k[m + (n * s)] += x * d[v + (n * l)];
            });
            acc
        })
        .reduce(zero, |[a0, a1, a2], [b0, b1, b2]| {
            [a0.add(&b0), a1.add(&b1), a2.add(&b2)]
        })
}

/// Every shell of one angular momentum: its distinct exponents, and the
/// contraction matrix over them (`so2e`'s, which is private there).
struct Momentum {
    l: usize,
    exponents: Vec<f64>,
    /// `shells × exponents`, row-major: shell `s`'s coefficient of
    /// exponent `e` at `e + exponents.len() s`.
    coefficients: Vec<f64>,
    /// Each shell's first function.
    firsts: Vec<usize>,
}

impl Momentum {
    fn groups(shells: &[Shell]) -> Vec<Momentum> {
        let mut out: Vec<Momentum> = Vec::new();
        let mut at = 0;
        let mut members: Vec<Vec<&Shell>> = Vec::new();
        for shell in shells {
            let l = shell.angular_momentum() as usize;
            let index = if let Some(i) = out.iter().position(|m| m.l == l) {
                i
            } else {
                out.push(Momentum {
                    l,
                    exponents: Vec::new(),
                    coefficients: Vec::new(),
                    firsts: Vec::new(),
                });
                members.push(Vec::new());
                out.len() - 1
            };
            out[index].firsts.push(at);
            members[index].push(shell);
            at += shell.function_count_sphe() as usize;
        }
        for (m, shells) in out.iter_mut().zip(members) {
            m.exponents = shells
                .iter()
                .flat_map(|s| s.primitives().iter().map(|p| p.exponent))
                .collect();
            m.exponents.sort_by(f64::total_cmp);
            m.exponents.dedup();
            let ne = m.exponents.len();
            m.coefficients = vec![0.0; ne * shells.len()];
            for (s, shell) in shells.iter().enumerate() {
                for p in shell.primitives() {
                    let e = m
                        .exponents
                        .binary_search_by(|x| x.total_cmp(&p.exponent))
                        .unwrap_or_else(|_| unreachable!("every exponent is listed"));
                    m.coefficients[e + (ne * s)] += p.coefficient;
                }
            }
        }
        out
    }

    fn nshells(&self) -> usize {
        self.firsts.len()
    }
}

/// A homogeneous polynomial of degree `d`: the coefficient of
/// `x^a y^b z^{d−a−b}` at `a (d+1) + b` (`so2e`'s).
#[derive(Clone)]
struct Poly {
    d: usize,
    c: Vec<f64>,
}

impl Poly {
    fn zero(d: usize) -> Poly {
        Poly {
            d,
            c: vec![0.0; (d + 1) * (d + 1)],
        }
    }

    fn at(&self, a: usize, b: usize) -> usize {
        (a * (self.d + 1)) + b
    }

    /// Every `(a, b, coefficient)` with a nonzero coefficient.
    fn terms(&self) -> impl Iterator<Item = (usize, usize, f64)> + '_ {
        (0..=self.d).flat_map(move |a| {
            (0..=self.d - a).filter_map(move |b| {
                let c = self.c[self.at(a, b)];
                (c != 0.0).then_some((a, b, c))
            })
        })
    }

    /// `S_lm`, `m` the harmonic's place `0..2l+1`.
    fn harmonic(h: &SolidHarmonics, l: usize, m: usize) -> Poly {
        let mut p = Poly::zero(l);
        for t in h.column(m) {
            let i = p.at(t.t, t.u);
            p.c[i] += t.c;
        }
        p
    }

    /// `∂_i` (`i = 0, 1, 2` for x, y, z) of a nonconstant polynomial.
    fn derivative(&self, i: usize) -> Poly {
        let mut out = Poly::zero(self.d - 1);
        for (a, b, c) in self.terms() {
            let z = self.d - a - b;
            let (power, a, b) = match i {
                0 => (a, a.wrapping_sub(1), b),
                1 => (b, a, b.wrapping_sub(1)),
                _ => (z, a, b),
            };
            if power == 0 {
                continue;
            }
            let at = out.at(a, b);
            out.c[at] += power as f64 * c;
        }
        out
    }

    /// `x_i` times this.
    fn times_coordinate(&self, i: usize) -> Poly {
        let mut out = Poly::zero(self.d + 1);
        for (a, b, c) in self.terms() {
            let (a, b) = match i {
                0 => (a + 1, b),
                1 => (a, b + 1),
                _ => (a, b),
            };
            let at = out.at(a, b);
            out.c[at] += c;
        }
        out
    }

    fn product(&self, other: &Poly) -> Poly {
        let mut out = Poly::zero(self.d + other.d);
        for (a, b, c) in self.terms() {
            for (a2, b2, c2) in other.terms() {
                let at = out.at(a + a2, b + b2);
                out.c[at] += c * c2;
            }
        }
        out
    }

    /// `self += other`, same degree.
    fn add(&mut self, other: &Poly) {
        for (o, v) in self.c.iter_mut().zip(&other.c) {
            *o += v;
        }
    }

    /// The coefficients `B_M`, `M = 0..2K+1`, of `r^{d−K} S_KM` in this:
    /// `(2K+1)/(4π) ∮ P S_KM dΩ`, with `∮ x^a y^b z^c dΩ =
    /// 4π (a−1)!! (b−1)!! (c−1)!! / (a+b+c+1)!!`, every power even.
    fn project(&self, k: usize, h: &SolidHarmonics) -> Vec<f64> {
        let degree = self.d + k;
        (0..(2 * k) + 1)
            .map(|m| {
                let mut sum = 0.0;
                for (a, b, c) in self.terms() {
                    for t in h.column(m) {
                        let x = a + t.t;
                        let y = b + t.u;
                        let z = degree - x - y;
                        if x % 2 == 1 || y % 2 == 1 || z % 2 == 1 {
                            continue;
                        }
                        sum += c
                            * t.c
                            * (double_factorial_odd(x as i32 - 1)
                                * double_factorial_odd(y as i32 - 1)
                                * double_factorial_odd(z as i32 - 1)
                                / double_factorial_odd(degree as i32 + 1));
                    }
                }
                (2 * k + 1) as f64 * sum
            })
            .collect()
    }
}

/// The Coulomb integral of `r^{2i} S_KM e^{−p r²}` with
/// `r^{2j} S_KM e^{−q r²}`, Racah's `S_KM`: `(−∂_p)^i (−∂_q)^j` of
/// `2π² Γ(K+½) / ((2K+1) p q (p+q)^{K+½})`, by Leibniz a double sum of
/// positive terms. `fb_stamps::one_center`'s, copied: that one is
/// crate-private.
fn radial(k: usize, i: usize, j: usize, p: f64, q: f64) -> f64 {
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
    let constant = 2.0 * PI.powf(2.5) * double_factorial_odd(2 * k as i32 - 1)
        / (2.0_f64.powi(k as i32) * (2 * k + 1) as f64);
    constant * sum
}

/// The form of one side of a class: a gradient dot product of its pair
/// (`∇a·∇b`), the plain pair (`ab`), or one gradient on its first function
/// with a free Cartesian index (`∂ₐa b`), which the other side's shares.
#[derive(Clone, Copy)]
enum Side {
    Dot,
    Plain,
    First,
}

impl Side {
    /// The terms' polynomial degrees at momenta `l`, `None` for an absent
    /// term (a gradient of an s harmonic, or a zero weight).
    fn degrees(self, [la, lb]: [usize; 2]) -> Vec<Option<usize>> {
        let n = la + lb;
        match self {
            Side::Dot => vec![
                (la >= 1 && lb >= 1).then(|| n - 2),
                (n >= 1).then_some(n),
                Some(n + 2),
            ],
            Side::Plain => vec![Some(n)],
            Side::First => vec![(la >= 1).then(|| n - 1), Some(n + 1)],
        }
    }

    /// Term `t`'s exponent weight at primitives `α`, `β` of momenta `l`.
    fn weight(self, t: usize, [la, lb]: [usize; 2], alpha: f64, beta: f64) -> f64 {
        match (self, t) {
            (Side::Dot, 1) => -2.0 * ((la as f64 * beta) + (lb as f64 * alpha)),
            (Side::Dot, 2) => 4.0 * alpha * beta,
            (Side::First, 1) => -2.0 * alpha,
            _ => 1.0,
        }
    }

    /// Term `t`'s polynomial per channel (one, or `x, y, z` for
    /// [`Side::First`]) at harmonics `sa`, `sb`.
    fn polys(self, t: usize, sa: &Poly, sb: &Poly) -> Vec<Poly> {
        let ab = || sa.product(sb);
        match (self, t) {
            (Side::Dot, 0) => {
                let mut sum = sa.derivative(0).product(&sb.derivative(0));
                for i in 1..3 {
                    sum.add(&sa.derivative(i).product(&sb.derivative(i)));
                }
                vec![sum]
            }
            (Side::Dot, 2) => {
                let ab = ab();
                let mut sum = ab.times_coordinate(0).times_coordinate(0);
                for i in 1..3 {
                    sum.add(&ab.times_coordinate(i).times_coordinate(i));
                }
                vec![sum]
            }
            (Side::First, 0) => (0..3).map(|i| sa.derivative(i).product(sb)).collect(),
            (Side::First, _) => {
                let ab = ab();
                (0..3).map(|i| ab.times_coordinate(i)).collect()
            }
            _ => vec![ab()],
        }
    }

    /// Per term (`None` if absent), per K, the projections of every pair
    /// of harmonics: `(2la+1)(2lb+1) × channels × (2K+1)`, at
    /// `ab + nab (channel + channels M)` (empty at a K of the wrong
    /// parity or past the degree, or past `k_max`).
    fn projections(
        self,
        l: [usize; 2],
        k_max: usize,
        h: &[SolidHarmonics],
    ) -> Vec<Option<Vec<Vec<f64>>>> {
        let w = l.map(|l| 2 * l + 1);
        let nab = w[0] * w[1];
        let pairs: Vec<(Poly, Poly)> = (0..nab)
            .map(|ab| {
                (
                    Poly::harmonic(&h[l[0]], l[0], ab % w[0]),
                    Poly::harmonic(&h[l[1]], l[1], ab / w[0]),
                )
            })
            .collect();
        self.degrees(l)
            .into_iter()
            .enumerate()
            .map(|(t, degree)| {
                let degree = degree?;
                let polys: Vec<Vec<Poly>> =
                    pairs.iter().map(|(sa, sb)| self.polys(t, sa, sb)).collect();
                let channels = polys[0].len();
                let mut per_k = vec![Vec::new(); k_max + 1];
                for (kk, slot) in per_k.iter_mut().enumerate() {
                    if kk > degree || (degree - kk) % 2 == 1 {
                        continue;
                    }
                    let mut b = vec![0.0; nab * channels * (2 * kk + 1)];
                    for (ab, p) in polys.iter().enumerate() {
                        for (ch, poly) in p.iter().enumerate() {
                            for (m, v) in poly.project(kk, &h[kk]).into_iter().enumerate() {
                                b[ab + (nab * (ch + (channels * m)))] = v;
                            }
                        }
                    }
                    *slot = b;
                }
                Some(per_k)
            })
            .collect()
    }
}

/// One class's momentum quartet block, ready for [`for_each`]: per
/// contracted shell quartet (`a` fastest), the
/// `(2la+1)(2lb+1)(2lc+1)(2ld+1)` values, `ma` fastest.
fn quartet(class: Class, [a, b, c, e]: [&Momentum; 4]) -> Vec<f64> {
    let [bra_side, ket_side] = class.sides();
    let (lab, lcd) = ([a.l, b.l], [c.l, e.l]);
    let w = [a.l, b.l, c.l, e.l].map(|l| 2 * l + 1);
    let (nab, ncd) = (w[0] * w[1], w[2] * w[3]);
    let channels = if matches!(bra_side, Side::First) {
        3
    } else {
        1
    };
    let bra_degrees = bra_side.degrees(lab);
    let ket_degrees = ket_side.degrees(lcd);
    let top = |d: &[Option<usize>]| d.iter().flatten().copied().max().unwrap_or(0);
    let k_max = top(&bra_degrees).min(top(&ket_degrees));
    let h: Vec<SolidHarmonics> = (0..=k_max.max(a.l).max(b.l).max(c.l).max(e.l))
        .map(|k| SolidHarmonics::new(k as i32))
        .collect();
    let bra = bra_side.projections(lab, k_max, &h);
    let ket = ket_side.projections(lcd, k_max, &h);

    let ne = [a, b, c, e].map(|m| m.exponents.len());
    let ns = [a, b, c, e].map(Momentum::nshells);
    let nshell_quartets = ns.iter().product::<usize>();
    let mut out = vec![0.0; nshell_quartets * nab * ncd];
    for (t, bt) in bra.iter().enumerate() {
        let Some(bt) = bt else { continue };
        for (u, ku) in ket.iter().enumerate() {
            let Some(ku) = ku else { continue };
            let (db, dk) = (bra_degrees[t].unwrap_or(0), ket_degrees[u].unwrap_or(0));
            for kk in 0..=k_max {
                let (bk, ck) = (&bt[kk], &ku[kk]);
                if bk.is_empty() || ck.is_empty() {
                    continue;
                }
                // The angular factor G[ab + nab cd] = Σ_channel Σ_M B C.
                let mut g = vec![0.0; nab * ncd];
                let mut any = false;
                for m in 0..(2 * kk) + 1 {
                    for ch in 0..channels {
                        let at_b = nab * (ch + (channels * m));
                        let at_c = ncd * (ch + (channels * m));
                        for cd in 0..ncd {
                            let cv = ck[cd + at_c];
                            if cv == 0.0 {
                                continue;
                            }
                            for ab in 0..nab {
                                let bv = bk[ab + at_b];
                                if bv != 0.0 {
                                    any = true;
                                    g[ab + (nab * cd)] += bv * cv;
                                }
                            }
                        }
                    }
                }
                if !any {
                    continue;
                }
                let (i, j) = ((db - kk) / 2, (dk - kk) / 2);
                let mut prim = vec![0.0; ne.iter().product()];
                for (ie, &de) in e.exponents.iter().enumerate() {
                    for (ic, &dc) in c.exponents.iter().enumerate() {
                        let wk = ket_side.weight(u, lcd, dc, de);
                        for (ib, &xb) in b.exponents.iter().enumerate() {
                            for (ia, &xa) in a.exponents.iter().enumerate() {
                                let wb = bra_side.weight(t, lab, xa, xb);
                                prim[ia + (ne[0] * (ib + (ne[1] * (ic + (ne[2] * ie)))))] =
                                    wb * wk * radial(kk, i, j, xa + xb, dc + de);
                            }
                        }
                    }
                }
                let contracted = contract_all(prim, ne, [a, b, c, e]);
                for (s, &r) in contracted.iter().enumerate() {
                    if r == 0.0 {
                        continue;
                    }
                    let at = s * nab * ncd;
                    for (o, v) in out[at..at + (nab * ncd)].iter_mut().zip(&g) {
                        *o += r * v;
                    }
                }
            }
        }
    }
    out
}

/// `prim[ea + ne₀(eb + ne₁(ec + ne₂ ed))]` contracted on each index with its
/// momentum's coefficients: `[sa + ns₀(sb + ns₁(sc + ns₂ sd))]` (`so2e`'s).
fn contract_all(mut tensor: Vec<f64>, ne: [usize; 4], m: [&Momentum; 4]) -> Vec<f64> {
    let mut dims = ne;
    for axis in 0..4 {
        let (inner, outer): (usize, usize) = (
            dims[..axis].iter().product(),
            dims[axis + 1..].iter().product(),
        );
        let (from, to) = (dims[axis], m[axis].nshells());
        let mut next = vec![0.0; inner * to * outer];
        for o in 0..outer {
            for s in 0..to {
                let row = &m[axis].coefficients[from * s..from * (s + 1)];
                for (x, &cx) in row.iter().enumerate() {
                    if cx == 0.0 {
                        continue;
                    }
                    let src = &tensor[inner * (x + (from * o))..inner * (x + (from * o) + 1)];
                    let dst = &mut next[inner * (s + (to * o))..inner * (s + (to * o) + 1)];
                    for (d, v) in dst.iter_mut().zip(src) {
                        *d += cx * v;
                    }
                }
            }
        }
        tensor = next;
        dims[axis] = to;
    }
    tensor
}

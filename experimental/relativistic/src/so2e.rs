//! The one-centre two-electron spin-orbit integrals of an atom, PySCF's
//! `int2e_p1vxp1`, and their contractions with a density: what the atomic
//! mean field (`amfi`) is built from. `notes/so2e.md` is the account.
//!
//! **The integral.** For `k ∈ {x, y, z}`,
//!
//! ```text
//! (μν|g^k|λσ) = ∫∫ (∇μ × ∇ν)_k(r₁) r₁₂⁻¹ λ(r₂) σ(r₂) dr₁ dr₂
//! ```
//!
//! real, antisymmetric in `μν`, symmetric in `λσ`: element `[k, μ, ν, λ, σ]`
//! of PySCF's `mol.intor("int2e_p1vxp1", comp=3)`, `( p* i, cross p j | k l )`
//! with `p = −i∇`, so `(p μ)* × (p ν) = ∇μ × ∇ν` and no factor of `i` is
//! left. In operator form it is `−⟨μ λ| (∇₁ r₁₂⁻¹ × ∇₁)_k |ν σ⟩`.
//!
//! **One centre, so angular times radial.** The functions are the tree's
//! (`Σ c S_lm(r) e^{−α r²}`, `S_lm` Racah's solid harmonic of
//! [`SolidHarmonics`], the same convention as `fb_stamps::one_center`). The
//! gradient of a primitive is `(∇S − 2α r S) e^{−α r²}`, so for a primitive
//! pair the cross product is, the `r × r` term vanishing,
//!
//! ```text
//! (∇a × ∇b)_k = [Q⁰ − 2α Qᵅ − 2β Qᵝ] e^{−(α+β) r²}
//! Q⁰ = ε_kij ∂_i S_a ∂_j S_b      Qᵅ = ε_kij x_i S_a ∂_j S_b      Qᵝ = ε_kij ∂_i S_a x_j S_b
//! ```
//!
//! three homogeneous polynomials, of degree `la + lb − 2`, `la + lb` and
//! `la + lb`. Each is projected onto `r^{d−K} S_KM` by its sphere moments,
//! the ket's `S_c S_d` the same way, and two distributions meet only through
//! equal `(K, M)` with the closed-form radial Coulomb integral of
//! `r^{2i} S_KM e^{−p r²}` and `r^{2j} S_KM e^{−q r²}` (`radial`).
//!
//! `fb_stamps::one_center` has that recipe for `(ab|cd)` but keeps it
//! crate-private, and its distributions depend on a primitive pair only
//! through `α + β`, which the `α` and `β` above break; so the recursion is
//! written here over the same formulas (its `radial` copied as is).
//!
//! **The cost.** Per momentum quartet the primitive integrals of the
//! distinct exponents of each l are evaluated once, as one radial factor
//! per term and K, then contracted index by index into the contracted
//! shells; the angular factor `Σ_M B^K_M(ab) C^K_M(cd)` is formed once per
//! momentum quartet. Momentum quartets run as rayon tasks. [`one_center`]
//! keeps the three `n⁴` arrays; [`contract`] holds none: it contracts each
//! radial table with the density before the angular factor is multiplied in.

use std::f64::consts::PI;

use contracts::debug_requires;
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par};
use fb_basis::{Shell, SolidHarmonics};
use fb_core::eq;
use fb_core::primitives::{double_factorial_odd, factorial};
use rayon::prelude::*;

/// The three components `x, y, z` of `(μν|g^k|λσ)` over `n` functions:
/// each `n⁴`, `(μν|g^k|λσ)` at `μ + n(ν + n(λ + nσ))`.
#[derive(Clone, Debug)]
pub struct SpinOrbit2e {
    /// The function count.
    pub n: usize,
    /// The components, `x, y, z`.
    pub g: [Vec<f64>; 3],
}

/// The density contractions of the integrals ([`contract`] without an `n⁴`
/// array, [`SpinOrbit2e::contract`] from one), each component `n × n`
/// column-major:
///
/// ```text
/// J^k_μν = Σ_λσ D_λσ (μν|g^k|λσ)
/// K1^k_μν = Σ_λσ D_λσ (μλ|g^k|σν)
/// K2^k_μν = Σ_λσ D_λσ (σν|g^k|μλ)
/// ```
#[derive(Clone, Debug)]
pub struct Contracted {
    /// `J^k`, `k = x, y, z`.
    pub j: [Vec<f64>; 3],
    /// `K1^k`.
    pub k1: [Vec<f64>; 3],
    /// `K2^k`.
    pub k2: [Vec<f64>; 3],
}

impl SpinOrbit2e {
    /// `(μν|g^k|λσ)`.
    #[must_use]
    pub fn get(&self, k: usize, mu: usize, nu: usize, lambda: usize, sigma: usize) -> f64 {
        let n = self.n;
        self.g[k][mu + (n * (nu + (n * (lambda + (n * sigma)))))]
    }

    /// [`Contracted`] at the column-major `n × n` density `d` (any `d`; the
    /// mean field's is symmetric).
    #[must_use]
    #[debug_requires(eq!(d.len(), self.n * self.n), "d is n × n")]
    pub fn contract(&self, d: &[f64]) -> Contracted {
        let n = self.n;
        let nn = n * n;
        let one = |g: &[f64]| {
            let (mut j, mut k1, mut k2) = (vec![0.0; nn], vec![0.0; nn], vec![0.0; nn]);
            // g[a + n b + n² c + n³ e] = (ab|ce).
            for e in 0..n {
                for c in 0..n {
                    let block = &g[nn * (c + (n * e))..nn * (c + (n * e) + 1)];
                    let dce = d[c + (n * e)];
                    // J_ab += D_ce (ab|ce).
                    for (o, v) in j.iter_mut().zip(block) {
                        *o += dce * v;
                    }
                    for b in 0..n {
                        for a in 0..n {
                            let v = block[a + (n * b)];
                            // K1_{a e} += D_{b c} (ab|ce); K2_{c b} += D_{e a} (ab|ce).
                            k1[a + (n * e)] += d[b + (n * c)] * v;
                            k2[c + (n * b)] += d[e + (n * a)] * v;
                        }
                    }
                }
            }
            (j, k1, k2)
        };
        let [x, y, z] = [0, 1, 2].map(|k| one(&self.g[k]));
        Contracted {
            j: [x.0, y.0, z.0],
            k1: [x.1, y.1, z.1],
            k2: [x.2, y.2, z.2],
        }
    }
}

fn function_count(shells: &[Shell]) -> usize {
    shells
        .iter()
        .map(|s| s.function_count_sphe() as usize)
        .sum()
}

/// `(μν|g^k|λσ)` over `shells`' spherical functions (the tree's order: the
/// shells in order, each `m = −l..=l`), every shell taken at one centre.
/// Three `n⁴` arrays: [`contract`] is the form that holds none.
#[must_use]
#[debug_requires(
    shells.windows(2).all(|w| w[0].center() == w[1].center()),
    "every shell sits on one centre"
)]
pub fn one_center(shells: &[Shell]) -> SpinOrbit2e {
    let n = function_count(shells);
    let groups = Momentum::groups(shells);
    let mut quartets = Vec::new();
    for a in &groups {
        for b in &groups {
            for c in &groups {
                for e in &groups {
                    // Two s functions' cross product vanishes; at odd total
                    // parity so does every sphere moment.
                    if (a.l >= 1 || b.l >= 1) && (a.l + b.l + c.l + e.l).is_multiple_of(2) {
                        quartets.push([a, b, c, e]);
                    }
                }
            }
        }
    }
    let blocks: Vec<_> = quartets.par_iter().map(|q| quartet(*q)).collect();
    let mut g = [
        vec![0.0; n.pow(4)],
        vec![0.0; n.pow(4)],
        vec![0.0; n.pow(4)],
    ];
    for (q, block) in quartets.iter().zip(blocks) {
        let [a, b, c, e] = *q;
        let w = [a, b, c, e].map(|m| 2 * m.l + 1);
        let mut values = block.iter();
        for k in &mut g {
            for &fe in &e.firsts {
                for &fc in &c.firsts {
                    for &fb in &b.firsts {
                        for &fa in &a.firsts {
                            for me in 0..w[3] {
                                for mc in 0..w[2] {
                                    for mb in 0..w[1] {
                                        for ma in 0..w[0] {
                                            let at = (fa + ma)
                                                + (n * ((fb + mb)
                                                    + (n * ((fc + mc) + (n * (fe + me))))));
                                            k[at] = *values
                                                .next()
                                                .unwrap_or_else(|| unreachable!("a full block"));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    SpinOrbit2e { n, g }
}

/// The tasks [`contract`] splits its momentum quartets over, whatever the
/// thread count: each holds a [`MeanField`], `9 N²`, until the sum.
const TASKS: usize = 8;

/// [`Contracted`] at the column-major `n × n` density `d` (any `d`), over
/// `shells` as [`one_center`] takes them, with no `n⁴` array: per task, one
/// momentum quartet's primitive radial table (`Π` of its four exponent
/// counts) and a few `N²` arrays, `N` the primitive functions'.
///
/// `d` is carried to the primitives, `C D Cᵀ`, and the result back. There
/// a radial table meets the density first, `Σ_λσ R_abλσ D_λσ` as one matrix
/// product, and the angular factor after it, so no block of integrals is
/// formed either. Only one of `(ab|`, `(ba|` and of `|ce)`, `|ec)` is
/// evaluated: the first pair is antisymmetric, the second symmetric, and so
/// `K2[D] = −K1[Dᵀ]ᵀ`. The result is the same to the bit at any thread
/// count.
#[must_use]
#[debug_requires(
    shells.windows(2).all(|w| w[0].center() == w[1].center()),
    "every shell sits on one centre"
)]
#[debug_requires(eq!(d.len(), function_count(shells).pow(2)), "d is n × n")]
pub fn contract(shells: &[Shell], d: &[f64]) -> Contracted {
    let n = function_count(shells);
    let groups = Momentum::groups(shells);
    let transposed: Vec<f64> = (0..n * n).map(|at| d[(at / n) + (n * (at % n))]).collect();
    let densities = [
        PairBlocks::from_functions(&groups, d, n),
        PairBlocks::from_functions(&groups, &transposed, n),
    ];
    let mut quartets = Vec::new();
    for a in 0..groups.len() {
        for b in 0..=a {
            for c in 0..groups.len() {
                for e in 0..=c {
                    let l = [a, b, c, e].map(|i| groups[i].l);
                    if (l[0] >= 1 || l[1] >= 1) && l.iter().sum::<usize>().is_multiple_of(2) {
                        quartets.push([a, b, c, e]);
                    }
                }
            }
        }
    }
    // Fixed shares summed in order: the same bits at any thread count.
    let shares: Vec<MeanField> = (0..TASKS)
        .into_par_iter()
        .map(|task| {
            let mut share = MeanField::zero(&groups);
            for q in quartets.iter().skip(task).step_by(TASKS) {
                share.add_quartet(&groups, *q, &densities);
            }
            share
        })
        .collect();
    let total = shares.iter().fold(MeanField::zero(&groups), MeanField::add);
    let [k1, k1_transposed] = total.k1;
    Contracted {
        j: total.j.map(|j| j.to_functions(&groups, n)),
        k1: k1.map(|k| k.to_functions(&groups, n)),
        k2: k1_transposed.map(|k| {
            let k = k.to_functions(&groups, n);
            (0..n * n).map(|at| -k[(at / n) + (n * (at % n))]).collect()
        }),
    }
}

/// An `N × N` matrix over the primitive functions, one block per ordered
/// pair of momenta `(x, y)`, at `x + groups y`: the exponent pairs
/// `ix + nx iy` by the harmonic pairs `mx + wx my`.
struct PairBlocks {
    groups: usize,
    blocks: Vec<Mat<f64>>,
}

impl PairBlocks {
    fn zero(groups: &[Momentum]) -> PairBlocks {
        let blocks = groups
            .iter()
            .flat_map(|y| {
                groups.iter().map(|x| {
                    Mat::zeros(
                        x.exponents.len() * y.exponents.len(),
                        x.harmonics() * y.harmonics(),
                    )
                })
            })
            .collect();
        PairBlocks {
            groups: groups.len(),
            blocks,
        }
    }

    fn of(&self, x: usize, y: usize) -> &Mat<f64> {
        &self.blocks[x + (self.groups * y)]
    }

    fn of_mut(&mut self, x: usize, y: usize) -> &mut Mat<f64> {
        &mut self.blocks[x + (self.groups * y)]
    }

    /// `C D Cᵀ` of the column-major `n × n` `d` over the shells' functions.
    fn from_functions(groups: &[Momentum], d: &[f64], n: usize) -> PairBlocks {
        let mut out = PairBlocks::zero(groups);
        for (iy, y) in groups.iter().enumerate() {
            for (ix, x) in groups.iter().enumerate() {
                let (nx, wx) = (x.exponents.len(), x.harmonics());
                let block = out.of_mut(ix, iy);
                for_each_coefficient([x, y], |[ex, ey], [fx, fy], c| {
                    for my in 0..y.harmonics() {
                        for mx in 0..wx {
                            block[(ex + (nx * ey), mx + (wx * my))] +=
                                c * d[(fx + mx) + (n * (fy + my))];
                        }
                    }
                });
            }
        }
        out
    }

    /// `Cᵀ M C`, column-major `n × n` over the shells' functions.
    fn to_functions(&self, groups: &[Momentum], n: usize) -> Vec<f64> {
        let mut out = vec![0.0; n * n];
        for (iy, y) in groups.iter().enumerate() {
            for (ix, x) in groups.iter().enumerate() {
                let (nx, wx) = (x.exponents.len(), x.harmonics());
                let block = self.of(ix, iy);
                for_each_coefficient([x, y], |[ex, ey], [fx, fy], c| {
                    for my in 0..y.harmonics() {
                        for mx in 0..wx {
                            out[(fx + mx) + (n * (fy + my))] +=
                                c * block[(ex + (nx * ey), mx + (wx * my))];
                        }
                    }
                });
            }
        }
        out
    }

    fn add(&mut self, other: &PairBlocks) {
        for (a, b) in self.blocks.iter_mut().zip(&other.blocks) {
            *a += b;
        }
    }
}

/// Every nonzero `C_{ex,sx} C_{ey,sy}` of a pair of momenta: the exponents,
/// the shells' first functions, the product.
fn for_each_coefficient([x, y]: [&Momentum; 2], mut f: impl FnMut([usize; 2], [usize; 2], f64)) {
    let nonzero = |m: &Momentum| -> Vec<(usize, usize, f64)> {
        let ne = m.exponents.len();
        m.coefficients
            .iter()
            .enumerate()
            .filter(|(_, c)| **c != 0.0)
            .map(|(at, c)| (at % ne, m.firsts[at / ne], *c))
            .collect()
    };
    let xs = nonzero(x);
    for (ey, fy, cy) in nonzero(y) {
        for &(ex, fx, cx) in &xs {
            f([ex, ey], [fx, fy], cx * cy);
        }
    }
}

/// What one task of [`contract`] sums, over the primitive functions: `J` at
/// `D`, and `K1` at `D` and at `Dᵀ`, per component.
struct MeanField {
    j: [PairBlocks; 3],
    k1: [[PairBlocks; 3]; 2],
}

impl MeanField {
    fn zero(groups: &[Momentum]) -> MeanField {
        let three = || [0; 3].map(|_| PairBlocks::zero(groups));
        MeanField {
            j: three(),
            k1: [three(), three()],
        }
    }

    fn add(mut self, other: &MeanField) -> MeanField {
        let MeanField { j, k1 } = &mut self;
        for (a, b) in j.iter_mut().zip(&other.j) {
            a.add(b);
        }
        for (a, b) in k1.iter_mut().flatten().zip(other.k1.iter().flatten()) {
            a.add(b);
        }
        self
    }

    /// The share of `(ab|ce)` and of the quartets its two pair symmetries
    /// give, `[a, b, c, e]` places in `groups` with `b ≤ a`, `e ≤ c`.
    fn add_quartet(&mut self, groups: &[Momentum], q: [usize; 4], densities: &[PairBlocks; 2]) {
        let m = q.map(|i| &groups[i]);
        let ne = m.map(|m| m.exponents.len());
        let w = m.map(Momentum::harmonics);
        let bra_degree = bra_degrees(m.map(|m| m.l));
        let ket_degree = m[2].l + m[3].l;
        // Terms of one degree share a table: Qᵅ's and Qᵝ's.
        let mut last: Option<(usize, usize, Mat<f64>)> = None;
        let mut angular = angular_factors(m.map(|m| m.l));
        angular.sort_by_key(|(t, kk, _)| (*kk, *t));
        for (t, kk, g) in &angular {
            let degree = bra_degree[*t];
            if !matches!(&last, Some((d, k, _)) if (*d, *k) == (degree, *kk)) {
                let form = Radial::new(*kk, (degree - kk) / 2, (ket_degree - kk) / 2);
                last = Some((
                    degree,
                    *kk,
                    radial_table(&form, m, q[0] == q[1], q[2] == q[3]),
                ));
            }
            let Some((_, _, table)) = &last else {
                unreachable!("set above")
            };
            // −2α on a's exponent, −2β on b's.
            let weight = |ea: usize, eb: usize| match t {
                0 => 1.0,
                1 => -2.0 * m[0].exponents[ea],
                _ => -2.0 * m[1].exponents[eb],
            };

            // J_ab += Σ_ce (ab|ce) (D_ce + D_ec), one term when c = e.
            let mut half = Mat::<f64>::zeros(table.nrows(), w[2] * w[3]);
            for d in &densities[..if q[2] == q[3] { 1 } else { 2 }] {
                product(&mut half, table, d.of(q[2], q[3]));
            }
            weigh_rows(&mut half, |p| weight(p % ne[0], p / ne[0]));
            for (k, gk) in g.iter().enumerate() {
                // gk[ab + nab ce], transposed.
                let nab = w[0] * w[1];
                let right = Mat::from_fn(w[2] * w[3], nab, |ce, ab| gk[ab + (nab * ce)]);
                product(self.j[k].of_mut(q[0], q[1]), &half, &right);
                if q[0] != q[1] {
                    // J_ba = −J_ab.
                    let flipped = Mat::from_fn(half.nrows(), half.ncols(), |p, mm| {
                        -half[((p / ne[1]) + (ne[0] * (p % ne[1])), mm)]
                    });
                    let right = Mat::from_fn(w[2] * w[3], nab, |ce, ba| {
                        gk[(ba / w[1]) + (w[0] * (ba % w[1])) + (nab * ce)]
                    });
                    product(self.j[k].of_mut(q[1], q[0]), &flipped, &right);
                }
            }

            // K1_xz += Σ_yv D_yv (xy|vz), over the distinct orders of each
            // pair.
            for bra in [[0, 1], [1, 0]] {
                for ket in [[2, 3], [3, 2]] {
                    if (bra[0] == 1 && q[0] == q[1]) || (ket[0] == 3 && q[2] == q[3]) {
                        continue;
                    }
                    let ([x, y], [v, z]) = (bra, ket);
                    let sign = if x == 0 { 1.0 } else { -1.0 };
                    // A place in the table or in gk from its four indices.
                    let place = |dims: [usize; 4], outer: usize, inner: usize| {
                        let mut at = [0; 4];
                        at[x] = outer % dims[x];
                        at[z] = outer / dims[x];
                        at[y] = inner % dims[y];
                        at[v] = inner / dims[y];
                        at
                    };
                    let radial = Mat::from_fn(ne[x] * ne[z], ne[y] * ne[v], |xz, yv| {
                        let [a, b, c, e] = place(ne, xz, yv);
                        weight(a, b) * table[(a + (ne[0] * b), c + (ne[2] * e))]
                    });
                    let halves = densities.each_ref().map(|d| {
                        let mut half = Mat::<f64>::zeros(ne[x] * ne[z], w[y] * w[v]);
                        product(&mut half, &radial, d.of(q[y], q[v]));
                        half
                    });
                    for (k, gk) in g.iter().enumerate() {
                        let right = Mat::from_fn(w[y] * w[v], w[x] * w[z], |yv, xz| {
                            let [a, b, c, e] = place(w, xz, yv);
                            sign * gk[(a + (w[0] * b)) + (w[0] * w[1] * (c + (w[2] * e)))]
                        });
                        for (out, half) in self.k1.iter_mut().zip(&halves) {
                            product(out[k].of_mut(q[x], q[z]), half, &right);
                        }
                    }
                }
            }
        }
    }
}

/// `out += a b`.
fn product(out: &mut Mat<f64>, a: &Mat<f64>, b: &Mat<f64>) {
    matmul(out, Accum::Add, a, b, 1.0, Par::Seq);
}

fn weigh_rows(m: &mut Mat<f64>, weight: impl Fn(usize) -> f64) {
    let weights: Vec<f64> = (0..m.nrows()).map(weight).collect();
    for column in m.col_iter_mut() {
        for (v, w) in column.iter_mut().zip(&weights) {
            *v *= w;
        }
    }
}

/// `form` at every `(a + b, c + e)` of a momentum quartet's exponents:
/// `[ea + ne₀ eb, ec + ne₂ ee]`. An exponent pair of one momentum with
/// itself (`bra_equal`, `ket_equal`) is evaluated once for its two orders.
fn radial_table(form: &Radial, m: [&Momentum; 4], bra_equal: bool, ket_equal: bool) -> Mat<f64> {
    let sums = |x: &Momentum, y: &Momentum, equal: bool| {
        let nx = x.exponents.len();
        let mut out = Vec::new();
        for (iy, ey) in y.exponents.iter().enumerate() {
            for (ix, ex) in x.exponents.iter().enumerate() {
                if !equal || ix <= iy {
                    let mirror = if equal {
                        iy + (nx * ix)
                    } else {
                        ix + (nx * iy)
                    };
                    out.push((ix + (nx * iy), mirror, ex + ey));
                }
            }
        }
        out
    };
    let rows = sums(m[0], m[1], bra_equal);
    let mut out = Mat::zeros(
        m[0].exponents.len() * m[1].exponents.len(),
        m[2].exponents.len() * m[3].exponents.len(),
    );
    for (column, mirror, q) in sums(m[2], m[3], ket_equal) {
        for &(row, row_mirror, p) in &rows {
            let v = form.at(p, q);
            for r in [row, row_mirror] {
                for c in [column, mirror] {
                    out[(r, c)] = v;
                }
            }
        }
    }
    out
}

/// Every shell of one angular momentum: its distinct exponents, and the
/// contraction matrix over them.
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

    fn harmonics(&self) -> usize {
        2 * self.l + 1
    }
}

/// A homogeneous polynomial of degree `d`: the coefficient of
/// `x^a y^b z^{d−a−b}` at `a (d+1) + b`.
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

    /// `∂_i` (`i = 0, 1, 2` for x, y, z); `None` for a constant.
    fn derivative(&self, i: usize) -> Option<Poly> {
        let d = self.d.checked_sub(1)?;
        let mut out = Poly::zero(d);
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
        Some(out)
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

    /// `self += w other`, same degree.
    fn add_scaled(&mut self, w: f64, other: &Poly) {
        for (o, v) in self.c.iter_mut().zip(&other.c) {
            *o += w * v;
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

/// [`radial`] at one `(K, i, j)` over many `(p, q)`: with `s = K + ½`, the
/// sum is `(p+q)^{−s} / (p q)` times a polynomial in `1/p`, `1/q` and
/// `1/(p+q)` whose coefficients are formed once.
struct Radial {
    k: usize,
    /// The coefficient of `p^{−a} q^{−b} (p+q)^{−(i+j−a−b)}`, `a = 0..=i`
    /// per row, `b = 0..=j` along it, the common constant in.
    coefficients: Vec<Vec<f64>>,
}

impl Radial {
    fn new(k: usize, i: usize, j: usize) -> Radial {
        let s = k as f64 + 0.5;
        let constant = 2.0 * PI.powf(2.5) * double_factorial_odd(2 * k as i32 - 1)
            / (2.0_f64.powi(k as i32) * (2 * k + 1) as f64);
        let coefficients = (0..=i)
            .map(|a| {
                (0..=j)
                    .map(|b| {
                        let (da, db) = (i - a, j - b);
                        constant
                            * (factorial(i as i32) / factorial(da as i32))
                            * (factorial(j as i32) / factorial(db as i32))
                            * (0..da + db).map(|t| s + t as f64).product::<f64>()
                    })
                    .collect()
            })
            .collect();
        Radial { k, coefficients }
    }

    /// Two nested Horner sums, in `u = (p+q)/p` and `v = (p+q)/q`, every
    /// term positive: `(p+q)^{−(i+j)} Σ_a u^a Σ_b c_ab v^b`.
    fn at(&self, p: f64, q: f64) -> f64 {
        let sum = p + q;
        let (u, v) = (sum / p, sum / q);
        let degree = self.coefficients.len() + self.coefficients[0].len() - 2;
        let mut total = 0.0;
        for row in self.coefficients.iter().rev() {
            let mut inner = 0.0;
            for c in row.iter().rev() {
                inner = (inner * v) + c;
            }
            total = (total * u) + inner;
        }
        total / (p * q * sum.powi((self.k + degree) as i32) * sum.sqrt())
    }
}

/// The three bra polynomials of one pair of harmonics and component:
/// `Q⁰` (degree `la + lb − 2`, absent with an s factor), `Qᵅ` and `Qᵝ`
/// (degree `la + lb`, absent when the other factor is s).
struct BraTerms {
    terms: [Option<Poly>; 3],
}

fn bra_terms(sa: &Poly, sb: &Poly, k: usize) -> BraTerms {
    let (i, j) = ((k + 1) % 3, (k + 2) % 3);
    let da = [sa.derivative(i), sa.derivative(j)];
    let db = [sb.derivative(i), sb.derivative(j)];
    let cross = |left: [Option<Poly>; 2], right: [Option<Poly>; 2]| -> Option<Poly> {
        let [Some(li), Some(lj)] = left else {
            return None;
        };
        let [Some(ri), Some(rj)] = right else {
            return None;
        };
        let mut out = li.product(&rj);
        out.add_scaled(-1.0, &lj.product(&ri));
        Some(out)
    };
    let xa = [Some(sa.times_coordinate(i)), Some(sa.times_coordinate(j))];
    let xb = [Some(sb.times_coordinate(i)), Some(sb.times_coordinate(j))];
    BraTerms {
        terms: [cross(da.clone(), db.clone()), cross(xa, db), cross(da, xb)],
    }
}

/// The degrees of `Q⁰`, `Qᵅ`, `Qᵝ` at momenta `l`; `Q⁰`'s is unread where
/// it is absent.
fn bra_degrees(l: [usize; 4]) -> [usize; 3] {
    let n = l[0] + l[1];
    [n - 2.min(n), n, n]
}

/// The nonzero angular factors `Σ_M B^K_M(ab) C^K_M(cd)` of a momentum
/// quartet: the term `t` of the bra (`Q⁰`, `Qᵅ`, `Qᵝ`), `K`, and per
/// component the values at `ab + nab cd`.
type AngularFactors = Vec<(usize, usize, [Vec<f64>; 3])>;

fn angular_factors(l: [usize; 4]) -> AngularFactors {
    let h: Vec<SolidHarmonics> = (0..=l[0] + l[1] + 1)
        .map(|k| SolidHarmonics::new(k as i32))
        .collect();
    let w = l.map(|l| 2 * l + 1);
    let (nab, ncd) = (w[0] * w[1], w[2] * w[3]);
    let ket_degree = l[2] + l[3];
    let bra_degree = bra_degrees(l);

    // The ket's projections, C^K[cd + ncd M].
    let hk: Vec<SolidHarmonics> = (0..=ket_degree)
        .map(|k| SolidHarmonics::new(k as i32))
        .collect();
    let (hc, he) = (&hk[l[2]], &hk[l[3]]);
    let mut ket = vec![Vec::new(); ket_degree + 1];
    for kk in (l[2].abs_diff(l[3])..=ket_degree).step_by(2) {
        let mut cmat = vec![0.0; ncd * (2 * kk + 1)];
        for me in 0..w[3] {
            for mc in 0..w[2] {
                let p = Poly::harmonic(hc, l[2], mc).product(&Poly::harmonic(he, l[3], me));
                for (m, v) in p.project(kk, &hk[kk]).into_iter().enumerate() {
                    cmat[(mc + (w[2] * me)) + (ncd * m)] = v;
                }
            }
        }
        ket[kk] = cmat;
    }

    // The angular factor G[t][k][K][ab + nab cd] = Σ_M B C, and which
    // (t, K) are reached at all.
    let (ha, hb) = (&h[l[0]], &h[l[1]]);
    let mut angular = AngularFactors::new();
    let bras: Vec<[BraTerms; 3]> = (0..nab)
        .map(|ab| {
            let (ma, mb) = (ab % w[0], ab / w[0]);
            let (sa, sb) = (Poly::harmonic(ha, l[0], ma), Poly::harmonic(hb, l[1], mb));
            [0, 1, 2].map(|k| bra_terms(&sa, &sb, k))
        })
        .collect();
    for (t, &degree) in bra_degree.iter().enumerate() {
        if bras[0][0].terms[t].is_none() {
            continue;
        }
        for kk in (degree % 2..=degree.min(ket_degree)).step_by(2) {
            if ket[kk].is_empty() {
                continue;
            }
            let hkk = SolidHarmonics::new(kk as i32);
            let mut g = [
                vec![0.0; nab * ncd],
                vec![0.0; nab * ncd],
                vec![0.0; nab * ncd],
            ];
            let mut any = false;
            for (ab, bra) in bras.iter().enumerate() {
                for (k, gk) in g.iter_mut().enumerate() {
                    let poly = bra[k].terms[t]
                        .as_ref()
                        .unwrap_or_else(|| unreachable!("a term present for one pair is for all"));
                    let b = poly.project(kk, &hkk);
                    for (m, bm) in b.iter().enumerate() {
                        if *bm == 0.0 {
                            continue;
                        }
                        any = true;
                        for cd in 0..ncd {
                            gk[ab + (nab * cd)] += bm * ket[kk][cd + (ncd * m)];
                        }
                    }
                }
            }
            if any {
                angular.push((t, kk, g));
            }
        }
    }
    angular
}

/// One momentum quartet's block, ready for [`one_center`] to scatter: per
/// component `x, y, z`, per contracted shell quartet (`a` fastest), the
/// `(2la+1)(2lb+1)(2lc+1)(2ld+1)` values, `ma` fastest.
fn quartet([a, b, c, e]: [&Momentum; 4]) -> Vec<f64> {
    let l = [a.l, b.l, c.l, e.l];
    let w = l.map(|l| 2 * l + 1);
    let (nab, ncd) = (w[0] * w[1], w[2] * w[3]);
    let ket_degree = l[2] + l[3];
    let bra_degree = bra_degrees(l);
    let angular = angular_factors(l);

    // The primitive radial factors, then contracted index by index.
    let ne = [a, b, c, e].map(|m| m.exponents.len());
    let ns = [a, b, c, e].map(Momentum::nshells);
    let nshell_quartets = ns.iter().product::<usize>();
    let mut out = vec![0.0; 3 * nshell_quartets * nab * ncd];
    for (t, kk, g) in &angular {
        let (i, j) = ((bra_degree[*t] - kk) / 2, (ket_degree - kk) / 2);
        let mut prim = vec![0.0; ne.iter().product()];
        for (ie, &de) in e.exponents.iter().enumerate() {
            for (ic, &dc) in c.exponents.iter().enumerate() {
                let q = dc + de;
                for (ib, &db) in b.exponents.iter().enumerate() {
                    for (ia, &da) in a.exponents.iter().enumerate() {
                        let factor = match t {
                            0 => 1.0,
                            1 => -2.0 * da,
                            _ => -2.0 * db,
                        };
                        prim[ia + (ne[0] * (ib + (ne[1] * (ic + (ne[2] * ie)))))] =
                            factor * radial(*kk, i, j, da + db, q);
                    }
                }
            }
        }
        let contracted = contract_all(prim, ne, [a, b, c, e]);
        // out[((k nshell_quartets + s) nab ncd) + ab + nab cd]
        for (s, &r) in contracted.iter().enumerate() {
            if r == 0.0 {
                continue;
            }
            for (k, gk) in g.iter().enumerate() {
                let at = ((k * nshell_quartets) + s) * nab * ncd;
                for (o, v) in out[at..at + (nab * ncd)].iter_mut().zip(gk) {
                    *o += r * v;
                }
            }
        }
    }
    out
}

/// `prim[ea + ne₀(eb + ne₁(ec + ne₂ ed))]` contracted on each index with its
/// momentum's coefficients: `[sa + ns₀(sb + ns₁(sc + ns₂ sd))]`.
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
